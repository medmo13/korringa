/**
 * @file solvers_series_ext.cpp
 * @brief Vector MPE/RRE extrapolation, outward geometry-grouped domain-block
 *        GS/SSOR sweep, sweep-preconditioned FGMRES, Arnoldi Ritz-hull omega_opt
 *        renormalized series, and 3D DAG nilpotent Rehr-Albers Edge-DP splitting.
 *
 * References:
 *   - A. Sidi, Numer. Math. 53, 353 (1988); Vector Extrapolation Methods (SIAM, 2017)
 *   - P. Wynn, Math. Tables Aids Comput. 10, 91 (1956)
 *   - Y. Saad, SIAM J. Sci. Comput. 14, 461 (1993) [Flexible GMRES]
 *   - L. Giraud, J. Langou, and M. Rozloznik, Comput. Math. Appl. 50, 1069 (2005) [CGS2]
 *   - J. J. Rehr and R. C. Albers, Phys. Rev. B 41, 8139 (1990) [separable propagator]
 *   - L. V. T. T. / SOLUTION_Series_Expansion (01, 05) & msspec_SE_SWEEP
 */

#include "korringa/solvers_ext.hpp"
#include "korringa/post.hpp"
#include "korringa/potential.hpp"
#include "korringa/threading_blas.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

extern "C" {
void zgesvd_(const char* jobu, const char* jobvt,
             const int* m, const int* n,
             korringa::c64* a, const int* lda,
             double* s,
             korringa::c64* u, const int* ldu,
             korringa::c64* vt, const int* ldvt,
             korringa::c64* work, const int* lwork,
             double* rwork, int* info);
void zgeev_(const char* jobvl, const char* jobvr,
            const int* n, korringa::c64* a, const int* lda,
            korringa::c64* w,
            korringa::c64* vl, const int* ldvl,
            korringa::c64* vr, const int* ldvr,
            korringa::c64* work, const int* lwork,
            double* rwork, int* info);
void zggev_(const char* jobvl, const char* jobvr,
            const int* n, korringa::c64* a, const int* lda,
            korringa::c64* b, const int* ldb,
            korringa::c64* alpha, korringa::c64* beta,
            korringa::c64* vl, const int* ldvl,
            korringa::c64* vr, const int* ldvr,
            korringa::c64* work, const int* lwork,
            double* rwork, int* info);
void zgemm_(const char* transa, const char* transb,
            const int* m, const int* n, const int* k,
            const korringa::c64* alpha, const korringa::c64* a, const int* lda,
            const korringa::c64* b, const int* ldb,
            const korringa::c64* beta, korringa::c64* c, const int* ldc);
}

namespace korringa {

namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

inline int resolve_n_dim(const ClusterSpec& cluster,
                         const RTRPlan* rtr_plan,
                         const FmmPlan* fmm_plan) noexcept {
    if (rtr_plan != nullptr) return rtr_plan->n_dim;
    if (fmm_plan != nullptr) return fmm_plan->n_dim;
    return cluster.total_unknowns();
}

inline const std::vector<int>& resolve_atom_lmax(const ClusterSpec& cluster,
                                                 const RTRPlan* rtr_plan,
                                                 const FmmPlan* fmm_plan,
                                                 std::vector<int>& fallback) {
    if (rtr_plan != nullptr) return rtr_plan->atom_lmax;
    if (fmm_plan != nullptr) return fmm_plan->atom_lmax;
    fallback.resize(cluster.n_atoms());
    for (int a = 0; a < cluster.n_atoms(); ++a) fallback[a] = cluster.atom_lmax(a);
    return fallback;
}

inline const std::vector<int>& resolve_atom_offset(const ClusterSpec& cluster,
                                                   const RTRPlan* rtr_plan,
                                                   const FmmPlan* fmm_plan,
                                                   std::vector<int>& fallback) {
    if (rtr_plan != nullptr) return rtr_plan->atom_offset;
    if (fmm_plan != nullptr) return fmm_plan->atom_offset;
    fallback = cluster.atom_offsets();
    return fallback;
}

inline void extract_t_diag(const ClusterSpec& cluster,
                           const std::vector<int>& atom_lmax,
                           const std::vector<int>& atom_offset,
                           const TMatrixTable& tmat,
                           int energy_idx,
                           bool thermal,
                           std::vector<c64>& t_diag) {
    int n_atoms = cluster.n_atoms();
    int n_dim = atom_offset.back();
    t_diag.assign(n_dim, c64(0.0, 0.0));
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("solvers_series_ext: energy_idx out of range");
    }
    const auto& src = thermal ? tmat.t_thermal : tmat.t_bare;
    int stride_l = tmat.stride_l();
    size_t e_base = static_cast<size_t>(energy_idx) * static_cast<size_t>(tmat.n_types) * stride_l;
    for (int a = 0; a < n_atoms; ++a) {
        int itype = (a < static_cast<int>(tmat.atom_to_type.size())) ? tmat.atom_to_type[a] : 0;
        itype = std::clamp(itype, 0, tmat.n_types - 1);
        int la_max = atom_lmax[a];
        int off_a = atom_offset[a];
        const c64* tl = src.data() + e_base + static_cast<size_t>(itype) * stride_l;
        for (int l = 0; l <= la_max; ++l) {
            c64 val = (l <= tmat.l_max) ? tl[l] : c64(0.0, 0.0);
            int L0 = off_a + l * l;
            for (int k = 0; k < 2 * l + 1; ++k) t_diag[L0 + k] = val;
        }
    }
}

inline void apply_g0_dispatch(const RTRPlan* rtr_plan,
                              const FmmPlan* fmm_plan,
                              const c64* X,
                              c64* Y,
                              int q,
                              bool adjoint_transpose) {
    if (fmm_plan != nullptr) {
        apply_g0_fmm(*fmm_plan, X, Y, q, adjoint_transpose, false);
    } else if (rtr_plan != nullptr) {
        apply_g0_cpu_f64(*rtr_plan, X, Y, q, adjoint_transpose, false);
    } else {
        std::fill_n(Y, 0, c64(0.0, 0.0));
    }
}

// Evaluates Y = K * X where K = T * G^0 (forward) or K = (G^0)^T * T (adjoint_transpose)
inline void apply_K_op(const RTRPlan* rtr_plan,
                       const FmmPlan* fmm_plan,
                       const std::vector<c64>& t_diag,
                       const c64* X,
                       c64* Y,
                       int n_dim,
                       int q,
                       bool adjoint_transpose,
                       std::vector<c64>& tmp) {
    if (tmp.size() < static_cast<size_t>(n_dim) * q) {
        tmp.resize(static_cast<size_t>(n_dim) * q);
    }
    if (!adjoint_transpose) {
        apply_g0_dispatch(rtr_plan, fmm_plan, X, Y, q, false);
        for (int i = 0; i < n_dim; ++i) {
            c64 ti = t_diag[i];
            c64* row = Y + static_cast<size_t>(i) * q;
            for (int c = 0; c < q; ++c) row[c] *= ti;
        }
    } else {
        for (int i = 0; i < n_dim; ++i) {
            c64 ti = t_diag[i];
            const c64* src = X + static_cast<size_t>(i) * q;
            c64* dst = tmp.data() + static_cast<size_t>(i) * q;
            for (int c = 0; c < q; ++c) dst[c] = ti * src[c];
        }
        apply_g0_dispatch(rtr_plan, fmm_plan, tmp.data(), Y, q, true);
    }
}

// Evaluates Y = A * X = (I - K) * X
inline void apply_A_op(const RTRPlan* rtr_plan,
                       const FmmPlan* fmm_plan,
                       const std::vector<c64>& t_diag,
                       const c64* X,
                       c64* Y,
                       int n_dim,
                       int q,
                       bool adjoint_transpose,
                       std::vector<c64>& tmp) {
    apply_K_op(rtr_plan, fmm_plan, t_diag, X, Y, n_dim, q, adjoint_transpose, tmp);
    size_t total = static_cast<size_t>(n_dim) * q;
    for (size_t i = 0; i < total; ++i) Y[i] = X[i] - Y[i];
}

inline double frob_norm(const c64* X, size_t n) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += std::norm(X[i]);
    return std::sqrt(s);
}

inline double col_norm(const c64* X, int n_dim, int q, int col) noexcept {
    double s = 0.0;
    for (int i = 0; i < n_dim; ++i) s += std::norm(X[static_cast<size_t>(i) * q + col]);
    return std::sqrt(s);
}

inline double compute_rel_residual_mat(const RTRPlan* rtr_plan,
                                       const FmmPlan* fmm_plan,
                                       const std::vector<c64>& t_diag,
                                       const c64* B,
                                       const c64* X,
                                       int n_dim,
                                       int q,
                                       bool adjoint_transpose,
                                       std::vector<c64>& AX,
                                       std::vector<c64>& tmp) {
    size_t total = static_cast<size_t>(n_dim) * q;
    if (AX.size() < total) AX.resize(total);
    apply_A_op(rtr_plan, fmm_plan, t_diag, X, AX.data(), n_dim, q, adjoint_transpose, tmp);
    double r2 = 0.0, b2 = 0.0;
    for (size_t i = 0; i < total; ++i) {
        c64 r = B[i] - AX[i];
        r2 += std::norm(r);
        b2 += std::norm(B[i]);
    }
    if (b2 == 0.0) return std::sqrt(r2);
    return std::sqrt(r2 / b2);
}

// Optional 1-parameter optimal initial guess x0 + alpha*r0 (bigstab_ML baselines_r0)
inline void apply_r0_start_col(const RTRPlan* rtr_plan,
                               const FmmPlan* fmm_plan,
                               const std::vector<c64>& t_diag,
                               const c64* b_col,
                               c64* x_col,
                               int n_dim,
                               bool adjoint_transpose,
                               std::vector<c64>& tmp) {
    std::vector<c64> r0(n_dim), Ar0(n_dim);
    apply_A_op(rtr_plan, fmm_plan, t_diag, x_col, Ar0.data(), n_dim, 1, adjoint_transpose, tmp);
    for (int i = 0; i < n_dim; ++i) r0[i] = b_col[i] - Ar0[i];
    apply_A_op(rtr_plan, fmm_plan, t_diag, r0.data(), Ar0.data(), n_dim, 1, adjoint_transpose, tmp);
    c64 num(0.0, 0.0);
    double den = 0.0;
    for (int i = 0; i < n_dim; ++i) {
        num += std::conj(Ar0[i]) * r0[i];
        den += std::norm(Ar0[i]);
    }
    if (den > 1e-30) {
        c64 alpha = num / den;
        if (std::isfinite(alpha.real()) && std::isfinite(alpha.imag())) {
            for (int i = 0; i < n_dim; ++i) x_col[i] += alpha * r0[i];
        }
    }
}

// ============================================================================
// Truncated-SVD Least-Squares Solver: min_x ||A x - b||_2 (A is col-major m x n)
// ============================================================================
bool svd_lstsq_c64(int m,
                   int n,
                   const std::vector<c64>& A_in,
                   const std::vector<c64>& b_in,
                   double rcond,
                   std::vector<c64>& x_out,
                   double* cond_est_out) {
    if (m <= 0 || n <= 0) return false;
    int k = std::min(m, n);
    std::vector<c64> A = A_in;
    std::vector<double> S(k, 0.0);
    std::vector<c64> U(static_cast<size_t>(m) * k, c64(0.0, 0.0));
    std::vector<c64> VT(static_cast<size_t>(k) * n, c64(0.0, 0.0));
    std::vector<double> rwork(static_cast<size_t>(5) * k, 0.0);

    const char jobu = 'S', jobvt = 'S';
    int lwork = -1, info = 0;
    c64 work_query(0.0, 0.0);
    zgesvd_(&jobu, &jobvt, &m, &n, A.data(), &m, S.data(),
            U.data(), &m, VT.data(), &k, &work_query, &lwork, rwork.data(), &info);
    if (info != 0) return false;
    lwork = std::max(1, static_cast<int>(work_query.real()) + 1);
    std::vector<c64> work(lwork);
    zgesvd_(&jobu, &jobvt, &m, &n, A.data(), &m, S.data(),
            U.data(), &m, VT.data(), &k, work.data(), &lwork, rwork.data(), &info);
    if (info != 0 || S[0] <= 1e-300 || !std::isfinite(S[0])) return false;

    double thresh = rcond * S[0];
    double s_min_kept = S[0];
    std::vector<c64> utb(k, c64(0.0, 0.0));
    for (int j = 0; j < k; ++j) {
        if (S[j] <= thresh) continue;
        s_min_kept = S[j];
        c64 dot(0.0, 0.0);
        const c64* uj = U.data() + static_cast<size_t>(j) * m;
        for (int i = 0; i < m; ++i) dot += std::conj(uj[i]) * b_in[i];
        utb[j] = dot / S[j];
    }

    if (cond_est_out != nullptr) {
        *cond_est_out = (s_min_kept > 0.0) ? (S[0] / s_min_kept) : std::numeric_limits<double>::infinity();
    }

    x_out.assign(n, c64(0.0, 0.0));
    for (int j = 0; j < k; ++j) {
        if (S[j] <= thresh) continue;
        c64 coeff = utb[j];
        for (int i = 0; i < n; ++i) {
            x_out[i] += std::conj(VT[static_cast<size_t>(i) * k + j]) * coeff;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(x_out[i].real()) || !std::isfinite(x_out[i].imag())) return false;
    }
    return true;
}

// ============================================================================
// Outward Geometry-Grouped Domain-Block LU Factor Table
// ============================================================================
struct GroupBlockLU {
    std::vector<int> atoms;       // Atom indices in group
    std::vector<int> offsets;     // Local DOF offset per atom in group
    int dim = 0;                  // Total DOFs in group
    std::vector<c64> lu;          // Column-major LU factors [dim x dim]
    std::vector<int> ipiv;        // Pivot indices [dim]
};

std::vector<GroupBlockLU> build_outward_group_blocks(const ClusterSpec& cluster,
                                                     const RTRPlan* rtr_plan,
                                                     const FmmPlan* fmm_plan,
                                                     const std::vector<int>& atom_lmax,
                                                     const std::vector<int>& atom_offset,
                                                     const std::vector<c64>& t_diag,
                                                     int sweep_group_size,
                                                     bool adjoint_transpose) {
    const int n_atoms = cluster.n_atoms();
    const RTRPlan* sub_plan = (rtr_plan != nullptr) ? rtr_plan
                                                    : ((fmm_plan != nullptr) ? fmm_plan->near_plan.get() : nullptr);
    std::vector<GroupBlockLU> groups;
    if (n_atoms <= 0) return groups;

    // Anchor: emitter for forward, geometric center for adjoint/reciprocity
    double ax0 = 0.0, ay0 = 0.0, az0 = 0.0;
    if (!adjoint_transpose && cluster.emitter_index >= 0 && cluster.emitter_index < n_atoms) {
        ax0 = cluster.atoms[cluster.emitter_index].x;
        ay0 = cluster.atoms[cluster.emitter_index].y;
        az0 = cluster.atoms[cluster.emitter_index].z;
    } else {
        for (int a = 0; a < n_atoms; ++a) {
            ax0 += cluster.atoms[a].x;
            ay0 += cluster.atoms[a].y;
            az0 += cluster.atoms[a].z;
        }
        ax0 /= static_cast<double>(n_atoms);
        ay0 /= static_cast<double>(n_atoms);
        az0 /= static_cast<double>(n_atoms);
    }

    std::vector<int> order(n_atoms);
    std::iota(order.begin(), order.end(), 0);
    std::vector<double> dist2(n_atoms);
    for (int a = 0; a < n_atoms; ++a) {
        double dx = cluster.atoms[a].x - ax0;
        double dy = cluster.atoms[a].y - ay0;
        double dz = cluster.atoms[a].z - az0;
        dist2[a] = dx * dx + dy * dy + dz * dz;
    }
    std::sort(order.begin(), order.end(), [&](int u, int v) {
        if (dist2[u] != dist2[v]) return dist2[u] < dist2[v];
        return u < v;
    });

    int g_size = (sweep_group_size > 0)
                     ? std::min(n_atoms, sweep_group_size)
                     : std::min(n_atoms, std::min(32, std::max(8, (n_atoms + 2) / 3)));
    int n_groups = (n_atoms + g_size - 1) / g_size;
    groups.resize(n_groups);

    parallel_for(0, n_groups, [&](int gi) {
        SingleThreadBlasGuard blas_guard;
        int b0 = gi * g_size;
        int b1 = std::min(n_atoms, b0 + g_size);
        int n_sub = b1 - b0;
        auto& G = groups[gi];
        G.atoms.assign(order.begin() + b0, order.begin() + b1);
        G.offsets.assign(n_sub + 1, 0);
        for (int i = 0; i < n_sub; ++i) {
            G.offsets[i + 1] = G.offsets[i] + n_channels(atom_lmax[G.atoms[i]]);
        }
        G.dim = G.offsets.back();
        G.lu.assign(static_cast<size_t>(G.dim) * G.dim, c64(0.0, 0.0));
        G.ipiv.assign(G.dim, 0);

        if (sub_plan != nullptr) {
            assemble_subblock_cpu_f64(*sub_plan, G.atoms.data(), n_sub,
                                      t_diag.data(), G.lu.data(), adjoint_transpose);
        } else {
            for (int i = 0; i < G.dim; ++i) {
                G.lu[static_cast<size_t>(i) * G.dim + i] = c64(1.0, 0.0);
            }
        }
        (void)atom_offset;
        int info = 0;
        zgetrf_(&G.dim, &G.dim, G.lu.data(), &G.dim, G.ipiv.data(), &info);
        if (info != 0) {
            // Regularize rare singular local block cleanly to identity fallback
            G.lu.assign(static_cast<size_t>(G.dim) * G.dim, c64(0.0, 0.0));
            for (int i = 0; i < G.dim; ++i) {
                G.lu[static_cast<size_t>(i) * G.dim + i] = c64(1.0, 0.0);
                G.ipiv[i] = i + 1;
            }
        }
    }, 1);

    return groups;
}

// One multiplicative outward block GS (or symmetric SGS) sweep on A X = B
void apply_outward_sweep_step(const std::vector<GroupBlockLU>& groups,
                              const RTRPlan* rtr_plan,
                              const FmmPlan* fmm_plan,
                              const std::vector<int>& atom_lmax,
                              const std::vector<int>& atom_offset,
                              const std::vector<c64>& t_diag,
                              const c64* B,
                              c64* X,
                              int n_dim,
                              int q,
                              double omega,
                              bool symmetric_sgs,
                              bool adjoint_transpose,
                              std::vector<c64>& AX_buf,
                              std::vector<c64>& tmp_buf) {
    const int n_groups = static_cast<int>(groups.size());
    if (n_groups == 0) return;
    if (AX_buf.size() < static_cast<size_t>(n_dim) * q) {
        AX_buf.resize(static_cast<size_t>(n_dim) * q);
    }

    auto update_group = [&](const GroupBlockLU& G) {
        apply_A_op(rtr_plan, fmm_plan, t_diag, X, AX_buf.data(), n_dim, q, adjoint_transpose, tmp_buf);
        const int gd = G.dim;
        std::vector<c64> rhs_colmajor(static_cast<size_t>(gd) * q);
        for (size_t ia = 0; ia < G.atoms.size(); ++ia) {
            int a = G.atoms[ia];
            int n_ch_a = n_channels(atom_lmax[a]);
            int off_g = atom_offset[a];
            int off_l = G.offsets[ia];
            for (int L = 0; L < n_ch_a; ++L) {
                const c64* b_row = B + static_cast<size_t>(off_g + L) * q;
                const c64* ax_row = AX_buf.data() + static_cast<size_t>(off_g + L) * q;
                for (int c = 0; c < q; ++c) {
                    rhs_colmajor[static_cast<size_t>(c) * gd + off_l + L] = b_row[c] - ax_row[c];
                }
            }
        }
        const char trans = 'N';
        int info = 0;
        zgetrs_(&trans, &gd, &q, G.lu.data(), &gd, G.ipiv.data(),
                rhs_colmajor.data(), &gd, &info);
        if (info != 0) return;
        for (size_t ia = 0; ia < G.atoms.size(); ++ia) {
            int a = G.atoms[ia];
            int n_ch_a = n_channels(atom_lmax[a]);
            int off_g = atom_offset[a];
            int off_l = G.offsets[ia];
            for (int L = 0; L < n_ch_a; ++L) {
                c64* x_row = X + static_cast<size_t>(off_g + L) * q;
                for (int c = 0; c < q; ++c) {
                    x_row[c] += omega * rhs_colmajor[static_cast<size_t>(c) * gd + off_l + L];
                }
            }
        }
    };

    for (int gi = 0; gi < n_groups; ++gi) update_group(groups[gi]);
    if (symmetric_sgs && n_groups > 1) {
        for (int gi = n_groups - 2; gi >= 0; --gi) update_group(groups[gi]);
    }
}

// ============================================================================
// Rehr-Albers Local Mode Builder for 3D DAG Edge-DP
// ============================================================================
struct DagRaMode {
    int mu = 0;
    int abs_mu = 0;
    int k_idx = 0;
};

std::vector<DagRaMode> build_dag_ra_modes(int nu) {
    std::vector<DagRaMode> modes;
    modes.reserve(ra_n_lambda(nu));
    for (int abs_mu = 0; abs_mu <= nu; ++abs_mu) {
        int n_k = (nu - abs_mu) / 2 + 1;
        for (int k = 0; k < n_k; ++k) {
            if (abs_mu == 0) {
                modes.push_back({0, 0, k});
            } else {
                modes.push_back({abs_mu, abs_mu, k});
                modes.push_back({-abs_mu, abs_mu, k});
            }
        }
    }
    return modes;
}

void build_dag_ra_radial_modes(int l_max,
                               int nu,
                               c64 k_tilde,
                               const std::vector<double>& unique_r,
                               const std::vector<double>& w_l,
                               const std::vector<DagRaMode>& modes,
                               std::vector<c64>& u_out,
                               std::vector<c64>& v_out) {
    int n_r = static_cast<int>(unique_r.size());
    int n_lam = static_cast<int>(modes.size());
    int dim_l = l_max + 1;
    u_out.assign(static_cast<size_t>(n_r) * dim_l * n_lam, c64(0.0, 0.0));
    v_out.assign(static_cast<size_t>(n_r) * dim_l * n_lam, c64(0.0, 0.0));
    if (n_r == 0) return;

    int m_lim = std::min(nu, l_max);
    // Precompute gaunt weights per abs_mu once
    struct GauntEnt {
        int l, lp, lpp, ph;
        double w;
    };
    std::vector<std::vector<GauntEnt>> g_by_m(m_lim + 1);
    for (int m = 0; m <= m_lim; ++m) {
        double pref_m = (m & 1) ? -1.0 : 1.0;
        for (int l = m; l <= l_max; ++l) {
            for (int lp = m; lp <= l_max; ++lp) {
                double pref = std::sqrt(static_cast<double>(2 * l + 1) * static_cast<double>(2 * lp + 1));
                for (int lpp = std::abs(l - lp); lpp <= l + lp; lpp += 2) {
                    double g0 = math::wigner_3j_000(lp, l, lpp);
                    if (g0 == 0.0) continue;
                    double gm = (m == 0) ? g0 : math::wigner_3j(lp, l, lpp, -m, m, 0);
                    if (gm == 0.0) continue;
                    double w = pref_m * static_cast<double>(2 * lpp + 1) * pref * g0 * gm;
                    int ph = (l - lp + lpp + 4 * l_max) & 3;
                    g_by_m[m].push_back({l, lp, lpp, ph, w});
                }
            }
        }
    }

    std::vector<int> kmax_of_m(m_lim + 1, 0);
    for (const auto& md : modes) {
        if (md.abs_mu <= m_lim) kmax_of_m[md.abs_mu] = std::max(kmax_of_m[md.abs_mu], md.k_idx + 1);
    }

    parallel_for(0, n_r, [&](int ir) {
        SingleThreadBlasGuard blas_guard;
        std::vector<c64> h_buf(2 * l_max + 1);
        math::sph_hankel1_array(2 * l_max, k_tilde * unique_r[ir], h_buf.data());
        c64* u_r = u_out.data() + static_cast<size_t>(ir) * dim_l * n_lam;
        c64* v_r = v_out.data() + static_cast<size_t>(ir) * dim_l * n_lam;

        for (int am = 0; am <= m_lim; ++am) {
            int n_keep = kmax_of_m[am];
            if (n_keep <= 0) continue;
            int n_sub = l_max - am + 1;
            n_keep = std::min(n_keep, n_sub);
            std::vector<c64> M(static_cast<size_t>(n_sub) * n_sub, c64(0.0, 0.0));
            for (const auto& ge : g_by_m[am]) {
                c64 term = math::pow_i(ge.ph) * h_buf[ge.lpp] * ge.w;
                M[static_cast<size_t>(ge.lp - am) * n_sub + (ge.l - am)] += term;
            }
            for (int l = am; l <= l_max; ++l) {
                for (int lp = am; lp <= l_max; ++lp) {
                    M[static_cast<size_t>(lp - am) * n_sub + (l - am)] *= (w_l[l] * w_l[lp]);
                }
            }
            std::vector<double> S(n_sub, 0.0);
            std::vector<c64> U(static_cast<size_t>(n_sub) * n_sub);
            std::vector<c64> VT(static_cast<size_t>(n_sub) * n_sub);
            std::vector<double> rwork(5 * n_sub, 0.0);
            const char job = 'A';
            int lwork = -1, info = 0;
            c64 wq(0.0, 0.0);
            zgesvd_(&job, &job, &n_sub, &n_sub, M.data(), &n_sub, S.data(),
                    U.data(), &n_sub, VT.data(), &n_sub, &wq, &lwork, rwork.data(), &info);
            lwork = std::max(1, static_cast<int>(wq.real()) + 1);
            std::vector<c64> work(lwork);
            zgesvd_(&job, &job, &n_sub, &n_sub, M.data(), &n_sub, S.data(),
                    U.data(), &n_sub, VT.data(), &n_sub, work.data(), &lwork, rwork.data(), &info);
            if (info != 0) continue;

            for (int lam = 0; lam < n_lam; ++lam) {
                if (modes[lam].abs_mu != am || modes[lam].k_idx >= n_keep) continue;
                int kk = modes[lam].k_idx;
                double sqs = std::sqrt(std::max(0.0, S[kk]));
                for (int l = am; l <= l_max; ++l) {
                    double inv_wl = (w_l[l] > 0.0) ? (1.0 / w_l[l]) : 0.0;
                    u_r[l * n_lam + lam] = U[static_cast<size_t>(kk) * n_sub + (l - am)] * (sqs * inv_wl);
                    v_r[l * n_lam + lam] = VT[static_cast<size_t>(l - am) * n_sub + kk] * (sqs * inv_wl);
                }
            }
        }
    }, 2);
}

// Evaluates exact Wigner-d lookup with thread-local cache (prevents OpenMP races
// noted in #255 for DJMN2 while reusing repeated polar angles across DAG edges).
const double* get_cached_wigner_d_ptr(const RTRPlan& plan,
                                      int theta_idx,
                                      int d_stride) {
    struct ThreadCache {
        const RTRPlan* plan_ptr = nullptr;
        int n_unique = 0;
        std::unordered_map<int, const double*> ptr_map;
    };
    thread_local ThreadCache cache;
    if (cache.plan_ptr != &plan || cache.n_unique != plan.n_unique_theta) {
        cache.plan_ptr = &plan;
        cache.n_unique = plan.n_unique_theta;
        cache.ptr_map.clear();
    }
    auto it = cache.ptr_map.find(theta_idx);
    if (it != cache.ptr_map.end()) return it->second;
    const double* ptr = plan.d_tables_f64.data() + static_cast<size_t>(theta_idx) * d_stride;
    cache.ptr_map.emplace(theta_idx, ptr);
    return ptr;
}

// Helper for single-atom barrier evaluation matching post.cpp
c64 eval_edge_barrier_local(double E_ext_eV,
                            double theta_ext_rad,
                            double V0_eV,
                            double V_MT0_eV,
                            const PostConfig& post_cfg) {
    return eval_smooth_barrier_1d(E_ext_eV, theta_ext_rad, V0_eV, V_MT0_eV, post_cfg, nullptr, nullptr);
}

// Helper to apply one edge G^0_{ab} (Rehr-Albers factorized) onto X_b -> accumulate into acc_a
void accum_ra_edge(const RTRPlan& plan,
                   int e,
                   int la_max,
                   int lb_max,
                   int m_lim,
                   int d_stride,
                   int n_lam,
                   int r_stride,
                   int q_rhs,
                   const std::vector<c64>& u_modes,
                   const std::vector<c64>& v_modes,
                   const std::vector<std::vector<int>>& lams_of_mu,
                   const c64* X_b,
                   c64* acc_a,
                   std::vector<c64>& x_rot,
                   std::vector<c64>& v_tilde,
                   std::vector<c64>& s_lam,
                   std::vector<c64>& w_tilde,
                   std::vector<c64>& exp_pos) {
    float wf = plan.taper_weights[e];
    if (wf == 0.0f) return;
    const double* d_tab = get_cached_wigner_d_ptr(plan, plan.theta_idx[e], d_stride);
    const c64* u_rad = u_modes.data() + static_cast<size_t>(plan.r_idx[e]) * r_stride;
    const c64* v_rad = v_modes.data() + static_cast<size_t>(plan.r_idx[e]) * r_stride;
    double phi = plan.phi_f64[e];
    int l_rot = std::max(la_max, lb_max);
    for (int m = -l_rot; m <= l_rot; ++m) {
        double ang = static_cast<double>(m) * phi;
        exp_pos[m + l_rot] = c64(std::cos(ang), std::sin(ang));
    }

    for (int l = 0; l <= lb_max; ++l) {
        int L0 = l * l;
        for (int mp = -l; mp <= l; ++mp) {
            c64 ep = exp_pos[mp + l_rot];
            const c64* src = X_b + static_cast<size_t>(L0 + (mp + l)) * q_rhs;
            c64* dst = x_rot.data() + static_cast<size_t>(L0 + (mp + l)) * q_rhs;
            for (int k = 0; k < q_rhs; ++k) dst[k] = src[k] * ep;
        }
    }

    int mu_lim_b = std::min(m_lim, lb_max);
    std::fill(s_lam.begin(), s_lam.end(), c64(0.0, 0.0));
    std::fill(w_tilde.begin(), w_tilde.end(), c64(0.0, 0.0));

    for (int mu = -mu_lim_b; mu <= mu_lim_b; ++mu) {
        int am = std::abs(mu);
        for (int lp = am; lp <= lb_max; ++lp) {
            const double* d_blk = d_tab + math::wigner_d_offset(lp);
            int dim = 2 * lp + 1;
            int L0 = lp * lp;
            c64* vt = v_tilde.data() + static_cast<size_t>(lp) * q_rhs;
            std::fill_n(vt, q_rhs, c64(0.0, 0.0));
            for (int mp_off = 0; mp_off < dim; ++mp_off) {
                double dv = d_blk[mp_off * dim + (mu + lp)];
                const c64* xr = x_rot.data() + static_cast<size_t>(L0 + mp_off) * q_rhs;
                for (int k = 0; k < q_rhs; ++k) vt[k] += xr[k] * dv;
            }
        }
        const auto& lams = lams_of_mu[mu + m_lim];
        for (int lam : lams) {
            c64* sl = s_lam.data() + static_cast<size_t>(lam) * q_rhs;
            for (int lp = am; lp <= lb_max; ++lp) {
                c64 vr = v_rad[lp * n_lam + lam];
                const c64* vt = v_tilde.data() + static_cast<size_t>(lp) * q_rhs;
                for (int k = 0; k < q_rhs; ++k) sl[k] += vr * vt[k];
            }
            for (int l = am; l <= la_max; ++l) {
                c64 ur = u_rad[l * n_lam + lam];
                c64* wt = w_tilde.data() + (static_cast<size_t>(l) * (2 * m_lim + 1) + (mu + m_lim)) * q_rhs;
                for (int k = 0; k < q_rhs; ++k) wt[k] += ur * sl[k];
            }
        }
    }

    double wt_f = static_cast<double>(wf);
    for (int l = 0; l <= la_max; ++l) {
        const double* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L0 = l * l;
        int mu_l = std::min(m_lim, l);
        for (int m = -l; m <= l; ++m) {
            int L = L0 + (m + l);
            c64 untwist = std::conj(exp_pos[m + l_rot]) * wt_f;
            const double* d_row = d_blk + (m + l) * dim;
            c64* out = acc_a + static_cast<size_t>(L) * q_rhs;
            for (int mu = -mu_l; mu <= mu_l; ++mu) {
                double dv = d_row[mu + l];
                c64 sc_u = untwist * dv;
                const c64* wt = w_tilde.data() + (static_cast<size_t>(l) * (2 * m_lim + 1) + (mu + m_lim)) * q_rhs;
                for (int k = 0; k < q_rhs; ++k) out[k] += sc_u * wt[k];
            }
        }
    }
}

// Helper to apply polarization contraction onto an EdgeDPResult
void finalize_edgedp_post(const ClusterSpec& cluster,
                          const InitialStateSpec& init_state,
                          const TMatrixTable& tmat,
                          int energy_idx,
                          const DetectorGrid& grid,
                          const PostConfig& post_cfg,
                          const std::vector<uint8_t>& valid,
                          const std::vector<double>& cos_int,
                          double V_snell,
                          bool use_cartesian_pol,
                          int q_rhs,
                          int n_orders,
                          const PropagatorConfig& prop_cfg,
                          EdgeDPResult& result) {
    int n_angles = grid.size();
    double E_ext_eV = tmat.energies_ext_eV[energy_idx];
    size_t ord_stride = static_cast<size_t>(n_angles) * q_rhs;

    int l_c = init_state.l_core;
    int n_mi = 2 * l_c + 1;
    std::vector<int8_t> dip_p;
    std::vector<double> dip_g;
    if (!use_cartesian_pol) {
        dip_p.assign(static_cast<size_t>(n_mi) * q_rhs, 99);
        dip_g.assign(static_cast<size_t>(n_mi) * q_rhs, 0.0);
        double pref = std::sqrt(FOUR_PI / 3.0);
        for (int im = 0; im < n_mi; ++im) {
            int m_i = im - l_c;
            for (int ku = 0; ku < q_rhs; ++ku) {
                int lf = 0, mf = 0;
                dipole_col_to_lm(l_c, ku, lf, mf);
                int pv = mf - m_i;
                if (pv >= -1 && pv <= 1) {
                    dip_p[static_cast<size_t>(im) * q_rhs + ku] = static_cast<int8_t>(pv);
                    dip_g[static_cast<size_t>(im) * q_rhs + ku] = pref * math::gaunt_coeff(lf, mf, l_c, m_i, 1, pv);
                }
            }
        }
    }

    int extrap_mode = prop_cfg.edgedp_extrap_mode;
    bool use_vec_extrap = (extrap_mode == 2 || extrap_mode == 3) && n_orders >= 4;
    std::vector<c64> vec_extrap;
    std::vector<int> angle_slot;
    bool vec_ok = false;
    if (use_vec_extrap) {
        angle_slot.assign(n_angles, -1);
        int n_valid = 0;
        for (int p = 0; p < n_angles; ++p) {
            if (valid[p]) angle_slot[p] = n_valid++;
        }
        int vec_len = n_valid * q_rhs;
        int n_ms = n_orders - 1;
        if (vec_len > 0 && n_ms >= 3) {
            std::vector<c64> seq(static_cast<size_t>(n_ms) * vec_len, c64(0.0, 0.0));
            for (int p = 0; p < n_angles; ++p) {
                int slot = angle_slot[p];
                if (slot < 0) continue;
                for (int ku = 0; ku < q_rhs; ++ku) {
                    const c64* base = result.order_amps.data() + static_cast<size_t>(p) * q_rhs + ku;
                    c64 acc(0.0, 0.0);
                    int col = slot * q_rhs + ku;
                    for (int k = 0; k < n_ms; ++k) {
                        acc += base[static_cast<size_t>(k + 1) * ord_stride];
                        seq[static_cast<size_t>(k) * vec_len + col] = acc;
                    }
                }
            }
            vec_ok = extrapolate_vector_mpe_rre(seq.data(), n_ms, vec_len, extrap_mode, vec_extrap, nullptr);
        }
    }

    parallel_for(0, n_angles, [&](int p) {
        if (!valid[p]) return;
        std::vector<c64> psi(q_rhs, c64(0.0, 0.0)), psi0(q_rhs, c64(0.0, 0.0));
        for (int ku = 0; ku < q_rhs; ++ku) {
            const c64* base = result.order_amps.data() + static_cast<size_t>(p) * q_rhs + ku;
            psi0[ku] = base[0];
            if (vec_ok) {
                psi[ku] = base[0] + vec_extrap[angle_slot[p] * q_rhs + ku];
            } else {
                c64 acc(0.0, 0.0);
                for (int ord = 0; ord < n_orders; ++ord) acc += base[static_cast<size_t>(ord) * ord_stride];
                psi[ku] = acc;
            }
        }
        if (post_cfg.store_detector_amps) {
            std::copy_n(psi.data(), q_rhs, result.post.detector_amps.data() + static_cast<size_t>(p) * q_rhs);
        }

        double th_rad = grid.theta_ext_deg[p] * DEG2RAD;
        double ph_rad = grid.phi_ext_deg[p] * DEG2RAD;
        c64 eps1[3], eps2[3];
        int n_pol = 1;
        compute_polarization_vectors(post_cfg, th_rad, ph_rad, eps1, eps2, n_pol);

        double s_I = 0.0, s_I0 = 0.0;
        if (use_cartesian_pol) {
            for (int ip = 0; ip < n_pol; ++ip) {
                const c64* eps = (ip == 0) ? eps1 : eps2;
                c64 a = eps[0] * psi[0] + eps[1] * psi[1] + eps[2] * psi[2];
                c64 a0 = eps[0] * psi0[0] + eps[1] * psi0[1] + eps[2] * psi0[2];
                s_I += std::norm(a);
                s_I0 += std::norm(a0);
            }
        } else {
            constexpr double inv_rt2 = 0.70710678118654752440;
            for (int ip = 0; ip < n_pol; ++ip) {
                const c64* eps = (ip == 0) ? eps1 : eps2;
                c64 e_sph[3];
                e_sph[0] = c64(eps[0].real() - eps[1].imag(), eps[0].imag() + eps[1].real()) * inv_rt2;
                e_sph[1] = eps[2];
                e_sph[2] = c64(-eps[0].real() - eps[1].imag(), -eps[0].imag() + eps[1].real()) * inv_rt2;
                for (int im = 0; im < n_mi; ++im) {
                    c64 a_tot(0.0, 0.0), a_dir(0.0, 0.0);
                    size_t base = static_cast<size_t>(im) * q_rhs;
                    for (int ku = 0; ku < q_rhs; ++ku) {
                        int pv = dip_p[base + ku];
                        double gp = dip_g[base + ku];
                        if (gp == 0.0) continue;
                        c64 w = e_sph[pv + 1] * gp;
                        a_tot += w * psi[ku];
                        a_dir += w * psi0[ku];
                    }
                    s_I += std::norm(a_tot);
                    s_I0 += std::norm(a_dir);
                }
            }
        }

        double inv_npol = 1.0 / static_cast<double>(n_pol);
        double Iv = s_I * inv_npol;
        double I0v = s_I0 * inv_npol;
        if (post_cfg.apply_snell_jacobian) {
            double jac = compute_snell_jacobian(th_rad, cos_int[p], E_ext_eV, V_snell);
            Iv *= jac;
            I0v *= jac;
        }
        result.post.intensity[p] = Iv;
        result.post.intensity_direct[p] = I0v;
        result.post.chi[p] = (I0v > 1e-300) ? ((Iv - I0v) / I0v) : 0.0;
    }, 4);

    if (post_cfg.store_per_emitter && init_state.coherent_terms.empty()) {
        result.post.per_emitter_intensity = result.post.intensity;
    }
    (void)cluster;
}

} // namespace

// ============================================================================
// 1. Vector Extrapolation: Wynn-epsilon (1), MPE (2), and RRE (3)
// ============================================================================
bool extrapolate_vector_mpe_rre(const c64* seq,
                                int n_terms,
                                int vec_len,
                                int mode,
                                std::vector<c64>& out,
                                double* cond_est) {
    if (cond_est != nullptr) *cond_est = 1.0;
    if (seq == nullptr || vec_len <= 0 || n_terms <= 0) {
        out.clear();
        return false;
    }

    auto copy_last = [&]() {
        out.resize(vec_len);
        std::copy_n(seq + static_cast<size_t>(n_terms - 1) * vec_len, vec_len, out.data());
    };

    if (n_terms < 3 || (mode != 1 && mode != 2 && mode != 3)) {
        copy_last();
        return false;
    }

    // Mode 1: Vector Wynn-epsilon via Samelson inverse v^{-1} = conj(v) / ||v||^2
    if (mode == 1) {
        int m = n_terms;
        std::vector<std::vector<c64>> e_prev(m + 1, std::vector<c64>(vec_len, c64(0.0, 0.0)));
        std::vector<std::vector<c64>> e_curr(m);
        for (int i = 0; i < m; ++i) {
            e_curr[i].assign(seq + static_cast<size_t>(i) * vec_len,
                             seq + static_cast<size_t>(i + 1) * vec_len);
        }
        std::vector<c64> best = e_curr.back();
        bool any_update = false;

        for (int col = 1; col < m; ++col) {
            int next_len = m - col;
            std::vector<std::vector<c64>> e_next(next_len, std::vector<c64>(vec_len));
            bool breakdown = false;
            for (int i = 0; i < next_len; ++i) {
                double n2 = 0.0;
                for (int r = 0; r < vec_len; ++r) {
                    n2 += std::norm(e_curr[i + 1][r] - e_curr[i][r]);
                }
                if (n2 < 1e-60 || !std::isfinite(n2)) {
                    breakdown = true;
                    break;
                }
                double inv_n2 = 1.0 / n2;
                for (int r = 0; r < vec_len; ++r) {
                    c64 diff = e_curr[i + 1][r] - e_curr[i][r];
                    c64 pv = (col == 1) ? c64(0.0, 0.0) : e_prev[i + 1][r];
                    e_next[i][r] = pv + std::conj(diff) * inv_n2;
                }
            }
            if (breakdown) break;
            if ((col & 1) == 0 && next_len > 0) {
                bool finite = true;
                for (int r = 0; r < vec_len; ++r) {
                    if (!std::isfinite(e_next.back()[r].real()) || !std::isfinite(e_next.back()[r].imag())) {
                        finite = false;
                        break;
                    }
                }
                if (finite) {
                    best = e_next.back();
                    any_update = true;
                }
            }
            e_prev.swap(e_curr);
            e_curr.swap(e_next);
        }
        out = std::move(best);
        return any_update;
    }

    // Shared differences U_j = S_{j+1} - S_j for j = 0 .. n_terms - 2
    int m = n_terms - 1;
    int k = m - 1; // Number of LS columns (>= 1 since n_terms >= 3)
    auto get_S = [&](int j, int r) -> c64 {
        return seq[static_cast<size_t>(j) * vec_len + r];
    };

    if (mode == 2) {
        // Shared-denominator Vector MPE (Sidi 1988, 2017):
        //   min_{c_0..c_{k-1}} || sum_{j=0}^{k-1} c_j U_j + U_k ||_2
        //   gamma_j = c_j / sum_i c_i (c_k = 1),  S_MPE = sum_{j=0}^k gamma_j S_j
        std::vector<c64> A(static_cast<size_t>(vec_len) * k);
        std::vector<c64> b(vec_len);
        for (int j = 0; j < k; ++j) {
            c64* col = A.data() + static_cast<size_t>(j) * vec_len;
            for (int r = 0; r < vec_len; ++r) col[r] = get_S(j + 1, r) - get_S(j, r);
        }
        for (int r = 0; r < vec_len; ++r) b[r] = -(get_S(k + 1, r) - get_S(k, r));

        std::vector<c64> c_ls;
        if (!svd_lstsq_c64(vec_len, k, A, b, 1e-12, c_ls, cond_est)) {
            copy_last();
            return false;
        }
        c64 sum_c(1.0, 0.0);
        for (int j = 0; j < k; ++j) sum_c += c_ls[j];
        if (std::abs(sum_c) < 1e-14 || !std::isfinite(sum_c.real()) || !std::isfinite(sum_c.imag())) {
            copy_last();
            return false;
        }
        out.assign(vec_len, c64(0.0, 0.0));
        c64 inv_sum = c64(1.0, 0.0) / sum_c;
        for (int j = 0; j < k; ++j) {
            c64 gam = c_ls[j] * inv_sum;
            for (int r = 0; r < vec_len; ++r) out[r] += gam * get_S(j, r);
        }
        for (int r = 0; r < vec_len; ++r) out[r] += inv_sum * get_S(k, r);
    } else {
        // Shared-denominator Vector RRE (Sidi 1988, 2017):
        //   V_j = U_{j+1} - U_j,  min_a || V a + U_0 ||_2
        //   S_RRE = S_0 + sum_{j=0}^{k-1} a_j U_j
        std::vector<c64> V(static_cast<size_t>(vec_len) * k);
        std::vector<c64> b(vec_len);
        for (int r = 0; r < vec_len; ++r) b[r] = -(get_S(1, r) - get_S(0, r));
        for (int j = 0; j < k; ++j) {
            c64* col = V.data() + static_cast<size_t>(j) * vec_len;
            for (int r = 0; r < vec_len; ++r) {
                c64 u_j = get_S(j + 1, r) - get_S(j, r);
                c64 u_jp1 = get_S(j + 2, r) - get_S(j + 1, r);
                col[r] = u_jp1 - u_j;
            }
        }
        std::vector<c64> a_ls;
        if (!svd_lstsq_c64(vec_len, k, V, b, 1e-12, a_ls, cond_est)) {
            copy_last();
            return false;
        }
        out.resize(vec_len);
        for (int r = 0; r < vec_len; ++r) out[r] = get_S(0, r);
        for (int j = 0; j < k; ++j) {
            c64 aj = a_ls[j];
            for (int r = 0; r < vec_len; ++r) {
                out[r] += aj * (get_S(j + 1, r) - get_S(j, r));
            }
        }
    }

    for (int r = 0; r < vec_len; ++r) {
        if (!std::isfinite(out[r].real()) || !std::isfinite(out[r].imag())) {
            copy_last();
            return false;
        }
    }
    return true;
}

// ============================================================================
// 2. Outward Geometry-Grouped Domain-Block GS/SSOR Sweep
// ============================================================================
SolverOutput solve_outward_sweep_cpu(const ClusterSpec& cluster,
                                     const RTRPlan* rtr_plan,
                                     const FmmPlan* fmm_plan,
                                     const TMatrixTable& tmat,
                                     int energy_idx,
                                     const c64* B,
                                     int q_rhs,
                                     const SolverConfig& cfg,
                                     bool adjoint_transpose,
                                     const c64* X_init) {
    auto t0_total = std::chrono::steady_clock::now();
    SolverOutput out;
    out.n_atoms = cluster.n_atoms();
    out.n_dim = resolve_n_dim(cluster, rtr_plan, fmm_plan);
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;

    if (out.n_dim <= 0 || q_rhs <= 0) {
        out.timings.method_used = "OutwardSweep";
        return out;
    }

    std::vector<int> lmax_fb, off_fb;
    const auto& atom_lmax = resolve_atom_lmax(cluster, rtr_plan, fmm_plan, lmax_fb);
    const auto& atom_offset = resolve_atom_offset(cluster, rtr_plan, fmm_plan, off_fb);
    std::vector<c64> t_diag;
    extract_t_diag(cluster, atom_lmax, atom_offset, tmat, energy_idx, cfg.thermal_tmatrix, t_diag);

    size_t total = static_cast<size_t>(out.n_dim) * q_rhs;
    out.C_total.assign(total, c64(0.0, 0.0));
    out.C_direct.assign(B, B + total);
    if (X_init != nullptr) {
        std::copy_n(X_init, total, out.C_total.data());
    } else {
        std::copy_n(B, total, out.C_total.data());
    }

    auto t0_pre = std::chrono::steady_clock::now();
    auto groups = build_outward_group_blocks(cluster, rtr_plan, fmm_plan, atom_lmax, atom_offset,
                                             t_diag, cfg.sweep_group_size, adjoint_transpose);
    out.timings.preconditioner_ms = elapsed_ms(t0_pre);

    auto t0_solve = std::chrono::steady_clock::now();
    std::vector<c64> AX_buf(total), tmp_buf(total);
    double omega = (cfg.sweep_omega > 0.0) ? cfg.sweep_omega : 1.0;
    int max_sweeps = std::max(1, cfg.sweep_max_order);
    double rel_res = compute_rel_residual_mat(rtr_plan, fmm_plan, t_diag, B, out.C_total.data(),
                                              out.n_dim, q_rhs, adjoint_transpose, AX_buf, tmp_buf);
    int it = 0;
    for (; it < max_sweeps && rel_res > cfg.tol; ++it) {
        apply_outward_sweep_step(groups, rtr_plan, fmm_plan, atom_lmax, atom_offset, t_diag,
                                 B, out.C_total.data(), out.n_dim, q_rhs, omega,
                                 cfg.dag_symmetric_sgs, adjoint_transpose, AX_buf, tmp_buf);
        rel_res = compute_rel_residual_mat(rtr_plan, fmm_plan, t_diag, B, out.C_total.data(),
                                           out.n_dim, q_rhs, adjoint_transpose, AX_buf, tmp_buf);
    }

    out.timings.solve_ms = elapsed_ms(t0_solve);
    out.timings.total_ms = elapsed_ms(t0_total);
    out.timings.iterations = it;
    out.timings.final_rel_residual = rel_res;
    out.timings.method_used = "OutwardSweep";
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = (fmm_plan != nullptr) ? "FMM" : "PairRTR";
    out.timings.host_rss_mib = current_host_rss_mib();
    out.certificate.krylov_rel_residual = rel_res;
    out.certificate.total_estimated_bound = rel_res;
    if (fmm_plan != nullptr) out.certificate.fmm_multipole_bound = fmm_plan->multipole_error_bound;
    return out;
}

// ============================================================================
// 3. Outward Domain-Block Sweep Preconditioned Restarted FGMRES (CGS2)
// ============================================================================
SolverOutput solve_fgmres_sweep_cpu(const ClusterSpec& cluster,
                                    const RTRPlan* rtr_plan,
                                    const FmmPlan* fmm_plan,
                                    const TMatrixTable& tmat,
                                    int energy_idx,
                                    const c64* B,
                                    int q_rhs,
                                    const SolverConfig& cfg,
                                    bool adjoint_transpose,
                                    const c64* X_init) {
    auto t0_total = std::chrono::steady_clock::now();
    SolverOutput out;
    out.n_atoms = cluster.n_atoms();
    out.n_dim = resolve_n_dim(cluster, rtr_plan, fmm_plan);
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;

    if (out.n_dim <= 0 || q_rhs <= 0) {
        out.timings.method_used = "FGMRES_Sweep";
        return out;
    }

    const int n_dim = out.n_dim;
    const size_t total = static_cast<size_t>(n_dim) * q_rhs;
    std::vector<int> lmax_fb, off_fb;
    const auto& atom_lmax = resolve_atom_lmax(cluster, rtr_plan, fmm_plan, lmax_fb);
    const auto& atom_offset = resolve_atom_offset(cluster, rtr_plan, fmm_plan, off_fb);
    std::vector<c64> t_diag;
    extract_t_diag(cluster, atom_lmax, atom_offset, tmat, energy_idx, cfg.thermal_tmatrix, t_diag);

    out.C_total.assign(total, c64(0.0, 0.0));
    out.C_direct.assign(B, B + total);
    if (X_init != nullptr) std::copy_n(X_init, total, out.C_total.data());

    auto t0_pre = std::chrono::steady_clock::now();
    auto groups = build_outward_group_blocks(cluster, rtr_plan, fmm_plan, atom_lmax, atom_offset,
                                             t_diag, cfg.sweep_group_size, adjoint_transpose);
    out.timings.preconditioner_ms = elapsed_ms(t0_pre);

    auto t0_solve = std::chrono::steady_clock::now();
    const int m_restart = std::max(1, std::min(cfg.gmres_restart, std::max(1, n_dim)));
    const int max_iters = std::max(1, cfg.max_iters);
    const double omega = (cfg.sweep_omega > 0.0) ? cfg.sweep_omega : 1.0;

    int max_col_iters = 0;
    int total_cycles = 0;
    std::vector<c64> tmp_buf(n_dim), ax_buf(n_dim);
    std::vector<c64> b_col(n_dim), x_col(n_dim), r_col(n_dim);
    std::vector<c64> V(static_cast<size_t>(m_restart + 1) * n_dim);
    std::vector<c64> Z(static_cast<size_t>(m_restart) * n_dim);
    std::vector<c64> H(static_cast<size_t>(m_restart + 1) * m_restart);
    std::vector<c64> g(m_restart + 1);
    std::vector<c64> cs(m_restart), sn(m_restart);

    for (int col = 0; col < q_rhs; ++col) {
        for (int i = 0; i < n_dim; ++i) {
            b_col[i] = B[static_cast<size_t>(i) * q_rhs + col];
            x_col[i] = out.C_total[static_cast<size_t>(i) * q_rhs + col];
        }
        double b_norm = frob_norm(b_col.data(), n_dim);
        if (b_norm < 1e-300) {
            for (int i = 0; i < n_dim; ++i) out.C_total[static_cast<size_t>(i) * q_rhs + col] = c64(0.0, 0.0);
            continue;
        }
        if (cfg.use_r0_start && X_init == nullptr) {
            apply_r0_start_col(rtr_plan, fmm_plan, t_diag, b_col.data(), x_col.data(),
                               n_dim, adjoint_transpose, tmp_buf);
        }

        int col_iters = 0;
        while (col_iters < max_iters) {
            apply_A_op(rtr_plan, fmm_plan, t_diag, x_col.data(), r_col.data(),
                       n_dim, 1, adjoint_transpose, tmp_buf);
            for (int i = 0; i < n_dim; ++i) r_col[i] = b_col[i] - r_col[i];
            double beta = frob_norm(r_col.data(), n_dim);
            if (beta / b_norm <= cfg.tol) break;

            ++total_cycles;
            double inv_beta = 1.0 / beta;
            for (int i = 0; i < n_dim; ++i) V[i] = r_col[i] * inv_beta;
            std::fill(H.begin(), H.end(), c64(0.0, 0.0));
            std::fill(g.begin(), g.end(), c64(0.0, 0.0));
            g[0] = c64(beta, 0.0);

            int k_used = 0;
            for (int j = 0; j < m_restart && col_iters < max_iters; ++j) {
                ++col_iters;
                k_used = j + 1;

                // Right preconditioner z_j = M_sweep^{-1} v_j (1 outward GS/SGS sweep from 0)
                c64* vj = V.data() + static_cast<size_t>(j) * n_dim;
                c64* zj = Z.data() + static_cast<size_t>(j) * n_dim;
                std::fill_n(zj, n_dim, c64(0.0, 0.0));
                apply_outward_sweep_step(groups, rtr_plan, fmm_plan, atom_lmax, atom_offset,
                                         t_diag, vj, zj, n_dim, 1, omega,
                                         true, adjoint_transpose, ax_buf, tmp_buf);

                c64* w = V.data() + static_cast<size_t>(j + 1) * n_dim;
                apply_A_op(rtr_plan, fmm_plan, t_diag, zj, w, n_dim, 1, adjoint_transpose, tmp_buf);

                // CGS2 orthogonalization
                for (int pass = 0; pass < 2; ++pass) {
                    for (int i = 0; i <= j; ++i) {
                        const c64* vi = V.data() + static_cast<size_t>(i) * n_dim;
                        c64 h_ij(0.0, 0.0);
                        for (int r = 0; r < n_dim; ++r) h_ij += std::conj(vi[r]) * w[r];
                        H[static_cast<size_t>(j) * (m_restart + 1) + i] += h_ij;
                        for (int r = 0; r < n_dim; ++r) w[r] -= h_ij * vi[r];
                    }
                }
                double h_next = frob_norm(w, n_dim);
                H[static_cast<size_t>(j) * (m_restart + 1) + (j + 1)] = c64(h_next, 0.0);
                if (h_next > 1e-14) {
                    double inv_h = 1.0 / h_next;
                    for (int r = 0; r < n_dim; ++r) w[r] *= inv_h;
                }

                // Givens rotations
                c64* hcol = H.data() + static_cast<size_t>(j) * (m_restart + 1);
                for (int i = 0; i < j; ++i) {
                    c64 temp = std::conj(cs[i]) * hcol[i] + std::conj(sn[i]) * hcol[i + 1];
                    hcol[i + 1] = -sn[i] * hcol[i] + cs[i] * hcol[i + 1];
                    hcol[i] = temp;
                }
                c64 a = hcol[j];
                c64 b = hcol[j + 1];
                double r_ab = std::hypot(std::abs(a), std::abs(b));
                if (r_ab < 1e-300) {
                    cs[j] = c64(1.0, 0.0);
                    sn[j] = c64(0.0, 0.0);
                } else {
                    cs[j] = a / r_ab;
                    sn[j] = b / r_ab;
                }
                hcol[j] = std::conj(cs[j]) * a + std::conj(sn[j]) * b;
                hcol[j + 1] = c64(0.0, 0.0);
                c64 g_new = -sn[j] * g[j];
                g[j] = std::conj(cs[j]) * g[j];
                g[j + 1] = g_new;

                if (std::abs(g[j + 1]) / b_norm <= cfg.tol || h_next <= 1e-14) break;
            }

            // Back-substitute upper-triangular H y = g
            std::vector<c64> y(k_used, c64(0.0, 0.0));
            for (int i = k_used - 1; i >= 0; --i) {
                c64 s = g[i];
                for (int j = i + 1; j < k_used; ++j) {
                    s -= H[static_cast<size_t>(j) * (m_restart + 1) + i] * y[j];
                }
                c64 diag = H[static_cast<size_t>(i) * (m_restart + 1) + i];
                y[i] = (std::abs(diag) > 1e-300) ? (s / diag) : c64(0.0, 0.0);
            }
            for (int j = 0; j < k_used; ++j) {
                const c64* zj = Z.data() + static_cast<size_t>(j) * n_dim;
                c64 yj = y[j];
                for (int r = 0; r < n_dim; ++r) x_col[r] += yj * zj[r];
            }
        }

        max_col_iters = std::max(max_col_iters, col_iters);
        for (int i = 0; i < n_dim; ++i) out.C_total[static_cast<size_t>(i) * q_rhs + col] = x_col[i];
    }

    std::vector<c64> AX_all(total), tmp_all(total);
    double rel_res = compute_rel_residual_mat(rtr_plan, fmm_plan, t_diag, B, out.C_total.data(),
                                              n_dim, q_rhs, adjoint_transpose, AX_all, tmp_all);

    out.timings.solve_ms = elapsed_ms(t0_solve);
    out.timings.total_ms = elapsed_ms(t0_total);
    out.timings.iterations = max_col_iters;
    out.timings.restart_cycles = total_cycles;
    out.timings.final_rel_residual = rel_res;
    out.timings.method_used = "FGMRES_Sweep";
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = (fmm_plan != nullptr) ? "FMM" : "PairRTR";
    out.timings.host_rss_mib = current_host_rss_mib();
    out.certificate.krylov_rel_residual = rel_res;
    out.certificate.total_estimated_bound = rel_res;
    if (fmm_plan != nullptr) out.certificate.fmm_multipole_bound = fmm_plan->multipole_error_bound;
    return out;
}

// ============================================================================
// 4. Arnoldi Ritz-Hull omega_opt Renormalized Series
// ============================================================================
SolverOutput solve_renorm_omega_cpu(const ClusterSpec& cluster,
                                    const RTRPlan* rtr_plan,
                                    const FmmPlan* fmm_plan,
                                    const TMatrixTable& tmat,
                                    int energy_idx,
                                    const c64* B,
                                    int q_rhs,
                                    const SolverConfig& cfg,
                                    bool adjoint_transpose,
                                    const c64* X_init) {
    auto t0_total = std::chrono::steady_clock::now();
    SolverOutput out;
    out.n_atoms = cluster.n_atoms();
    out.n_dim = resolve_n_dim(cluster, rtr_plan, fmm_plan);
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;

    if (out.n_dim <= 0 || q_rhs <= 0) {
        out.timings.method_used = "RenormSeries_Omega";
        return out;
    }

    const int n_dim = out.n_dim;
    const size_t total = static_cast<size_t>(n_dim) * q_rhs;
    std::vector<int> lmax_fb, off_fb;
    const auto& atom_lmax = resolve_atom_lmax(cluster, rtr_plan, fmm_plan, lmax_fb);
    const auto& atom_offset = resolve_atom_offset(cluster, rtr_plan, fmm_plan, off_fb);
    std::vector<c64> t_diag;
    extract_t_diag(cluster, atom_lmax, atom_offset, tmat, energy_idx, cfg.thermal_tmatrix, t_diag);
    for (int i = 0; i < n_dim; ++i) {
        if (!std::isfinite(t_diag[i].real()) || !std::isfinite(t_diag[i].imag())) {
            throw std::invalid_argument("solve_renorm_omega_cpu: non-finite t_diag entry");
        }
    }

    // Subnormal-safe per-column componentwise scaling: scale = max(max|re|, max|im|)
    std::vector<double> col_scale(q_rhs, 0.0);
    for (int r = 0; r < n_dim; ++r) {
        const c64* row = B + static_cast<size_t>(r) * q_rhs;
        for (int c = 0; c < q_rhs; ++c) {
            double re = row[c].real();
            double im = row[c].imag();
            if (!std::isfinite(re) || !std::isfinite(im)) {
                throw std::invalid_argument("solve_renorm_omega_cpu: non-finite RHS entry");
            }
            double ar = std::abs(re);
            double ai = std::abs(im);
            if (ar > col_scale[c]) col_scale[c] = ar;
            if (ai > col_scale[c]) col_scale[c] = ai;
        }
    }
    std::vector<c64> B_scaled(total, c64(0.0, 0.0));
    for (int r = 0; r < n_dim; ++r) {
        size_t off = static_cast<size_t>(r) * q_rhs;
        for (int c = 0; c < q_rhs; ++c) {
            double sc = col_scale[c];
            if (sc > 0.0) {
                B_scaled[off + c] = c64(B[off + c].real() / sc, B[off + c].imag() / sc);
            }
        }
    }

    auto t0_pre = std::chrono::steady_clock::now();
    // Build m-step Arnoldi decomposition on K = I - A to obtain Ritz spectrum of K
    int m = std::max(2, std::min(cfg.omega_arnoldi_m, n_dim));
    std::vector<c64> V(static_cast<size_t>(m + 1) * n_dim, c64(0.0, 0.0));
    std::vector<c64> H(static_cast<size_t>(m) * m, c64(0.0, 0.0));
    std::vector<c64> tmp_v(n_dim);

    double seed_norm = 0.0;
    for (int c = 0; c < q_rhs && seed_norm < 1e-300; ++c) {
        if (col_scale[c] <= 0.0) continue;
        seed_norm = 0.0;
        for (int i = 0; i < n_dim; ++i) {
            V[i] = B_scaled[static_cast<size_t>(i) * q_rhs + c];
            seed_norm += std::norm(V[i]);
        }
    }
    if (seed_norm < 1e-300) {
        seed_norm = 0.0;
        for (int i = 0; i < n_dim; ++i) {
            V[i] = c64(std::cos(0.37 * i + 0.11), std::sin(0.53 * i - 0.17));
            seed_norm += std::norm(V[i]);
        }
    }
    double inv_sn = 1.0 / std::sqrt(seed_norm);
    for (int i = 0; i < n_dim; ++i) V[i] *= inv_sn;

    int m_actual = 0;
    for (int j = 0; j < m; ++j) {
        m_actual = j + 1;
        c64* vj = V.data() + static_cast<size_t>(j) * n_dim;
        c64* w = V.data() + static_cast<size_t>(j + 1) * n_dim;
        apply_K_op(rtr_plan, fmm_plan, t_diag, vj, w, n_dim, 1, adjoint_transpose, tmp_v);
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i <= j; ++i) {
                const c64* vi = V.data() + static_cast<size_t>(i) * n_dim;
                c64 hij(0.0, 0.0);
                for (int r = 0; r < n_dim; ++r) hij += std::conj(vi[r]) * w[r];
                H[static_cast<size_t>(j) * m + i] += hij;
                for (int r = 0; r < n_dim; ++r) w[r] -= hij * vi[r];
            }
        }
        double h_next = frob_norm(w, n_dim);
        if (h_next < 1e-13) break;
        if (j + 1 < m) H[static_cast<size_t>(j) * m + (j + 1)] = c64(h_next, 0.0);
        double inv_h = 1.0 / h_next;
        for (int r = 0; r < n_dim; ++r) w[r] *= inv_h;
    }

    // Extract Ritz eigenvalues of K via zgeev_ on compact m_actual x m_actual H
    std::vector<c64> ritz;
    double est_rho = 0.0;
    if (m_actual > 0) {
        std::vector<c64> H_sub(static_cast<size_t>(m_actual) * m_actual);
        for (int j = 0; j < m_actual; ++j) {
            for (int i = 0; i < m_actual; ++i) {
                H_sub[static_cast<size_t>(j) * m_actual + i] = H[static_cast<size_t>(j) * m + i];
            }
        }
        ritz.assign(m_actual, c64(0.0, 0.0));
        const char jobn = 'N';
        int ld = 1, lwork = -1, info = 0;
        c64 wq(0.0, 0.0);
        std::vector<double> rwork(2 * m_actual, 0.0);
        zgeev_(&jobn, &jobn, &m_actual, H_sub.data(), &m_actual, ritz.data(),
               nullptr, &ld, nullptr, &ld, &wq, &lwork, rwork.data(), &info);
        lwork = std::max(1, static_cast<int>(wq.real()) + 1);
        std::vector<c64> work(lwork);
        zgeev_(&jobn, &jobn, &m_actual, H_sub.data(), &m_actual, ritz.data(),
               nullptr, &ld, nullptr, &ld, work.data(), &lwork, rwork.data(), &info);
        if (info != 0) ritz.clear();
        for (const c64& lam : ritz) est_rho = std::max(est_rho, std::abs(lam));
    }

    // Minimize max_j |1 - omega * (1 - lambda_j)| over C (including real baseline omega=1)
    auto eval_contract = [&](c64 om) -> double {
        double mx = 0.0;
        for (const c64& lam : ritz) {
            double v = std::abs(c64(1.0, 0.0) - om * (c64(1.0, 0.0) - lam));
            if (v > mx) mx = v;
        }
        return mx;
    };

    c64 omega_opt(1.0, 0.0);
    if (!ritz.empty()) {
        double best_f = eval_contract(omega_opt);
        // 1D real scan
        for (int i = 1; i <= 40; ++i) {
            c64 cand(0.05 * i, 0.0);
            double f = eval_contract(cand);
            if (f < best_f) { best_f = f; omega_opt = cand; }
        }
        // 2D complex grid scan in [0.05..1.85] x [-0.9..0.9]
        for (int ir = 1; ir <= 19; ++ir) {
            double re = 0.1 * ir - 0.05;
            for (int ii = -9; ii <= 9; ++ii) {
                c64 cand(re, 0.1 * ii);
                double f = eval_contract(cand);
                if (f < best_f) { best_f = f; omega_opt = cand; }
            }
        }
        // Local compass refinement around best complex omega
        double step = 0.1;
        for (int ref = 0; ref < 8; ++ref) {
            step *= 0.5;
            bool improved = true;
            while (improved) {
                improved = false;
                const c64 dirs[4] = {c64(step, 0.0), c64(-step, 0.0), c64(0.0, step), c64(0.0, -step)};
                for (const c64& d : dirs) {
                    c64 cand = omega_opt + d;
                    if (std::abs(cand) < 1e-3 || std::abs(cand) > 3.0) continue;
                    double f = eval_contract(cand);
                    if (f < best_f) {
                        best_f = f;
                        omega_opt = cand;
                        improved = true;
                    }
                }
            }
        }
    }
    out.timings.preconditioner_ms = elapsed_ms(t0_pre);
    out.timings.estimated_spectral_radius = est_rho;

    // Renormalized fixed-point iteration: X_{k+1} = X_k + omega_opt * (B - A X_k)
    auto t0_solve = std::chrono::steady_clock::now();
    out.C_total.assign(total, c64(0.0, 0.0));
    out.C_direct.assign(B, B + total);
    if (X_init != nullptr) {
        for (int r = 0; r < n_dim; ++r) {
            size_t off = static_cast<size_t>(r) * q_rhs;
            for (int c = 0; c < q_rhs; ++c) {
                double sc = col_scale[c];
                if (sc > 0.0) {
                    c64 wv(X_init[off + c].real() / sc, X_init[off + c].imag() / sc);
                    if (std::isfinite(wv.real()) && std::isfinite(wv.imag())) {
                        out.C_total[off + c] = wv;
                    }
                }
            }
        }
    }

    std::vector<c64> AX(total), tmp(total), best_X = out.C_total;
    double b_norm = frob_norm(B_scaled.data(), total);
    double rel_res = compute_rel_residual_mat(rtr_plan, fmm_plan, t_diag, B_scaled.data(),
                                              out.C_total.data(), n_dim, q_rhs, adjoint_transpose,
                                              AX, tmp);
    double best_res = rel_res;
    int max_iters = std::max(1, cfg.max_iters);
    int it = 0;
    for (; it < max_iters && rel_res > cfg.tol; ++it) {
        for (size_t i = 0; i < total; ++i) {
            out.C_total[i] += omega_opt * (B_scaled[i] - AX[i]);
        }
        rel_res = compute_rel_residual_mat(rtr_plan, fmm_plan, t_diag, B_scaled.data(),
                                           out.C_total.data(), n_dim, q_rhs, adjoint_transpose,
                                           AX, tmp);
        if (std::isfinite(rel_res) && rel_res < best_res) {
            best_res = rel_res;
            best_X = out.C_total;
        }
        if (!std::isfinite(rel_res) || rel_res > 1e6 * std::max(1.0, best_res)) {
            break;
        }
    }
    if (b_norm > 0.0 && best_res < rel_res) {
        out.C_total.swap(best_X);
        rel_res = best_res;
    }

    // Scale-safe true residual across columns & restore col_scale onto out.C_total
    apply_A_op(rtr_plan, fmm_plan, t_diag, out.C_total.data(), AX.data(), n_dim, q_rhs,
               adjoint_transpose, tmp);
    double max_global_scale = 0.0;
    for (double sc : col_scale) {
        if (sc > max_global_scale) max_global_scale = sc;
    }
    double sum_b2 = 0.0, sum_r2 = 0.0;
    if (max_global_scale > 0.0) {
        for (int c = 0; c < q_rhs; ++c) {
            double ratio = col_scale[c] / max_global_scale;
            double bn2 = 0.0, rn2 = 0.0;
            for (int r = 0; r < n_dim; ++r) {
                size_t id = static_cast<size_t>(r) * q_rhs + c;
                bn2 += std::norm(B_scaled[id]);
                rn2 += std::norm(B_scaled[id] - AX[id]);
            }
            sum_b2 += (ratio * ratio) * bn2;
            sum_r2 += (ratio * ratio) * rn2;
        }
    }
    rel_res = (sum_b2 > 0.0) ? std::sqrt(sum_r2 / sum_b2) : 0.0;

    for (int r = 0; r < n_dim; ++r) {
        size_t off = static_cast<size_t>(r) * q_rhs;
        for (int c = 0; c < q_rhs; ++c) {
            double sc = col_scale[c];
            out.C_total[off + c] = (sc > 0.0)
                                       ? c64(out.C_total[off + c].real() * sc,
                                             out.C_total[off + c].imag() * sc)
                                       : c64(0.0, 0.0);
        }
    }

    out.timings.solve_ms = elapsed_ms(t0_solve);
    out.timings.total_ms = elapsed_ms(t0_total);
    out.timings.iterations = it;
    out.timings.final_rel_residual = rel_res;
    out.timings.method_used = "RenormSeries_Omega";
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = (fmm_plan != nullptr) ? "FMM" : "PairRTR";
    out.timings.host_rss_mib = current_host_rss_mib();
    out.certificate.krylov_rel_residual = rel_res;
    out.certificate.total_estimated_bound = rel_res;
    if (fmm_plan != nullptr) out.certificate.fmm_multipole_bound = fmm_plan->multipole_error_bound;
    return out;
}

// ============================================================================
// 5. 3D DAG Nilpotent Rehr-Albers Edge-DP Splitting
// ============================================================================
EdgeDPResult solve_edgedp_dag_cpu(const ClusterSpec& cluster,
                                  const InitialStateSpec& init_state,
                                  const TMatrixTable& tmat,
                                  int energy_idx,
                                  const DetectorGrid& grid,
                                  const PropagatorConfig& prop_cfg,
                                  const PostConfig& post_cfg,
                                  const SolverConfig* solv_cfg) {
    auto t0_total = std::chrono::steady_clock::now();
    auto t0_prop = t0_total;

    const int n_atoms = cluster.n_atoms();
    const int n_angles = grid.size();
    const int nu = std::clamp(prop_cfg.ra_nu, 0, 6);
    const int dag_ordering = (solv_cfg != nullptr) ? solv_cfg->dag_ordering : 1;
    const bool sym_sgs = (solv_cfg != nullptr) ? solv_cfg->dag_symmetric_sgs : true;
    const int max_sweeps = std::max(1, (solv_cfg != nullptr) ? solv_cfg->dag_max_sweeps : 12);

    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("solve_edgedp_dag_cpu: energy_idx out of range");
    }
    validate_tmatrix_norm_mode(tmat.norm_mode);
    if (!tmat.has_radial) {
        throw std::invalid_argument(
            "solve_edgedp_dag_cpu: TMatrixTable has has_radial=false (radial dipole integrals are required)");
    }
    if (energy_idx >= static_cast<int>(tmat.k_tilde.size()) ||
        !std::isfinite(tmat.k_tilde[energy_idx].real()) ||
        !std::isfinite(tmat.k_tilde[energy_idx].imag())) {
        throw std::invalid_argument("solve_edgedp_dag_cpu: non-finite k_tilde entry");
    }
    if (!std::isfinite(tmat.effective_v0(energy_idx))) {
        throw std::invalid_argument("solve_edgedp_dag_cpu: non-finite effective_v0 entry");
    }
    if (energy_idx < static_cast<int>(tmat.imfp_A.size()) &&
        !std::isfinite(tmat.imfp_A[energy_idx])) {
        throw std::invalid_argument("solve_edgedp_dag_cpu: non-finite imfp_A entry");
    }
    if (energy_idx < static_cast<int>(tmat.radial_dipole_minus.size()) &&
        (!std::isfinite(tmat.radial_dipole_minus[energy_idx].real()) ||
         !std::isfinite(tmat.radial_dipole_minus[energy_idx].imag()))) {
        throw std::invalid_argument("solve_edgedp_dag_cpu: non-finite radial_dipole_minus entry");
    }
    if (energy_idx < static_cast<int>(tmat.radial_dipole_plus.size()) &&
        (!std::isfinite(tmat.radial_dipole_plus[energy_idx].real()) ||
         !std::isfinite(tmat.radial_dipole_plus[energy_idx].imag()))) {
        throw std::invalid_argument("solve_edgedp_dag_cpu: non-finite radial_dipole_plus entry");
    }
    for (int t = 0; t < tmat.n_types; ++t) {
        for (int l = 0; l <= tmat.l_max; ++l) {
            const size_t idx =
                static_cast<size_t>((energy_idx * tmat.n_types + t) * (tmat.l_max + 1) + l);
            if (idx < tmat.t_bare.size()) {
                const c64 v = tmat.t_bare[idx];
                if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
                    throw std::invalid_argument("solve_edgedp_dag_cpu: non-finite t_bare entry");
                }
            }
            if (idx < tmat.t_thermal.size()) {
                const c64 v = tmat.t_thermal[idx];
                if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
                    throw std::invalid_argument("solve_edgedp_dag_cpu: non-finite t_thermal entry");
                }
            }
        }
    }

    // Handle incoherent multi-emitter ensemble cleanly by accumulating per-emitter runs
    if (init_state.coherent_terms.empty() && init_state.emitter_indices.size() > 1) {
        EdgeDPResult acc;
        acc.post.energy_ext_eV = tmat.energies_ext_eV[energy_idx];
        acc.post.intensity.assign(n_angles, 0.0);
        acc.post.intensity_direct.assign(n_angles, 0.0);
        acc.post.chi.assign(n_angles, 0.0);
        int n_em = static_cast<int>(init_state.emitter_indices.size());
        if (post_cfg.store_per_emitter) {
            acc.post.per_emitter_intensity.assign(static_cast<size_t>(n_em) * n_angles, 0.0);
        }
        double w_sum = 0.0;
        for (int ie = 0; ie < n_em; ++ie) {
            double w = (ie < static_cast<int>(init_state.emitter_weights.size()))
                           ? init_state.emitter_weights[ie] : 1.0;
            InitialStateSpec single = init_state;
            single.emitter_indices = {init_state.emitter_indices[ie]};
            single.emitter_weights.clear();
            PostConfig sub_pcfg = post_cfg;
            sub_pcfg.store_per_emitter = false;
            EdgeDPResult sub = solve_edgedp_dag_cpu(cluster, single, tmat, energy_idx,
                                                    grid, prop_cfg, sub_pcfg, solv_cfg);
            for (int p = 0; p < n_angles; ++p) {
                acc.post.intensity[p] += w * sub.post.intensity[p];
                acc.post.intensity_direct[p] += w * sub.post.intensity_direct[p];
                if (post_cfg.store_per_emitter) {
                    acc.post.per_emitter_intensity[static_cast<size_t>(ie) * n_angles + p] = sub.post.intensity[p];
                }
            }
            w_sum += w;
            acc.n_orders = sub.n_orders;
            acc.q_rhs = sub.q_rhs;
            acc.timings.solve_ms += sub.timings.solve_ms;
            acc.timings.post_ms += sub.timings.post_ms;
            acc.timings.propagator_build_ms += sub.timings.propagator_build_ms;
        }
        if (w_sum > 0.0) {
            for (int p = 0; p < n_angles; ++p) {
                acc.post.intensity[p] /= w_sum;
                acc.post.intensity_direct[p] /= w_sum;
                double i0 = acc.post.intensity_direct[p];
                acc.post.chi[p] = (i0 > 1e-300) ? ((acc.post.intensity[p] - i0) / i0) : 0.0;
                if (!std::isfinite(acc.post.intensity[p]) ||
                    !std::isfinite(acc.post.intensity_direct[p]) ||
                    !std::isfinite(acc.post.chi[p])) {
                    throw std::runtime_error(
                        "solve_edgedp_dag_cpu: non-finite post output in merged result");
                }
            }
        }
        acc.timings.total_ms = elapsed_ms(t0_total);
        acc.timings.method_used = "EdgeDP_DAG";
        acc.timings.propagator_used = "EdgeDP_DAG";
        acc.post.timings = acc.timings;
        return acc;
    }

    EdgeDPResult result;
    result.post.energy_ext_eV = tmat.energies_ext_eV[energy_idx];
    result.post.intensity.assign(n_angles, 0.0);
    result.post.intensity_direct.assign(n_angles, 0.0);
    result.post.chi.assign(n_angles, 0.0);

    if (n_atoms == 0 || n_angles == 0) {
        result.timings.method_used = "EdgeDP_DAG";
        result.post.timings = result.timings;
        return result;
    }

    const double E_ext_eV = tmat.energies_ext_eV[energy_idx];
    const double V0_eV = tmat.effective_v0(energy_idx);
    const c64 k_tilde = tmat.k_tilde[energy_idx];
    const double k_r = k_tilde.real();
    const double imfp_A = (energy_idx < static_cast<int>(tmat.imfp_A.size())) ? tmat.imfp_A[energy_idx] : -1.0;
    const double inv_2imfp = (imfp_A > 0.0 && imfp_A < 1e29)
                                 ? (1.0 / (2.0 * imfp_A))
                                 : std::max(0.0, k_tilde.imag());

    PropagatorConfig rtr_cfg = prop_cfg;
    rtr_cfg.mode = PropagatorMode::PairRTR;
    auto plan = build_rtr_plan(cluster, k_tilde, rtr_cfg, &tmat, energy_idx, nullptr);

    const auto& atom_lmax = plan->atom_lmax;
    const auto& atom_off = plan->atom_offset;
    const int n_dim = plan->n_dim;
    const int max_lmax = plan->max_lmax;
    const int max_n_ch = plan->max_n_ch;

    // Extract thermal t-matrix per atom (compact [n_atoms x max_n_ch])
    std::vector<c64> t_all(static_cast<size_t>(n_atoms) * max_n_ch, c64(0.0, 0.0));
    bool thermal = (solv_cfg != nullptr) ? solv_cfg->thermal_tmatrix : true;
    const auto& t_src = thermal ? tmat.t_thermal : tmat.t_bare;
    int stride_l = tmat.stride_l();
    size_t e_base = static_cast<size_t>(energy_idx) * static_cast<size_t>(tmat.n_types) * stride_l;
    for (int a = 0; a < n_atoms; ++a) {
        int itype = (a < static_cast<int>(tmat.atom_to_type.size())) ? tmat.atom_to_type[a] : 0;
        itype = std::clamp(itype, 0, tmat.n_types - 1);
        const c64* tl = t_src.data() + e_base + static_cast<size_t>(itype) * stride_l;
        c64* dst = t_all.data() + static_cast<size_t>(a) * max_n_ch;
        for (int l = 0; l <= atom_lmax[a]; ++l) {
            c64 val = (l <= tmat.l_max) ? tl[l] : c64(0.0, 0.0);
            for (int k = 0; k < 2 * l + 1; ++k) dst[l * l + k] = val;
        }
    }

    // Build initial-state RHS C0 [n_dim x q_rhs]
    c64 rad_minus(0.0, 0.0), rad_plus(0.0, 0.0);
    if (energy_idx < static_cast<int>(tmat.radial_dipole_minus.size())) rad_minus = tmat.radial_dipole_minus[energy_idx];
    if (energy_idx < static_cast<int>(tmat.radial_dipole_plus.size())) rad_plus = tmat.radial_dipole_plus[energy_idx];

    bool use_cartesian_pol = false;
    int q_rhs = 0;
    std::vector<c64> C0;
    int em_idx = (!init_state.emitter_indices.empty()) ? init_state.emitter_indices[0] : cluster.emitter_index;
    if (!init_state.coherent_terms.empty()) {
        for (const auto& t : init_state.coherent_terms) {
            if (!t.include_all_m) { use_cartesian_pol = true; break; }
        }
        q_rhs = use_cartesian_pol ? 3 : dipole_rhs_count(init_state.l_core);
        C0.assign(static_cast<size_t>(n_dim) * q_rhs, c64(0.0, 0.0));
        em_idx = init_state.coherent_terms[0].atom_index;
        constexpr c64 cart_vecs[3][3] = {
            {c64(1.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0)},
            {c64(0.0, 0.0), c64(1.0, 0.0), c64(0.0, 0.0)},
            {c64(0.0, 0.0), c64(0.0, 0.0), c64(1.0, 0.0)},
        };
        for (const auto& term : init_state.coherent_terms) {
            int a = term.atom_index;
            if (a < 0 || a >= n_atoms) throw std::out_of_range("solve_edgedp_dag_cpu: coherent atom out of range");
            if (use_cartesian_pol) {
                int lc = term.l_core;
                int qt = dipole_rhs_count(lc);
                std::vector<c64> A_dip(static_cast<size_t>(2 * lc + 1) * qt);
                for (int alpha = 0; alpha < 3; ++alpha) {
                    compute_angular_dipole_matrix(lc, cart_vecs[alpha], A_dip.data());
                    int m0 = term.include_all_m ? -lc : term.m_core;
                    int m1 = term.include_all_m ? lc : term.m_core;
                    for (int mc = m0; mc <= m1; ++mc) {
                        for (int ku = 0; ku < qt; ++ku) {
                            c64 d = A_dip[static_cast<size_t>(mc + lc) * qt + ku];
                            if (d == c64(0.0, 0.0)) continue;
                            int lf = 0, mf = 0;
                            dipole_col_to_lm(lc, ku, lf, mf);
                            if (lf <= atom_lmax[a]) {
                                c64 mr = (lc >= 1 && lf == lc - 1) ? rad_minus : rad_plus;
                                C0[static_cast<size_t>(atom_off[a] + lm_to_L(lf, mf)) * q_rhs + alpha] += term.coeff * mr * d;
                            }
                        }
                    }
                }
            } else {
                int lc = init_state.l_core;
                for (int ku = 0; ku < q_rhs; ++ku) {
                    int lf = 0, mf = 0;
                    dipole_col_to_lm(lc, ku, lf, mf);
                    if (lf <= atom_lmax[a]) {
                        c64 mr = (lc >= 1 && lf == lc - 1) ? rad_minus : rad_plus;
                        C0[static_cast<size_t>(atom_off[a] + lm_to_L(lf, mf)) * q_rhs + ku] += term.coeff * mr;
                    }
                }
            }
        }
    } else {
        q_rhs = init_state.q_rhs();
        C0.assign(static_cast<size_t>(n_dim) * q_rhs, c64(0.0, 0.0));
        int lc = init_state.l_core;
        for (int ku = 0; ku < q_rhs; ++ku) {
            int lf = 0, mf = 0;
            dipole_col_to_lm(lc, ku, lf, mf);
            if (lf <= atom_lmax[em_idx]) {
                c64 mr = (lc >= 1 && lf == lc - 1) ? rad_minus : rad_plus;
                C0[static_cast<size_t>(atom_off[em_idx] + lm_to_L(lf, mf)) * q_rhs + ku] = mr;
            }
        }
    }

    if (post_cfg.store_detector_amps) {
        result.post.detector_amps.assign(static_cast<size_t>(n_angles) * q_rhs, c64(0.0, 0.0));
    }

    std::vector<DagRaMode> modes = build_dag_ra_modes(nu);
    int n_lam = static_cast<int>(modes.size());
    std::vector<double> w_l(max_lmax + 1, 1.0);
    for (int l = 0; l <= max_lmax; ++l) {
        double avg_t = 0.0;
        for (int a = 0; a < n_atoms; ++a) {
            if (l <= atom_lmax[a]) avg_t = std::max(avg_t, std::abs(t_all[static_cast<size_t>(a) * max_n_ch + lm_to_L(l, 0)]));
        }
        w_l[l] = std::sqrt(std::max(1e-12, avg_t));
    }
    std::vector<c64> u_modes, v_modes;
    if (plan->n_unique_r > 0) {
        build_dag_ra_radial_modes(max_lmax, nu, k_tilde, plan->unique_r, w_l, modes, u_modes, v_modes);
    }

    double prop_ms = elapsed_ms(t0_prop);
    auto t0_solve = std::chrono::steady_clock::now();

    // Build 3D DAG ordering (0=Radial, 1=ZPlane, 2=Cone45, 3=RadialShell)
    double ex = cluster.atoms[em_idx].x;
    double ey = cluster.atoms[em_idx].y;
    double ez = cluster.atoms[em_idx].z;
    double r_shell = std::max(0.5, plan->r_nn_A);
    std::vector<int> dag_order(n_atoms);
    std::iota(dag_order.begin(), dag_order.end(), 0);
    std::vector<double> key(n_atoms, 0.0);
    for (int a = 0; a < n_atoms; ++a) {
        double dx = cluster.atoms[a].x - ex;
        double dy = cluster.atoms[a].y - ey;
        double dz = cluster.atoms[a].z - ez;
        double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        double rho_xy = std::hypot(dx, dy);
        switch (dag_ordering) {
            case 0: key[a] = r; break;
            case 2: key[a] = dz + 0.5 * rho_xy; break;
            case 3: key[a] = std::floor(r / r_shell) * r_shell + 1e-6 * dz; break;
            case 1:
            default: key[a] = cluster.atoms[a].z; break;
        }
    }
    std::sort(dag_order.begin(), dag_order.end(), [&](int u, int v) {
        if (key[u] != key[v]) return key[u] < key[v];
        return u < v;
    });

    int m_lim = std::min(nu, max_lmax);
    int d_stride = math::wigner_d_total_size(max_lmax);
    int r_stride = (max_lmax + 1) * n_lam;
    std::vector<std::vector<int>> lams_of_mu(2 * m_lim + 1);
    for (int lam = 0; lam < n_lam; ++lam) {
        if (modes[lam].abs_mu <= m_lim) lams_of_mu[modes[lam].mu + m_lim].push_back(lam);
    }

    // Track per-sweep wavefield snapshots for order_amps (index 0 = C0, index s = delta from sweep s)
    int n_orders = 1 + max_sweeps;
    std::vector<c64> C_cur = C0;
    std::vector<c64> C_prev = C0;
    std::vector<c64> C_deltas(static_cast<size_t>(n_orders) * n_dim * q_rhs, c64(0.0, 0.0));
    std::copy(C0.begin(), C0.end(), C_deltas.begin());

    std::vector<c64> x_rot(static_cast<size_t>(max_n_ch) * q_rhs);
    std::vector<c64> v_tilde(static_cast<size_t>(max_lmax + 1) * q_rhs);
    std::vector<c64> s_lam(static_cast<size_t>(n_lam) * q_rhs);
    std::vector<c64> w_tilde(static_cast<size_t>((max_lmax + 1) * (2 * m_lim + 1)) * q_rhs);
    std::vector<c64> exp_pos(2 * max_lmax + 1);

    auto sweep_atom = [&](int a) {
        int off_a = atom_off[a];
        int la_max = atom_lmax[a];
        int n_ch_a = n_channels(la_max);
        const c64* ta = t_all.data() + static_cast<size_t>(a) * max_n_ch;
        std::vector<c64> acc_a(static_cast<size_t>(n_ch_a) * q_rhs, c64(0.0, 0.0));
        for (int e = plan->row_ptr[a]; e < plan->row_ptr[a + 1]; ++e) {
            int b = plan->col_idx[e];
            accum_ra_edge(*plan, e, la_max, atom_lmax[b], m_lim, d_stride, n_lam, r_stride, q_rhs,
                          u_modes, v_modes, lams_of_mu,
                          C_cur.data() + static_cast<size_t>(atom_off[b]) * q_rhs,
                          acc_a.data(), x_rot, v_tilde, s_lam, w_tilde, exp_pos);
        }
        c64* dst_a = C_cur.data() + static_cast<size_t>(off_a) * q_rhs;
        const c64* c0_a = C0.data() + static_cast<size_t>(off_a) * q_rhs;
        for (int L = 0; L < n_ch_a; ++L) {
            c64 t_L = ta[L];
            for (int k = 0; k < q_rhs; ++k) {
                dst_a[static_cast<size_t>(L) * q_rhs + k] =
                    c0_a[static_cast<size_t>(L) * q_rhs + k] + t_L * acc_a[static_cast<size_t>(L) * q_rhs + k];
            }
        }
    };

    int sweeps_done = 0;
    double tol_stop = (solv_cfg != nullptr) ? solv_cfg->tol : 1e-4;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        sweeps_done = sw + 1;
        C_prev = C_cur;
        // Forward nilpotent DAG Gauss-Seidel pass
        for (int idx = 0; idx < n_atoms; ++idx) {
            sweep_atom(dag_order[idx]);
        }
        // Optional backward pass (Symmetric Gauss-Seidel)
        if (sym_sgs && n_atoms > 1) {
            for (int idx = n_atoms - 1; idx >= 0; --idx) {
                sweep_atom(dag_order[idx]);
            }
        }
        c64* d_slot = C_deltas.data() + static_cast<size_t>(sw + 1) * n_dim * q_rhs;
        double diff2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < static_cast<size_t>(n_dim) * q_rhs; ++i) {
            c64 d = C_cur[i] - C_prev[i];
            d_slot[i] = d;
            diff2 += std::norm(d);
            ref2 += std::norm(C_cur[i]);
        }
        if (ref2 > 0.0 && std::sqrt(diff2 / ref2) < tol_stop) break;
    }

    int used_orders = 1 + sweeps_done;
    result.n_orders = used_orders;
    result.q_rhs = q_rhs;
    result.order_amps.assign(static_cast<size_t>(used_orders) * n_angles * q_rhs, c64(0.0, 0.0));
    double solve_ms = elapsed_ms(t0_solve);

    auto t0_post = std::chrono::steady_clock::now();
    std::vector<uint8_t> valid(n_angles, 0);
    std::vector<double> sin_int(n_angles, 0.0), cos_int(n_angles, 0.0);
    std::vector<c64> barrier_t(n_angles, c64(0.0, 0.0));
    const DftGridData* dft_ptr = nullptr;
    double V_snell = (dft_ptr != nullptr && !dft_ptr->v_bar_z_eV.empty()) ? V0_eV : (V0_eV - tmat.v_mt0_eV);
    for (int p = 0; p < n_angles; ++p) {
        double th_rad = grid.theta_ext_deg[p] * DEG2RAD;
        if (compute_snell_refraction(th_rad, E_ext_eV, V_snell, sin_int[p], cos_int[p])) {
            valid[p] = 1;
            barrier_t[p] = eval_edge_barrier_local(E_ext_eV, th_rad, V0_eV, tmat.v_mt0_eV, post_cfg);
        }
    }

    // Project C_deltas[0..used_orders-1] onto far-field detector directions
    std::vector<c64> C_mat(static_cast<size_t>(n_atoms) * max_n_ch * used_orders * q_rhs, c64(0.0, 0.0));
    int M_cols = used_orders * q_rhs;
    int K_tot = n_atoms * max_n_ch;
    for (int a = 0; a < n_atoms; ++a) {
        int off_a = atom_off[a];
        int n_ch_a = n_channels(atom_lmax[a]);
        for (int ord = 0; ord < used_orders; ++ord) {
            const c64* src_ord = C_deltas.data() + static_cast<size_t>(ord) * n_dim * q_rhs;
            for (int L = 0; L < n_ch_a; ++L) {
                const c64* src = src_ord + static_cast<size_t>(off_a + L) * q_rhs;
                c64* dst = C_mat.data() + static_cast<size_t>(a * max_n_ch + L) * M_cols + ord * q_rhs;
                std::copy_n(src, q_rhs, dst);
            }
        }
    }

    int p_tile = 64;
    parallel_for(0, (n_angles + p_tile - 1) / p_tile, [&](int ti) {
        SingleThreadBlasGuard blas_guard;
        int p0 = ti * p_tile;
        int p1 = std::min(n_angles, p0 + p_tile);
        int p_cnt = p1 - p0;
        std::vector<c64> F_tile(static_cast<size_t>(p_cnt) * K_tot, c64(0.0, 0.0));
        std::vector<c64> A_tile(static_cast<size_t>(p_cnt) * M_cols, c64(0.0, 0.0));
        std::vector<c64> Y_buf(max_n_ch);

        for (int pl = 0; pl < p_cnt; ++pl) {
            int p = p0 + pl;
            if (!valid[p]) continue;
            double st_i = sin_int[p], ct_i = cos_int[p];
            double ph_rad = grid.phi_ext_deg[p] * DEG2RAD;
            double kx = k_r * st_i * std::cos(ph_rad);
            double ky = k_r * st_i * std::sin(ph_rad);
            double kz = k_r * ct_i;
            math::sph_harm_all(max_lmax, ct_i, std::abs(st_i), ph_rad, Y_buf.data());
            for (int l = 0; l <= max_lmax; ++l) {
                c64 pm = math::pow_minus_i(l + 1);
                for (int k = 0; k < 2 * l + 1; ++k) Y_buf[l * l + k] *= pm;
            }
            c64 tb = barrier_t[p];
            c64* Fp = F_tile.data() + static_cast<size_t>(pl) * K_tot;
            for (int a = 0; a < n_atoms; ++a) {
                double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
                double depth = (cluster.z_surf > za) ? (cluster.z_surf - za) : 0.0;
                double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp / ct_i) : 1.0;
                double ph_arg = -(kx * xa + ky * ya + kz * za);
                c64 wa = tb * att * c64(std::cos(ph_arg), std::sin(ph_arg));
                int n_ch_a = n_channels(atom_lmax[a]);
                c64* Fpa = Fp + static_cast<size_t>(a) * max_n_ch;
                for (int L = 0; L < n_ch_a; ++L) Fpa[L] = wa * Y_buf[L];
            }
        }
        const char tN = 'N';
        const c64 one(1.0, 0.0), zero(0.0, 0.0);
        zgemm_(&tN, &tN, &M_cols, &p_cnt, &K_tot, &one,
               C_mat.data(), &M_cols, F_tile.data(), &K_tot,
               &zero, A_tile.data(), &M_cols);
        for (int pl = 0; pl < p_cnt; ++pl) {
            int p = p0 + pl;
            const c64* row = A_tile.data() + static_cast<size_t>(pl) * M_cols;
            for (int ord = 0; ord < used_orders; ++ord) {
                c64* dst = result.order_amps.data() + (static_cast<size_t>(ord) * n_angles + p) * q_rhs;
                std::copy_n(row + ord * q_rhs, q_rhs, dst);
            }
        }
    }, 1);

    finalize_edgedp_post(cluster, init_state, tmat, energy_idx, grid, post_cfg,
                         valid, cos_int, V_snell, use_cartesian_pol, q_rhs,
                         used_orders, prop_cfg, result);
    for (int p = 0; p < n_angles; ++p) {
        if (!std::isfinite(result.post.intensity[p]) ||
            !std::isfinite(result.post.intensity_direct[p]) ||
            !std::isfinite(result.post.chi[p])) {
            throw std::runtime_error("solve_edgedp_dag_cpu: non-finite post output");
        }
    }

    double post_ms = elapsed_ms(t0_post);
    result.timings.propagator_build_ms = prop_ms;
    result.timings.solve_ms = solve_ms;
    result.timings.post_ms = post_ms;
    result.timings.total_ms = elapsed_ms(t0_total);
    result.timings.iterations = sweeps_done;
    result.timings.method_used = "EdgeDP_DAG";
    result.timings.formulation_used = "Forward";
    result.timings.propagator_used = "EdgeDP_DAG";
    result.timings.host_rss_mib = current_host_rss_mib();
    result.post.timings = result.timings;
    return result;
}

double estimate_pencil_spectral_radius(const ClusterSpec& cluster,
                                       const RTRPlan* rtr_plan,
                                       const FmmPlan* fmm_plan,
                                       const TMatrixTable& tmat,
                                       int energy_idx,
                                       c64 omega,
                                       bool thermal,
                                       int arnoldi_m) {
    const int n_atoms = cluster.n_atoms();
    const int n_dim = resolve_n_dim(cluster, rtr_plan, fmm_plan);
    if (n_atoms <= 0 || n_dim <= 0) return 0.0;

    std::vector<int> lmax_fb, off_fb;
    const auto& atom_lmax = resolve_atom_lmax(cluster, rtr_plan, fmm_plan, lmax_fb);
    const auto& atom_offset = resolve_atom_offset(cluster, rtr_plan, fmm_plan, off_fb);
    std::vector<c64> t_diag;
    extract_t_diag(cluster, atom_lmax, atom_offset, tmat, energy_idx, thermal, t_diag);

    std::vector<int> perm(n_dim);
    std::vector<double> sign(n_dim, 1.0);
    std::vector<int> act_idx;
    act_idx.reserve(n_dim);
    for (int a = 0; a < n_atoms; ++a) {
        int base = atom_offset[a];
        int la = atom_lmax[a];
        for (int l = 0; l <= la; ++l) {
            for (int m = -l; m <= l; ++m) {
                int idx = base + lm_to_L(l, m);
                perm[idx] = base + lm_to_L(l, -m);
                sign[idx] = (std::abs(m) & 1) ? -1.0 : 1.0;
                if (std::abs(t_diag[idx]) > 1e-12) {
                    act_idx.push_back(idx);
                }
            }
        }
    }

    const int n_act = static_cast<int>(act_idx.size());
    if (n_act == 0) {
        return std::abs(c64(1.0, 0.0) - omega);
    }

    if (n_act <= 512 && rtr_plan != nullptr && rtr_plan->n_dim == n_dim) {
        SingleThreadBlasGuard blas_guard;
        std::vector<c64> A_col(static_cast<size_t>(n_dim) * n_dim, c64(0.0, 0.0));
        assemble_system_matrix_cpu_f64(*rtr_plan, t_diag.data(), A_col.data(), false);

        std::vector<c64> M_act(static_cast<size_t>(n_act) * n_act, c64(0.0, 0.0));
        std::vector<c64> Gt_act(static_cast<size_t>(n_act) * n_act, c64(0.0, 0.0));
        const c64 one_minus_w = c64(1.0, 0.0) - omega;

        for (int ib = 0; ib < n_act; ++ib) {
            int gc = act_idx[ib];
            int pc = perm[gc];
            c64 mc = sign[gc] * t_diag[gc];
            for (int ia = 0; ia < n_act; ++ia) {
                int gr = act_idx[ia];
                c64 m_val = (gr == pc) ? mc : c64(0.0, 0.0);
                // K = I - A, so K[gr, pc] = (gr == pc ? 0 : -A_col[pc * n_dim + gr])
                c64 k_val = (gr == pc) ? c64(0.0, 0.0)
                                       : -A_col[static_cast<size_t>(pc) * n_dim + gr];
                c64 kt_val = k_val * mc;
                size_t pos = static_cast<size_t>(ib) * n_act + ia;
                M_act[pos] = m_val;
                Gt_act[pos] = one_minus_w * m_val + omega * kt_val;
            }
        }

        std::vector<c64> alpha(n_act, c64(0.0, 0.0));
        std::vector<c64> beta(n_act, c64(0.0, 0.0));
        const char jobn = 'N';
        int ld = 1, lwork = -1, info = 0;
        c64 wq(0.0, 0.0);
        std::vector<double> rwork(static_cast<size_t>(8) * n_act, 0.0);
        int n_lap = n_act;
        zggev_(&jobn, &jobn, &n_lap, Gt_act.data(), &n_lap, M_act.data(), &n_lap,
               alpha.data(), beta.data(), nullptr, &ld, nullptr, &ld,
               &wq, &lwork, rwork.data(), &info);
        if (info == 0) {
            lwork = std::max(1, static_cast<int>(wq.real()) + 1);
            std::vector<c64> work(lwork);
            zggev_(&jobn, &jobn, &n_lap, Gt_act.data(), &n_lap, M_act.data(), &n_lap,
                   alpha.data(), beta.data(), nullptr, &ld, nullptr, &ld,
                   work.data(), &lwork, rwork.data(), &info);
        }
        if (info == 0) {
            double rho = (n_act < n_dim) ? std::abs(one_minus_w) : 0.0;
            for (int j = 0; j < n_act; ++j) {
                double ab = std::abs(beta[j]);
                if (ab > 1e-30) {
                    double lam_abs = std::abs(alpha[j]) / ab;
                    if (std::isfinite(lam_abs) && lam_abs > rho) rho = lam_abs;
                }
            }
            return rho;
        }
    }

    // Arnoldi fallback for large N > 512 or FMM
    int m = std::max(2, std::min(arnoldi_m, n_dim));
    std::vector<c64> V(static_cast<size_t>(m + 1) * n_dim, c64(0.0, 0.0));
    std::vector<c64> H(static_cast<size_t>(m) * m, c64(0.0, 0.0));
    std::vector<c64> tmp_v(n_dim);

    double sn = 0.0;
    for (int i = 0; i < n_dim; ++i) {
        V[i] = c64(std::cos(0.37 * i + 0.11), std::sin(0.53 * i - 0.17));
        sn += std::norm(V[i]);
    }
    double inv_sn = 1.0 / std::sqrt(sn);
    for (int i = 0; i < n_dim; ++i) V[i] *= inv_sn;

    int m_actual = 0;
    const c64 one_minus_w = c64(1.0, 0.0) - omega;
    for (int j = 0; j < m; ++j) {
        m_actual = j + 1;
        c64* vj = V.data() + static_cast<size_t>(j) * n_dim;
        c64* w = V.data() + static_cast<size_t>(j + 1) * n_dim;
        apply_K_op(rtr_plan, fmm_plan, t_diag, vj, w, n_dim, 1, false, tmp_v);
        for (int i = 0; i < n_dim; ++i) w[i] = one_minus_w * vj[i] + omega * w[i];
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i <= j; ++i) {
                const c64* vi = V.data() + static_cast<size_t>(i) * n_dim;
                c64 hij(0.0, 0.0);
                for (int r = 0; r < n_dim; ++r) hij += std::conj(vi[r]) * w[r];
                H[static_cast<size_t>(j) * m + i] += hij;
                for (int r = 0; r < n_dim; ++r) w[r] -= hij * vi[r];
            }
        }
        double h_next = frob_norm(w, n_dim);
        if (h_next < 1e-13) break;
        if (j + 1 < m) H[static_cast<size_t>(j) * m + (j + 1)] = c64(h_next, 0.0);
        double inv_h = 1.0 / h_next;
        for (int r = 0; r < n_dim; ++r) w[r] *= inv_h;
    }

    std::vector<c64> H_sub(static_cast<size_t>(m_actual) * m_actual);
    for (int j = 0; j < m_actual; ++j) {
        for (int i = 0; i < m_actual; ++i) {
            H_sub[static_cast<size_t>(j) * m_actual + i] = H[static_cast<size_t>(j) * m + i];
        }
    }
    std::vector<c64> ritz(m_actual, c64(0.0, 0.0));
    const char jobn = 'N';
    int ld = 1, lwork = -1, info = 0;
    c64 wq(0.0, 0.0);
    std::vector<double> rwork(2 * m_actual, 0.0);
    zgeev_(&jobn, &jobn, &m_actual, H_sub.data(), &m_actual, ritz.data(),
           nullptr, &ld, nullptr, &ld, &wq, &lwork, rwork.data(), &info);
    lwork = std::max(1, static_cast<int>(wq.real()) + 1);
    std::vector<c64> work(lwork);
    zgeev_(&jobn, &jobn, &m_actual, H_sub.data(), &m_actual, ritz.data(),
           nullptr, &ld, nullptr, &ld, work.data(), &lwork, rwork.data(), &info);
    double rho = 0.0;
    if (info == 0) {
        for (const c64& lam : ritz) {
            if (std::abs(lam) > rho) rho = std::abs(lam);
        }
    }
    return rho;
}

} // namespace korringa
