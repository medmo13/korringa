/**
 * @file solvers_krylov_ext.cpp
 * @brief Extended Krylov & multigrid multiple-scattering linear solvers:
 *          - Prim MST Spanning-Tree exact O(N) block-tree preconditioner
 *          - Fallback-free Spanning-Tree BiCGSTAB (optional x0 + a*r0, adaptive tol)
 *          - Spanning-Tree preconditioned restarted FGMRES + CGS2
 *          - Resonance-aware Coarse-l_max DSA / p-Multigrid FGMRES
 *
 * Conventions:
 *   - adjoint_transpose == false: (I - T G^0) X = B        (Forward)
 *   - adjoint_transpose == true:  (I - (G^0)^T T) X = B    (Reciprocity / Adjoint)
 *   - All B, X_init, C_total, C_direct are row-major [n_dim x q_rhs].
 *
 * References:
 *   - H. A. van der Vorst, SIAM J. Sci. Stat. Comput. 13, 631 (1992) [BiCGSTAB]
 *   - Y. Saad, SIAM J. Sci. Comput. 14, 461 (1993) [Flexible GMRES]
 *   - L. Giraud, J. Langou, and M. Rozloznik, Comput. Math. Appl. 50, 1069 (2005) [CGS2]
 *   - G. Osnabrugge et al., J. Comput. Phys. 322, 113 (2016) [Optical-Theorem CBS]
 *   - D. Sebilleau et al., J. Phys.: Condens. Matter 23, 213001 (2011) [Spanning Tree]
 */

#include "korringa/solvers_ext.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
void zgemm_(const char* transa, const char* transb,
            const int* m, const int* n, const int* k,
            const korringa::c64* alpha, const korringa::c64* a, const int* lda,
            const korringa::c64* b, const int* ldb,
            const korringa::c64* beta, korringa::c64* c, const int* ldc);
}

namespace korringa {

namespace {

// ============================================================================
// Shared Layout, Telemetry, & Operator Primitives
// ============================================================================

struct AtomLayout {
    int n_atoms = 0;
    int n_dim = 0;
    std::vector<int> atom_lmax;
    std::vector<int> atom_offset;
};

AtomLayout resolve_layout(const ClusterSpec& cluster,
                          const RTRPlan* rtr_plan,
                          const FmmPlan* fmm_plan) {
    AtomLayout lay;
    lay.n_atoms = cluster.n_atoms();
    if (rtr_plan != nullptr &&
        rtr_plan->n_atoms == lay.n_atoms &&
        static_cast<int>(rtr_plan->atom_lmax.size()) == lay.n_atoms &&
        static_cast<int>(rtr_plan->atom_offset.size()) == lay.n_atoms + 1 &&
        rtr_plan->n_dim == rtr_plan->atom_offset[lay.n_atoms]) {
        lay.atom_lmax = rtr_plan->atom_lmax;
        lay.atom_offset = rtr_plan->atom_offset;
        lay.n_dim = rtr_plan->n_dim;
    } else if (fmm_plan != nullptr &&
               fmm_plan->n_atoms == lay.n_atoms &&
               static_cast<int>(fmm_plan->atom_lmax.size()) == lay.n_atoms &&
               static_cast<int>(fmm_plan->atom_offset.size()) == lay.n_atoms + 1 &&
               fmm_plan->n_dim == fmm_plan->atom_offset[lay.n_atoms]) {
        lay.atom_lmax = fmm_plan->atom_lmax;
        lay.atom_offset = fmm_plan->atom_offset;
        lay.n_dim = fmm_plan->n_dim;
    } else {
        lay.atom_lmax.resize(lay.n_atoms);
        for (int a = 0; a < lay.n_atoms; ++a) lay.atom_lmax[a] = cluster.atom_lmax(a);
        lay.atom_offset = cluster.atom_offsets();
        lay.n_dim = lay.n_atoms > 0 ? lay.atom_offset[lay.n_atoms] : 0;
    }
    return lay;
}

std::vector<c64> build_t_diag_local(const ClusterSpec& cluster,
                                    const AtomLayout& lay,
                                    const TMatrixTable& tmat,
                                    int energy_idx,
                                    bool thermal) {
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("solvers_krylov_ext: energy_idx out of range");
    }
    std::vector<c64> t_diag(static_cast<size_t>(lay.n_dim), c64(0.0, 0.0));
    int n_at = std::min(lay.n_atoms, cluster.n_atoms());
    for (int a = 0; a < n_at; ++a) {
        int l_lim = std::min(lay.atom_lmax[a], tmat.l_max);
        int base = lay.atom_offset[a];
        for (int l = 0; l <= l_lim; ++l) {
            c64 tl = tmat.t_for_atom(energy_idx, a, l, thermal);
            for (int m = -l; m <= l; ++m) t_diag[base + lm_to_L(l, m)] = tl;
        }
    }
    return t_diag;
}

inline void apply_g0_f64(const RTRPlan* rtr_plan,
                         const FmmPlan* fmm_plan,
                         const c64* X,
                         c64* Y,
                         int q,
                         bool transpose) {
    if (fmm_plan != nullptr) {
        apply_g0_fmm(*fmm_plan, X, Y, q, transpose, false);
    } else if (rtr_plan != nullptr) {
        apply_g0_cpu_f64(*rtr_plan, X, Y, q, transpose, false);
    } else {
        throw std::invalid_argument("solvers_krylov_ext: both rtr_plan and fmm_plan are null");
    }
}

void apply_K_f64(const RTRPlan* rtr_plan,
                 const FmmPlan* fmm_plan,
                 const std::vector<c64>& t_diag,
                 int N,
                 int q,
                 bool transpose,
                 const c64* X_row,
                 c64* Y_row,
                 std::vector<c64>& scratch) {
    size_t sz = static_cast<size_t>(N) * q;
    scratch.resize(sz);
    if (!transpose) {
        // K = T G^0
        apply_g0_f64(rtr_plan, fmm_plan, X_row, scratch.data(), q, false);
        parallel_for(0, N, [&](int r) {
            c64 td = t_diag[r];
            size_t off = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) Y_row[off + c] = td * scratch[off + c];
        }, 256);
    } else {
        // K = (G^0)^T T
        parallel_for(0, N, [&](int r) {
            c64 td = t_diag[r];
            size_t off = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) scratch[off + c] = td * X_row[off + c];
        }, 256);
        apply_g0_f64(rtr_plan, fmm_plan, scratch.data(), Y_row, q, true);
    }
}

void apply_A_f64(const RTRPlan* rtr_plan,
                 const FmmPlan* fmm_plan,
                 const std::vector<c64>& t_diag,
                 int N,
                 int q,
                 bool transpose,
                 const c64* X_row,
                 c64* Y_row,
                 std::vector<c64>& scratch) {
    apply_K_f64(rtr_plan, fmm_plan, t_diag, N, q, transpose, X_row, Y_row, scratch);
    size_t sz = static_cast<size_t>(N) * q;
    for (size_t i = 0; i < sz; ++i) Y_row[i] = X_row[i] - Y_row[i];
}

void eval_residual_f64(const RTRPlan* rtr_plan,
                       const FmmPlan* fmm_plan,
                       const std::vector<c64>& t_diag,
                       int N,
                       int q,
                       bool transpose,
                       const c64* B_row,
                       const c64* X_row,
                       c64* R_row,
                       std::vector<c64>& tmp1,
                       std::vector<c64>& tmp2) {
    size_t sz = static_cast<size_t>(N) * q;
    tmp2.resize(sz);
    apply_A_f64(rtr_plan, fmm_plan, t_diag, N, q, transpose, X_row, tmp2.data(), tmp1);
    for (size_t i = 0; i < sz; ++i) R_row[i] = B_row[i] - tmp2[i];
}

double frob_norm_f64(const c64* data, size_t len) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < len; ++i) s += std::norm(data[i]);
    return std::sqrt(s);
}

c64 dotc_f64(const c64* x, const c64* y, size_t len) noexcept {
    c64 acc(0.0, 0.0);
    for (size_t i = 0; i < len; ++i) acc += std::conj(x[i]) * y[i];
    return acc;
}

std::string prop_name(const RTRPlan* rtr_plan, const FmmPlan* fmm_plan) {
    if (fmm_plan != nullptr) return "FmmOctree";
    if (rtr_plan != nullptr && !rtr_plan->bond_shells.empty()) return "ShellGEMM";
    return "PairRTR";
}

ErrorCertificate make_cert(const ClusterSpec& cluster,
                           const AtomLayout& lay,
                           const TMatrixTable& tmat,
                           int energy_idx,
                           const RTRPlan* rtr_plan,
                           const FmmPlan* fmm_plan,
                           double rel_res) {
    ErrorCertificate cert{};
    cert.krylov_rel_residual = rel_res;
    int lmin = (lay.n_atoms > 0) ? std::numeric_limits<int>::max() : 0;
    int lmax = 0;
    double n_uni = 0.0;
    for (int a = 0; a < lay.n_atoms; ++a) {
        int la = lay.atom_lmax[a];
        lmin = std::min(lmin, la);
        lmax = std::max(lmax, la);
        n_uni += static_cast<double>(n_channels(cluster.l_max));
    }
    cert.lmax_min_used = (lay.n_atoms > 0) ? lmin : 0;
    cert.lmax_max_used = lmax;
    cert.dof_compression_ratio =
        (rtr_plan != nullptr && rtr_plan->dof_compression_ratio > 0.0 && rtr_plan->n_atoms == lay.n_atoms)
            ? rtr_plan->dof_compression_ratio
            : ((lay.n_dim > 0) ? (n_uni / static_cast<double>(lay.n_dim)) : 1.0);

    double max_tail = 0.0;
    if (!tmat.tail_t_norm.empty() && lay.n_atoms > 0) {
        if (static_cast<int>(tmat.tail_t_norm.size()) == lay.n_atoms) {
            for (int a = 0; a < lay.n_atoms; ++a) max_tail = std::max(max_tail, tmat.tail_t_norm[a]);
        } else {
            size_t base = static_cast<size_t>(energy_idx) * lay.n_atoms;
            if (base + lay.n_atoms <= tmat.tail_t_norm.size()) {
                for (int a = 0; a < lay.n_atoms; ++a) max_tail = std::max(max_tail, tmat.tail_t_norm[base + a]);
            }
        }
    }
    cert.lmax_truncation_bound = max_tail;
    cert.fmm_multipole_bound = (fmm_plan != nullptr) ? fmm_plan->multipole_error_bound : 0.0;
    cert.total_estimated_bound = cert.krylov_rel_residual + cert.lmax_truncation_bound + cert.fmm_multipole_bound;
    return cert;
}

SolverOutput finalize_output(const ClusterSpec& cluster,
                             const AtomLayout& lay,
                             const RTRPlan* rtr_plan,
                             const FmmPlan* fmm_plan,
                             const TMatrixTable& tmat,
                             int energy_idx,
                             const c64* B,
                             int q_rhs,
                             std::vector<c64>&& X_out,
                             bool adjoint_transpose,
                             double rel_res,
                             int iters,
                             int restarts,
                             double precond_ms,
                             std::chrono::steady_clock::time_point t0,
                             const std::string& method_name,
                             double est_rho = 0.0) {
    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = lay.n_dim;
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
    size_t sz = static_cast<size_t>(lay.n_dim) * q_rhs;
    out.C_direct.assign(B, B + sz);
    out.C_total = std::move(X_out);
    out.certificate = make_cert(cluster, lay, tmat, energy_idx, rtr_plan, fmm_plan, rel_res);
    double total_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    out.timings.iterations = iters;
    out.timings.restart_cycles = restarts;
    out.timings.final_rel_residual = rel_res;
    out.timings.estimated_spectral_radius = est_rho;
    out.timings.preconditioner_ms = precond_ms;
    out.timings.solve_ms = std::max(0.0, total_ms - precond_ms);
    out.timings.total_ms = total_ms;
    out.timings.host_rss_mib = std::max(peak_host_rss_mib(), current_host_rss_mib());
    out.timings.method_used = method_name;
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
    out.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
    return out;
}

SolverOutput make_empty_output(const AtomLayout& lay,
                               const RTRPlan* rtr_plan,
                               const FmmPlan* fmm_plan,
                               int q_rhs,
                               bool adjoint_transpose,
                               const std::string& method_name) {
    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = lay.n_dim;
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
    out.timings.method_used = method_name;
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
    return out;
}

// Optimal 1-parameter initial guess update: x <- x + alpha * r minimizing ||b - A(x + alpha*r)||_2
void apply_r0_optimal_step(const RTRPlan* rtr_plan,
                           const FmmPlan* fmm_plan,
                           const std::vector<c64>& t_diag,
                           int N,
                           int q,
                           bool transpose,
                           c64* X_row,
                           c64* R_row) {
    size_t sz = static_cast<size_t>(N) * q;
    std::vector<c64> Ar(sz), scr;
    apply_A_f64(rtr_plan, fmm_plan, t_diag, N, q, transpose, R_row, Ar.data(), scr);
    for (int c = 0; c < q; ++c) {
        c64 num(0.0, 0.0);
        double den = 0.0;
        for (int r = 0; r < N; ++r) {
            size_t idx = static_cast<size_t>(r) * q + c;
            num += std::conj(Ar[idx]) * R_row[idx];
            den += std::norm(Ar[idx]);
        }
        if (den > 1e-30) {
            c64 alpha = num / den;
            for (int r = 0; r < N; ++r) {
                size_t idx = static_cast<size_t>(r) * q + c;
                X_row[idx] += alpha * R_row[idx];
                R_row[idx] -= alpha * Ar[idx];
            }
        }
    }
}

// ============================================================================
// Shared Restarted Right-Preconditioned FGMRES + CGS2 Driver (Saad 1993)
// ============================================================================

using PrecondFn = std::function<void(const c64* r_in, c64* z_out, int q_cur)>;

struct FgmresResult {
    std::vector<c64> X_row;
    int iterations = 0;
    int restarts = 0;
    double rel_residual = 0.0;
};

FgmresResult run_fgmres_cgs2(const RTRPlan* rtr_plan,
                             const FmmPlan* fmm_plan,
                             const std::vector<c64>& t_diag,
                             int N,
                             int q_rhs,
                             bool transpose,
                             const c64* B_row,
                             const c64* X_init,
                             const SolverConfig& cfg,
                             const PrecondFn& apply_precond) {
    FgmresResult res;
    const size_t sz = static_cast<size_t>(N) * q_rhs;
    res.X_row.assign(sz, c64(0.0, 0.0));
    if (X_init != nullptr) std::copy_n(X_init, sz, res.X_row.data());

    const int m_req = std::max(2, cfg.gmres_restart);
    const int m = std::min(m_req, std::max(2, N));
    const int max_iters = std::max(1, cfg.max_iters);
    const double tol_target = std::max(1e-15, cfg.tol);

    std::vector<double> b_norms(q_rhs, 0.0);
    for (int c = 0; c < q_rhs; ++c) {
        double s = 0.0;
        for (int r = 0; r < N; ++r) s += std::norm(B_row[static_cast<size_t>(r) * q_rhs + c]);
        b_norms[c] = std::sqrt(s);
    }

    std::vector<c64> R_row(sz), t1, t2;
    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, transpose,
                      B_row, res.X_row.data(), R_row.data(), t1, t2);
    if (cfg.use_r0_start) {
        apply_r0_optimal_step(rtr_plan, fmm_plan, t_diag, N, q_rhs, transpose,
                              res.X_row.data(), R_row.data());
    }

    // Solve each column with independent minimal-residual Hessenberg (handles
    // different convergence rates across RHS channels cleanly with CGS2).
    // Uses batched RHS only when q_rhs == 1 or iterates cleanly per column.
    std::vector<c64> V(static_cast<size_t>(m + 1) * N);
    std::vector<c64> Z(static_cast<size_t>(m) * N);
    std::vector<c64> H(static_cast<size_t>(m + 1) * m, c64(0.0, 0.0));
    std::vector<c64> cs(m), sn(m), g_rhs(m + 1), h_corr(m + 1);
    std::vector<c64> w(N), z_col(N), v_col(N), x_col(N), b_col(N), r_col(N), y_ls(m);
    std::vector<c64> prev_x(N);

    int max_col_iters = 0;
    int max_col_restarts = 0;

    for (int col = 0; col < q_rhs; ++col) {
        double bn = b_norms[col];
        for (int r = 0; r < N; ++r) {
            size_t idx = static_cast<size_t>(r) * q_rhs + col;
            x_col[r] = res.X_row[idx];
            b_col[r] = B_row[idx];
            r_col[r] = R_row[idx];
        }
        if (bn == 0.0) continue;

        double r_norm = frob_norm_f64(r_col.data(), N);
        double rel_c = r_norm / bn;
        if (rel_c <= tol_target) continue;

        int col_iters = 0;
        int col_restarts = 0;
        double stage1_tol = std::max(tol_target, 1e-3);

        while (col_iters < max_iters && rel_c > tol_target) {
            if (r_norm == 0.0 || !std::isfinite(r_norm)) break;
            ++col_restarts;

            double inv_rn = 1.0 / r_norm;
            c64* v0 = V.data();
            for (int r = 0; r < N; ++r) v0[r] = r_col[r] * inv_rn;

            std::fill(H.begin(), H.end(), c64(0.0, 0.0));
            std::fill(g_rhs.begin(), g_rhs.end(), c64(0.0, 0.0));
            g_rhs[0] = c64(r_norm, 0.0);

            int k_eff = 0;
            bool converged = false;
            prev_x = x_col;

            for (int j = 0; j < m && col_iters < max_iters; ++j) {
                const c64* vj = V.data() + static_cast<size_t>(j) * N;
                c64* zj = Z.data() + static_cast<size_t>(j) * N;
                apply_precond(vj, zj, 1);
                apply_A_f64(rtr_plan, fmm_plan, t_diag, N, 1, transpose, zj, w.data(), t1);
                ++col_iters;
                k_eff = j + 1;

                // Two-pass Classical Gram-Schmidt (CGS2) for machine-precision orthogonality
                c64* Hcol = H.data() + static_cast<size_t>(j) * (m + 1);
                for (int i = 0; i <= j; ++i) {
                    const c64* vi = V.data() + static_cast<size_t>(i) * N;
                    Hcol[i] = dotc_f64(vi, w.data(), N);
                }
                for (int i = 0; i <= j; ++i) {
                    const c64* vi = V.data() + static_cast<size_t>(i) * N;
                    c64 hi = Hcol[i];
                    for (int r = 0; r < N; ++r) w[r] -= hi * vi[r];
                }
                // Second pass (reorthogonalization)
                for (int i = 0; i <= j; ++i) {
                    const c64* vi = V.data() + static_cast<size_t>(i) * N;
                    h_corr[i] = dotc_f64(vi, w.data(), N);
                    Hcol[i] += h_corr[i];
                }
                for (int i = 0; i <= j; ++i) {
                    const c64* vi = V.data() + static_cast<size_t>(i) * N;
                    c64 hi = h_corr[i];
                    for (int r = 0; r < N; ++r) w[r] -= hi * vi[r];
                }

                double w_norm = frob_norm_f64(w.data(), N);
                Hcol[j + 1] = c64(w_norm, 0.0);
                if (w_norm > 1e-14 * r_norm) {
                    c64* vj1 = V.data() + static_cast<size_t>(j + 1) * N;
                    double inv_wn = 1.0 / w_norm;
                    for (int r = 0; r < N; ++r) vj1[r] = w[r] * inv_wn;
                }

                // Apply previous Givens rotations to Hcol
                for (int i = 0; i < j; ++i) {
                    c64 t = cs[i] * Hcol[i] + sn[i] * Hcol[i + 1];
                    Hcol[i + 1] = -std::conj(sn[i]) * Hcol[i] + cs[i] * Hcol[i + 1];
                    Hcol[i] = t;
                }
                // Compute new Givens rotation eliminating Hcol[j+1]
                double h_jj = std::abs(Hcol[j]);
                double h_j1 = std::abs(Hcol[j + 1]);
                double denom = std::hypot(h_jj, h_j1);
                if (denom > 0.0) {
                    if (h_jj == 0.0) {
                        cs[j] = c64(0.0, 0.0);
                        sn[j] = std::conj(Hcol[j + 1]) / h_j1;
                    } else {
                        c64 phase = Hcol[j] / h_jj;
                        cs[j] = c64(h_jj / denom, 0.0);
                        sn[j] = phase * std::conj(Hcol[j + 1]) / denom;
                    }
                    c64 t_h = cs[j] * Hcol[j] + sn[j] * Hcol[j + 1];
                    Hcol[j] = t_h;
                    Hcol[j + 1] = c64(0.0, 0.0);

                    c64 t_g = cs[j] * g_rhs[j] + sn[j] * g_rhs[j + 1];
                    g_rhs[j + 1] = -std::conj(sn[j]) * g_rhs[j] + cs[j] * g_rhs[j + 1];
                    g_rhs[j] = t_g;
                } else {
                    cs[j] = c64(1.0, 0.0);
                    sn[j] = c64(0.0, 0.0);
                }

                double est_rel = std::abs(g_rhs[j + 1]) / bn;
                if (est_rel <= tol_target || (cfg.adaptive_tol && est_rel <= stage1_tol && j >= 1) ||
                    w_norm <= 1e-14 * r_norm) {
                    converged = (est_rel <= tol_target);
                    break;
                }
            }

            // Back-substitute upper triangular H[0:k_eff, 0:k_eff] y = g_rhs[0:k_eff]
            for (int i = k_eff - 1; i >= 0; --i) {
                c64 acc = g_rhs[i];
                for (int j = i + 1; j < k_eff; ++j) {
                    acc -= H[static_cast<size_t>(j) * (m + 1) + i] * y_ls[j];
                }
                c64 diag = H[static_cast<size_t>(i) * (m + 1) + i];
                y_ls[i] = (std::abs(diag) > 1e-30) ? (acc / diag) : c64(0.0, 0.0);
            }
            for (int j = 0; j < k_eff; ++j) {
                const c64* zj = Z.data() + static_cast<size_t>(j) * N;
                c64 yj = y_ls[j];
                for (int r = 0; r < N; ++r) x_col[r] += yj * zj[r];
            }

            eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, 1, transpose,
                              b_col.data(), x_col.data(), r_col.data(), t1, t2);
            r_norm = frob_norm_f64(r_col.data(), N);
            rel_c = r_norm / bn;

            if (cfg.adaptive_tol && !converged && rel_c <= stage1_tol) {
                double dx_norm = 0.0, x_norm = 0.0;
                for (int r = 0; r < N; ++r) {
                    dx_norm += std::norm(x_col[r] - prev_x[r]);
                    x_norm += std::norm(x_col[r]);
                }
                if (x_norm > 0.0 && std::sqrt(dx_norm / x_norm) <= std::max(0.5 * tol_target, 5e-4)) {
                    break;
                }
            }
            if (rel_c <= tol_target) break;
        }

        for (int r = 0; r < N; ++r) {
            res.X_row[static_cast<size_t>(r) * q_rhs + col] = x_col[r];
        }
        max_col_iters = std::max(max_col_iters, col_iters);
        max_col_restarts = std::max(max_col_restarts, col_restarts);
    }

    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, transpose,
                      B_row, res.X_row.data(), R_row.data(), t1, t2);
    double total_bn = frob_norm_f64(B_row, sz);
    res.rel_residual = (total_bn > 0.0) ? (frob_norm_f64(R_row.data(), sz) / total_bn) : 0.0;
    res.iterations = max_col_iters;
    res.restarts = max_col_restarts;
    return res;
}

// ============================================================================
// Prim MST Spanning-Tree Exact O(N) Block-Tree Preconditioner
// ============================================================================

struct SpanningTreePrecond {
    int n_atoms = 0;
    int n_dim = 0;
    std::vector<int> atom_offset;
    std::vector<int> atom_nch;
    std::vector<int> parent;                 // [n_atoms], -1 for root
    std::vector<std::vector<int>> children;  // [n_atoms]
    std::vector<int> bfs_order;              // root -> leaves

    std::vector<std::vector<c64>> M_vp;      // [v] block (v, parent[v]) [n_v x n_p] col-major
    std::vector<std::vector<c64>> M_pv;      // [v] block (parent[v], v) [n_p x n_v] col-major
    std::vector<std::vector<c64>> LU_diag;   // [v] factored Schur diagonal S_v [n_v x n_v]
    std::vector<std::vector<int>> ipiv_diag; // [v] pivots
    std::vector<std::vector<c64>> U_vp;      // [v] S_v^{-1} * M_{v, p} [n_v x n_p]
    std::vector<uint8_t> diag_ok;            // 1 iff LU_diag[v] succeeded

    bool build(const ClusterSpec& cluster,
               const AtomLayout& lay,
               const RTRPlan* rtr_plan,
               const FmmPlan* fmm_plan,
               const std::vector<c64>& t_diag,
               bool transpose) {
        n_atoms = lay.n_atoms;
        n_dim = lay.n_dim;
        atom_offset = lay.atom_offset;
        atom_nch.resize(n_atoms);
        for (int a = 0; a < n_atoms; ++a) atom_nch[a] = n_channels(lay.atom_lmax[a]);
        if (n_atoms == 0) return true;

        // Prim MST over Euclidean distances (O(N^2), exact nearest-neighbor tree)
        int root = std::clamp(cluster.emitter_index, 0, n_atoms - 1);
        parent.assign(n_atoms, -1);
        children.assign(n_atoms, {});
        std::vector<double> key(n_atoms, std::numeric_limits<double>::infinity());
        std::vector<uint8_t> in_mst(n_atoms, 0);
        key[root] = 0.0;

        auto dist2 = [&](int a, int b) -> double {
            double dx = cluster.atoms[a].x - cluster.atoms[b].x;
            double dy = cluster.atoms[a].y - cluster.atoms[b].y;
            double dz = cluster.atoms[a].z - cluster.atoms[b].z;
            return dx * dx + dy * dy + dz * dz;
        };

        for (int step = 0; step < n_atoms; ++step) {
            int u = -1;
            double best = std::numeric_limits<double>::infinity();
            for (int i = 0; i < n_atoms; ++i) {
                if (!in_mst[i] && key[i] < best) {
                    best = key[i];
                    u = i;
                }
            }
            if (u < 0) break;
            in_mst[u] = 1;
            if (parent[u] >= 0) children[parent[u]].push_back(u);
            for (int v = 0; v < n_atoms; ++v) {
                if (in_mst[v]) continue;
                double d = dist2(u, v);
                if (d < key[v]) {
                    key[v] = d;
                    parent[v] = u;
                }
            }
        }

        // BFS order root -> leaves
        bfs_order.clear();
        bfs_order.reserve(n_atoms);
        std::queue<int> qq;
        qq.push(root);
        while (!qq.empty()) {
            int u = qq.front();
            qq.pop();
            bfs_order.push_back(u);
            for (int c : children[u]) qq.push(c);
        }
        // Append any disconnected node safely
        for (int i = 0; i < n_atoms; ++i) {
            if (!in_mst[i]) bfs_order.push_back(i);
        }

        // Extract exact pair blocks M_{v, p} and M_{p, v} along tree edges
        M_vp.resize(n_atoms);
        M_pv.resize(n_atoms);
        const RTRPlan* sub_plan = (rtr_plan != nullptr)
                                      ? rtr_plan
                                      : (fmm_plan != nullptr ? fmm_plan->near_plan.get() : nullptr);
        SingleThreadBlasGuard precond_build_blas_guard;
        if (sub_plan != nullptr) {
            parallel_for(0, n_atoms, [&](int v) {
                int p = parent[v];
                if (p < 0) return;
                int nv = atom_nch[v];
                int np = atom_nch[p];
                int pair[2] = {v, p};
                int nsub = nv + np;
                std::vector<c64> blk(static_cast<size_t>(nsub) * nsub);
                assemble_subblock_cpu_f64(*sub_plan, pair, 2, t_diag.data(), blk.data(), transpose);

                M_vp[v].resize(static_cast<size_t>(nv) * np);
                M_pv[v].resize(static_cast<size_t>(np) * nv);
                // M_vp = blk[0:nv, nv:nv+np]
                for (int col = 0; col < np; ++col) {
                    std::copy_n(blk.data() + static_cast<size_t>(nv + col) * nsub, nv,
                                M_vp[v].data() + static_cast<size_t>(col) * nv);
                }
                // M_pv = blk[nv:nv+np, 0:nv]
                for (int col = 0; col < nv; ++col) {
                    std::copy_n(blk.data() + static_cast<size_t>(col) * nsub + nv, np,
                                M_pv[v].data() + static_cast<size_t>(col) * np);
                }
            }, 2);
        }

        // Bottom-up exact block-tree LU elimination (leaves -> root)
        LU_diag.resize(n_atoms);
        ipiv_diag.resize(n_atoms);
        U_vp.resize(n_atoms);
        diag_ok.assign(n_atoms, 0);

        const c64 one(1.0, 0.0), zero(0.0, 0.0), neg_one(-1.0, 0.0);
        char trans_n = 'N';
        std::vector<c64> tmp;
        for (int idx = static_cast<int>(bfs_order.size()) - 1; idx >= 0; --idx) {
            int v = bfs_order[idx];
            int nv = atom_nch[v];
            LU_diag[v].assign(static_cast<size_t>(nv) * nv, c64(0.0, 0.0));
            for (int i = 0; i < nv; ++i) LU_diag[v][static_cast<size_t>(i) * nv + i] = one;

            for (int ch : children[v]) {
                if (!diag_ok[ch] || M_pv[ch].empty() || U_vp[ch].empty()) continue;
                int nc = atom_nch[ch];
                // S_v -= M_{v, ch} * S_{ch}^{-1} * M_{ch, v} = M_{v, ch} * U_{ch}
                zgemm_(&trans_n, &trans_n, &nv, &nv, &nc,
                       &neg_one, M_pv[ch].data(), &nv, U_vp[ch].data(), &nc,
                       &one, LU_diag[v].data(), &nv);
            }

            ipiv_diag[v].resize(nv);
            int info = 0;
            zgetrf_(&nv, &nv, LU_diag[v].data(), &nv, ipiv_diag[v].data(), &info);
            if (info != 0) {
                // Safe identity fallback if a Schur diagonal block becomes singular
                LU_diag[v].assign(static_cast<size_t>(nv) * nv, c64(0.0, 0.0));
                for (int i = 0; i < nv; ++i) LU_diag[v][static_cast<size_t>(i) * nv + i] = one;
                diag_ok[v] = 0;
                continue;
            }
            diag_ok[v] = 1;

            int p = parent[v];
            if (p >= 0 && !M_vp[v].empty()) {
                int np = atom_nch[p];
                U_vp[v] = M_vp[v];
                zgetrs_(&trans_n, &nv, &np, LU_diag[v].data(), &nv, ipiv_diag[v].data(),
                        U_vp[v].data(), &nv, &info);
                if (info != 0) U_vp[v].clear();
            }
        }
        (void)zero;
        return true;
    }

    // Applies M_tree^{-1} to row-major [n_dim x q]
    void apply(const c64* R_row, c64* X_row, int q) const {
        if (n_atoms == 0 || n_dim == 0 || q == 0) return;
        SingleThreadBlasGuard precond_apply_blas_guard;
        const c64 one(1.0, 0.0), neg_one(-1.0, 0.0);
        char trans_n = 'N';

        // Store per-atom work blocks column-major [n_v x q]
        std::vector<std::vector<c64>> W(n_atoms);
        for (int v = 0; v < n_atoms; ++v) {
            int nv = atom_nch[v];
            int off = atom_offset[v];
            W[v].resize(static_cast<size_t>(nv) * q);
            for (int r = 0; r < nv; ++r) {
                const c64* src = R_row + static_cast<size_t>(off + r) * q;
                for (int c = 0; c < q; ++c) W[v][static_cast<size_t>(c) * nv + r] = src[c];
            }
        }

        // Bottom-up pass: y_v = r_v - sum_c M_{v, c} w_c ; w_v = S_v^{-1} y_v
        for (int idx = static_cast<int>(bfs_order.size()) - 1; idx >= 0; --idx) {
            int v = bfs_order[idx];
            int nv = atom_nch[v];
            for (int ch : children[v]) {
                if (M_pv[ch].empty()) continue;
                int nc = atom_nch[ch];
                zgemm_(&trans_n, &trans_n, &nv, &q, &nc,
                       &neg_one, M_pv[ch].data(), &nv, W[ch].data(), &nc,
                       &one, W[v].data(), &nv);
            }
            if (diag_ok[v]) {
                int info = 0;
                zgetrs_(&trans_n, &nv, &q, LU_diag[v].data(), &nv, ipiv_diag[v].data(),
                        W[v].data(), &nv, &info);
            }
        }

        // Top-down pass: x_v = w_v - U_v x_p
        for (int v : bfs_order) {
            int p = parent[v];
            if (p >= 0 && !U_vp[v].empty()) {
                int nv = atom_nch[v];
                int np = atom_nch[p];
                zgemm_(&trans_n, &trans_n, &nv, &q, &np,
                       &neg_one, U_vp[v].data(), &nv, W[p].data(), &np,
                       &one, W[v].data(), &nv);
            }
        }

        // Scatter back to row-major X_row
        for (int v = 0; v < n_atoms; ++v) {
            int nv = atom_nch[v];
            int off = atom_offset[v];
            for (int r = 0; r < nv; ++r) {
                c64* dst = X_row + static_cast<size_t>(off + r) * q;
                for (int c = 0; c < q; ++c) dst[c] = W[v][static_cast<size_t>(c) * nv + r];
            }
        }
    }
};

// ============================================================================
// Resonance-Aware Coarse-l_max DSA / p-Multigrid Preconditioner
// ============================================================================

struct PMultigridPrecond {
    int n_dim = 0;
    int n_coarse = 0;
    std::vector<int> coarse_idx;   // [n_coarse] global DOF indices retained in coarse DSA space
    std::vector<c64> A_c_LU;       // [n_coarse * n_coarse] col-major LU factor
    std::vector<int> ipiv_c;
    std::vector<double> cbs_w;     // [n_dim] fine-level CBS/Jacobi smoother weights
    bool has_coarse = false;

    void build(const AtomLayout& lay,
               const RTRPlan* rtr_plan,
               const FmmPlan* fmm_plan,
               const std::vector<c64>& t_diag,
               const SolverConfig& cfg,
               bool transpose) {
        n_dim = lay.n_dim;
        // Safety rule: NEVER use l_coarse = 2 with plain Born! Floor l_coarse >= 3,
        // and union with every resonant angular momentum shell |t_l| >= pmg_t_thresh.
        const int l_cut = std::max(3, cfg.pmg_l_coarse);
        const double t_thr = std::max(0.0, cfg.pmg_t_thresh);

        coarse_idx.clear();
        cbs_w.assign(n_dim, 0.5);
        for (int a = 0; a < lay.n_atoms; ++a) {
            int base = lay.atom_offset[a];
            int l_max_a = lay.atom_lmax[a];
            for (int l = 0; l <= l_max_a; ++l) {
                c64 tl = t_diag[base + lm_to_L(l, 0)];
                double mag = std::abs(tl);
                bool keep = (l <= l_cut) || (mag >= t_thr);
                // Fine-level damped CBS/Jacobi weight (Osnabrugge-inspired stability)
                double w = 0.6 / std::max(1.0, mag);
                for (int m = -l; m <= l; ++m) {
                    int gidx = base + lm_to_L(l, m);
                    cbs_w[gidx] = w;
                    if (keep) coarse_idx.push_back(gidx);
                }
            }
        }
        n_coarse = static_cast<int>(coarse_idx.size());
        if (n_coarse == 0 || n_coarse > 4500) {
            has_coarse = false;
            return;
        }

        // Assemble exact coarse matrix A_c on kept channels
        const RTRPlan* sys_plan = (rtr_plan != nullptr && rtr_plan->n_dim == n_dim)
                                      ? rtr_plan
                                      : (fmm_plan != nullptr ? fmm_plan->near_plan.get() : nullptr);
        if (sys_plan != nullptr && n_dim <= 6000) {
            // Fast path: assemble full matrix when small enough, or column-wise slice via RTR
            std::vector<c64> A_full(static_cast<size_t>(n_dim) * n_dim);
            assemble_system_matrix_cpu_f64(*sys_plan, t_diag.data(), A_full.data(), transpose);
            A_c_LU.resize(static_cast<size_t>(n_coarse) * n_coarse);
            parallel_for(0, n_coarse, [&](int jc) {
                int gj = coarse_idx[jc];
                const c64* src = A_full.data() + static_cast<size_t>(gj) * n_dim;
                c64* dst = A_c_LU.data() + static_cast<size_t>(jc) * n_coarse;
                for (int ic = 0; ic < n_coarse; ++ic) dst[ic] = src[coarse_idx[ic]];
            }, 16);
        } else {
            // Matrix-free extraction of coarse columns (works for large N and FMM!)
            A_c_LU.assign(static_cast<size_t>(n_coarse) * n_coarse, c64(0.0, 0.0));
            const int blk = std::min(n_coarse, 32);
            std::vector<c64> E(static_cast<size_t>(n_dim) * blk), Y(static_cast<size_t>(n_dim) * blk), scr;
            for (int c0 = 0; c0 < n_coarse; c0 += blk) {
                int cur = std::min(blk, n_coarse - c0);
                std::fill_n(E.data(), static_cast<size_t>(n_dim) * cur, c64(0.0, 0.0));
                for (int k = 0; k < cur; ++k) E[static_cast<size_t>(coarse_idx[c0 + k]) * cur + k] = c64(1.0, 0.0);
                apply_A_f64(rtr_plan, fmm_plan, t_diag, n_dim, cur, transpose, E.data(), Y.data(), scr);
                for (int k = 0; k < cur; ++k) {
                    c64* dst = A_c_LU.data() + static_cast<size_t>(c0 + k) * n_coarse;
                    for (int ic = 0; ic < n_coarse; ++ic) {
                        dst[ic] = Y[static_cast<size_t>(coarse_idx[ic]) * cur + k];
                    }
                }
            }
        }

        ipiv_c.resize(n_coarse);
        int info = 0;
        SingleThreadBlasGuard pmg_build_blas_guard;
        zgetrf_(&n_coarse, &n_coarse, A_c_LU.data(), &n_coarse, ipiv_c.data(), &info);
        has_coarse = (info == 0);
    }

    // Two-level DSA cycle: damped fine CBS/Jacobi smoother + exact coarse LU correction
    void apply(const RTRPlan* rtr_plan,
               const FmmPlan* fmm_plan,
               const std::vector<c64>& t_diag,
               bool transpose,
               const c64* R_row,
               c64* Z_row,
               int q) const {
        SingleThreadBlasGuard pmg_apply_blas_guard;
        size_t sz = static_cast<size_t>(n_dim) * q;
        if (!has_coarse) {
            for (int r = 0; r < n_dim; ++r) {
                double w = cbs_w[r];
                size_t off = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) Z_row[off + c] = w * R_row[off + c];
            }
            return;
        }
        // If coarse space covers all DOFs, solve directly in 1 step
        if (n_coarse == n_dim) {
            std::vector<c64> rhs_c(static_cast<size_t>(n_coarse) * q);
            for (int ic = 0; ic < n_coarse; ++ic) {
                int gi = coarse_idx[ic];
                for (int c = 0; c < q; ++c) {
                    rhs_c[static_cast<size_t>(c) * n_coarse + ic] = R_row[static_cast<size_t>(gi) * q + c];
                }
            }
            char trans_n = 'N';
            int info = 0;
            zgetrs_(&trans_n, &n_coarse, &q, A_c_LU.data(), &n_coarse, ipiv_c.data(),
                    rhs_c.data(), &n_coarse, &info);
            for (int ic = 0; ic < n_coarse; ++ic) {
                int gi = coarse_idx[ic];
                for (int c = 0; c < q; ++c) {
                    Z_row[static_cast<size_t>(gi) * q + c] = rhs_c[static_cast<size_t>(c) * n_coarse + ic];
                }
            }
            return;
        }

        // 1. Fine-level damped CBS/Jacobi smoother
        for (int r = 0; r < n_dim; ++r) {
            double w = cbs_w[r];
            size_t off = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) Z_row[off + c] = w * R_row[off + c];
        }
        // 2. Residual after smoothing: r_1 = r - A z_0
        std::vector<c64> Az(sz), scr;
        apply_A_f64(rtr_plan, fmm_plan, t_diag, n_dim, q, transpose, Z_row, Az.data(), scr);
        // 3. Restrict to coarse space, solve A_c e_c = R r_1 exactly, prolongate back
        std::vector<c64> rhs_c(static_cast<size_t>(n_coarse) * q);
        for (int ic = 0; ic < n_coarse; ++ic) {
            int gi = coarse_idx[ic];
            for (int c = 0; c < q; ++c) {
                size_t idx = static_cast<size_t>(gi) * q + c;
                rhs_c[static_cast<size_t>(c) * n_coarse + ic] = R_row[idx] - Az[idx];
            }
        }
        char trans_n = 'N';
        int info = 0;
        zgetrs_(&trans_n, &n_coarse, &q, A_c_LU.data(), &n_coarse, ipiv_c.data(),
                rhs_c.data(), &n_coarse, &info);
        if (info == 0) {
            for (int ic = 0; ic < n_coarse; ++ic) {
                int gi = coarse_idx[ic];
                for (int c = 0; c < q; ++c) {
                    Z_row[static_cast<size_t>(gi) * q + c] += rhs_c[static_cast<size_t>(c) * n_coarse + ic];
                }
            }
        }
    }
};

} // namespace

// ============================================================================
// Public: Fallback-Free Spanning-Tree BiCGSTAB
// ============================================================================

SolverOutput solve_bicgstab_tree_cpu(const ClusterSpec& cluster,
                                     const RTRPlan* rtr_plan,
                                     const FmmPlan* fmm_plan,
                                     const TMatrixTable& tmat,
                                     int energy_idx,
                                     const c64* B,
                                     int q_rhs,
                                     const SolverConfig& cfg,
                                     bool adjoint_transpose,
                                     const c64* X_init) {
    auto t0 = std::chrono::steady_clock::now();
    SingleThreadBlasGuard krylov_blas_guard;  // reference counted; no OpenMP x BLAS pool thrash
    AtomLayout lay = resolve_layout(cluster, rtr_plan, fmm_plan);
    int N = lay.n_dim;
    if (N == 0 || q_rhs == 0) {
        return make_empty_output(lay, rtr_plan, fmm_plan, q_rhs, adjoint_transpose, "BiCGSTAB_Tree");
    }

    std::vector<c64> t_diag = build_t_diag_local(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
    auto tp0 = std::chrono::steady_clock::now();
    SpanningTreePrecond tree;
    tree.build(cluster, lay, rtr_plan, fmm_plan, t_diag, adjoint_transpose);
    double precond_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tp0).count();

    const size_t sz = static_cast<size_t>(N) * q_rhs;
    std::vector<c64> X_row(sz, c64(0.0, 0.0));
    if (X_init != nullptr) std::copy_n(X_init, sz, X_row.data());
    std::vector<c64> R_row(sz), t1, t2;
    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose,
                      B, X_row.data(), R_row.data(), t1, t2);
    if (cfg.use_r0_start) {
        apply_r0_optimal_step(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose,
                              X_row.data(), R_row.data());
    }

    const int max_iters = std::max(1, cfg.max_iters);
    const double tol_target = std::max(1e-15, cfg.tol);
    const double stage1_tol = std::max(tol_target, 1e-3);
    int max_col_iters = 0;

    std::vector<c64> r_col(N), r_hat(N), p(N), p_hat(N), v(N), s(N), s_hat(N), t_vec(N), x_col(N), prev_x(N);
    for (int col = 0; col < q_rhs; ++col) {
        double bn = 0.0;
        for (int r = 0; r < N; ++r) {
            size_t idx = static_cast<size_t>(r) * q_rhs + col;
            x_col[r] = X_row[idx];
            r_col[r] = R_row[idx];
            bn += std::norm(B[idx]);
        }
        bn = std::sqrt(bn);
        if (bn == 0.0) continue;

        double r_norm = frob_norm_f64(r_col.data(), N);
        if (r_norm / bn <= tol_target) continue;

        r_hat = r_col;
        std::fill(p.begin(), p.end(), c64(0.0, 0.0));
        std::fill(v.begin(), v.end(), c64(0.0, 0.0));
        c64 rho_prev(1.0, 0.0), alpha(1.0, 0.0), omega(1.0, 0.0);

        int iters = 0;
        for (int it = 0; it < max_iters; ++it) {
            c64 rho = dotc_f64(r_hat.data(), r_col.data(), N);
            if (std::abs(rho) < 1e-30 || std::abs(omega) < 1e-30) {
                // Fallback-free shadow-vector restart (no hidden LU!)
                r_hat = r_col;
                p = r_col;
                rho_prev = dotc_f64(r_hat.data(), r_col.data(), N);
                if (std::abs(rho_prev) < 1e-30) break;
                alpha = c64(1.0, 0.0);
                omega = c64(1.0, 0.0);
                rho = rho_prev;
            } else if (it == 0) {
                p = r_col;
            } else {
                c64 beta = (rho / rho_prev) * (alpha / omega);
                for (int r = 0; r < N; ++r) p[r] = r_col[r] + beta * (p[r] - omega * v[r]);
            }

            tree.apply(p.data(), p_hat.data(), 1);
            apply_A_f64(rtr_plan, fmm_plan, t_diag, N, 1, adjoint_transpose, p_hat.data(), v.data(), t1);
            ++iters;

            c64 rhat_v = dotc_f64(r_hat.data(), v.data(), N);
            if (std::abs(rhat_v) < 1e-30) {
                r_hat = r_col;
                continue;
            }
            alpha = rho / rhat_v;
            prev_x = x_col;
            for (int r = 0; r < N; ++r) s[r] = r_col[r] - alpha * v[r];

            double s_norm = frob_norm_f64(s.data(), N);
            if (s_norm / bn <= tol_target) {
                for (int r = 0; r < N; ++r) x_col[r] += alpha * p_hat[r];
                break;
            }

            tree.apply(s.data(), s_hat.data(), 1);
            apply_A_f64(rtr_plan, fmm_plan, t_diag, N, 1, adjoint_transpose, s_hat.data(), t_vec.data(), t1);
            double tt = 0.0;
            c64 ts(0.0, 0.0);
            for (int r = 0; r < N; ++r) {
                tt += std::norm(t_vec[r]);
                ts += std::conj(t_vec[r]) * s[r];
            }
            omega = (tt > 1e-30) ? (ts / tt) : c64(0.0, 0.0);
            for (int r = 0; r < N; ++r) {
                x_col[r] += alpha * p_hat[r] + omega * s_hat[r];
                r_col[r] = s[r] - omega * t_vec[r];
            }
            rho_prev = rho;
            r_norm = frob_norm_f64(r_col.data(), N);
            double rel_c = r_norm / bn;
            if (!std::isfinite(rel_c) || rel_c <= tol_target) break;
            if (cfg.adaptive_tol && rel_c <= stage1_tol) {
                double dx2 = 0.0, x2 = 0.0;
                for (int r = 0; r < N; ++r) {
                    dx2 += std::norm(x_col[r] - prev_x[r]);
                    x2 += std::norm(x_col[r]);
                }
                if (x2 > 0.0 && std::sqrt(dx2 / x2) <= std::max(0.5 * tol_target, 5e-4)) break;
            }
        }

        for (int r = 0; r < N; ++r) X_row[static_cast<size_t>(r) * q_rhs + col] = x_col[r];
        max_col_iters = std::max(max_col_iters, iters);
    }

    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose,
                      B, X_row.data(), R_row.data(), t1, t2);
    double bn_all = frob_norm_f64(B, sz);
    double rel_res = (bn_all > 0.0) ? (frob_norm_f64(R_row.data(), sz) / bn_all) : 0.0;
    return finalize_output(cluster, lay, rtr_plan, fmm_plan, tmat, energy_idx, B, q_rhs,
                           std::move(X_row), adjoint_transpose, rel_res, max_col_iters, 0,
                           precond_ms, t0, "BiCGSTAB_Tree");
}

// ============================================================================
// Public: Spanning-Tree Preconditioned Restarted FGMRES
// ============================================================================

SolverOutput solve_fgmres_tree_cpu(const ClusterSpec& cluster,
                                   const RTRPlan* rtr_plan,
                                   const FmmPlan* fmm_plan,
                                   const TMatrixTable& tmat,
                                   int energy_idx,
                                   const c64* B,
                                   int q_rhs,
                                   const SolverConfig& cfg,
                                   bool adjoint_transpose,
                                   const c64* X_init) {
    auto t0 = std::chrono::steady_clock::now();
    SingleThreadBlasGuard krylov_blas_guard;  // reference counted; no OpenMP x BLAS pool thrash
    AtomLayout lay = resolve_layout(cluster, rtr_plan, fmm_plan);
    if (lay.n_dim == 0 || q_rhs == 0) {
        return make_empty_output(lay, rtr_plan, fmm_plan, q_rhs, adjoint_transpose, "FGMRES_Tree");
    }

    std::vector<c64> t_diag = build_t_diag_local(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
    auto tp0 = std::chrono::steady_clock::now();
    SpanningTreePrecond tree;
    tree.build(cluster, lay, rtr_plan, fmm_plan, t_diag, adjoint_transpose);
    double precond_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tp0).count();

    auto pre = [&](const c64* r_in, c64* z_out, int q_cur) {
        tree.apply(r_in, z_out, q_cur);
    };
    FgmresResult res = run_fgmres_cgs2(rtr_plan, fmm_plan, t_diag, lay.n_dim, q_rhs,
                                       adjoint_transpose, B, X_init, cfg, pre);
    return finalize_output(cluster, lay, rtr_plan, fmm_plan, tmat, energy_idx, B, q_rhs,
                           std::move(res.X_row), adjoint_transpose, res.rel_residual,
                           res.iterations, res.restarts, precond_ms, t0, "FGMRES_Tree");
}

// ============================================================================
// Public: Resonance-Aware Coarse-l_max DSA / p-Multigrid FGMRES
// ============================================================================

SolverOutput solve_fgmres_pmultigrid_cpu(const ClusterSpec& cluster,
                                         const RTRPlan* rtr_plan,
                                         const FmmPlan* fmm_plan,
                                         const TMatrixTable& tmat,
                                         int energy_idx,
                                         const c64* B,
                                         int q_rhs,
                                         const SolverConfig& cfg,
                                         bool adjoint_transpose,
                                         const c64* X_init) {
    auto t0 = std::chrono::steady_clock::now();
    SingleThreadBlasGuard krylov_blas_guard;  // reference counted; no OpenMP x BLAS pool thrash
    AtomLayout lay = resolve_layout(cluster, rtr_plan, fmm_plan);
    if (lay.n_dim == 0 || q_rhs == 0) {
        return make_empty_output(lay, rtr_plan, fmm_plan, q_rhs, adjoint_transpose, "FGMRES_PMultigrid");
    }

    std::vector<c64> t_diag = build_t_diag_local(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
    auto tp0 = std::chrono::steady_clock::now();
    PMultigridPrecond pmg;
    pmg.build(lay, rtr_plan, fmm_plan, t_diag, cfg, adjoint_transpose);
    double precond_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tp0).count();

    auto pre = [&](const c64* r_in, c64* z_out, int q_cur) {
        pmg.apply(rtr_plan, fmm_plan, t_diag, adjoint_transpose, r_in, z_out, q_cur);
    };
    FgmresResult res = run_fgmres_cgs2(rtr_plan, fmm_plan, t_diag, lay.n_dim, q_rhs,
                                       adjoint_transpose, B, X_init, cfg, pre);
    return finalize_output(cluster, lay, rtr_plan, fmm_plan, tmat, energy_idx, B, q_rhs,
                           std::move(res.X_row), adjoint_transpose, res.rel_residual,
                           res.iterations, res.restarts, precond_ms, t0, "FGMRES_PMultigrid");
}

// ============================================================================
// Public: Spanning-Tree + 4-Node Chebyshev Damping + Vector RRE(12)
//         (Ref: Smith, Ford & Sidi, SIAM Rev. 29, 199 (1987); Saad 1993)
// ============================================================================

SolverOutput solve_tree_cheb4_rre_cpu(const ClusterSpec& cluster,
                                      const RTRPlan* rtr_plan,
                                      const FmmPlan* fmm_plan,
                                      const TMatrixTable& tmat,
                                      int energy_idx,
                                      const c64* B,
                                      int q_rhs,
                                      const SolverConfig& cfg,
                                      bool adjoint_transpose,
                                      const c64* X_init) {
    auto t0 = std::chrono::steady_clock::now();
    SingleThreadBlasGuard krylov_blas_guard;  // reference counted; no OpenMP x BLAS pool thrash
    AtomLayout lay = resolve_layout(cluster, rtr_plan, fmm_plan);
    const int N = lay.n_dim;
    const size_t sz = static_cast<size_t>(N) * q_rhs;
    if (N == 0 || q_rhs == 0) {
        return make_empty_output(lay, rtr_plan, fmm_plan, q_rhs, adjoint_transpose, "Tree_Cheb4_RRE");
    }

    std::vector<c64> t_diag = build_t_diag_local(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
    auto tp0 = std::chrono::steady_clock::now();
    SpanningTreePrecond tree;
    tree.build(cluster, lay, rtr_plan, fmm_plan, t_diag, adjoint_transpose);
    double precond_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tp0).count();

    std::vector<c64> X(sz, c64(0.0, 0.0));
    if (X_init != nullptr) std::copy_n(X_init, sz, X.data());
    std::vector<c64> best_X = X;
    std::vector<c64> R(sz), Z(sz), tmp1, tmp2;

    auto rel_norm = [&](const std::vector<c64>& v, double denom) -> double {
        double s2 = 0.0;
        for (size_t i = 0; i < sz; ++i) s2 += std::norm(v[i]);
        return std::sqrt(s2) / std::max(1e-30, denom);
    };
    double b_norm = 0.0;
    for (size_t i = 0; i < sz; ++i) b_norm += std::norm(B[i]);
    b_norm = std::sqrt(b_norm);
    if (b_norm <= 1e-30) {
        return finalize_output(cluster, lay, rtr_plan, fmm_plan, tmat, energy_idx, B, q_rhs,
                               std::move(best_X), adjoint_transpose, 0.0,
                               0, 0, precond_ms, t0, "Tree_Cheb4_RRE");
    }

    // Initial residual
    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose, B, X.data(), R.data(), tmp1, tmp2);
    double best_res = rel_norm(R, b_norm);
    double cur_res = best_res;

    // 4-node damped Chebyshev cycle weights + RRE(12) window
    static constexpr int kWin = 12;
    static constexpr int kMaxCycles = 6;
    static constexpr double kChebBase[4] = {0.502, 0.628, 0.816, 0.962};
    double damp = 1.0;
    int total_iters = 0;
    int cycles = 0;
    std::vector<c64> seq;
    seq.reserve(static_cast<size_t>(kWin + 1) * sz);
    std::vector<c64> X_ext, R_ext(sz);

    while (cycles < kMaxCycles && best_res > cfg.tol && total_iters < std::max(24, cfg.max_iters)) {
        seq.clear();
        seq.insert(seq.end(), X.begin(), X.end());
        int n_terms = 1;
        for (int j = 0; j < kWin; ++j) {
            tree.apply(R.data(), Z.data(), q_rhs);
            const double w = damp * kChebBase[j & 3];
            for (size_t i = 0; i < sz; ++i) X[i] += w * Z[i];
            ++total_iters;
            eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose, B, X.data(), R.data(), tmp1, tmp2);
            cur_res = rel_norm(R, b_norm);
            if (!std::isfinite(cur_res)) {
                // Step blew up; damp and break window to extrapolate finite iterates
                damp = std::max(0.15, damp * 0.5);
                X = best_X;
                break;
            }
            if (cur_res < best_res) {
                best_res = cur_res;
                best_X = X;
            }
            seq.insert(seq.end(), X.begin(), X.end());
            ++n_terms;
            if (cur_res <= cfg.tol) break;
            if (cur_res > 20.0 * std::max(1.0, best_res)) {
                damp = std::max(0.15, damp * 0.5);
                break;
            }
        }
        ++cycles;
        if (best_res <= cfg.tol) break;
        if (n_terms >= 3 && sz <= static_cast<size_t>(std::numeric_limits<int>::max())) {
            double cond_est = 0.0;
            bool ok = extrapolate_vector_mpe_rre(
                seq.data(), n_terms, static_cast<int>(sz), /*mode=RRE*/ 3, X_ext, &cond_est);
            if (ok && X_ext.size() == sz) {
                eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose, B, X_ext.data(), R_ext.data(), tmp1, tmp2);
                double r_ext = rel_norm(R_ext, b_norm);
                if (std::isfinite(r_ext) && r_ext < best_res) {
                    best_res = r_ext;
                    best_X = X_ext;
                    X = X_ext;
                    R = R_ext;
                    continue;
                }
            }
        }
        X = best_X;
        eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose, B, X.data(), R.data(), tmp1, tmp2);
    }

    std::string fb_reason;
    if (best_res > cfg.tol) {
        // Warm-started FGMRES_Tree polish reusing the exact same SpanningTreePrecond
        auto pre = [&](const c64* r_in, c64* z_out, int q_cur) {
            tree.apply(r_in, z_out, q_cur);
        };
        FgmresResult res = run_fgmres_cgs2(rtr_plan, fmm_plan, t_diag, N, q_rhs,
                                           adjoint_transpose, B, best_X.data(), cfg, pre);
        if (std::isfinite(res.rel_residual) && res.rel_residual < best_res) {
            best_X = std::move(res.X_row);
            best_res = res.rel_residual;
            total_iters += res.iterations;
            cycles += res.restarts;
            fb_reason = "tree_cheb4_rre_polish_fgmres";
        }
    }

    SolverOutput out = finalize_output(cluster, lay, rtr_plan, fmm_plan, tmat, energy_idx, B, q_rhs,
                                       std::move(best_X), adjoint_transpose, best_res,
                                       total_iters, cycles, precond_ms, t0, "Tree_Cheb4_RRE");
    out.timings.fallback_reason = fb_reason;
    return out;
}

} // namespace korringa
