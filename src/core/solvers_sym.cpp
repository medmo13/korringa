/**
 * @file solvers_sym.cpp
 * @brief Complex-symmetric reciprocity-gauged multiple-scattering linear solvers:
 *          - Atom-block pivoted complex-symmetric LDL^T on balanced S_b = Lambda S Lambda
 *            with packed lower-triangle storage and FP64 iterative refinement
 *          - Atom-block split Conjugate Orthogonal Conjugate Gradient (COCG) on
 *            F^{-1} S_b F^{-1} (1 matvec/iter, 4-vector short recurrence)
 *
 * Algebraic Identity (korringa G^0 convention, m-independent diagonal t_l):
 *   With (P_tilde)_{lm, l'm'} = (-1)^m delta_{ll'} delta_{m,-m'} (symmetric involution):
 *     (G^0)^T = P_tilde G^0 P_tilde        (verified to 1.16e-15; no (-1)^l factor)
 *     S       = A P_tilde T = S^T          (verified to 6.62e-17)
 *     S_b     = T^{-1/2} S T^{-1/2} = P_tilde - T^{1/2} G^0 P_tilde T^{1/2} = S_b^T
 *   Mapping A X = B (Forward: A = I - T G^0):
 *     S_b Z = T^{-1/2} B,         X = P_tilde T^{1/2} Z
 *   Mapping A^T X = B (Reciprocity: A^T = I - (G^0)^T T):
 *     S_b Z = T^{1/2} P_tilde B,  X = T^{-1/2} Z
 *   For single-atom diagonal blocks (G^0_{aa} = 0), S_b[a,a] = P_tilde_a, whose
 *   symmetric unitary square root F_a (F_a^2 = P_tilde_a, F_a^T = F_a, F_a^{-1} = conj(F_a))
 *   maps every diagonal atom block of S_hat = F^{-1} S_b F^{-1} identically to I.
 *
 * References:
 *   - H. A. van der Vorst and J. B. M. Melissen, IEEE Trans. Magn. 26, 706 (1990) [COCG]
 *   - I. S. Duff, J. K. Reid, N. Munksgaard, and H. B. Nielsen (1979) [Block LDL^T]
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976); J. J. Barton & D. A. Shirley, PRB 32, 1892 (1985)
 */

#include "korringa/solvers_ext.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
void zgemm_(const char* transa, const char* transb,
            const int* m, const int* n, const int* k,
            const korringa::c64* alpha, const korringa::c64* a, const int* lda,
            const korringa::c64* b, const int* ldb,
            const korringa::c64* beta, korringa::c64* c, const int* ldc);
void cgemm_(const char* transa, const char* transb,
            const int* m, const int* n, const int* k,
            const korringa::c32* alpha, const korringa::c32* a, const int* lda,
            const korringa::c32* b, const int* ldb,
            const korringa::c32* beta, korringa::c32* c, const int* ldc);
void zgeev_(const char* jobvl, const char* jobvr,
            const int* n, korringa::c64* a, const int* lda,
            korringa::c64* w,
            korringa::c64* vl, const int* ldvl,
            korringa::c64* vr, const int* ldvr,
            korringa::c64* work, const int* lwork,
            double* rwork, int* info);
}

namespace korringa {

namespace {

// ============================================================================
// Layout, Telemetry, & Operator Helpers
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
    validate_tmatrix_norm_mode(tmat.norm_mode);
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("solvers_sym: energy_idx out of range");
    }
    std::vector<c64> t_diag(static_cast<size_t>(lay.n_dim), c64(0.0, 0.0));
    int n_at = std::min(lay.n_atoms, cluster.n_atoms());
    for (int a = 0; a < n_at; ++a) {
        int l_lim = std::min(lay.atom_lmax[a], tmat.l_max);
        int base = lay.atom_offset[a];
        for (int l = 0; l <= l_lim; ++l) {
            c64 tl = tmat.t_for_atom(energy_idx, a, l, thermal);
            if (!std::isfinite(tl.real()) || !std::isfinite(tl.imag())) {
                throw std::invalid_argument(
                    "solvers_sym: non-finite T-matrix entry at energy_idx=" +
                    std::to_string(energy_idx) + ", atom=" + std::to_string(a) +
                    ", l=" + std::to_string(l));
            }
            for (int m = -l; m <= l; ++m) {
                t_diag[base + lm_to_L(l, m)] = tl;
            }
        }
    }
    return t_diag;
}

bool tmatrix_symmetry_allows_sym(const TMatrixTable& tmat, std::string& reason_out) {
    const auto sym = static_cast<TMatrixSymmetry>(tmat.tmatrix_symmetry);
    if (sym == TMatrixSymmetry::None) {
        reason_out = "tmatrix_symmetry_none";
        return false;
    }
    if (sym == TMatrixSymmetry::ReciprocalKramers) {
        reason_out = "tmatrix_symmetry_kramers";
        return false;
    }
    if (sym != TMatrixSymmetry::Auto && sym != TMatrixSymmetry::ReciprocalOrbital) {
        reason_out = "tmatrix_symmetry_unsupported";
        return false;
    }
    reason_out.clear();
    return true;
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
        throw std::invalid_argument("solvers_sym: both rtr_plan and fmm_plan are null");
    }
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
    tmp1.resize(sz);
    tmp2.resize(sz);
    if (!transpose) {
        apply_g0_f64(rtr_plan, fmm_plan, X_row, tmp1.data(), q, false);
        parallel_for(0, N, [&](int r) {
            c64 td = t_diag[r];
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) {
                R_row[base + c] = B_row[base + c] - (X_row[base + c] - td * tmp1[base + c]);
            }
        }, 256);
    } else {
        parallel_for(0, N, [&](int r) {
            c64 td = t_diag[r];
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) tmp1[base + c] = td * X_row[base + c];
        }, 256);
        apply_g0_f64(rtr_plan, fmm_plan, tmp1.data(), tmp2.data(), q, true);
        parallel_for(0, N, [&](int r) {
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) {
                R_row[base + c] = B_row[base + c] - (X_row[base + c] - tmp2[base + c]);
            }
        }, 256);
    }
}

double frob_norm_f64(const c64* data, size_t len) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < len; ++i) s += std::norm(data[i]);
    return std::sqrt(s);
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

void transpose_row_to_col_f64(int N, int q, const c64* src_row, c64* dst_col) {
    parallel_for(0, N, [&](int r) {
        size_t off = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) dst_col[static_cast<size_t>(c) * N + r] = src_row[off + c];
    }, 256);
}

void transpose_col_to_row_f64(int N, int q, const c64* src_col, c64* dst_row) {
    parallel_for(0, N, [&](int r) {
        size_t off = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) dst_row[off + c] = src_col[static_cast<size_t>(c) * N + r];
    }, 256);
}

// ============================================================================
// Reciprocity Complex-Symmetry Gauge Tables (P_tilde, E, D, T^{1/2})
// ============================================================================

struct SymGauge {
    int n_dim = 0;
    std::vector<int> perm;          // (a, l, m) -> (a, l, -m)
    std::vector<double> sign;       // (-1)^m
    std::vector<double> parity;     // (-1)^l
    std::vector<c64> d_val;         // d_l = 1 (even l), i (odd l); d_l^2 = (-1)^l
    std::vector<c64> d_inv;         // d_l^{-1} = 1 (even l), -i (odd l)
    std::vector<c64> sqrt_t;        // sqrt(t_l)
    std::vector<c64> inv_sqrt_t;    // 1 / sqrt(t_l) for active entries, 0 otherwise
    std::vector<uint8_t> active;    // 1 iff |t_l| > zero_tol
    bool has_inactive = false;
    bool all_inactive = true;
};

SymGauge build_sym_gauge(const AtomLayout& lay,
                         const std::vector<c64>& t_diag,
                         double zero_tol = 1e-12) {
    SymGauge g;
    g.n_dim = lay.n_dim;
    g.perm.resize(g.n_dim);
    g.sign.resize(g.n_dim);
    g.parity.resize(g.n_dim);
    g.d_val.resize(g.n_dim);
    g.d_inv.resize(g.n_dim);
    g.sqrt_t.resize(g.n_dim, c64(0.0, 0.0));
    g.inv_sqrt_t.resize(g.n_dim, c64(0.0, 0.0));
    g.active.resize(g.n_dim, 0);

    for (int a = 0; a < lay.n_atoms; ++a) {
        int base = lay.atom_offset[a];
        int l_max_a = lay.atom_lmax[a];
        for (int l = 0; l <= l_max_a; ++l) {
            // korringa's G^0 obeys (G^0)^T = P_tilde G^0 P_tilde with NO (-1)^l factor
            // (so C = T and D = I, verified to 6.6e-17).
            double par = 1.0;
            c64 dv(1.0, 0.0);
            c64 di(1.0, 0.0);
            for (int m = -l; m <= l; ++m) {
                int idx = base + lm_to_L(l, m);
                int idx_neg = base + lm_to_L(l, -m);
                g.perm[idx] = idx_neg;
                g.sign[idx] = (std::abs(m) & 1) ? -1.0 : 1.0;
                g.parity[idx] = par;
                g.d_val[idx] = dv;
                g.d_inv[idx] = di;
                c64 tl = t_diag[idx];
                if (std::abs(tl) > zero_tol) {
                    c64 st = std::sqrt(tl);
                    g.sqrt_t[idx] = st;
                    g.inv_sqrt_t[idx] = c64(1.0, 0.0) / st;
                    g.active[idx] = 1;
                    g.all_inactive = false;
                } else {
                    g.has_inactive = true;
                }
            }
        }
    }
    return g;
}

// Applies symmetric unitary square-root F_a (F_a^2 = P_tilde_a, F_a^T = F_a, F_a^{-1} = conj(F_a)).
// For m = 0: F = 1. For (m, -m) pair with s = (-1)^m:
//   F_2 = 0.5 * [[1 + i, s*(1 - i)], [s*(1 - i), 1 + i]].
void apply_block_sqrt_ptilde(const AtomLayout& lay,
                             const c64* in_row, c64* out_row, int q, bool inverse) {
    const c64 a_val = inverse ? c64(0.5, -0.5) : c64(0.5, 0.5);
    const c64 b_base = inverse ? c64(0.5, 0.5) : c64(0.5, -0.5);
    parallel_for(0, lay.n_atoms, [&](int a) {
        int base = lay.atom_offset[a];
        int l_max_a = lay.atom_lmax[a];
        for (int l = 0; l <= l_max_a; ++l) {
            int i0 = base + lm_to_L(l, 0);
            std::copy_n(in_row + static_cast<size_t>(i0) * q, q,
                        out_row + static_cast<size_t>(i0) * q);
            for (int m = 1; m <= l; ++m) {
                int ip = base + lm_to_L(l, m);
                int im = base + lm_to_L(l, -m);
                c64 b_val = (m & 1) ? -b_base : b_base;
                const c64* sp = in_row + static_cast<size_t>(ip) * q;
                const c64* sm = in_row + static_cast<size_t>(im) * q;
                c64* dp = out_row + static_cast<size_t>(ip) * q;
                c64* dm = out_row + static_cast<size_t>(im) * q;
                for (int c = 0; c < q; ++c) {
                    c64 vp = sp[c];
                    c64 vm = sm[c];
                    dp[c] = a_val * vp + b_val * vm;
                    dm[c] = b_val * vp + a_val * vm;
                }
            }
        }
    }, 4);
}

// Assemble dense column-major I - G^0 (no division by t_l, works for both RTR and FMM)
void assemble_i_minus_g0_col(const AtomLayout& lay,
                             const RTRPlan* rtr_plan,
                             const FmmPlan* fmm_plan,
                             std::vector<c64>& G_col) {
    int N = lay.n_dim;
    G_col.assign(static_cast<size_t>(N) * N, c64(0.0, 0.0));
    if (rtr_plan != nullptr && rtr_plan->n_dim == N) {
        std::vector<c64> ones(N, c64(1.0, 0.0));
        assemble_system_matrix_cpu_f64(*rtr_plan, ones.data(), G_col.data(), false);
        return;
    }
    if (fmm_plan != nullptr) {
        const int blk = std::min(N, 32);
        std::vector<c64> E(static_cast<size_t>(N) * blk, c64(0.0, 0.0));
        std::vector<c64> Y(static_cast<size_t>(N) * blk, c64(0.0, 0.0));
        for (int c0 = 0; c0 < N; c0 += blk) {
            int cur = std::min(blk, N - c0);
            std::fill_n(E.data(), static_cast<size_t>(N) * cur, c64(0.0, 0.0));
            for (int k = 0; k < cur; ++k) E[static_cast<size_t>(c0 + k) * cur + k] = c64(1.0, 0.0);
            apply_g0_fmm(*fmm_plan, E.data(), Y.data(), cur, false, false);
            for (int k = 0; k < cur; ++k) {
                c64* dst = G_col.data() + static_cast<size_t>(c0 + k) * N;
                for (int r = 0; r < N; ++r) {
                    dst[r] = ((r == c0 + k) ? c64(1.0, 0.0) : c64(0.0, 0.0)) - Y[static_cast<size_t>(r) * cur + k];
                }
            }
        }
        return;
    }
    throw std::invalid_argument("solvers_sym: cannot assemble system matrix without RTR or FMM plan");
}

// Assemble dense column-major A (Forward: I - T G^0; Reciprocity: I - (G^0)^T T)
void assemble_A_col(const AtomLayout& lay,
                    const RTRPlan* rtr_plan,
                    const FmmPlan* fmm_plan,
                    const std::vector<c64>& t_diag,
                    bool adjoint_transpose,
                    std::vector<c64>& A_col) {
    int N = lay.n_dim;
    A_col.assign(static_cast<size_t>(N) * N, c64(0.0, 0.0));
    if (rtr_plan != nullptr && rtr_plan->n_dim == N) {
        assemble_system_matrix_cpu_f64(*rtr_plan, t_diag.data(), A_col.data(), adjoint_transpose);
        return;
    }
    assemble_i_minus_g0_col(lay, nullptr, fmm_plan, A_col);
    // Convert I - G^0 -> I - T G^0 or I - (G^0)^T T
    if (!adjoint_transpose) {
        parallel_for(0, N, [&](int c) {
            c64* col = A_col.data() + static_cast<size_t>(c) * N;
            for (int r = 0; r < N; ++r) {
                if (r == c) continue;
                col[r] *= t_diag[r]; // col[r] was -G^0[r, c]
            }
        }, 16);
    } else {
        std::vector<c64> AT(static_cast<size_t>(N) * N);
        parallel_for(0, N, [&](int c) {
            c64 tc = t_diag[c];
            for (int r = 0; r < N; ++r) {
                if (r == c) {
                    AT[static_cast<size_t>(c) * N + r] = c64(1.0, 0.0);
                } else {
                    AT[static_cast<size_t>(c) * N + r] = A_col[static_cast<size_t>(r) * N + c] * tc;
                }
            }
        }, 16);
        A_col.swap(AT);
    }
}

// ============================================================================
// Safe Dense LU Fallback (optional diagonal balancing)
// ============================================================================

SolverOutput solve_dense_lu_fallback(const ClusterSpec& cluster,
                                     const AtomLayout& lay,
                                     const RTRPlan* rtr_plan,
                                     const FmmPlan* fmm_plan,
                                     const TMatrixTable& tmat,
                                     int energy_idx,
                                     const std::vector<c64>& t_diag,
                                     const c64* B_row,
                                     int q,
                                     const SolverConfig& cfg,
                                     bool adjoint_transpose,
                                     std::chrono::steady_clock::time_point t0,
                                     const std::string& label) {
    int N = lay.n_dim;
    size_t sz = static_cast<size_t>(N) * q;
    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = N;
    out.q_rhs = q;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row, B_row + sz);

    if (N == 0 || q == 0) {
        out.C_total = out.C_direct;
        return out;
    }

    std::vector<c64> A_col;
    assemble_A_col(lay, rtr_plan, fmm_plan, t_diag, adjoint_transpose, A_col);

    // Optional symmetric diagonal equilibration when solving balanced dense LU fallback
    std::vector<double> dscale(N, 1.0);
    bool use_eq = cfg.use_diagonal_balancing;
    if (use_eq) {
        for (int i = 0; i < N; ++i) {
            double col_max = 0.0;
            const c64* col = A_col.data() + static_cast<size_t>(i) * N;
            for (int r = 0; r < N; ++r) col_max = std::max(col_max, std::abs(col[r]));
            dscale[i] = (col_max > 1e-30) ? (1.0 / col_max) : 1.0;
        }
        parallel_for(0, N, [&](int c) {
            double sc = dscale[c];
            c64* col = A_col.data() + static_cast<size_t>(c) * N;
            for (int r = 0; r < N; ++r) col[r] *= sc;
        }, 16);
    }

    std::vector<int> ipiv(N);
    int info = 0;
    zgetrf_(&N, &N, A_col.data(), &N, ipiv.data(), &info);
    if (info != 0) {
        throw std::runtime_error(label + ": dense LU fallback zgetrf_ failed info=" + std::to_string(info));
    }

    std::vector<c64> X_col(sz);
    transpose_row_to_col_f64(N, q, B_row, X_col.data());
    char trans_n = 'N';
    zgetrs_(&trans_n, &N, &q, A_col.data(), &N, ipiv.data(), X_col.data(), &N, &info);
    if (info != 0) {
        throw std::runtime_error(label + ": dense LU fallback zgetrs_ failed info=" + std::to_string(info));
    }
    if (use_eq) {
        for (int c = 0; c < q; ++c) {
            c64* xcol = X_col.data() + static_cast<size_t>(c) * N;
            for (int r = 0; r < N; ++r) xcol[r] *= dscale[r];
        }
    }

    out.C_total.resize(sz);
    transpose_col_to_row_f64(N, q, X_col.data(), out.C_total.data());

    std::vector<c64> R_row(sz), tmp1, tmp2;
    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q, adjoint_transpose,
                      B_row, out.C_total.data(), R_row.data(), tmp1, tmp2);
    double b_norm = frob_norm_f64(B_row, sz);
    double rel_res = (b_norm > 0.0) ? (frob_norm_f64(R_row.data(), sz) / b_norm) : 0.0;

    out.certificate = make_cert(cluster, lay, tmat, energy_idx, rtr_plan, fmm_plan, rel_res);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    out.timings.iterations = 1;
    out.timings.final_rel_residual = rel_res;
    out.timings.solve_ms = ms;
    out.timings.total_ms = ms;
    out.timings.host_rss_mib = std::max(peak_host_rss_mib(), current_host_rss_mib());
    out.timings.method_used = label;
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
    out.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
    return out;
}

// ============================================================================
// Packed Lower-Triangle Atom-Block Pivoted Complex-Symmetric LDL^T Kernel
// ============================================================================

template <typename Scalar>
struct BlockLdlFactor {
    int n_dim = 0;
    std::vector<int> starts;               // [np + 1] panel boundaries (atom-aligned)
    std::vector<std::vector<Scalar>> F;    // [np] panel k stores (n_dim - starts[k]) x b_k col-major
    std::vector<std::vector<Scalar>> Dinv; // [np] inverted diagonal block b_k x b_k col-major
};

inline void gemm_dispatch(char ta, char tb, int m, int n, int k,
                          c64 alpha, const c64* A, int lda,
                          const c64* B, int ldb, c64 beta, c64* C, int ldc) {
    zgemm_(&ta, &tb, &m, &n, &k, &alpha, A, &lda, B, &ldb, &beta, C, &ldc);
}

inline void gemm_dispatch(char ta, char tb, int m, int n, int k,
                          c32 alpha, const c32* A, int lda,
                          const c32* B, int ldb, c32 beta, c32* C, int ldc) {
    cgemm_(&ta, &tb, &m, &n, &k, &alpha, A, &lda, B, &ldb, &beta, C, &ldc);
}

template <typename Scalar>
bool factor_block_ldl(BlockLdlFactor<Scalar>& fac, double& max_growth_out) {
    const int N = fac.n_dim;
    const int np = static_cast<int>(fac.starts.size()) - 1;
    fac.Dinv.resize(np);

    double s_max = 0.0;
    for (int k = 0; k < np; ++k) {
        const auto& pk = fac.F[k];
        for (size_t i = 0; i < pk.size(); ++i) {
            double v = std::abs(c64(static_cast<double>(pk[i].real()),
                                    static_cast<double>(pk[i].imag())));
            if (v > s_max) s_max = v;
        }
    }
    if (s_max <= 0.0 || !std::isfinite(s_max)) return false;

    std::vector<Scalar> W_buf;
    std::vector<c64> D64, Dinv64;
    std::vector<int> ipiv;
    char trans_n = 'N';
    double f_max = 0.0;

    for (int k = 0; k < np; ++k) {
        int s = fac.starts[k];
        int e = fac.starts[k + 1];
        int b = e - s;
        int ld = N - s;
        int tail = N - e;
        Scalar* Fk = fac.F[k].data();

        // Invert diagonal pivot block D_k in FP64 (guarantees well-conditioned block inverse)
        D64.resize(static_cast<size_t>(b) * b);
        Dinv64.assign(static_cast<size_t>(b) * b, c64(0.0, 0.0));
        for (int col = 0; col < b; ++col) {
            Dinv64[static_cast<size_t>(col) * b + col] = c64(1.0, 0.0);
            for (int row = 0; row < b; ++row) {
                const Scalar& v = Fk[static_cast<size_t>(col) * ld + row];
                D64[static_cast<size_t>(col) * b + row] =
                    c64(static_cast<double>(v.real()), static_cast<double>(v.imag()));
            }
        }
        ipiv.resize(b);
        int info = 0;
        zgetrf_(&b, &b, D64.data(), &b, ipiv.data(), &info);
        if (info != 0) return false;
        zgetrs_(&trans_n, &b, &b, D64.data(), &b, ipiv.data(), Dinv64.data(), &b, &info);
        if (info != 0) return false;

        fac.Dinv[k].resize(static_cast<size_t>(b) * b);
        for (size_t i = 0; i < Dinv64.size(); ++i) {
            if (!std::isfinite(Dinv64[i].real()) || !std::isfinite(Dinv64[i].imag())) return false;
            fac.Dinv[k][i] = Scalar(static_cast<decltype(std::declval<Scalar>().real())>(Dinv64[i].real()),
                                    static_cast<decltype(std::declval<Scalar>().real())>(Dinv64[i].imag()));
        }

        if (tail > 0) {
            // W = S_tail * D_inv[k]  (tail x b)
            W_buf.resize(static_cast<size_t>(tail) * b);
            const Scalar* S_tail = Fk + b;
            Scalar one(1, 0), zero(0, 0), neg_one(-1, 0);
            gemm_dispatch('N', 'N', tail, b, b, one, S_tail, ld,
                          fac.Dinv[k].data(), b, zero, W_buf.data(), tail);

            // Schur update of lower-triangle panels j > k (symmetric: 'N', 'T' — NOT 'C'!)
            parallel_for(k + 1, np, [&](int j) {
                int sj = fac.starts[j];
                int ej = fac.starts[j + 1];
                int bj = ej - sj;
                int ldj = N - sj;
                int off_j = sj - e;
                int rows_j = N - sj;
                gemm_dispatch('N', 'T', rows_j, bj, b, neg_one,
                              W_buf.data() + off_j, tail,
                              S_tail + off_j, ld,
                              one, fac.F[j].data(), ldj);
            }, 1);

            // Store L_tail = W into panel k's lower rows
            for (int col = 0; col < b; ++col) {
                std::copy_n(W_buf.data() + static_cast<size_t>(col) * tail, tail,
                            Fk + static_cast<size_t>(col) * ld + b);
                for (int r = 0; r < tail; ++r) {
                    const Scalar& v = W_buf[static_cast<size_t>(col) * tail + r];
                    double av = std::abs(c64(static_cast<double>(v.real()),
                                             static_cast<double>(v.imag())));
                    if (av > f_max) f_max = av;
                }
            }
        }
    }
    max_growth_out = f_max / s_max;
    return std::isfinite(max_growth_out);
}

template <typename Scalar>
void solve_block_ldl(const BlockLdlFactor<Scalar>& fac, Scalar* Y_col, int q) {
    const int N = fac.n_dim;
    const int np = static_cast<int>(fac.starts.size()) - 1;
    const Scalar one(1, 0), zero(0, 0), neg_one(-1, 0);
    std::vector<Scalar> tmp;

    // 1. Forward solve: L y = b
    for (int k = 0; k < np; ++k) {
        int s = fac.starts[k];
        int e = fac.starts[k + 1];
        int b = e - s;
        int ld = N - s;
        int tail = N - e;
        if (tail > 0) {
            gemm_dispatch('N', 'N', tail, q, b, neg_one,
                          fac.F[k].data() + b, ld,
                          Y_col + s, N, one, Y_col + e, N);
        }
    }

    // 2. Diagonal block solve: D w = y
    for (int k = 0; k < np; ++k) {
        int s = fac.starts[k];
        int e = fac.starts[k + 1];
        int b = e - s;
        tmp.resize(static_cast<size_t>(b) * q);
        gemm_dispatch('N', 'N', b, q, b, one,
                      fac.Dinv[k].data(), b,
                      Y_col + s, N, zero, tmp.data(), b);
        for (int c = 0; c < q; ++c) {
            std::copy_n(tmp.data() + static_cast<size_t>(c) * b, b,
                        Y_col + static_cast<size_t>(c) * N + s);
        }
    }

    // 3. Backward solve: L^T z = w  (algebraic transpose 'T', NOT 'C'!)
    for (int k = np - 1; k >= 0; --k) {
        int s = fac.starts[k];
        int e = fac.starts[k + 1];
        int b = e - s;
        int ld = N - s;
        int tail = N - e;
        if (tail > 0) {
            gemm_dispatch('T', 'N', b, q, tail, neg_one,
                          fac.F[k].data() + b, ld,
                          Y_col + e, N, one, Y_col + s, N);
        }
    }
}

// ============================================================================
// Gauge Forward/Backward Mapping Helpers for Active-Set S_b Z = F
// ============================================================================

// Maps residual R_row (row-major [N x q]) of A X = B (or A^T X = B) to F_col [n_act x q]
void map_rhs_to_sym(const SymGauge& g,
                    const std::vector<int>& act_idx,
                    int n_act,
                    int q,
                    bool adjoint_transpose,
                    const c64* R_row,
                    c64* F_col,
                    double scale = 1.0) {
    parallel_for(0, n_act, [&](int ia) {
        int r = act_idx[ia];
        if (!adjoint_transpose) {
            c64 fac = g.d_inv[r] * g.inv_sqrt_t[r] * scale;
            const c64* src = R_row + static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) F_col[static_cast<size_t>(c) * n_act + ia] = fac * src[c];
        } else {
            int pr = g.perm[r];
            c64 fac = g.d_val[r] * g.sqrt_t[r] * (g.sign[r] * scale);
            const c64* src = R_row + static_cast<size_t>(pr) * q;
            for (int c = 0; c < q; ++c) F_col[static_cast<size_t>(c) * n_act + ia] = fac * src[c];
        }
    }, 256);
}

// Maps Z_col [n_act x q] back to solution update dX_row (row-major [N x q])
void map_sym_to_sol(const SymGauge& g,
                    const std::vector<int>& act_idx,
                    int n_act,
                    int N,
                    int q,
                    bool adjoint_transpose,
                    const c64* Z_col,
                    c64* X_row,
                    double scale,
                    bool accum) {
    if (!accum) std::fill_n(X_row, static_cast<size_t>(N) * q, c64(0.0, 0.0));
    if (!adjoint_transpose) {
        // x_a = P_tilde (d t^{1/2}) z  =>  x[perm[r]] = sign[r] * d[r] * sqrt(t[r]) * z[r]
        // Equivalently: x[r] = sign[r] * d[r] * sqrt(t[r]) * z[perm[r]]
        std::vector<int> inv_act(N, -1);
        for (int ia = 0; ia < n_act; ++ia) inv_act[act_idx[ia]] = ia;
        parallel_for(0, n_act, [&](int ia) {
            int r = act_idx[ia];
            int pr = g.perm[r];
            int ipr = inv_act[pr];
            c64 fac = g.sign[r] * g.d_val[r] * g.sqrt_t[r] * scale;
            c64* dst = X_row + static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) {
                c64 add = fac * Z_col[static_cast<size_t>(c) * n_act + ipr];
                if (accum) dst[c] += add;
                else dst[c] = add;
            }
        }, 256);
    } else {
        // x_a = (d^{-1} t^{-1/2}) z
        parallel_for(0, n_act, [&](int ia) {
            int r = act_idx[ia];
            c64 fac = g.d_inv[r] * g.inv_sqrt_t[r] * scale;
            c64* dst = X_row + static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) {
                c64 add = fac * Z_col[static_cast<size_t>(c) * n_act + ia];
                if (accum) dst[c] += add;
                else dst[c] = add;
            }
        }, 256);
    }
}

// Assemble packed atom-aligned panels of S_b on active indices and verify symmetry
template <typename Scalar>
bool build_sb_panels(const AtomLayout& lay,
                     const SymGauge& g,
                     const std::vector<int>& act_idx,
                     const std::vector<c64>& G_col,
                     int target_panel_nb,
                     BlockLdlFactor<Scalar>& fac,
                     double& asym_rel_out) {
    const int N = lay.n_dim;
    const int n_act = static_cast<int>(act_idx.size());
    fac.n_dim = n_act;
    fac.starts.clear();
    fac.starts.push_back(0);

    // Group whole atoms into panels of at least target_panel_nb active rows
    // so every (l, m) / (l, -m) pair stays strictly inside a single pivot block.
    int cur_end = 0;
    for (int a = 0; a < lay.n_atoms; ++a) {
        int cnt = 0;
        for (int idx = lay.atom_offset[a]; idx < lay.atom_offset[a + 1]; ++idx) {
            if (g.active[idx]) ++cnt;
        }
        cur_end += cnt;
        if (cnt > 0 && (cur_end - fac.starts.back() >= target_panel_nb)) {
            fac.starts.push_back(cur_end);
        }
    }
    if (fac.starts.back() != n_act) fac.starts.push_back(n_act);

    // Atom index lookup per global DOF for boundary verification and diagonal vs off-diagonal test
    std::vector<int> dof_atom(N, 0);
    for (int a = 0; a < lay.n_atoms; ++a) {
        for (int idx = lay.atom_offset[a]; idx < lay.atom_offset[a + 1]; ++idx) {
            dof_atom[idx] = a;
        }
    }

    // Runtime invariant check (never compiled out in Release):
    // every panel boundary must align on atom boundaries and keep (l,m)/(l,-m) pairs together.
    if (fac.starts.empty() || fac.starts.front() != 0 || fac.starts.back() != n_act) {
        throw std::logic_error("build_sb_panels: invalid panel start/end bounds");
    }
    const int np = static_cast<int>(fac.starts.size()) - 1;
    std::vector<int> col_to_pan(n_act, -1);
    std::vector<int> inv_act(N, -1);
    for (int k = 0; k < np; ++k) {
        int s = fac.starts[k];
        int e = fac.starts[k + 1];
        if (s >= e) {
            throw std::logic_error("build_sb_panels: empty or non-monotonic panel");
        }
        if (k > 0 && dof_atom[act_idx[s - 1]] == dof_atom[act_idx[s]]) {
            throw std::logic_error("build_sb_panels: panel boundary splits an atom block");
        }
        for (int ic = s; ic < e; ++ic) {
            col_to_pan[ic] = k;
            inv_act[act_idx[ic]] = ic;
        }
    }
    for (int ic = 0; ic < n_act; ++ic) {
        int pr = g.perm[act_idx[ic]];
        int ipr = (pr >= 0 && pr < N) ? inv_act[pr] : -1;
        if (ipr < 0 || col_to_pan[ic] != col_to_pan[ipr]) {
            throw std::logic_error(
                "build_sb_panels: (l, m) / (l, -m) partner split across adjacent panels");
        }
    }

    fac.F.resize(np);

    auto sb_entry = [&](int r, int c) -> c64 {
        if (dof_atom[r] == dof_atom[c]) {
            return (r == g.perm[c]) ? c64(g.sign[c], 0.0) : c64(0.0, 0.0);
        }
        // G_col holds I - G^0, so off-diagonal G_col = -G^0
        c64 gv = G_col[static_cast<size_t>(g.perm[c]) * N + r];
        return (g.d_inv[r] * g.sqrt_t[r]) * gv * (g.sign[c] * g.d_val[c] * g.sqrt_t[c]);
    };

    // Quick full symmetry verification in FP64
    std::vector<double> asym_part(std::max(1, np), 0.0);
    std::vector<double> norm_part(std::max(1, np), 0.0);
    parallel_for(0, np, [&](int k) {
        int s = fac.starts[k];
        int e = fac.starts[k + 1];
        int b = e - s;
        int ld = n_act - s;
        fac.F[k].assign(static_cast<size_t>(ld) * b, Scalar(0, 0));
        double local_asym = 0.0;
        double local_norm = 0.0;
        for (int col_off = 0; col_off < b; ++col_off) {
            int ic = s + col_off;
            int gc = act_idx[ic];
            for (int row_off = 0; row_off < ld; ++row_off) {
                int ir = s + row_off;
                int gr = act_idx[ir];
                c64 val = sb_entry(gr, gc);
                if (ir > ic) {
                    c64 val_t = sb_entry(gc, gr);
                    local_asym += std::norm(val - val_t);
                    local_norm += 2.0 * std::norm(val);
                    val = 0.5 * (val + val_t); // Exact symmetrization after verified check
                } else if (ir == ic) {
                    local_norm += std::norm(val);
                } else {
                    c64 val_t = sb_entry(gc, gr);
                    val = 0.5 * (val + val_t);
                }
                fac.F[k][static_cast<size_t>(col_off) * ld + row_off] =
                    Scalar(static_cast<decltype(std::declval<Scalar>().real())>(val.real()),
                           static_cast<decltype(std::declval<Scalar>().real())>(val.imag()));
            }
        }
        asym_part[k] = local_asym;
        norm_part[k] = local_norm;
    }, 1);

    double total_asym = 0.0, total_norm = 0.0;
    for (int k = 0; k < np; ++k) {
        total_asym += asym_part[k];
        total_norm += norm_part[k];
    }
    asym_rel_out = (total_norm > 0.0) ? std::sqrt(total_asym / total_norm) : 0.0;
    return std::isfinite(asym_rel_out) && (asym_rel_out <= 1e-10);
}

template <typename Scalar>
bool run_ldl_typed(const AtomLayout& lay,
                   const RTRPlan* rtr_plan,
                   const FmmPlan* fmm_plan,
                   const std::vector<c64>& t_diag,
                   const SymGauge& g,
                   const std::vector<int>& act_idx,
                   const std::vector<int>& inact_idx,
                   const std::vector<c64>& G_col,
                   const c64* B_row,
                   int q,
                   bool adjoint_transpose,
                   const SolverConfig& cfg,
                   std::vector<c64>& X_out,
                   double& rel_res_out,
                   int& ref_steps_out,
                   double& asym_out,
                   double& growth_out) {
    const int N = lay.n_dim;
    const int n_act = static_cast<int>(act_idx.size());
    const size_t sz = static_cast<size_t>(N) * q;
    X_out.assign(sz, c64(0.0, 0.0));
    ref_steps_out = 0;

    // Handle trivial all-inactive case
    if (n_act == 0) {
        std::copy_n(B_row, sz, X_out.data());
        rel_res_out = 0.0;
        asym_out = 0.0;
        growth_out = 1.0;
        return true;
    }

    // Decouple inactive (|t_l| <= 1e-12) rows cleanly without dividing by zero
    std::vector<c64> B_eff(B_row, B_row + sz);
    if (!inact_idx.empty() && !adjoint_transpose) {
        std::vector<c64> B_inact(sz, c64(0.0, 0.0)), tmp(sz);
        for (int ii : inact_idx) {
            std::copy_n(B_row + static_cast<size_t>(ii) * q, q,
                        B_inact.data() + static_cast<size_t>(ii) * q);
            std::copy_n(B_row + static_cast<size_t>(ii) * q, q,
                        X_out.data() + static_cast<size_t>(ii) * q);
        }
        apply_g0_f64(rtr_plan, fmm_plan, B_inact.data(), tmp.data(), q, false);
        for (int ia : act_idx) {
            size_t off = static_cast<size_t>(ia) * q;
            for (int c = 0; c < q; ++c) B_eff[off + c] += t_diag[ia] * tmp[off + c];
        }
    }

    // Keep whole-atom pivots (panel target ~1 for tiny N, ~64 for larger N)
    const int panel_nb = (n_act <= 256) ? 1 : 64;
    BlockLdlFactor<Scalar> fac;
    if (!build_sb_panels(lay, g, act_idx, G_col, panel_nb, fac, asym_out)) {
        return false;
    }
    if (!factor_block_ldl(fac, growth_out)) {
        return false;
    }

    // First solve on active indices
    std::vector<c64> F_col(static_cast<size_t>(n_act) * q);
    std::vector<Scalar> Z_col(static_cast<size_t>(n_act) * q);
    map_rhs_to_sym(g, act_idx, n_act, q, adjoint_transpose, B_eff.data(), F_col.data(), 1.0);
    for (size_t i = 0; i < F_col.size(); ++i) {
        Z_col[i] = Scalar(static_cast<decltype(std::declval<Scalar>().real())>(F_col[i].real()),
                          static_cast<decltype(std::declval<Scalar>().real())>(F_col[i].imag()));
    }
    solve_block_ldl(fac, Z_col.data(), q);
    for (size_t i = 0; i < F_col.size(); ++i) {
        F_col[i] = c64(static_cast<double>(Z_col[i].real()),
                       static_cast<double>(Z_col[i].imag()));
    }
    map_sym_to_sol(g, act_idx, n_act, N, q, adjoint_transpose, F_col.data(), X_out.data(), 1.0, false);

    if (!inact_idx.empty()) {
        if (!adjoint_transpose) {
            for (int ii : inact_idx) {
                std::copy_n(B_row + static_cast<size_t>(ii) * q, q,
                            X_out.data() + static_cast<size_t>(ii) * q);
            }
        } else {
            std::vector<c64> TX(sz, c64(0.0, 0.0)), tmp(sz);
            for (int ia : act_idx) {
                size_t off = static_cast<size_t>(ia) * q;
                for (int c = 0; c < q; ++c) TX[off + c] = t_diag[ia] * X_out[off + c];
            }
            apply_g0_f64(rtr_plan, fmm_plan, TX.data(), tmp.data(), q, true);
            for (int ii : inact_idx) {
                size_t off = static_cast<size_t>(ii) * q;
                for (int c = 0; c < q; ++c) X_out[off + c] = B_row[off + c] + tmp[off + c];
            }
        }
    }

    // Verify true residual in FP64 against unscaled A X = B
    std::vector<c64> R_row(sz), tmp1, tmp2;
    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q, adjoint_transpose,
                      B_row, X_out.data(), R_row.data(), tmp1, tmp2);
    double b_norm = frob_norm_f64(B_row, sz);
    double r_norm = frob_norm_f64(R_row.data(), sz);
    double rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;
    if (!std::isfinite(rel_res)) return false;

    // FP64 iterative refinement
    int max_ir = (cfg.precision == PrecisionMode::FP32) ? 0 : std::max(0, cfg.max_refinement_steps);
    std::vector<c64> dX_row(sz);
    for (int it = 0; it < max_ir; ++it) {
        if (rel_res <= cfg.refinement_tol || r_norm == 0.0) break;
        // Scale residual on active rows before narrowing to FP32 to prevent under/overflow
        map_rhs_to_sym(g, act_idx, n_act, q, adjoint_transpose, R_row.data(), F_col.data(), 1.0);
        double f_norm = frob_norm_f64(F_col.data(), F_col.size());
        if (f_norm == 0.0 || !std::isfinite(f_norm)) break;
        double inv_f = 1.0 / f_norm;
        for (size_t i = 0; i < F_col.size(); ++i) {
            c64 v = F_col[i] * inv_f;
            Z_col[i] = Scalar(static_cast<decltype(std::declval<Scalar>().real())>(v.real()),
                              static_cast<decltype(std::declval<Scalar>().real())>(v.imag()));
        }
        solve_block_ldl(fac, Z_col.data(), q);
        for (size_t i = 0; i < F_col.size(); ++i) {
            F_col[i] = c64(static_cast<double>(Z_col[i].real()),
                           static_cast<double>(Z_col[i].imag()));
        }
        map_sym_to_sol(g, act_idx, n_act, N, q, adjoint_transpose,
                       F_col.data(), dX_row.data(), f_norm, false);
        if (!inact_idx.empty() && adjoint_transpose) {
            std::vector<c64> Tdx(sz, c64(0.0, 0.0)), gt(sz);
            for (int ia : act_idx) {
                size_t off = static_cast<size_t>(ia) * q;
                for (int c = 0; c < q; ++c) Tdx[off + c] = t_diag[ia] * dX_row[off + c];
            }
            apply_g0_f64(rtr_plan, fmm_plan, Tdx.data(), gt.data(), q, true);
            for (int ii : inact_idx) {
                size_t off = static_cast<size_t>(ii) * q;
                for (int c = 0; c < q; ++c) dX_row[off + c] = R_row[off + c] + gt[off + c];
            }
        } else if (!inact_idx.empty()) {
            for (int ii : inact_idx) {
                std::copy_n(R_row.data() + static_cast<size_t>(ii) * q, q,
                            dX_row.data() + static_cast<size_t>(ii) * q);
            }
        }

        for (size_t i = 0; i < sz; ++i) X_out[i] += dX_row[i];
        eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q, adjoint_transpose,
                          B_row, X_out.data(), R_row.data(), tmp1, tmp2);
        double next_norm = frob_norm_f64(R_row.data(), sz);
        double next_rel = (b_norm > 0.0) ? (next_norm / b_norm) : 0.0;
        if (!std::isfinite(next_rel) || next_rel > rel_res) {
            for (size_t i = 0; i < sz; ++i) X_out[i] -= dX_row[i];
            break;
        }
        double prev_rel = rel_res;
        r_norm = next_norm;
        rel_res = next_rel;
        ++ref_steps_out;
        if (next_rel > 0.99 * prev_rel && rel_res < 1e-10) break;
    }

    rel_res_out = rel_res;
    return std::isfinite(rel_res) && (rel_res <= 1e-2);
}

// ============================================================================
// Multi-Atom-Block Symmetric Square-Root Split Helpers (cocg_block_atoms > 1)
// ============================================================================

struct MultiAtomSymBlock {
    std::vector<int> atoms;
    int dim = 0;
    std::vector<c64> F_fwd; // [dim x dim] symmetric: F^2 = S_b[k, k]
    std::vector<c64> F_inv; // [dim x dim] symmetric: F^{-1} S_b[k, k] F^{-1} = I
    bool valid = false;
};

bool invert_c64_square(int n, std::vector<c64> A, std::vector<c64>& A_inv) {
    A_inv.assign(static_cast<size_t>(n) * n, c64(0.0, 0.0));
    for (int i = 0; i < n; ++i) A_inv[static_cast<size_t>(i) * n + i] = c64(1.0, 0.0);
    std::vector<int> ipiv(n);
    int info = 0;
    zgetrf_(&n, &n, A.data(), &n, ipiv.data(), &info);
    if (info != 0) return false;
    char trans_n = 'N';
    zgetrs_(&trans_n, &n, &n, A.data(), &n, ipiv.data(), A_inv.data(), &n, &info);
    return (info == 0);
}

// Computes symmetric F and F^{-1} satisfying F^2 = S and F^T = F via phase-rotated
// Denman-Beavers iteration (avoids the (-inf, 0] branch cut on P_tilde eigenvalues).
bool compute_sym_sqrt_denman_beavers(int n,
                                     const std::vector<c64>& S_in,
                                     std::vector<c64>& F_out,
                                     std::vector<c64>& F_inv_out) {
    if (n <= 0) return false;
    const size_t n2 = static_cast<size_t>(n) * n;

    // Symmetrize S_in
    std::vector<c64> S(n2);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            S[static_cast<size_t>(j) * n + i] =
                0.5 * (S_in[static_cast<size_t>(j) * n + i] + S_in[static_cast<size_t>(i) * n + j]);
        }
    }

    // Probe eigenvalues of S to place the branch cut inside the largest angular gap
    double phi = -0.5 * PI; // default: rotates +-1 to +-i
    {
        std::vector<c64> S_eig = S;
        std::vector<c64> w(n);
        std::vector<double> rwork(2 * n, 0.0);
        const char jobn = 'N';
        int ld = 1, lwork = -1, info = 0;
        c64 wq(0.0, 0.0);
        zgeev_(&jobn, &jobn, &n, S_eig.data(), &n, w.data(),
               nullptr, &ld, nullptr, &ld, &wq, &lwork, rwork.data(), &info);
        if (info == 0) {
            lwork = std::max(1, static_cast<int>(wq.real()) + 1);
            std::vector<c64> work(lwork);
            zgeev_(&jobn, &jobn, &n, S_eig.data(), &n, w.data(),
                   nullptr, &ld, nullptr, &ld, work.data(), &lwork, rwork.data(), &info);
        }
        if (info == 0) {
            std::vector<double> angles;
            angles.reserve(n);
            for (int i = 0; i < n; ++i) {
                double av = std::abs(w[i]);
                if (!std::isfinite(av) || av < 1e-9) return false;
                angles.push_back(std::atan2(w[i].imag(), w[i].real()));
            }
            std::sort(angles.begin(), angles.end());
            double best_gap = -1.0;
            double best_mid = PI * 0.5;
            for (size_t i = 0; i + 1 < angles.size(); ++i) {
                double gap = angles[i + 1] - angles[i];
                if (gap > best_gap) {
                    best_gap = gap;
                    best_mid = 0.5 * (angles[i] + angles[i + 1]);
                }
            }
            double wrap_gap = (angles.front() + TWO_PI) - angles.back();
            if (wrap_gap > best_gap) {
                best_gap = wrap_gap;
                best_mid = angles.back() + 0.5 * wrap_gap;
            }
            phi = best_mid - PI;
        }
    }

    const c64 rot_neg(std::cos(phi), -std::sin(phi));       // e^{-i * phi}
    const c64 rot_pos_half(std::cos(0.5 * phi), std::sin(0.5 * phi));  // e^{+i * phi/2}
    const c64 rot_neg_half(std::cos(0.5 * phi), -std::sin(0.5 * phi)); // e^{-i * phi/2}

    std::vector<c64> Y(n2), Z(n2, c64(0.0, 0.0));
    for (size_t i = 0; i < n2; ++i) Y[i] = S[i] * rot_neg;
    for (int i = 0; i < n; ++i) Z[static_cast<size_t>(i) * n + i] = c64(1.0, 0.0);

    std::vector<c64> Y_inv, Z_inv, Y_next(n2), Z_next(n2);
    bool converged = false;
    for (int it = 0; it < 32; ++it) {
        if (!invert_c64_square(n, Y, Y_inv) || !invert_c64_square(n, Z, Z_inv)) {
            return false;
        }
        double nY = frob_norm_f64(Y.data(), n2);
        double nZ = frob_norm_f64(Z.data(), n2);
        double nYi = frob_norm_f64(Y_inv.data(), n2);
        double nZi = frob_norm_f64(Z_inv.data(), n2);
        if (nY <= 0.0 || nZ <= 0.0 || !std::isfinite(nYi) || !std::isfinite(nZi)) {
            return false;
        }
        double gamma = std::pow((nYi * nZi) / (nY * nZ), 0.25);
        gamma = std::clamp(gamma, 1e-3, 1e3);
        if (it >= 6 && std::abs(gamma - 1.0) < 0.05) gamma = 1.0;
        double inv_g = 1.0 / gamma;

        double diff2 = 0.0, zn2 = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i <= j; ++i) {
                size_t ij = static_cast<size_t>(j) * n + i;
                size_t ji = static_cast<size_t>(i) * n + j;
                c64 yn = 0.25 * (gamma * (Y[ij] + Y[ji]) + inv_g * (Z_inv[ij] + Z_inv[ji]));
                c64 zn = 0.25 * (gamma * (Z[ij] + Z[ji]) + inv_g * (Y_inv[ij] + Y_inv[ji]));
                if (!std::isfinite(yn.real()) || !std::isfinite(yn.imag()) ||
                    !std::isfinite(zn.real()) || !std::isfinite(zn.imag())) {
                    return false;
                }
                Y_next[ij] = Y_next[ji] = yn;
                Z_next[ij] = Z_next[ji] = zn;
                double mult = (i == j) ? 1.0 : 2.0;
                diff2 += mult * std::norm(zn - Z[ij]);
                zn2 += mult * std::norm(zn);
            }
        }
        Y.swap(Y_next);
        Z.swap(Z_next);
        if (zn2 > 0.0 && std::sqrt(diff2 / zn2) < 1e-13) {
            converged = true;
            break;
        }
    }
    if (!converged) return false;

    F_out.resize(n2);
    F_inv_out.resize(n2);
    for (size_t i = 0; i < n2; ++i) {
        F_out[i] = Y[i] * rot_pos_half;
        F_inv_out[i] = Z[i] * rot_neg_half;
    }

    // Verify F_inv * S * F_inv == I and F_inv^T == F_inv
    std::vector<c64> tmp(n2), chk(n2);
    const c64 one(1.0, 0.0), zero(0.0, 0.0);
    zgemm_("N", "N", &n, &n, &n, &one, S.data(), &n, F_inv_out.data(), &n, &zero, tmp.data(), &n);
    zgemm_("N", "N", &n, &n, &n, &one, F_inv_out.data(), &n, tmp.data(), &n, &zero, chk.data(), &n);
    double err2 = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            c64 target = (i == j) ? c64(1.0, 0.0) : c64(0.0, 0.0);
            err2 += std::norm(chk[static_cast<size_t>(j) * n + i] - target);
        }
    }
    return std::isfinite(err2) && (std::sqrt(err2 / static_cast<double>(n)) <= 1e-9);
}

std::vector<MultiAtomSymBlock> build_multi_atom_cocg_blocks(const ClusterSpec& cluster,
                                                            const AtomLayout& lay,
                                                            const RTRPlan* rtr_plan,
                                                            const FmmPlan* fmm_plan,
                                                            const std::vector<c64>& t_diag,
                                                            const SymGauge& g,
                                                            int block_atoms) {
    std::vector<MultiAtomSymBlock> blocks;
    const int n_at = lay.n_atoms;
    const RTRPlan* sub_plan = (rtr_plan != nullptr) ? rtr_plan
                                                    : ((fmm_plan != nullptr) ? fmm_plan->near_plan.get() : nullptr);
    if (n_at <= 0 || block_atoms <= 1 || sub_plan == nullptr || sub_plan->n_atoms != n_at) {
        return blocks;
    }

    const int k_grp = std::min(block_atoms, n_at);
    std::vector<uint8_t> used(n_at, 0);
    std::vector<int> remaining(n_at);
    for (int i = 0; i < n_at; ++i) remaining[i] = i;

    auto dist2 = [&](int a, int b) -> double {
        double dx = cluster.atoms[a].x - cluster.atoms[b].x;
        double dy = cluster.atoms[a].y - cluster.atoms[b].y;
        double dz = cluster.atoms[a].z - cluster.atoms[b].z;
        return dx * dx + dy * dy + dz * dz;
    };

    for (int seed = 0; seed < n_at; ++seed) {
        if (used[seed]) continue;
        size_t wr = 0;
        for (size_t i = 0; i < remaining.size(); ++i) {
            if (!used[remaining[i]]) remaining[wr++] = remaining[i];
        }
        remaining.resize(wr);
        int take = std::min(k_grp, static_cast<int>(remaining.size()));
        auto by_d = [&](int a, int b) { return dist2(a, seed) < dist2(b, seed); };
        if (take < static_cast<int>(remaining.size())) {
            std::nth_element(remaining.begin(), remaining.begin() + take, remaining.end(), by_d);
        }
        std::sort(remaining.begin(), remaining.begin() + take, by_d);
        MultiAtomSymBlock blk;
        blk.atoms.assign(remaining.begin(), remaining.begin() + take);
        for (int a : blk.atoms) {
            used[a] = 1;
            blk.dim += n_channels(lay.atom_lmax[a]);
        }
        blocks.push_back(std::move(blk));
    }

    const int nb = static_cast<int>(blocks.size());
    parallel_for(0, nb, [&](int bk) {
        SingleThreadBlasGuard blas_guard;
        auto& B = blocks[bk];
        int n_sub = static_cast<int>(B.atoms.size());
        if (n_sub <= 1 || B.dim <= 0) return;

        std::vector<int> sub_off(n_sub + 1, 0);
        std::vector<int> dof_local_atom(B.dim, 0);
        std::vector<int> dof_global(B.dim, 0);
        std::vector<int> perm_local(B.dim, 0);
        for (int ia = 0; ia < n_sub; ++ia) {
            int a = B.atoms[ia];
            int nch = n_channels(lay.atom_lmax[a]);
            sub_off[ia + 1] = sub_off[ia] + nch;
            for (int L = 0; L < nch; ++L) {
                int lidx = sub_off[ia] + L;
                dof_local_atom[lidx] = ia;
                dof_global[lidx] = lay.atom_offset[a] + L;
                perm_local[lidx] = sub_off[ia] + (g.perm[lay.atom_offset[a] + L] - lay.atom_offset[a]);
            }
        }

        std::vector<c64> ones(lay.n_dim, c64(1.0, 0.0));
        std::vector<c64> G_sub(static_cast<size_t>(B.dim) * B.dim, c64(0.0, 0.0));
        assemble_subblock_cpu_f64(*sub_plan, B.atoms.data(), n_sub, ones.data(), G_sub.data(), false);

        std::vector<c64> Sb_sub(static_cast<size_t>(B.dim) * B.dim, c64(0.0, 0.0));
        for (int c = 0; c < B.dim; ++c) {
            int gc = dof_global[c];
            int pc_loc = perm_local[c];
            for (int r = 0; r < B.dim; ++r) {
                int gr = dof_global[r];
                if (dof_local_atom[r] == dof_local_atom[c]) {
                    Sb_sub[static_cast<size_t>(c) * B.dim + r] =
                        (r == pc_loc) ? c64(g.sign[gc], 0.0) : c64(0.0, 0.0);
                } else {
                    c64 gv = G_sub[static_cast<size_t>(pc_loc) * B.dim + r];
                    Sb_sub[static_cast<size_t>(c) * B.dim + r] =
                        (g.d_inv[gr] * g.sqrt_t[gr]) * gv * (g.sign[gc] * g.d_val[gc] * g.sqrt_t[gc]);
                }
            }
        }
        (void)t_diag;
        B.valid = compute_sym_sqrt_denman_beavers(B.dim, Sb_sub, B.F_fwd, B.F_inv);
    }, 1);

    return blocks;
}

void apply_multi_atom_f_split(const AtomLayout& lay,
                              const std::vector<MultiAtomSymBlock>& blocks,
                              const c64* in_row,
                              c64* out_row,
                              int q_cur,
                              bool inverse) {
    const int nb = static_cast<int>(blocks.size());
    parallel_for(0, nb, [&](int bk) {
        SingleThreadBlasGuard blas_guard;
        const auto& B = blocks[bk];
        if (!B.valid) {
            // Exact single-atom fallback on this block
            const c64 a_val = inverse ? c64(0.5, -0.5) : c64(0.5, 0.5);
            const c64 b_base = inverse ? c64(0.5, 0.5) : c64(0.5, -0.5);
            for (int a : B.atoms) {
                int base = lay.atom_offset[a];
                int l_max_a = lay.atom_lmax[a];
                for (int l = 0; l <= l_max_a; ++l) {
                    int i0 = base + lm_to_L(l, 0);
                    std::copy_n(in_row + static_cast<size_t>(i0) * q_cur, q_cur,
                                out_row + static_cast<size_t>(i0) * q_cur);
                    for (int m = 1; m <= l; ++m) {
                        int ip = base + lm_to_L(l, m);
                        int im = base + lm_to_L(l, -m);
                        c64 b_val = (m & 1) ? -b_base : b_base;
                        const c64* sp = in_row + static_cast<size_t>(ip) * q_cur;
                        const c64* sm = in_row + static_cast<size_t>(im) * q_cur;
                        c64* dp = out_row + static_cast<size_t>(ip) * q_cur;
                        c64* dm = out_row + static_cast<size_t>(im) * q_cur;
                        for (int c = 0; c < q_cur; ++c) {
                            dp[c] = a_val * sp[c] + b_val * sm[c];
                            dm[c] = b_val * sp[c] + a_val * sm[c];
                        }
                    }
                }
            }
            return;
        }

        const int d = B.dim;
        std::vector<c64> x_loc(static_cast<size_t>(d) * q_cur);
        std::vector<c64> y_loc(static_cast<size_t>(d) * q_cur);
        int row_off = 0;
        for (int a : B.atoms) {
            int nch = n_channels(lay.atom_lmax[a]);
            int ga = lay.atom_offset[a];
            std::copy_n(in_row + static_cast<size_t>(ga) * q_cur,
                        static_cast<size_t>(nch) * q_cur,
                        x_loc.data() + static_cast<size_t>(row_off) * q_cur);
            row_off += nch;
        }
        const c64* F_mat = inverse ? B.F_inv.data() : B.F_fwd.data();
        const c64 one(1.0, 0.0), zero(0.0, 0.0);
        // Row-major [d x q_cur] == col-major [q_cur x d]^T; since F_mat is symmetric:
        // (F_mat * X)^T = X^T * F_mat
        zgemm_("N", "N", &q_cur, &d, &d, &one, x_loc.data(), &q_cur,
               F_mat, &d, &zero, y_loc.data(), &q_cur);
        row_off = 0;
        for (int a : B.atoms) {
            int nch = n_channels(lay.atom_lmax[a]);
            int ga = lay.atom_offset[a];
            std::copy_n(y_loc.data() + static_cast<size_t>(row_off) * q_cur,
                        static_cast<size_t>(nch) * q_cur,
                        out_row + static_cast<size_t>(ga) * q_cur);
            row_off += nch;
        }
    }, 1);
}

// ============================================================================
// Direct-Gather G^0 Block Helper for 2D Reflection-Sector Reduction
// ============================================================================

void assemble_g0_atom_pair_f64(const RTRPlan& plan,
                               int edge_idx,
                               int la,
                               int lb,
                               c64* G_rowmajor,
                               std::vector<c64>& exp_pos,
                               std::vector<c64>& W_buf) {
    const int n_ch_a = n_channels(la);
    const int n_ch_b = n_channels(lb);
    std::fill_n(G_rowmajor, static_cast<size_t>(n_ch_a) * n_ch_b, c64(0.0, 0.0));
    const double wt = static_cast<double>(plan.taper_weights[edge_idx]);
    if (wt == 0.0) return;

    const int l_cut = std::min(plan.edge_l_eff[edge_idx], std::min(la, lb));
    const int n_ch_cut = n_channels(l_cut);
    const int n_mu = 2 * l_cut + 1;
    const int d_stride = math::wigner_d_total_size(plan.max_lmax);
    const int gax_stride = gax_size_per_r(plan.max_lmax);
    const double* d_tab = plan.d_tables_f64.data() + static_cast<size_t>(plan.theta_idx[edge_idx]) * d_stride;
    const c64* g_tab = plan.gax_tables_f64.data() + static_cast<size_t>(plan.r_idx[edge_idx]) * gax_stride;
    const double phi = plan.phi_f64[edge_idx];

    exp_pos.resize(2 * l_cut + 1);
    for (int m = -l_cut; m <= l_cut; ++m) {
        double ang = static_cast<double>(m) * phi;
        exp_pos[m + l_cut] = c64(std::cos(ang), std::sin(ang));
    }

    const size_t l_stride = n_ch_cut;
    const size_t mu_stride = static_cast<size_t>(l_cut + 1) * l_stride;
    W_buf.assign(static_cast<size_t>(n_mu) * mu_stride, c64(0.0, 0.0));

    for (int mu = -l_cut; mu <= l_cut; ++mu) {
        int am = std::abs(mu);
        const c64* g_blk = g_tab + gax_m_offset(plan.max_lmax, am);
        int g_dim = plan.max_lmax - am + 1;
        c64* W_mu = W_buf.data() + static_cast<size_t>(mu + l_cut) * mu_stride;
        for (int lp = am; lp <= l_cut; ++lp) {
            const double* dlp = d_tab + math::wigner_d_offset(lp);
            int dim_lp = 2 * lp + 1;
            int lp0 = lp * lp;
            for (int mp_off = 0; mp_off < dim_lp; ++mp_off) {
                double dval = dlp[mp_off * dim_lp + (mu + lp)];
                int L_p = lp0 + mp_off;
                for (int l = am; l <= l_cut; ++l) {
                    const c64& gval = g_blk[(l - am) * g_dim + (lp - am)];
                    W_mu[static_cast<size_t>(l) * l_stride + L_p] = gval * dval;
                }
            }
        }
    }

    for (int l = 0; l <= l_cut; ++l) {
        const double* dl = d_tab + math::wigner_d_offset(l);
        int dim_l = 2 * l + 1;
        int L0 = l * l;
        for (int m_off = 0; m_off < dim_l; ++m_off) {
            int m = m_off - l;
            int L = L0 + m_off;
            c64 row_scale = wt * std::conj(exp_pos[m + l_cut]);
            const double* d_row = dl + m_off * dim_l;
            for (int lp = 0; lp <= l_cut; ++lp) {
                int L0p = lp * lp;
                int dim_lp = 2 * lp + 1;
                int mu_lim = std::min(l, lp);
                for (int mp_off = 0; mp_off < dim_lp; ++mp_off) {
                    int mp = mp_off - lp;
                    int L_p = L0p + mp_off;
                    c64 acc(0.0, 0.0);
                    for (int mu = -mu_lim; mu <= mu_lim; ++mu) {
                        double d1 = d_row[mu + l];
                        const c64& wv = W_buf[static_cast<size_t>(mu + l_cut) * mu_stride +
                                              static_cast<size_t>(l) * l_stride + L_p];
                        acc += wv * d1;
                    }
                    G_rowmajor[static_cast<size_t>(L) * n_ch_b + L_p] =
                        row_scale * acc * exp_pos[mp + l_cut];
                }
            }
        }
    }
}

} // namespace

// ============================================================================
// Public: Atom-Block Pivoted Complex-Symmetric LDL^T
// ============================================================================

SolverOutput solve_sym_ldl_cpu(const ClusterSpec& cluster,
                               const RTRPlan* rtr_plan,
                               const FmmPlan* fmm_plan,
                               const TMatrixTable& tmat,
                               int energy_idx,
                               const c64* B,
                               int q_rhs,
                               const SolverConfig& cfg,
                               bool adjoint_transpose,
                               const c64* X_init) {
    (void)X_init;
    auto t0 = std::chrono::steady_clock::now();
    AtomLayout lay = resolve_layout(cluster, rtr_plan, fmm_plan);
    int N = lay.n_dim;
    size_t sz = static_cast<size_t>(N) * q_rhs;

    if (N == 0 || q_rhs == 0) {
        SolverOutput out;
        out.n_atoms = lay.n_atoms;
        out.n_dim = N;
        out.q_rhs = q_rhs;
        out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
        out.timings.method_used = "SymLDL";
        out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
        out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
        return out;
    }

    std::vector<c64> t_diag = build_t_diag_local(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);

    // Gate: requires orbital reciprocity (TMatrixSymmetry::Auto or ReciprocalOrbital) and balanced P_tilde T = T P_tilde
    std::string sym_reason;
    const bool sym_allowed = tmatrix_symmetry_allows_sym(tmat, sym_reason);
    if (!sym_allowed || !tmatrix_is_reciprocal(tmat, energy_idx, cfg.thermal_tmatrix) ||
        !cfg.use_diagonal_balancing) {
        SolverOutput fb = solve_dense_lu_fallback(
            cluster, lay, rtr_plan, fmm_plan, tmat, energy_idx,
            t_diag, B, q_rhs, cfg, adjoint_transpose, t0, "SymLDL_FallbackLU");
        fb.timings.fallback_reason = !sym_allowed
                                         ? sym_reason
                                         : (!cfg.use_diagonal_balancing ? "diagonal_balancing_disabled"
                                                                        : "tmatrix_not_reciprocal");
        return fb;
    }

    // Limit single-threaded BLAS inside OpenMP Schur loops
    SingleThreadBlasGuard blas_guard;

    SymGauge g = build_sym_gauge(lay, t_diag, std::max(0.0, cfg.ramsauer_t_cutoff));
    std::vector<int> act_idx, inact_idx;
    act_idx.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (g.active[i]) act_idx.push_back(i);
        else inact_idx.push_back(i);
    }

    std::vector<c64> G_col;
    assemble_i_minus_g0_col(lay, rtr_plan, fmm_plan, G_col);

    bool use_f32 = (cfg.precision == PrecisionMode::FP32 ||
                    cfg.precision == PrecisionMode::MixedFP32_FP64 ||
                    cfg.precision == PrecisionMode::FP16_FP64);

    std::vector<c64> X_out;
    double rel_res = 0.0, asym = 0.0, growth = 1.0;
    int ref_steps = 0;
    bool ok = false;

    if (use_f32) {
        ok = run_ldl_typed<c32>(lay, rtr_plan, fmm_plan, t_diag, g, act_idx, inact_idx, G_col,
                                B, q_rhs, adjoint_transpose, cfg, X_out, rel_res, ref_steps,
                                asym, growth);
        // Retry in FP64 LDL^T before falling back to LU if FP32 refinement hit conditioning limits
        if (!ok && cfg.precision != PrecisionMode::FP32) {
            ok = run_ldl_typed<c64>(lay, rtr_plan, fmm_plan, t_diag, g, act_idx, inact_idx, G_col,
                                    B, q_rhs, adjoint_transpose, cfg, X_out, rel_res, ref_steps,
                                    asym, growth);
        }
    } else {
        ok = run_ldl_typed<c64>(lay, rtr_plan, fmm_plan, t_diag, g, act_idx, inact_idx, G_col,
                                B, q_rhs, adjoint_transpose, cfg, X_out, rel_res, ref_steps,
                                asym, growth);
    }

    if (!ok) {
        return solve_dense_lu_fallback(cluster, lay, rtr_plan, fmm_plan, tmat, energy_idx,
                                       t_diag, B, q_rhs, cfg, adjoint_transpose, t0,
                                       "SymLDL_FallbackLU");
    }

    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = N;
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B, B + sz);
    out.C_total = std::move(X_out);
    out.certificate = make_cert(cluster, lay, tmat, energy_idx, rtr_plan, fmm_plan, rel_res);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    out.timings.iterations = 1 + ref_steps;
    out.timings.final_rel_residual = rel_res;
    out.timings.solve_ms = ms;
    out.timings.total_ms = ms;
    out.timings.host_rss_mib = std::max(peak_host_rss_mib(), current_host_rss_mib());
    out.timings.method_used = "SymLDL";
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
    out.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
    return out;
}

// ============================================================================
// Public: Atom-Block Split Conjugate Orthogonal CG (COCG)
// ============================================================================

SolverOutput solve_cocg_cpu(const ClusterSpec& cluster,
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
    AtomLayout lay = resolve_layout(cluster, rtr_plan, fmm_plan);
    int N = lay.n_dim;
    size_t sz = static_cast<size_t>(N) * q_rhs;

    if (N == 0 || q_rhs == 0) {
        SolverOutput out;
        out.n_atoms = lay.n_atoms;
        out.n_dim = N;
        out.q_rhs = q_rhs;
        out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
        out.timings.method_used = "COCG";
        out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
        out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
        return out;
    }

    std::vector<c64> t_diag = build_t_diag_local(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);

    std::string sym_reason;
    const bool sym_allowed = tmatrix_symmetry_allows_sym(tmat, sym_reason);
    if (!sym_allowed || !tmatrix_is_reciprocal(tmat, energy_idx, cfg.thermal_tmatrix)) {
        SolverOutput fb = solve_dense_lu_fallback(
            cluster, lay, rtr_plan, fmm_plan, tmat, energy_idx,
            t_diag, B, q_rhs, cfg, adjoint_transpose, t0, "COCG_FallbackLU");
        fb.timings.fallback_reason = !sym_allowed ? sym_reason : "tmatrix_not_reciprocal";
        return fb;
    }

    SymGauge g = build_sym_gauge(lay, t_diag, std::max(0.0, cfg.ramsauer_t_cutoff));
    if (g.all_inactive) {
        SolverOutput out;
        out.n_atoms = lay.n_atoms;
        out.n_dim = N;
        out.q_rhs = q_rhs;
        out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
        out.C_direct.assign(B, B + sz);
        out.C_total.assign(B, B + sz);
        out.certificate = make_cert(cluster, lay, tmat, energy_idx, rtr_plan, fmm_plan, 0.0);
        out.timings.iterations = 0;
        out.timings.method_used = "COCG";
        out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
        out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
        return out;
    }

    // Matrix-free application of symmetric split operator S_hat = F^{-1} S_b F^{-1}
    // (1 G^0 matvec per call; diagonal atom/multi-atom blocks are identically I).
    double precond_ms = 0.0;
    std::vector<MultiAtomSymBlock> multi_blocks;
    bool use_multi_blocks = false;
    if (cfg.cocg_block_atoms > 1) {
        auto t_pre0 = std::chrono::steady_clock::now();
        multi_blocks = build_multi_atom_cocg_blocks(
            cluster, lay, rtr_plan, fmm_plan, t_diag, g, cfg.cocg_block_atoms);
        for (const auto& blk : multi_blocks) {
            if (blk.valid) {
                use_multi_blocks = true;
                break;
            }
        }
        precond_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t_pre0)
                         .count();
    }

    auto apply_f_op = [&](const c64* in_row, c64* out_row, int q_cur, bool inverse) {
        if (use_multi_blocks) {
            apply_multi_atom_f_split(lay, multi_blocks, in_row, out_row, q_cur, inverse);
        } else {
            apply_block_sqrt_ptilde(lay, in_row, out_row, q_cur, inverse);
        }
    };

    std::vector<c64> tmp_v, tmp_y, tmp_g, tmp_s;
    auto apply_shat = [&](const c64* U_in, c64* W_out, int q_cur) {
        size_t s = static_cast<size_t>(N) * q_cur;
        tmp_v.resize(s);
        tmp_y.resize(s);
        tmp_g.resize(s);
        tmp_s.resize(s);
        // v = F^{-1} u
        apply_f_op(U_in, tmp_v.data(), q_cur, true);
        // y = P_tilde (D T^{1/2}) v  (inactive rows naturally zero because sqrt_t = 0)
        parallel_for(0, N, [&](int r) {
            int pr = g.perm[r];
            c64 fac = g.sign[r] * g.d_val[r] * g.sqrt_t[r];
            const c64* src = tmp_v.data() + static_cast<size_t>(pr) * q_cur;
            c64* dst = tmp_y.data() + static_cast<size_t>(r) * q_cur;
            for (int c = 0; c < q_cur; ++c) dst[c] = fac * src[c];
        }, 256);
        // g = G^0 y  (single matvec!)
        apply_g0_f64(rtr_plan, fmm_plan, tmp_y.data(), tmp_g.data(), q_cur, false);
        // s = P_tilde v - (D^{-1} T^{1/2}) g  (on inactive rows, set s = P_tilde v so block stays I)
        parallel_for(0, N, [&](int r) {
            int pr = g.perm[r];
            c64 pv_fac = g.sign[r];
            c64 g_fac = g.active[r] ? (g.d_inv[r] * g.sqrt_t[r]) : c64(0.0, 0.0);
            const c64* vp = tmp_v.data() + static_cast<size_t>(pr) * q_cur;
            const c64* gp = tmp_g.data() + static_cast<size_t>(r) * q_cur;
            c64* dp = tmp_s.data() + static_cast<size_t>(r) * q_cur;
            for (int c = 0; c < q_cur; ++c) dp[c] = pv_fac * vp[c] - g_fac * gp[c];
        }, 256);
        // w = F^{-1} s
        apply_f_op(tmp_s.data(), W_out, q_cur, true);
    };

    // Build decoupled effective RHS B_eff for Forward when inactive entries exist
    std::vector<c64> B_eff(B, B + sz);
    if (g.has_inactive && !adjoint_transpose) {
        std::vector<c64> B_in(sz, c64(0.0, 0.0)), g_in(sz);
        for (int r = 0; r < N; ++r) {
            if (!g.active[r]) {
                std::copy_n(B + static_cast<size_t>(r) * q_rhs, q_rhs,
                            B_in.data() + static_cast<size_t>(r) * q_rhs);
            }
        }
        apply_g0_f64(rtr_plan, fmm_plan, B_in.data(), g_in.data(), q_rhs, false);
        for (int r = 0; r < N; ++r) {
            if (g.active[r]) {
                size_t off = static_cast<size_t>(r) * q_rhs;
                for (int c = 0; c < q_rhs; ++c) B_eff[off + c] += t_diag[r] * g_in[off + c];
            }
        }
    }

    // Transform B_eff -> f_row (row-major [N x q_rhs])
    std::vector<c64> f_row(sz, c64(0.0, 0.0));
    parallel_for(0, N, [&](int r) {
        if (!g.active[r]) return;
        size_t off = static_cast<size_t>(r) * q_rhs;
        if (!adjoint_transpose) {
            c64 fac = g.d_inv[r] * g.inv_sqrt_t[r];
            for (int c = 0; c < q_rhs; ++c) f_row[off + c] = fac * B_eff[off + c];
        } else {
            int pr = g.perm[r];
            c64 fac = g.d_val[r] * g.sqrt_t[r] * g.sign[r];
            const c64* src = B_eff.data() + static_cast<size_t>(pr) * q_rhs;
            for (int c = 0; c < q_rhs; ++c) f_row[off + c] = fac * src[c];
        }
    }, 256);

    // Subnormal-safe per-column componentwise scaling on f_row so iso_cols detection,
    // COCG inner products, and breakdown guards remain invariant from 1e-320 to 1e+300.
    std::vector<double> col_scale(q_rhs, 0.0);
    for (int r = 0; r < N; ++r) {
        const c64* row = f_row.data() + static_cast<size_t>(r) * q_rhs;
        for (int c = 0; c < q_rhs; ++c) {
            double re = row[c].real();
            double im = row[c].imag();
            if (!std::isfinite(re) || !std::isfinite(im)) {
                throw std::invalid_argument("solve_cocg_cpu: non-finite RHS entry");
            }
            double ar = std::abs(re);
            double ai = std::abs(im);
            if (ar > col_scale[c]) col_scale[c] = ar;
            if (ai > col_scale[c]) col_scale[c] = ai;
        }
    }
    parallel_for(0, N, [&](int r) {
        size_t off = static_cast<size_t>(r) * q_rhs;
        for (int c = 0; c < q_rhs; ++c) {
            double sc = col_scale[c];
            if (sc > 0.0) {
                f_row[off + c] = c64(f_row[off + c].real() / sc, f_row[off + c].imag() / sc);
            }
        }
    }, 256);

    // Exact C_n bilinear-isotropy fix (C_3v, C_4v, C_6v, ...):
    // For a single m-channel RHS in a C_n-symmetric cluster with 2m != 0 (mod n),
    // r_k^T r_k == f_k^T P_tilde f_k == 0 identically on EVERY iteration k, causing
    // COCG to stall or diverge. Splitting f_c with p_c = P_tilde conj(f_c) into
    // g_+ = 0.5*(f_c + p_c) and g_- = 0.5*(f_c - p_c) gives strictly nonzero real
    // bilinear norms g_+^T P_tilde g_+ = +0.5 ||f_c||^2, g_-^T P_tilde g_- = -0.5 ||f_c||^2,
    // and mixes (+m, -m) so r_k^T r_k stays O(||r_k||^2) on every iteration!
    // When X_init != nullptr and any column is isotropic, warm-start is skipped below
    // so COCG always solves the non-isotropic (g_+, g_-) split system cleanly.
    struct ColRecon {
        int col_a = -1;
        int col_b = -1;
        c64 wa = 1.0;
        c64 wb = 1.0;
        int out_col = 0;
    };
    std::vector<int> iso_cols;
    std::vector<double> f_norms(q_rhs, 0.0);
    std::vector<uint8_t> col_paired(q_rhs, 0);
    std::vector<ColRecon> recons;
    std::vector<c64> f_work; // built only if any isotropic column exists
    bool use_iso_split = false;

    {
        std::vector<c64> pc(N);
        for (int c = 0; c < q_rhs; ++c) {
            double fn2 = 0.0;
            c64 ftpf(0.0, 0.0);
            for (int r = 0; r < N; ++r) {
                c64 fc = f_row[static_cast<size_t>(r) * q_rhs + c];
                fn2 += std::norm(fc);
                c64 fpc = f_row[static_cast<size_t>(g.perm[r]) * q_rhs + c];
                ftpf += fc * g.sign[r] * fpc;
            }
            f_norms[c] = std::sqrt(fn2);
            if (fn2 > 0.0 && std::abs(ftpf) <= 1e-6 * fn2) {
                iso_cols.push_back(c);
            }
        }
        if (!iso_cols.empty()) {
            use_iso_split = true;
            std::vector<std::vector<c64>> work_cols;
            work_cols.reserve(q_rhs + iso_cols.size());
            recons.resize(q_rhs);

            // Helper to extract column c from f_row
            auto get_col = [&](int c, std::vector<c64>& dst) {
                dst.resize(N);
                for (int r = 0; r < N; ++r) dst[r] = f_row[static_cast<size_t>(r) * q_rhs + c];
            };
            auto make_pc = [&](const std::vector<c64>& fc, std::vector<c64>& dst) {
                dst.resize(N);
                for (int r = 0; r < N; ++r) {
                    dst[r] = g.sign[r] * std::conj(fc[g.perm[r]]);
                }
            };

            std::vector<c64> fc, f2;
            for (int c = 0; c < q_rhs; ++c) {
                if (col_paired[c]) continue;
                bool is_iso = std::find(iso_cols.begin(), iso_cols.end(), c) != iso_cols.end();
                get_col(c, fc);
                if (!is_iso) {
                    int idx_w = static_cast<int>(work_cols.size());
                    work_cols.push_back(fc);
                    recons[c] = {idx_w, -1, c64(1.0, 0.0), c64(0.0, 0.0), c};
                    col_paired[c] = 1;
                    continue;
                }
                make_pc(fc, pc);
                // Check if another unpaired isotropic column c2 is proportional to p_c
                int match_c2 = -1;
                c64 alpha_match(1.0, 0.0);
                double pnorm2 = f_norms[c] * f_norms[c];
                for (int c2 : iso_cols) {
                    if (c2 <= c || col_paired[c2]) continue;
                    get_col(c2, f2);
                    c64 ip(0.0, 0.0);
                    for (int r = 0; r < N; ++r) ip += std::conj(f2[r]) * pc[r];
                    double f2n2 = f_norms[c2] * f_norms[c2];
                    if (f2n2 <= 0.0) continue;
                    c64 a = ip / f2n2; // p_c ~= a * f2
                    double diff2 = 0.0;
                    for (int r = 0; r < N; ++r) diff2 += std::norm(pc[r] - a * f2[r]);
                    if (std::abs(a) > 1e-12 && diff2 <= 1e-20 * pnorm2) {
                        match_c2 = c2;
                        alpha_match = a;
                        break;
                    }
                }
                std::vector<c64> gp(N), gm(N);
                for (int r = 0; r < N; ++r) {
                    gp[r] = 0.5 * (fc[r] + pc[r]);
                    gm[r] = 0.5 * (fc[r] - pc[r]);
                }
                int ip = static_cast<int>(work_cols.size());
                work_cols.push_back(std::move(gp));
                int im = static_cast<int>(work_cols.size());
                work_cols.push_back(std::move(gm));
                recons[c] = {ip, im, c64(1.0, 0.0), c64(1.0, 0.0), c};
                col_paired[c] = 1;
                if (match_c2 >= 0) {
                    c64 inv_a = c64(1.0, 0.0) / alpha_match;
                    recons[match_c2] = {ip, im, inv_a, -inv_a, match_c2};
                    col_paired[match_c2] = 1;
                }
            }

            int q_work = static_cast<int>(work_cols.size());
            f_work.assign(static_cast<size_t>(N) * q_work, c64(0.0, 0.0));
            for (int cw = 0; cw < q_work; ++cw) {
                for (int r = 0; r < N; ++r) {
                    f_work[static_cast<size_t>(r) * q_work + cw] = work_cols[cw][r];
                }
            }
        }
    }

    const int q_solve = use_iso_split ? static_cast<int>(f_work.size() / N) : q_rhs;
    const size_t sz_solve = static_cast<size_t>(N) * q_solve;
    const c64* f_solve_ptr = use_iso_split ? f_work.data() : f_row.data();

    // Update apply_shat to operate on arbitrary q_cur (already supports q_cur!)
    std::vector<c64> fh_row(sz_solve, c64(0.0, 0.0));
    apply_f_op(f_solve_ptr, fh_row.data(), q_solve, true);

    // Optional warm start X_init -> u_0 = F z_0 (only when !use_iso_split)
    std::vector<c64> U_row(sz_solve, c64(0.0, 0.0));
    std::vector<c64> R_row(sz_solve, c64(0.0, 0.0));
    if (X_init != nullptr && !use_iso_split) {
        std::vector<c64> z0(sz_solve, c64(0.0, 0.0));
        parallel_for(0, N, [&](int r) {
            if (!g.active[r]) return;
            size_t off = static_cast<size_t>(r) * q_solve;
            if (!adjoint_transpose) {
                int pr = g.perm[r];
                c64 fac = g.sign[r] * g.d_inv[r] * g.inv_sqrt_t[r];
                const c64* src = X_init + static_cast<size_t>(pr) * q_solve;
                for (int c = 0; c < q_solve; ++c) {
                    double sc = col_scale[c];
                    if (sc > 0.0) {
                        c64 zv = fac * src[c];
                        z0[off + c] = c64(zv.real() / sc, zv.imag() / sc);
                    }
                }
            } else {
                c64 fac = g.d_val[r] * g.sqrt_t[r];
                for (int c = 0; c < q_solve; ++c) {
                    double sc = col_scale[c];
                    if (sc > 0.0) {
                        c64 zv = fac * X_init[off + c];
                        z0[off + c] = c64(zv.real() / sc, zv.imag() / sc);
                    }
                }
            }
        }, 256);
        apply_f_op(z0.data(), U_row.data(), q_solve, false);
        std::vector<c64> Au(sz_solve);
        apply_shat(U_row.data(), Au.data(), q_solve);
        for (size_t i = 0; i < sz_solve; ++i) R_row[i] = fh_row[i] - Au[i];
    } else {
        R_row = fh_row;
    }

    auto do_mr_kick = [&](const std::vector<uint8_t>& mask, std::vector<c64>& ar_buf) {
        ar_buf.resize(sz_solve);
        apply_shat(R_row.data(), ar_buf.data(), q_solve);
        for (int c = 0; c < q_solve; ++c) {
            if (!mask[c]) continue;
            c64 num(0.0, 0.0);
            double den = 0.0;
            double r2_mr = 0.0;
            for (int r = 0; r < N; ++r) {
                size_t idx = static_cast<size_t>(r) * q_solve + c;
                num += std::conj(ar_buf[idx]) * R_row[idx];
                den += std::norm(ar_buf[idx]);
                r2_mr += std::norm(R_row[idx]);
            }
            if (r2_mr > 0.0 && den > 1e-30 * r2_mr) {
                c64 alpha = num / den;
                for (int r = 0; r < N; ++r) {
                    size_t idx = static_cast<size_t>(r) * q_solve + c;
                    U_row[idx] += alpha * R_row[idx];
                    R_row[idx] -= alpha * ar_buf[idx];
                }
            }
        }
    };

    int iters_done = 0;
    std::vector<c64> mr_buf;
    if (cfg.use_r0_start) {
        std::vector<uint8_t> all_on(q_solve, 1);
        do_mr_kick(all_on, mr_buf);
        ++iters_done;
    }

    // COCG 4-vector short recurrence with batched active columns: u, r, p, w = S_hat p
    std::vector<double> fh_norm(q_solve, 0.0);
    std::vector<c64> rho_prev(q_solve, c64(0.0, 0.0));
    std::vector<uint8_t> done(q_solve, 0);
    std::vector<uint8_t> need_kick(q_solve, 0);
    bool any_kick = false;

    for (int c = 0; c < q_solve; ++c) {
        double fn = 0.0, rn2 = 0.0;
        c64 rr(0.0, 0.0);
        for (int r = 0; r < N; ++r) {
            size_t idx = static_cast<size_t>(r) * q_solve + c;
            fn += std::norm(fh_row[idx]);
            rn2 += std::norm(R_row[idx]);
            rr += R_row[idx] * R_row[idx]; // Unconjugated bilinear inner product r^T r!
        }
        fh_norm[c] = std::sqrt(fn);
        rho_prev[c] = rr;
        if (fh_norm[c] == 0.0) {
            done[c] = 1;
        } else if (rn2 > 0.0 && std::abs(rr) <= 1e-10 * rn2) {
            need_kick[c] = 1;
            any_kick = true;
        }
    }

    for (int kp = 0; kp < 2 && any_kick; ++kp) {
        do_mr_kick(need_kick, mr_buf);
        ++iters_done;
        any_kick = false;
        for (int c = 0; c < q_solve; ++c) {
            if (!need_kick[c]) continue;
            need_kick[c] = 0;
            double rn2 = 0.0;
            c64 rr(0.0, 0.0);
            for (int r = 0; r < N; ++r) {
                size_t idx = static_cast<size_t>(r) * q_solve + c;
                rn2 += std::norm(R_row[idx]);
                rr += R_row[idx] * R_row[idx];
            }
            rho_prev[c] = rr;
            if (fh_norm[c] > 0.0 && std::sqrt(rn2) / fh_norm[c] <= std::max(1e-15, cfg.tol)) {
                done[c] = 1;
            } else if (rn2 > 0.0 && std::abs(rr) <= 1e-10 * rn2) {
                need_kick[c] = 1;
                any_kick = true;
            }
        }
    }

    std::vector<c64> P_row = R_row;
    std::vector<c64> W_row(sz_solve, c64(0.0, 0.0));
    std::vector<int> bd_restarts(q_solve, 0);

    int max_iters = std::max(1, cfg.max_iters);
    const double tol_target = std::max(1e-15, cfg.tol);

    for (int it = 0; it < max_iters; ++it) {
        bool any_active = false;
        for (int c = 0; c < q_solve; ++c) {
            if (!done[c]) {
                any_active = true;
                break;
            }
        }
        if (!any_active) break;

        apply_shat(P_row.data(), W_row.data(), q_solve);
        ++iters_done;

        std::vector<uint8_t> restart_mask(q_solve, 0);
        bool any_restart = false;

        for (int c = 0; c < q_solve; ++c) {
            if (done[c]) continue;
            c64 pw(0.0, 0.0);
            double p2 = 0.0, w2 = 0.0;
            for (int r = 0; r < N; ++r) {
                size_t idx = static_cast<size_t>(r) * q_solve + c;
                pw += P_row[idx] * W_row[idx];
                p2 += std::norm(P_row[idx]);
                w2 += std::norm(W_row[idx]);
            }
            if (!std::isfinite(pw.real()) || !std::isfinite(pw.imag()) ||
                std::abs(pw) <= 1e-24 * std::sqrt(p2 * w2)) {
                if (bd_restarts[c] < 5) {
                    ++bd_restarts[c];
                    restart_mask[c] = 1;
                    any_restart = true;
                } else {
                    done[c] = 1;
                }
                continue;
            }
            c64 alpha = rho_prev[c] / pw;
            c64 rho_new(0.0, 0.0);
            double r_sq = 0.0;
            for (int r = 0; r < N; ++r) {
                size_t idx = static_cast<size_t>(r) * q_solve + c;
                U_row[idx] += alpha * P_row[idx];
                R_row[idx] -= alpha * W_row[idx];
                rho_new += R_row[idx] * R_row[idx];
                r_sq += std::norm(R_row[idx]);
            }
            double rel_c = std::sqrt(r_sq) / fh_norm[c];
            if (!std::isfinite(rel_c)) {
                done[c] = 1;
                continue;
            }
            if (rel_c <= tol_target) {
                done[c] = 1;
                continue;
            }
            const double fn2_c = fh_norm[c] * fh_norm[c];
            if (std::abs(rho_prev[c]) < 1e-30 * std::max(1.0, fn2_c) ||
                std::abs(rho_new) <= 1e-24 * r_sq) {
                if (bd_restarts[c] < 5) {
                    ++bd_restarts[c];
                    restart_mask[c] = 1;
                    any_restart = true;
                } else {
                    for (int r = 0; r < N; ++r) {
                        size_t idx = static_cast<size_t>(r) * q_solve + c;
                        P_row[idx] = R_row[idx];
                    }
                    rho_prev[c] = rho_new;
                }
                continue;
            }
            c64 beta = rho_new / rho_prev[c];
            for (int r = 0; r < N; ++r) {
                size_t idx = static_cast<size_t>(r) * q_solve + c;
                P_row[idx] = R_row[idx] + beta * P_row[idx];
            }
            rho_prev[c] = rho_new;
        }

        if (any_restart) {
            do_mr_kick(restart_mask, mr_buf);
            ++iters_done;
            for (int c = 0; c < q_solve; ++c) {
                if (!restart_mask[c]) continue;
                c64 rr(0.0, 0.0);
                double r_sq = 0.0;
                for (int r = 0; r < N; ++r) {
                    size_t idx = static_cast<size_t>(r) * q_solve + c;
                    P_row[idx] = R_row[idx];
                    rr += R_row[idx] * R_row[idx];
                    r_sq += std::norm(R_row[idx]);
                }
                rho_prev[c] = rr;
                if (std::sqrt(r_sq) / fh_norm[c] <= tol_target) done[c] = 1;
            }
        }
    }

    // Recover z = F^{-1} u, then reconstruct original q_rhs columns if split
    std::vector<c64> Z_work(sz_solve, c64(0.0, 0.0));
    apply_f_op(U_row.data(), Z_work.data(), q_solve, true);

    std::vector<c64> Z_row(sz, c64(0.0, 0.0));
    if (use_iso_split) {
        for (int c = 0; c < q_rhs; ++c) {
            const auto& rc = recons[c];
            for (int r = 0; r < N; ++r) {
                size_t base_w = static_cast<size_t>(r) * q_solve;
                c64 val = rc.wa * Z_work[base_w + rc.col_a];
                if (rc.col_b >= 0) val += rc.wb * Z_work[base_w + rc.col_b];
                Z_row[static_cast<size_t>(r) * q_rhs + c] = val;
            }
        }
    } else {
        Z_row = std::move(Z_work);
    }

    parallel_for(0, N, [&](int r) {
        size_t off = static_cast<size_t>(r) * q_rhs;
        for (int c = 0; c < q_rhs; ++c) {
            double sc = col_scale[c];
            Z_row[off + c] = (sc > 0.0)
                                 ? c64(Z_row[off + c].real() * sc, Z_row[off + c].imag() * sc)
                                 : c64(0.0, 0.0);
        }
    }, 256);

    std::vector<c64> X_out(sz, c64(0.0, 0.0));
    parallel_for(0, N, [&](int r) {
        if (!g.active[r]) return;
        size_t off = static_cast<size_t>(r) * q_rhs;
        if (!adjoint_transpose) {
            int pr = g.perm[r];
            c64 fac = g.sign[r] * g.d_val[r] * g.sqrt_t[r];
            const c64* src = Z_row.data() + static_cast<size_t>(pr) * q_rhs;
            for (int c = 0; c < q_rhs; ++c) X_out[off + c] = fac * src[c];
        } else {
            c64 fac = g.d_inv[r] * g.inv_sqrt_t[r];
            for (int c = 0; c < q_rhs; ++c) X_out[off + c] = fac * Z_row[off + c];
        }
    }, 256);

    if (g.has_inactive) {
        if (!adjoint_transpose) {
            for (int r = 0; r < N; ++r) {
                if (!g.active[r]) {
                    std::copy_n(B + static_cast<size_t>(r) * q_rhs, q_rhs,
                                X_out.data() + static_cast<size_t>(r) * q_rhs);
                }
            }
        } else {
            std::vector<c64> TX(sz, c64(0.0, 0.0)), gt(sz);
            for (int r = 0; r < N; ++r) {
                if (g.active[r]) {
                    size_t off = static_cast<size_t>(r) * q_rhs;
                    for (int c = 0; c < q_rhs; ++c) TX[off + c] = t_diag[r] * X_out[off + c];
                }
            }
            apply_g0_f64(rtr_plan, fmm_plan, TX.data(), gt.data(), q_rhs, true);
            for (int r = 0; r < N; ++r) {
                if (!g.active[r]) {
                    size_t off = static_cast<size_t>(r) * q_rhs;
                    for (int c = 0; c < q_rhs; ++c) X_out[off + c] = B[off + c] + gt[off + c];
                }
            }
        }
    }

    // Verify true FP64 residual against unscaled A X = B (exponent-scaled to avoid underflow/overflow)
    std::vector<c64> true_R(sz), tmp1, tmp2;
    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose,
                      B, X_out.data(), true_R.data(), tmp1, tmp2);
    double max_b_abs = 0.0;
    for (size_t i = 0; i < sz; ++i) {
        max_b_abs = std::max(max_b_abs,
                             std::max(std::abs(B[i].real()), std::abs(B[i].imag())));
    }
    double rel_res = 0.0;
    if (max_b_abs > 0.0) {
        int exp_b = 0;
        (void)std::frexp(max_b_abs, &exp_b);
        double b2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < sz; ++i) {
            c64 bs(std::ldexp(B[i].real(), -exp_b), std::ldexp(B[i].imag(), -exp_b));
            c64 rs(std::ldexp(true_R[i].real(), -exp_b), std::ldexp(true_R[i].imag(), -exp_b));
            b2 += std::norm(bs);
            r2 += std::norm(rs);
        }
        rel_res = (b2 > 0.0) ? std::sqrt(r2 / b2) : 0.0;
    }

    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = N;
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B, B + sz);
    out.C_total = std::move(X_out);
    out.certificate = make_cert(cluster, lay, tmat, energy_idx, rtr_plan, fmm_plan, rel_res);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    out.timings.iterations = iters_done;
    out.timings.final_rel_residual = rel_res;
    out.timings.preconditioner_ms = precond_ms;
    out.timings.solve_ms = std::max(0.0, ms - precond_ms);
    out.timings.total_ms = ms;
    out.timings.host_rss_mib = std::max(peak_host_rss_mib(), current_host_rss_mib());
    out.timings.method_used = "COCG";
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
    out.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
    return out;
}

// ============================================================================
// Public: Direct-Gather 2D (+/-1, +/-1) Reflection-Sector Solver
// ============================================================================

bool solve_reflection_sectors_cpu(const ClusterSpec& cluster,
                                  const RTRPlan* rtr_plan,
                                  const FmmPlan* fmm_plan,
                                  const TMatrixTable& tmat,
                                  int energy_idx,
                                  const c64* B,
                                  int q_rhs,
                                  const SolverConfig& cfg,
                                  bool adjoint_transpose,
                                  SolverOutput& out,
                                  std::string* fallback_reason_out) {
    auto fail_sym = [&](const char* reason) -> bool {
        if (fallback_reason_out) *fallback_reason_out = reason;
        return false;
    };

    if (fmm_plan != nullptr || rtr_plan == nullptr) {
        return fail_sym("no_2d_reflection_symmetry");
    }
    AtomLayout lay = resolve_layout(cluster, rtr_plan, fmm_plan);
    const int n_atoms = lay.n_atoms;
    const int N = lay.n_dim;
    if (n_atoms <= 0 || N <= 0 || q_rhs <= 0 || B == nullptr) {
        return fail_sym("no_2d_reflection_symmetry");
    }
    if (rtr_plan->n_atoms != n_atoms || rtr_plan->n_dim != N) {
        return fail_sym("no_2d_reflection_symmetry");
    }

    std::string sym_reason;
    if (!tmatrix_symmetry_allows_sym(tmat, sym_reason) ||
        !tmatrix_is_reciprocal(tmat, energy_idx, cfg.thermal_tmatrix)) {
        return fail_sym("no_2d_reflection_symmetry");
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<c64> t_diag = build_t_diag_local(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);

    // 1. Verify exact x->-x and y->-y mirror symmetry across positions, atom_lmax, and t_diag
    constexpr double kPosTol = 1e-8;
    constexpr double kTMatTol = 1e-10;
    std::vector<int> z_order(n_atoms);
    for (int a = 0; a < n_atoms; ++a) z_order[a] = a;
    std::sort(z_order.begin(), z_order.end(), [&](int a, int b) {
        if (cluster.atoms[a].z != cluster.atoms[b].z) return cluster.atoms[a].z < cluster.atoms[b].z;
        if (cluster.atoms[a].x != cluster.atoms[b].x) return cluster.atoms[a].x < cluster.atoms[b].x;
        return cluster.atoms[a].y < cluster.atoms[b].y;
    });

    constexpr int flips[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    std::vector<int> site_maps[4];
    for (int g = 0; g < 4; ++g) site_maps[g].resize(n_atoms, -1);

    for (int a = 0; a < n_atoms; ++a) site_maps[0][a] = a;

    for (int g = 1; g < 4; ++g) {
        const double sx = flips[g][0] ? -1.0 : 1.0;
        const double sy = flips[g][1] ? -1.0 : 1.0;
        std::vector<uint8_t> seen(n_atoms, 0);
        for (int a = 0; a < n_atoms; ++a) {
            double tx = sx * cluster.atoms[a].x;
            double ty = sy * cluster.atoms[a].y;
            double tz = cluster.atoms[a].z;
            auto it = std::lower_bound(
                z_order.begin(), z_order.end(), tz - kPosTol,
                [&](int idx, double val) { return cluster.atoms[idx].z < val; });
            int matched = -1;
            double best_d2 = kPosTol * kPosTol * 3.0 + 1.0;
            for (; it != z_order.end(); ++it) {
                int b = *it;
                if (cluster.atoms[b].z > tz + kPosTol) break;
                double dx = std::abs(cluster.atoms[b].x - tx);
                double dy = std::abs(cluster.atoms[b].y - ty);
                double dz = std::abs(cluster.atoms[b].z - tz);
                if (dx <= kPosTol && dy <= kPosTol && dz <= kPosTol) {
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        matched = b;
                    }
                }
            }
            if (matched < 0 || seen[matched]) {
                return fail_sym("no_2d_reflection_symmetry");
            }
            if (lay.atom_lmax[matched] != lay.atom_lmax[a]) {
                return fail_sym("no_2d_reflection_symmetry");
            }
            int la = lay.atom_lmax[a];
            for (int l = 0; l <= la; ++l) {
                c64 ta = t_diag[lay.atom_offset[a] + lm_to_L(l, 0)];
                c64 tb = t_diag[lay.atom_offset[matched] + lm_to_L(l, 0)];
                if (std::abs(tb - ta) > kTMatTol) {
                    return fail_sym("no_2d_reflection_symmetry");
                }
            }
            seen[matched] = 1;
            site_maps[g][a] = matched;
        }
        for (int a = 0; a < n_atoms; ++a) {
            if (site_maps[g][site_maps[g][a]] != a) {
                return fail_sym("no_2d_reflection_symmetry");
            }
        }
    }

    // 2. Build Condon-Shortley Y_lm DOF images & signs under (flip_x, flip_y):
    //    angular = reverse_m if (flip_x != flip_y) else channels
    //    sign    = (-1)^(m * flip_y)
    std::vector<int> images[4];
    std::vector<double> signs[4];
    for (int g = 0; g < 4; ++g) {
        images[g].resize(N);
        signs[g].resize(N);
        const bool rev_m = (flips[g][0] != flips[g][1]);
        const bool fy = (flips[g][1] != 0);
        for (int a = 0; a < n_atoms; ++a) {
            int b = site_maps[g][a];
            int la = lay.atom_lmax[a];
            int off_a = lay.atom_offset[a];
            int off_b = lay.atom_offset[b];
            for (int l = 0; l <= la; ++l) {
                for (int m = -l; m <= l; ++m) {
                    int i = off_a + lm_to_L(l, m);
                    int m_img = rev_m ? -m : m;
                    images[g][i] = off_b + lm_to_L(l, m_img);
                    signs[g][i] = (fy && (std::abs(m) & 1)) ? -1.0 : 1.0;
                }
            }
        }
    }

    // 3. Identify orbit representative rows (`roots`) and orbit sizes
    std::vector<int> roots;
    std::vector<int> root_of_dof(N, -1);
    std::vector<int> orbit_sizes;
    roots.reserve(N / 2 + 16);
    orbit_sizes.reserve(N / 2 + 16);

    for (int i = 0; i < N; ++i) {
        int m0 = std::min({images[0][i], images[1][i], images[2][i], images[3][i]});
        if (m0 == i) {
            int r_idx = static_cast<int>(roots.size());
            roots.push_back(i);
            root_of_dof[i] = r_idx;
            int vals[4] = {images[0][i], images[1][i], images[2][i], images[3][i]};
            std::sort(vals, vals + 4);
            int uniq = 1;
            for (int k = 1; k < 4; ++k) {
                if (vals[k] != vals[k - 1]) ++uniq;
            }
            orbit_sizes.push_back(uniq);
        }
    }
    const int n_roots = static_cast<int>(roots.size());
    if (n_roots == 0) {
        return fail_sym("no_2d_reflection_symmetry");
    }

    // 4. Direct-gather ONLY representative rows (`roots`) of A = I - T G^0 (or A^T)
    struct RootAtomTask {
        int atom = 0;
        std::vector<std::pair<int, int>> rows; // (r_idx, local L)
    };
    std::vector<int> atom_task_idx(n_atoms, -1);
    std::vector<RootAtomTask> tasks;
    for (int a = 0; a < n_atoms; ++a) {
        int off_a = lay.atom_offset[a];
        int nch_a = n_channels(lay.atom_lmax[a]);
        for (int L = 0; L < nch_a; ++L) {
            int r_idx = root_of_dof[off_a + L];
            if (r_idx >= 0) {
                if (atom_task_idx[a] < 0) {
                    atom_task_idx[a] = static_cast<int>(tasks.size());
                    tasks.push_back({a, {}});
                }
                tasks[atom_task_idx[a]].rows.emplace_back(r_idx, L);
            }
        }
    }

    std::vector<c64> rows(static_cast<size_t>(n_roots) * N, c64(0.0, 0.0));
    for (int r_idx = 0; r_idx < n_roots; ++r_idx) {
        rows[static_cast<size_t>(r_idx) * N + roots[r_idx]] = c64(1.0, 0.0);
    }

    parallel_for(0, static_cast<int>(tasks.size()), [&](int it) {
        const auto& tk = tasks[it];
        const int a_root = tk.atom;
        const int la_root = lay.atom_lmax[a_root];
        std::vector<c64> G_blk(static_cast<size_t>(rtr_plan->max_n_ch) * rtr_plan->max_n_ch);
        std::vector<c64> exp_pos, W_buf;

        if (!adjoint_transpose) {
            const int off_a = lay.atom_offset[a_root];
            for (int e = rtr_plan->row_ptr[a_root]; e < rtr_plan->row_ptr[a_root + 1]; ++e) {
                int b = rtr_plan->col_idx[e];
                int lb = lay.atom_lmax[b];
                int nch_b = n_channels(lb);
                int off_b = lay.atom_offset[b];
                assemble_g0_atom_pair_f64(*rtr_plan, e, la_root, lb, G_blk.data(), exp_pos, W_buf);
                for (const auto& rl : tk.rows) {
                    int r_idx = rl.first;
                    int La = rl.second;
                    c64 scale = -t_diag[off_a + La];
                    c64* dst = rows.data() + static_cast<size_t>(r_idx) * N + off_b;
                    const c64* src = G_blk.data() + static_cast<size_t>(La) * nch_b;
                    for (int Lb = 0; Lb < nch_b; ++Lb) {
                        dst[Lb] = scale * src[Lb];
                    }
                }
            }
        } else {
            const int nch_b = n_channels(la_root);
            for (int p = rtr_plan->rev_col_ptr[a_root]; p < rtr_plan->rev_col_ptr[a_root + 1]; ++p) {
                int e = rtr_plan->rev_edge_idx[p];
                int a = rtr_plan->rev_target_a[p];
                int la = lay.atom_lmax[a];
                int nch_a = n_channels(la);
                int off_a = lay.atom_offset[a];
                assemble_g0_atom_pair_f64(*rtr_plan, e, la, la_root, G_blk.data(), exp_pos, W_buf);
                for (const auto& rl : tk.rows) {
                    int r_idx = rl.first;
                    int Lb = rl.second;
                    c64* dst = rows.data() + static_cast<size_t>(r_idx) * N + off_a;
                    for (int La = 0; La < nch_a; ++La) {
                        dst[La] = -t_diag[off_a + La] * G_blk[static_cast<size_t>(La) * nch_b + Lb];
                    }
                }
            }
        }
    }, 1);

    // 5. Project into the 4 parity sectors ((1,1), (1,-1), (-1,1), (-1,-1)) in <= 16 MiB strips,
    //    factor & solve each non-empty sector, and accumulate X = sum_s Q_s X_s.
    constexpr int sector_chars[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    const size_t sz = static_cast<size_t>(N) * q_rhs;
    std::vector<c64> X_out(sz, c64(0.0, 0.0));

    const bool use_f32_lu = (cfg.precision == PrecisionMode::FP32 ||
                             cfg.precision == PrecisionMode::MixedFP32_FP64 ||
                             cfg.precision == PrecisionMode::FP16_FP64);
    int max_sector_iters = 1;
    std::string precision_label = "FP64";

    for (int s = 0; s < 4; ++s) {
        const double sx = static_cast<double>(sector_chars[s][0]);
        const double sy = static_cast<double>(sector_chars[s][1]);
        const double chi[4] = {1.0, sx, sy, sx * sy};

        std::vector<int> active_r;
        active_r.reserve(n_roots);
        std::vector<double> signed_s(static_cast<size_t>(n_roots) * 4);
        for (int r_idx = 0; r_idx < n_roots; ++r_idx) {
            int r = roots[r_idx];
            bool ok_active = true;
            for (int g = 0; g < 4; ++g) {
                double sv = signs[g][r] * chi[g];
                signed_s[static_cast<size_t>(r_idx) * 4 + g] = sv;
                if (images[g][r] == r && sv < 0.0) {
                    ok_active = false;
                }
            }
            if (ok_active) active_r.push_back(r_idx);
        }

        const int count = static_cast<int>(active_r.size());
        if (count == 0) continue;

        // Compute RHS projection rhs_s = Q_s^T B [count x q_rhs]
        std::vector<c64> rhs_full(static_cast<size_t>(count) * q_rhs, c64(0.0, 0.0));
        std::vector<double> col_scales(q_rhs, 0.0);
        for (int j = 0; j < count; ++j) {
            int r_idx = active_r[j];
            int r = roots[r_idx];
            double w_base = std::sqrt(static_cast<double>(orbit_sizes[r_idx])) * 0.25;
            for (int g = 0; g < 4; ++g) {
                double wg = w_base * signed_s[static_cast<size_t>(r_idx) * 4 + g];
                const c64* b_row = B + static_cast<size_t>(images[g][r]) * q_rhs;
                c64* r_dst = rhs_full.data() + static_cast<size_t>(j) * q_rhs;
                for (int c = 0; c < q_rhs; ++c) {
                    r_dst[c] += wg * b_row[c];
                }
            }
        }
        for (int j = 0; j < count; ++j) {
            const c64* r_row = rhs_full.data() + static_cast<size_t>(j) * q_rhs;
            for (int c = 0; c < q_rhs; ++c) {
                double ar = std::abs(r_row[c].real());
                double ai = std::abs(r_row[c].imag());
                if (ar > col_scales[c]) col_scales[c] = ar;
                if (ai > col_scales[c]) col_scales[c] = ai;
            }
        }
        std::vector<int> act_cols;
        for (int c = 0; c < q_rhs; ++c) {
            if (col_scales[c] > 0.0) act_cols.push_back(c);
        }
        if (act_cols.empty()) continue;

        const int q_act = static_cast<int>(act_cols.size());
        // Build reduced sector matrix A_s [count x count] col-major in <= 16 MiB strips
        std::vector<c64> A_s_f64(static_cast<size_t>(count) * count);
        std::vector<double> right_w(static_cast<size_t>(count) * 4);
        std::vector<int> right_img(static_cast<size_t>(count) * 4);
        std::vector<double> left_scale(count);
        for (int j = 0; j < count; ++j) {
            int r_idx = active_r[j];
            int r = roots[r_idx];
            double sc = std::sqrt(static_cast<double>(orbit_sizes[r_idx]));
            left_scale[j] = sc;
            for (int g = 0; g < 4; ++g) {
                right_img[static_cast<size_t>(j) * 4 + g] = images[g][r];
                right_w[static_cast<size_t>(j) * 4 + g] =
                    signed_s[static_cast<size_t>(r_idx) * 4 + g] * sc * 0.25;
            }
        }

        const int strip = std::max(
            1, static_cast<int>((16ULL << 20) / (static_cast<size_t>(count) * sizeof(c64))));
        for (int start = 0; start < count; start += strip) {
            int stop = std::min(start + strip, count);
            parallel_for(start, stop, [&](int i_loc) {
                int r_idx = active_r[i_loc];
                const c64* row_ptr = rows.data() + static_cast<size_t>(r_idx) * N;
                double lsc = left_scale[i_loc];
                for (int j = 0; j < count; ++j) {
                    const int* ri = right_img.data() + static_cast<size_t>(j) * 4;
                    const double* rw = right_w.data() + static_cast<size_t>(j) * 4;
                    c64 val = row_ptr[ri[0]] * rw[0] + row_ptr[ri[1]] * rw[1] +
                              row_ptr[ri[2]] * rw[2] + row_ptr[ri[3]] * rw[3];
                    A_s_f64[static_cast<size_t>(j) * count + i_loc] = val * lsc;
                }
            }, 8);
        }

        // Pack scaled active RHS columns [count x q_act] col-major
        std::vector<c64> rhs_col_f64(static_cast<size_t>(count) * q_act);
        for (int ca = 0; ca < q_act; ++ca) {
            int c = act_cols[ca];
            double sc = col_scales[c];
            c64* dst = rhs_col_f64.data() + static_cast<size_t>(ca) * count;
            for (int j = 0; j < count; ++j) {
                c64 v = rhs_full[static_cast<size_t>(j) * q_rhs + c];
                dst[j] = c64(v.real() / sc, v.imag() / sc);
            }
        }

        std::vector<c64> sol_col_f64(static_cast<size_t>(count) * q_act, c64(0.0, 0.0));
        bool solved_f32 = false;
        if (use_f32_lu && count > 32) {
            SingleThreadBlasGuard blas_guard;
            std::vector<c32> A_s_f32(static_cast<size_t>(count) * count);
            for (size_t i = 0; i < A_s_f64.size(); ++i) {
                A_s_f32[i] = c32(static_cast<float>(A_s_f64[i].real()),
                                 static_cast<float>(A_s_f64[i].imag()));
            }
            std::vector<int> ipiv(count);
            int n_lap = count, q_lap = q_act, info = 0;
            cgetrf_(&n_lap, &n_lap, A_s_f32.data(), &n_lap, ipiv.data(), &info);
            if (info == 0) {
                std::vector<c32> x32(static_cast<size_t>(count) * q_act);
                for (size_t i = 0; i < rhs_col_f64.size(); ++i) {
                    x32[i] = c32(static_cast<float>(rhs_col_f64[i].real()),
                                 static_cast<float>(rhs_col_f64[i].imag()));
                }
                char trans_n = 'N';
                cgetrs_(&trans_n, &n_lap, &q_lap, A_s_f32.data(), &n_lap, ipiv.data(),
                        x32.data(), &n_lap, &info);
                if (info == 0) {
                    for (size_t i = 0; i < x32.size(); ++i) {
                        sol_col_f64[i] = c64(x32[i].real(), x32[i].imag());
                    }
                    solved_f32 = true;
                    precision_label = (cfg.precision == PrecisionMode::FP32) ? "FP32" : "FP32_IR";

                    if (cfg.precision != PrecisionMode::FP32 && cfg.max_refinement_steps > 0) {
                        std::vector<c64> res64(rhs_col_f64.size());
                        const c64 one(1.0, 0.0), neg_one(-1.0, 0.0);
                        double bn = frob_norm_f64(rhs_col_f64.data(), rhs_col_f64.size());
                        for (int it = 0; it < cfg.max_refinement_steps; ++it) {
                            res64 = rhs_col_f64;
                            zgemm_("N", "N", &n_lap, &q_lap, &n_lap, &neg_one, A_s_f64.data(),
                                   &n_lap, sol_col_f64.data(), &n_lap, &one, res64.data(), &n_lap);
                            double rn = frob_norm_f64(res64.data(), res64.size());
                            double rel_s = (bn > 0.0) ? (rn / bn) : 0.0;
                            if (rel_s <= cfg.refinement_tol || rn == 0.0) break;
                            for (size_t i = 0; i < res64.size(); ++i) {
                                c64 v(res64[i].real() / rn, res64[i].imag() / rn);
                                x32[i] = c32(static_cast<float>(v.real()),
                                             static_cast<float>(v.imag()));
                            }
                            cgetrs_(&trans_n, &n_lap, &q_lap, A_s_f32.data(), &n_lap, ipiv.data(),
                                    x32.data(), &n_lap, &info);
                            if (info != 0) break;
                            for (size_t i = 0; i < x32.size(); ++i) {
                                sol_col_f64[i] += c64(x32[i].real(), x32[i].imag()) * rn;
                            }
                            max_sector_iters = std::max(max_sector_iters, 1 + it + 1);
                        }
                        res64 = rhs_col_f64;
                        zgemm_("N", "N", &n_lap, &q_lap, &n_lap, &neg_one, A_s_f64.data(),
                               &n_lap, sol_col_f64.data(), &n_lap, &one, res64.data(), &n_lap);
                        double rel_final = (bn > 0.0)
                                               ? (frob_norm_f64(res64.data(), res64.size()) / bn)
                                               : 0.0;
                        if (!std::isfinite(rel_final) || rel_final > 1e-9) {
                            solved_f32 = false;
                        }
                    }
                }
            }
        }

        if (!solved_f32) {
            SingleThreadBlasGuard blas_guard;
            std::vector<int> ipiv(count);
            int n_lap = count, q_lap = q_act, info = 0;
            zgetrf_(&n_lap, &n_lap, A_s_f64.data(), &n_lap, ipiv.data(), &info);
            if (info != 0) {
                return fail_sym("reflection_sector_singular");
            }
            sol_col_f64 = rhs_col_f64;
            char trans_n = 'N';
            zgetrs_(&trans_n, &n_lap, &q_lap, A_s_f64.data(), &n_lap, ipiv.data(),
                    sol_col_f64.data(), &n_lap, &info);
            if (info != 0) {
                return fail_sym("reflection_sector_solve_failed");
            }
            precision_label = "FP64";
        }

        // Accumulate X += Q_s * (sol_col_f64 * col_scales)
        for (int ca = 0; ca < q_act; ++ca) {
            int c = act_cols[ca];
            double csc = col_scales[c];
            const c64* scol = sol_col_f64.data() + static_cast<size_t>(ca) * count;
            for (int j = 0; j < count; ++j) {
                c64 xv = scol[j] * csc;
                const int* ri = right_img.data() + static_cast<size_t>(j) * 4;
                const double* rw = right_w.data() + static_cast<size_t>(j) * 4;
                for (int g = 0; g < 4; ++g) {
                    X_out[static_cast<size_t>(ri[g]) * q_rhs + c] += rw[g] * xv;
                }
            }
        }
    }

    // 6. Verify true unreduced FP64 residual ||B - A X||_F / ||B||_F
    std::vector<c64> true_R(sz), tmp1, tmp2;
    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose,
                      B, X_out.data(), true_R.data(), tmp1, tmp2);
    double max_global_scale = 0.0;
    for (int r = 0; r < N; ++r) {
        const c64* row = B + static_cast<size_t>(r) * q_rhs;
        for (int c = 0; c < q_rhs; ++c) {
            max_global_scale = std::max(max_global_scale,
                                        std::max(std::abs(row[c].real()), std::abs(row[c].imag())));
        }
    }
    double rel_res = 0.0;
    if (max_global_scale > 0.0) {
        int exp_g = 0;
        (void)std::frexp(max_global_scale, &exp_g);
        double b2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < sz; ++i) {
            c64 bs(std::ldexp(B[i].real(), -exp_g), std::ldexp(B[i].imag(), -exp_g));
            c64 rs(std::ldexp(true_R[i].real(), -exp_g), std::ldexp(true_R[i].imag(), -exp_g));
            b2 += std::norm(bs);
            r2 += std::norm(rs);
        }
        rel_res = (b2 > 0.0) ? std::sqrt(r2 / b2) : 0.0;
    }
    if (!std::isfinite(rel_res) || rel_res > std::max(1e-7, cfg.tol * 10.0)) {
        return fail_sym("reflection_residual_fallback");
    }

    out = SolverOutput{};
    out.n_atoms = lay.n_atoms;
    out.n_dim = N;
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B, B + sz);
    out.C_total = std::move(X_out);
    out.certificate = make_cert(cluster, lay, tmat, energy_idx, rtr_plan, fmm_plan, rel_res);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
    out.timings.iterations = max_sector_iters;
    out.timings.final_rel_residual = rel_res;
    out.timings.solve_ms = ms;
    out.timings.total_ms = ms;
    out.timings.host_rss_mib = std::max(peak_host_rss_mib(), current_host_rss_mib());
    out.timings.method_used = "Reflection2D";
    out.timings.device_used = "CPU";
    out.timings.precision_used = precision_label;
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
    out.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
    if (fallback_reason_out) fallback_reason_out->clear();
    return true;
}

// ============================================================================
// Internal Helpers: Complex LU for small b x b blocks & StarRoot(Shell-1) LDL^T
// ============================================================================

namespace {

/// Solves a tiny row-major [b x b] complex linear system A * X = B (X, B are [b x m])
/// via partial-pivoted Gaussian elimination. Returns false if singular/non-finite.
bool solve_small_complex_lu(int b, int m, const c64* A_in, const c64* B_in, c64* X_out) {
    if (b <= 0 || m <= 0) return false;
    std::vector<c64> A(A_in, A_in + static_cast<size_t>(b) * b);
    std::vector<c64> B(B_in, B_in + static_cast<size_t>(b) * m);
    double max_a = 0.0;
    for (const c64& v : A) {
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) return false;
        max_a = std::max(max_a, std::abs(v));
    }
    if (max_a <= 0.0) return false;
    const double piv_floor = 1e-28 * max_a;

    for (int k = 0; k < b; ++k) {
        int piv = k;
        double best = std::abs(A[static_cast<size_t>(k) * b + k]);
        for (int i = k + 1; i < b; ++i) {
            double v = std::abs(A[static_cast<size_t>(i) * b + k]);
            if (v > best) {
                best = v;
                piv = i;
            }
        }
        if (best <= piv_floor || !std::isfinite(best)) return false;
        if (piv != k) {
            for (int j = k; j < b; ++j) {
                std::swap(A[static_cast<size_t>(k) * b + j], A[static_cast<size_t>(piv) * b + j]);
            }
            for (int j = 0; j < m; ++j) {
                std::swap(B[static_cast<size_t>(k) * m + j], B[static_cast<size_t>(piv) * m + j]);
            }
        }
        c64 diag = A[static_cast<size_t>(k) * b + k];
        for (int i = k + 1; i < b; ++i) {
            c64 fac = A[static_cast<size_t>(i) * b + k] / diag;
            A[static_cast<size_t>(i) * b + k] = c64(0.0, 0.0);
            for (int j = k + 1; j < b; ++j) {
                A[static_cast<size_t>(i) * b + j] -= fac * A[static_cast<size_t>(k) * b + j];
            }
            for (int j = 0; j < m; ++j) {
                B[static_cast<size_t>(i) * m + j] -= fac * B[static_cast<size_t>(k) * m + j];
            }
        }
    }

    for (int i = b - 1; i >= 0; --i) {
        c64 diag = A[static_cast<size_t>(i) * b + i];
        for (int j = 0; j < m; ++j) {
            c64 s = B[static_cast<size_t>(i) * m + j];
            for (int k = i + 1; k < b; ++k) {
                s -= A[static_cast<size_t>(i) * b + k] * X_out[static_cast<size_t>(k) * m + j];
            }
            c64 xv = s / diag;
            if (!std::isfinite(xv.real()) || !std::isfinite(xv.imag())) return false;
            X_out[static_cast<size_t>(i) * m + j] = xv;
        }
    }
    return true;
}

/// Exact complex-symmetric LDL^T factorization with symmetric rook/diagonal
/// pivoting for a dense [n x n] row-major complex-symmetric matrix S = S^T.
/// Preserves symmetry algebraically: P S P^T = L D L^T.
/// Reference: Duff, Reid, Munksgaard & Nielsen (1979); Bunch & Kaufman (1977).
struct DenseSymLDLT {
    int n = 0;
    std::vector<c64> L;          ///< [n x n] unit lower-triangular row-major
    std::vector<c64> D;          ///< [n x n] block-diagonal (1x1 or 2x2) stored via pivot_sz
    std::vector<int> piv_perm;   ///< permutation: permuted idx -> original idx
    std::vector<int> piv_sz;     ///< block size 1, 2, or 0 (continuation of previous 2x2)
    bool valid = false;

    bool factor(int dim, const c64* S_in) {
        n = dim;
        valid = false;
        if (n <= 0) return false;
        std::vector<c64> A(static_cast<size_t>(n) * n);
        // Symmetrize explicitly against 1e-16 roundoff
        for (int i = 0; i < n; ++i) {
            for (int j = i; j < n; ++j) {
                c64 v = 0.5 * (S_in[static_cast<size_t>(i) * n + j] +
                               S_in[static_cast<size_t>(j) * n + i]);
                if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) return false;
                A[static_cast<size_t>(i) * n + j] = v;
                A[static_cast<size_t>(j) * n + i] = v;
            }
        }
        L.assign(static_cast<size_t>(n) * n, c64(0.0, 0.0));
        D.assign(static_cast<size_t>(n) * 2, c64(0.0, 0.0)); // [k*2+0] = d_kk, [k*2+1] = d_{k,k+1}
        piv_perm.resize(n);
        piv_sz.assign(n, 0);
        for (int i = 0; i < n; ++i) piv_perm[i] = i;

        auto sym_swap = [&](int p, int q) {
            if (p == q) return;
            std::swap(piv_perm[p], piv_perm[q]);
            for (int j = 0; j < n; ++j) std::swap(A[static_cast<size_t>(p) * n + j], A[static_cast<size_t>(q) * n + j]);
            for (int i = 0; i < n; ++i) std::swap(A[static_cast<size_t>(i) * n + p], A[static_cast<size_t>(i) * n + q]);
            for (int j = 0; j < std::min(p, q); ++j) {
                std::swap(L[static_cast<size_t>(p) * n + j], L[static_cast<size_t>(q) * n + j]);
            }
        };

        const double alpha_bk = 0.6403882032022076; // (1 + sqrt(17)) / 8
        int k = 0;
        while (k < n) {
            int rem = n - k;
            if (rem == 1) {
                c64 d = A[static_cast<size_t>(k) * n + k];
                if (std::abs(d) < 1e-28) return false;
                D[static_cast<size_t>(k) * 2] = d;
                L[static_cast<size_t>(k) * n + k] = c64(1.0, 0.0);
                piv_sz[k] = 1;
                ++k;
                continue;
            }
            // Choose largest diagonal vs off-diagonal (Bunch-Kaufman for complex-symmetric)
            int r_max = k;
            double d_max = std::abs(A[static_cast<size_t>(k) * n + k]);
            for (int i = k + 1; i < n; ++i) {
                double dv = std::abs(A[static_cast<size_t>(i) * n + i]);
                if (dv > d_max) {
                    d_max = dv;
                    r_max = i;
                }
            }
            if (r_max != k) sym_swap(k, r_max);
            double abs_akk = std::abs(A[static_cast<size_t>(k) * n + k]);
            int imax = k + 1;
            double col_max = 0.0;
            for (int i = k + 1; i < n; ++i) {
                double cv = std::abs(A[static_cast<size_t>(i) * n + k]);
                if (cv > col_max) {
                    col_max = cv;
                    imax = i;
                }
            }
            if (std::max(abs_akk, col_max) < 1e-28) return false;
            if (abs_akk >= alpha_bk * col_max) {
                // 1x1 pivot
                c64 d = A[static_cast<size_t>(k) * n + k];
                c64 dinv = c64(1.0, 0.0) / d;
                D[static_cast<size_t>(k) * 2] = d;
                piv_sz[k] = 1;
                L[static_cast<size_t>(k) * n + k] = c64(1.0, 0.0);
                for (int i = k + 1; i < n; ++i) {
                    L[static_cast<size_t>(i) * n + k] = A[static_cast<size_t>(i) * n + k] * dinv;
                }
                for (int i = k + 1; i < n; ++i) {
                    c64 li_d = A[static_cast<size_t>(i) * n + k];
                    for (int j = i; j < n; ++j) {
                        c64 upd = li_d * L[static_cast<size_t>(j) * n + k];
                        A[static_cast<size_t>(i) * n + j] -= upd;
                        A[static_cast<size_t>(j) * n + i] = A[static_cast<size_t>(i) * n + j];
                    }
                }
                ++k;
            } else {
                // 2x2 symmetric pivot (k, imax)
                sym_swap(k + 1, imax);
                c64 d00 = A[static_cast<size_t>(k) * n + k];
                c64 d01 = A[static_cast<size_t>(k) * n + (k + 1)];
                c64 d11 = A[static_cast<size_t>(k + 1) * n + (k + 1)];
                c64 det = d00 * d11 - d01 * d01;
                if (std::abs(det) < 1e-30) return false;
                c64 idet = c64(1.0, 0.0) / det;
                D[static_cast<size_t>(k) * 2 + 0] = d00;
                D[static_cast<size_t>(k) * 2 + 1] = d01;
                D[static_cast<size_t>(k + 1) * 2 + 0] = d11;
                piv_sz[k] = 2;
                piv_sz[k + 1] = 0;
                L[static_cast<size_t>(k) * n + k] = c64(1.0, 0.0);
                L[static_cast<size_t>(k + 1) * n + (k + 1)] = c64(1.0, 0.0);
                for (int i = k + 2; i < n; ++i) {
                    c64 a0 = A[static_cast<size_t>(i) * n + k];
                    c64 a1 = A[static_cast<size_t>(i) * n + (k + 1)];
                    L[static_cast<size_t>(i) * n + k] = (d11 * a0 - d01 * a1) * idet;
                    L[static_cast<size_t>(i) * n + (k + 1)] = (-d01 * a0 + d00 * a1) * idet;
                }
                for (int i = k + 2; i < n; ++i) {
                    c64 a0 = A[static_cast<size_t>(i) * n + k];
                    c64 a1 = A[static_cast<size_t>(i) * n + (k + 1)];
                    for (int j = i; j < n; ++j) {
                        c64 upd = a0 * L[static_cast<size_t>(j) * n + k] +
                                  a1 * L[static_cast<size_t>(j) * n + (k + 1)];
                        A[static_cast<size_t>(i) * n + j] -= upd;
                        A[static_cast<size_t>(j) * n + i] = A[static_cast<size_t>(i) * n + j];
                    }
                }
                k += 2;
            }
        }
        valid = true;
        return true;
    }

    void solve(const c64* b_row, c64* x_row, int m) const {
        std::vector<c64> w(static_cast<size_t>(n) * m);
        // Permute b -> w
        for (int i = 0; i < n; ++i) {
            std::copy_n(b_row + static_cast<size_t>(piv_perm[i]) * m, m,
                        w.data() + static_cast<size_t>(i) * m);
        }
        // Forward substitution L y = w
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                c64 lij = L[static_cast<size_t>(i) * n + j];
                if (lij == c64(0.0, 0.0)) continue;
                for (int c = 0; c < m; ++c) {
                    w[static_cast<size_t>(i) * m + c] -= lij * w[static_cast<size_t>(j) * m + c];
                }
            }
        }
        // Diagonal block solve D z = y
        int k = 0;
        while (k < n) {
            if (piv_sz[k] == 1) {
                c64 dinv = c64(1.0, 0.0) / D[static_cast<size_t>(k) * 2];
                for (int c = 0; c < m; ++c) w[static_cast<size_t>(k) * m + c] *= dinv;
                ++k;
            } else {
                c64 d00 = D[static_cast<size_t>(k) * 2 + 0];
                c64 d01 = D[static_cast<size_t>(k) * 2 + 1];
                c64 d11 = D[static_cast<size_t>(k + 1) * 2 + 0];
                c64 idet = c64(1.0, 0.0) / (d00 * d11 - d01 * d01);
                for (int c = 0; c < m; ++c) {
                    c64 y0 = w[static_cast<size_t>(k) * m + c];
                    c64 y1 = w[static_cast<size_t>(k + 1) * m + c];
                    w[static_cast<size_t>(k) * m + c] = (d11 * y0 - d01 * y1) * idet;
                    w[static_cast<size_t>(k + 1) * m + c] = (-d01 * y0 + d00 * y1) * idet;
                }
                k += 2;
            }
        }
        // Backward substitution L^T u = z
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i + 1; j < n; ++j) {
                c64 lji = L[static_cast<size_t>(j) * n + i];
                if (lji == c64(0.0, 0.0)) continue;
                for (int c = 0; c < m; ++c) {
                    w[static_cast<size_t>(i) * m + c] -= lji * w[static_cast<size_t>(j) * m + c];
                }
            }
        }
        // Inverse permutation u -> x
        for (int i = 0; i < n; ++i) {
            std::copy_n(w.data() + static_cast<size_t>(i) * m, m,
                        x_row + static_cast<size_t>(piv_perm[i]) * m);
        }
    }
};

/// Builds exact P_tilde-symmetric operator block A_nat[sub, sub] via RTRPlan (or
/// fallback matrix-free probes when only FmmPlan is supplied).
/// Convention: (G^0)^T = P_tilde G^0 P_tilde, A_nat = P_tilde T^{-1} - P_tilde G^0 = A_nat^T.
void assemble_anat_subblock(const AtomLayout& lay,
                            const RTRPlan* rtr_plan,
                            const FmmPlan* fmm_plan,
                            const SymGauge& g,
                            const std::vector<c64>& t_diag,
                            const std::vector<int>& sub_atoms,
                            std::vector<c64>& sub_A_rowmajor,
                            int& sub_dim_out) {
    const int n_sub = static_cast<int>(sub_atoms.size());
    int dim = 0;
    std::vector<int> sub_off(n_sub + 1, 0);
    for (int i = 0; i < n_sub; ++i) {
        int a = sub_atoms[i];
        sub_off[i] = dim;
        dim += lay.atom_offset[a + 1] - lay.atom_offset[a];
    }
    sub_off[n_sub] = dim;
    sub_dim_out = dim;
    sub_A_rowmajor.assign(static_cast<size_t>(dim) * dim, c64(0.0, 0.0));
    if (dim == 0) return;

    // Collect full (I - T G^0) subblock into col-major buffer
    std::vector<c64> M_col(static_cast<size_t>(dim) * dim, c64(0.0, 0.0));
    if (rtr_plan != nullptr) {
        assemble_subblock_cpu_f64(*rtr_plan, sub_atoms.data(), n_sub, t_diag.data(), M_col.data());
    } else if (fmm_plan != nullptr) {
        // Fallback: probe via FMM for tiny root subblocks (<= ~13 atoms)
        std::vector<c64> E(static_cast<size_t>(lay.n_dim) * dim, c64(0.0, 0.0));
        std::vector<c64> G(static_cast<size_t>(lay.n_dim) * dim, c64(0.0, 0.0));
        for (int i = 0; i < n_sub; ++i) {
            int a = sub_atoms[i];
            int sz_a = lay.atom_offset[a + 1] - lay.atom_offset[a];
            for (int k = 0; k < sz_a; ++k) {
                E[static_cast<size_t>(lay.atom_offset[a] + k) * dim + (sub_off[i] + k)] = c64(1.0, 0.0);
            }
        }
        apply_g0_fmm(*fmm_plan, E.data(), G.data(), dim, false, false);
        for (int i = 0; i < n_sub; ++i) {
            int a = sub_atoms[i];
            int sz_a = lay.atom_offset[a + 1] - lay.atom_offset[a];
            for (int k = 0; k < sz_a; ++k) {
                int r_glob = lay.atom_offset[a] + k;
                int r_loc = sub_off[i] + k;
                c64 td = t_diag[r_glob];
                for (int c_loc = 0; c_loc < dim; ++c_loc) {
                    c64 val = -td * G[static_cast<size_t>(r_glob) * dim + c_loc];
                    if (r_loc == c_loc) val += c64(1.0, 0.0);
                    M_col[static_cast<size_t>(c_loc) * dim + r_loc] = val;
                }
            }
        }
    }

    // Left-scale each atom block by P_tilde * T^{-1} (on inactive channels, keep P_tilde * I)
    for (int i = 0; i < n_sub; ++i) {
        int a = sub_atoms[i];
        int base_g = lay.atom_offset[a];
        int sz_a = lay.atom_offset[a + 1] - base_g;
        for (int k = 0; k < sz_a; ++k) {
            int r_glob = base_g + k;
            int pr_glob = g.perm[r_glob];
            int pr_loc = sub_off[i] + (pr_glob - base_g);
            int r_loc = sub_off[i] + k;
            c64 fac = g.active[pr_glob] ? (g.sign[r_glob] / t_diag[pr_glob]) : c64(g.sign[r_glob], 0.0);
            for (int c_loc = 0; c_loc < dim; ++c_loc) {
                sub_A_rowmajor[static_cast<size_t>(r_loc) * dim + c_loc] =
                    fac * M_col[static_cast<size_t>(c_loc) * dim + pr_loc];
            }
        }
    }
    // Enforce exact floating-point symmetry
    for (int i = 0; i < dim; ++i) {
        for (int j = i + 1; j < dim; ++j) {
            c64 v = 0.5 * (sub_A_rowmajor[static_cast<size_t>(i) * dim + j] +
                           sub_A_rowmajor[static_cast<size_t>(j) * dim + i]);
            sub_A_rowmajor[static_cast<size_t>(i) * dim + j] = v;
            sub_A_rowmajor[static_cast<size_t>(j) * dim + i] = v;
        }
    }
}

/// StarRoot(Shell-1) symmetric LDL^T zero-fill spanning-tree preconditioner on A_nat.
/// Groups the emitter + its 1st coordination shell into a single dense symmetric root
/// super-node R, then connects all remaining atoms via a Prim MST zero-fill tree rooted
/// at R. Leaf-to-root symmetric Schur elimination (S_pp -= E_pc D_cc^{-1} E_pc^T)
/// preserves EXACT complex symmetry M^{-1} = (M^{-1})^T required by Block_PCOCR.
struct StarRootTreePrecond {
    int n_atoms = 0;
    int n_dim = 0;
    std::vector<int> root_atoms;
    std::vector<int> root_glob_map; // [root_dim] -> global row
    DenseSymLDLT root_ldlt;

    // Non-root tree nodes ordered parent-before-child (BFS order)
    struct TreeNode {
        int atom = -1;
        int parent = -1;          ///< global atom index (-1 if root)
        int parent_is_root = 0;   ///< 1 if parent is in root_atoms
        int sz = 0;
        int p_sz = 0;
        std::vector<c64> E_pc;    ///< [p_sz x sz] symmetric off-diagonal block A_nat[parent, child]
        DenseSymLDLT diag_ldlt;   ///< factored Schur complement S_cc [sz x sz]
    };
    std::vector<TreeNode> nodes;  ///< BFS order (parents before children)
    std::vector<int> atom_to_node;
    std::vector<uint8_t> is_root_atom;
    std::vector<int> atom_offset;
    bool valid = false;

    bool build(const ClusterSpec& cluster,
               const AtomLayout& lay,
               const RTRPlan* rtr_plan,
               const FmmPlan* fmm_plan,
               const SymGauge& g,
               const std::vector<c64>& t_diag,
               int anchor_atom,
               int star_root_atoms) {
        valid = false;
        n_atoms = lay.n_atoms;
        n_dim = lay.n_dim;
        atom_offset = lay.atom_offset;
        if (n_atoms <= 0 || n_dim <= 0) return false;
        // Skip FMM tree edge assembly if no RTRPlan is available unless cluster is small
        const int eff_root_n = std::clamp(star_root_atoms, 1, std::min(n_atoms, 24));
        const int anc = std::clamp(anchor_atom, 0, n_atoms - 1);

        // 1. Pick root super-node: anchor + (eff_root_n - 1) nearest neighbors
        std::vector<std::pair<double, int>> dists;
        dists.reserve(n_atoms);
        const auto& pa = cluster.atoms[anc];
        for (int a = 0; a < n_atoms; ++a) {
            double dx = cluster.atoms[a].x - pa.x;
            double dy = cluster.atoms[a].y - pa.y;
            double dz = cluster.atoms[a].z - pa.z;
            dists.push_back({dx * dx + dy * dy + dz * dz, a});
        }
        std::sort(dists.begin(), dists.end());
        root_atoms.clear();
        is_root_atom.assign(n_atoms, 0);
        for (int i = 0; i < eff_root_n; ++i) {
            int a = dists[i].second;
            root_atoms.push_back(a);
            is_root_atom[a] = 1;
        }
        root_glob_map.clear();
        for (int a : root_atoms) {
            for (int r = atom_offset[a]; r < atom_offset[a + 1]; ++r) root_glob_map.push_back(r);
        }

        // 2. Assemble dense root block A_nat[R, R]
        std::vector<c64> root_A;
        int root_dim = 0;
        assemble_anat_subblock(lay, rtr_plan, fmm_plan, g, t_diag, root_atoms, root_A, root_dim);
        if (root_dim <= 0) return false;

        // 3. Build Prim MST attaching remaining atoms to root super-node R
        std::vector<uint8_t> in_tree = is_root_atom;
        std::vector<double> best_d2(n_atoms, std::numeric_limits<double>::infinity());
        std::vector<int> best_par(n_atoms, -1);
        for (int a = 0; a < n_atoms; ++a) {
            if (in_tree[a]) continue;
            for (int r : root_atoms) {
                double dx = cluster.atoms[a].x - cluster.atoms[r].x;
                double dy = cluster.atoms[a].y - cluster.atoms[r].y;
                double dz = cluster.atoms[a].z - cluster.atoms[r].z;
                double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2[a]) {
                    best_d2[a] = d2;
                    best_par[a] = r;
                }
            }
        }
        atom_to_node.assign(n_atoms, -1);
        nodes.clear();
        nodes.reserve(n_atoms - eff_root_n);

        // Map global atom -> offset inside root_A
        std::vector<int> root_atom_off(n_atoms, -1);
        int roff = 0;
        for (int a : root_atoms) {
            root_atom_off[a] = roff;
            roff += atom_offset[a + 1] - atom_offset[a];
        }

        // Store per-node mutable Schur diagonal blocks
        std::vector<std::vector<c64>> node_diag;
        node_diag.reserve(n_atoms - eff_root_n);

        const int n_attach = n_atoms - eff_root_n;
        for (int step = 0; step < n_attach; ++step) {
            int pick = -1;
            double pick_d2 = std::numeric_limits<double>::infinity();
            for (int a = 0; a < n_atoms; ++a) {
                if (!in_tree[a] && best_d2[a] < pick_d2) {
                    pick_d2 = best_d2[a];
                    pick = a;
                }
            }
            if (pick < 0) break;
            in_tree[pick] = 1;
            int par = best_par[pick];
            TreeNode tn;
            tn.atom = pick;
            tn.parent = par;
            tn.parent_is_root = is_root_atom[par];
            tn.sz = atom_offset[pick + 1] - atom_offset[pick];
            tn.p_sz = atom_offset[par + 1] - atom_offset[par];

            // Assemble 2-atom edge block [par, pick] to extract E_pc & initial D_cc
            std::vector<int> pair_atoms = {par, pick};
            std::vector<c64> pair_A;
            int pair_dim = 0;
            assemble_anat_subblock(lay, rtr_plan, fmm_plan, g, t_diag, pair_atoms, pair_A, pair_dim);
            tn.E_pc.assign(static_cast<size_t>(tn.p_sz) * tn.sz, c64(0.0, 0.0));
            for (int i = 0; i < tn.p_sz; ++i) {
                for (int j = 0; j < tn.sz; ++j) {
                    tn.E_pc[static_cast<size_t>(i) * tn.sz + j] =
                        pair_A[static_cast<size_t>(i) * pair_dim + (tn.p_sz + j)];
                }
            }
            std::vector<c64> Dcc(static_cast<size_t>(tn.sz) * tn.sz, c64(0.0, 0.0));
            for (int i = 0; i < tn.sz; ++i) {
                for (int j = 0; j < tn.sz; ++j) {
                    Dcc[static_cast<size_t>(i) * tn.sz + j] =
                        pair_A[static_cast<size_t>(tn.p_sz + i) * pair_dim + (tn.p_sz + j)];
                }
            }
            atom_to_node[pick] = static_cast<int>(nodes.size());
            nodes.push_back(std::move(tn));
            node_diag.push_back(std::move(Dcc));

            // Update Prim frontier distances
            for (int a = 0; a < n_atoms; ++a) {
                if (in_tree[a]) continue;
                double dx = cluster.atoms[a].x - cluster.atoms[pick].x;
                double dy = cluster.atoms[a].y - cluster.atoms[pick].y;
                double dz = cluster.atoms[a].z - cluster.atoms[pick].z;
                double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2[a]) {
                    best_d2[a] = d2;
                    best_par[a] = pick;
                }
            }
        }

        // 4. Bottom-up symmetric Schur elimination (leaves -> root)
        std::vector<c64> tmp_sol;
        for (int idx = static_cast<int>(nodes.size()) - 1; idx >= 0; --idx) {
            TreeNode& tn = nodes[idx];
            if (!tn.diag_ldlt.factor(tn.sz, node_diag[idx].data())) return false;
            // Compute W^T = D_cc^{-1} E_pc^T  [sz x p_sz]
            std::vector<c64> Et(static_cast<size_t>(tn.sz) * tn.p_sz);
            for (int i = 0; i < tn.p_sz; ++i) {
                for (int j = 0; j < tn.sz; ++j) {
                    Et[static_cast<size_t>(j) * tn.p_sz + i] = tn.E_pc[static_cast<size_t>(i) * tn.sz + j];
                }
            }
            tmp_sol.resize(Et.size());
            tn.diag_ldlt.solve(Et.data(), tmp_sol.data(), tn.p_sz);

            // Schur update: S_pp -= E_pc * tmp_sol  (symmetric!)
            if (tn.parent_is_root) {
                int pr = root_atom_off[tn.parent];
                for (int i = 0; i < tn.p_sz; ++i) {
                    for (int j = i; j < tn.p_sz; ++j) {
                        c64 s(0.0, 0.0);
                        for (int k = 0; k < tn.sz; ++k) {
                            s += tn.E_pc[static_cast<size_t>(i) * tn.sz + k] *
                                 tmp_sol[static_cast<size_t>(k) * tn.p_sz + j];
                        }
                        root_A[static_cast<size_t>(pr + i) * root_dim + (pr + j)] -= s;
                        root_A[static_cast<size_t>(pr + j) * root_dim + (pr + i)] =
                            root_A[static_cast<size_t>(pr + i) * root_dim + (pr + j)];
                    }
                }
            } else {
                int pid = atom_to_node[tn.parent];
                if (pid < 0) return false;
                auto& Spp = node_diag[pid];
                for (int i = 0; i < tn.p_sz; ++i) {
                    for (int j = i; j < tn.p_sz; ++j) {
                        c64 s(0.0, 0.0);
                        for (int k = 0; k < tn.sz; ++k) {
                            s += tn.E_pc[static_cast<size_t>(i) * tn.sz + k] *
                                 tmp_sol[static_cast<size_t>(k) * tn.p_sz + j];
                        }
                        Spp[static_cast<size_t>(i) * tn.p_sz + j] -= s;
                        Spp[static_cast<size_t>(j) * tn.p_sz + i] = Spp[static_cast<size_t>(i) * tn.p_sz + j];
                    }
                }
            }
        }

        if (!root_ldlt.factor(root_dim, root_A.data())) return false;
        valid = true;
        return true;
    }

    /// Applies exact symmetric preconditioner z = M^{-1} r  (r, z row-major [n_dim x m]).
    void apply(const c64* r_row, c64* z_row, int m) const {
        if (!valid) {
            std::copy_n(r_row, static_cast<size_t>(n_dim) * m, z_row);
            return;
        }
        std::vector<c64> w(r_row, r_row + static_cast<size_t>(n_dim) * m);
        std::vector<c64> tmp_c, tmp_p;

        // 1. Forward elimination (leaves -> root)
        for (int idx = static_cast<int>(nodes.size()) - 1; idx >= 0; --idx) {
            const TreeNode& tn = nodes[idx];
            tmp_c.resize(static_cast<size_t>(tn.sz) * m);
            tn.diag_ldlt.solve(w.data() + static_cast<size_t>(atom_offset[tn.atom]) * m, tmp_c.data(), m);
            c64* wp = w.data() + static_cast<size_t>(atom_offset[tn.parent]) * m;
            for (int i = 0; i < tn.p_sz; ++i) {
                for (int c = 0; c < m; ++c) {
                    c64 s(0.0, 0.0);
                    for (int k = 0; k < tn.sz; ++k) {
                        s += tn.E_pc[static_cast<size_t>(i) * tn.sz + k] *
                             tmp_c[static_cast<size_t>(k) * m + c];
                    }
                    wp[static_cast<size_t>(i) * m + c] -= s;
                }
            }
        }

        // 2. Dense symmetric LDL^T solve on root super-node R
        const int root_dim = static_cast<int>(root_glob_map.size());
        std::vector<c64> rb(static_cast<size_t>(root_dim) * m);
        std::vector<c64> rx(static_cast<size_t>(root_dim) * m);
        for (int i = 0; i < root_dim; ++i) {
            std::copy_n(w.data() + static_cast<size_t>(root_glob_map[i]) * m, m,
                        rb.data() + static_cast<size_t>(i) * m);
        }
        root_ldlt.solve(rb.data(), rx.data(), m);
        for (int i = 0; i < root_dim; ++i) {
            std::copy_n(rx.data() + static_cast<size_t>(i) * m, m,
                        z_row + static_cast<size_t>(root_glob_map[i]) * m);
        }

        // 3. Backward substitution (root -> leaves)
        for (int idx = 0; idx < static_cast<int>(nodes.size()); ++idx) {
            const TreeNode& tn = nodes[idx];
            const c64* zp = z_row + static_cast<size_t>(atom_offset[tn.parent]) * m;
            tmp_c.resize(static_cast<size_t>(tn.sz) * m);
            std::copy_n(w.data() + static_cast<size_t>(atom_offset[tn.atom]) * m,
                        static_cast<size_t>(tn.sz) * m, tmp_c.data());
            for (int k = 0; k < tn.sz; ++k) {
                for (int c = 0; c < m; ++c) {
                    c64 s(0.0, 0.0);
                    for (int i = 0; i < tn.p_sz; ++i) {
                        s += tn.E_pc[static_cast<size_t>(i) * tn.sz + k] *
                             zp[static_cast<size_t>(i) * m + c];
                    }
                    tmp_c[static_cast<size_t>(k) * m + c] -= s;
                }
            }
            tn.diag_ldlt.solve(tmp_c.data(),
                               z_row + static_cast<size_t>(atom_offset[tn.atom]) * m, m);
        }
    }
};

} // namespace

// ============================================================================
// Public: P_tilde-Native Complex-Symmetric Block PCOCR (pair2/pair4)
//         with optional StarRoot(Shell-1) symmetric LDL^T & Ritz Recycling
// ============================================================================

SolverOutput solve_block_pcocr_cpu(const ClusterSpec& cluster,
                                   const RTRPlan* rtr_plan,
                                   const FmmPlan* fmm_plan,
                                   const TMatrixTable& tmat,
                                   int energy_idx,
                                   const c64* B,
                                   int q_rhs,
                                   const SolverConfig& cfg,
                                   bool adjoint_transpose,
                                   bool use_star_tree,
                                   const c64* X_init,
                                   std::vector<c64>* recycle_basis,
                                   int* recycle_n_cols) {
    auto t0 = std::chrono::steady_clock::now();
    AtomLayout lay = resolve_layout(cluster, rtr_plan, fmm_plan);
    const int N = lay.n_dim;
    const size_t sz = static_cast<size_t>(N) * q_rhs;
    const std::string mname = use_star_tree ? "Block_PCOCR_StarTree" : "Block_PCOCR";

    if (N == 0 || q_rhs == 0) {
        SolverOutput out;
        out.n_atoms = lay.n_atoms;
        out.n_dim = N;
        out.q_rhs = q_rhs;
        out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
        out.timings.method_used = mname;
        out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
        out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
        return out;
    }

    std::vector<c64> t_diag = build_t_diag_local(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
    std::string sym_reason;
    const bool sym_allowed = tmatrix_symmetry_allows_sym(tmat, sym_reason);
    if (!sym_allowed || !tmatrix_is_reciprocal(tmat, energy_idx, cfg.thermal_tmatrix)) {
        SolverOutput fb = solve_dense_lu_fallback(
            cluster, lay, rtr_plan, fmm_plan, tmat, energy_idx,
            t_diag, B, q_rhs, cfg, adjoint_transpose, t0, mname + "_FallbackLU");
        fb.timings.fallback_reason = !sym_allowed ? sym_reason : "tmatrix_not_reciprocal";
        return fb;
    }

    const double rt_cut = std::max(0.0, cfg.ramsauer_t_cutoff);
    SymGauge g = build_sym_gauge(lay, t_diag, rt_cut);
    if (g.all_inactive) {
        SolverOutput out;
        out.n_atoms = lay.n_atoms;
        out.n_dim = N;
        out.q_rhs = q_rhs;
        out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
        out.C_direct.assign(B, B + sz);
        out.C_total.assign(B, B + sz);
        out.certificate = make_cert(cluster, lay, tmat, energy_idx, rtr_plan, fmm_plan, 0.0);
        out.timings.method_used = mname;
        out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
        out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
        return out;
    }

    // Precompute T^{-1} for active rows (0 for Ramsauer-Townsend decoupled rows)
    std::vector<c64> t_inv(N, c64(0.0, 0.0));
    for (int r = 0; r < N; ++r) {
        if (g.active[r]) t_inv[r] = c64(1.0, 0.0) / t_diag[r];
    }

    // Build optional StarRoot(Shell-1) symmetric LDL^T preconditioner
    double precond_ms = 0.0;
    StarRootTreePrecond star_precond;
    bool precond_active = false;
    if (use_star_tree && lay.n_atoms <= 600) {
        auto tp0 = std::chrono::steady_clock::now();
        // Choose emitter/anchor atom as the row with maximum RHS energy
        int anchor = 0;
        double best_e = -1.0;
        for (int a = 0; a < lay.n_atoms; ++a) {
            double e = 0.0;
            for (int r = lay.atom_offset[a]; r < lay.atom_offset[a + 1]; ++r) {
                for (int c = 0; c < q_rhs; ++c) e += std::norm(B[static_cast<size_t>(r) * q_rhs + c]);
            }
            if (e > best_e) {
                best_e = e;
                anchor = a;
            }
        }
        precond_active = star_precond.build(
            cluster, lay, rtr_plan, fmm_plan, g, t_diag, anchor, cfg.star_root_atoms);
        precond_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - tp0).count();
    }

    // Diagonal Jacobi symmetric preconditioner fallback (D_inv = P_tilde * T, exact symmetric!)
    auto apply_precond = [&](const c64* r_in, c64* z_out, int b) {
        if (precond_active) {
            star_precond.apply(r_in, z_out, b);
        } else {
            // Exact inverse of diagonal part P_tilde * T^{-1} is T * P_tilde (which is symmetric!)
            parallel_for(0, N, [&](int r) {
                int pr = g.perm[r];
                c64 fac = g.active[r] ? (t_diag[r] * g.sign[r]) : c64(g.sign[r], 0.0);
                const c64* src = r_in + static_cast<size_t>(pr) * b;
                c64* dst = z_out + static_cast<size_t>(r) * b;
                for (int c = 0; c < b; ++c) dst[c] = fac * src[c];
            }, 256);
        }
    };

    // Exact P_tilde-symmetric operator: A_nat = P_tilde * T^{-1} - P_tilde * G^0 = A_nat^T
    // On Ramsauer-Townsend decoupled rows (|t_k| < cutoff), block is P_tilde * I (exact decoupling).
    std::vector<c64> g_tmp;
    auto apply_anat = [&](const c64* u_in, c64* y_out, int b) {
        size_t s = static_cast<size_t>(N) * b;
        g_tmp.resize(s);
        apply_g0_f64(rtr_plan, fmm_plan, u_in, g_tmp.data(), b, false);
        parallel_for(0, N, [&](int r) {
            int pr = g.perm[r];
            double sgn = g.sign[r];
            c64* dst = y_out + static_cast<size_t>(r) * b;
            if (!g.active[pr]) {
                const c64* us = u_in + static_cast<size_t>(pr) * b;
                for (int c = 0; c < b; ++c) dst[c] = sgn * us[c];
            } else {
                c64 ti = t_inv[pr];
                const c64* us = u_in + static_cast<size_t>(pr) * b;
                const c64* gs = g_tmp.data() + static_cast<size_t>(pr) * b;
                for (int c = 0; c < b; ++c) dst[c] = sgn * (ti * us[c] - gs[c]);
            }
        }, 256);
    };

    // Decoupled effective RHS B_eff & transformed RHS B_nat for A_nat * Z = B_nat
    std::vector<c64> B_eff(B, B + sz);
    if (g.has_inactive && !adjoint_transpose) {
        std::vector<c64> B_in(sz, c64(0.0, 0.0)), g_in(sz);
        for (int r = 0; r < N; ++r) {
            if (!g.active[r]) {
                std::copy_n(B + static_cast<size_t>(r) * q_rhs, q_rhs,
                            B_in.data() + static_cast<size_t>(r) * q_rhs);
            }
        }
        apply_g0_f64(rtr_plan, fmm_plan, B_in.data(), g_in.data(), q_rhs, false);
        for (int r = 0; r < N; ++r) {
            if (g.active[r]) {
                size_t off = static_cast<size_t>(r) * q_rhs;
                for (int c = 0; c < q_rhs; ++c) B_eff[off + c] += t_diag[r] * g_in[off + c];
            }
        }
    }

    std::vector<c64> B_nat(sz, c64(0.0, 0.0));
    if (!adjoint_transpose) {
        parallel_for(0, N, [&](int r) {
            int pr = g.perm[r];
            double sgn = g.sign[r];
            c64 fac = g.active[pr] ? (sgn * t_inv[pr]) : c64(0.0, 0.0);
            const c64* src = B_eff.data() + static_cast<size_t>(pr) * q_rhs;
            c64* dst = B_nat.data() + static_cast<size_t>(r) * q_rhs;
            for (int c = 0; c < q_rhs; ++c) dst[c] = fac * src[c];
        }, 256);
    } else {
        parallel_for(0, N, [&](int r) {
            size_t off = static_cast<size_t>(r) * q_rhs;
            if (!g.active[r]) {
                for (int c = 0; c < q_rhs; ++c) B_nat[off + c] = c64(0.0, 0.0);
            } else {
                for (int c = 0; c < q_rhs; ++c) B_nat[off + c] = B_eff[off + c];
            }
        }, 256);
    }

    // Active-channel pruning: skip zero-norm RHS columns immediately
    std::vector<int> active_cols;
    active_cols.reserve(q_rhs);
    std::vector<double> col_norms(q_rhs, 0.0);
    for (int c = 0; c < q_rhs; ++c) {
        double n2 = 0.0;
        for (int r = 0; r < N; ++r) n2 += std::norm(B_nat[static_cast<size_t>(r) * q_rhs + c]);
        col_norms[c] = std::sqrt(n2);
        if (col_norms[c] > 1e-30) active_cols.push_back(c);
    }

    std::vector<c64> Z_out(sz, c64(0.0, 0.0));
    int total_iters = 0;
    const int blk_sz = std::clamp(cfg.pcocr_block_size, 1, 4);
    const double tol_target = std::max(1e-13, cfg.tol);
    const int max_it = std::max(20, cfg.max_iters);
    bool any_failed = false;

    // Solve active columns in blocks of size blk_sz (pair2/pair4)
    auto solve_block = [&](const std::vector<int>& cols_in,
                           const std::vector<c64>& rhs_blk_init,
                           std::vector<c64>& sol_blk,
                           int& iters_blk,
                           bool& ok_blk) {
        int b = static_cast<int>(cols_in.size());
        size_t s_blk = static_cast<size_t>(N) * b;
        sol_blk.assign(s_blk, c64(0.0, 0.0));
        ok_blk = true;
        iters_blk = 0;

        // Column scaling for numerical invariance across magnitudes
        std::vector<double> csc(b, 1.0);
        std::vector<c64> R(s_blk, c64(0.0, 0.0));
        for (int c = 0; c < b; ++c) {
            double mx = 0.0;
            for (int r = 0; r < N; ++r) {
                mx = std::max(mx, std::abs(rhs_blk_init[static_cast<size_t>(r) * b + c]));
            }
            csc[c] = (mx > 0.0) ? mx : 1.0;
            for (int r = 0; r < N; ++r) {
                R[static_cast<size_t>(r) * b + c] = rhs_blk_init[static_cast<size_t>(r) * b + c] / csc[c];
            }
        }
        std::vector<double> rhs_n(b, 0.0);
        for (int c = 0; c < b; ++c) {
            double s2 = 0.0;
            for (int r = 0; r < N; ++r) s2 += std::norm(R[static_cast<size_t>(r) * b + c]);
            rhs_n[c] = std::sqrt(s2);
        }

        // Optional energy-scan Ritz subspace recycling projection (A_nat-conjugate)
        std::vector<c64> X(s_blk, c64(0.0, 0.0));
        if (cfg.pcocr_recycle_k > 0 && recycle_basis != nullptr && recycle_n_cols != nullptr &&
            *recycle_n_cols > 0 && recycle_basis->size() >= static_cast<size_t>(N) * (*recycle_n_cols)) {
            int kr = std::min(*recycle_n_cols, cfg.pcocr_recycle_k);
            std::vector<c64> AW(static_cast<size_t>(N) * kr);
            apply_anat(recycle_basis->data(), AW.data(), kr);
            std::vector<c64> G_mat(static_cast<size_t>(kr) * kr, c64(0.0, 0.0));
            std::vector<c64> F_mat(static_cast<size_t>(kr) * b, c64(0.0, 0.0));
            for (int i = 0; i < kr; ++i) {
                for (int j = i; j < kr; ++j) {
                    c64 s(0.0, 0.0);
                    for (int r = 0; r < N; ++r) {
                        s += (*recycle_basis)[static_cast<size_t>(r) * kr + i] *
                             AW[static_cast<size_t>(r) * kr + j];
                    }
                    G_mat[static_cast<size_t>(i) * kr + j] = s;
                    G_mat[static_cast<size_t>(j) * kr + i] = s;
                }
                for (int c = 0; c < b; ++c) {
                    c64 s(0.0, 0.0);
                    for (int r = 0; r < N; ++r) {
                        s += (*recycle_basis)[static_cast<size_t>(r) * kr + i] *
                             R[static_cast<size_t>(r) * b + c];
                    }
                    F_mat[static_cast<size_t>(i) * b + c] = s;
                }
            }
            std::vector<c64> coeff(static_cast<size_t>(kr) * b, c64(0.0, 0.0));
            if (solve_small_complex_lu(kr, b, G_mat.data(), F_mat.data(), coeff.data())) {
                for (int r = 0; r < N; ++r) {
                    for (int c = 0; c < b; ++c) {
                        c64 dx(0.0, 0.0), dr(0.0, 0.0);
                        for (int i = 0; i < kr; ++i) {
                            c64 ci = coeff[static_cast<size_t>(i) * b + c];
                            dx += (*recycle_basis)[static_cast<size_t>(r) * kr + i] * ci;
                            dr += AW[static_cast<size_t>(r) * kr + i] * ci;
                        }
                        X[static_cast<size_t>(r) * b + c] = dx;
                        R[static_cast<size_t>(r) * b + c] -= dr;
                    }
                }
            }
        }

        std::vector<c64> Z(s_blk), W(s_blk), U(s_blk), P(s_blk), Q(s_blk), Y(s_blk);
        apply_precond(R.data(), Z.data(), b);
        apply_anat(Z.data(), W.data(), b);
        apply_precond(W.data(), U.data(), b);
        P = Z;
        Q = W;
        Y = U;

        std::vector<c64> Phi(static_cast<size_t>(b) * b), Psi(static_cast<size_t>(b) * b);
        std::vector<c64> Phi_new(static_cast<size_t>(b) * b);
        std::vector<c64> Alpha(static_cast<size_t>(b) * b), Beta(static_cast<size_t>(b) * b);
        std::vector<c64> rec_accum;
        int rec_max = (cfg.pcocr_recycle_k > 0 && recycle_basis != nullptr) ? cfg.pcocr_recycle_k : 0;

        auto sym_dot = [&](const c64* A_v, const c64* B_v, c64* out_bb) {
            for (int i = 0; i < b; ++i) {
                for (int j = 0; j < b; ++j) {
                    c64 s(0.0, 0.0);
                    for (int r = 0; r < N; ++r) {
                        s += A_v[static_cast<size_t>(r) * b + i] * B_v[static_cast<size_t>(r) * b + j];
                    }
                    out_bb[static_cast<size_t>(i) * b + j] = s;
                }
            }
        };

        sym_dot(Z.data(), W.data(), Phi.data());
        for (int it = 0; it < max_it; ++it) {
            // Check convergence across all columns in block
            double max_rel = 0.0;
            for (int c = 0; c < b; ++c) {
                double s2 = 0.0;
                for (int r = 0; r < N; ++r) s2 += std::norm(R[static_cast<size_t>(r) * b + c]);
                max_rel = std::max(max_rel, std::sqrt(s2) / std::max(1e-30, rhs_n[c]));
            }
            if (max_rel <= tol_target) break;
            if (!std::isfinite(max_rel)) {
                ok_blk = false;
                break;
            }

            sym_dot(Q.data(), Y.data(), Psi.data());
            if (!solve_small_complex_lu(b, b, Psi.data(), Phi.data(), Alpha.data())) {
                ok_blk = false;
                break;
            }

            // Capture first few search vectors for optional energy-scan recycling
            if (rec_max > 0 && static_cast<int>(rec_accum.size() / std::max(1, N)) < rec_max) {
                int take = std::min(b, rec_max - static_cast<int>(rec_accum.size() / std::max(1, N)));
                if (rec_accum.empty()) rec_accum.resize(static_cast<size_t>(N) * rec_max, c64(0.0, 0.0));
                int cur_col = it * b;
                if (cur_col + take <= rec_max) {
                    for (int r = 0; r < N; ++r) {
                        for (int c = 0; c < take; ++c) {
                            rec_accum[static_cast<size_t>(r) * rec_max + (cur_col + c)] =
                                P[static_cast<size_t>(r) * b + c];
                        }
                    }
                }
            }

            // X += P * Alpha; R -= Q * Alpha; Z -= Y * Alpha
            parallel_for(0, N, [&](int r) {
                size_t off = static_cast<size_t>(r) * b;
                for (int j = 0; j < b; ++j) {
                    c64 dx(0.0, 0.0), dr(0.0, 0.0), dz(0.0, 0.0);
                    for (int k = 0; k < b; ++k) {
                        c64 akj = Alpha[static_cast<size_t>(k) * b + j];
                        dx += P[off + k] * akj;
                        dr += Q[off + k] * akj;
                        dz += Y[off + k] * akj;
                    }
                    X[off + j] += dx;
                    R[off + j] -= dr;
                    Z[off + j] -= dz;
                }
            }, 256);

            ++iters_blk;
            // Recompute W = A_nat Z (1 matvec) and U = M^{-1} W (1 precond)
            apply_anat(Z.data(), W.data(), b);
            apply_precond(W.data(), U.data(), b);
            sym_dot(Z.data(), W.data(), Phi_new.data());

            // Check convergence before inverting Phi for Beta
            max_rel = 0.0;
            for (int c = 0; c < b; ++c) {
                double s2 = 0.0;
                for (int r = 0; r < N; ++r) s2 += std::norm(R[static_cast<size_t>(r) * b + c]);
                max_rel = std::max(max_rel, std::sqrt(s2) / std::max(1e-30, rhs_n[c]));
            }
            if (max_rel <= tol_target) break;

            if (!solve_small_complex_lu(b, b, Phi.data(), Phi_new.data(), Beta.data())) {
                ok_blk = false;
                break;
            }
            // P = Z + P * Beta; Q = W + Q * Beta; Y = U + Y * Beta
            parallel_for(0, N, [&](int r) {
                size_t off = static_cast<size_t>(r) * b;
                c64 p_new[4], q_new[4], y_new[4];
                for (int j = 0; j < b; ++j) {
                    c64 sp = Z[off + j], sq = W[off + j], sy = U[off + j];
                    for (int k = 0; k < b; ++k) {
                        c64 bkj = Beta[static_cast<size_t>(k) * b + j];
                        sp += P[off + k] * bkj;
                        sq += Q[off + k] * bkj;
                        sy += Y[off + k] * bkj;
                    }
                    p_new[j] = sp;
                    q_new[j] = sq;
                    y_new[j] = sy;
                }
                for (int j = 0; j < b; ++j) {
                    P[off + j] = p_new[j];
                    Q[off + j] = q_new[j];
                    Y[off + j] = y_new[j];
                }
            }, 256);
            Phi.swap(Phi_new);
        }

        // Update energy-scan recycle buffer with first rec_max collected vectors
        if (ok_blk && rec_max > 0 && recycle_basis != nullptr && recycle_n_cols != nullptr &&
            !rec_accum.empty()) {
            *recycle_basis = std::move(rec_accum);
            *recycle_n_cols = rec_max;
        }

        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < b; ++c) {
                sol_blk[static_cast<size_t>(r) * b + c] = X[static_cast<size_t>(r) * b + c] * csc[c];
            }
        }
    };

    // Smart (+m, -m) mirror pairing (Lean 4 Theorem 12):
    // Any C_n-isotropic column (|b^T P_tilde b| <= 1e-6 ||b||^2) is paired with its
    // exact mirror partner p_c = P_tilde conj(b_c) (either an existing active column
    // or synthesized on the fly) so the 2x2 Gram matrix has det = -1 != 0!
    std::vector<uint8_t> col_done(q_rhs, 0);
    for (size_t idx_c = 0; idx_c < active_cols.size(); ++idx_c) {
        int c0 = active_cols[idx_c];
        if (col_done[c0]) continue;
        std::vector<c64> col(N), mir(N);
        c64 b_pb(0.0, 0.0);
        double n2 = 0.0;
        for (int r = 0; r < N; ++r) {
            col[r] = B_nat[static_cast<size_t>(r) * q_rhs + c0];
            mir[r] = g.sign[r] * std::conj(B_nat[static_cast<size_t>(g.perm[r]) * q_rhs + c0]);
            b_pb += col[r] * g.sign[r] * B_nat[static_cast<size_t>(g.perm[r]) * q_rhs + c0];
            n2 += std::norm(col[r]);
        }
        if (n2 > 0.0 && std::abs(b_pb) <= 1e-6 * n2) {
            int partner = -1;
            for (size_t j = idx_c + 1; j < active_cols.size(); ++j) {
                int c1 = active_cols[j];
                if (col_done[c1]) continue;
                c64 dot01(0.0, 0.0);
                double n1_2 = 0.0;
                for (int r = 0; r < N; ++r) {
                    c64 v1 = B_nat[static_cast<size_t>(r) * q_rhs + c1];
                    dot01 += col[r] * g.sign[r] * B_nat[static_cast<size_t>(g.perm[r]) * q_rhs + c1];
                    n1_2 += std::norm(v1);
                }
                if (n1_2 > 0.0 && std::abs(dot01) > 1e-3 * std::sqrt(n2 * n1_2)) {
                    partner = c1;
                    break;
                }
            }
            std::vector<c64> rhs_pair(static_cast<size_t>(N) * 2), sol_pair;
            if (partner >= 0) {
                for (int r = 0; r < N; ++r) {
                    rhs_pair[static_cast<size_t>(r) * 2 + 0] = col[r];
                    rhs_pair[static_cast<size_t>(r) * 2 + 1] = B_nat[static_cast<size_t>(r) * q_rhs + partner];
                }
                col_done[c0] = 1;
                col_done[partner] = 1;
                int it_b = 0;
                bool ok_b = false;
                solve_block({c0, partner}, rhs_pair, sol_pair, it_b, ok_b);
                total_iters = std::max(total_iters, it_b);
                if (!ok_b) { any_failed = true; break; }
                for (int r = 0; r < N; ++r) {
                    Z_out[static_cast<size_t>(r) * q_rhs + c0] = sol_pair[static_cast<size_t>(r) * 2 + 0];
                    Z_out[static_cast<size_t>(r) * q_rhs + partner] = sol_pair[static_cast<size_t>(r) * 2 + 1];
                }
            } else {
                for (int r = 0; r < N; ++r) {
                    rhs_pair[static_cast<size_t>(r) * 2 + 0] = col[r];
                    rhs_pair[static_cast<size_t>(r) * 2 + 1] = mir[r];
                }
                col_done[c0] = 1;
                int it_b = 0;
                bool ok_b = false;
                solve_block({c0, c0}, rhs_pair, sol_pair, it_b, ok_b);
                total_iters = std::max(total_iters, it_b);
                if (!ok_b) { any_failed = true; break; }
                for (int r = 0; r < N; ++r) {
                    Z_out[static_cast<size_t>(r) * q_rhs + c0] = sol_pair[static_cast<size_t>(r) * 2 + 0];
                }
            }
        }
    }

    // Solve remaining non-isotropic columns in blocks of size blk_sz
    std::vector<int> rem_cols;
    for (int c : active_cols) {
        if (!col_done[c]) rem_cols.push_back(c);
    }
    for (size_t pos = 0; pos < rem_cols.size() && !any_failed;) {
        int b = std::min(blk_sz, static_cast<int>(rem_cols.size() - pos));
        std::vector<int> cols(rem_cols.begin() + pos, rem_cols.begin() + pos + b);
        pos += b;
        std::vector<c64> rhs_blk(static_cast<size_t>(N) * b), sol_blk;
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < b; ++c) {
                rhs_blk[static_cast<size_t>(r) * b + c] = B_nat[static_cast<size_t>(r) * q_rhs + cols[c]];
            }
        }
        int it_b = 0;
        bool ok_b = false;
        solve_block(cols, rhs_blk, sol_blk, it_b, ok_b);
        total_iters = std::max(total_iters, it_b);
        if (!ok_b) {
            any_failed = true;
            break;
        }
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < b; ++c) {
                Z_out[static_cast<size_t>(r) * q_rhs + cols[c]] = sol_blk[static_cast<size_t>(r) * b + c];
            }
        }
    }

    // Map Z_out -> X_out in original Forward or Reciprocity variables
    std::vector<c64> X_out(sz, c64(0.0, 0.0));
    if (!adjoint_transpose) {
        parallel_for(0, N, [&](int r) {
            size_t off = static_cast<size_t>(r) * q_rhs;
            if (!g.active[r]) {
                std::copy_n(B + off, q_rhs, X_out.data() + off);
            } else {
                std::copy_n(Z_out.data() + off, q_rhs, X_out.data() + off);
            }
        }, 256);
    } else {
        parallel_for(0, N, [&](int r) {
            if (!g.active[r]) return;
            int pr = g.perm[r];
            c64 fac = t_inv[r] * g.sign[r];
            const c64* src = Z_out.data() + static_cast<size_t>(pr) * q_rhs;
            c64* dst = X_out.data() + static_cast<size_t>(r) * q_rhs;
            for (int c = 0; c < q_rhs; ++c) dst[c] = fac * src[c];
        }, 256);
        if (g.has_inactive) {
            std::vector<c64> TX(sz, c64(0.0, 0.0)), gt(sz);
            for (int r = 0; r < N; ++r) {
                if (g.active[r]) {
                    size_t off = static_cast<size_t>(r) * q_rhs;
                    for (int c = 0; c < q_rhs; ++c) TX[off + c] = t_diag[r] * X_out[off + c];
                }
            }
            apply_g0_f64(rtr_plan, fmm_plan, TX.data(), gt.data(), q_rhs, true);
            for (int r = 0; r < N; ++r) {
                if (!g.active[r]) {
                    size_t off = static_cast<size_t>(r) * q_rhs;
                    for (int c = 0; c < q_rhs; ++c) X_out[off + c] = B[off + c] + gt[off + c];
                }
            }
        }
    }

    // Strict true-residual verification against unscaled (I - T G^0) X = B
    std::vector<c64> true_R(sz), tmp1, tmp2;
    eval_residual_f64(rtr_plan, fmm_plan, t_diag, N, q_rhs, adjoint_transpose,
                      B, X_out.data(), true_R.data(), tmp1, tmp2);
    double b_nrm = frob_norm_f64(B, sz);
    double rel_res = (b_nrm > 0.0) ? (frob_norm_f64(true_R.data(), sz) / b_nrm) : 0.0;

    // Graceful rescue: if Block_PCOCR hit breakdown or failed tolerance, fall back to COCG
    if (any_failed || !std::isfinite(rel_res) || rel_res > std::max(1e-2, cfg.tol * 1e3)) {
        SolverOutput rescue = solve_cocg_cpu(
            cluster, rtr_plan, fmm_plan, tmat, energy_idx, B, q_rhs, cfg, adjoint_transpose, X_init);
        rescue.timings.method_used = mname + "_COCG_Rescue";
        rescue.timings.fallback_reason = any_failed ? "pcocr_block_breakdown" : "pcocr_residual_rescue";
        return rescue;
    }

    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = N;
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B, B + sz);
    out.C_total = std::move(X_out);
    out.certificate = make_cert(cluster, lay, tmat, energy_idx, rtr_plan, fmm_plan, rel_res);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    out.timings.iterations = total_iters;
    out.timings.final_rel_residual = rel_res;
    out.timings.preconditioner_ms = precond_ms;
    out.timings.solve_ms = std::max(0.0, ms - precond_ms);
    out.timings.total_ms = ms;
    out.timings.host_rss_mib = std::max(peak_host_rss_mib(), current_host_rss_mib());
    out.timings.method_used = mname;
    out.timings.device_used = "CPU";
    out.timings.precision_used = "FP64";
    out.timings.formulation_used = adjoint_transpose ? "Reciprocity" : "Forward";
    out.timings.propagator_used = prop_name(rtr_plan, fmm_plan);
    out.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
    return out;
}

// ============================================================================
// Public: Surface Point-Group Symmetry Detector (C_6v, C_4v, C_3v, C_2v, C_s)
// ============================================================================

PointGroupInfo detect_surface_point_group(const ClusterSpec& cluster,
                                          int emitter_atom_idx,
                                          double tol_A) {
    PointGroupInfo info;
    const int n_atoms = cluster.n_atoms();
    if (n_atoms <= 0) return info;
    const int em = std::clamp(emitter_atom_idx, 0, n_atoms - 1);
    const double cx = cluster.atoms[em].x;
    const double cy = cluster.atoms[em].y;
    const double tol2 = tol_A * tol_A;
    constexpr double kPi = 3.14159265358979323846;

    auto find_mapped = [&](int a, double ang, bool mirror_y, int& mapped_out) -> bool {
        double dx = cluster.atoms[a].x - cx;
        double dy = cluster.atoms[a].y - cy;
        double dz = cluster.atoms[a].z;
        if (mirror_y) dy = -dy;
        double c = std::cos(ang), s = std::sin(ang);
        double tx = cx + c * dx - s * dy;
        double ty = cy + s * dx + c * dy;
        int za = cluster.atoms[a].z_atomic;
        int la = cluster.atom_lmax(a);
        for (int b = 0; b < n_atoms; ++b) {
            if (cluster.atoms[b].z_atomic != za || cluster.atom_lmax(b) != la) continue;
            double ex = cluster.atoms[b].x - tx;
            double ey = cluster.atoms[b].y - ty;
            double ez = cluster.atoms[b].z - dz;
            if (ex * ex + ey * ey + ez * ez <= tol2) {
                mapped_out = b;
                return true;
            }
        }
        return false;
    };

    auto try_group = [&](int n_fold, bool mirror, const char* name) -> bool {
        const int order = mirror ? (2 * n_fold) : n_fold;
        std::vector<int> perm(static_cast<size_t>(order) * n_atoms, -1);
        std::vector<double> angs(order, 0.0);
        std::vector<uint8_t> mirs(order, 0);
        int op = 0;
        for (int k = 0; k < n_fold; ++k) {
            double ang = (2.0 * kPi * k) / static_cast<double>(n_fold);
            angs[op] = ang;
            mirs[op] = 0;
            for (int a = 0; a < n_atoms; ++a) {
                int m = -1;
                if (!find_mapped(a, ang, false, m)) return false;
                perm[static_cast<size_t>(op) * n_atoms + a] = m;
            }
            ++op;
        }
        if (mirror) {
            // Try base mirror plane angle 0 (y->-y) or rotated by pi/(2*n_fold)
            bool found_m = false;
            for (double phi0 : {0.0, kPi / 2.0, kPi / (2.0 * n_fold)}) {
                bool ok_all = true;
                for (int k = 0; k < n_fold && ok_all; ++k) {
                    double ang = 2.0 * phi0 + (2.0 * kPi * k) / static_cast<double>(n_fold);
                    angs[n_fold + k] = ang;
                    mirs[n_fold + k] = 1;
                    for (int a = 0; a < n_atoms; ++a) {
                        int m = -1;
                        if (!find_mapped(a, ang, true, m)) {
                            ok_all = false;
                            break;
                        }
                        perm[static_cast<size_t>(n_fold + k) * n_atoms + a] = m;
                    }
                }
                if (ok_all) {
                    found_m = true;
                    break;
                }
            }
            if (!found_m) return false;
        }
        info.name = name;
        info.order = order;
        info.n_fold = n_fold;
        info.has_mirror = mirror;
        info.perm = std::move(perm);
        info.op_angle_rad = std::move(angs);
        info.op_is_mirror = std::move(mirs);
        return true;
    };

    if (!try_group(6, true, "C6v") &&
        !try_group(4, true, "C4v") &&
        !try_group(3, true, "C3v") &&
        !try_group(2, true, "C2v") &&
        !try_group(1, true, "Cs") &&
        !try_group(6, false, "C6") &&
        !try_group(4, false, "C4") &&
        !try_group(3, false, "C3") &&
        !try_group(2, false, "C2")) {
        try_group(1, false, "C1");
    }

    // Build orbit decomposition (N -> N_orbits ~ N / |G|)
    info.atom_to_orbit.assign(n_atoms, -1);
    info.orbit_rep.clear();
    info.orbit_mult.clear();
    for (int a = 0; a < n_atoms; ++a) {
        if (info.atom_to_orbit[a] >= 0) continue;
        int oid = static_cast<int>(info.orbit_rep.size());
        info.orbit_rep.push_back(a);
        int mult = 0;
        for (int op = 0; op < info.order; ++op) {
            int b = info.perm[static_cast<size_t>(op) * n_atoms + a];
            if (info.atom_to_orbit[b] < 0) {
                info.atom_to_orbit[b] = oid;
                ++mult;
            }
        }
        info.orbit_mult.push_back(mult);
    }
    info.n_orbits = static_cast<int>(info.orbit_rep.size());
    return info;
}

// ============================================================================
// Public: Layer-6 Live Reciprocity Symmetry Self-Audit Probe (~1e-15 FP64)
// ============================================================================

double probe_reciprocity_symmetry(const ClusterSpec& cluster,
                                  const RTRPlan* rtr_plan,
                                  const FmmPlan* fmm_plan,
                                  const TMatrixTable& tmat,
                                  int energy_idx,
                                  bool thermal,
                                  double ramsauer_t_cutoff) {
    AtomLayout lay = resolve_layout(cluster, rtr_plan, fmm_plan);
    const int N = lay.n_dim;
    if (N <= 0) return 0.0;
    std::vector<c64> t_diag = build_t_diag_local(cluster, lay, tmat, energy_idx, thermal);
    SymGauge g = build_sym_gauge(lay, t_diag, std::max(0.0, ramsauer_t_cutoff));

    // Deterministic splitmix64 PRNG for zero-overhead reproducible complex vectors u, v
    uint64_t seed = 0x123456789ABCDEF0ULL;
    auto next_u = [&]() -> double {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        return (static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    };

    std::vector<c64> u(N), v(N), gv(N), gu(N);
    for (int i = 0; i < N; ++i) {
        u[i] = c64(next_u(), next_u());
        v[i] = c64(next_u(), next_u());
    }
    apply_g0_f64(rtr_plan, fmm_plan, v.data(), gv.data(), 1, false);
    apply_g0_f64(rtr_plan, fmm_plan, u.data(), gu.data(), 1, false);

    c64 uAv(0.0, 0.0), vAu(0.0, 0.0);
    for (int r = 0; r < N; ++r) {
        int pr = g.perm[r];
        double sgn = g.sign[r];
        c64 Av = g.active[pr] ? (sgn * (v[pr] / t_diag[pr] - gv[pr])) : (sgn * v[pr]);
        c64 Au = g.active[pr] ? (sgn * (u[pr] / t_diag[pr] - gu[pr])) : (sgn * u[pr]);
        uAv += u[r] * Av;
        vAu += v[r] * Au;
    }
    return std::abs(uAv - vAu) / (std::abs(uAv) + 1e-30);
}

} // namespace korringa
