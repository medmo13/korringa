#pragma once

/**
 * @file solvers_ext.hpp
 * @brief Extended multiple-scattering linear solvers for korringa:
 *          - Complex-symmetric atom-block pivoted LDL^T with S_b balancing & FP64 IR
 *          - Atom-block split Conjugate Orthogonal CG (COCG)
 *          - Prim MST Spanning-Tree preconditioned BiCGSTAB & FGMRES
 *          - Resonance-aware Coarse-l_max DSA / p-Multigrid FGMRES
 *          - Outward geometry-grouped domain-block GS/SSOR sweep & FGMRES_Sweep
 *          - Arnoldi Ritz-hull omega_opt renormalized series
 *          - 3D DAG nilpotent Edge-DP splitting
 *          - Vector Minimal Polynomial / Reduced Rank Extrapolation (MPE / RRE)
 *          - T-matrix reciprocity check helper
 *
 * Conventions:
 *   - All linear-system solvers solve either:
 *       adjoint_transpose == false: (I - T G^0) X = B        (Forward formulation)
 *       adjoint_transpose == true:  (I - (G^0)^T T) X = B    (Reciprocity / Adjoint)
 *   - B and optional X_init are row-major [n_dim x q_rhs], where n_dim is obtained
 *     from rtr_plan->n_dim (when non-null), else fmm_plan->n_dim, else
 *     cluster.total_unknowns().
 *   - Zero CUDA headers are included here.
 */

#include "korringa/fmm.hpp"
#include "korringa/potential.hpp"
#include "korringa/propagator.hpp"
#include "korringa/solver.hpp"
#include "korringa/types.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace korringa {

// ============================================================================
// Reciprocity / Complex-Symmetry Eligibility Helper
// ============================================================================

/**
 * @brief Returns true iff the single-site T-matrix at energy_idx satisfies
 *        scalar diagonal reciprocity (P_tilde T = T P_tilde), required for the
 *        exact complex-symmetric factorization S = A P_tilde C = S^T.
 *
 * Currently TMatrixTable stores m-independent isotropic diagonal elements t_l
 * (non-magnetic). This helper validates table bounds and finiteness of all
 * entries at energy_idx, and provides a single gate for future magnetic or
 * m-dependent off-diagonal T-matrix extensions.
 */
inline bool tmatrix_is_reciprocal(const TMatrixTable& tmat,
                                  int energy_idx,
                                  bool thermal = true) noexcept {
    if (tmat.n_types <= 0 || tmat.l_max < 0) return false;
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) return false;
    const auto& vec = thermal ? tmat.t_thermal : tmat.t_bare;
    const size_t stride = static_cast<size_t>(tmat.stride_l());
    const size_t count = static_cast<size_t>(tmat.n_types) * stride;
    const size_t base = static_cast<size_t>(energy_idx) * count;
    if (base + count > vec.size()) return false;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(vec[base + i].real()) || !std::isfinite(vec[base + i].imag())) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Complex-Symmetric Direct & Short-Recurrence Solvers (src/core/solvers_sym.cpp)
// ============================================================================

/// Atom-block pivoted complex-symmetric LDL^T on S = A P_tilde C (optional
/// diagonal balancing S_b = Lambda S Lambda) with FP64 iterative refinement.
SolverOutput solve_sym_ldl_cpu(const ClusterSpec& cluster,
                               const RTRPlan* rtr_plan,
                               const FmmPlan* fmm_plan,
                               const TMatrixTable& tmat,
                               int energy_idx,
                               const c64* B,
                               int q_rhs,
                               const SolverConfig& cfg,
                               bool adjoint_transpose,
                               const c64* X_init = nullptr);

/// Atom-block split Conjugate Orthogonal Conjugate Gradient (COCG) on
/// balanced complex-symmetric S_b (1 matvec/iter, short recurrence).
SolverOutput solve_cocg_cpu(const ClusterSpec& cluster,
                            const RTRPlan* rtr_plan,
                            const FmmPlan* fmm_plan,
                            const TMatrixTable& tmat,
                            int energy_idx,
                            const c64* B,
                            int q_rhs,
                            const SolverConfig& cfg,
                            bool adjoint_transpose,
                            const c64* X_init = nullptr);

/// P_tilde-native complex-symmetric Block Preconditioned COCR (pair2/pair4,
/// O(1) memory, zero restarts) with optional StarRoot(Shell-1) symmetric LDL^T
/// spanning-tree preconditioner, Ramsauer-Townsend decoupling, active-channel
/// pruning, and energy-scan Ritz-subspace recycling.
/// Works identically with both RTRPlan and FmmPlan.
/// Optional `recycle_basis` stores/reuses A_nat-orthonormal columns across energies.
SolverOutput solve_block_pcocr_cpu(const ClusterSpec& cluster,
                                   const RTRPlan* rtr_plan,
                                   const FmmPlan* fmm_plan,
                                   const TMatrixTable& tmat,
                                   int energy_idx,
                                   const c64* B,
                                   int q_rhs,
                                   const SolverConfig& cfg,
                                   bool adjoint_transpose,
                                   bool use_star_tree = false,
                                   const c64* X_init = nullptr,
                                   std::vector<c64>* recycle_basis = nullptr,
                                   int* recycle_n_cols = nullptr);

/// Direct-gather 2D (+/-1, +/-1) reflection-sector solver (no full N x N materialization).
/// Returns true and populates `out` (method_used = "Reflection2D") when exact x->-x
/// and y->-y mirror symmetry holds on atom positions, atom_lmax, and t_diag;
/// returns false cleanly with fallback_reason = "no_2d_reflection_symmetry" otherwise.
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
                                  std::string* fallback_reason_out = nullptr);

// ============================================================================
// Extended Krylov & Preconditioner Solvers (src/core/solvers_krylov_ext.cpp)
// ============================================================================

/// Fallback-free Prim MST Spanning-Tree preconditioned BiCGSTAB.
SolverOutput solve_bicgstab_tree_cpu(const ClusterSpec& cluster,
                                     const RTRPlan* rtr_plan,
                                     const FmmPlan* fmm_plan,
                                     const TMatrixTable& tmat,
                                     int energy_idx,
                                     const c64* B,
                                     int q_rhs,
                                     const SolverConfig& cfg,
                                     bool adjoint_transpose,
                                     const c64* X_init = nullptr);

/// Prim MST Spanning-Tree preconditioned restarted FGMRES.
SolverOutput solve_fgmres_tree_cpu(const ClusterSpec& cluster,
                                   const RTRPlan* rtr_plan,
                                   const FmmPlan* fmm_plan,
                                   const TMatrixTable& tmat,
                                   int energy_idx,
                                   const c64* B,
                                   int q_rhs,
                                   const SolverConfig& cfg,
                                   bool adjoint_transpose,
                                   const c64* X_init = nullptr);

/// Resonance-aware Coarse-l_max DSA / p-Multigrid preconditioned FGMRES.
SolverOutput solve_fgmres_pmultigrid_cpu(const ClusterSpec& cluster,
                                         const RTRPlan* rtr_plan,
                                         const FmmPlan* fmm_plan,
                                         const TMatrixTable& tmat,
                                         int energy_idx,
                                         const c64* B,
                                         int q_rhs,
                                         const SolverConfig& cfg,
                                         bool adjoint_transpose,
                                         const c64* X_init = nullptr);

// ============================================================================
// Outward Domain Sweep, Renormalized Series, 3D DAG Edge-DP & MPE/RRE
// (src/core/solvers_series_ext.cpp)
// ============================================================================

/// Outward geometry-grouped domain-block GS/SSOR stationary sweep.
SolverOutput solve_outward_sweep_cpu(const ClusterSpec& cluster,
                                     const RTRPlan* rtr_plan,
                                     const FmmPlan* fmm_plan,
                                     const TMatrixTable& tmat,
                                     int energy_idx,
                                     const c64* B,
                                     int q_rhs,
                                     const SolverConfig& cfg,
                                     bool adjoint_transpose,
                                     const c64* X_init = nullptr);

/// Outward domain-block sweep preconditioned restarted FGMRES.
SolverOutput solve_fgmres_sweep_cpu(const ClusterSpec& cluster,
                                    const RTRPlan* rtr_plan,
                                    const FmmPlan* fmm_plan,
                                    const TMatrixTable& tmat,
                                    int energy_idx,
                                    const c64* B,
                                    int q_rhs,
                                    const SolverConfig& cfg,
                                    bool adjoint_transpose,
                                    const c64* X_init = nullptr);

/// Arnoldi Ritz-hull optimal relaxation (omega_opt) renormalized Born series.
SolverOutput solve_renorm_omega_cpu(const ClusterSpec& cluster,
                                    const RTRPlan* rtr_plan,
                                    const FmmPlan* fmm_plan,
                                    const TMatrixTable& tmat,
                                    int energy_idx,
                                    const c64* B,
                                    int q_rhs,
                                    const SolverConfig& cfg,
                                    bool adjoint_transpose,
                                    const c64* X_init = nullptr);

/// Estimates spectral radius rho(G(omega)) = max_j |(1 - omega) + omega * lambda_j|
/// from the complex-symmetric generalized pencil (G_t(omega), M) where M = P_tilde * T,
/// K_t = K * M, and G_t(omega) = (1 - omega) * M + omega * K_t.
double estimate_pencil_spectral_radius(const ClusterSpec& cluster,
                                       const RTRPlan* rtr_plan,
                                       const FmmPlan* fmm_plan,
                                       const TMatrixTable& tmat,
                                       int energy_idx,
                                       c64 omega = c64(1.0, 0.0),
                                       bool thermal = true,
                                       int arnoldi_m = 20);

/// 3D DAG nilpotent Rehr-Albers Edge-DP splitting (forward-GS or SGS).
/// Matches run_edgedp()'s 7-argument signature, with an optional SolverConfig*
/// supplying dag_ordering, dag_symmetric_sgs, and dag_max_sweeps.
EdgeDPResult solve_edgedp_dag_cpu(const ClusterSpec& cluster,
                                  const InitialStateSpec& init_state,
                                  const TMatrixTable& tmat,
                                  int energy_idx,
                                  const DetectorGrid& grid,
                                  const PropagatorConfig& prop_cfg,
                                  const PostConfig& post_cfg,
                                  const SolverConfig* solv_cfg = nullptr);

/**
 * @brief Shared-denominator vector extrapolation (MPE or RRE) on a sequence of
 *        complex partial-sum vectors S_0, S_1, ..., S_{n_terms-1}.
 *
 * @param seq      Row-major array [n_terms * vec_len] of partial sums
 *                 (S_k = sum_{j=0}^k f^{(j)}, NOT raw order increments).
 * @param n_terms  Number of partial sums available (if < 3, copies S_{n_terms-1}).
 * @param vec_len  Number of complex entries per vector.
 * @param mode     2 = vector Minimal Polynomial Extrapolation (MPE),
 *                 3 = vector Reduced Rank Extrapolation (RRE).
 *                 Other values fall back to copying S_{n_terms-1}.
 * @param out      Output extrapolated vector of length vec_len (resized as needed).
 * @param cond_est Optional output for the estimated least-squares condition number.
 * @return true if extrapolation succeeded with finite entries; false on fallback.
 */
bool extrapolate_vector_mpe_rre(const c64* seq,
                                int n_terms,
                                int vec_len,
                                int mode,
                                std::vector<c64>& out,
                                double* cond_est = nullptr);

/// Prim MST Spanning-Tree + 4-node Chebyshev-damped iteration + Vector RRE(12)
/// (with FGMRES_Tree polish if pathological high-rho cycles stall).
SolverOutput solve_tree_cheb4_rre_cpu(const ClusterSpec& cluster,
                                      const RTRPlan* rtr_plan,
                                      const FmmPlan* fmm_plan,
                                      const TMatrixTable& tmat,
                                      int energy_idx,
                                      const c64* B,
                                      int q_rhs,
                                      const SolverConfig& cfg,
                                      bool adjoint_transpose,
                                      const c64* X_init = nullptr);

/// Surface point-group symmetry descriptor detected around an emitter atom.
/// Supports C_6v (12), C_4v (8), C_3v (6), C_2v (4), C_s (2), and C_1 (1).
struct PointGroupInfo {
    std::string name = "C1";
    int order = 1;           ///< |G| = 1, 2, 4, 6, 8, or 12
    int n_fold = 1;          ///< Rotational order n in C_nv (1 for C_s / C_1)
    bool has_mirror = false; ///< True iff at least one vertical mirror sigma_v exists
    int n_orbits = 0;        ///< Number of symmetry-inequivalent atom orbits
    std::vector<int> atom_to_orbit;  ///< [n_atoms] orbit index
    std::vector<int> orbit_rep;      ///< [n_orbits] representative atom index
    std::vector<int> orbit_mult;     ///< [n_orbits] multiplicity (1..|G|)
    /// Exact permutation table: perm[op * n_atoms + a] = g_op(a)
    std::vector<int> perm;
    /// Rotation angle alpha_op (radians) and mirror flag for each group element op in [0..order-1]
    std::vector<double> op_angle_rad;
    std::vector<uint8_t> op_is_mirror;
};

/// Detects exact surface point-group symmetry G in {C_6v, C_4v, C_3v, C_2v, C_s, C_1}
/// centered at (x_em, y_em) of emitter_atom_idx, checking atomic species (Z), positions
/// within `tol_A`, and per-atom l_max compatibility.
/// References: Tinkham, Group Theory and Quantum Mechanics (1964);
///             Pendry, Low Energy Electron Diffraction (1974).
PointGroupInfo detect_surface_point_group(const ClusterSpec& cluster,
                                          int emitter_atom_idx = 0,
                                          double tol_A = 1e-4);

/// Live Layer-6 reciprocity self-audit probe: computes
///   rel_asym = |u^T A_nat v - v^T A_nat u| / (|u^T A_nat v| + 1e-30)
/// for random deterministic vectors u, v on A_nat = P_tilde T^{-1} - P_tilde G^0.
/// Exact theory guarantees rel_asym ~ 1e-15 in FP64.
double probe_reciprocity_symmetry(const ClusterSpec& cluster,
                                  const RTRPlan* rtr_plan,
                                  const FmmPlan* fmm_plan,
                                  const TMatrixTable& tmat,
                                  int energy_idx,
                                  bool thermal = true,
                                  double ramsauer_t_cutoff = 1e-12);

} // namespace korringa
