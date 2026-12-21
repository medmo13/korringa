#pragma once

/**
 * @file solver.hpp
 * @brief Multi-gear multiple-scattering linear solvers for both Forward
 *        (I - T G^0) C = C^0 and Reciprocity (I - (G^0)^T T) W = P formulations,
 *        supporting variable-block adaptive DOFs, mixed-precision FGMRES+CGS2,
 *        regime preconditioners (P3_ord2 & P2_core), Dense LU (CPU/GPU/FP16),
 *        Optical-Theorem CBS, FMM matrix-free dispatch, and ErrorCertificate.
 *
 * Algebraic Equivalence:
 *   Forward:     (I - T G^0) C = C^0,       psi(k_d) = p_d^T C
 *   Reciprocity: (I - (G^0)^T T) W = P,     psi(k_d) = (C^0)^T W
 *
 * References:
 *   - Y. Saad, SIAM J. Sci. Comput. 14, 461 (1993) [Flexible GMRES]
 *   - L. Giraud, J. Langou, and M. Rozloznik, Comput. Math. Appl. 50, 1069 (2005) [CGS2]
 *   - G. Osnabrugge, S. Leedumrongwatthanakun, and I. M. Vellekoop, J. Comput. Phys.
 *     322, 113 (2016) [Optical-Theorem Convergent Born Series]
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976); J. J. Barton & D. A. Shirley, PRB 32, 1892 (1985)
 */

#include "korringa/cuda_backend.hpp"
#include "korringa/fmm.hpp"
#include "korringa/math_special.hpp"
#include "korringa/post.hpp"
#include "korringa/potential.hpp"
#include "korringa/propagator.hpp"
#include "korringa/threading_blas.hpp"
#include "korringa/types.hpp"

#include <vector>

namespace korringa {

struct SolverConfig {
    Formulation formulation     = Formulation::Auto;
    SolverMethod method         = SolverMethod::Auto;
    DeviceMode device           = DeviceMode::Auto;
    PrecisionMode precision     = PrecisionMode::MixedFP32_FP64;
    bool thermal_tmatrix        = true;

    // Krylov / stationary solver tolerances
    double tol                  = 1e-4;
    int gmres_restart           = 6;
    int max_iters               = 200;

    // Dense LU & iterative refinement
    int max_refinement_steps    = 5;
    double refinement_tol       = 1e-12;
    bool fp16_refine            = true;

    // Regime preconditioners
    int p2_core_atoms           = 8;  // Exact coupled core block around emitter (8..12)
    int p3_order                = 2;  // Local Neumann polynomial degree

    // Optical-Theorem CBS stationary parameters
    double cbs_alpha_re         = 0.0;
    double cbs_alpha_im         = 0.0;
    double cbs_t_cutoff         = 1e-6;

    // Auto-dispatcher thresholds
    int auto_dense_lu_max_n     = 2500;
    double auto_rho_crossover   = 0.85;

    // Energy-scan warm-start & direct wave tracking
    bool warm_start             = true;
    bool compute_I0_direct      = true;
    bool compute_dwr_bound      = false; // Opt-in DWR adjoint solve A^H z = d for ErrorCertificate

    // Extended direct, complex-symmetric, Krylov, p-multigrid, sweep, series & DAG controls
    bool use_diagonal_balancing = true;  // Symmetrized scaling S_b = Lambda S Lambda for LU/LDL/COCG
    bool use_r0_start           = false; // Optimal 1-param x0 + alpha*r0 initial guess
    bool adaptive_tol           = false; // Two-stage observable-based adaptive Krylov stopping
    double warm_start_max_dE_eV = 5.0;   // Max |dE| (eV) for plain-previous energy warm start
    int pmg_l_coarse            = 3;     // Coarse angular momentum cutoff for p-Multigrid / DSA
    double pmg_t_thresh         = 0.15;  // Resonant |t_l| threshold retained in coarse DSA space
    int sweep_group_size        = 0;     // 0 => auto min(32, max(8, (N + 2) / 3))
    int sweep_max_order         = 8;     // Max outward domain-block sweep passes
    double sweep_omega          = 1.0;   // Relaxation factor for outward GS/SSOR sweep
    int omega_arnoldi_m         = 10;    // Arnoldi subspace dim for Ritz-hull omega_opt search
    int dag_ordering            = 1;     // 0=Radial, 1=ZPlane, 2=Cone45, 3=RadialShell
    bool dag_symmetric_sgs      = true;  // Symmetric Gauss-Seidel vs forward-only DAG sweep
    int dag_max_sweeps          = 12;    // Max 3D DAG Edge-DP splitting sweeps

    // v0.1.6 symmetry, CBS rescue, and multi-atom-block COCG controls
    bool enable_reflection_symmetry = false; // Direct-gather 2D (+/-1, +/-1) reflection-sector reduction
    bool cbs_use_osnabrugge_shift   = true;  // Enables Osnabrugge / g1opt complex shift rescue in solve_cbs_core
    int cocg_block_atoms            = 1;     // 1 = single-atom analytic split; >1 = multi-atom-block preconditioned COCG

    // v0.4.1 -> v0.5.0 Block PCOCR, StarRoot LDL^T, Ramsauer-Townsend, and Ritz recycling controls
    int pcocr_block_size            = 2;     // 2 for (+m,-m) pair2, 4 for pair4, 1 for unblocked
    int pcocr_recycle_k             = 0;     // Harmonic Ritz vectors recycled across energy scans (0=off, 4..8 typical)
    int star_root_atoms             = 13;    // Emitter + 1st coordination shell dense root super-node for StarRootTree
    double ramsauer_t_cutoff        = 1e-12; // Threshold below which |t_l| is decoupled exactly as x_k = b_k
};

struct SolverOutput {
    int n_atoms = 0;
    int n_dim = 0;
    int q_rhs = 0;
    Formulation formulation_used = Formulation::Forward;

    // Forward mode: C_total [n_dim x q_rhs], C_direct [n_dim x q_rhs] (row-major)
    // Reciprocity mode: W_reciprocity [n_dim x M_det] (stored in C_total)
    std::vector<c64> C_total;
    std::vector<c64> C_direct;

    ErrorCertificate certificate;
    StageTimings timings;
};

// ============================================================================
// RHS Builders, Spectral Radius Estimator & Solvers (src/core/solver.cpp)
// ============================================================================

/// Builds canonical dipole source C^0 [n_dim x q_rhs] for a single localized emitter
/// using variable-block atom_offset / atom_lmax from RTRPlan.
void build_canonical_rhs(const ClusterSpec& cluster,
                         int emitter_atom_idx,
                         int l_core,
                         const std::vector<int>& atom_lmax,
                         const std::vector<int>& atom_offset,
                         const TMatrixTable& tmat,
                         int energy_idx,
                         std::vector<c64>& C0_out,
                         int& q_rhs_out);

/// Builds coherent multi-center LCAO/Wannier source C^0 [n_dim x q_rhs] across all
/// OrbitalTerms in init_state (for Cohen-Fano molecular orbital interference).
void build_initial_state_rhs(const ClusterSpec& cluster,
                             const InitialStateSpec& init_state,
                             const std::vector<int>& atom_lmax,
                             const std::vector<int>& atom_offset,
                             const TMatrixTable& tmat,
                             int energy_idx,
                             std::vector<c64>& C0_out,
                             int& q_rhs_out);

/// 3-step power iteration estimating rho_hat(T * G^0) on variable-block DOFs.
double estimate_spectral_radius(const RTRPlan& plan,
                                const TMatrixTable& tmat,
                                int energy_idx,
                                bool thermal = true,
                                int n_power_steps = 3,
                                const FmmPlan* fmm_plan = nullptr);

/// Solves forward system (I - T G^0) C = C^0 (variable-block sizes from plan.atom_offset).
SolverOutput solve_ms_forward(const ClusterSpec& cluster,
                              const InitialStateSpec& init_state,
                              int emitter_atom_idx,
                              const TMatrixTable& tmat,
                              int energy_idx,
                              const RTRPlan& plan,
                              const SolverConfig& cfg,
                              const FmmPlan* fmm_plan = nullptr,
                              const std::vector<c64>* warm_guess = nullptr);

/// Solves reciprocity system (I - (G^0)^T T) W = P for arbitrary [n_dim x M_det] RHS P.
SolverOutput solve_ms_reciprocity(const ClusterSpec& cluster,
                                  const TMatrixTable& tmat,
                                  int energy_idx,
                                  const RTRPlan& plan,
                                  const SolverConfig& cfg,
                                  const c64* P_rhs,
                                  int m_det,
                                  const FmmPlan* fmm_plan = nullptr,
                                  const std::vector<c64>* warm_guess = nullptr);

/// End-to-end batched multi-energy PED scan supporting Auto/Forward/Reciprocity,
/// DFT potential import, smooth surface barriers, adaptive l_max, Shell-GEMM,
/// FMM, and optional CUDA GPU acceleration, returning certified PostResult per energy.
std::vector<PostResult> run_ped_scan(const ClusterSpec& cluster,
                                     const InitialStateSpec& init_state,
                                     const PotentialConfig& pot_cfg,
                                     const PropagatorConfig& prop_cfg,
                                     const FmmConfig& fmm_cfg,
                                     const SolverConfig& solv_cfg,
                                     const PostConfig& post_cfg,
                                     const DetectorGrid& grid,
                                     const std::vector<double>& energies_ext_eV,
                                     const PhaseShiftTable* external_phases = nullptr,
                                     const DftGridData* dft_grid = nullptr);

} // namespace korringa
