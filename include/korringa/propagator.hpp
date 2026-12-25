#pragma once

/**
 * @file propagator.hpp
 * @brief Exact variable-block Rotate-Translate-Rotate (RTR) propagator, Crystal
 *        Bond-Shell GEMM (Shell-GEMM), exact algebraic transpose (G^0)^T for
 *        Helmholtz Reciprocity, and Rehr-Albers Directed Edge-State DP + Wynn-epsilon.
 *
 * Conventions:
 *   - For pair (a <- b) with displacement R_{ab} = R_a - R_b = (r, beta, alpha):
 *       (G^0)_{ab} = e^{-i m alpha} * d^l(beta) * G^0_{ax}(r) * d^{l'}(beta)^T * e^{+i m' alpha}
 *     On +z axis (R_{10} = R * z_hat): (G^0_{ax})_{l0, 00} = (-1)^l * sqrt(2l+1) * h_l^{(1)}(k_tilde R).
 *   - Algebraic transpose (NOT conjugate transpose!) for Reciprocity:
 *       ((G^0)_{ab})^T = e^{+i m' alpha} * d^{l'}(beta) * G^0_{ax}(r)^T * d^l(beta)^T * e^{-i m alpha}
 *     where (G^0_{ax}(r)^T)^m_{l', l} = (-1)^{l - l'} * (G^0_{ax}(r))^m_{l', l}.
 *   - Variable-block DOFs: atom a owns n_channels(atom_lmax[a]) rows starting at atom_offset[a],
 *     total dimension n_dim = atom_offset[n_atoms].
 *
 * References:
 *   - J. Korringa, Physica 13, 392 (1947); W. Kohn & N. Rostoker, PR 94, 1111 (1954)
 *   - M. Danos and L. C. Maximon, J. Math. Phys. 6, 766 (1965)
 *   - J. J. Rehr and R. C. Albers, Phys. Rev. B 41, 8139 (1990) [separable propagator]
 *   - P. Wynn, Math. Tables Aids Comput. 10, 91 (1956) [scalar epsilon-algorithm]
 */

#include "korringa/math_special.hpp"
#include "korringa/post.hpp"
#include "korringa/potential.hpp"
#include "korringa/threading_blas.hpp"
#include "korringa/types.hpp"

#include <array>
#include <memory>
#include <vector>

namespace korringa {

// ============================================================================
// Axial G_ax Compact Triangular-Square Indexing (m >= 0 only, A^{-m} = A^m)
// ============================================================================
constexpr int gax_size_per_r(int l_max) noexcept {
    int n = l_max + 1;
    return n * (n + 1) * (2 * n + 1) / 6;
}

constexpr int gax_m_offset(int l_max, int m) noexcept {
    int rem = l_max - m + 1;
    return gax_size_per_r(l_max) - rem * (rem + 1) * (2 * rem + 1) / 6;
}

// ============================================================================
// Propagator Configuration & Crystal Bond-Shell Structures
// ============================================================================
struct PropagatorConfig {
    PropagatorMode mode          = PropagatorMode::Auto;
    PrecisionMode precision      = PrecisionMode::MixedFP32_FP64;
    DeviceMode device            = DeviceMode::Auto;

    // K3 Deduplication of (r_ab, cos theta_ab)
    bool enable_k3_dedup         = true;
    double dedup_tol             = 1e-8;

    // K5 IMFP Attenuation Pruning & Born l_eff(r) truncation
    bool enable_k5_prune         = false;
    double prune_tau             = 5e-3;
    bool enable_k5_ltrunc        = false;
    double born_ltrunc_tol       = 1e-2;

    // Optional smooth C^2 distance taper
    bool use_c2_taper            = false;
    double taper_rc_A            = 0.0;
    double taper_width_A         = 1.0;

    // Beni & Platzman (1976) correlated Debye-Waller edge damping:
    // G_ab <- G_ab * exp(-0.5 * cdw_damping_scale * k_r^2 * sigma^2_CDW(R_ab, T))
    bool enable_cdw_edges        = false;
    double cdw_damping_scale     = 1.0;
    bool cdw_include_zpm         = true;
    double cdw_temperature_K     = -1.0;   // < 0 uses cluster.temperature_K

    // Near-neighbor graph threshold for P3_ord2 preconditioner: r_ab <= factor * r_nn
    double near_neighbor_cutoff_factor = 1.15;

    // Crystal Bond-Shell GEMM parameters (Shell-GEMM)
    double shell_gemm_tol_A      = 1e-5; // Displacement vector quantization tolerance (A)
    int shell_min_batch          = 4;    // Min edges sharing displacement to trigger BLAS3 GEMM
    double lattice_spacing_A     = 0.0;  // > 0 activates integer-lattice offset deduplication (A)
    double shell_gemm_max_mb     = 256.0; // B_vram/RAM cap (MB) for G_bare(+-R); excess auto-routes to L2 RTR

    // Rehr-Albers Directed Edge-State DP parameters
    int ra_nu                    = 3;    // Truncation order nu in [0..6], N_lambda <= 28
    int max_scattering_order     = 8;
    bool edgedp_wynn_pade        = false;
    double edgedp_max_gb         = 1.5;
    bool edgedp_ss_bootstrap     = true;

    // 1st-order SU(2) Taylor displacement clustering for disordered/thermal clusters
    bool enable_su2_taylor_cluster = false;
    double su2_taylor_tol          = 0.01;

    // Edge-DP sequence extrapolation mode: 0=auto/none, 1=scalar_wynn, 2=vector_mpe, 3=vector_rre
    int edgedp_extrap_mode         = 0;
};

/// Group of crystal edges (a <- b) sharing an identical displacement vector
/// (dx, dy, dz) = R_a - R_b within shell_gemm_tol_A. Enables stacked BLAS3
/// matrix-matrix propagation across all M_s pairs in the shell at once.
struct BondShell {
    double dx = 0.0;
    double dy = 0.0;
    double dz = 0.0;
    double r_ab = 0.0;
    double cos_theta = 0.0;
    double phi = 0.0;
    int r_id = 0;
    int theta_id = 0;
    int l_eff = 0;
    int max_la = 0;
    int max_lb = 0;
    float taper_weight = 1.0f;

    std::vector<int> target_atoms; // [M_s] receiving atom a
    std::vector<int> source_atoms; // [M_s] emitting atom b

    // Cached dense G0(dx, dy, dz) block [n_ch(max_la) x n_ch(max_lb)] row-major.
    // Empty when is_neg_partner == true (shares G_block of antipodal pair_shell_idx
    // via exact Theorem 11 reciprocity G(-R) = P_tilde * G(+R)^T * P_tilde).
    std::vector<c64> G_block_f64;
    std::vector<c32> G_block_f32;
    int pair_shell_idx = -1;
    bool is_neg_partner = false;
};

struct RTRPlan {
    int n_atoms = 0;
    int max_lmax = 0;      // max_a atom_lmax[a]
    int max_n_ch = 0;      // n_channels(max_lmax)
    int n_dim = 0;         // Total unknowns = atom_offset[n_atoms]
    int n_edges = 0;       // Active directed edges b -> a
    int n_nn_edges = 0;    // Near-neighbor edges for P3_ord2
    int n_unique_r = 0;
    int n_unique_theta = 0;

    c64 k_tilde;
    double r_nn_A = 0.0;
    double prune_ratio = 0.0;
    double dof_compression_ratio = 1.0;

    // Variable-block per-atom angular momentum layout
    std::vector<int> atom_lmax;   // [n_atoms]
    std::vector<int> atom_offset; // [n_atoms + 1]

    // CSR adjacency for target atom a (incoming edges from source b != a)
    std::vector<int> row_ptr;         // [n_atoms + 1]
    std::vector<int> col_idx;         // [n_edges] source atom b
    std::vector<int> r_idx;           // [n_edges]
    std::vector<int> theta_idx;       // [n_edges]
    std::vector<double> phi_f64;      // [n_edges]
    std::vector<float> phi_f32;       // [n_edges]
    std::vector<int> edge_l_eff;      // [n_edges]
    std::vector<float> taper_weights; // [n_edges]

    // Reverse CSR for target/source transpose sweeps ((G^0)^T): edges grouped by source b
    std::vector<int> rev_col_ptr;     // [n_atoms + 1]
    std::vector<int> rev_target_a;    // [n_edges]
    std::vector<int> rev_edge_idx;    // [n_edges] index into main CSR arrays

    // Near-neighbor subset CSR (r_ab <= factor * r_nn)
    std::vector<int> nn_row_ptr;      // [n_atoms + 1]
    std::vector<int> nn_edge_idx;     // [n_nn_edges]

    // Deduplicated geometry & precomputed Wigner-d / axial G_ax tables
    std::vector<double> unique_r;
    std::vector<double> unique_cos_theta;
    std::vector<double> d_tables_f64; // [n_unique_theta * wigner_d_total_size(max_lmax)]
    std::vector<float> d_tables_f32;
    std::vector<c64> gax_tables_f64;  // [n_unique_r * gax_size_per_r(max_lmax)]
    std::vector<c32> gax_tables_f32;
    bool gax_f32_overflow = false;    // True when |G_ax| > 1e30 or non-finite in FP32

    // Crystal Bond-Shell groups (populated when ShellGEMM or Auto selects shells)
    std::vector<BondShell> bond_shells;
    std::vector<int> leftover_edges;  // Edges below shell_min_batch evaluated via RTR

    // v0.5.0 telemetry: undirected {+-R} pair compression & |cos(theta)| Wigner-d dedup
    int n_undirected_shells = 0;      // Unique {+-R} pairs owning G_block storage (~50% reduction)
    int n_unique_abs_theta = 0;       // Unique |cos(theta)| values computed via Wigner-d parity
    size_t shell_gblock_bytes = 0;    // Total allocated G_block bytes (after +-R half-storage)

    // Integer-lattice quantization coordinates [3 * n_atoms] when lattice_spacing_A > 0
    double lattice_spacing_A = 0.0;
    std::vector<long long> lattice_coords;

    // Optional GPU device context (managed by cuda_backend.cu without CUDA headers here)
    mutable std::shared_ptr<void> gpu_ctx;
};

// ============================================================================
// Axial RTR & Shell-GEMM Propagator APIs (src/core/propagator.cpp)
// ============================================================================

/// Builds pair/shell geometry graph, variable-block atom_offsets, and RTR/Shell tables.
/// Optional atom_pair_mask allows FMM to restrict RTRPlan strictly to near-field pairs.
std::shared_ptr<RTRPlan> build_rtr_plan(const ClusterSpec& cluster,
                                        c64 k_tilde,
                                        const PropagatorConfig& cfg,
                                        const TMatrixTable* tmat = nullptr,
                                        int energy_idx = 0,
                                        StageTimings* timings = nullptr);

void update_rtr_energy(RTRPlan& plan,
                       const ClusterSpec& cluster,
                       c64 k_tilde,
                       const PropagatorConfig& cfg,
                       const TMatrixTable* tmat = nullptr,
                       int energy_idx = 0);

// Matrix-free Y = G0 * X (forward), G0^T * X (transpose=true, conjugate=false),
// or G0^H * X (transpose=true, conjugate=true).
// X and Y are row-major [n_dim x q].
void apply_g0_cpu_f64(const RTRPlan& plan, const c64* X, c64* Y, int q,
                      bool transpose = false, bool conjugate = false);
void apply_g0_cpu_f32(const RTRPlan& plan, const c32* X, c32* Y, int q,
                      bool transpose = false, bool conjugate = false);
void apply_g0_near_cpu_f32(const RTRPlan& plan, const c32* X, c32* Y, int q,
                           bool transpose = false, bool conjugate = false);

// Explicit algebraic transpose convenience wrappers ((G^0)^T) for Reciprocity
inline void apply_g0_transpose_cpu_f64(const RTRPlan& plan, const c64* X, c64* Y, int q) {
    apply_g0_cpu_f64(plan, X, Y, q, true, false);
}
inline void apply_g0_transpose_cpu_f32(const RTRPlan& plan, const c32* X, c32* Y, int q) {
    apply_g0_cpu_f32(plan, X, Y, q, true, false);
}

// Planar SoA SIMD-accelerated matvecs (Y = op(G0) * X)
void apply_g0_planar_f64(const RTRPlan& plan, ConstPlanarView<double> X,
                         PlanarView<double> Y, bool transpose = false,
                         bool conjugate = false);
void apply_g0_planar_f32(const RTRPlan& plan, ConstPlanarView<float> X,
                         PlanarView<float> Y, bool transpose = false,
                         bool conjugate = false);

// Explicit dense system matrix assembly (column-major [n_dim x n_dim]):
//   Forward:     A = I - T * G0
//   Reciprocity: A = I - (G0)^T * T  (when transpose == true)
void assemble_system_matrix_cpu_f64(const RTRPlan& plan, const c64* t_diag,
                                    c64* A_colmajor, bool transpose = false);

void assemble_subblock_cpu_f64(const RTRPlan& plan, const int* atom_indices,
                               int n_sub, const c64* t_diag,
                               c64* A_sub_colmajor, bool transpose = false);

void assemble_subblock_cpu_f32(const RTRPlan& plan, const int* atom_indices,
                               int n_sub, const c32* t_diag_f32,
                               c32* A_sub_colmajor, bool transpose = false);

// ============================================================================
// FRAME_Q Pole-Free Bond Rotation Helpers (newped)
// ============================================================================

/// Returns fixed generic rotation matrix Q = R_z(0.4123) R_x(0.7311) R_z(1.1291)
/// in row-major 3x3 layout so lattice bonds avoid z-axis coordinate poles.
std::array<double, 9> frame_q_matrix() noexcept;

/// Computes bond length r and polar/azimuthal angles (beta, alpha) in the
/// rotated FRAME_Q frame R' = Q * (dx, dy, dz)^T via atan2.
void compute_frame_q_bond_angles(double dx,
                                 double dy,
                                 double dz,
                                 double& r_out,
                                 double& alpha_out,
                                 double& beta_out) noexcept;

/// Evaluates Y = op(G^0) * X via the pole-free FRAME_Q factorization
/// G^0(R) = W(Q)^H G^0(Q R) W(Q), matching apply_g0_cpu_f64 to < 1e-13
/// even for axial bonds (theta = 0, pi).
void apply_g0_via_frame_q_cpu(const ClusterSpec& cluster,
                              const RTRPlan& plan,
                              const c64* X,
                              c64* Y,
                              int q,
                              bool transpose = false,
                              bool conjugate = false);

// ============================================================================
// Rehr-Albers Directed Edge-State DP + Wynn-Epsilon API (src/core/propagator.cpp)
// ============================================================================
struct EdgeDPResult {
    PostResult post;
    int n_orders = 0;
    int q_rhs = 0;
    std::vector<c64> order_amps; // [n_orders * n_angles * q_rhs]
    StageTimings timings;
};

EdgeDPResult run_edgedp(const ClusterSpec& cluster,
                        const InitialStateSpec& init_state,
                        const TMatrixTable& tmat,
                        int energy_idx,
                        const DetectorGrid& grid,
                        const PropagatorConfig& prop_cfg,
                        const PostConfig& post_cfg);

} // namespace korringa
