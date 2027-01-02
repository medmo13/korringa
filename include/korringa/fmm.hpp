#pragma once

/**
 * @file fmm.hpp
 * @brief Damped-Helmholtz Fast Multipole Method (FMM) for large-scale PED/HAXPES
 *        multiple scattering with complex wavevector k_tilde = k_r + i * k_i,
 *        plus pure-C++20 host-table export (FmmHostTables) for GPU acceleration.
 *
 * Algorithm Overview (Greengard & Huang 2002; Cheng et al. 2006; Rokhlin 1990):
 *   1. Adaptive octree partition down to leaf_max_atoms.
 *   2. Exact near-field (U-list colleagues & self-box) evaluated via deduplicated RTR
 *      or Shell-GEMM on near_plan (exact short-range curved-wave coupling).
 *   3. Far-field hierarchical translation in O(N_at * p^3 * log N_at):
 *      - Low-frequency boxes (k_r * diam <= threshold): spherical RTR shifts
 *        (P2M -> M2M -> M2L -> L2L -> L2P).
 *      - High-frequency boxes (Rokhlin 1990; Cheng et al. 2006): diagonalized
 *        plane-wave S^2 quadrature with separable (theta, phi) parity interpolation
 *        and precomputed M2L translation strips/tables T_pw.
 *      - Automatic exponential IMFP culling exp(-k_i * d_min) < imfp_prune_tau.
 *   4. Exact algebraic transpose apply_g0_fmm_transpose evaluates (G^0)^T for
 *      Helmholtz Reciprocity (Pendry 1976; Barton & Shirley 1985) without
 *      complex conjugation, via L2P^T -> L2L^T -> M2L^T -> M2M^T -> P2M^T.
 *   5. Analytic multipole truncation bound:
 *        bound <= C * (rho_mac)^{p + 1} / (1 - rho_mac) * exp(-k_i * d_min_far).
 *
 * References:
 *   - L. Greengard and J. Huang, J. Comput. Phys. 180, 642 (2002)
 *   - H. Cheng, W. Y. Crutchfield, Z. Gimbutas, L. F. Greengard, J. F. Ethridge,
 *     J. Huang, V. Rokhlin, N. Yarvin, and J. Zhao, J. Comput. Phys. 216, 300 (2006)
 *   - V. Rokhlin, J. Comput. Phys. 86, 414 (1990)
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976); J. J. Barton & D. A. Shirley, PRB 32, 1892 (1985)
 */

#include "korringa/math_special.hpp"
#include "korringa/propagator.hpp"
#include "korringa/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace korringa {

struct FmmConfig {
    int leaf_max_atoms       = 16;   // Max atoms per octree leaf box (activates V-list M2L for N > 128)
    int multipole_order      = 12;   // FMM expansion order p
    double mac_theta         = 0.55; // Multipole acceptance criterion ratio (box_diag / dist)
    double imfp_prune_tau    = 1e-5; // Skip M2L box pairs with exp(-k_i * d_min) < tau
    double fmm_eps           = 0.0;  // Optional single-knob relative precision (>0 auto-sets p, mac_theta; FMM3D style)
    PrecisionMode precision  = PrecisionMode::MixedFP32_FP64;
    DeviceMode device        = DeviceMode::Auto;
};

struct FmmBox {
    int box_id = 0;
    int level = 0;
    int parent = -1;
    int children[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

    double cx = 0.0, cy = 0.0, cz = 0.0; // Box center (A)
    double half_size = 0.0;              // Half-width (A)

    int atom_begin = 0; // Slice into FmmPlan::perm_atoms [atom_begin, atom_end)
    int atom_end = 0;
    int multipole_p = 12;

    std::vector<int> u_list; // Adjacent leaf boxes (evaluated exactly via near_plan)
    std::vector<int> v_list; // Well-separated interaction boxes (M2L)
};

struct FmmPlan {
    FmmPlan() = default;
    ~FmmPlan(); // Implemented in fmm.cpp to release gpu_ctx via release_fmm_gpu_context

    FmmPlan(const FmmPlan&) = delete;
    FmmPlan& operator=(const FmmPlan&) = delete;
    FmmPlan(FmmPlan&& other) noexcept;
    FmmPlan& operator=(FmmPlan&& other) noexcept;

    int n_atoms = 0;
    int max_lmax = 0;
    int n_dim = 0;
    int max_p = 12;
    int n_levels = 0;

    c64 k_tilde;
    double multipole_error_bound = 0.0; // Certified analytic multipole truncation bound

    std::vector<int> atom_lmax;   // [n_atoms]
    std::vector<int> atom_offset; // [n_atoms + 1]

    // Octree boxes & level-contiguous traversal offsets
    std::vector<FmmBox> boxes;
    std::vector<int> level_box_begin; // [n_levels + 1]
    std::vector<int> perm_atoms;      // Sorted atom indices grouped by leaf box
    std::vector<int> inv_perm;        // Original atom index -> octree order

    // Near-field exact RTR plan covering all U-list atom pairs (a, b)
    std::shared_ptr<RTRPlan> near_plan;

    // Precomputed M2L translation pairs & deduplicated RTR shifts
    struct M2LPair {
        int target_box = 0;
        int source_box = 0;
        double r_ab = 0.0;
        double cos_theta = 0.0;
        double phi = 0.0;
        int r_id = 0;
        int theta_id = 0;
    };
    std::vector<M2LPair> m2l_pairs;
    std::vector<double> m2l_unique_r;
    std::vector<double> m2l_unique_cos_theta;
    std::vector<double> m2l_d_tables_f64;
    std::vector<c64> m2l_gax_tables_f64;

    // Opaque device-resident FMM context (managed by cuda_backend.cu, freed in ~FmmPlan)
    mutable void* gpu_ctx = nullptr;
    // Owned auxiliary tree shift/PW tables (zero global pointer-keyed registry collision)
    std::shared_ptr<const void> aux_storage;
    bool m2l_f32_overflow = false; // True when FMM FP32 axial/M2L tables overflow or exceed 1e30
};

// ============================================================================
// Pure-C++20 Exported Host Tables for Device-Resident GPU FMM
// ============================================================================

/// Per-level Gauss-Legendre x trapezoidal S^2 quadrature grid and separable
/// spherical harmonic basis tables (y_phi0, exp(+-i m phi)) for O(p^3 + Q*q) P2M/L2P.
struct PwGridHostData {
    int level = 0;
    int L = 0;
    int n_theta = 0;
    int n_phi = 0;
    int Q = 0;                 // n_theta * n_phi
    int y_phi0_stride = 0;     // n_channels(max_lmax)
    int e_m_phi_stride = 0;    // 2 * max_lmax + 1

    std::vector<float> sx;     // [Q] unit sphere direction x
    std::vector<float> sy;     // [Q] unit sphere direction y
    std::vector<float> sz;     // [Q] unit sphere direction z
    std::vector<float> w_unit; // [Q] quadrature weights w_th / (2 * n_phi)
    std::vector<float> ct;     // [n_theta] cos(theta)
    std::vector<float> sth;    // [n_theta] sin(theta)
    std::vector<float> w_th;   // [n_theta] Gauss-Legendre weights
    std::vector<float> phi;    // [n_phi] azimuth angles (rad)
    std::vector<float> cph;    // [n_phi] cos(phi)
    std::vector<float> sph;    // [n_phi] sin(phi)

    std::vector<float> y_phi0_f32;    // [n_theta * y_phi0_stride]
    std::vector<c32> e_pos_m_phi_f32; // [n_phi * e_m_phi_stride] exp(+i m phi)
    std::vector<c32> e_neg_m_phi_f32; // [n_phi * e_m_phi_stride] exp(-i m phi)
};

/// Separable (theta parity, half-period phi) plane-wave upsample/downsample matrices.
struct PwInterpHostData {
    int coarse_grid = -1;
    int fine_grid = -1;
    int L_c = 0;
    int n_th_c = 0, n_ph_c = 0;
    int n_th_f = 0, n_ph_f = 0;
    int h_th_c = 0, h_th_f = 0;
    int h_ph_c = 0, h_ph_f = 0;
    int n_m_even = 0, n_m_odd = 0;

    std::vector<int> even_abs_m;     // [n_m_even]
    std::vector<int> odd_abs_m;      // [n_m_odd]
    std::vector<c32> E_fwd_even_f32; // [n_m_even * h_ph_c]
    std::vector<c32> E_fwd_odd_f32;  // [n_m_odd * h_ph_c]
    std::vector<c32> E_bwd_even_f32; // [h_ph_f * n_m_even]
    std::vector<c32> E_bwd_odd_f32;  // [h_ph_f * n_m_odd]
    std::vector<float> I_even_f32;   // [(L_c + 1) * h_th_f * h_th_c]
    std::vector<float> I_odd_f32;    // [(L_c + 1) * h_th_f * h_th_c]
};

/// Child-parent shift reference into deduplicated diagonal shift tables for M2M / L2L.
struct PwChildParentShift {
    int level = 0;
    int parent_box = 0;
    int child_box = 0;
    int parent_grid = 0;
    int child_grid = 0;
    int interp_idx = -1;      // Index into FmmHostTables::pw_interps (-1 if same grid)
    int shift_table_idx = -1; // Index into pw_m2m_shift_offsets or pw_l2l_shift_offsets
};

/// Per-grid plane-wave M2L CSR (forward & exact algebraic transpose) and T_pw table.
struct PwGridM2LHostData {
    struct TransGroup {
        int r_id = 0;
        float dx = 0.0f;
        float dy = 0.0f;
        float dz = 0.0f;
        int L_pos = -1;
        int L_neg = -1;
    };
    struct Pair {
        int target_box = 0;
        int source_box = 0;
        int tg_id = 0;
        int8_t sign = 1; // +1 canonical, -1 antipodal
    };

    int g_id = 0;
    int n_tg = 0;
    int Q = 0;

    std::vector<TransGroup> tgroups; // [n_tg]
    std::vector<Pair> pairs;         // [n_pairs]

    // Forward CSR (grouped by active target_box)
    std::vector<int> fwd_boxes;
    std::vector<int> fwd_ptr;
    std::vector<int> fwd_idx;

    // Exact algebraic transpose CSR (grouped by active source_box)
    std::vector<int> rev_boxes;
    std::vector<int> rev_ptr;
    std::vector<int> rev_idx;

    // Precomputed diagonal plane-wave translation table T_pw [2 * n_tg * Q]:
    //   slot (2 * tg_id + (sign < 0 ? 1 : 0)) * Q + iq
    bool has_T_pw = false;
    std::vector<c32> T_pw;
};

/// Spherical-basis shift schedule entry (used when has_sph == true).
struct SphShiftHostRef {
    int r_idx = 0;
    int th_idx = 0;
    float phi = 0.0f;
};

/// Low-frequency spherical M2L pair record (used when has_sph == true).
struct SphM2LHostPair {
    int target_box = 0;
    int source_box = 0;
    int r_id = 0;
    int theta_id = 0;
    float phi = 0.0f;
};

/// Complete pure-C++20 flat host export of FmmPlan + FmmTreeAux for device-resident GPU FMM.
struct FmmHostTables {
    int n_atoms = 0;
    int n_boxes = 0;
    int n_levels = 0;
    int n_dim = 0;
    int max_lmax = 0;
    int max_p = 0;
    int table_lmax = 0;
    c64 k_tilde;

    bool has_pw = false;
    bool has_sph = false;

    // Octree box & atom metadata
    std::vector<int> box_level;       // [n_boxes]
    std::vector<int> box_parent;      // [n_boxes]
    std::vector<int> box_children;    // [n_boxes * 8]
    std::vector<int> atom_begin;      // [n_boxes]
    std::vector<int> atom_end;        // [n_boxes]
    std::vector<int> box_multipole_p; // [n_boxes]
    std::vector<float> box_cx;        // [n_boxes]
    std::vector<float> box_cy;        // [n_boxes]
    std::vector<float> box_cz;        // [n_boxes]
    std::vector<float> box_half_size; // [n_boxes]
    std::vector<float> box_r_eff;     // [n_boxes] max atom-to-center distance per box

    std::vector<int> perm_atoms;      // [n_atoms]
    std::vector<int> inv_perm;        // [n_atoms]
    std::vector<int> atom_lmax;       // [n_atoms]
    std::vector<int> atom_offset;     // [n_atoms + 1]
    std::vector<int> box_pw_grid;     // [n_boxes] (-1 if inactive)
    std::vector<int> atom_pw_leaf;    // [n_atoms] (-1 if inactive)
    std::vector<int> level_box_begin; // [n_levels + 1]
    std::vector<int> leaf_boxes;      // [n_leaves]
    std::vector<float> rel_x;         // [n_atoms]
    std::vector<float> rel_y;         // [n_atoms]
    std::vector<float> rel_z;         // [n_atoms]

    std::vector<uint8_t> pw_src_box;  // [n_boxes]
    std::vector<uint8_t> pw_tgt_box;  // [n_boxes]
    std::vector<uint8_t> sph_src_box; // [n_boxes]
    std::vector<uint8_t> sph_tgt_box; // [n_boxes]

    // High-frequency plane-wave S^2 grids, interpolators, diagonal shifts, and M2L CSR
    std::vector<PwGridHostData> pw_grids;
    std::vector<PwInterpHostData> pw_interps;
    std::vector<int> interp_lookup; // [n_grids * n_grids]

    std::vector<size_t> pw_M_off;   // [n_boxes] box offsets in Q-units (multiply by q)
    std::vector<size_t> pw_L_off;   // [n_boxes] box offsets in Q-units (multiply by q)
    size_t pw_M_tot = 0;            // Total multipole Q-elements across all active boxes
    size_t pw_L_tot = 0;            // Total local Q-elements across all active boxes

    std::vector<PwChildParentShift> pw_m2m_shifts;
    std::vector<PwChildParentShift> pw_l2l_shifts;
    std::vector<size_t> pw_m2m_shift_offsets; // [n_unique_m2m_shifts + 1]
    std::vector<c32> pw_m2m_shift_tables;     // Flat packed c32 diagonal shift weights
    std::vector<size_t> pw_l2l_shift_offsets; // [n_unique_l2l_shifts + 1]
    std::vector<c32> pw_l2l_shift_tables;     // Flat packed c32 diagonal shift weights

    std::vector<PwGridM2LHostData> pw_grid_m2l;
    // Strip-fallback Legendre coefficients (2*nu+1)*i^nu*h_nu^{(1)}(k*r) packed per r_id
    std::vector<int> pw_t_coeff_ptr;  // [n_unique_r + 1]
    std::vector<c32> pw_t_coeff_vals; // [pw_t_coeff_ptr[n_unique_r]]

    // Low-frequency spherical RTR FMM tables (populated when has_sph == true)
    std::vector<SphShiftHostRef> p2m_shift; // [n_atoms]
    std::vector<SphShiftHostRef> l2p_shift; // [n_atoms]
    std::vector<SphShiftHostRef> m2m_shift; // [n_boxes]
    std::vector<SphShiftHostRef> l2l_shift; // [n_boxes]
    std::vector<float> shift_d_f32;         // [n_shift_ct * wigner_d_total_size(table_lmax)]
    std::vector<c32> shift_jax_f32;         // [n_shift_r * gax_size_per_r(table_lmax)]

    std::vector<SphM2LHostPair> sph_m2l_pairs;
    std::vector<int> sph_m2l_fwd_ptr;
    std::vector<int> sph_m2l_fwd_pair_idx;
    std::vector<int> sph_m2l_rev_ptr;
    std::vector<int> sph_m2l_rev_pair_idx;
    std::vector<float> m2l_d_f32;           // [n_m2l_ct * wigner_d_total_size(max_p)]
    std::vector<c32> m2l_gax_f32;           // [n_m2l_r * gax_size_per_r(max_p)]
};

// ============================================================================
// Damped-Helmholtz FMM APIs (src/core/fmm.cpp)
// ============================================================================
std::shared_ptr<FmmPlan> build_fmm_plan(const ClusterSpec& cluster,
                                        c64 k_tilde,
                                        const FmmConfig& fmm_cfg,
                                        const PropagatorConfig& prop_cfg,
                                        const TMatrixTable* tmat = nullptr,
                                        int energy_idx = 0,
                                        StageTimings* timings = nullptr);

void update_fmm_energy(FmmPlan& plan,
                       const ClusterSpec& cluster,
                       c64 k_tilde,
                       const FmmConfig& fmm_cfg,
                       const PropagatorConfig& prop_cfg,
                       const TMatrixTable* tmat = nullptr,
                       int energy_idx = 0);

/// Exports flat FP32/c32/CSR host tables from an active FmmPlan for GPU upload.
bool export_fmm_host_tables(const FmmPlan& plan,
                            const ClusterSpec& cluster,
                            FmmHostTables& out);

/// Forward FMM matrix-free application Y = G0 * X (X, Y row-major [n_dim x q]).
void apply_g0_fmm(const FmmPlan& plan, const c64* X, c64* Y, int q,
                  bool transpose = false, bool conjugate = false);

void apply_g0_fmm_f32(const FmmPlan& plan, const c32* X, c32* Y, int q,
                      bool transpose = false, bool conjugate = false);

/// Exact algebraic transpose Y = (G^0)^T * X for Helmholtz Reciprocity.
inline void apply_g0_fmm_transpose(const FmmPlan& plan, const c64* X, c64* Y, int q) {
    apply_g0_fmm(plan, X, Y, q, true, false);
}

inline void apply_g0_fmm_transpose_f32(const FmmPlan& plan, const c32* X, c32* Y, int q) {
    apply_g0_fmm_f32(plan, X, Y, q, true, false);
}

} // namespace korringa
