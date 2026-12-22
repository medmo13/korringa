#pragma once

/**
 * @file types.hpp
 * @brief Core physical constants, enumerations, cluster/initial-state descriptors,
 *        variable-block angular indexing, error certificates, and telemetry for korringa.
 *
 * Units & Shared Mathematical Conventions:
 *   - Spatial coordinates: Angstrom (A)
 *   - Energies (E_ext, V0, V_MT0): electron-volts (eV)
 *   - Temperature: Kelvin (K)
 *   - Wavevector inside solid:
 *       E_int = E_ext + V0
 *       k_tilde = sqrt(max(E_int - V_MT0, 0.1) / HBAR2_2ME) + i / (2 * lambda_imfp)
 *   - Compact spherical harmonic index: L = l*(l + 1) + m, N_L = (l_max + 1)^2
 *   - Dimensionless single-site T-matrix (Korringa 1947; Kohn & Rostoker 1954):
 *       t_l = i * exp(i * delta_l) * sin(delta_l) = 0.5 * (exp(2i * delta_l) - 1)
 *   - Free-space propagator (R_{ab} = R_a - R_b from source b to target a):
 *       On z-axis R_{10} = R * z_hat: (G^0_{ax})_{l0, 00} = (-1)^l * sqrt(2l + 1) * h_l^{(1)}(k_tilde R)
 *   - Algebraic multiple-scattering duality (Pendry 1976; Barton & Shirley 1985):
 *       P^T (I - T G^0)^{-1} C^0 == (C^0)^T (I - (G^0)^T T)^{-1} P
 *
 * References:
 *   - J. Korringa, Physica 13, 392 (1947)
 *   - W. Kohn and N. Rostoker, Phys. Rev. 94, 1111 (1954)
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976)
 *   - J. J. Barton and D. A. Shirley, Phys. Rev. B 32, 1892 (1985)
 *   - J. Cohen and U. Fano, Phys. Rev. 150, 30 (1966)
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

#if defined(__has_include)
#if __has_include("korringa/version.h")
#include "korringa/version.h"
#endif
#endif

namespace korringa {

#ifndef KORRINGA_VERSION
#ifdef KORRINGA_VERSION_STRING
#define KORRINGA_VERSION KORRINGA_VERSION_STRING
#else
#define KORRINGA_VERSION "0.5.0"
#endif
#endif

/// Return semantic version string for the compiled korringa C++/CUDA library.
inline constexpr const char* version() noexcept { return KORRINGA_VERSION; }

// ============================================================================
// Fundamental Physical & Mathematical Constants (eV, Angstrom, Kelvin)
// ============================================================================
inline constexpr double PI         = 3.141592653589793238462643383279502884;
inline constexpr double TWO_PI     = 2.0 * PI;
inline constexpr double FOUR_PI    = 4.0 * PI;
inline constexpr double INV_4PI    = 1.0 / FOUR_PI;
inline constexpr double DEG2RAD    = PI / 180.0;
inline constexpr double RAD2DEG    = 180.0 / PI;

inline constexpr double BOHR_A     = 0.529177210903;              // Bohr radius in Angstrom (CODATA 2018)
inline constexpr double RYDBERG_EV = 13.605693122994;             // 1 Rydberg in eV (CODATA 2018)
inline constexpr double HARTREE_EV = 27.211386245988;             // 1 Hartree in eV (2 * RYDBERG_EV)
inline constexpr double HBAR2_2ME  = RYDBERG_EV * BOHR_A * BOHR_A;// hbar^2 / (2 m_e) in eV * A^2 (3.809982116140719)
inline constexpr double KB_EV      = 8.617333262e-5;              // Boltzmann constant in eV/K
inline constexpr double ALPHA_FS   = 7.2973525693e-3;             // Fine structure constant (CODATA 2018)
inline constexpr double C_AU       = 1.0 / ALPHA_FS;              // Speed of light in a.u. (~137.035999084)

using c64 = std::complex<double>;
using c32 = std::complex<float>;

// ============================================================================
// Compact Angular Momentum & Wavevector Helpers
// ============================================================================

/// Maps (l, m) with |m| <= l to compact 1D spherical harmonic index L = l*(l+1) + m.
constexpr int lm_to_L(int l, int m) noexcept {
    return l * (l + 1) + m;
}

/// Number of spherical harmonic channels up to cutoff l_max: N_L = (l_max + 1)^2.
constexpr int n_channels(int l_max) noexcept {
    return (l_max + 1) * (l_max + 1);
}

/// Inverts L = l*(l+1) + m back to (l, m).
inline void L_to_lm(int L, int& l, int& m) noexcept {
    int l_est = static_cast<int>(std::sqrt(static_cast<double>(L) + 0.5));
    while ((l_est + 1) * (l_est + 1) <= L) ++l_est;
    while (l_est * l_est > L) --l_est;
    l = l_est;
    m = L - l * (l + 1);
}

/// Rehr-Albers (PRB 41, 8139, 1990) separable basis dimension N_lambda = (nu+1)(nu+2)/2.
constexpr int ra_n_lambda(int nu) noexcept {
    return (nu + 1) * (nu + 2) / 2;
}

/// Canonical electric-dipole final channel count:
///   l_c == 0 (s-shell) -> l_f = 1 -> 3 channels (m_f = -1, 0, +1 for 3D polarization)
///   l_c >= 1           -> l_f in {l_c - 1, l_c + 1} -> 4*l_c + 2 channels
constexpr int dipole_rhs_count(int l_c) noexcept {
    return (l_c == 0) ? 3 : (4 * l_c + 2);
}

/// Complex photoelectron wavevector inside the muffin-tin interstitial region (A^-1).
inline c64 compute_k_tilde(double E_ext_eV, double V0_eV,
                           double V_MT0_eV, double lambda_imfp_A) noexcept {
    double E_int = E_ext_eV + V0_eV;
    double E_eff = std::max(E_int - V_MT0_eV, 0.1);
    double kr = std::sqrt(E_eff / HBAR2_2ME);
    double ki = (lambda_imfp_A > 0.0 && lambda_imfp_A < 1e29)
                    ? (1.0 / (2.0 * lambda_imfp_A))
                    : 0.0;
    return c64(kr, ki);
}

// ============================================================================
// Engine Configuration Enumerations
// ============================================================================

/// Physical formulation:
///   Auto:        Selects Forward when (N_emit * q_rhs <= M_det), else Reciprocity.
///   Forward:     Solves (I - T G^0) C = C^0 per emitter/MO; projects onto M_det angles.
///   Reciprocity: Solves (I - (G^0)^T T) W = P per detector direction (Pendry 1976; Barton-Shirley 1985).
enum class Formulation : int {
    Auto        = 0,
    Forward     = 1,
    Reciprocity = 2
};

/// Core-hole electrostatic screening model on emitting atom (Z+1 equivalence / Slater transition).
enum class EmitterScreening : int {
    Neutral          = 0,
    ZPlusOne         = 1,
    SlaterTransition = 2
};

/// Inner potential V0 model.
enum class V0Model : int {
    Constant              = 0,
    HedinLundqvistDynamic = 1, // Energy-dependent Re Sigma(E, r_s) shift (Hedin & Lundqvist 1971)
    DftProjected          = 2  // Vacuum - interstitial V_MT0 from DFT 3D grid
};

/// Surface transmission / refraction barrier model.
enum class BarrierModel : int {
    SharpSnell    = 0, // Classic Snell critical-angle step at z_surf
    SmoothDFT     = 1, // 1D quantum transfer-matrix reflection/transmission across V_DFT(z)
    JenningsImage = 2  // Jennings-Jones-Jepsen saturated image barrier (PRB 38, 12184, 1988)
};

/// Propagator kernel family.
enum class PropagatorMode : int {
    Auto      = 0,
    PairRTR   = 1, // Deduplicated exact Rotate-Translate-Rotate (K3/K5)
    ShellGEMM = 2, // Crystal displacement-shell batched BLAS3 GEMM
    FmmOctree = 3, // Damped-Helmholtz Fast Multipole Method (Greengard-Huang 2002; Cheng 2006)
    EdgeDP    = 4  // Rehr-Albers (1990) Directed Edge-State Dynamic Programming
};

/// Multiple-scattering linear solver backend.
enum class SolverMethod : int {
    Auto               = 0,
    SingleScattering   = 1,
    DenseLU            = 2,
    DenseLU_FP16       = 3,
    FGMRES_P3_Ord2     = 4,
    FGMRES_P2_Core     = 5,
    CBS                = 6,  // Optical-Theorem Convergent Born Series (Osnabrugge 2016)
    EdgeDP             = 7,
    SymLDL             = 8,  // Atom-block pivoted complex-symmetric LDL^T + S_b balancing + FP64 IR
    COCG               = 9,  // Atom-block split Conjugate Orthogonal CG on balanced S_b
    BiCGSTAB_Tree      = 10, // Fallback-free Prim MST Spanning-Tree BiCGSTAB
    FGMRES_Tree        = 11, // Prim MST Spanning-Tree FGMRES
    FGMRES_PMultigrid  = 12, // Resonance-aware Coarse-l_max DSA / p-Multigrid FGMRES
    OutwardSweep       = 13, // Outward geometry-grouped domain-block GS/SSOR sweep
    FGMRES_Sweep       = 14, // Outward domain-sweep preconditioned FGMRES
    RenormSeries_Omega = 15, // Arnoldi Ritz-hull omega_opt renormalized series
    EdgeDP_DAG         = 16, // 3D DAG nilpotent Edge-DP splitting
    Block_PCOCR        = 17, // P_tilde-native complex-symmetric Block PCOCR (pair2/pair4, O(1) mem)
    Block_PCOCR_StarTree = 18, // StarRoot(Shell-1) symmetric LDL^T + Block PCOCR (RTR & FMM)
    Tree_Cheb4_RRE       = 19  // Prim MST Tree + 4-node Chebyshev damping + Vector RRE(12)
};

enum class DeviceMode : int {
    Auto = 0,
    CPU  = 1,
    GPU  = 2
};

enum class PrecisionMode : int {
    FP64           = 0,
    FP32           = 1,
    MixedFP32_FP64 = 2,
    FP16_FP64      = 3
};

enum class ImfpModel : int {
    Fixed          = 0,
    TPP2M          = 1,
    SeahDench      = 2,
    HedinLundqvist = 3
};

enum class XcModel : int {
    HedinLundqvistReal    = 0,
    HedinLundqvistComplex = 1,
    XAlpha                = 2,
    SlaterLDA             = 3
};

enum class MtRadiusRule : int {
    Norman   = 0,
    Touching = 1,
    Fixed    = 2
};

enum class PolarizationMode : int {
    FixedLinear      = 0,
    GoniometerLinear = 1,
    Unpolarized      = 2,
    CircularPlus     = 3,
    CircularMinus    = 4
};

/// Thermal vibrational models for t-matrix averaging and correlated DW edges
// References: Brouder (1988) J. Phys. C 21, 5075; Beni & Platzman (1976) PRB 14, 1514
enum class ThermalModel : int {
    Static              = 0,  // Frozen lattice (<u^2> = 0, no ZPM, no thermal damping)
    BrouderDebye        = 1,  // Isotropic Debye MSD + Brouder (1988) t_l^th averaging (default)
    BrouderEinstein     = 2,  // Isotropic Einstein oscillator MSD + Brouder (1988) t_l^th
    SurfaceDebyeBrouder = 3,  // Depth-dependent surface-enhanced Debye Theta_D(z) + Brouder t_l^th
    CorrelatedDebyeEdge = 4   // Non-thermal t_l + Beni-Platzman correlated DW bond damping
};

/// T-matrix reciprocity / time-reversal symmetry classification.
enum class TMatrixSymmetry : int32_t {
    Auto              = -1, // Detect numerically within 1e-12
    None              = 0,  // General non-reciprocal
    ReciprocalOrbital = 1,  // J_orb T^T J_orb = T (allows SymLDL / COCG)
    ReciprocalKramers = 2   // Time-reversal Kramers (forbids SymLDL / COCG)
};
using tmatrix_symmetry_t = int32_t; // POD-compatible {-1, 0, 1, 2}

/// Memory space descriptor for host/device buffer interoperability.
enum class MemorySpace : int32_t {
    Host       = 0,
    HostPinned = 1,
    Device     = 2
};
using memory_t = int32_t;

// ============================================================================
// Cluster, Species, Multi-Emitter & Coherent LCAO Initial-State Descriptors
// ============================================================================
struct AtomSite {
    double x = 0.0;         // Angstrom
    double y = 0.0;         // Angstrom
    double z = 0.0;         // Angstrom
    int z_atomic = 29;      // Atomic number Z in 1..92
    int species_id = 0;     // Index into ClusterSpec::species
    int l_max = -1;         // < 0 inherits species/cluster l_max (or adaptive l_max)
    double u2_3d_A2 = -1.0; // < 0 inherits species/Debye 3D <u^2>_T (A^2)
    double r_mt_A = -1.0;   // > 0 overrides per-atom muffin-tin radius (A)
};

struct SpeciesSpec {
    int z_atomic = 29;
    std::string symbol = "Cu";
    double mass_amu = 63.546;
    double debye_temp_K = 343.0;
    double u2_3d_A2 = -1.0;      // >= 0 overrides Debye model (3D MSD in A^2)
    double r_mt_A = -1.0;        // > 0 overrides MtRadiusRule (A)
    double density_g_cm3 = -1.0; // > 0 overrides bulk density for TPP-2M
    double n_valence = -1.0;     // > 0 overrides valence electrons for TPP-2M
    double bandgap_eV = 0.0;
    int l_max = -1;              // < 0 inherits cluster l_max
};

/// Single atomic orbital contribution in a coherent multi-center LCAO / Wannier
/// initial state |psi_i> = sum_t c_t |atom_t, n_t, l_t, m_t> (Cohen & Fano 1966).
struct OrbitalTerm {
    int atom_index = 0;
    int n_core = 1;
    int l_core = 0;
    int m_core = 0;
    c64 coeff = {1.0, 0.0};
    bool include_all_m = false; // If true, expands over all m_c in [-l_core, +l_core]
};

/// Photoelectron initial-state specification supporting:
///   1) Single localized emitter atom (default),
///   2) Multiple incoherent emitters with arbitrary statistical weights (XPS/layer-resolved),
///   3) Coherent multi-center LCAO/Wannier initial state via coherent_terms.
struct InitialStateSpec {
    int n_core = 3;
    int l_core = 1;
    double j_core = 0.0;
    EmitterScreening screening = EmitterScreening::Neutral;

    // Multi-emitter incoherent ensemble (if empty, falls back to ClusterSpec::emitter_index)
    std::vector<int> emitter_indices;
    std::vector<double> emitter_weights; // Empty => uniform weight 1.0 per emitter

    // Coherent multi-center superposition terms (overrides incoherent emitter_indices if non-empty)
    std::vector<OrbitalTerm> coherent_terms;

    bool is_coherent_multicenter() const noexcept { return !coherent_terms.empty(); }
    int n_emitters() const noexcept {
        if (!coherent_terms.empty()) return 1;
        return emitter_indices.empty() ? 1 : static_cast<int>(emitter_indices.size());
    }
    int q_rhs() const noexcept { return dipole_rhs_count(l_core); }
};

struct ClusterSpec {
    std::vector<AtomSite> atoms;
    std::vector<SpeciesSpec> species;
    int emitter_index = 0;
    int l_max = 10;
    double z_surf = 0.0;          // Surface plane in A (escape depth = max(z_surf - z_a, 0))
    double V0_eV = 10.0;          // Inner potential V0 in eV
    double temperature_K = 300.0; // Temperature T in K

    int n_atoms() const noexcept { return static_cast<int>(atoms.size()); }

    int atom_lmax(int a) const noexcept {
        if (atoms[a].l_max >= 0) return atoms[a].l_max;
        int sid = atoms[a].species_id;
        if (sid >= 0 && sid < static_cast<int>(species.size()) && species[sid].l_max >= 0) {
            return species[sid].l_max;
        }
        return l_max;
    }

    bool is_uniform_lmax() const noexcept {
        for (int a = 0; a < n_atoms(); ++a) {
            if (atom_lmax(a) != l_max) return false;
        }
        return true;
    }

    int total_unknowns() const noexcept {
        int N = 0;
        for (int a = 0; a < n_atoms(); ++a) {
            N += n_channels(atom_lmax(a));
        }
        return N;
    }

    std::vector<int> atom_offsets() const {
        std::vector<int> off(n_atoms() + 1, 0);
        for (int a = 0; a < n_atoms(); ++a) {
            off[a + 1] = off[a] + n_channels(atom_lmax(a));
        }
        return off;
    }
};

struct DetectorGrid {
    std::vector<double> theta_ext_deg; // Polar emission angle (deg)
    std::vector<double> phi_ext_deg;   // Azimuthal emission angle (deg)
    int size() const noexcept { return static_cast<int>(theta_ext_deg.size()); }
};

struct PostConfig {
    PolarizationMode pol_mode = PolarizationMode::FixedLinear;
    double pol_theta_deg = 0.0;
    double pol_phi_deg = 0.0;
    bool use_pol_vec = false;
    c64 pol_vec[3] = {{0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}};

    double light_theta_deg = 54.7356;
    double light_phi_deg = 0.0;
    double light_pol_alpha_deg = 0.0;
    bool fixed_crystal = false;          // Keep circular/unpolarized/goniometer vectors in fixed crystal frame (EDAC fixed cluster) rather than rotating-sample goniometer frame

    BarrierModel barrier_model = BarrierModel::SharpSnell;
    double jennings_z_im_A = 0.0;        // Jennings-Jones-Jepsen image plane z_im (A)
    double jennings_lambda_inv_A = 1.0;  // Jennings barrier inverse width (A^-1)
    bool apply_snell_jacobian = false;   // Multiply I and I0 by Snell flux Jacobian (cos theta_ext / cos theta_int) * (E_ext / (E_ext + V_snell)) (EDAC scan_PD, Garcia de Abajo et al., PRB 63, 075404 (2001))

    double cone_sigma_deg = 0.0;         // Gaussian angular cone blur sigma (deg)
    double z_surf_softplus_tau_A = 0.0;  // Smooth softplus surface-depth width tau (A); 0.0 => max(z_surf - z_a, 0.0)
    bool farfield_dw = false;            // False when thermal t_l^th is already active
    bool farfield_dw_correlated = false; // Beni-Platzman correlated emitter-scatterer far-field DW
    bool store_detector_amps = false;
    bool store_per_emitter = false;      // Populate per_emitter_intensity [n_emitters x n_angles]
    DeviceMode device = DeviceMode::Auto;
};

// ============================================================================
// Quantitative Error Certificate & Stage Telemetry
// ============================================================================
struct ErrorCertificate {
    double krylov_rel_residual = 0.0;   // ||B - A X||_2 / ||B||_2 in FP64
    double lmax_truncation_bound = 0.0; // Bound on truncated adaptive l_max T-matrix tail
    double fmm_multipole_bound = 0.0;   // Analytic damped-Helmholtz FMM multipole tail bound
    double total_estimated_bound = 0.0; // Combined relative error bound
    double dof_compression_ratio = 1.0; // N_uniform / N_adaptive (>= 1.0)
    int lmax_min_used = 0;
    int lmax_max_used = 0;
    double dwr_functional_bound = 0.0;  // Dual-Weighted Residual (DWR) functional bound |z^* r|
};

struct StageTimings {
    double potential_ms = 0.0;
    double phase_shifts_ms = 0.0;
    double tmatrix_ms = 0.0;
    double propagator_build_ms = 0.0;
    double fmm_build_ms = 0.0;
    double preconditioner_ms = 0.0;
    double solve_ms = 0.0;
    double post_ms = 0.0;
    double total_ms = 0.0;

    double host_rss_mib = 0.0;
    double gpu_vram_mib = 0.0;

    int iterations = 0;
    int restart_cycles = 0;
    double final_rel_residual = 0.0;
    double estimated_spectral_radius = 0.0;
    std::string requested_method = "unknown";
    std::string method_used;
    std::string device_used = "unknown";
    std::string precision_used = "unknown";
    std::string fallback_reason = "";
    std::string formulation_used;
    std::string propagator_used;
    std::string simd_isa_used;
};

struct PostResult {
    double energy_ext_eV = 0.0;
    std::vector<double> intensity;             // [n_angles] total (summed/averaged over emitters)
    std::vector<double> intensity_direct;      // [n_angles] direct-only I_0
    std::vector<double> chi;                   // [n_angles] (I - I_0) / I_0
    std::vector<double> per_emitter_intensity; // Optional [n_emitters * n_angles] row-major
    std::vector<c64> detector_amps;            // Optional [n_angles * q_rhs]
    ErrorCertificate certificate;
    StageTimings timings;
};

// ============================================================================
// Host Memory Telemetry (Linux /proc & getrusage)
// ============================================================================
inline double current_host_rss_mib() {
    std::ifstream ifs("/proc/self/statm");
    if (!ifs.is_open()) return 0.0;
    long total_pages = 0;
    long rss_pages = 0;
    ifs >> total_pages >> rss_pages;
    long page_bytes = ::sysconf(_SC_PAGESIZE);
    return static_cast<double>(rss_pages) * static_cast<double>(page_bytes) / (1024.0 * 1024.0);
}

inline double peak_host_rss_mib() {
    struct rusage ru {};
    if (::getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
    return current_host_rss_mib();
}

} // namespace korringa
