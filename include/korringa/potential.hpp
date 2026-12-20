#pragma once

/**
 * @file potential.hpp
 * @brief Muffin-tin potential construction (Mattheiss atomic superposition & 3D DFT import),
 *        core-hole screening (Neutral, Z+1, Slater transition), scalar-relativistic radial
 *        phase shifts, adaptive per-site l_max truncation, and Brouder thermal T-matrices.
 *
 * Physics Conventions:
 *   - Bare dimensionless T-matrix:
 *       t_l(E) = i * exp(i * delta_l) * sin(delta_l) = 0.5 * (exp(2i * delta_l) - 1)
 *   - Brouder / Pendry Debye-Waller thermal T-matrix renormalization (Brouder 1988):
 *       t_l^th(E, T) = exp(-alpha_T) * sum_{l', l''} (2*l'+1)*(2*l''+1) * i_{l'}(alpha_T)
 *                                      * (l l' l''; 0 0 0)^2 * t_{l''}(E, 0)
 *     where alpha_T = (1/3) * k_r^2 * <u^2>_{3D} = k_r^2 * <u_{1D}^2>, using scaled
 *     e^{-alpha_T} i_{l'}(alpha_T) for overflow safety at arbitrary alpha_T.
 *
 * References:
 *   - J. C. Slater, Adv. Quantum Chem. 6, 1 (1972) [Slater transition-state screening]
 *   - L. Hedin and B. I. Lundqvist, J. Phys. C 4, 2064 (1971) [complex XC self-energy & V0(E)]
 *   - C. Brouder et al., Phys. Rev. B 37, 2430 (1988) [thermal T-matrix renormalization]
 *   - D. Norman, Mol. Phys. 31, 1191 (1976) [Norman muffin-tin radii]
 *   - S. Tanuma, C. J. Powell, and D. R. Penn, Surf. Interface Anal. 21, 165 (1994) [TPP-2M IMFP]
 *   - M. P. Seah and W. A. Dench, Surf. Interface Anal. 1, 2 (1979) [IMFP]
 */

#include "korringa/math_special.hpp"
#include "korringa/types.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace korringa {

// ============================================================================
// 3D DFT Potential & Density Import Container (Level-1 Shells & Level-3 Barrier)
// ============================================================================
struct DftGridData {
    double cell_A[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    double origin_A[3]  = {0.0, 0.0, 0.0};
    int nx = 0;
    int ny = 0;
    int nz = 0;

    std::vector<AtomSite> atoms;
    // Row-major [nx * ny * nz] flattened 3D grids
    std::vector<double> v_tot_eV; // Total Kohn-Sham effective potential V_KS(r) in eV
    std::vector<double> rho_A3;   // Total electron density rho(r) in A^-3

    // Extracted Level-1 & Level-3 parameters
    double v_mt0_eV = 0.0;        // Volume-averaged interstitial muffin-tin zero (eV)
    double v_vac_eV = 0.0;        // Vacuum asymptotic level (eV)
    double v0_eV    = 10.0;       // Inner potential V0 = V_vac - V_MT0 (eV)
    double e_fermi_eV = 0.0;
    std::vector<double> z_bar_A;    // z-coordinates of planar average [nz]
    std::vector<double> v_bar_z_eV; // Planar-averaged V_DFT(z) [nz] for SmoothDFT barrier

    bool empty() const noexcept { return nx <= 0 || ny <= 0 || nz <= 0 || v_tot_eV.empty(); }
};

// ============================================================================
// Potential, Phase-Shift & Thermal T-Matrix Configuration
// ============================================================================
struct PotentialConfig {
    XcModel xc_model             = XcModel::HedinLundqvistComplex;
    MtRadiusRule mt_rule         = MtRadiusRule::Norman;
    ImfpModel imfp_model         = ImfpModel::TPP2M;
    V0Model v0_model             = V0Model::Constant;
    EmitterScreening emitter_screening = EmitterScreening::Neutral;

    double imfp_override_A       = -1.0; // > 0 overrides IMFP model (A)
    bool use_v_mt0_override      = false;
    double v_mt0_override_eV     = 0.0;
    double v0_override_eV        = -1.0; // >= 0 overrides ClusterSpec::V0_eV
    bool scalar_relativistic     = true; // Darwin + mass-velocity terms
    int radial_grid_points       = 601;
    double r_min_A               = 1e-5;
    double mattheiss_cutoff_A    = 12.0;
    int l_max                    = 10;   // Max l up to 40
    int l_max_thermal_pad        = 4;

    // Adaptive per-site l_max truncation (compresses DOF without losing target eps)
    bool adaptive_lmax           = false;
    double lmax_trunc_eps        = 1e-4; // Max discarded tail norm ||t_{>l_eff}||_2 per site
    int l_max_min                = 4;    // Floor for adaptive l_max

    // Thermal vibrational models (Sprint 1: ZPM/Static/Einstein/Surface/CDW)
    ThermalModel thermal_model   = ThermalModel::BrouderDebye;
    bool include_zpm             = true;   // Include quantum zero-point motion at T -> 0
    double einstein_temp_K       = 0.0;    // <= 0 falls back to Theta_D / sqrt(3)
    double surface_debye_ratio   = 0.7071067811865475; // Theta_{D,surf} / Theta_{D,bulk}
    double surface_decay_length_A = 2.5;   // Surface softening decay length lambda_s (A)
    bool use_bessel_balancing    = false;  // Opt-in node-free Bessel-envelope balancing

    DeviceMode device            = DeviceMode::Auto;
};

struct MuffinTinPotential {
    int species_id = 0;
    int z_atomic = 29;
    bool is_emitter_type = false;
    double r_mt_A = 1.278;
    double v_mt0_eV = 0.0;
    double fermi_energy_eV = 7.0;
    double bandgap_eV = 0.0;
    double density_g_cm3 = 8.96;
    double molar_mass_g = 63.546;
    double n_valence = 11.0;
    double r_s_interstitial = 2.67; // Wigner-Seitz radius (Bohr) for dynamic HL V0(E)

    std::vector<double> r_grid_A;
    std::vector<double> v_coul_eV;
    std::vector<double> rho_electron_A3;

    int core_n = 0;
    int core_l = 0;
    std::vector<double> core_wf_u; // Bound u_{n_c l_c}(r) = r * R(r)
};

struct ClusterPotentialData {
    std::vector<MuffinTinPotential> species_pots; // [n_types]
    std::vector<int> atom_to_type;                // [N_at] -> [0 .. n_types - 1]
    double v_mt0_eV = 0.0;
    double v0_eV = 10.0;
    double r_s_avg = 2.5;
    EmitterScreening screening_applied = EmitterScreening::Neutral;
};

struct PhaseShiftTable {
    std::vector<double> energies_ext_eV;  // [n_energies]
    int n_types = 0;
    int l_max = 0;
    double v_mt0_eV = 0.0;
    double v0_eV = 10.0;
    std::vector<double> v0_per_energy_eV; // [n_energies] (supports HedinLundqvistDynamic)

    std::vector<c64> k_tilde;             // [n_energies] (A^-1)
    std::vector<double> imfp_A;           // [n_energies] (A)
    std::vector<int> atom_to_type;        // [N_at]

    // Complex phase shifts delta_l(E) [n_energies * n_types * (l_max + 1)]
    std::vector<c64> delta_l;

    // Radial dipole elements R_{l_c +- 1}(E) * exp(i * delta^{emit}_{l_c +- 1}(E))
    std::vector<c64> radial_dipole_minus; // [n_energies]
    std::vector<c64> radial_dipole_plus;  // [n_energies]
    bool has_radial = true;               // false for LEED / phase-shift-only tables without dipole integrals
    std::string t_basis = "korringa_lm";  // Basis convention: "korringa_lm", "smtx", "real_lm"
    int norm_mode = 1;                    // FPMS NORM mode (norm_mode == 2 unsupported)
    tmatrix_symmetry_t tmatrix_symmetry = static_cast<tmatrix_symmetry_t>(TMatrixSymmetry::Auto);

    int n_energies() const noexcept { return static_cast<int>(energies_ext_eV.size()); }
    int stride_l() const noexcept { return l_max + 1; }

    const c64& delta(int ie, int itype, int l) const noexcept {
        return delta_l[(ie * n_types + itype) * (l_max + 1) + l];
    }
    c64& delta(int ie, int itype, int l) noexcept {
        return delta_l[(ie * n_types + itype) * (l_max + 1) + l];
    }
    double effective_v0(int ie) const noexcept {
        return (ie >= 0 && ie < static_cast<int>(v0_per_energy_eV.size()))
                   ? v0_per_energy_eV[ie]
                   : v0_eV;
    }
};

struct TMatrixTable {
    std::vector<double> energies_ext_eV;  // [n_energies]
    double temperature_K = 0.0;
    int n_types = 0;
    int l_max = 0;
    double v_mt0_eV = 0.0;
    double v0_eV = 10.0;
    std::vector<double> v0_per_energy_eV; // [n_energies]

    std::vector<c64> k_tilde;             // [n_energies] (A^-1)
    std::vector<double> imfp_A;           // [n_energies] (A)
    std::vector<int> atom_to_type;        // [N_at] -> [0 .. n_types - 1]
    std::vector<double> u2_3d_A2;         // [n_types] 3D <u^2>_T (A^2)

    // Bare and Brouder thermal-renormalized dimensionless T-matrix elements:
    //   t_l = i * exp(i * delta_l) * sin(delta_l) = 0.5 * (exp(2i * delta_l) - 1)
    std::vector<c64> t_bare;              // [n_energies * n_types * (l_max + 1)]
    std::vector<c64> t_thermal;           // [n_energies * n_types * (l_max + 1)]

    // Adaptive per-site l_max compression & certified truncation tail norm:
    //   per_atom_lmax[n_energies * N_at] or [N_at] (empty => uniform l_max)
    //   tail_t_norm[n_energies * N_at] = sqrt(sum_{l > l_eff} (2l+1) * |t_l|^2)
    std::vector<int> per_atom_lmax;
    std::vector<double> tail_t_norm;

    std::vector<c64> radial_dipole_minus; // [n_energies]
    std::vector<c64> radial_dipole_plus;  // [n_energies]
    bool has_radial = true;               // false for LEED / phase-shift-only tables without dipole integrals
    std::string t_basis = "korringa_lm";  // Basis convention: "korringa_lm", "smtx", "real_lm"
    int norm_mode = 1;                    // FPMS NORM mode (norm_mode == 2 unsupported)
    tmatrix_symmetry_t tmatrix_symmetry = static_cast<tmatrix_symmetry_t>(TMatrixSymmetry::Auto);

    int n_energies() const noexcept { return static_cast<int>(energies_ext_eV.size()); }
    int stride_l() const noexcept { return l_max + 1; }

    const c64& t_at(int ie, int itype, int l, bool thermal = true) const noexcept {
        const auto& vec = thermal ? t_thermal : t_bare;
        return vec[(ie * n_types + itype) * (l_max + 1) + l];
    }

    c64 t_for_atom(int ie, int atom_idx, int l, bool thermal = true) const noexcept {
        int itype = (atom_idx >= 0 && atom_idx < static_cast<int>(atom_to_type.size()))
                        ? atom_to_type[atom_idx]
                        : 0;
        return t_at(ie, itype, l, thermal);
    }

    double effective_v0(int ie) const noexcept {
        return (ie >= 0 && ie < static_cast<int>(v0_per_energy_eV.size()))
                   ? v0_per_energy_eV[ie]
                   : v0_eV;
    }

    /// Returns effective adaptive l_max for atom_idx at energy ie (falls back to l_max).
    int atom_effective_lmax(int ie, int atom_idx, int n_atoms) const noexcept {
        if (per_atom_lmax.empty()) return l_max;
        if (static_cast<int>(per_atom_lmax.size()) == n_atoms) {
            return per_atom_lmax[atom_idx];
        }
        size_t idx = static_cast<size_t>(ie) * n_atoms + atom_idx;
        return (idx < per_atom_lmax.size()) ? per_atom_lmax[idx] : l_max;
    }
};

// ============================================================================
// T-Matrix <-> Phase-Shift Exact Conversions & Adaptive l_max Utility
// ============================================================================
inline c64 delta_to_t(c64 delta) noexcept {
    c64 s_l = std::exp(c64(-2.0 * delta.imag(), 2.0 * delta.real()));
    return 0.5 * (s_l - c64(1.0, 0.0));
}

inline c64 t_to_delta(c64 t) noexcept {
    c64 lg = std::log(c64(1.0 + 2.0 * t.real(), 2.0 * t.imag()));
    return c64(0.5 * lg.imag(), -0.5 * lg.real());
}

/// Computes minimal effective l_eff in [l_min, l_max] whose discarded Frobenius
/// tail sqrt(sum_{l > l_eff} (2l+1)*|t_l|^2) <= eps_trunc, returning tail norm.
inline int compute_adaptive_lmax_for_t(const c64* t_l, int l_max, int l_min,
                                       double eps_trunc, double& tail_norm_out) noexcept {
    int l_eff = l_max;
    double tail_sq = 0.0;
    int floor_l = std::clamp(l_min, 0, l_max);
    while (l_eff > floor_l) {
        double term = static_cast<double>(2 * l_eff + 1) * std::norm(t_l[l_eff]);
        double next_tail = std::sqrt(tail_sq + term);
        if (next_tail > eps_trunc) break;
        tail_sq += term;
        --l_eff;
    }
    tail_norm_out = std::sqrt(tail_sq);
    return l_eff;
}

/// Parity sign (-1)^{l+m} for complex-harmonic reciprocity P_smtx[L, L'] = (-1)^{l+m} delta_{l,l'} delta_{m,-m'}.
constexpr int p_smtx_sign(int l, int m) noexcept {
    return ((l + m) & 1) ? -1 : 1;
}

/// Validates T-matrix normalization mode (rejects norm_mode == 2 which breaks Wronskian reciprocity).
inline void validate_tmatrix_norm_mode(int norm_mode) {
    if (norm_mode == 2) {
        throw std::invalid_argument(
            "TMatrixTable::norm_mode == 2 is unsupported (breaks Wronskian reciprocity unless E^T S = S^T E)");
    }
}

/// Computes node-free Bessel-envelope balancing weights [n_sites * (l_max + 1)]:
///   d_{i,l}(k) = sqrt(|j_l(x_i)|^2 + (x_i/(l+1))^2 |j'_l(x_i)|^2 + 1e-300),
///   x_i = max(|k_tilde| * r_{b,i}, 1e-4).
std::vector<double> compute_bessel_balance_weights(
    c64 k_tilde,
    const std::vector<double>& r_b_A,
    int l_max);

/// Applies Bessel-envelope balancing \tilde{T} = D^{-1} T D^{-1} to TMatrixTable
/// and returns the flattened weights [n_energies * n_sites * (l_max + 1)].
std::vector<double> apply_bessel_balancing(
    TMatrixTable& tmat,
    const std::vector<double>& r_b_A);

// ============================================================================
// Potential, DFT Import, Phase Shift & Thermal T-Matrix APIs (src/core/potential.cpp)
// ============================================================================
double compute_imfp(ImfpModel model, double E_kin_eV, int z_avg,
                    double density_g_cm3, double molar_mass_g,
                    double n_valence, double bandgap_eV = 0.0,
                    double override_imfp_A = -1.0);

// 3D isotropic Debye mean-square displacement <u^2>_3D in A^2.
// Set include_zpm = false for strictly classical equipartition / static T = 0 limit.
double compute_debye_u2_3d(double mass_amu,
                           double debye_temp_K,
                           double temperature_K,
                           bool include_zpm = true);

// 3D isotropic Einstein oscillator MSD <u^2>_3D in A^2 (Theta_E = Theta_D / sqrt(3) matches high-T Debye).
double compute_einstein_u2_3d(double mass_amu,
                              double einstein_temp_K,
                              double temperature_K,
                              bool include_zpm = true);

// Beni & Platzman (1976) 1D correlated mean-square relative displacement sigma^2_CDW(R, T) in A^2
// along bond axis R_ab: sigma^2_CDW -> 0 as R -> 0 and -> (<u_a,1D^2> + <u_b,1D^2>) as R -> inf.
double compute_correlated_debye_msrd(double R_A,
                                     double mass_a_amu,
                                     double mass_b_amu,
                                     double debye_temp_K,
                                     double temperature_K,
                                     double rho_g_cm3 = 0.0,
                                     bool include_zpm = true);

// Correlated Debye-Waller propagator edge weight exp(-0.5 * scale * k_r^2 * sigma^2_CDW(R, T))
double compute_pair_cdw_weight(const ClusterSpec& cluster,
                               int atom_a,
                               int atom_b,
                               double R_A,
                               double k_r_Ainv,
                               double temperature_K,
                               double damping_scale = 1.0,
                               bool include_zpm = true);

/// Parses Gaussian .cube volumetric potential (and optional density) files.
DftGridData parse_cube_dft_file(const std::string& vtot_cube_path,
                                const std::string& rho_cube_path = "");

/// Extracts spherically averaged Level-1 MT shells, V_MT0/V_vac/V0, and Level-3
/// planar V_bar(z) from a 3D DFT potential/density grid.
ClusterPotentialData extract_muffin_tin_from_dft(const DftGridData& dft,
                                                 const ClusterSpec& cluster,
                                                 const InitialStateSpec& init_state,
                                                 const PotentialConfig& cfg,
                                                 DftGridData* dft_updated = nullptr);

ClusterPotentialData build_cluster_potential(const ClusterSpec& cluster,
                                             const InitialStateSpec& init_state,
                                             const PotentialConfig& cfg,
                                             const DftGridData* dft = nullptr,
                                             StageTimings* timings = nullptr);

PhaseShiftTable compute_phase_shifts(const ClusterSpec& cluster,
                                     const ClusterPotentialData& pot,
                                     const InitialStateSpec& init_state,
                                     const std::vector<double>& energies_ext_eV,
                                     const PotentialConfig& cfg,
                                     StageTimings* timings = nullptr);

TMatrixTable compute_tmatrix(const PhaseShiftTable& phases,
                             const ClusterSpec& cluster,
                             const PotentialConfig& cfg,
                             double temperature_K,
                             bool thermal_enabled = true,
                             StageTimings* timings = nullptr);

PhaseShiftTable parse_phagen_file(const std::string& path, int l_max_target = -1);
PhaseShiftTable parse_edac_phase_file(const std::string& path, int l_max_target = -1);

} // namespace korringa
