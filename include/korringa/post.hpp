#pragma once

/**
 * @file post.hpp
 * @brief Far-field photoelectron projection (Forward & Exact Helmholtz Reciprocity),
 *        Snell inner-potential refraction, 1D smooth quantum surface barrier solver
 *        (Jennings-Jones-Jepsen & planar-averaged DFT), goniometer/circular/unpolarized
 *        polarization contraction, cone blur, and rotational/mirror domain averaging.
 *
 * Algebraic Duality (Pendry 1976; Barton & Shirley 1985):
 *   For detector functional p_d in C^{N_dim} and emitter source c^0 in C^{N_dim}:
 *     psi(k_d) = p_d^T (I - T G^0)^{-1} c^0 == (c^0)^T (I - (G^0)^T T)^{-1} p_d
 *   Forward mode solves (I - T G^0) C = C^0 (optimal when N_emit * q_rhs <= M_det);
 *   Reciprocity mode solves (I - (G^0)^T T) W = P (optimal when M_det < N_emit * q_rhs).
 *
 * References:
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976)
 *   - J. J. Barton and D. A. Shirley, Phys. Rev. B 32, 1892 (1985)
 *   - P. J. Jennings, R. O. Jones, and M. Weinert, Phys. Rev. B 37, 6113 (1988);
 *     R. O. Jones, P. J. Jennings, and O. Jepsen, Phys. Rev. B 29, 6474 (1984)
 *   - J. Cohen and U. Fano, Phys. Rev. 150, 30 (1966)
 */

#include "korringa/math_special.hpp"
#include "korringa/potential.hpp"
#include "korringa/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace korringa {

// ============================================================================
// Canonical Dipole Column Mapping, Snell Refraction & Polarization Helpers
// ============================================================================
inline void dipole_col_to_lm(int l_c, int nu, int& l_f, int& m_f) noexcept {
    if (l_c == 0) {
        l_f = 1;
        m_f = nu - 1;
        return;
    }
    int n_minus = 2 * l_c - 1;
    if (nu < n_minus) {
        l_f = l_c - 1;
        m_f = -(l_c - 1) + nu;
    } else {
        l_f = l_c + 1;
        m_f = -(l_c + 1) + (nu - n_minus);
    }
}

inline int lm_to_dipole_col(int l_c, int l_f, int m_f) noexcept {
    if (l_c == 0) {
        return (l_f == 1 && m_f >= -1 && m_f <= 1) ? (m_f + 1) : -1;
    }
    if (l_f == l_c - 1 && m_f >= -l_f && m_f <= l_f) return m_f + l_f;
    if (l_f == l_c + 1 && m_f >= -l_f && m_f <= l_f) return (2 * l_c - 1) + (m_f + l_f);
    return -1;
}

/// Snell refraction across surface inner potential V0:
///   sin(theta_int) = sqrt(E_ext / (E_ext + V0)) * sin(theta_ext)
/// Returns false beyond critical angle or for E_ext <= 0.
inline bool compute_snell_refraction(double theta_ext_rad, double E_ext_eV,
                                     double V0_eV, double& sin_theta_int,
                                     double& cos_theta_int) noexcept {
    if (E_ext_eV <= 0.0 || (E_ext_eV + V0_eV) <= 0.0) {
        sin_theta_int = 0.0;
        cos_theta_int = 0.0;
        return false;
    }
    double cos_ext = std::cos(theta_ext_rad);
    if (cos_ext <= 0.0) {
        sin_theta_int = 0.0;
        cos_theta_int = 0.0;
        return false;
    }
    double ratio = std::sqrt(E_ext_eV / (E_ext_eV + V0_eV));
    double s_int = ratio * std::sin(theta_ext_rad);
    if (std::abs(s_int) >= 1.0 - 1e-12) {
        sin_theta_int = (s_int >= 0.0) ? 1.0 : -1.0;
        cos_theta_int = 0.0;
        return false;
    }
    sin_theta_int = s_int;
    cos_theta_int = std::sqrt(1.0 - s_int * s_int);
    return true;
}

inline void compute_polarization_vectors(const PostConfig& cfg,
                                         double theta_ext_rad,
                                         double phi_ext_rad,
                                         c64 eps1[3],
                                         c64 eps2[3],
                                         int& n_pol) noexcept {
    if (cfg.pol_mode == PolarizationMode::FixedLinear) {
        n_pol = 1;
        if (cfg.use_pol_vec) {
            eps1[0] = cfg.pol_vec[0];
            eps1[1] = cfg.pol_vec[1];
            eps1[2] = cfg.pol_vec[2];
        } else {
            double tp = cfg.pol_theta_deg * DEG2RAD;
            double pp = cfg.pol_phi_deg * DEG2RAD;
            eps1[0] = c64(std::sin(tp) * std::cos(pp), 0.0);
            eps1[1] = c64(std::sin(tp) * std::sin(pp), 0.0);
            eps1[2] = c64(std::cos(tp), 0.0);
        }
        return;
    }

    double tL = cfg.light_theta_deg * DEG2RAD;
    double pL = cfg.light_phi_deg * DEG2RAD;
    double stL = std::sin(tL), ctL = std::cos(tL);
    double spL = std::sin(pL), cpL = std::cos(pL);

    double ep_lab[3] = {ctL * cpL, ctL * spL, -stL};
    double es_lab[3] = {-spL, cpL, 0.0};

    double st = std::sin(theta_ext_rad), ct = std::cos(theta_ext_rad);
    double sp = std::sin(phi_ext_rad), cp = std::cos(phi_ext_rad);

    auto rot_to_crystal = [&](const double v[3], double out[3]) {
        double vx = ct * v[0] + st * v[2];
        double vy = v[1];
        double vz = -st * v[0] + ct * v[2];
        out[0] = cp * vx - sp * vy;
        out[1] = sp * vx + cp * vy;
        out[2] = vz;
    };

    double ep_cr[3], es_cr[3];
    if (cfg.fixed_crystal) {
        // Fixed-crystal / moving-analyzer frame (EDAC `fixed cluster` convention):
        // light incidence angles are already specified relative to crystal axes.
        for (int i = 0; i < 3; ++i) {
            ep_cr[i] = ep_lab[i];
            es_cr[i] = es_lab[i];
        }
    } else {
        rot_to_crystal(ep_lab, ep_cr);
        rot_to_crystal(es_lab, es_cr);
    }

    if (cfg.pol_mode == PolarizationMode::GoniometerLinear) {
        n_pol = 1;
        double a = cfg.light_pol_alpha_deg * DEG2RAD;
        double ca = std::cos(a), sa = std::sin(a);
        for (int i = 0; i < 3; ++i) eps1[i] = c64(ca * ep_cr[i] + sa * es_cr[i], 0.0);
    } else if (cfg.pol_mode == PolarizationMode::Unpolarized) {
        n_pol = 2;
        for (int i = 0; i < 3; ++i) {
            eps1[i] = c64(ep_cr[i], 0.0);
            eps2[i] = c64(es_cr[i], 0.0);
        }
    } else if (cfg.pol_mode == PolarizationMode::CircularPlus) {
        n_pol = 1;
        constexpr double inv_rt2 = 0.70710678118654752440;
        for (int i = 0; i < 3; ++i) eps1[i] = c64(inv_rt2 * ep_cr[i], inv_rt2 * es_cr[i]);
    } else {
        n_pol = 1;
        constexpr double inv_rt2 = 0.70710678118654752440;
        for (int i = 0; i < 3; ++i) eps1[i] = c64(inv_rt2 * ep_cr[i], -inv_rt2 * es_cr[i]);
    }
}

/// Evaluates the Snell refraction solid-angle & velocity flux Jacobian:
///   J_Snell(theta_ext) = (cos(theta_ext) / cos(theta_int)) * (E_ext / (E_ext + V_snell))
/// matching EDAC `scan_PD` (F. J. Garcia de Abajo et al., PRB 63, 075404 (2001)).
/// Note that J_Snell cancels identically in the anisotropy chi = (I - I0) / I0.
inline double compute_snell_jacobian(double theta_ext_rad,
                                     double cos_int,
                                     double E_ext_eV,
                                     double V_snell_eV) noexcept {
    if (E_ext_eV <= 0.0 || (E_ext_eV + V_snell_eV) <= 0.0 || cos_int <= 1e-15) return 0.0;
    double cos_ext = std::cos(theta_ext_rad);
    if (cos_ext <= 0.0) return 0.0;
    return (cos_ext / cos_int) * (E_ext_eV / (E_ext_eV + V_snell_eV));
}

/// Surface escape depth (A) with optional C^\infty softplus smoothing around z_surf.
/// When tau_A <= 0.0, preserves exact hard clamp max(z_surf - z_a, 0.0).
inline double compute_surface_depth(double z_surf, double z_a, double tau_A) noexcept {
    double diff = z_surf - z_a;
    if (tau_A <= 0.0) {
        return (diff > 0.0) ? diff : 0.0;
    }
    if (diff > 0.0) {
        return diff + tau_A * std::log1p(std::exp(-diff / tau_A));
    }
    return tau_A * std::log1p(std::exp(diff / tau_A));
}

/// Exact derivative d(-depth) / d(z_a) = +sigmoid((z_surf - z_a) / tau_A) when tau_A > 0,
/// or (z_surf > z_a ? 1.0 : 0.0) when tau_A <= 0.0.
inline double compute_surface_depth_neg_deriv_za(double z_surf, double z_a, double tau_A) noexcept {
    double diff = z_surf - z_a;
    if (tau_A <= 0.0) {
        return (diff > 0.0) ? 1.0 : 0.0;
    }
    double x = diff / tau_A;
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    double ex = std::exp(x);
    return ex / (1.0 + ex);
}

/// Evaluates angular dipole transition matrix A_dip[(m_i + l_c) * q_rhs + nu] =
///   \int Y_{l_f(nu), m_f(nu)}^* (eps . r_hat) Y_{l_c, m_i} dOmega.
inline void compute_angular_dipole_matrix(int l_c, const c64 eps[3], c64* A_dip_out) noexcept {
    int q_rhs = dipole_rhs_count(l_c);
    int n_mi = 2 * l_c + 1;
    constexpr double inv_rt2 = 0.70710678118654752440;

    c64 e_sph[3];
    e_sph[0] = c64(eps[0].real() - eps[1].imag(), eps[0].imag() + eps[1].real()) * inv_rt2;
    e_sph[1] = eps[2];
    e_sph[2] = c64(-eps[0].real() - eps[1].imag(), -eps[0].imag() + eps[1].real()) * inv_rt2;

    double pref = std::sqrt(FOUR_PI / 3.0);
    for (int im = 0; im < n_mi; ++im) {
        int m_i = im - l_c;
        for (int nu = 0; nu < q_rhs; ++nu) {
            int l_f = 0, m_f = 0;
            dipole_col_to_lm(l_c, nu, l_f, m_f);
            c64 sum(0.0, 0.0);
            for (int p = -1; p <= 1; ++p) {
                double g = math::gaunt_coeff(l_f, m_f, l_c, m_i, 1, p);
                if (g != 0.0) sum += e_sph[p + 1] * (pref * g);
            }
            A_dip_out[im * q_rhs + nu] = sum;
        }
    }
}

// ============================================================================
// 1D Smooth Quantum Barrier, Forward/Reciprocity Post, & Domain Averaging (src/core/post.cpp)
// ============================================================================

/// Solves 1D quantum transmission & reflection amplitudes (t_bar, r_bar) across
/// the surface potential barrier (SharpSnell, JenningsImage, or SmoothDFT) at
/// normal kinetic energy E_perp_ext = E_ext * cos^2(theta_ext).
/// Returns complex transmission factor (magnitude ~1 above barrier, smooth quantum
/// threshold oscillations near E_ext ~ 0..20 eV, 0 beyond critical angle).
c64 eval_smooth_barrier_1d(double E_ext_eV,
                           double theta_ext_rad,
                           double V0_eV,
                           double V_MT0_eV,
                           const PostConfig& cfg,
                           const DftGridData* dft = nullptr,
                           c64* reflection_out = nullptr);

/// Constructs the M_det reciprocity source columns P [n_dim x M_det] (row-major):
///   P[(atom, L), d] = t_bar(d) * exp(-i k_r k_int(d) . R_a) * exp(-depth_a / (2*imfp*cos theta_int))
///                              * (-i)^{l+1} * Y_L(k_int(d))
void build_reciprocity_rhs(const ClusterSpec& cluster,
                           const std::vector<int>& atom_lmax,
                           const std::vector<int>& atom_offset,
                           const TMatrixTable& tmat,
                           int energy_idx,
                           const DetectorGrid& grid,
                           const PostConfig& cfg,
                           const DftGridData* dft,
                           c64* P_out,
                           std::vector<c64>* barrier_trans_out = nullptr);

/// Forward far-field detector evaluation from solved outgoing wave C_total [n_dim x q_rhs].
PostResult eval_post_forward(const ClusterSpec& cluster,
                             const InitialStateSpec& init_state,
                             const std::vector<int>& atom_lmax,
                             const std::vector<int>& atom_offset,
                             const TMatrixTable& tmat,
                             int energy_idx,
                             const c64* C_total,
                             int q_rhs,
                             const DetectorGrid& grid,
                             const PostConfig& cfg,
                             const c64* C_direct = nullptr,
                             const DftGridData* dft = nullptr);

/// Reciprocity far-field detector evaluation from solved adjoint-transpose vectors
/// W [n_dim x M_det] solving (I - (G^0)^T T) W = P. Simultaneously contracts against
/// ALL emitters / LCAO centers in C0_per_emitter (each [n_dim x q_rhs] or sparse emitter rows).
PostResult eval_post_reciprocity(const ClusterSpec& cluster,
                                 const InitialStateSpec& init_state,
                                 const std::vector<int>& atom_lmax,
                                 const std::vector<int>& atom_offset,
                                 const TMatrixTable& tmat,
                                 int energy_idx,
                                 const c64* W_reciprocity,
                                 const DetectorGrid& grid,
                                 const PostConfig& cfg,
                                 const DftGridData* dft = nullptr);

/// Incoherent rotational / mirror domain averaging in detector angle space.
/// Each entry in domain_rotations is a 3x3 orthogonal matrix (row-major [9]).
PostResult apply_symmetry_domain_average(const DetectorGrid& grid,
                                         const PostResult& single_domain,
                                         const std::vector<std::array<double, 9>>& domain_rotations);

/// Exact algebraic transpose W_cone^T g of Gaussian angular cone smoothing in apply_cone_smoothing_post.
std::vector<double> apply_cone_smoothing_adjoint(const DetectorGrid& grid,
                                                 double cone_sigma_deg,
                                                 const std::vector<uint8_t>& valid,
                                                 const std::vector<double>& grad_out);

/// Exact algebraic transpose P_m^T g of rotational/mirror domain averaging in apply_symmetry_domain_average.
std::vector<double> apply_symmetry_domain_average_adjoint(
    const DetectorGrid& grid,
    const std::vector<std::array<double, 9>>& domain_rotations,
    const std::vector<double>& grad_out);

/// Identifies surface-free atoms (1) vs bulk-covered atoms (0) matching post.cpp's I_FREE predicate.
std::vector<uint8_t> compute_surface_free_atoms_mask(const ClusterSpec& cluster);

/// Evaluates CSKZ2J smooth surface-enhanced far-field Debye-Waller factor exp(-arg).
double eval_cskz2j_farfield_dw_value(double k_r,
                                     double u2_3d,
                                     double cos_je,
                                     double k_z_hat,
                                     double u_ae_z,
                                     uint8_t is_surface_free,
                                     double r_sj = 1.0) noexcept;

} // namespace korringa
