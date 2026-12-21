#ifndef TARIS_MUFFINTIN_HPP
#define TARIS_MUFFINTIN_HPP

#include "taris/atomic.hpp"

#include <string>
#include <vector>

namespace taris::mt {

enum class XcType : int {
    XAlphaReal = 0,
    DiracHaraReal = 1,
    HedinLundqvistReal = 2,
    DiracHaraComplex = 3,
    HedinLundqvistComplex = 4,
    MpseComplex = 5,
    MpseReal = 6,
    PennComplex = 7,
};

struct SiteSpec {
    int z;
    double x_bohr;
    double y_bohr;
    double z_bohr;
    bool is_absorber;
    double ionicity;
    bool charge_relaxation;
    std::string core_hole;
    double r_mt_override_bohr; /* <= 0 means compute automatically */
    double core_hole_fraction = 1.0; /* fractional hole in [0, 1] */
    double overlap_override = -1.0;  /* < 0 means use cluster radius_overlapping */
};

struct PrototypePotential {
    int proto_index;
    int z;
    bool is_absorber;
    int species_index;
    double r_mt_bohr;
    double r_ws_bohr;
    double v0_coul_plus_x_ry;       /* Static interstitial v_cons estimate (Ry) */
    std::vector<double> r;          /* Radial mesh (Bohr) */
    std::vector<double> rho_rad;    /* 4*pi*r^2*rho(r) after Mattheiss superposition */
    std::vector<double> v_coul_ry;  /* Coulomb potential after Mattheiss superposition (Ry) */
};

struct MuffinTinModel {
    XcType xc;
    double alpha_xalpha;
    double radius_overlapping;
    double hydrogen_radius_bohr;
    double v_cons_ry;       /* Interstitial Coulomb + static exchange baseline (Ry) */
    double rho_int;         /* Interstitial electron density (electrons / Bohr^3) */
    double rs_int;          /* Interstitial Wigner-Seitz parameter (Bohr) */
    double ef_tr_ry;        /* Interstitial Fermi energy reference (Ry) */
    std::vector<int> atom_to_proto;
    std::vector<int> site_z;
    std::vector<double> site_x_bohr;
    std::vector<double> site_y_bohr;
    std::vector<double> site_z_bohr;
    std::vector<atomic::AtomSolution> species_atoms;
    std::vector<PrototypePotential> prototypes;
};

/**
 * Evaluate optical exchange-correlation / Hedin-Lundqvist self-energy (Ry) at
 * Wigner-Seitz parameter r_s (Bohr) and kinetic energy above Fermi level e_above_ef_ry (Ry).
 * Note: out_im_mag_ry >= 0 is the non-negative absorption magnitude |Im Sigma|.
 */
void eval_exchange_correlation(
    XcType xc,
    double rs,
    double e_above_ef_ry,
    double alpha_xalpha,
    double* out_re_ry,
    double* out_im_mag_ry);

/**
 * Exact closed-form imaginary part (absorption magnitude >= 0, Ry) of the
 * single-pole Hedin-Lundqvist plasmon-pole self-energy.
 */
double eval_hl_imag_analytic(double rs, double e_above_ef_ry);

/**
 * Per-energy Chebyshev table for Re Sigma_HL(rs, E) on [rs_min, rs_max].
 * When the plasmon-threshold cusp rs_c lies inside (rs_min, rs_max), the
 * table splits at u_c = ln(rs_c) with quadratic stretching u = u_c -/+ s^2,
 * making Re Sigma_HL smooth to < 1e-6 Ry with <= 72 exact evaluations.
 */
struct HlEnergyTable {
    static constexpr int kMaxCoeffs = 48;
    double e_above_ef_ry = 0.0;
    double rs_min = 0.0;
    double rs_max = 0.0;
    double u_min = 0.0;
    double u_max = 0.0;
    bool has_cusp = false;
    double u_cusp = 0.0;
    int n_left = 0;
    double s_left_max = 0.0;
    double c_left[kMaxCoeffs] = {};
    int n_right = 0;
    double s_right_max = 0.0;
    double c_right[kMaxCoeffs] = {};
};

HlEnergyTable build_hl_energy_table(double e_above_ef_ry, double rs_min, double rs_max);
double eval_hl_real_fast(const HlEnergyTable& tbl, double rs);

/**
 * Perform exact Mattheiss Lowdin alpha_0 spherical average of radial table f(s)
 * centered at distance d_ij onto target radial grid r_target:
 *   f_avg(r) = (1 / (2 r d)) * int_{|d-r|}^{d+r} s * f(s) ds   (if is_rho_rad == false)
 *   rho_rad_avg(r) = (r / (2 d)) * int_{|d-r|}^{d+r} (rho_rad(s) / s) ds  (if is_rho_rad == true).
 */
void lowdin_spherical_average(
    const std::vector<double>& r_src,
    const std::vector<double>& f_src,
    double d_bohr,
    const std::vector<double>& r_dst,
    bool is_rho_rad,
    std::vector<double>& out_add);

MuffinTinModel build_muffintin_model(
    const std::vector<SiteSpec>& sites,
    XcType xc,
    double radius_overlapping,
    double hydrogen_radius_bohr,
    double alpha_xalpha,
    int* out_err);

MuffinTinModel build_muffintin_model_ex(
    const std::vector<SiteSpec>& sites,
    XcType xc,
    double radius_overlapping,
    double hydrogen_radius_bohr,
    double alpha_xalpha,
    int backend,
    int precision,
    int* out_backend_used,
    int* out_precision_used,
    double* out_gpu_ms,
    double* out_peak_vram_mb,
    int* out_err,
    int mt_mode = 0,
    bool use_prototypes = true,
    double proto_tol_bohr = 1e-4);

}  // namespace taris::mt

#endif /* TARIS_MUFFINTIN_HPP */
