#ifndef TARIS_MPSE_HPP
#define TARIS_MPSE_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace taris::mt {
struct MuffinTinModel;
}  // namespace taris::mt

namespace taris::mpse {

constexpr size_t kMaxPoles = 256;
constexpr double kXkStar = 2.7583057392117916;
constexpr double kWtStar = 2.7380814585075077;
constexpr double kDefaultRsEmptyCutoff = 30.0;

enum class DispersionMode : int {
    Lundqvist = 0,
    Quadratic = 1,
    PennSpa = 2,
    PennFpa = 3,
};

enum class ScalingMode : int {
    KasShift = 0,
    Uniform = 1,
};

enum class EvalMode : int {
    Chebyshev = 0,
    Analytic = 1,
};

enum class ElfFitMethod : int {
    KasEqualArea = 0,
    NnlsLorentz = 1,
};

struct MpseConfig {
    DispersionMode dispersion = DispersionMode::Lundqvist;
    ScalingMode scaling = ScalingMode::KasShift;
    EvalMode eval_mode = EvalMode::Chebyshev;
    bool onshell_dyson = false;
    double rs_empty_cutoff_bohr = kDefaultRsEmptyCutoff;
    double cheb_tol_ry = 1.0e-12;
    double atomic_density_bohr3 = 0.0;  /* <= 0 means auto (Voronoi / STP table) */
};

struct MpseDiagnostics {
    size_t n_poles = 0;
    double omega_p_ref_ry = 0.0;
    double rs_ref_bohr = 0.0;
    double gap_ry = 0.0;
    double f_sum_ratio = 1.0;
    double kk_ps_sum = 0.0;
    double bethe_mean_exc_ry = 0.0;
    double elf_l2_rel_err = 0.0;
};

struct PoleSet {
    std::vector<double> omega_ry;   /* > 0, sorted ascending */
    std::vector<double> gamma_ry;   /* >= 0 */
    std::vector<double> weight;     /* > 0, normalized sum = 1 */
    std::vector<double> gap_norm;   /* cached N_j(E_g) normalization on [E_g, inf) */
    double omega_p_ref_ry = 0.0;    /* macroscopic bulk f-sum plasma frequency (Ry) */
    double rs_ref_bohr = 0.0;       /* corresponding Wigner-Seitz radius (Bohr) */
    double gap_ry = 0.0;            /* band gap E_g >= 0 (Ry) */
    MpseDiagnostics diag{};
    uint64_t hash = 0;
};

struct SelfEnergyPoint {
    double re_ry = 0.0;             /* Total Re Sigma_xc (DH exchange + correlation), Ry */
    double re_ex_ry = 0.0;          /* Bare Dirac-Hara exchange, Ry */
    double re_corr_ry = 0.0;        /* Correlation Re Sigma_c, Ry */
    double im_mag_ry = 0.0;         /* Non-negative |Im Sigma_c|, Ry */
    double z_qp = 1.0;              /* Quasiparticle renormalization Z(E) */
};

/* Multi-panel adaptive 1D Chebyshev table over u = ln(r_s) for a fixed energy E.
 * Stores total correlation + exchange Re Sigma and Im Sigma magnitude smoothly
 * across [rs_min, min(rs_max, rs_cut)], plus linear-in-density dilute scales. */
struct MpseEnergyTable {
    static constexpr int kMaxPanels = 8;
    static constexpr int kMaxDeg = 24;

    double e_above_ef_ry = 0.0;
    double rs_min = 0.0;
    double rs_max = 0.0;
    double rs_cut = kDefaultRsEmptyCutoff;
    double u_min = 0.0;
    double u_max = 0.0;
    int rel_mode = 0;
    bool real_only = false;
    int n_panels = 0;

    double u_edges[kMaxPanels + 1] = {};
    int deg_re[kMaxPanels] = {};
    int deg_im[kMaxPanels] = {};
    bool sqrt_left[kMaxPanels] = {};   /* sqrt(u - u0) stretch on panel */
    bool sqrt_right[kMaxPanels] = {};  /* sqrt(u1 - u) stretch on panel */
    double c_re[kMaxPanels][kMaxDeg] = {};
    double c_im[kMaxPanels][kMaxDeg] = {};

    /* Precomputed dilute-limit correlation scales at rs = rs_cut (exact n(r)/n_cut decay). */
    double dilute_re_corr_scale = 0.0;
    double dilute_im_scale = 0.0;
};

/* Offline-generated universal 2D Chebyshev table symbols (src/core/mpse_cheb2d_data.cpp). */
namespace cheb2d {
extern const int kNBands;
extern const int kSqrtBandIdx;
extern const int kNU;
extern const int kNV;
extern const int kNTail;
extern const int kNDilute;
extern const double kXkStar;
extern const double kWtStar;
extern const double kWtMin;
extern const double kWtMax;
extern const double kXkmMax;
extern const double kCoulombHoleC;
extern const double kWtEdges[];
extern const int kBandPatchOffsets[];
extern const int kBandNPatches[];
extern const double kTailCoeffs[];
extern const double kDiluteCoeffs[];
extern const double kPatchCoeffs[];
}  // namespace cheb2d

/* Pure helper math (cancellation-free, atomic units) */
double hl_alpha();
double rs_to_ef_ry(double rs_bohr);
double rs_to_wp_ry(double rs_bohr);
double wp_ry_to_rs(double wp_ry);
double lundqvist_wt_max(double xk, double xkm);
double lundqvist_xc_of_wt(double wt);

/* Bare Dirac-Hara exchange (Ry), cancellation-free */
double eval_dirac_hara_ex_ry(double rs_bohr, double xk, double xkm);

/* Universal single-pole Lundqvist correlation kernel */
double eval_spp_universal_im_viete(double xk, double xkm, double wt);
double eval_spp_universal_re_cheb2d(double xk, double xkm, double wt);
double eval_spp_universal_re_analytic(double xk, double xkm, double wt);

/* Pole-set construction, validation, ELF fitting & 3-tier Voronoi auto-generator */
int create_pole_set(
    size_t n_poles,
    const double* omega_ry,
    const double* gamma_ry,
    const double* weight,
    double omega_p_ref_ry,
    double gap_ry,
    PoleSet& out_poles);

int fit_poles_from_elf(
    size_t n_grid,
    const double* omega_ry,
    const double* elf,
    double omega_p_ref_ry,
    double gap_ry,
    size_t n_poles,
    ElfFitMethod method,
    bool broaden_poles,
    double min_gamma_ry,
    bool enforce_fsum,
    PoleSet& out_poles);

double estimate_atomic_volume_bohr3(
    const mt::MuffinTinModel& mt,
    double explicit_atomic_density_bohr3);

int build_auto_poles_from_mt(
    const mt::MuffinTinModel& mt,
    double atomic_density_bohr3,
    double gap_ry,
    size_t n_poles,
    PoleSet& out_poles);

/* Pointwise causal B-SPP / Quadratic / Penn-SPA / Penn-FPA evaluation */
SelfEnergyPoint eval_mpse_point(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_bohr,
    double rs_int_bohr,
    double e_above_ef_ry,
    int rel_mode,
    bool real_only = false,
    double* out_pole_re_ry = nullptr,
    double* out_pole_im_mag_ry = nullptr);

/* Fixed-k off-shell retarded self-energy Sigma_R(k_bohr, E_tot_ry) for E < E_F and E > E_F */
void eval_mpse_offshell(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_bohr,
    double rs_int_bohr,
    double k_bohr,
    double e_tot_ry,
    double* out_re_ry,
    double* out_im_mag_ry);

/* Level-1 adaptive 1D Chebyshev table build & Level-2 O(1)-in-Np radial evaluation */
MpseEnergyTable build_mpse_energy_table(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_int_bohr,
    double e_above_ef_ry,
    double rs_min,
    double rs_max,
    int rel_mode,
    bool real_only = false);

/* Parallel OpenMP batch builder (compiled with host C++20 -O3 -march=native -fopenmp) */
std::vector<MpseEnergyTable> build_mpse_energy_tables(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_int_bohr,
    const double* energies_above_ef_ry,
    size_t n_e,
    double rs_min,
    double rs_max,
    int rel_mode,
    bool real_only = false);

void eval_mpse_table_fast(
    const MpseEnergyTable& tbl,
    double rs_bohr,
    double* out_re_ry,
    double* out_im_mag_ry);

/* Helper hash for cache keys (64-bit FNV-1a over canonical pole + config fields) */
uint64_t hash_mpse_key(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_int_bohr,
    double rs_min,
    double rs_max,
    int rel_mode,
    bool real_only,
    size_t n_energies,
    const double* energies_ry);

}  // namespace taris::mpse

#endif /* TARIS_MPSE_HPP */
