#ifndef TARIS_CONTINUUM_HPP
#define TARIS_CONTINUUM_HPP

#include "taris/muffintin.hpp"

#include <complex>
#include <vector>

namespace taris::mpse {
struct PoleSet;
struct MpseConfig;
}  // namespace taris::mpse

namespace taris::cont {

enum class RelativisticMode : int {
    NR = 0,
    SR = 1,
    SO = 2,
};

enum class LmaxMode : int {
    TrueKe = 0,
    MaxKe = 1,
    Imposed = 2,
};

struct ContinuumOptions {
    RelativisticMode mode = RelativisticMode::SR;
    LmaxMode lmax_mode = LmaxMode::TrueKe;
    int imposed_lmax = 15;
    int max_tl = 40;
    double tl_threshold = 1e-4;
    double gamma_ry = 0.0;
    /* Optional per-energy target inelastic mean free path (Bohr, >0 overrides Im Sigma). */
    std::vector<double> imfp_override_bohr;
    /* Optional rigid inner-potential shift V0 -> V0 + v0_shift_ry (Ry). */
    double v0_shift_ry = 0.0;
    /* Optional real-phase-only truncation: zero Im(delta) -> t = exp(i*Re(delta))*sin(Re(delta)). */
    bool real_phases_only = false;
    /* Mixed-precision GPU centrifugal promotion cutoff for l >= l_promote_cutoff (<0 uses 14). */
    int l_promote_cutoff = 14;
    /* Optional non-owning MPSE overrides (for v0.2.0 immutable taris_mt_t pole sweeps). */
    const mpse::PoleSet* poles_override = nullptr;
    const mpse::MpseConfig* mpse_override = nullptr;
};

struct EnergyChannelResult {
    int l = 0;
    std::complex<double> delta{0.0, 0.0};
    std::complex<double> t{0.0, 0.0};        /* t_plus for SO or spin-averaged t_l for NR/SR */
    std::complex<double> t_minus{0.0, 0.0};  /* j = l - 1/2 for SO (0 for l=0); equals t for NR/SR */
    std::complex<double> delta_minus{0.0, 0.0};
    /* Continuum radial functions on prototype mesh r[0..i_mt], normalized so
     * P_l(R_MT)/R_MT = j_l(k*R_MT) + i * t_l * h_l^+(k*R_MT) */
    std::vector<std::complex<double>> p_plus;
    std::vector<std::complex<double>> q_plus;
    std::vector<std::complex<double>> p_minus;
    std::vector<std::complex<double>> q_minus;
};

struct PrototypeEnergyScattering {
    int proto_idx = 0;
    int energy_idx = 0;
    int lmax_used = 0;
    double e_kin_ry = 0.0;
    std::complex<double> k_eff{0.0, 0.0};
    std::complex<double> v0_ry{0.0, 0.0};
    std::vector<EnergyChannelResult> channels;
};

struct TMatrixSolution {
    ContinuumOptions options;
    int max_l_global = 0;
    std::vector<double> energies_ry;
    std::vector<std::complex<double>> k_eff_per_energy;
    std::vector<std::complex<double>> v0_ry_per_energy;
    std::vector<int> atom_to_proto;
    /* Indexed [energy_idx * n_proto + proto_idx] */
    std::vector<PrototypeEnergyScattering> table;
    int n_energies = 0;
    int n_prototypes = 0;
};

double imfp_bohr_to_vim_ry(
    double e_tot_ry,
    double v0_re_ry,
    double imfp_bohr,
    RelativisticMode mode);

int choose_energy_lmax(
    const mt::PrototypePotential& proto,
    double k_re,
    const ContinuumOptions& opt);

PrototypeEnergyScattering solve_prototype_continuum(
    const mt::MuffinTinModel& mt,
    int proto_idx,
    int energy_idx,
    double e_kin_ry,
    const ContinuumOptions& opt,
    int lmax_override = -1);

TMatrixSolution compute_tmatrix(
    const mt::MuffinTinModel& mt,
    const std::vector<double>& energies_ry,
    const ContinuumOptions& opt,
    int* out_err);

TMatrixSolution compute_tmatrix_ex(
    const mt::MuffinTinModel& mt,
    const std::vector<double>& energies_ry,
    const ContinuumOptions& opt,
    int backend,
    int precision,
    int* out_backend_used,
    int* out_precision_used,
    int* out_promoted_l_count,
    double* out_gpu_ms,
    double* out_peak_vram_mb,
    double* out_max_unitarity_err,
    int* out_err);

int solve_custom_potential_continuum(
    size_t nr,
    const double* r_bohr,
    double r_mt_bohr,
    int z_cusp,
    const double* v_re_ry,
    const double* v_im_mag_ry,
    double e_tot_ry,
    double v0_re_ry,
    double v0_im_mag_ry,
    RelativisticMode mode,
    int lmax,
    int rad_l_target,
    const double* bound_p,
    const double* bound_q,
    std::complex<double>* out_k_eff,
    double* out_t_re,
    double* out_t_im,
    double* out_t_minus_re,
    double* out_t_minus_im,
    double* out_delta_re,
    double* out_delta_im,
    double* out_delta_minus_re,
    double* out_delta_minus_im,
    std::complex<double>* out_e1);

}  // namespace taris::cont

#endif /* TARIS_CONTINUUM_HPP */
