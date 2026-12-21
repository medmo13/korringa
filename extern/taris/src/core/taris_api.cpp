#include "taris/taris.h"
#include "taris/atomic.hpp"
#include "taris/continuum.hpp"
#include "taris/gpu.hpp"
#include "taris/mpse.hpp"
#include "taris/muffintin.hpp"
#include "taris/radial_integrals.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <mutex>
#include <new>

struct taris_atom_s {
    taris::atomic::AtomSolution sol;
};

struct taris_mt_s {
    taris::mt::MuffinTinModel model;
    mutable std::once_flag auto_poles_once;
    mutable taris::mpse::PoleSet auto_poles_cache;
    mutable int auto_poles_err = 0;

    explicit taris_mt_s(taris::mt::MuffinTinModel&& m) : model(std::move(m)) {}
};

struct taris_poles_s {
    taris::mpse::PoleSet poles;
};

struct taris_tmat_s {
    taris::cont::TMatrixSolution sol;
    mutable std::mutex device_mtx;
    mutable taris::gpu::TMatrixDeviceCache* device_cache = nullptr;

    explicit taris_tmat_s(taris::cont::TMatrixSolution&& s) : sol(std::move(s)) {}
};

struct taris_rad_s {
    taris::rad::RadialIntegralsSolution sol;
};

namespace taris::detail {
int spherical_bessel_jy_impl(
    double x, int lmax, double* out_j, double* out_y, double* out_dj, double* out_dy);
int complex_bessel_jy_impl(
    double z_re, double z_im, int lmax,
    double* out_j_re, double* out_j_im, double* out_y_re, double* out_y_im,
    double* out_dj_re, double* out_dj_im, double* out_dy_re, double* out_dy_im);
int square_well_phase_shifts_impl(
    double k_au, double v_well_ry, double radius_bohr, int lmax, double* out_delta);
int radial_phase_shifts_nr_impl(
    double k_au, size_t nr, const double* r_bohr, const double* v_ry, int lmax, double* out_delta);
}  // namespace taris::detail

extern "C" {

const char* taris_version_string(void) {
#ifdef TARIS_VERSION_STRING
    return TARIS_VERSION_STRING;
#else
    return "0.1.0";
#endif
}

int taris_spherical_bessel_jy(
    double x,
    int lmax,
    double* out_j,
    double* out_y,
    double* out_dj,
    double* out_dy) {
    return taris::detail::spherical_bessel_jy_impl(x, lmax, out_j, out_y, out_dj, out_dy);
}

int taris_complex_bessel_jy(
    double z_re,
    double z_im,
    int lmax,
    double* out_j_re,
    double* out_j_im,
    double* out_y_re,
    double* out_y_im,
    double* out_dj_re,
    double* out_dj_im,
    double* out_dy_re,
    double* out_dy_im) {
    return taris::detail::complex_bessel_jy_impl(
        z_re, z_im, lmax,
        out_j_re, out_j_im, out_y_re, out_y_im,
        out_dj_re, out_dj_im, out_dy_re, out_dy_im);
}

int taris_square_well_phase_shifts(
    double k_au,
    double v_well_ry,
    double radius_bohr,
    int lmax,
    double* out_delta) {
    return taris::detail::square_well_phase_shifts_impl(
        k_au, v_well_ry, radius_bohr, lmax, out_delta);
}

void taris_phase_to_tmatrix(
    size_t n,
    const double* delta_re,
    const double* delta_im,
    double* out_t_re,
    double* out_t_im) {
    if (!delta_re || !out_t_re || !out_t_im) {
        return;
    }
    const std::complex<double> i_unit(0.0, 1.0);
    for (size_t idx = 0; idx < n; ++idx) {
        const double dr = delta_re[idx];
        const double di = delta_im ? delta_im[idx] : 0.0;
        const std::complex<double> delta(dr, di);
        const std::complex<double> t = (std::exp(2.0 * i_unit * delta) - 1.0) / (2.0 * i_unit);
        out_t_re[idx] = t.real();
        out_t_im[idx] = t.imag();
    }
}

double taris_unitarity_residual(
    size_t n,
    const double* t_re,
    const double* t_im) {
    if (!t_re || !t_im) {
        return 0.0;
    }
    double max_res = 0.0;
    for (size_t idx = 0; idx < n; ++idx) {
        const double tr = t_re[idx];
        const double ti = t_im[idx];
        const double mag2 = tr * tr + ti * ti;
        max_res = std::max(max_res, std::abs(ti - mag2));
    }
    return max_res;
}

int taris_radial_phase_shifts_nr(
    double k_au,
    size_t nr,
    const double* r_bohr,
    const double* v_ry,
    int lmax,
    double* out_delta) {
    return taris::detail::radial_phase_shifts_nr_impl(k_au, nr, r_bohr, v_ry, lmax, out_delta);
}

int taris_atomic_z_from_symbol(const char* symbol) {
    return taris::atomic::symbol_to_z(symbol);
}

const char* taris_atomic_symbol_from_z(int z) {
    return taris::atomic::z_to_symbol(z);
}

taris_atom_t* taris_solve_atom(
    int z,
    const char* core_hole,
    int charge_relaxation,
    double ionicity,
    int relativistic,
    double alpha_xalpha,
    int* out_err) {
    return taris_solve_atom_ex(
        z, core_hole, 1.0, charge_relaxation, ionicity, relativistic, alpha_xalpha, out_err);
}

taris_atom_t* taris_solve_atom_ex(
    int z,
    const char* core_hole,
    double core_hole_fraction,
    int charge_relaxation,
    double ionicity,
    int relativistic,
    double alpha_xalpha,
    int* out_err) {
    int err = 0;
    auto sol = taris::atomic::solve_atomic_scf(
        z, core_hole, charge_relaxation != 0, ionicity, relativistic != 0,
        alpha_xalpha, &err, core_hole_fraction);
    if (out_err) *out_err = err;
    if (err != 0) {
        return nullptr;
    }
    auto* handle = new (std::nothrow) taris_atom_t{std::move(sol)};
    if (!handle && out_err) *out_err = -1;
    return handle;
}

void taris_free_atom(taris_atom_t* atom) {
    delete atom;
}

int taris_atom_z(const taris_atom_t* atom) { return atom ? atom->sol.z : -1; }
int taris_atom_converged(const taris_atom_t* atom) { return (atom && atom->sol.converged) ? 1 : 0; }
int taris_atom_iterations(const taris_atom_t* atom) { return atom ? atom->sol.iterations : 0; }
double taris_atom_residual(const taris_atom_t* atom) { return atom ? atom->sol.max_dv_residual : 0.0; }
double taris_atom_total_electrons(const taris_atom_t* atom) { return atom ? atom->sol.total_charge : 0.0; }

size_t taris_atom_nr(const taris_atom_t* atom) { return atom ? atom->sol.r.size() : 0; }
const double* taris_atom_r_ptr(const taris_atom_t* atom) { return atom ? atom->sol.r.data() : nullptr; }
const double* taris_atom_rho_rad_ptr(const taris_atom_t* atom) { return atom ? atom->sol.rho_rad.data() : nullptr; }
const double* taris_atom_v_coul_ry_ptr(const taris_atom_t* atom) { return atom ? atom->sol.v_coul_ry.data() : nullptr; }
const double* taris_atom_v_total_ry_ptr(const taris_atom_t* atom) { return atom ? atom->sol.v_total_ry.data() : nullptr; }

size_t taris_atom_n_orbitals(const taris_atom_t* atom) { return atom ? atom->sol.orbitals.size() : 0; }

int taris_atom_orbital_meta(
    const taris_atom_t* atom,
    size_t idx,
    int* out_n,
    int* out_l,
    int* out_kappa,
    double* out_occ,
    double* out_eigenvalue_ry) {
    if (!atom || idx >= atom->sol.orbitals.size()) return 1;
    const auto& orb = atom->sol.orbitals[idx];
    if (out_n) *out_n = orb.n;
    if (out_l) *out_l = orb.l;
    if (out_kappa) *out_kappa = orb.kappa;
    if (out_occ) *out_occ = orb.occupation;
    if (out_eigenvalue_ry) *out_eigenvalue_ry = orb.eigenvalue_ry;
    return 0;
}

const double* taris_atom_orbital_p_ptr(const taris_atom_t* atom, size_t idx) {
    if (!atom || idx >= atom->sol.orbitals.size()) return nullptr;
    return atom->sol.orbitals[idx].p.data();
}

const double* taris_atom_orbital_q_ptr(const taris_atom_t* atom, size_t idx) {
    if (!atom || idx >= atom->sol.orbitals.size()) return nullptr;
    return atom->sol.orbitals[idx].q.data();
}

void taris_eval_xc(
    int xc_mode,
    double rs_bohr,
    double e_above_ef_ry,
    double alpha_xalpha,
    double* out_re_ry,
    double* out_im_mag_ry) {
    taris::mt::eval_exchange_correlation(
        static_cast<taris::mt::XcType>(xc_mode),
        rs_bohr,
        e_above_ef_ry,
        alpha_xalpha,
        out_re_ry,
        out_im_mag_ry);
}

void taris_lowdin_average(
    size_t n_src,
    const double* r_src,
    const double* f_src,
    double d_bohr,
    size_t n_dst,
    const double* r_dst,
    int is_rho_rad,
    double* out_avg) {
    if (!r_src || !f_src || !r_dst || !out_avg || n_src == 0 || n_dst == 0) return;
    std::vector<double> r_s(r_src, r_src + n_src);
    std::vector<double> f_s(f_src, f_src + n_src);
    std::vector<double> r_d(r_dst, r_dst + n_dst);
    std::vector<double> out(n_dst, 0.0);
    taris::mt::lowdin_spherical_average(r_s, f_s, d_bohr, r_d, is_rho_rad != 0, out);
    std::copy(out.begin(), out.end(), out_avg);
}

taris_mt_t* taris_build_muffintin(
    size_t n_atoms,
    const int* z,
    const double* x_bohr,
    const double* y_bohr,
    const double* z_bohr,
    const int* is_absorber,
    const double* ionicity,
    const int* charge_relaxation,
    const char* const* core_hole_labels,
    const double* r_mt_override,
    int xc_mode,
    double radius_overlapping,
    double hydrogen_radius_bohr,
    double alpha_xalpha,
    int* out_err) {
    return taris_build_muffintin_ex(
        n_atoms, z, x_bohr, y_bohr, z_bohr, is_absorber, ionicity,
        charge_relaxation, core_hole_labels, r_mt_override, xc_mode,
        radius_overlapping, hydrogen_radius_bohr, alpha_xalpha,
        TARIS_BACKEND_CPU, TARIS_PREC_FP64, nullptr, out_err);
}

taris_mt_t* taris_build_muffintin_ex(
    size_t n_atoms,
    const int* z,
    const double* x_bohr,
    const double* y_bohr,
    const double* z_bohr,
    const int* is_absorber,
    const double* ionicity,
    const int* charge_relaxation,
    const char* const* core_hole_labels,
    const double* r_mt_override,
    int xc_mode,
    double radius_overlapping,
    double hydrogen_radius_bohr,
    double alpha_xalpha,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err) {
    return taris_build_muffintin_v2(
        n_atoms, z, x_bohr, y_bohr, z_bohr, is_absorber, ionicity, charge_relaxation,
        core_hole_labels, nullptr, r_mt_override, nullptr, xc_mode, TARIS_MT_NORMAN,
        radius_overlapping, hydrogen_radius_bohr, alpha_xalpha, 1, 1e-4,
        backend, precision, out_tel, out_err);
}

taris_mt_t* taris_build_muffintin_v2(
    size_t n_atoms,
    const int* z,
    const double* x_bohr,
    const double* y_bohr,
    const double* z_bohr,
    const int* is_absorber,
    const double* ionicity,
    const int* charge_relaxation,
    const char* const* core_hole_labels,
    const double* core_hole_fraction,
    const double* r_mt_override,
    const double* overlap_override,
    int xc_mode,
    int mt_mode,
    double radius_overlapping,
    double hydrogen_radius_bohr,
    double alpha_xalpha,
    int use_prototypes,
    double proto_tol_bohr,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err) {
    if (out_tel) std::memset(out_tel, 0, sizeof(*out_tel));
    if (n_atoms == 0 || !z || !x_bohr || !y_bohr || !z_bohr) {
        if (out_err) *out_err = 1;
        return nullptr;
    }
    std::vector<taris::mt::SiteSpec> sites(n_atoms);
    for (size_t i = 0; i < n_atoms; ++i) {
        sites[i].z = z[i];
        sites[i].x_bohr = x_bohr[i];
        sites[i].y_bohr = y_bohr[i];
        sites[i].z_bohr = z_bohr[i];
        sites[i].is_absorber = is_absorber ? (is_absorber[i] != 0) : (i == 0);
        sites[i].ionicity = ionicity ? ionicity[i] : 0.0;
        sites[i].charge_relaxation = charge_relaxation ? (charge_relaxation[i] != 0) : true;
        if (core_hole_labels && core_hole_labels[i] && core_hole_labels[i][0] != '\0') {
            sites[i].core_hole = core_hole_labels[i];
        }
        sites[i].core_hole_fraction = core_hole_fraction ? core_hole_fraction[i] : 1.0;
        sites[i].r_mt_override_bohr = r_mt_override ? r_mt_override[i] : 0.0;
        sites[i].overlap_override = overlap_override ? overlap_override[i] : -1.0;
    }
    if (xc_mode < 0 || xc_mode > 7 ||
        mt_mode < 0 || mt_mode > 3 ||
        backend < 0 || backend > 2 ||
        precision < 0 || precision > 3) {
        if (out_err) *out_err = 1;
        return nullptr;
    }
    int err = 0;
    int be_used = 0, prec_used = precision;
    double gpu_ms = 0.0, peak_vram_mb = 0.0;
    auto model = taris::mt::build_muffintin_model_ex(
        sites,
        static_cast<taris::mt::XcType>(xc_mode),
        radius_overlapping,
        hydrogen_radius_bohr,
        alpha_xalpha,
        backend,
        precision,
        &be_used,
        &prec_used,
        &gpu_ms,
        &peak_vram_mb,
        &err,
        mt_mode,
        use_prototypes != 0,
        proto_tol_bohr);
    if (out_err) *out_err = err;
    if (err != 0) return nullptr;
    if (out_tel) {
        out_tel->backend_used = be_used;
        out_tel->precision_used = prec_used;
        out_tel->mt_gpu_ms = gpu_ms;
        out_tel->peak_vram_mb = peak_vram_mb;
    }
    auto* handle = new (std::nothrow) taris_mt_t(std::move(model));
    if (!handle && out_err) *out_err = -1;
    return handle;
}

void taris_free_muffintin(taris_mt_t* mt) {
    delete mt;
}

size_t taris_mt_n_atoms(const taris_mt_t* mt) { return mt ? mt->model.atom_to_proto.size() : 0; }
size_t taris_mt_n_prototypes(const taris_mt_t* mt) { return mt ? mt->model.prototypes.size() : 0; }
int taris_mt_atom_to_proto(const taris_mt_t* mt, size_t atom_idx) {
    if (!mt || atom_idx >= mt->model.atom_to_proto.size()) return -1;
    return mt->model.atom_to_proto[atom_idx];
}
double taris_mt_v_cons_ry(const taris_mt_t* mt) { return mt ? mt->model.v_cons_ry : 0.0; }
double taris_mt_rho_int(const taris_mt_t* mt) { return mt ? mt->model.rho_int : 0.0; }
double taris_mt_rs_int(const taris_mt_t* mt) { return mt ? mt->model.rs_int : 0.0; }
double taris_mt_ef_tr_ry(const taris_mt_t* mt) { return mt ? mt->model.ef_tr_ry : 0.0; }

int taris_mt_proto_z(const taris_mt_t* mt, size_t proto_idx) {
    if (!mt || proto_idx >= mt->model.prototypes.size()) return -1;
    return mt->model.prototypes[proto_idx].z;
}
double taris_mt_proto_r_mt(const taris_mt_t* mt, size_t proto_idx) {
    if (!mt || proto_idx >= mt->model.prototypes.size()) return 0.0;
    return mt->model.prototypes[proto_idx].r_mt_bohr;
}
double taris_mt_proto_r_ws(const taris_mt_t* mt, size_t proto_idx) {
    if (!mt || proto_idx >= mt->model.prototypes.size()) return 0.0;
    return mt->model.prototypes[proto_idx].r_ws_bohr;
}
size_t taris_mt_proto_nr(const taris_mt_t* mt, size_t proto_idx) {
    if (!mt || proto_idx >= mt->model.prototypes.size()) return 0;
    return mt->model.prototypes[proto_idx].r.size();
}
const double* taris_mt_proto_r_ptr(const taris_mt_t* mt, size_t proto_idx) {
    if (!mt || proto_idx >= mt->model.prototypes.size()) return nullptr;
    return mt->model.prototypes[proto_idx].r.data();
}
const double* taris_mt_proto_rho_rad_ptr(const taris_mt_t* mt, size_t proto_idx) {
    if (!mt || proto_idx >= mt->model.prototypes.size()) return nullptr;
    return mt->model.prototypes[proto_idx].rho_rad.data();
}
const double* taris_mt_proto_v_coul_ry_ptr(const taris_mt_t* mt, size_t proto_idx) {
    if (!mt || proto_idx >= mt->model.prototypes.size()) return nullptr;
    return mt->model.prototypes[proto_idx].v_coul_ry.data();
}

int taris_mt_eval_proto_potential(
    const taris_mt_t* mt,
    size_t proto_idx,
    double e_kin_ry,
    double gamma_ry,
    double* out_v_re_ry,
    double* out_v_im_mag_ry,
    double* out_v0_re_ry,
    double* out_v0_im_mag_ry) {
    return taris_mt_eval_proto_potential_v2(
        mt, proto_idx, e_kin_ry, gamma_ry, nullptr, nullptr,
        out_v_re_ry, out_v_im_mag_ry, out_v0_re_ry, out_v0_im_mag_ry);
}

taris_tmat_t* taris_compute_tmatrix(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    int rel_mode,
    int lmax_mode,
    int imposed_lmax,
    int max_tl,
    double tl_threshold,
    double gamma_ry,
    int* out_err) {
    return taris_compute_tmatrix_ex(
        mt, n_energies, energies_ry, rel_mode, lmax_mode, imposed_lmax,
        max_tl, tl_threshold, gamma_ry, TARIS_BACKEND_CPU, TARIS_PREC_FP64,
        nullptr, out_err);
}

taris_tmat_t* taris_compute_tmatrix_ex(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    int rel_mode,
    int lmax_mode,
    int imposed_lmax,
    int max_tl,
    double tl_threshold,
    double gamma_ry,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err) {
    return taris_compute_tmatrix_imfp(
        mt, n_energies, energies_ry, rel_mode, lmax_mode, imposed_lmax,
        max_tl, tl_threshold, gamma_ry, nullptr, backend, precision, out_tel, out_err);
}

taris_tmat_t* taris_compute_tmatrix_imfp(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    int rel_mode,
    int lmax_mode,
    int imposed_lmax,
    int max_tl,
    double tl_threshold,
    double gamma_ry,
    const double* imfp_override_bohr,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err) {
    return taris_compute_tmatrix_v2(
        mt, n_energies, energies_ry, rel_mode, lmax_mode, imposed_lmax,
        max_tl, tl_threshold, gamma_ry, imfp_override_bohr,
        0.0, 0, 14, backend, precision, out_tel, out_err);
}

taris_tmat_t* taris_compute_tmatrix_v2(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    int rel_mode,
    int lmax_mode,
    int imposed_lmax,
    int max_tl,
    double tl_threshold,
    double gamma_ry,
    const double* imfp_override_bohr,
    double v0_shift_ry,
    int real_phases_only,
    int l_promote_cutoff,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err) {
    if (out_tel) std::memset(out_tel, 0, sizeof(*out_tel));
    if (!mt || n_energies == 0 || !energies_ry ||
        rel_mode < 0 || rel_mode > 2 ||
        lmax_mode < 0 || lmax_mode > 2 ||
        backend < 0 || backend > 2 ||
        precision < 0 || precision > 3) {
        if (out_err) *out_err = 1;
        return nullptr;
    }
    taris::cont::ContinuumOptions opt{};
    opt.mode = static_cast<taris::cont::RelativisticMode>(rel_mode);
    opt.lmax_mode = static_cast<taris::cont::LmaxMode>(lmax_mode);
    opt.imposed_lmax = imposed_lmax;
    opt.max_tl = max_tl;
    opt.tl_threshold = tl_threshold;
    opt.gamma_ry = gamma_ry;
    if (imfp_override_bohr) {
        opt.imfp_override_bohr.assign(imfp_override_bohr, imfp_override_bohr + n_energies);
    }
    opt.v0_shift_ry = v0_shift_ry;
    opt.real_phases_only = (real_phases_only != 0);
    opt.l_promote_cutoff = l_promote_cutoff;

    std::vector<double> e_vec(energies_ry, energies_ry + n_energies);
    int err = 0;
    int be_used = 0, prec_used = precision, promoted = 0;
    double gpu_ms = 0.0, peak_vram_mb = 0.0, max_u = 0.0;
    auto sol = taris::cont::compute_tmatrix_ex(
        mt->model, e_vec, opt, backend, precision,
        &be_used, &prec_used, &promoted, &gpu_ms, &peak_vram_mb, &max_u, &err);
    if (out_err) *out_err = err;
    if (err != 0) return nullptr;
    if (out_tel) {
        out_tel->backend_used = be_used;
        out_tel->precision_used = prec_used;
        out_tel->promoted_l_count = promoted;
        out_tel->cont_gpu_ms = gpu_ms;
        out_tel->peak_vram_mb = peak_vram_mb;
        out_tel->max_unitarity_err = max_u;
    }
    auto* handle = new (std::nothrow) taris_tmat_t(std::move(sol));
    if (!handle && out_err) *out_err = -1;
    return handle;
}

void taris_free_tmatrix(taris_tmat_t* tm) {
    if (!tm) return;
    taris::gpu::free_tmatrix_device_cache(tm->device_cache);
    delete tm;
}

int taris_tmat_n_energies(const taris_tmat_t* tm) { return tm ? tm->sol.n_energies : 0; }
int taris_tmat_n_prototypes(const taris_tmat_t* tm) { return tm ? tm->sol.n_prototypes : 0; }
int taris_tmat_max_l_global(const taris_tmat_t* tm) { return tm ? tm->sol.max_l_global : 0; }
int taris_tmat_rel_mode(const taris_tmat_t* tm) { return tm ? static_cast<int>(tm->sol.options.mode) : 0; }

void taris_tmat_k_eff(const taris_tmat_t* tm, int energy_idx, double* out_re, double* out_im) {
    if (!tm || energy_idx < 0 || energy_idx >= tm->sol.n_energies) return;
    const auto& k = tm->sol.k_eff_per_energy[static_cast<size_t>(energy_idx)];
    if (out_re) *out_re = k.real();
    if (out_im) *out_im = k.imag();
}

void taris_tmat_v0_ry(const taris_tmat_t* tm, int energy_idx, double* out_re, double* out_im) {
    if (!tm || energy_idx < 0 || energy_idx >= tm->sol.n_energies) return;
    const auto& v0 = tm->sol.v0_ry_per_energy[static_cast<size_t>(energy_idx)];
    if (out_re) *out_re = v0.real();
    if (out_im) *out_im = v0.imag();
}

int taris_tmat_entry_lmax(const taris_tmat_t* tm, int energy_idx, int proto_idx) {
    if (!tm || energy_idx < 0 || energy_idx >= tm->sol.n_energies ||
        proto_idx < 0 || proto_idx >= tm->sol.n_prototypes) {
        return -1;
    }
    const size_t idx = static_cast<size_t>(energy_idx) * static_cast<size_t>(tm->sol.n_prototypes) +
                       static_cast<size_t>(proto_idx);
    return tm->sol.table[idx].lmax_used;
}

int taris_tmat_get_entry(
    const taris_tmat_t* tm,
    int energy_idx,
    int proto_idx,
    double* out_t_re,
    double* out_t_im,
    double* out_t_minus_re,
    double* out_t_minus_im,
    double* out_delta_re,
    double* out_delta_im) {
    if (!tm || energy_idx < 0 || energy_idx >= tm->sol.n_energies ||
        proto_idx < 0 || proto_idx >= tm->sol.n_prototypes) {
        return 1;
    }
    const size_t idx = static_cast<size_t>(energy_idx) * static_cast<size_t>(tm->sol.n_prototypes) +
                       static_cast<size_t>(proto_idx);
    const auto& entry = tm->sol.table[idx];
    for (size_t l = 0; l < entry.channels.size(); ++l) {
        const auto& ch = entry.channels[l];
        if (out_t_re) out_t_re[l] = ch.t.real();
        if (out_t_im) out_t_im[l] = ch.t.imag();
        if (out_t_minus_re) out_t_minus_re[l] = ch.t_minus.real();
        if (out_t_minus_im) out_t_minus_im[l] = ch.t_minus.imag();
        if (out_delta_re) out_delta_re[l] = ch.delta.real();
        if (out_delta_im) out_delta_im[l] = ch.delta.imag();
    }
    return 0;
}

taris_rad_t* taris_compute_radial_integrals(
    const taris_mt_t* mt,
    const taris_tmat_t* tm,
    int absorber_proto_idx,
    const char* core_hole_label,
    int spectroscopy,
    int* out_err) {
    if (!mt || !tm || spectroscopy < 0 || spectroscopy > 4) {
        if (out_err) *out_err = 1;
        return nullptr;
    }
    int err = 0;
    auto sol = taris::rad::compute_radial_integrals(
        mt->model, tm->sol, absorber_proto_idx, core_hole_label,
        static_cast<taris::rad::SpectroscopyType>(spectroscopy), &err);
    if (out_err) *out_err = err;
    if (err != 0) return nullptr;
    auto* handle = new (std::nothrow) taris_rad_t{std::move(sol)};
    if (!handle && out_err) *out_err = -1;
    return handle;
}

void taris_free_radial_integrals(taris_rad_t* rad) {
    delete rad;
}

int taris_rad_n_energies(const taris_rad_t* rad) { return rad ? rad->sol.n_energies : 0; }
int taris_rad_n0(const taris_rad_t* rad) { return rad ? rad->sol.core_hole.n : 0; }
int taris_rad_l0(const taris_rad_t* rad) { return rad ? rad->sol.core_hole.l : 0; }

int taris_rad_get_energy(
    const taris_rad_t* rad,
    int energy_idx,
    int so_branch,
    double* out_e1_re,
    double* out_e1_im,
    double* out_e2_re,
    double* out_e2_im) {
    if (!rad || energy_idx < 0 || energy_idx >= rad->sol.n_energies) return 1;
    if ((out_e1_re == nullptr) != (out_e1_im == nullptr) ||
        (out_e2_re == nullptr) != (out_e2_im == nullptr)) {
        return 2;
    }
    const auto& em = rad->sol.entries[static_cast<size_t>(energy_idx)];
    const bool use_so = (so_branch != 0);
    if (out_e1_re && out_e1_im) {
        const auto d0 = use_so ? em.e1_minus_so : em.e1_minus;
        const auto d1 = use_so ? em.e1_plus_so  : em.e1_plus;
        out_e1_re[0] = d0.real(); out_e1_im[0] = d0.imag();
        out_e1_re[1] = d1.real(); out_e1_im[1] = d1.imag();
    }
    if (out_e2_re && out_e2_im) {
        const auto q0 = use_so ? em.e2_m2_so : em.e2_m2;
        const auto q1 = use_so ? em.e2_0_so  : em.e2_0;
        const auto q2 = use_so ? em.e2_p2_so : em.e2_p2;
        out_e2_re[0] = q0.real(); out_e2_im[0] = q0.imag();
        out_e2_re[1] = q1.real(); out_e2_im[1] = q1.imag();
        out_e2_re[2] = q2.real(); out_e2_im[2] = q2.imag();
    }
    return 0;
}

int taris_solve_custom_continuum(
    size_t nr,
    const double* r_bohr,
    double r_mt_bohr,
    int z_cusp,
    const double* v_re_ry,
    const double* v_im_mag_ry,
    double e_tot_ry,
    double v0_re_ry,
    double v0_im_mag_ry,
    int rel_mode,
    int lmax,
    int rad_l_target,
    const double* bound_p,
    const double* bound_q,
    double* out_k_re,
    double* out_k_im,
    double* out_t_re,
    double* out_t_im,
    double* out_t_minus_re,
    double* out_t_minus_im,
    double* out_delta_re,
    double* out_delta_im,
    double* out_delta_minus_re,
    double* out_delta_minus_im,
    double* out_e1_re,
    double* out_e1_im) {
    std::complex<double> k_eff(0.0, 0.0), e1(0.0, 0.0);
    std::complex<double>* e1_ptr = (out_e1_re && out_e1_im) ? &e1 : nullptr;
    const int rc = taris::cont::solve_custom_potential_continuum(
        nr, r_bohr, r_mt_bohr, z_cusp, v_re_ry, v_im_mag_ry,
        e_tot_ry, v0_re_ry, v0_im_mag_ry,
        static_cast<taris::cont::RelativisticMode>(rel_mode), lmax,
        rad_l_target, bound_p, bound_q,
        &k_eff,
        out_t_re, out_t_im, out_t_minus_re, out_t_minus_im,
        out_delta_re, out_delta_im, out_delta_minus_re, out_delta_minus_im,
        e1_ptr);
    if (out_k_re) *out_k_re = k_eff.real();
    if (out_k_im) *out_k_im = k_eff.imag();
    if (out_e1_re) *out_e1_re = e1.real();
    if (out_e1_im) *out_e1_im = e1.imag();
    return rc;
}

int taris_gpu_available(void) {
    return taris::gpu::is_available() ? 1 : 0;
}

int taris_gpu_device_info(
    char* out_name,
    size_t name_cap,
    int* out_sm_major,
    int* out_sm_minor,
    double* out_vram_mb) {
    std::string name;
    int maj = 0, min = 0;
    double vram = 0.0;
    if (!taris::gpu::get_device_info(name, maj, min, vram)) {
        if (out_name && name_cap > 0) out_name[0] = '\0';
        if (out_sm_major) *out_sm_major = 0;
        if (out_sm_minor) *out_sm_minor = 0;
        if (out_vram_mb) *out_vram_mb = 0.0;
        return 1;
    }
    if (out_name && name_cap > 0) {
        std::strncpy(out_name, name.c_str(), name_cap - 1);
        out_name[name_cap - 1] = '\0';
    }
    if (out_sm_major) *out_sm_major = maj;
    if (out_sm_minor) *out_sm_minor = min;
    if (out_vram_mb) *out_vram_mb = vram;
    return 0;
}

size_t taris_mt_total_proto_nr(const taris_mt_t* mt) {
    if (!mt) return 0;
    size_t total = 0;
    for (const auto& proto : mt->model.prototypes) {
        total += proto.r.size();
    }
    return total;
}

int taris_mt_unpack_bulk(
    const taris_mt_t* mt,
    int64_t* out_atom_to_proto,
    int* out_proto_z,
    double* out_proto_r_mt,
    double* out_proto_r_ws,
    size_t* out_proto_nr,
    size_t* out_proto_offsets,
    double* out_r_bohr,
    double* out_rho_rad,
    double* out_v_coul_ry) {
    if (!mt) return 1;
    const auto& a2p = mt->model.atom_to_proto;
    if (out_atom_to_proto) {
        const size_t n_atoms = a2p.size();
        for (size_t i = 0; i < n_atoms; ++i) {
            out_atom_to_proto[i] = static_cast<int64_t>(a2p[i]);
        }
    }
    const auto& protos = mt->model.prototypes;
    const size_t n_proto = protos.size();
    size_t offset = 0;
    if (out_proto_offsets) out_proto_offsets[0] = 0;
    const bool copy_arrays = (out_r_bohr != nullptr) || (out_rho_rad != nullptr) || (out_v_coul_ry != nullptr);
    for (size_t p = 0; p < n_proto; ++p) {
        const auto& proto = protos[p];
        const size_t nr = proto.r.size();
        if (out_proto_z) out_proto_z[p] = proto.z;
        if (out_proto_r_mt) out_proto_r_mt[p] = proto.r_mt_bohr;
        if (out_proto_r_ws) out_proto_r_ws[p] = proto.r_ws_bohr;
        if (out_proto_nr) out_proto_nr[p] = nr;
        if (copy_arrays && nr > 0) {
            const size_t bytes = nr * sizeof(double);
            if (out_r_bohr) std::memcpy(out_r_bohr + offset, proto.r.data(), bytes);
            if (out_rho_rad) std::memcpy(out_rho_rad + offset, proto.rho_rad.data(), bytes);
            if (out_v_coul_ry) std::memcpy(out_v_coul_ry + offset, proto.v_coul_ry.data(), bytes);
        }
        offset += nr;
        if (out_proto_offsets) out_proto_offsets[p + 1] = offset;
    }
    return 0;
}

int taris_tmatrix_unpack_bulk(
    const taris_tmat_t* tm,
    int stride,
    double* out_k_eff_re,
    double* out_k_eff_im,
    double* out_v0_re,
    double* out_v0_im,
    int* out_lmax_used,
    double* out_t_re,
    double* out_t_im,
    double* out_t_minus_re,
    double* out_t_minus_im,
    double* out_delta_re,
    double* out_delta_im,
    double* out_delta_minus_re,
    double* out_delta_minus_im) {
    if (!tm) return 1;
    const auto& sol = tm->sol;
    const int n_e = sol.n_energies;
    const int n_p = sol.n_prototypes;
    const bool want_ch =
        out_t_re || out_t_im || out_t_minus_re || out_t_minus_im ||
        out_delta_re || out_delta_im || out_delta_minus_re || out_delta_minus_im;
    if (want_ch && stride < (sol.max_l_global + 1)) {
        return 1;
    }
    if (out_k_eff_re || out_k_eff_im) {
        for (int ie = 0; ie < n_e; ++ie) {
            const auto& k = sol.k_eff_per_energy[static_cast<size_t>(ie)];
            if (out_k_eff_re) out_k_eff_re[ie] = k.real();
            if (out_k_eff_im) out_k_eff_im[ie] = k.imag();
        }
    }
    if (out_v0_re || out_v0_im) {
        for (int ie = 0; ie < n_e; ++ie) {
            const auto& v0 = sol.v0_ry_per_energy[static_cast<size_t>(ie)];
            if (out_v0_re) out_v0_re[ie] = v0.real();
            if (out_v0_im) out_v0_im[ie] = v0.imag();
        }
    }
    if (!out_lmax_used && !want_ch) {
        return 0;
    }
    const size_t n_entries = static_cast<size_t>(n_e) * static_cast<size_t>(n_p);
    const size_t ustride = want_ch ? static_cast<size_t>(stride) : 0;
    for (size_t idx = 0; idx < n_entries; ++idx) {
        const auto& entry = sol.table[idx];
        if (out_lmax_used) out_lmax_used[idx] = entry.lmax_used;
        if (want_ch) {
            const size_t n_ch = entry.channels.size();
            if (n_ch > ustride) return 1;
            const size_t base = idx * ustride;
            for (size_t l = 0; l < n_ch; ++l) {
                const auto& ch = entry.channels[l];
                const size_t pos = base + l;
                if (out_t_re) out_t_re[pos] = ch.t.real();
                if (out_t_im) out_t_im[pos] = ch.t.imag();
                if (out_t_minus_re) out_t_minus_re[pos] = ch.t_minus.real();
                if (out_t_minus_im) out_t_minus_im[pos] = ch.t_minus.imag();
                if (out_delta_re) out_delta_re[pos] = ch.delta.real();
                if (out_delta_im) out_delta_im[pos] = ch.delta.imag();
                if (out_delta_minus_re) out_delta_minus_re[pos] = ch.delta_minus.real();
                if (out_delta_minus_im) out_delta_minus_im[pos] = ch.delta_minus.imag();
            }
            if (n_ch < ustride) {
                const size_t pad = ustride - n_ch;
                const size_t tail = base + n_ch;
                if (out_t_re) std::fill_n(out_t_re + tail, pad, 0.0);
                if (out_t_im) std::fill_n(out_t_im + tail, pad, 0.0);
                if (out_t_minus_re) std::fill_n(out_t_minus_re + tail, pad, 0.0);
                if (out_t_minus_im) std::fill_n(out_t_minus_im + tail, pad, 0.0);
                if (out_delta_re) std::fill_n(out_delta_re + tail, pad, 0.0);
                if (out_delta_im) std::fill_n(out_delta_im + tail, pad, 0.0);
                if (out_delta_minus_re) std::fill_n(out_delta_minus_re + tail, pad, 0.0);
                if (out_delta_minus_im) std::fill_n(out_delta_minus_im + tail, pad, 0.0);
            }
        }
    }
    return 0;
}

int taris_tmatrix_get_device_ptrs(
    const taris_tmat_t* tm,
    taris_tmat_device_view_t* out_view) {
    if (!tm || !out_view) return 1;
    *out_view = taris_tmat_device_view_t{};
    std::lock_guard<std::mutex> lock(tm->device_mtx);
    return taris::gpu::get_tmatrix_device_ptrs(tm->sol, tm->device_cache, out_view);
}

/* =========================================================================
 * v0.2.0 Many-Pole GW (MPSE), Optical ELF & Self-Energy C23 ABI
 * ========================================================================= */

namespace {

int parse_mpse_config(const taris_mpse_config_t* in, taris::mpse::MpseConfig& out, int xc_hint = -1) {
    out = taris::mpse::MpseConfig{};
    if (xc_hint == TARIS_XC_PENN_COMPLEX) {
        out.dispersion = taris::mpse::DispersionMode::PennFpa;
    }
    if (!in) return 0;
    if (in->struct_size < sizeof(taris_mpse_config_t)) return 1;
    if (in->dispersion_mode < 0 || in->dispersion_mode > 3) return 1;
    if (in->scaling_mode < 0 || in->scaling_mode > 1) return 1;
    if (in->eval_mode < 0 || in->eval_mode > 1) return 1;
    if (!std::isfinite(in->rs_empty_cutoff_bohr) || in->rs_empty_cutoff_bohr <= 0.0) return 1;
    if (!std::isfinite(in->cheb_tol_ry) || in->cheb_tol_ry <= 0.0) return 1;
    if (!std::isfinite(in->atomic_density_bohr3)) return 1;
    if (xc_hint == TARIS_XC_PENN_COMPLEX && in->dispersion_mode != TARIS_DISP_PENN_FPA) {
        return 1;
    }
    out.dispersion = static_cast<taris::mpse::DispersionMode>(in->dispersion_mode);
    out.scaling = static_cast<taris::mpse::ScalingMode>(in->scaling_mode);
    out.eval_mode = static_cast<taris::mpse::EvalMode>(in->eval_mode);
    out.onshell_dyson = (in->onshell_dyson != 0);
    out.rs_empty_cutoff_bohr = in->rs_empty_cutoff_bohr;
    out.cheb_tol_ry = in->cheb_tol_ry;
    out.atomic_density_bohr3 = in->atomic_density_bohr3;
    return 0;
}

const taris::mpse::PoleSet* get_or_build_mt_auto_poles(const taris_mt_t* mt, int* out_err) {
    if (!mt) {
        if (out_err) *out_err = 1;
        return nullptr;
    }
    std::call_once(mt->auto_poles_once, [&]() {
        mt->auto_poles_err = taris::mpse::build_auto_poles_from_mt(
            mt->model, 0.0, 0.0, 16, mt->auto_poles_cache);
    });
    if (out_err) *out_err = mt->auto_poles_err;
    return (mt->auto_poles_err == 0) ? &mt->auto_poles_cache : nullptr;
}

void fill_diag(const taris::mpse::MpseDiagnostics& d, taris_poles_diagnostics_t* out) {
    if (!out) return;
    out->n_poles = d.n_poles;
    out->omega_p_ref_ry = d.omega_p_ref_ry;
    out->rs_ref_bohr = d.rs_ref_bohr;
    out->gap_ry = d.gap_ry;
    out->f_sum_ratio = d.f_sum_ratio;
    out->kk_ps_sum = d.kk_ps_sum;
    out->bethe_mean_exc_ry = d.bethe_mean_exc_ry;
    out->elf_l2_rel_err = d.elf_l2_rel_err;
}

}  // namespace

void taris_mpse_config_default(taris_mpse_config_t* out_cfg) {
    if (!out_cfg) return;
    out_cfg->struct_size = sizeof(taris_mpse_config_t);
    out_cfg->dispersion_mode = TARIS_DISP_LUNDQVIST;
    out_cfg->scaling_mode = TARIS_MPSE_SCALE_KAS_SHIFT;
    out_cfg->eval_mode = TARIS_MPSE_EVAL_CHEB;
    out_cfg->onshell_dyson = 0;
    out_cfg->rs_empty_cutoff_bohr = taris::mpse::kDefaultRsEmptyCutoff;
    out_cfg->cheb_tol_ry = 1.0e-12;
    out_cfg->atomic_density_bohr3 = 0.0;
}

void taris_tmat_options_default(taris_tmat_options_t* out_opt) {
    if (!out_opt) return;
    out_opt->struct_size = sizeof(taris_tmat_options_t);
    out_opt->rel_mode = TARIS_REL_SR;
    out_opt->lmax_mode = TARIS_LMAX_TRUE_KE;
    out_opt->imposed_lmax = 15;
    out_opt->max_tl = 40;
    out_opt->tl_threshold = 1.0e-4;
    out_opt->gamma_ry = 0.0;
    out_opt->imfp_override_bohr = nullptr;
    out_opt->v0_shift_ry = 0.0;
    out_opt->real_phases_only = 0;
    out_opt->l_promote_cutoff = 14;
    out_opt->backend = TARIS_BACKEND_CPU;
    out_opt->precision = TARIS_PREC_FP64;
    out_opt->poles_override = nullptr;
    out_opt->mpse_override = nullptr;
}

taris_poles_t* taris_poles_create(
    size_t n_poles,
    const double* omega_ry,
    const double* gamma_ry,
    const double* weight,
    double omega_p_ref_ry,
    double gap_ry,
    int* out_err) {
    taris::mpse::PoleSet ps{};
    const int rc = taris::mpse::create_pole_set(
        n_poles, omega_ry, gamma_ry, weight, omega_p_ref_ry, gap_ry, ps);
    if (out_err) *out_err = rc;
    if (rc != 0) return nullptr;
    auto* h = new (std::nothrow) taris_poles_t{std::move(ps)};
    if (!h && out_err) *out_err = -1;
    return h;
}

taris_poles_t* taris_poles_fit_elf(
    size_t n_grid,
    const double* omega_ry,
    const double* elf,
    double omega_p_ref_ry,
    double gap_ry,
    size_t n_poles,
    int fit_method,
    int broaden_poles,
    double min_gamma_ry,
    int enforce_fsum,
    taris_poles_diagnostics_t* out_diag,
    int* out_err) {
    if (fit_method < 0 || fit_method > 1) {
        if (out_err) *out_err = 1;
        return nullptr;
    }
    taris::mpse::PoleSet ps{};
    const int rc = taris::mpse::fit_poles_from_elf(
        n_grid, omega_ry, elf, omega_p_ref_ry, gap_ry, n_poles,
        static_cast<taris::mpse::ElfFitMethod>(fit_method),
        broaden_poles != 0, min_gamma_ry, enforce_fsum != 0, ps);
    if (out_err) *out_err = rc;
    if (rc != 0) return nullptr;
    fill_diag(ps.diag, out_diag);
    auto* h = new (std::nothrow) taris_poles_t{std::move(ps)};
    if (!h && out_err) *out_err = -1;
    return h;
}

taris_poles_t* taris_poles_auto_from_mt(
    const taris_mt_t* mt,
    double atomic_density_bohr3,
    double gap_ry,
    size_t n_poles,
    taris_poles_diagnostics_t* out_diag,
    int* out_err) {
    if (!mt || !std::isfinite(atomic_density_bohr3) || !std::isfinite(gap_ry) || gap_ry < 0.0) {
        if (out_err) *out_err = 1;
        return nullptr;
    }
    taris::mpse::PoleSet ps{};
    const int rc = taris::mpse::build_auto_poles_from_mt(
        mt->model, atomic_density_bohr3, gap_ry, n_poles, ps);
    if (out_err) *out_err = rc;
    if (rc != 0) return nullptr;
    fill_diag(ps.diag, out_diag);
    auto* h = new (std::nothrow) taris_poles_t{std::move(ps)};
    if (!h && out_err) *out_err = -1;
    return h;
}

void taris_poles_free(taris_poles_t* poles) {
    delete poles;
}

int taris_poles_get_diagnostics(
    const taris_poles_t* poles,
    taris_poles_diagnostics_t* out_diag) {
    if (!poles || !out_diag) return 1;
    fill_diag(poles->poles.diag, out_diag);
    return 0;
}

int taris_poles_unpack(
    const taris_poles_t* poles,
    size_t max_n,
    double* out_omega_ry,
    double* out_gamma_ry,
    double* out_weight,
    double* out_omega_p_ref_ry,
    double* out_gap_ry) {
    if (!poles) return 1;
    const auto& p = poles->poles;
    const size_t n = p.omega_ry.size();
    if ((out_omega_ry || out_gamma_ry || out_weight) && max_n < n) return 1;
    if (out_omega_ry) std::copy(p.omega_ry.begin(), p.omega_ry.end(), out_omega_ry);
    if (out_gamma_ry) std::copy(p.gamma_ry.begin(), p.gamma_ry.end(), out_gamma_ry);
    if (out_weight) std::copy(p.weight.begin(), p.weight.end(), out_weight);
    if (out_omega_p_ref_ry) *out_omega_p_ref_ry = p.omega_p_ref_ry;
    if (out_gap_ry) *out_gap_ry = p.gap_ry;
    return 0;
}

int taris_se_eval_batch(
    const taris_poles_t* poles,
    const taris_mpse_config_t* cfg,
    double rs_bohr,
    double v_cons_ry,
    double ef_tr_ry,
    double v0_shift_ry,
    int rel_mode,
    size_t n_energies,
    const double* energies_ry,
    double* out_re_sigma_ry,
    double* out_im_sigma_mag_ry,
    double* out_lambda_bohr,
    double* out_k_tilde_re_bohr,
    double* out_k_tilde_im_bohr,
    double* out_v0_snell_ry,
    double* out_z_qp,
    double* out_pole_re_ry,
    double* out_pole_im_mag_ry) {
    if (!poles || n_energies == 0 || !energies_ry) return 1;
    if (rel_mode < 0 || rel_mode > 2) return 1;
    if (!std::isfinite(rs_bohr) || rs_bohr <= 0.0 ||
        !std::isfinite(v_cons_ry) || !std::isfinite(ef_tr_ry) || !std::isfinite(v0_shift_ry)) {
        return 1;
    }
    taris::mpse::MpseConfig mcfg{};
    if (parse_mpse_config(cfg, mcfg) != 0) return 1;

    double vx_static = 0.0;
    taris::mt::eval_exchange_correlation(
        taris::mt::XcType::XAlphaReal, rs_bohr, 0.0, 2.0 / 3.0, &vx_static, nullptr);

    const size_t np = poles->poles.omega_ry.size();
    const double c_au = TARIS_SPEED_OF_LIGHT_AU;

    for (size_t ie = 0; ie < n_energies; ++ie) {
        const double e_kin = energies_ry[ie];
        if (!std::isfinite(e_kin)) return 1;
        double* pr = out_pole_re_ry ? (out_pole_re_ry + ie * np) : nullptr;
        double* pi = out_pole_im_mag_ry ? (out_pole_im_mag_ry + ie * np) : nullptr;
        const auto pt = taris::mpse::eval_mpse_point(
            poles->poles, mcfg, rs_bohr, rs_bohr, e_kin, rel_mode, false, pr, pi);
        const double v0_re = (v_cons_ry - vx_static) + pt.re_ry + v0_shift_ry;
        const double e_tot = e_kin + ef_tr_ry;
        const std::complex<double> de_ry(e_tot - v0_re, pt.im_mag_ry);
        std::complex<double> k2 = de_ry;
        if (rel_mode != TARIS_REL_NR) {
            k2 = de_ry * (1.0 + 0.5 * de_ry / (2.0 * c_au * c_au));
        }
        std::complex<double> k = std::sqrt(k2);
        if (k.imag() < 0.0) k = -k;

        if (out_re_sigma_ry) out_re_sigma_ry[ie] = pt.re_ry;
        if (out_im_sigma_mag_ry) out_im_sigma_mag_ry[ie] = pt.im_mag_ry;
        if (out_k_tilde_re_bohr) out_k_tilde_re_bohr[ie] = k.real();
        if (out_k_tilde_im_bohr) out_k_tilde_im_bohr[ie] = k.imag();
        if (out_lambda_bohr) {
            out_lambda_bohr[ie] = (k.imag() > 1e-30) ? (0.5 / k.imag()) : std::numeric_limits<double>::infinity();
        }
        if (out_v0_snell_ry) out_v0_snell_ry[ie] = -v0_re;
        if (out_z_qp) out_z_qp[ie] = pt.z_qp;
    }
    return 0;
}

int taris_se_eval_offshell_ry(
    const taris_poles_t* poles,
    const taris_mpse_config_t* cfg,
    double rs_bohr,
    double k_bohr,
    size_t n_energies,
    const double* e_tot_ry,
    double* out_re_sigma_ry,
    double* out_im_sigma_mag_ry) {
    if (!poles || n_energies == 0 || !e_tot_ry) return 1;
    if (!std::isfinite(rs_bohr) || rs_bohr <= 0.0 || !std::isfinite(k_bohr) || k_bohr <= 0.0) return 1;
    taris::mpse::MpseConfig mcfg{};
    if (parse_mpse_config(cfg, mcfg) != 0) return 1;
    for (size_t i = 0; i < n_energies; ++i) {
        if (!std::isfinite(e_tot_ry[i])) return 1;
        double re = 0.0, im = 0.0;
        taris::mpse::eval_mpse_offshell(
            poles->poles, mcfg, rs_bohr, rs_bohr, k_bohr, e_tot_ry[i],
            out_re_sigma_ry ? &re : nullptr,
            out_im_sigma_mag_ry ? &im : nullptr);
        if (out_re_sigma_ry) out_re_sigma_ry[i] = re;
        if (out_im_sigma_mag_ry) out_im_sigma_mag_ry[i] = im;
    }
    return 0;
}

int taris_mt_query_self_energy(
    const taris_mt_t* mt,
    const taris_poles_t* poles_override,
    const taris_mpse_config_t* mpse_override,
    int rel_mode,
    double gamma_ry,
    double v0_shift_ry,
    size_t n_energies,
    const double* energies_ry,
    double* out_re_sigma_ry,
    double* out_im_sigma_mag_ry,
    double* out_lambda_bohr,
    double* out_k_tilde_re_bohr,
    double* out_k_tilde_im_bohr,
    double* out_v0_snell_ry,
    double* out_z_qp,
    double* out_pole_re_ry,
    double* out_pole_im_mag_ry) {
    if (!mt || n_energies == 0 || !energies_ry || rel_mode < 0 || rel_mode > 2) return 1;
    if (!std::isfinite(gamma_ry) || !std::isfinite(v0_shift_ry)) return 1;
    const bool use_mpse =
        (poles_override != nullptr) ||
        (mt->model.xc >= taris::mt::XcType::MpseComplex);
    taris::mpse::MpseConfig mcfg{};
    if (parse_mpse_config(mpse_override, mcfg, static_cast<int>(mt->model.xc)) != 0) return 1;

    const taris::mpse::PoleSet* ps = nullptr;
    if (use_mpse) {
        if (poles_override) {
            ps = &poles_override->poles;
        } else {
            int perr = 0;
            ps = get_or_build_mt_auto_poles(mt, &perr);
            if (!ps) return perr ? perr : 3;
        }
    }

    double vx_static = 0.0;
    taris::mt::eval_exchange_correlation(
        taris::mt::XcType::XAlphaReal, mt->model.rs_int, 0.0, mt->model.alpha_xalpha, &vx_static, nullptr);
    const double g = std::max(0.0, gamma_ry);
    const double c_au = TARIS_SPEED_OF_LIGHT_AU;
    const bool real_only = (mt->model.xc == taris::mt::XcType::MpseReal);
    const size_t np = ps ? ps->omega_ry.size() : 0;

    for (size_t ie = 0; ie < n_energies; ++ie) {
        const double e_kin = energies_ry[ie];
        if (!std::isfinite(e_kin)) return 1;
        double re_xc = 0.0, im_xc = 0.0, z_qp = 1.0;
        if (ps) {
            double* pr = out_pole_re_ry ? (out_pole_re_ry + ie * np) : nullptr;
            double* pi = out_pole_im_mag_ry ? (out_pole_im_mag_ry + ie * np) : nullptr;
            const auto pt = taris::mpse::eval_mpse_point(
                *ps, mcfg, mt->model.rs_int, mt->model.rs_int, e_kin, rel_mode, real_only, pr, pi);
            re_xc = pt.re_ry;
            im_xc = pt.im_mag_ry;
            z_qp = pt.z_qp;
        } else {
            taris::mt::eval_exchange_correlation(
                mt->model.xc, mt->model.rs_int, e_kin, mt->model.alpha_xalpha, &re_xc, &im_xc);
        }
        const double im_tot = g + im_xc;
        const double v0_re = (mt->model.v_cons_ry - vx_static) + re_xc + v0_shift_ry;
        const double e_tot = e_kin + mt->model.ef_tr_ry;
        const std::complex<double> de_ry(e_tot - v0_re, im_tot);
        std::complex<double> k2 = de_ry;
        if (rel_mode != TARIS_REL_NR) {
            k2 = de_ry * (1.0 + 0.5 * de_ry / (2.0 * c_au * c_au));
        }
        std::complex<double> k = std::sqrt(k2);
        if (k.imag() < 0.0) k = -k;

        if (out_re_sigma_ry) out_re_sigma_ry[ie] = re_xc;
        if (out_im_sigma_mag_ry) out_im_sigma_mag_ry[ie] = im_tot;
        if (out_k_tilde_re_bohr) out_k_tilde_re_bohr[ie] = k.real();
        if (out_k_tilde_im_bohr) out_k_tilde_im_bohr[ie] = k.imag();
        if (out_lambda_bohr) {
            out_lambda_bohr[ie] = (k.imag() > 1e-30) ? (0.5 / k.imag()) : std::numeric_limits<double>::infinity();
        }
        if (out_v0_snell_ry) out_v0_snell_ry[ie] = -v0_re;
        if (out_z_qp) out_z_qp[ie] = z_qp;
    }
    return 0;
}

int taris_mt_eval_proto_potential_v2(
    const taris_mt_t* mt,
    size_t proto_idx,
    double e_kin_ry,
    double gamma_ry,
    const taris_poles_t* poles_override,
    const taris_mpse_config_t* mpse_override,
    double* out_v_re_ry,
    double* out_v_im_mag_ry,
    double* out_v0_re_ry,
    double* out_v0_im_mag_ry) {
    if (!mt || proto_idx >= mt->model.prototypes.size() || !out_v_re_ry || !out_v_im_mag_ry) {
        return 1;
    }
    if (!std::isfinite(e_kin_ry) || !std::isfinite(gamma_ry)) return 1;
    constexpr double kPi = 3.14159265358979323846;
    const auto& proto = mt->model.prototypes[proto_idx];
    const double gamma = std::max(0.0, gamma_ry);
    const size_t nr = proto.r.size();

    const bool use_mpse =
        (poles_override != nullptr) ||
        (mt->model.xc >= taris::mt::XcType::MpseComplex);
    taris::mpse::MpseConfig mcfg{};
    if (parse_mpse_config(mpse_override, mcfg, static_cast<int>(mt->model.xc)) != 0) return 1;

    const taris::mpse::PoleSet* ps = nullptr;
    taris::mpse::MpseEnergyTable tbl{};
    const bool real_only = (mt->model.xc == taris::mt::XcType::MpseReal);
    if (use_mpse) {
        if (poles_override) {
            ps = &poles_override->poles;
        } else {
            int perr = 0;
            ps = get_or_build_mt_auto_poles(mt, &perr);
            if (!ps) return perr ? perr : 3;
        }
        double rs_min = 1e30, rs_max = 0.0;
        for (size_t i = 0; i < nr; ++i) {
            const double ri = proto.r[i];
            const double rho_i = std::max(1e-30, proto.rho_rad[i] / (4.0 * kPi * ri * ri));
            const double rs_i = std::cbrt(3.0 / (4.0 * kPi * rho_i));
            rs_min = std::min(rs_min, rs_i);
            rs_max = std::max(rs_max, rs_i);
        }
        tbl = taris::mpse::build_mpse_energy_table(
            *ps, mcfg, mt->model.rs_int, e_kin_ry, rs_min, rs_max, TARIS_REL_SR, real_only);
    }

    for (size_t i = 0; i < nr; ++i) {
        const double ri = proto.r[i];
        const double rho_i = std::max(1e-30, proto.rho_rad[i] / (4.0 * kPi * ri * ri));
        const double rs_i = std::cbrt(3.0 / (4.0 * kPi * rho_i));
        double vxc_re = 0.0, vxc_im = 0.0;
        if (ps) {
            taris::mpse::eval_mpse_table_fast(tbl, rs_i, &vxc_re, &vxc_im);
        } else {
            taris::mt::eval_exchange_correlation(
                mt->model.xc, rs_i, e_kin_ry, mt->model.alpha_xalpha, &vxc_re, &vxc_im);
        }
        out_v_re_ry[i] = proto.v_coul_ry[i] + vxc_re;
        out_v_im_mag_ry[i] = gamma + vxc_im;
    }

    double v0_re_xc = 0.0, v0_im_xc = 0.0;
    if (ps) {
        const auto pt = taris::mpse::eval_mpse_point(
            *ps, mcfg, mt->model.rs_int, mt->model.rs_int, e_kin_ry, TARIS_REL_SR, real_only);
        v0_re_xc = pt.re_ry;
        v0_im_xc = pt.im_mag_ry;
    } else {
        taris::mt::eval_exchange_correlation(
            mt->model.xc, mt->model.rs_int, e_kin_ry, mt->model.alpha_xalpha, &v0_re_xc, &v0_im_xc);
    }
    double vx_static = 0.0;
    taris::mt::eval_exchange_correlation(
        taris::mt::XcType::XAlphaReal, mt->model.rs_int, 0.0, mt->model.alpha_xalpha, &vx_static, nullptr);

    if (out_v0_re_ry) *out_v0_re_ry = (mt->model.v_cons_ry - vx_static) + v0_re_xc;
    if (out_v0_im_mag_ry) *out_v0_im_mag_ry = gamma + v0_im_xc;
    return 0;
}

taris_tmat_t* taris_compute_tmatrix_v3(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    const taris_tmat_options_t* opts,
    taris_telemetry_t* out_tel,
    int* out_err) {
    if (out_tel) std::memset(out_tel, 0, sizeof(*out_tel));
    if (!mt || n_energies == 0 || !energies_ry || !opts ||
        opts->struct_size < sizeof(taris_tmat_options_t) ||
        opts->rel_mode < 0 || opts->rel_mode > 2 ||
        opts->lmax_mode < 0 || opts->lmax_mode > 2 ||
        opts->backend < 0 || opts->backend > 2 ||
        opts->precision < 0 || opts->precision > 3) {
        if (out_err) *out_err = 1;
        return nullptr;
    }
    taris::mpse::MpseConfig mcfg{};
    if (parse_mpse_config(opts->mpse_override, mcfg, static_cast<int>(mt->model.xc)) != 0) {
        if (out_err) *out_err = 1;
        return nullptr;
    }

    taris::cont::ContinuumOptions opt{};
    opt.mode = static_cast<taris::cont::RelativisticMode>(opts->rel_mode);
    opt.lmax_mode = static_cast<taris::cont::LmaxMode>(opts->lmax_mode);
    opt.imposed_lmax = opts->imposed_lmax;
    opt.max_tl = opts->max_tl;
    opt.tl_threshold = opts->tl_threshold;
    opt.gamma_ry = opts->gamma_ry;
    if (opts->imfp_override_bohr) {
        opt.imfp_override_bohr.assign(opts->imfp_override_bohr, opts->imfp_override_bohr + n_energies);
    }
    opt.v0_shift_ry = opts->v0_shift_ry;
    opt.real_phases_only = (opts->real_phases_only != 0);
    opt.l_promote_cutoff = opts->l_promote_cutoff;
    opt.poles_override = opts->poles_override ? &opts->poles_override->poles : nullptr;
    opt.mpse_override = opts->mpse_override ? &mcfg : nullptr;

    std::vector<double> e_vec(energies_ry, energies_ry + n_energies);
    int err = 0;
    int be_used = 0, prec_used = opts->precision, promoted = 0;
    double gpu_ms = 0.0, peak_vram_mb = 0.0, max_u = 0.0;
    auto sol = taris::cont::compute_tmatrix_ex(
        mt->model, e_vec, opt, opts->backend, opts->precision,
        &be_used, &prec_used, &promoted, &gpu_ms, &peak_vram_mb, &max_u, &err);
    if (out_err) *out_err = err;
    if (err != 0) return nullptr;
    if (out_tel) {
        out_tel->backend_used = be_used;
        out_tel->precision_used = prec_used;
        out_tel->promoted_l_count = promoted;
        out_tel->cont_gpu_ms = gpu_ms;
        out_tel->peak_vram_mb = peak_vram_mb;
        out_tel->max_unitarity_err = max_u;
    }
    auto* handle = new (std::nothrow) taris_tmat_t(std::move(sol));
    if (!handle && out_err) *out_err = -1;
    return handle;
}

}  // extern "C"
