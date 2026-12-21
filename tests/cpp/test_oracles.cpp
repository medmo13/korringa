/**
 * @file test_oracles.cpp
 * @brief Standalone zero-Python, zero-CUDA CTest oracle suite for korringa_core.
 *
 * Verifies:
 *   v0.1.3 Baseline Oracles:
 *     1. CODATA 2018 fundamental constant identities and version macro alignment.
 *     2. StageTimings default initialization of Sprint 1 telemetry fields.
 *     3. Homonuclear dimer analytic single/double-scattering sanity check:
 *        axial Hankel propagator element, finiteness, azimuthal symmetry, and
 *        exact algebraic Forward vs Reciprocity duality.
 *     4. Cohen-Fano homonuclear dimer two-center interference (< 1e-10 vs
 *        closed-form analytic formula for bonding sigma_g and antibonding sigma_u).
 *   v0.4.0 Oracles:
 *     5. Version SSoT ("0.4.0" / KORRINGA_VERSION_STRING) and TMatrixSymmetry / MemorySpace ABI enums.
 *     6. P_smtx = (-1)^{l+m} reciprocity identity on a 3D non-axial cluster &
 *        norm_mode != 2 validation.
 *     7. Bessel-envelope balancing conditioning check at l_max >= 10 and exact
 *        unscaled solution recovery.
 *     8. S_b = Lambda S Lambda FP32 LU equilibration & residual check in DenseLU.
 *     9. SymLDL atom-aligned pivot invariant on variable-block non-uniform
 *        atom_lmax cluster + tmatrix_symmetry enforcement.
 *    10. L >= 29 Risbo/Gaunt FP64 overflow guard + NaN fail-fast check.
 *    11. Integer-lattice offset deduplication (PropagatorConfig::lattice_spacing_A).
 *    12. DWR dual-weighted residual bound (compute_dwr_bound=true, |F - F_hat| == |z^* r|).
 *    13. Subnormal 1e-300 RHS Krylov solve accuracy & finiteness.
 *    14. 2D (+/-1, +/-1) reflection-sector off-sector vanishing (< 1e-13),
 *        Reflection2D vs DenseLU FP64 (< 1e-11), and asymmetric fallback.
 *    15. FRAME_Q pole-free bond rotation vs apply_g0_cpu_f64 (< 1e-13) on axial & non-axial bonds.
 *    16. CBS 35 eV convergence (< 1e-6), estimate_pencil_spectral_radius (< 1e-10),
 *        and multi-atom COCG (cocg_block_atoms=2) vs DenseLU (< 1e-10).
 */

#include "korringa/math_special.hpp"
#include "korringa/post.hpp"
#include "korringa/potential.hpp"
#include "korringa/propagator.hpp"
#include "korringa/solver.hpp"
#include "korringa/solvers_ext.hpp"
#include "korringa/threading_blas.hpp"
#include "korringa/types.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

extern "C" {
void zgeev_(const char* jobvl, const char* jobvr,
            const int* n, korringa::c64* a, const int* lda,
            korringa::c64* w,
            korringa::c64* vl, const int* ldvl,
            korringa::c64* vr, const int* ldvr,
            korringa::c64* work, const int* lwork,
            double* rwork, int* info);
}

namespace {

using korringa::c64;

int g_failures = 0;

void check_true(bool cond, const char* label) {
    if (!cond) {
        std::cerr << "[FAIL] " << label << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << label << "\n";
    }
}

void check_close(double got, double expected, double tol, const char* label) {
    double err = std::abs(got - expected);
    if (!(std::isfinite(got) && std::isfinite(expected) && err <= tol)) {
        std::cerr << std::setprecision(16)
                  << "[FAIL] " << label << ": got=" << got
                  << " expected=" << expected << " err=" << err
                  << " tol=" << tol << "\n";
        ++g_failures;
    } else {
        std::cout << std::scientific << std::setprecision(3)
                  << "[PASS] " << label << " (err=" << err << ")\n"
                  << std::defaultfloat;
    }
}

korringa::ClusterSpec make_homonuclear_dimer(double bond_A, int l_max, double z_surf = 0.0,
                                             double V0_eV = 0.0) {
    korringa::ClusterSpec cl;
    cl.l_max = l_max;
    cl.emitter_index = 0;
    cl.z_surf = z_surf;
    cl.V0_eV = V0_eV;
    cl.temperature_K = 0.0;

    korringa::SpeciesSpec sp;
    sp.z_atomic = 7;
    sp.symbol = "N";
    sp.mass_amu = 14.007;
    sp.debye_temp_K = 0.0;
    sp.u2_3d_A2 = 0.0;
    sp.l_max = l_max;
    cl.species.push_back(sp);

    korringa::AtomSite a0;
    a0.x = 0.0;
    a0.y = 0.0;
    a0.z = 0.0;
    a0.z_atomic = 7;
    a0.species_id = 0;
    a0.l_max = l_max;
    a0.u2_3d_A2 = 0.0;

    korringa::AtomSite a1 = a0;
    a1.z = bond_A;

    cl.atoms.push_back(a0);
    cl.atoms.push_back(a1);
    return cl;
}

korringa::TMatrixTable make_uniform_tmat(const korringa::ClusterSpec& cl,
                                         double energy_ext_eV,
                                         double imfp_A,
                                         const std::vector<c64>& t_per_l) {
    korringa::TMatrixTable tm;
    tm.energies_ext_eV = {energy_ext_eV};
    tm.temperature_K = 0.0;
    tm.n_types = 1;
    tm.l_max = cl.l_max;
    tm.v_mt0_eV = 0.0;
    tm.v0_eV = cl.V0_eV;
    tm.v0_per_energy_eV = {cl.V0_eV};
    tm.k_tilde = {korringa::compute_k_tilde(energy_ext_eV, cl.V0_eV, 0.0, imfp_A)};
    tm.imfp_A = {imfp_A};
    tm.atom_to_type.assign(cl.atoms.size(), 0);
    tm.u2_3d_A2 = {0.0};
    tm.t_bare.assign(static_cast<size_t>(cl.l_max + 1), c64(0.0, 0.0));
    for (int l = 0; l <= cl.l_max && l < static_cast<int>(t_per_l.size()); ++l) {
        tm.t_bare[static_cast<size_t>(l)] = t_per_l[static_cast<size_t>(l)];
    }
    tm.t_thermal = tm.t_bare;
    tm.radial_dipole_minus = {c64(0.0, 0.0)};
    tm.radial_dipole_plus = {c64(1.0, 0.0)};
    return tm;
}

double matrix_frob_cond(int N, std::vector<c64> A_col) {
    double norm_a_sq = 0.0;
    for (const c64& v : A_col) norm_a_sq += std::norm(v);
    double norm_a = std::sqrt(norm_a_sq);

    std::vector<int> ipiv(static_cast<size_t>(N), 0);
    int info = 0;
    korringa::zgetrf_(&N, &N, A_col.data(), &N, ipiv.data(), &info);
    if (info != 0) return std::numeric_limits<double>::infinity();

    std::vector<c64> inv_col(static_cast<size_t>(N) * N, c64(0.0, 0.0));
    for (int i = 0; i < N; ++i) {
        inv_col[static_cast<size_t>(i) * N + i] = c64(1.0, 0.0);
    }
    char trans = 'N';
    korringa::zgetrs_(&trans, &N, &N, A_col.data(), &N, ipiv.data(), inv_col.data(), &N, &info);
    if (info != 0) return std::numeric_limits<double>::infinity();

    double norm_inv_sq = 0.0;
    for (const c64& v : inv_col) norm_inv_sq += std::norm(v);
    return norm_a * std::sqrt(norm_inv_sq);
}

void test_codata_2018_and_version() {
    check_close(korringa::BOHR_A, 0.529177210903, 0.0, "CODATA 2018 BOHR_A exact");
    check_close(korringa::RYDBERG_EV, 13.605693122994, 0.0, "CODATA 2018 RYDBERG_EV exact");
    check_close(korringa::HARTREE_EV, 27.211386245988, 0.0, "CODATA 2018 HARTREE_EV exact");
    check_close(korringa::HARTREE_EV, 2.0 * korringa::RYDBERG_EV, 0.0,
                "CODATA 2018 HARTREE_EV == 2 * RYDBERG_EV");
    check_close(korringa::HBAR2_2ME,
                korringa::RYDBERG_EV * korringa::BOHR_A * korringa::BOHR_A,
                0.0,
                "CODATA 2018 HBAR2_2ME == RYDBERG_EV * BOHR_A^2");
    check_close(korringa::ALPHA_FS, 7.2973525693e-3, 0.0, "CODATA 2018 ALPHA_FS exact");
    check_true(std::string_view(korringa::version()) == std::string_view(KORRINGA_VERSION),
               "korringa::version() matches KORRINGA_VERSION");
}

void test_version_ssot_and_abi_enums() {
    check_true(std::string_view(korringa::version()) == "0.5.0",
               "v0.5.0 SSoT korringa::version() == '0.5.0'");
    check_true(std::string_view(KORRINGA_VERSION) == "0.5.0",
               "v0.5.0 SSoT KORRINGA_VERSION == '0.5.0'");
#ifdef KORRINGA_VERSION_STRING
    check_true(std::string_view(korringa::version()) == std::string_view(KORRINGA_VERSION_STRING),
               "v0.5.0 SSoT korringa::version() == KORRINGA_VERSION_STRING");
    check_true(std::string_view(KORRINGA_VERSION_STRING) == "0.5.0",
               "v0.5.0 generated KORRINGA_VERSION_STRING == '0.5.0'");
    check_true(KORRINGA_ABI_SOVERSION == 0, "v0.5.0 KORRINGA_ABI_SOVERSION == 0");
#endif

    check_true(static_cast<korringa::tmatrix_symmetry_t>(korringa::TMatrixSymmetry::Auto) == -1,
               "TMatrixSymmetry::Auto == -1");
    check_true(static_cast<korringa::tmatrix_symmetry_t>(korringa::TMatrixSymmetry::None) == 0,
               "TMatrixSymmetry::None == 0");
    check_true(
        static_cast<korringa::tmatrix_symmetry_t>(korringa::TMatrixSymmetry::ReciprocalOrbital) == 1,
        "TMatrixSymmetry::ReciprocalOrbital == 1");
    check_true(
        static_cast<korringa::tmatrix_symmetry_t>(korringa::TMatrixSymmetry::ReciprocalKramers) == 2,
        "TMatrixSymmetry::ReciprocalKramers == 2");

    check_true(static_cast<korringa::memory_t>(korringa::MemorySpace::Host) == 0,
               "MemorySpace::Host == 0");
    check_true(static_cast<korringa::memory_t>(korringa::MemorySpace::HostPinned) == 1,
               "MemorySpace::HostPinned == 1");
    check_true(static_cast<korringa::memory_t>(korringa::MemorySpace::Device) == 2,
               "MemorySpace::Device == 2");
}

void test_stage_timings_defaults() {
    korringa::StageTimings st{};
    check_true(st.requested_method == "unknown", "StageTimings.requested_method defaults to 'unknown'");
    check_true(st.device_used == "unknown", "StageTimings.device_used defaults to 'unknown'");
    check_true(st.precision_used == "unknown", "StageTimings.precision_used defaults to 'unknown'");
    check_true(st.fallback_reason.empty(), "StageTimings.fallback_reason defaults empty");
}

void test_dimer_single_double_scattering_and_symmetry() {
    constexpr int l_max = 4;
    constexpr double bond_A = 2.556;
    constexpr double energy_eV = 200.0;
    constexpr double V0_eV = 10.0;
    constexpr double imfp_A = 8.0;

    korringa::ClusterSpec cl = make_homonuclear_dimer(bond_A, l_max, 0.0, V0_eV);
    std::vector<c64> t_l(static_cast<size_t>(l_max + 1));
    for (int l = 0; l <= l_max; ++l) {
        c64 delta(0.35 / static_cast<double>(l + 1), 0.02);
        t_l[static_cast<size_t>(l)] = korringa::delta_to_t(delta);
    }
    korringa::TMatrixTable tm = make_uniform_tmat(cl, energy_eV, imfp_A, t_l);
    const c64 k_tilde = tm.k_tilde[0];

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    prop_cfg.enable_k3_dedup = true;
    auto plan = korringa::build_rtr_plan(cl, k_tilde, prop_cfg, &tm, 0, nullptr);

    // 1. Axial propagator oracle on +z axis: (G^0_{10})_{l0, 00} == (-1)^l * sqrt(2l+1) * h_l^{(1)}(k*R)
    const int n_dim = plan->n_dim;
    const int n_ch = korringa::n_channels(l_max);
    std::vector<c64> x_unit(static_cast<size_t>(n_dim), c64(0.0, 0.0));
    std::vector<c64> y_g0(static_cast<size_t>(n_dim), c64(0.0, 0.0));
    x_unit[0] = c64(1.0, 0.0); // Atom 0, (l=0, m=0)
    korringa::apply_g0_cpu_f64(*plan, x_unit.data(), y_g0.data(), 1, false, false);

    std::vector<c64> h_arr(static_cast<size_t>(l_max + 1));
    korringa::math::sph_hankel1_array(l_max, k_tilde * bond_A, h_arr.data());
    double max_axial_err = 0.0;
    for (int l = 0; l <= l_max; ++l) {
        double sign = (l & 1) ? -1.0 : 1.0;
        c64 expected = sign * std::sqrt(static_cast<double>(2 * l + 1)) * h_arr[static_cast<size_t>(l)];
        c64 got = y_g0[static_cast<size_t>(n_ch + korringa::lm_to_L(l, 0))];
        max_axial_err = std::max(max_axial_err, std::abs(got - expected));
    }
    check_close(max_axial_err, 0.0, 1e-12, "Dimer axial G^0_{10}(l0,00) matches analytic Hankel");

    // 2. Single- and double-scattering finiteness + exact Forward/Reciprocity duality
    std::vector<c64> t_diag(static_cast<size_t>(n_dim), c64(0.0, 0.0));
    for (int a = 0; a < 2; ++a) {
        for (int l = 0; l <= l_max; ++l) {
            for (int m = -l; m <= l; ++m) {
                t_diag[static_cast<size_t>(a * n_ch + korringa::lm_to_L(l, m))] =
                    t_l[static_cast<size_t>(l)];
            }
        }
    }

    // Check algebraic transpose of system matrix: (I - T G^0)^T == I - (G^0)^T T
    std::vector<c64> A_fwd(static_cast<size_t>(n_dim * n_dim), c64(0.0, 0.0));
    std::vector<c64> A_rec(static_cast<size_t>(n_dim * n_dim), c64(0.0, 0.0));
    korringa::assemble_system_matrix_cpu_f64(*plan, t_diag.data(), A_fwd.data(), false);
    korringa::assemble_system_matrix_cpu_f64(*plan, t_diag.data(), A_rec.data(), true);
    double max_trans_err = 0.0;
    bool all_finite = true;
    for (int i = 0; i < n_dim; ++i) {
        for (int j = 0; j < n_dim; ++j) {
            c64 af = A_fwd[static_cast<size_t>(j * n_dim + i)];
            c64 ar = A_rec[static_cast<size_t>(i * n_dim + j)];
            if (!std::isfinite(af.real()) || !std::isfinite(af.imag()) ||
                !std::isfinite(ar.real()) || !std::isfinite(ar.imag())) {
                all_finite = false;
            }
            max_trans_err = std::max(max_trans_err, std::abs(af - ar));
        }
    }
    check_true(all_finite, "Dimer assembled system matrices are finite");
    check_close(max_trans_err, 0.0, 1e-13, "Dimer (I - T G^0)^T == I - (G^0)^T T");

    // Verify Forward == Reciprocity and azimuthal symmetry around z-axis
    korringa::InitialStateSpec init;
    init.n_core = 1;
    init.l_core = 0; // 1s

    korringa::PostConfig post_cfg;
    post_cfg.pol_mode = korringa::PolarizationMode::FixedLinear;
    post_cfg.use_pol_vec = true;
    post_cfg.pol_vec[0] = c64(0.0, 0.0);
    post_cfg.pol_vec[1] = c64(0.0, 0.0);
    post_cfg.pol_vec[2] = c64(1.0, 0.0);
    post_cfg.barrier_model = korringa::BarrierModel::SharpSnell;
    post_cfg.device = korringa::DeviceMode::CPU;

    korringa::DetectorGrid grid;
    grid.theta_ext_deg = {0.0, 25.0, 25.0, 25.0, 50.0};
    grid.phi_ext_deg = {0.0, 0.0, 90.0, 180.0, 37.0};

    korringa::SolverConfig solv_cfg;
    solv_cfg.method = korringa::SolverMethod::DenseLU;
    solv_cfg.precision = korringa::PrecisionMode::FP64;
    solv_cfg.device = korringa::DeviceMode::CPU;
    solv_cfg.thermal_tmatrix = false;

    auto fwd_sol = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, solv_cfg, nullptr, nullptr);
    auto fwd_post = korringa::eval_post_forward(
        cl, init, plan->atom_lmax, plan->atom_offset, tm, 0,
        fwd_sol.C_total.data(), fwd_sol.q_rhs, grid, post_cfg,
        fwd_sol.C_direct.data(), nullptr);

    std::vector<c64> P_rhs(static_cast<size_t>(n_dim * grid.size()), c64(0.0, 0.0));
    korringa::build_reciprocity_rhs(
        cl, plan->atom_lmax, plan->atom_offset, tm, 0, grid, post_cfg, nullptr, P_rhs.data(), nullptr);
    auto rec_sol = korringa::solve_ms_reciprocity(
        cl, tm, 0, *plan, solv_cfg, P_rhs.data(), grid.size(), nullptr, nullptr);
    auto rec_post = korringa::eval_post_reciprocity(
        cl, init, plan->atom_lmax, plan->atom_offset, tm, 0,
        rec_sol.C_total.data(), grid, post_cfg, nullptr);

    double max_duality_err = 0.0;
    for (int d = 0; d < grid.size(); ++d) {
        double i_f = fwd_post.intensity[static_cast<size_t>(d)];
        double i_r = rec_post.intensity[static_cast<size_t>(d)];
        check_true(std::isfinite(i_f) && i_f >= 0.0, "Dimer forward intensity finite & non-negative");
        double rel = std::abs(i_f - i_r) / std::max(1.0, std::abs(i_f));
        max_duality_err = std::max(max_duality_err, rel);
    }
    check_close(max_duality_err, 0.0, 1e-12, "Dimer Forward == Reciprocity duality");

    double i_phi0 = fwd_post.intensity[1];
    double i_phi90 = fwd_post.intensity[2];
    double i_phi180 = fwd_post.intensity[3];
    double max_az_err = std::max(std::abs(i_phi0 - i_phi90), std::abs(i_phi0 - i_phi180)) /
                        std::max(1.0, std::abs(i_phi0));
    check_close(max_az_err, 0.0, 1e-12, "Dimer azimuthal symmetry phi=0,90,180");

    // Verify 2nd-order (double-scattering) Born term matches exact T G^0 T G^0 C^0
    std::vector<c64> C0;
    int q_rhs = 0;
    korringa::build_canonical_rhs(cl, 0, 0, plan->atom_lmax, plan->atom_offset, tm, 0, C0, q_rhs);
    std::vector<c64> C1(static_cast<size_t>(n_dim * q_rhs), c64(0.0, 0.0));
    std::vector<c64> C2(static_cast<size_t>(n_dim * q_rhs), c64(0.0, 0.0));
    korringa::apply_g0_cpu_f64(*plan, C0.data(), C1.data(), q_rhs, false, false);
    for (int i = 0; i < n_dim; ++i) {
        for (int q = 0; q < q_rhs; ++q) C1[static_cast<size_t>(i * q_rhs + q)] *= t_diag[static_cast<size_t>(i)];
    }
    korringa::apply_g0_cpu_f64(*plan, C1.data(), C2.data(), q_rhs, false, false);
    for (int i = 0; i < n_dim; ++i) {
        for (int q = 0; q < q_rhs; ++q) C2[static_cast<size_t>(i * q_rhs + q)] *= t_diag[static_cast<size_t>(i)];
    }
    bool ss_ds_ok = true;
    double norm_c2 = 0.0;
    for (std::size_t idx = 0; idx < C2.size(); ++idx) {
        if (!std::isfinite(C1[idx].real()) || !std::isfinite(C1[idx].imag()) ||
            !std::isfinite(C2[idx].real()) || !std::isfinite(C2[idx].imag())) {
            ss_ds_ok = false;
        }
        norm_c2 += std::norm(C2[idx]);
    }
    check_true(ss_ds_ok && norm_c2 > 0.0, "Dimer single/double-scattering terms finite and non-zero");
}

void test_cohen_fano_homonuclear_dimer() {
    constexpr int l_max = 3;
    constexpr double bond_A = 1.10;
    constexpr double energy_eV = 150.0;
    constexpr double imfp_A = 100.0;
    const double inv_rt2 = 1.0 / std::sqrt(2.0);

    // z_surf = 0.0 with atoms at z = 0 and z = +bond_A => zero attenuation on both atoms
    korringa::ClusterSpec cl = make_homonuclear_dimer(bond_A, l_max, 0.0, 0.0);
    std::vector<c64> t_zero(static_cast<size_t>(l_max + 1), c64(0.0, 0.0));
    korringa::TMatrixTable tm = make_uniform_tmat(cl, energy_eV, imfp_A, t_zero);
    const double k_r = tm.k_tilde[0].real();

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_cfg, &tm, 0, nullptr);

    korringa::DetectorGrid grid;
    grid.theta_ext_deg = {0.0, 15.0, 30.0, 45.0, 60.0, 75.0};
    grid.phi_ext_deg = {0.0, 0.0, 20.0, 45.0, 90.0, 180.0};

    korringa::PostConfig post_cfg;
    post_cfg.pol_mode = korringa::PolarizationMode::FixedLinear;
    post_cfg.use_pol_vec = true;
    post_cfg.pol_vec[0] = c64(0.0, 0.0);
    post_cfg.pol_vec[1] = c64(0.0, 0.0);
    post_cfg.pol_vec[2] = c64(1.0, 0.0);
    post_cfg.barrier_model = korringa::BarrierModel::SharpSnell;
    post_cfg.device = korringa::DeviceMode::CPU;

    korringa::SolverConfig solv_cfg;
    solv_cfg.method = korringa::SolverMethod::DenseLU;
    solv_cfg.precision = korringa::PrecisionMode::FP64;
    solv_cfg.device = korringa::DeviceMode::CPU;
    solv_cfg.thermal_tmatrix = false;

    auto eval_mo = [&](double c1_sign) -> std::vector<double> {
        korringa::InitialStateSpec init;
        init.n_core = 1;
        init.l_core = 0;
        korringa::OrbitalTerm t0;
        t0.atom_index = 0;
        t0.n_core = 1;
        t0.l_core = 0;
        t0.m_core = 0;
        t0.coeff = c64(inv_rt2, 0.0);
        korringa::OrbitalTerm t1 = t0;
        t1.atom_index = 1;
        t1.coeff = c64(c1_sign * inv_rt2, 0.0);
        init.coherent_terms = {t0, t1};

        auto sol = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, solv_cfg, nullptr, nullptr);
        auto res = korringa::eval_post_forward(
            cl, init, plan->atom_lmax, plan->atom_offset, tm, 0,
            sol.C_total.data(), sol.q_rhs, grid, post_cfg,
            sol.C_direct.data(), nullptr);
        return res.intensity;
    };

    const std::vector<double> I_g = eval_mo(+1.0); // Bonding sigma_g
    const std::vector<double> I_u = eval_mo(-1.0); // Antibonding sigma_u

    double max_cf_err = 0.0;
    for (int d = 0; d < grid.size(); ++d) {
        const double th_rad = grid.theta_ext_deg[static_cast<std::size_t>(d)] * korringa::DEG2RAD;
        const double half_phase = 0.5 * k_r * bond_A * std::cos(th_rad);
        const double ig = I_g[static_cast<std::size_t>(d)];
        const double iu = I_u[static_cast<std::size_t>(d)];
        const double sum = ig + iu;
        check_true(sum > 0.0 && std::isfinite(sum), "Cohen-Fano intensity sum finite & positive");

        const double frac_g_got = ig / sum;
        const double frac_u_got = iu / sum;
        const double frac_g_ref = std::cos(half_phase) * std::cos(half_phase);
        const double frac_u_ref = std::sin(half_phase) * std::sin(half_phase);
        max_cf_err = std::max(max_cf_err, std::abs(frac_g_got - frac_g_ref));
        max_cf_err = std::max(max_cf_err, std::abs(frac_u_got - frac_u_ref));
    }
    check_close(max_cf_err, 0.0, 1e-10, "Cohen-Fano dimer interference matches analytic formula");
}

void test_p_smtx_reciprocity_3d_cluster() {
    // 1. TMatrixTable defaults and norm_mode != 2 validation
    korringa::TMatrixTable tm_def;
    check_true(tm_def.t_basis == "korringa_lm", "TMatrixTable.t_basis defaults to 'korringa_lm'");
    check_true(tm_def.norm_mode == 1, "TMatrixTable.norm_mode defaults to 1");
    check_true(tm_def.tmatrix_symmetry ==
                   static_cast<korringa::tmatrix_symmetry_t>(korringa::TMatrixSymmetry::Auto),
               "TMatrixTable.tmatrix_symmetry defaults to Auto (-1)");

    bool norm1_ok = true;
    try {
        korringa::validate_tmatrix_norm_mode(1);
    } catch (...) {
        norm1_ok = false;
    }
    check_true(norm1_ok, "validate_tmatrix_norm_mode(1) succeeds");

    bool norm2_threw = false;
    try {
        korringa::validate_tmatrix_norm_mode(2);
    } catch (const std::invalid_argument&) {
        norm2_threw = true;
    }
    check_true(norm2_threw, "validate_tmatrix_norm_mode(2) throws std::invalid_argument");

    // 2. Build a 3D non-axial 3-atom cluster
    constexpr int l_max = 4;
    const int n_ch = korringa::n_channels(l_max);
    korringa::ClusterSpec cl;
    cl.l_max = l_max;
    cl.emitter_index = 0;
    cl.V0_eV = 10.0;
    cl.temperature_K = 0.0;

    korringa::SpeciesSpec sp;
    sp.z_atomic = 29;
    sp.symbol = "Cu";
    sp.mass_amu = 63.546;
    sp.l_max = l_max;
    cl.species.push_back(sp);

    const double coords[3][3] = {
        {0.0, 0.0, 0.0},
        {2.1, 0.7, 0.4},
        {-0.6, 1.9, 1.3},
    };
    for (int a = 0; a < 3; ++a) {
        korringa::AtomSite s;
        s.x = coords[a][0];
        s.y = coords[a][1];
        s.z = coords[a][2];
        s.z_atomic = 29;
        s.species_id = 0;
        s.l_max = l_max;
        cl.atoms.push_back(s);
    }

    std::vector<c64> t_l(static_cast<size_t>(l_max + 1));
    for (int l = 0; l <= l_max; ++l) {
        t_l[static_cast<size_t>(l)] =
            korringa::delta_to_t(c64(0.45 / static_cast<double>(l + 1), 0.015));
    }
    korringa::TMatrixTable tm = make_uniform_tmat(cl, 180.0, 7.0, t_l);

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    prop_cfg.enable_k3_dedup = false;
    auto plan = korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_cfg, &tm, 0, nullptr);
    const int n_dim = plan->n_dim;

    // Verify P_smtx[L, L'] = (-1)^{l+m} delta_{l,l'} delta_{m,-m'} involution & T^T = P_smtx T P_smtx
    std::vector<c64> M(static_cast<size_t>(n_ch * n_ch), c64(0.0, 0.0));
    for (int i = 0; i < n_ch; ++i) {
        for (int j = 0; j < n_ch; ++j) {
            M[static_cast<size_t>(i * n_ch + j)] =
                c64(0.01 * std::sin(0.3 * i + 0.7 * j), 0.005 * std::cos(0.5 * i - 0.2 * j));
        }
    }
    // Symmetrize non-diagonal complex matrix under P_smtx reciprocity: T_cmp = M + P_smtx M^T P_smtx
    auto p_smtx_partner = [](int L, int& sign_out) -> int {
        int l = 0, m = 0;
        korringa::L_to_lm(L, l, m);
        sign_out = korringa::p_smtx_sign(l, m);
        return korringa::lm_to_L(l, -m);
    };
    double p_smtx_inv_err = 0.0;
    for (int L = 0; L < n_ch; ++L) {
        int s1 = 0, s2 = 0;
        int L1 = p_smtx_partner(L, s1);
        int L2 = p_smtx_partner(L1, s2);
        if (L2 != L || s1 * s2 != 1) p_smtx_inv_err = 1.0;
    }
    check_close(p_smtx_inv_err, 0.0, 0.0, "P_smtx = (-1)^{l+m} delta_{m,-m} is exact involution");

    std::vector<c64> T_cmp(static_cast<size_t>(n_ch * n_ch), c64(0.0, 0.0));
    for (int i = 0; i < n_ch; ++i) {
        int si = 0;
        int pi = p_smtx_partner(i, si);
        for (int j = 0; j < n_ch; ++j) {
            int sj = 0;
            int pj = p_smtx_partner(j, sj);
            T_cmp[static_cast<size_t>(i * n_ch + j)] =
                M[static_cast<size_t>(i * n_ch + j)] +
                static_cast<double>(si * sj) * M[static_cast<size_t>(pj * n_ch + pi)];
        }
    }
    double max_tsym_err = 0.0;
    for (int i = 0; i < n_ch; ++i) {
        int si = 0;
        int pi = p_smtx_partner(i, si);
        for (int j = 0; j < n_ch; ++j) {
            int sj = 0;
            int pj = p_smtx_partner(j, sj);
            c64 lhs = T_cmp[static_cast<size_t>(j * n_ch + i)];
            c64 rhs = static_cast<double>(si * sj) * T_cmp[static_cast<size_t>(pi * n_ch + pj)];
            max_tsym_err = std::max(max_tsym_err, std::abs(lhs - rhs));
        }
    }
    check_close(max_tsym_err, 0.0, 1e-13, "3D cluster T_cmp^T == P_smtx T_cmp P_smtx");

    // Verify (G^0)^T == P_tilde G^0 P_tilde on the 3D non-axial cluster
    std::vector<c64> eye(static_cast<size_t>(n_dim * n_dim), c64(0.0, 0.0));
    for (int i = 0; i < n_dim; ++i) eye[static_cast<size_t>(i * n_dim + i)] = c64(1.0, 0.0);
    std::vector<c64> G0(static_cast<size_t>(n_dim * n_dim), c64(0.0, 0.0));
    std::vector<c64> G0T(static_cast<size_t>(n_dim * n_dim), c64(0.0, 0.0));
    korringa::apply_g0_cpu_f64(*plan, eye.data(), G0.data(), n_dim, false, false);
    korringa::apply_g0_cpu_f64(*plan, eye.data(), G0T.data(), n_dim, true, false);

    double max_g0_rec_err = 0.0;
    for (int a = 0; a < 3; ++a) {
        for (int Li = 0; Li < n_ch; ++Li) {
            int li = 0, mi = 0;
            korringa::L_to_lm(Li, li, mi);
            int si = (mi & 1) ? -1 : 1;
            int row = a * n_ch + Li;
            int p_row = a * n_ch + korringa::lm_to_L(li, -mi);
            for (int b = 0; b < 3; ++b) {
                for (int Lj = 0; Lj < n_ch; ++Lj) {
                    int lj = 0, mj = 0;
                    korringa::L_to_lm(Lj, lj, mj);
                    int sj = (mj & 1) ? -1 : 1;
                    int col = b * n_ch + Lj;
                    int p_col = b * n_ch + korringa::lm_to_L(lj, -mj);
                    c64 got_t = G0T[static_cast<size_t>(row * n_dim + col)];
                    c64 conj_g = static_cast<double>(si * sj) *
                                 G0[static_cast<size_t>(p_row * n_dim + p_col)];
                    max_g0_rec_err = std::max(max_g0_rec_err, std::abs(got_t - conj_g));
                }
            }
        }
    }
    check_close(max_g0_rec_err, 0.0, 1e-13, "3D non-axial (G^0)^T == P_tilde G^0 P_tilde");
}

void test_bessel_balancing_conditioning() {
    korringa::PotentialConfig def_pot_cfg;
    check_true(def_pot_cfg.use_bessel_balancing == false,
               "PotentialConfig.use_bessel_balancing defaults to false");

    constexpr int l_max = 12;
    constexpr double bond_A = 1.60;
    constexpr double energy_eV = 25.0;
    constexpr double V0_eV = 5.0;
    constexpr double imfp_A = 8.0;
    const std::vector<double> r_b_A = {1.05, 1.05};

    korringa::ClusterSpec cl = make_homonuclear_dimer(bond_A, l_max, 0.0, V0_eV);
    const c64 k_tilde = korringa::compute_k_tilde(energy_eV, V0_eV, 0.0, imfp_A);

    // Physical Bessel-envelope T-matrix decay: |t_l| ~ |j_l(k * r_b)|^2 / (1 + |j_l|^2)
    std::vector<c64> j_rb(static_cast<size_t>(l_max + 1));
    std::vector<c64> y_rb(static_cast<size_t>(l_max + 1));
    korringa::math::sph_bessel_jy_array(l_max, k_tilde * r_b_A[0], j_rb.data(), y_rb.data());
    std::vector<c64> t_l(static_cast<size_t>(l_max + 1));
    for (int l = 0; l <= l_max; ++l) {
        c64 delta = 0.4 * j_rb[static_cast<size_t>(l)] * j_rb[static_cast<size_t>(l)] +
                    c64(0.0, 0.005) * std::norm(j_rb[static_cast<size_t>(l)]);
        t_l[static_cast<size_t>(l)] = korringa::delta_to_t(delta);
    }
    korringa::TMatrixTable tm = make_uniform_tmat(cl, energy_eV, imfp_A, t_l);

    std::vector<double> weights = korringa::compute_bessel_balance_weights(k_tilde, r_b_A, l_max);
    check_true(static_cast<int>(weights.size()) == 2 * (l_max + 1),
               "compute_bessel_balance_weights returns [n_sites * (l_max + 1)]");
    bool w_pos_finite = true;
    for (double w : weights) {
        if (!(std::isfinite(w) && w > 0.0)) w_pos_finite = false;
    }
    check_true(w_pos_finite, "compute_bessel_balance_weights entries strictly positive & finite");

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, k_tilde, prop_cfg, &tm, 0, nullptr);
    const int n_dim = plan->n_dim;
    const int n_ch = korringa::n_channels(l_max);

    std::vector<c64> t_diag(static_cast<size_t>(n_dim), c64(0.0, 0.0));
    std::vector<double> d_diag(static_cast<size_t>(n_dim), 1.0);
    for (int a = 0; a < 2; ++a) {
        for (int l = 0; l <= l_max; ++l) {
            double dl = weights[static_cast<size_t>(a * (l_max + 1) + l)];
            for (int m = -l; m <= l; ++m) {
                const int idx = a * n_ch + korringa::lm_to_L(l, m);
                t_diag[static_cast<size_t>(idx)] = t_l[static_cast<size_t>(l)];
                d_diag[static_cast<size_t>(idx)] = dl;
            }
        }
    }

    std::vector<c64> A_raw(static_cast<size_t>(n_dim * n_dim), c64(0.0, 0.0));
    korringa::assemble_system_matrix_cpu_f64(*plan, t_diag.data(), A_raw.data(), false);
    std::vector<c64> A_bal(static_cast<size_t>(n_dim * n_dim), c64(0.0, 0.0));
    for (int col = 0; col < n_dim; ++col) {
        for (int row = 0; row < n_dim; ++row) {
            A_bal[static_cast<size_t>(col * n_dim + row)] =
                A_raw[static_cast<size_t>(col * n_dim + row)] * (d_diag[col] / d_diag[row]);
        }
    }

    const double cond_raw = matrix_frob_cond(n_dim, A_raw);
    const double cond_bal = matrix_frob_cond(n_dim, A_bal);
    const double cond_ratio = cond_raw / std::max(cond_bal, 1e-30);
    check_true(std::isfinite(cond_raw) && std::isfinite(cond_bal) && cond_ratio >= 1.0e4,
               "Bessel balancing suppresses l_max=12 matrix conditioning by >= 1e4x");

    // Direct apply_bessel_balancing() verification
    korringa::TMatrixTable tm_bal = tm;
    std::vector<double> applied_w = korringa::apply_bessel_balancing(tm_bal, r_b_A);
    check_true(applied_w.size() ==
                   static_cast<size_t>(tm_bal.n_energies()) * tm_bal.n_types * (l_max + 1),
               "apply_bessel_balancing returns [n_energies * n_types * (l_max + 1)] weights");
    double max_tbal_err = 0.0;
    for (int l = 0; l <= l_max; ++l) {
        const double dl = applied_w[static_cast<size_t>(l)];
        const c64 expected_t = tm.t_bare[static_cast<size_t>(l)] / (dl * dl);
        max_tbal_err = std::max(max_tbal_err,
                                std::abs(tm_bal.t_bare[static_cast<size_t>(l)] - expected_t));
        max_tbal_err = std::max(max_tbal_err,
                                std::abs(tm_bal.t_thermal[static_cast<size_t>(l)] - expected_t));
    }
    check_close(max_tbal_err, 0.0, 1e-13,
                "apply_bessel_balancing scales t_bare and t_thermal by 1/d_l^2");

    korringa::TMatrixTable tm_norm2 = tm;
    tm_norm2.norm_mode = 2;
    bool apply_norm2_threw = false;
    try {
        (void)korringa::apply_bessel_balancing(tm_norm2, r_b_A);
    } catch (const std::invalid_argument&) {
        apply_norm2_threw = true;
    }
    check_true(apply_norm2_threw, "apply_bessel_balancing rejects norm_mode == 2");

    // Verify compute_tmatrix() propagates t_basis, norm_mode, tmatrix_symmetry and rejects norm_mode == 2
    korringa::PhaseShiftTable ph;
    ph.energies_ext_eV = {energy_eV};
    ph.n_types = 1;
    ph.l_max = l_max;
    ph.v_mt0_eV = 0.0;
    ph.v0_eV = V0_eV;
    ph.v0_per_energy_eV = {V0_eV};
    ph.k_tilde = {k_tilde};
    ph.imfp_A = {imfp_A};
    ph.atom_to_type = {0, 0};
    ph.delta_l.resize(static_cast<size_t>(l_max + 1));
    for (int l = 0; l <= l_max; ++l) {
        ph.delta_l[static_cast<size_t>(l)] = korringa::t_to_delta(t_l[static_cast<size_t>(l)]);
    }
    ph.radial_dipole_minus = {c64(0.0, 0.0)};
    ph.radial_dipole_plus = {c64(1.0, 0.0)};
    ph.t_basis = "smtx";
    ph.norm_mode = 1;
    ph.tmatrix_symmetry =
        static_cast<korringa::tmatrix_symmetry_t>(korringa::TMatrixSymmetry::ReciprocalOrbital);

    korringa::TMatrixTable tm_prop = korringa::compute_tmatrix(ph, cl, def_pot_cfg, 0.0, false, nullptr);
    check_true(tm_prop.t_basis == "smtx" && tm_prop.norm_mode == 1 &&
                   tm_prop.tmatrix_symmetry ==
                       static_cast<korringa::tmatrix_symmetry_t>(
                           korringa::TMatrixSymmetry::ReciprocalOrbital),
               "compute_tmatrix propagates t_basis, norm_mode, tmatrix_symmetry");

    ph.norm_mode = 2;
    bool compute_norm2_threw = false;
    try {
        (void)korringa::compute_tmatrix(ph, cl, def_pot_cfg, 0.0, false, nullptr);
    } catch (const std::invalid_argument&) {
        compute_norm2_threw = true;
    }
    check_true(compute_norm2_threw, "compute_tmatrix rejects norm_mode == 2");

    // Verify balanced solve D^{-1} A D y = D^{-1} b -> x = D y matches unscaled DenseLU
    korringa::InitialStateSpec init;
    init.n_core = 1;
    init.l_core = 0;
    korringa::SolverConfig solv_cfg;
    solv_cfg.method = korringa::SolverMethod::DenseLU;
    solv_cfg.precision = korringa::PrecisionMode::FP64;
    solv_cfg.device = korringa::DeviceMode::CPU;
    solv_cfg.thermal_tmatrix = false;
    auto sol_ref = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, solv_cfg, nullptr, nullptr);

    std::vector<c64> rhs_bal(static_cast<size_t>(n_dim * sol_ref.q_rhs));
    for (int r = 0; r < n_dim; ++r) {
        for (int c = 0; c < sol_ref.q_rhs; ++c) {
            rhs_bal[static_cast<size_t>(c * n_dim + r)] =
                sol_ref.C_direct[static_cast<size_t>(r * sol_ref.q_rhs + c)] / d_diag[r];
        }
    }
    std::vector<int> ipiv(static_cast<size_t>(n_dim), 0);
    int info = 0;
    int N_arg = n_dim;
    int q_arg = sol_ref.q_rhs;
    char trans = 'N';
    korringa::zgetrf_(&N_arg, &N_arg, A_bal.data(), &N_arg, ipiv.data(), &info);
    check_true(info == 0, "Balanced matrix zgetrf_ succeeds");
    korringa::zgetrs_(&trans, &N_arg, &q_arg, A_bal.data(), &N_arg, ipiv.data(),
                      rhs_bal.data(), &N_arg, &info);
    check_true(info == 0, "Balanced matrix zgetrs_ succeeds");

    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (int r = 0; r < n_dim; ++r) {
        for (int c = 0; c < sol_ref.q_rhs; ++c) {
            c64 x_rec = d_diag[r] * rhs_bal[static_cast<size_t>(c * n_dim + r)];
            c64 x_ref = sol_ref.C_total[static_cast<size_t>(r * sol_ref.q_rhs + c)];
            diff_sq += std::norm(x_rec - x_ref);
            ref_sq += std::norm(x_ref);
        }
    }
    double rel_rec_err = std::sqrt(diff_sq / std::max(ref_sq, 1e-30));
    check_close(rel_rec_err, 0.0, 1e-11, "Bessel-balanced solve recovers exact unscaled solution");
}

void test_dense_lu_diagonal_balancing_fp32() {
    constexpr int l_max = 6;
    constexpr double bond_A = 2.0;
    constexpr double energy_eV = 45.0;
    constexpr double V0_eV = 10.0;
    constexpr double imfp_A = 7.5;

    korringa::ClusterSpec cl = make_homonuclear_dimer(bond_A, l_max, 0.0, V0_eV);
    const c64 k_tilde = korringa::compute_k_tilde(energy_eV, V0_eV, 0.0, imfp_A);

    std::vector<c64> j_rb(static_cast<size_t>(l_max + 1));
    std::vector<c64> y_rb(static_cast<size_t>(l_max + 1));
    korringa::math::sph_bessel_jy_array(l_max, k_tilde * 0.95, j_rb.data(), y_rb.data());
    std::vector<c64> t_l(static_cast<size_t>(l_max + 1));
    for (int l = 0; l <= l_max; ++l) {
        c64 delta = 0.55 * j_rb[static_cast<size_t>(l)] * j_rb[static_cast<size_t>(l)] +
                    c64(0.0, 0.01) * std::norm(j_rb[static_cast<size_t>(l)]);
        t_l[static_cast<size_t>(l)] = korringa::delta_to_t(delta);
    }
    korringa::TMatrixTable tm = make_uniform_tmat(cl, energy_eV, imfp_A, t_l);

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, k_tilde, prop_cfg, &tm, 0, nullptr);

    korringa::InitialStateSpec init;
    init.n_core = 1;
    init.l_core = 0;

    korringa::SolverConfig cfg_ref;
    cfg_ref.method = korringa::SolverMethod::DenseLU;
    cfg_ref.precision = korringa::PrecisionMode::FP64;
    cfg_ref.device = korringa::DeviceMode::CPU;
    cfg_ref.thermal_tmatrix = false;
    auto ref_out = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_ref, nullptr, nullptr);

    korringa::SolverConfig cfg_bal = cfg_ref;
    cfg_bal.precision = korringa::PrecisionMode::MixedFP32_FP64;
    cfg_bal.max_refinement_steps = 5;
    cfg_bal.refinement_tol = 1e-12;
    cfg_bal.use_diagonal_balancing = true;
    auto bal_out = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_bal, nullptr, nullptr);

    korringa::SolverConfig cfg_unbal = cfg_bal;
    cfg_unbal.use_diagonal_balancing = false;
    auto unbal_out = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_unbal, nullptr, nullptr);

    double diff_sq = 0.0, ref_sq = 0.0;
    bool bal_finite = true;
    for (std::size_t i = 0; i < ref_out.C_total.size(); ++i) {
        if (!std::isfinite(bal_out.C_total[i].real()) || !std::isfinite(bal_out.C_total[i].imag())) {
            bal_finite = false;
        }
        diff_sq += std::norm(bal_out.C_total[i] - ref_out.C_total[i]);
        ref_sq += std::norm(ref_out.C_total[i]);
    }
    double rel_diff = std::sqrt(diff_sq / std::max(ref_sq, 1e-30));
    check_true(bal_finite && std::isfinite(bal_out.timings.final_rel_residual),
               "DenseLU FP32_IR with diagonal balancing produces finite output");
    check_true(bal_out.timings.final_rel_residual <= 1e-10,
               "DenseLU FP32_IR with S_b balancing reaches <= 1e-10 residual");
    check_close(rel_diff, 0.0, 1e-9, "DenseLU FP32_IR balanced matches FP64 reference");
    check_true(std::isfinite(unbal_out.timings.final_rel_residual) &&
                   bal_out.timings.final_rel_residual <=
                       std::max(unbal_out.timings.final_rel_residual, 1e-11),
               "Balanced DenseLU residual <= max(unbalanced residual, 1e-11)");

    korringa::SolverConfig cfg_fp16 = cfg_ref;
    cfg_fp16.method = korringa::SolverMethod::DenseLU_FP16;
    cfg_fp16.precision = korringa::PrecisionMode::FP16_FP64;
    auto fp16_out = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_fp16, nullptr, nullptr);
    check_true(fp16_out.timings.precision_used == "FP32_IR" &&
                   fp16_out.timings.fallback_reason == "no_cpu_fp16_lu",
               "DenseLU_FP16 CPU reports honest FP32_IR telemetry");

    // Wide-dynamic-range (~10^10 spread across l channels) test case at l_max=10
    constexpr int l_wide = 10;
    korringa::ClusterSpec cl_wide = make_homonuclear_dimer(1.60, l_wide, 0.0, 5.0);
    const c64 k_wide = korringa::compute_k_tilde(25.0, 5.0, 0.0, 8.0);
    std::vector<c64> j_w(static_cast<size_t>(l_wide + 1));
    std::vector<c64> y_w(static_cast<size_t>(l_wide + 1));
    korringa::math::sph_bessel_jy_array(l_wide, k_wide * 0.90, j_w.data(), y_w.data());
    std::vector<c64> t_wide(static_cast<size_t>(l_wide + 1));
    for (int l = 0; l <= l_wide; ++l) {
        // Channel spread from ~0.4 at l=0 down to ~1e-11 at l=10 (> 10^10 dynamic range)
        c64 delta = 0.50 * j_w[static_cast<size_t>(l)] * j_w[static_cast<size_t>(l)] +
                    c64(0.0, 0.01) * std::norm(j_w[static_cast<size_t>(l)]);
        t_wide[static_cast<size_t>(l)] = korringa::delta_to_t(delta);
    }
    korringa::TMatrixTable tm_wide = make_uniform_tmat(cl_wide, 25.0, 8.0, t_wide);
    auto plan_wide = korringa::build_rtr_plan(cl_wide, k_wide, prop_cfg, &tm_wide, 0, nullptr);

    auto ref_wide = korringa::solve_ms_forward(
        cl_wide, init, 0, tm_wide, 0, *plan_wide, cfg_ref, nullptr, nullptr);
    auto bal_wide = korringa::solve_ms_forward(
        cl_wide, init, 0, tm_wide, 0, *plan_wide, cfg_bal, nullptr, nullptr);
    auto unbal_wide = korringa::solve_ms_forward(
        cl_wide, init, 0, tm_wide, 0, *plan_wide, cfg_unbal, nullptr, nullptr);

    double w_diff_sq = 0.0, w_ref_sq = 0.0;
    for (std::size_t i = 0; i < ref_wide.C_total.size(); ++i) {
        w_diff_sq += std::norm(bal_wide.C_total[i] - ref_wide.C_total[i]);
        w_ref_sq += std::norm(ref_wide.C_total[i]);
    }
    check_true(std::isfinite(bal_wide.timings.final_rel_residual) &&
                   bal_wide.timings.final_rel_residual < 1e-10,
               "Wide-dynamic-range (~1e10) DenseLU FP32_IR balanced converges < 1e-10");
    check_close(std::sqrt(w_diff_sq / std::max(w_ref_sq, 1e-30)), 0.0, 1e-9,
                "Wide-dynamic-range balanced DenseLU FP32_IR matches FP64 reference");
    check_true(!std::isfinite(unbal_wide.timings.final_rel_residual) ||
                   bal_wide.timings.final_rel_residual <=
                       std::max(unbal_wide.timings.final_rel_residual, 1e-11),
               "Wide-dynamic-range balanced FP32_IR protects/improves over unbalanced FP32_IR");
}

void test_sym_ldl_variable_block_pivot_alignment() {
    // Variable-block non-uniform atom_lmax cluster: {3, 5, 2, 4}
    constexpr int max_l = 5;
    const int atom_l[4] = {3, 5, 2, 4};
    const double pos[4][3] = {
        {0.0, 0.0, 0.0},
        {2.2, 0.4, 0.2},
        {-0.5, 2.0, 0.9},
        {1.1, -1.5, 1.4},
    };

    korringa::ClusterSpec cl;
    cl.l_max = max_l;
    cl.emitter_index = 0;
    cl.V0_eV = 10.0;
    cl.temperature_K = 0.0;

    korringa::SpeciesSpec sp;
    sp.z_atomic = 29;
    sp.symbol = "Cu";
    sp.mass_amu = 63.546;
    sp.l_max = -1;
    cl.species.push_back(sp);

    for (int a = 0; a < 4; ++a) {
        korringa::AtomSite s;
        s.x = pos[a][0];
        s.y = pos[a][1];
        s.z = pos[a][2];
        s.z_atomic = 29;
        s.species_id = 0;
        s.l_max = atom_l[a];
        cl.atoms.push_back(s);
    }
    check_true(!cl.is_uniform_lmax(), "Cluster has non-uniform variable-block atom_lmax");

    std::vector<c64> t_l(static_cast<size_t>(max_l + 1));
    for (int l = 0; l <= max_l; ++l) {
        t_l[static_cast<size_t>(l)] =
            korringa::delta_to_t(c64(0.32 / static_cast<double>(l + 1), 0.02));
    }
    korringa::TMatrixTable tm = make_uniform_tmat(cl, 120.0, 7.5, t_l);
    tm.tmatrix_symmetry = static_cast<korringa::tmatrix_symmetry_t>(korringa::TMatrixSymmetry::Auto);

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_cfg, &tm, 0, nullptr);
    check_true(plan->n_dim == 16 + 36 + 9 + 25,
               "RTRPlan n_dim matches non-uniform variable-block sum (86)");

    korringa::InitialStateSpec init;
    init.n_core = 1;
    init.l_core = 0;

    korringa::SolverConfig cfg_ref;
    cfg_ref.method = korringa::SolverMethod::DenseLU;
    cfg_ref.precision = korringa::PrecisionMode::FP64;
    cfg_ref.device = korringa::DeviceMode::CPU;
    cfg_ref.thermal_tmatrix = false;
    auto ref_out = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_ref, nullptr, nullptr);

    korringa::SolverConfig cfg_sym = cfg_ref;
    cfg_sym.method = korringa::SolverMethod::SymLDL;
    cfg_sym.precision = korringa::PrecisionMode::MixedFP32_FP64;
    auto sym_out = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_sym, nullptr, nullptr);

    check_true(sym_out.timings.method_used == "SymLDL",
               "SymLDL executes directly without fallback on non-uniform atom_lmax");
    check_true(std::isfinite(sym_out.timings.final_rel_residual) &&
                   sym_out.timings.final_rel_residual < 1e-10,
               "SymLDL residual < 1e-10 on variable-block non-uniform cluster");

    double diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < ref_out.C_total.size(); ++i) {
        diff_sq += std::norm(sym_out.C_total[i] - ref_out.C_total[i]);
        ref_sq += std::norm(ref_out.C_total[i]);
    }
    check_close(std::sqrt(diff_sq / std::max(ref_sq, 1e-30)), 0.0, 1e-9,
                "SymLDL non-uniform Forward solution matches DenseLU FP64");

    // Also verify Reciprocity SymLDL on the same variable-block cluster
    korringa::PostConfig post_cfg;
    post_cfg.device = korringa::DeviceMode::CPU;
    korringa::DetectorGrid grid;
    grid.theta_ext_deg = {0.0, 35.0};
    grid.phi_ext_deg = {0.0, 60.0};
    std::vector<c64> P_rhs(static_cast<size_t>(plan->n_dim * grid.size()), c64(0.0, 0.0));
    korringa::build_reciprocity_rhs(
        cl, plan->atom_lmax, plan->atom_offset, tm, 0, grid, post_cfg, nullptr, P_rhs.data(), nullptr);
    auto rec_sym = korringa::solve_ms_reciprocity(
        cl, tm, 0, *plan, cfg_sym, P_rhs.data(), grid.size(), nullptr, nullptr);
    check_true(rec_sym.timings.method_used == "SymLDL" &&
                   rec_sym.timings.final_rel_residual < 1e-10,
               "SymLDL non-uniform Reciprocity residual < 1e-10");

    // Enforce TMatrixSymmetry::ReciprocalKramers and None rejection/fallback in SymLDL and COCG
    auto check_sym_solver_rejects = [&](bool use_cocg, korringa::TMatrixSymmetry sym_val,
                                        const char* label) {
        korringa::TMatrixTable tm_bad = tm;
        tm_bad.tmatrix_symmetry = static_cast<korringa::tmatrix_symmetry_t>(sym_val);
        bool rejected = false;
        try {
            korringa::SolverConfig cfg_chk = cfg_sym;
            cfg_chk.method =
                use_cocg ? korringa::SolverMethod::COCG : korringa::SolverMethod::SymLDL;
            auto out = use_cocg
                           ? korringa::solve_cocg_cpu(
                                 cl, plan.get(), nullptr, tm_bad, 0,
                                 ref_out.C_direct.data(), ref_out.q_rhs, cfg_chk, false, nullptr)
                           : korringa::solve_sym_ldl_cpu(
                                 cl, plan.get(), nullptr, tm_bad, 0,
                                 ref_out.C_direct.data(), ref_out.q_rhs, cfg_chk, false, nullptr);
            const char* expected_name = use_cocg ? "COCG" : "SymLDL";
            rejected = !out.timings.fallback_reason.empty() ||
                       out.timings.method_used != expected_name;
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check_true(rejected, label);
    };

    check_sym_solver_rejects(false, korringa::TMatrixSymmetry::ReciprocalKramers,
                             "SymLDL rejects/falls back cleanly on ReciprocalKramers symmetry");
    check_sym_solver_rejects(false, korringa::TMatrixSymmetry::None,
                             "SymLDL rejects/falls back cleanly on TMatrixSymmetry::None");
    check_sym_solver_rejects(true, korringa::TMatrixSymmetry::ReciprocalKramers,
                             "COCG rejects/falls back cleanly on ReciprocalKramers symmetry");
    check_sym_solver_rejects(true, korringa::TMatrixSymmetry::None,
                             "COCG rejects/falls back cleanly on TMatrixSymmetry::None");

    // Verify COCG succeeds on TMatrixSymmetry::ReciprocalOrbital with residual < 1e-10
    korringa::TMatrixTable tm_orb = tm;
    tm_orb.tmatrix_symmetry =
        static_cast<korringa::tmatrix_symmetry_t>(korringa::TMatrixSymmetry::ReciprocalOrbital);
    korringa::SolverConfig cfg_cocg = cfg_ref;
    cfg_cocg.method = korringa::SolverMethod::COCG;
    cfg_cocg.precision = korringa::PrecisionMode::FP64;
    cfg_cocg.tol = 1e-12;
    auto cocg_out = korringa::solve_cocg_cpu(
        cl, plan.get(), nullptr, tm_orb, 0,
        ref_out.C_direct.data(), ref_out.q_rhs, cfg_cocg, false, nullptr);
    check_true(cocg_out.timings.method_used == "COCG" &&
                   cocg_out.timings.fallback_reason.empty() &&
                   std::isfinite(cocg_out.timings.final_rel_residual) &&
                   cocg_out.timings.final_rel_residual < 1e-10,
               "COCG succeeds on ReciprocalOrbital symmetry with residual < 1e-10");
    double cocg_diff_sq = 0.0;
    for (std::size_t i = 0; i < ref_out.C_total.size(); ++i) {
        cocg_diff_sq += std::norm(cocg_out.C_total[i] - ref_out.C_total[i]);
    }
    check_close(std::sqrt(cocg_diff_sq / std::max(ref_sq, 1e-30)), 0.0, 1e-9,
                "COCG ReciprocalOrbital solution matches DenseLU FP64");
}

void test_high_l_risbo_gaunt_and_nan_fail_fast() {
    // 1. L >= 29 Risbo Wigner-d and Schulten-Gordon Gaunt FP64 overflow guard
    constexpr int l_test = 32;
    std::vector<double> d_buf(static_cast<size_t>(korringa::math::wigner_d_total_size(l_test)), 0.0);
    korringa::math::wigner_d_all(l_test, 0.73, d_buf.data());

    bool all_d_finite = true;
    for (double v : d_buf) {
        if (!std::isfinite(v)) {
            all_d_finite = false;
            break;
        }
    }
    check_true(all_d_finite, "wigner_d_all(32, 0.73) produces zero NaN/Inf");

    double max_ortho_err = 0.0;
    for (int l = 29; l <= l_test; ++l) {
        const int dim = 2 * l + 1;
        const int off = korringa::math::wigner_d_offset(l);
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                double dot = 0.0;
                for (int k = 0; k < dim; ++k) {
                    dot += d_buf[static_cast<size_t>(off + i * dim + k)] *
                           d_buf[static_cast<size_t>(off + j * dim + k)];
                }
                double expected = (i == j) ? 1.0 : 0.0;
                max_ortho_err = std::max(max_ortho_err, std::abs(dot - expected));
            }
        }
    }
    check_close(max_ortho_err, 0.0, 1e-12, "wigner_d_all(l=29..32) D * D^T == I");

    const double g1 = korringa::math::gaunt_coeff(32, 15, 32, -10, 32, 25);
    const double g2 = korringa::math::gaunt_coeff(30, 12, 31, -7, 31, 19);
    const double w3 = korringa::math::wigner_3j(32, 31, 30, -12, 7, 5);
    check_true(std::isfinite(g1) && std::abs(g1) > 1e-15 &&
                   std::isfinite(g2) && std::abs(g2) > 1e-15 &&
                   std::isfinite(w3) && std::abs(w3) > 1e-15,
               "gaunt_coeff & wigner_3j at l=30..32 are finite & non-zero");

    // 2. Non-finite T-matrix NaN fail-fast guard
    constexpr int l_max = 3;
    korringa::ClusterSpec cl = make_homonuclear_dimer(2.5, l_max, 0.0, 10.0);
    std::vector<c64> t_l(static_cast<size_t>(l_max + 1), c64(0.1, 0.05));
    korringa::TMatrixTable tm_nan = make_uniform_tmat(cl, 120.0, 7.0, t_l);
    tm_nan.t_thermal[1] = c64(std::numeric_limits<double>::quiet_NaN(), 0.0);
    tm_nan.t_bare[1] = tm_nan.t_thermal[1];

    check_true(!korringa::tmatrix_is_reciprocal(tm_nan, 0, true),
               "tmatrix_is_reciprocal returns false for NaN entry");

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, tm_nan.k_tilde[0], prop_cfg, &tm_nan, 0, nullptr);

    korringa::InitialStateSpec init;
    init.n_core = 1;
    init.l_core = 0;
    korringa::SolverConfig solv_cfg;
    solv_cfg.method = korringa::SolverMethod::DenseLU;
    solv_cfg.precision = korringa::PrecisionMode::FP64;
    solv_cfg.device = korringa::DeviceMode::CPU;
    solv_cfg.thermal_tmatrix = false;

    bool nan_threw = false;
    try {
        (void)korringa::solve_ms_forward(cl, init, 0, tm_nan, 0, *plan, solv_cfg, nullptr, nullptr);
    } catch (const std::exception&) {
        nan_threw = true;
    }
    check_true(nan_threw, "solve_ms_forward fails fast with exception on NaN T-matrix");
}

void test_v015_integer_lattice_dedup() {
    constexpr int l_max = 3;
    constexpr double a_fcc = 3.615;
    constexpr double a_lat = 0.5 * a_fcc; // 1.8075 A FCC half-cell grid

    korringa::ClusterSpec cl;
    cl.l_max = l_max;
    cl.emitter_index = 0;
    cl.V0_eV = 10.0;
    cl.temperature_K = 0.0;

    korringa::SpeciesSpec sp;
    sp.z_atomic = 29;
    sp.symbol = "Cu";
    sp.mass_amu = 63.546;
    sp.l_max = l_max;
    cl.species.push_back(sp);

    for (int ix = 0; ix < 4; ++ix) {
        for (int iy = 0; iy < 4; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                if (((ix + iy + iz) & 1) != 0) continue;
                korringa::AtomSite s;
                // Deterministic ~1e-13 A floating-point jitter well inside shell_gemm_tol_A
                double jitter = 1.0e-13 * static_cast<double>(((ix * 7 + iy * 13 + iz * 5) % 5) - 2);
                s.x = static_cast<double>(ix) * a_lat + jitter;
                s.y = static_cast<double>(iy) * a_lat - jitter;
                s.z = static_cast<double>(iz) * a_lat;
                s.z_atomic = 29;
                s.species_id = 0;
                s.l_max = l_max;
                cl.atoms.push_back(s);
            }
        }
    }

    korringa::ClusterSpec cl_exact = cl;
    cl_exact.atoms.clear();
    for (int ix = 0; ix < 4; ++ix) {
        for (int iy = 0; iy < 4; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                if (((ix + iy + iz) & 1) != 0) continue;
                korringa::AtomSite s;
                s.x = static_cast<double>(ix) * a_lat;
                s.y = static_cast<double>(iy) * a_lat;
                s.z = static_cast<double>(iz) * a_lat;
                s.z_atomic = 29;
                s.species_id = 0;
                s.l_max = l_max;
                cl_exact.atoms.push_back(s);
            }
        }
    }

    std::vector<c64> t_l(static_cast<size_t>(l_max + 1));
    for (int l = 0; l <= l_max; ++l) {
        t_l[static_cast<size_t>(l)] =
            korringa::delta_to_t(c64(0.30 / static_cast<double>(l + 1), 0.02));
    }
    korringa::TMatrixTable tm = make_uniform_tmat(cl, 160.0, 7.5, t_l);

    korringa::PropagatorConfig prop_ref;
    prop_ref.mode = korringa::PropagatorMode::ShellGEMM;
    prop_ref.lattice_spacing_A = 0.0;
    auto plan_exact = korringa::build_rtr_plan(cl_exact, tm.k_tilde[0], prop_ref, &tm, 0, nullptr);
    auto plan_ref = korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_ref, &tm, 0, nullptr);

    korringa::PropagatorConfig prop_lat = prop_ref;
    prop_lat.lattice_spacing_A = a_lat;
    auto plan_lat = korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_lat, &tm, 0, nullptr);

    check_true(plan_lat->lattice_spacing_A == a_lat &&
                   plan_lat->lattice_coords.size() == static_cast<size_t>(cl.n_atoms()) * 3,
               "v0.1.5 lattice_spacing_A populates integer lattice_coords on FCC Cu(001)");
    check_true(!plan_lat->bond_shells.empty() &&
                   plan_lat->bond_shells.size() == plan_exact->bond_shells.size() &&
                   plan_lat->bond_shells.size() >= plan_ref->bond_shells.size(),
               "v0.1.5 lattice dedup recovers exact unjittered bond_shells count");

    const int n_dim = plan_ref->n_dim;
    std::vector<c64> X(static_cast<size_t>(n_dim) * 2, c64(0.0, 0.0));
    for (int i = 0; i < n_dim; ++i) {
        X[static_cast<size_t>(i * 2 + 0)] = c64(std::sin(0.11 * i), std::cos(0.07 * i));
        X[static_cast<size_t>(i * 2 + 1)] = c64(std::cos(0.13 * i), -std::sin(0.05 * i));
    }
    std::vector<c64> Y_ref(static_cast<size_t>(n_dim) * 2);
    std::vector<c64> Y_lat(static_cast<size_t>(n_dim) * 2);
    korringa::apply_g0_cpu_f64(*plan_ref, X.data(), Y_ref.data(), 2, false, false);
    korringa::apply_g0_cpu_f64(*plan_lat, X.data(), Y_lat.data(), 2, false, false);

    double diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < Y_ref.size(); ++i) {
        diff_sq += std::norm(Y_lat[i] - Y_ref[i]);
        ref_sq += std::norm(Y_ref[i]);
    }
    check_close(std::sqrt(diff_sq / std::max(ref_sq, 1e-30)), 0.0, 1e-11,
                "v0.1.5 lattice-dedup apply_g0 matches exact ShellGEMM");

    // Negative spacing throws std::invalid_argument
    korringa::PropagatorConfig prop_bad = prop_ref;
    prop_bad.lattice_spacing_A = -0.5;
    bool neg_threw = false;
    try {
        (void)korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_bad, &tm, 0, nullptr);
    } catch (const std::invalid_argument&) {
        neg_threw = true;
    }
    check_true(neg_threw, "v0.1.5 negative lattice_spacing_A throws std::invalid_argument");

    // Off-grid displacement falls back gracefully without error
    korringa::ClusterSpec cl_off = cl;
    cl_off.atoms[1].x += 0.25;
    auto plan_off = korringa::build_rtr_plan(cl_off, tm.k_tilde[0], prop_lat, &tm, 0, nullptr);
    check_true(plan_off->lattice_spacing_A == 0.0 && plan_off->lattice_coords.empty(),
               "v0.1.5 off-grid cluster gracefully disables integer-lattice dedup");
}

void test_v015_dwr_functional_bound() {
    constexpr int l_max = 3;
    korringa::ClusterSpec cl;
    cl.l_max = l_max;
    cl.emitter_index = 0;
    cl.V0_eV = 10.0;
    cl.temperature_K = 0.0;

    korringa::SpeciesSpec sp;
    sp.z_atomic = 29;
    sp.symbol = "Cu";
    sp.mass_amu = 63.546;
    sp.l_max = l_max;
    cl.species.push_back(sp);

    const double pos[4][3] = {
        {0.0, 0.0, 0.0},
        {2.05, 0.2, 0.1},
        {-0.3, 2.0, 0.5},
        {0.9, -1.2, 1.4},
    };
    for (int a = 0; a < 4; ++a) {
        korringa::AtomSite s;
        s.x = pos[a][0];
        s.y = pos[a][1];
        s.z = pos[a][2];
        s.z_atomic = 29;
        s.species_id = 0;
        s.l_max = l_max;
        cl.atoms.push_back(s);
    }

    std::vector<c64> t_l(static_cast<size_t>(l_max + 1));
    for (int l = 0; l <= l_max; ++l) {
        t_l[static_cast<size_t>(l)] =
            korringa::delta_to_t(c64(0.75 / static_cast<double>(l + 1), 0.015));
    }
    korringa::TMatrixTable tm = make_uniform_tmat(cl, 90.0, 7.0, t_l);

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_cfg, &tm, 0, nullptr);

    korringa::InitialStateSpec init;
    init.n_core = 1;
    init.l_core = 0;

    korringa::SolverConfig cfg_ref;
    cfg_ref.method = korringa::SolverMethod::DenseLU;
    cfg_ref.precision = korringa::PrecisionMode::FP64;
    cfg_ref.device = korringa::DeviceMode::CPU;
    cfg_ref.thermal_tmatrix = false;
    cfg_ref.compute_dwr_bound = false;
    auto ref_out = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_ref, nullptr, nullptr);

    korringa::SolverConfig cfg_no_dwr = cfg_ref;
    cfg_no_dwr.method = korringa::SolverMethod::FGMRES_P3_Ord2;
    cfg_no_dwr.tol = 0.2;
    cfg_no_dwr.gmres_restart = 1;
    cfg_no_dwr.max_iters = 1;
    cfg_no_dwr.compute_dwr_bound = false;
    auto out_no_dwr =
        korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_no_dwr, nullptr, nullptr);
    check_close(out_no_dwr.certificate.dwr_functional_bound, 0.0, 0.0,
                "v0.1.5 compute_dwr_bound=false keeps dwr_functional_bound == 0");

    korringa::SolverConfig cfg_dwr = cfg_no_dwr;
    cfg_dwr.compute_dwr_bound = true;
    auto out_dwr = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_dwr, nullptr, nullptr);
    check_true(std::isfinite(out_dwr.certificate.dwr_functional_bound) &&
                   out_dwr.certificate.dwr_functional_bound > 1e-8,
               "v0.1.5 compute_dwr_bound=true populates positive dwr_functional_bound");

    // Exact functional error for normalized D = C0 / ||C0||_F:
    //   F(X) = <D, X> / ||C0||_F => |F(X_exact) - F(X_hat)| == |z^* r| == dwr_functional_bound
    double b_norm_sq = 0.0;
    for (const c64& b : ref_out.C_direct) b_norm_sq += std::norm(b);
    const double b_norm = std::sqrt(b_norm_sq);
    c64 func_diff(0.0, 0.0);
    for (std::size_t i = 0; i < ref_out.C_total.size(); ++i) {
        c64 d_i = ref_out.C_direct[i] / b_norm;
        c64 dx_i = (ref_out.C_total[i] - out_dwr.C_total[i]) / b_norm;
        func_diff += std::conj(d_i) * dx_i;
    }
    const double abs_func_err = std::abs(func_diff);
    check_true(abs_func_err <= out_dwr.certificate.dwr_functional_bound + 1e-12,
               "v0.1.5 Forward |F - F_hat| <= dwr_functional_bound");
    check_close(abs_func_err, out_dwr.certificate.dwr_functional_bound, 1e-9,
                "v0.1.5 Forward DWR bound matches exact |z^* r|");

    // Also verify Reciprocity DWR certificate
    korringa::PostConfig post_cfg;
    post_cfg.device = korringa::DeviceMode::CPU;
    korringa::DetectorGrid grid;
    grid.theta_ext_deg = {0.0, 40.0};
    grid.phi_ext_deg = {0.0, 45.0};
    std::vector<c64> P_rhs(static_cast<size_t>(plan->n_dim * grid.size()), c64(0.0, 0.0));
    korringa::build_reciprocity_rhs(
        cl, plan->atom_lmax, plan->atom_offset, tm, 0, grid, post_cfg, nullptr, P_rhs.data(), nullptr);

    auto rec_ref = korringa::solve_ms_reciprocity(
        cl, tm, 0, *plan, cfg_ref, P_rhs.data(), grid.size(), nullptr, nullptr);
    auto rec_dwr = korringa::solve_ms_reciprocity(
        cl, tm, 0, *plan, cfg_dwr, P_rhs.data(), grid.size(), nullptr, nullptr);
    check_true(std::isfinite(rec_dwr.certificate.dwr_functional_bound) &&
                   rec_dwr.certificate.dwr_functional_bound > 1e-8,
               "v0.1.5 Reciprocity compute_dwr_bound=true populates positive dwr_functional_bound");
    double p_norm_sq = 0.0;
    for (const c64& p : P_rhs) p_norm_sq += std::norm(p);
    const double p_norm = std::sqrt(p_norm_sq);
    c64 rec_func_diff(0.0, 0.0);
    for (std::size_t i = 0; i < rec_ref.C_total.size(); ++i) {
        c64 d_i = P_rhs[i] / p_norm;
        c64 dw_i = (rec_ref.C_total[i] - rec_dwr.C_total[i]) / p_norm;
        rec_func_diff += std::conj(d_i) * dw_i;
    }
    check_close(std::abs(rec_func_diff), rec_dwr.certificate.dwr_functional_bound, 1e-9,
                "v0.1.5 Reciprocity DWR bound matches exact |z^* r|");
}

void test_v015_subnormal_1e300_krylov_solve() {
    constexpr int l_max = 3;
    korringa::ClusterSpec cl = make_homonuclear_dimer(2.3, l_max, 0.0, 10.0);
    std::vector<c64> t_l(static_cast<size_t>(l_max + 1));
    for (int l = 0; l <= l_max; ++l) {
        t_l[static_cast<size_t>(l)] =
            korringa::delta_to_t(c64(0.35 / static_cast<double>(l + 1), 0.02));
    }
    korringa::TMatrixTable tm = make_uniform_tmat(cl, 140.0, 7.5, t_l);

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_cfg, &tm, 0, nullptr);
    const int n_dim = plan->n_dim;
    const int q_cols = 2;

    std::vector<c64> P_unit(static_cast<size_t>(n_dim * q_cols));
    std::vector<c64> P_sub(static_cast<size_t>(n_dim * q_cols));
    std::vector<c64> P_mix(static_cast<size_t>(n_dim * q_cols));
    for (int r = 0; r < n_dim; ++r) {
        c64 v0(std::cos(0.17 * r + 0.3), std::sin(0.23 * r - 0.1));
        c64 v1(std::sin(0.13 * r + 0.5), -std::cos(0.19 * r + 0.2));
        P_unit[static_cast<size_t>(r * q_cols + 0)] = v0;
        P_unit[static_cast<size_t>(r * q_cols + 1)] = v1;
        P_sub[static_cast<size_t>(r * q_cols + 0)] = 1.0e-300 * v0;
        P_sub[static_cast<size_t>(r * q_cols + 1)] = 1.0e-300 * v1;
        P_mix[static_cast<size_t>(r * q_cols + 0)] = 1.0e-300 * v0;
        P_mix[static_cast<size_t>(r * q_cols + 1)] = v1;
    }

    korringa::SolverConfig cfg_ref;
    cfg_ref.method = korringa::SolverMethod::DenseLU;
    cfg_ref.precision = korringa::PrecisionMode::FP64;
    cfg_ref.device = korringa::DeviceMode::CPU;
    cfg_ref.thermal_tmatrix = false;
    auto ref_out = korringa::solve_ms_reciprocity(
        cl, tm, 0, *plan, cfg_ref, P_unit.data(), q_cols, nullptr, nullptr);

    korringa::SolverConfig cfg_kry;
    cfg_kry.method = korringa::SolverMethod::FGMRES_P3_Ord2;
    cfg_kry.precision = korringa::PrecisionMode::MixedFP32_FP64;
    cfg_kry.device = korringa::DeviceMode::CPU;
    cfg_kry.thermal_tmatrix = false;
    cfg_kry.tol = 1e-10;
    cfg_kry.max_iters = 80;

    auto sub_out = korringa::solve_ms_reciprocity(
        cl, tm, 0, *plan, cfg_kry, P_sub.data(), q_cols, nullptr, nullptr);
    auto mix_out = korringa::solve_ms_reciprocity(
        cl, tm, 0, *plan, cfg_kry, P_mix.data(), q_cols, nullptr, nullptr);

    bool sub_finite = true;
    double sub_diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < ref_out.C_total.size(); ++i) {
        c64 got = sub_out.C_total[i];
        if (!std::isfinite(got.real()) || !std::isfinite(got.imag())) sub_finite = false;
        c64 rescaled(got.real() / 1.0e-300, got.imag() / 1.0e-300);
        sub_diff_sq += std::norm(rescaled - ref_out.C_total[i]);
        ref_sq += std::norm(ref_out.C_total[i]);
    }
    check_true(sub_finite && std::isfinite(sub_out.timings.final_rel_residual) &&
                   sub_out.timings.final_rel_residual < 1e-8,
               "v0.1.5 1e-300 subnormal RHS Krylov solve is finite with residual < 1e-8");
    check_close(std::sqrt(sub_diff_sq / std::max(ref_sq, 1e-30)), 0.0, 1e-8,
                "v0.1.5 1e-300 subnormal RHS Krylov solution matches DenseLU after rescaling");

    bool mix_finite = true;
    double mix_diff_sq = 0.0;
    for (int r = 0; r < n_dim; ++r) {
        c64 g0 = mix_out.C_total[static_cast<size_t>(r * q_cols + 0)];
        c64 g1 = mix_out.C_total[static_cast<size_t>(r * q_cols + 1)];
        if (!std::isfinite(g0.real()) || !std::isfinite(g0.imag()) ||
            !std::isfinite(g1.real()) || !std::isfinite(g1.imag())) {
            mix_finite = false;
        }
        c64 r0(g0.real() / 1.0e-300, g0.imag() / 1.0e-300);
        mix_diff_sq += std::norm(r0 - ref_out.C_total[static_cast<size_t>(r * q_cols + 0)]);
        mix_diff_sq += std::norm(g1 - ref_out.C_total[static_cast<size_t>(r * q_cols + 1)]);
    }
    check_true(mix_finite && mix_out.timings.final_rel_residual < 1e-8,
               "v0.1.5 mixed [1e-300, 1.0] batched Krylov solve converges cleanly");
    check_close(std::sqrt(mix_diff_sq / std::max(ref_sq, 1e-30)), 0.0, 1e-8,
                "v0.1.5 mixed [1e-300, 1.0] Krylov solution matches DenseLU");
}

korringa::ClusterSpec make_symmetric_cu001_9atom(int l_max, double a_fcc = 3.615) {
    korringa::ClusterSpec cl;
    cl.l_max = l_max;
    cl.emitter_index = 0;
    cl.z_surf = 1.0;
    cl.V0_eV = 10.0;
    cl.temperature_K = 0.0;

    korringa::SpeciesSpec sp;
    sp.z_atomic = 29;
    sp.symbol = "Cu";
    sp.mass_amu = 63.546;
    sp.debye_temp_K = 343.0;
    sp.u2_3d_A2 = 0.0;
    sp.l_max = l_max;
    cl.species.push_back(sp);

    const double h = 0.5 * a_fcc;
    const double coords[9][3] = {
        { 0.0,  0.0, -h},
        {   h,    h, -h},
        {  -h,    h, -h},
        {   h,   -h, -h},
        {  -h,   -h, -h},
        {   h,  0.0, 0.0},
        {  -h,  0.0, 0.0},
        { 0.0,    h, 0.0},
        { 0.0,   -h, 0.0},
    };
    for (int a = 0; a < 9; ++a) {
        korringa::AtomSite s;
        s.x = coords[a][0];
        s.y = coords[a][1];
        s.z = coords[a][2];
        s.z_atomic = 29;
        s.species_id = 0;
        s.l_max = l_max;
        s.u2_3d_A2 = 0.0;
        cl.atoms.push_back(s);
    }
    return cl;
}

korringa::ClusterSpec make_fcc_cu13_cluster(int l_max, double a_fcc = 3.615) {
    korringa::ClusterSpec cl;
    cl.l_max = l_max;
    cl.emitter_index = 0;
    cl.z_surf = 1.0;
    cl.V0_eV = 10.5;
    cl.temperature_K = 300.0;

    korringa::SpeciesSpec sp;
    sp.z_atomic = 29;
    sp.symbol = "Cu";
    sp.mass_amu = 63.546;
    sp.debye_temp_K = 343.0;
    sp.l_max = l_max;
    cl.species.push_back(sp);

    const double h = 0.5 * a_fcc;
    auto push_atom = [&](double x, double y, double z) {
        korringa::AtomSite s;
        s.x = x;
        s.y = y;
        s.z = z;
        s.z_atomic = 29;
        s.species_id = 0;
        s.l_max = l_max;
        cl.atoms.push_back(s);
    };
    push_atom(0.0, 0.0, 0.0);
    for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
            push_atom(sx * h, sy * h, 0.0);
            push_atom(sx * h, 0.0, sy * h);
            push_atom(0.0, sx * h, sy * h);
        }
    }
    return cl;
}

void test_v016_reflection_2d_sectors() {
    constexpr int l_max = 3;
    korringa::ClusterSpec cl = make_symmetric_cu001_9atom(l_max);
    std::vector<c64> t_l(static_cast<size_t>(l_max + 1));
    for (int l = 0; l <= l_max; ++l) {
        t_l[static_cast<size_t>(l)] =
            korringa::delta_to_t(c64(0.45 / static_cast<double>(l + 1), 0.02));
    }
    korringa::TMatrixTable tm = make_uniform_tmat(cl, 120.0, 7.5, t_l);

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_cfg, &tm, 0, nullptr);
    const int n_atoms = cl.n_atoms();
    const int n_dim = plan->n_dim;
    const int n_ch = korringa::n_channels(l_max);

    // 1. Off-sector vanishing < 1e-13 under exact 2D (+/-1, +/-1) sector projectors P_s
    std::vector<c64> t_diag(static_cast<size_t>(n_dim), c64(0.0, 0.0));
    for (int a = 0; a < n_atoms; ++a) {
        for (int l = 0; l <= l_max; ++l) {
            for (int m = -l; m <= l; ++m) {
                t_diag[static_cast<size_t>(a * n_ch + korringa::lm_to_L(l, m))] =
                    t_l[static_cast<size_t>(l)];
            }
        }
    }
    std::vector<c64> A_col(static_cast<size_t>(n_dim) * n_dim, c64(0.0, 0.0));
    korringa::assemble_system_matrix_cpu_f64(*plan, t_diag.data(), A_col.data(), false);

    constexpr int flips[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    std::vector<int> img[4];
    std::vector<double> sgn[4];
    for (int g = 0; g < 4; ++g) {
        img[g].resize(static_cast<size_t>(n_dim));
        sgn[g].resize(static_cast<size_t>(n_dim));
        const double fx = flips[g][0] ? -1.0 : 1.0;
        const double fy = flips[g][1] ? -1.0 : 1.0;
        const bool rev_m = (flips[g][0] != flips[g][1]);
        const bool flip_y = (flips[g][1] != 0);
        for (int a = 0; a < n_atoms; ++a) {
            int match = -1;
            for (int b = 0; b < n_atoms; ++b) {
                if (std::abs(cl.atoms[b].x - fx * cl.atoms[a].x) < 1e-9 &&
                    std::abs(cl.atoms[b].y - fy * cl.atoms[a].y) < 1e-9 &&
                    std::abs(cl.atoms[b].z - cl.atoms[a].z) < 1e-9) {
                    match = b;
                    break;
                }
            }
            check_true(match >= 0, "v0.1.6 Cu(001) 9-atom cluster has exact mirror partner");
            for (int l = 0; l <= l_max; ++l) {
                for (int m = -l; m <= l; ++m) {
                    int i = a * n_ch + korringa::lm_to_L(l, m);
                    int m_img = rev_m ? -m : m;
                    img[g][static_cast<size_t>(i)] = match * n_ch + korringa::lm_to_L(l, m_img);
                    sgn[g][static_cast<size_t>(i)] = (flip_y && (std::abs(m) & 1)) ? -1.0 : 1.0;
                }
            }
        }
    }

    constexpr int sectors[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    std::vector<c64> v_raw(static_cast<size_t>(n_dim));
    for (int i = 0; i < n_dim; ++i) {
        v_raw[static_cast<size_t>(i)] = c64(std::cos(0.19 * i + 0.3), std::sin(0.27 * i - 0.5));
    }

    auto project_sector = [&](int s, const std::vector<c64>& x_in) -> std::vector<c64> {
        const double sx = static_cast<double>(sectors[s][0]);
        const double sy = static_cast<double>(sectors[s][1]);
        const double chi[4] = {1.0, sx, sy, sx * sy};
        std::vector<c64> y_out(static_cast<size_t>(n_dim), c64(0.0, 0.0));
        for (int g = 0; g < 4; ++g) {
            for (int i = 0; i < n_dim; ++i) {
                y_out[static_cast<size_t>(img[g][static_cast<size_t>(i)])] +=
                    0.25 * chi[g] * sgn[g][static_cast<size_t>(i)] * x_in[static_cast<size_t>(i)];
            }
        }
        return y_out;
    };

    double max_off_sector = 0.0;
    for (int s = 0; s < 4; ++s) {
        std::vector<c64> xs = project_sector(s, v_raw);
        std::vector<c64> axs(static_cast<size_t>(n_dim), c64(0.0, 0.0));
        for (int col = 0; col < n_dim; ++col) {
            for (int row = 0; row < n_dim; ++row) {
                axs[static_cast<size_t>(row)] +=
                    A_col[static_cast<size_t>(col) * n_dim + row] * xs[static_cast<size_t>(col)];
            }
        }
        for (int sp = 0; sp < 4; ++sp) {
            if (sp == s) continue;
            std::vector<c64> rem = project_sector(sp, axs);
            double n2 = 0.0;
            for (const c64& z : rem) n2 += std::norm(z);
            max_off_sector = std::max(max_off_sector, std::sqrt(n2));
        }
    }
    check_close(max_off_sector, 0.0, 1e-13,
                "v0.1.6 2D (+/-1,+/-1) off-sector coupling vanishes (< 1e-13)");

    // 2. Reflection2D vs DenseLU FP64 (< 1e-11) for Forward & Reciprocity + arbitrary polarization
    korringa::InitialStateSpec init;
    init.n_core = 2;
    init.l_core = 1; // 2p (q_rhs = 6)

    korringa::PostConfig post_cfg;
    post_cfg.pol_mode = korringa::PolarizationMode::FixedLinear;
    post_cfg.use_pol_vec = true;
    post_cfg.pol_vec[0] = c64(0.55, 0.25);
    post_cfg.pol_vec[1] = c64(-0.30, 0.45);
    post_cfg.pol_vec[2] = c64(0.50, -0.32);
    post_cfg.barrier_model = korringa::BarrierModel::SharpSnell;
    post_cfg.device = korringa::DeviceMode::CPU;

    korringa::DetectorGrid grid;
    grid.theta_ext_deg = {12.0, 34.0, 58.0};
    grid.phi_ext_deg = {19.0, 73.0, 211.0};

    korringa::SolverConfig cfg_lu;
    cfg_lu.method = korringa::SolverMethod::DenseLU;
    cfg_lu.precision = korringa::PrecisionMode::FP64;
    cfg_lu.device = korringa::DeviceMode::CPU;
    cfg_lu.thermal_tmatrix = false;
    cfg_lu.enable_reflection_symmetry = false;

    korringa::SolverConfig cfg_refl = cfg_lu;
    cfg_refl.method = korringa::SolverMethod::Auto;
    cfg_refl.enable_reflection_symmetry = true;

    auto fwd_lu = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_lu, nullptr, nullptr);
    auto fwd_rf = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_refl, nullptr, nullptr);
    check_true(fwd_rf.timings.method_used == "Reflection2D",
               "v0.1.6 Forward symmetric Cu(001) uses Reflection2D");

    double fwd_diff2 = 0.0, fwd_ref2 = 0.0;
    for (std::size_t i = 0; i < fwd_lu.C_total.size(); ++i) {
        fwd_diff2 += std::norm(fwd_rf.C_total[i] - fwd_lu.C_total[i]);
        fwd_ref2 += std::norm(fwd_lu.C_total[i]);
    }
    check_close(std::sqrt(fwd_diff2 / std::max(fwd_ref2, 1e-30)), 0.0, 1e-11,
                "v0.1.6 Reflection2D Forward C_total matches DenseLU FP64 (< 1e-11)");

    auto post_lu = korringa::eval_post_forward(
        cl, init, plan->atom_lmax, plan->atom_offset, tm, 0,
        fwd_lu.C_total.data(), fwd_lu.q_rhs, grid, post_cfg, fwd_lu.C_direct.data(), nullptr);
    auto post_rf = korringa::eval_post_forward(
        cl, init, plan->atom_lmax, plan->atom_offset, tm, 0,
        fwd_rf.C_total.data(), fwd_rf.q_rhs, grid, post_cfg, fwd_rf.C_direct.data(), nullptr);
    double max_int_fwd = 0.0;
    for (int d = 0; d < grid.size(); ++d) {
        max_int_fwd = std::max(max_int_fwd,
                               std::abs(post_rf.intensity[static_cast<size_t>(d)] -
                                        post_lu.intensity[static_cast<size_t>(d)]) /
                                   std::max(1e-30, std::abs(post_lu.intensity[static_cast<size_t>(d)])));
    }
    check_close(max_int_fwd, 0.0, 1e-11,
                "v0.1.6 Reflection2D Forward arbitrary-pol intensity matches DenseLU FP64 (< 1e-11)");

    std::vector<c64> P_rhs(static_cast<size_t>(n_dim * grid.size()), c64(0.0, 0.0));
    korringa::build_reciprocity_rhs(
        cl, plan->atom_lmax, plan->atom_offset, tm, 0, grid, post_cfg, nullptr, P_rhs.data(), nullptr);
    auto rec_lu = korringa::solve_ms_reciprocity(
        cl, tm, 0, *plan, cfg_lu, P_rhs.data(), grid.size(), nullptr, nullptr);
    auto rec_rf = korringa::solve_ms_reciprocity(
        cl, tm, 0, *plan, cfg_refl, P_rhs.data(), grid.size(), nullptr, nullptr);
    check_true(rec_rf.timings.method_used == "Reflection2D",
               "v0.1.6 Reciprocity symmetric Cu(001) uses Reflection2D");

    double rec_diff2 = 0.0, rec_ref2 = 0.0;
    for (std::size_t i = 0; i < rec_lu.C_total.size(); ++i) {
        rec_diff2 += std::norm(rec_rf.C_total[i] - rec_lu.C_total[i]);
        rec_ref2 += std::norm(rec_lu.C_total[i]);
    }
    check_close(std::sqrt(rec_diff2 / std::max(rec_ref2, 1e-30)), 0.0, 1e-11,
                "v0.1.6 Reflection2D Reciprocity W matches DenseLU FP64 (< 1e-11)");

    auto rpost_lu = korringa::eval_post_reciprocity(
        cl, init, plan->atom_lmax, plan->atom_offset, tm, 0, rec_lu.C_total.data(), grid, post_cfg, nullptr);
    auto rpost_rf = korringa::eval_post_reciprocity(
        cl, init, plan->atom_lmax, plan->atom_offset, tm, 0, rec_rf.C_total.data(), grid, post_cfg, nullptr);
    double max_int_rec = 0.0;
    for (int d = 0; d < grid.size(); ++d) {
        max_int_rec = std::max(max_int_rec,
                               std::abs(rpost_rf.intensity[static_cast<size_t>(d)] -
                                        rpost_lu.intensity[static_cast<size_t>(d)]) /
                                   std::max(1e-30, std::abs(rpost_lu.intensity[static_cast<size_t>(d)])));
    }
    check_close(max_int_rec, 0.0, 1e-11,
                "v0.1.6 Reflection2D Reciprocity arbitrary-pol intensity matches DenseLU FP64 (< 1e-11)");

    // 3. Asymmetric fallback check (fallback_reason == "no_2d_reflection_symmetry")
    korringa::ClusterSpec cl_asym = cl;
    cl_asym.atoms[1].x += 0.21;
    auto plan_asym = korringa::build_rtr_plan(cl_asym, tm.k_tilde[0], prop_cfg, &tm, 0, nullptr);
    korringa::SolverConfig cfg_asym = cfg_refl;
    cfg_asym.method = korringa::SolverMethod::FGMRES_P3_Ord2;
    cfg_asym.tol = 1e-10;
    auto asym_out =
        korringa::solve_ms_forward(cl_asym, init, 0, tm, 0, *plan_asym, cfg_asym, nullptr, nullptr);
    check_true(asym_out.timings.method_used != "Reflection2D" &&
                   asym_out.timings.fallback_reason == "no_2d_reflection_symmetry",
               "v0.1.6 asymmetric cluster falls back cleanly with fallback_reason == 'no_2d_reflection_symmetry'");
}

void test_v016_frame_q_and_axial_symmetry() {
    const auto Q = korringa::frame_q_matrix();
    double max_ortho = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double dot = 0.0;
            for (int k = 0; k < 3; ++k) dot += Q[static_cast<size_t>(k * 3 + i)] * Q[static_cast<size_t>(k * 3 + j)];
            max_ortho = std::max(max_ortho, std::abs(dot - (i == j ? 1.0 : 0.0)));
        }
    }
    check_close(max_ortho, 0.0, 1e-14, "v0.1.6 frame_q_matrix() is orthonormal");

    double r_p = 0.0, a_p = 0.0, b_p = 0.0;
    double r_m = 0.0, a_m = 0.0, b_m = 0.0;
    korringa::compute_frame_q_bond_angles(0.0, 0.0, 2.55, r_p, a_p, b_p);
    korringa::compute_frame_q_bond_angles(0.0, 0.0, -2.55, r_m, a_m, b_m);
    check_close(r_p, 2.55, 1e-14, "v0.1.6 FRAME_Q +z axial bond length preserved");
    check_close(r_m, 2.55, 1e-14, "v0.1.6 FRAME_Q -z axial bond length preserved");
    check_true(std::sin(b_p) > 0.2 && std::sin(b_m) > 0.2,
               "v0.1.6 FRAME_Q shifts theta=0,pi axial bonds away from z-axis coordinate poles");

    // Cluster containing BOTH axial (theta=0, pi) and non-axial 3D bonds
    constexpr int l_max = 5;
    korringa::ClusterSpec cl;
    cl.l_max = l_max;
    cl.emitter_index = 0;
    cl.V0_eV = 10.0;
    cl.temperature_K = 0.0;

    korringa::SpeciesSpec sp;
    sp.z_atomic = 29;
    sp.symbol = "Cu";
    sp.mass_amu = 63.546;
    sp.l_max = l_max;
    cl.species.push_back(sp);

    const double coords[5][3] = {
        { 0.0,  0.0,  0.0},
        { 0.0,  0.0,  2.55},  // theta = 0 axial
        { 0.0,  0.0, -2.55},  // theta = pi axial
        { 1.85, -1.10, 0.72}, // non-axial
        {-0.95,  2.05, -1.30} // non-axial
    };
    for (int a = 0; a < 5; ++a) {
        korringa::AtomSite s;
        s.x = coords[a][0];
        s.y = coords[a][1];
        s.z = coords[a][2];
        s.z_atomic = 29;
        s.species_id = 0;
        s.l_max = l_max;
        cl.atoms.push_back(s);
    }

    const c64 k_tilde = korringa::compute_k_tilde(160.0, 10.0, 0.0, 7.5);
    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, k_tilde, prop_cfg, nullptr, 0, nullptr);
    const int n_dim = plan->n_dim;
    const int q_cols = 3;

    std::vector<c64> X(static_cast<size_t>(n_dim * q_cols));
    for (int r = 0; r < n_dim; ++r) {
        for (int c = 0; c < q_cols; ++c) {
            X[static_cast<size_t>(r * q_cols + c)] =
                c64(std::cos(0.13 * r + 0.7 * c), std::sin(0.21 * r - 0.3 * c));
        }
    }

    for (bool tr : {false, true}) {
        for (bool conj : {false, true}) {
            std::vector<c64> Y_ref(static_cast<size_t>(n_dim * q_cols), c64(0.0, 0.0));
            std::vector<c64> Y_fq(static_cast<size_t>(n_dim * q_cols), c64(0.0, 0.0));
            korringa::apply_g0_cpu_f64(*plan, X.data(), Y_ref.data(), q_cols, tr, conj);
            korringa::apply_g0_via_frame_q_cpu(cl, *plan, X.data(), Y_fq.data(), q_cols, tr, conj);

            double d2 = 0.0, r2 = 0.0;
            for (std::size_t i = 0; i < Y_ref.size(); ++i) {
                d2 += std::norm(Y_fq[i] - Y_ref[i]);
                r2 += std::norm(Y_ref[i]);
            }
            double rel = std::sqrt(d2 / std::max(r2, 1e-30));
            check_close(rel, 0.0, 1e-13,
                        "v0.1.6 apply_g0_via_frame_q_cpu matches apply_g0_cpu_f64 (< 1e-13)");
        }
    }
}

void test_v016_cbs_35ev_and_pencil_rho() {
    // 1. Native Cu 13-atom FCC cluster at 35 eV: CBS converges (< 1e-6) and Auto != CBS
    constexpr int l_max = 4;
    korringa::ClusterSpec cl = make_fcc_cu13_cluster(l_max);
    korringa::InitialStateSpec init;
    init.n_core = 3;
    init.l_core = 1;

    korringa::PotentialConfig pot_cfg;
    pot_cfg.l_max = l_max;
    pot_cfg.imfp_model = korringa::ImfpModel::TPP2M;
    pot_cfg.thermal_model = korringa::ThermalModel::BrouderDebye;
    pot_cfg.device = korringa::DeviceMode::CPU;

    const std::vector<double> energies = {35.0};
    auto pot = korringa::build_cluster_potential(cl, init, pot_cfg, nullptr, nullptr);
    auto ph = korringa::compute_phase_shifts(cl, pot, init, energies, pot_cfg, nullptr);
    auto tm = korringa::compute_tmatrix(ph, cl, pot_cfg, cl.temperature_K, true, nullptr);

    korringa::PropagatorConfig prop_cfg;
    prop_cfg.mode = korringa::PropagatorMode::PairRTR;
    auto plan = korringa::build_rtr_plan(cl, tm.k_tilde[0], prop_cfg, &tm, 0, nullptr);

    korringa::SolverConfig cfg_lu;
    cfg_lu.method = korringa::SolverMethod::DenseLU;
    cfg_lu.precision = korringa::PrecisionMode::FP64;
    cfg_lu.device = korringa::DeviceMode::CPU;
    auto sol_lu = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_lu, nullptr, nullptr);

    korringa::SolverConfig cfg_cbs;
    cfg_cbs.method = korringa::SolverMethod::CBS;
    cfg_cbs.precision = korringa::PrecisionMode::FP64;
    cfg_cbs.device = korringa::DeviceMode::CPU;
    cfg_cbs.tol = 1e-8;
    cfg_cbs.max_iters = 250;
    cfg_cbs.cbs_use_osnabrugge_shift = true;
    auto sol_cbs = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan, cfg_cbs, nullptr, nullptr);
    check_true(sol_cbs.timings.method_used == "CBS" &&
                   std::isfinite(sol_cbs.timings.final_rel_residual) &&
                   sol_cbs.timings.final_rel_residual < 1e-6,
               "v0.1.6 CBS at 35 eV converges with rel_residual < 1e-6");

    double cbs_d2 = 0.0, lu_r2 = 0.0;
    for (std::size_t i = 0; i < sol_lu.C_total.size(); ++i) {
        cbs_d2 += std::norm(sol_cbs.C_total[i] - sol_lu.C_total[i]);
        lu_r2 += std::norm(sol_lu.C_total[i]);
    }
    check_close(std::sqrt(cbs_d2 / std::max(lu_r2, 1e-30)), 0.0, 1e-5,
                "v0.1.6 CBS 35 eV matches DenseLU FP64");

    // Auto at 35 eV with q_rhs = 3 (1s) and N >= 256 must NOT pick CBS (picks FGMRES_P3_Ord2 / P2_Core)
    korringa::InitialStateSpec init_1s;
    init_1s.n_core = 1;
    init_1s.l_core = 0;
    korringa::SolverConfig cfg_auto;
    cfg_auto.method = korringa::SolverMethod::Auto;
    cfg_auto.device = korringa::DeviceMode::CPU;
    auto sol_auto = korringa::solve_ms_forward(cl, init_1s, 0, tm, 0, *plan, cfg_auto, nullptr, nullptr);
    check_true(sol_auto.timings.method_used != "CBS",
               "v0.1.6 Auto at 35 eV never selects CBS (preserves Lock 7)");

    // 2. estimate_pencil_spectral_radius matches exact zgeev_ of (1 - omega)*I + omega*K (< 1e-10)
    {
        constexpr int l_small = 2;
        korringa::ClusterSpec cl_p = make_homonuclear_dimer(2.4, l_small, 0.0, 10.0);
        std::vector<c64> t_p(static_cast<size_t>(l_small + 1));
        for (int l = 0; l <= l_small; ++l) {
            t_p[static_cast<size_t>(l)] =
                korringa::delta_to_t(c64(0.42 / static_cast<double>(l + 1), 0.015));
        }
        korringa::TMatrixTable tm_p = make_uniform_tmat(cl_p, 80.0, 7.0, t_p);
        auto plan_p = korringa::build_rtr_plan(cl_p, tm_p.k_tilde[0], prop_cfg, &tm_p, 0, nullptr);
        const int n_p = plan_p->n_dim;
        std::vector<c64> td_p(static_cast<size_t>(n_p), c64(0.0, 0.0));
        const int n_ch_p = korringa::n_channels(l_small);
        for (int a = 0; a < 2; ++a) {
            for (int l = 0; l <= l_small; ++l) {
                for (int m = -l; m <= l; ++m) {
                    td_p[static_cast<size_t>(a * n_ch_p + korringa::lm_to_L(l, m))] =
                        t_p[static_cast<size_t>(l)];
                }
            }
        }
        std::vector<c64> A_p(static_cast<size_t>(n_p) * n_p, c64(0.0, 0.0));
        korringa::assemble_system_matrix_cpu_f64(*plan_p, td_p.data(), A_p.data(), false);

        for (const c64& omega : {c64(1.0, 0.0), c64(0.65, 0.25)}) {
            std::vector<c64> G_mat(static_cast<size_t>(n_p) * n_p, c64(0.0, 0.0));
            for (int c = 0; c < n_p; ++c) {
                for (int r = 0; r < n_p; ++r) {
                    c64 k_rc = (r == c ? c64(1.0, 0.0) : c64(0.0, 0.0)) -
                               A_p[static_cast<size_t>(c) * n_p + r];
                    G_mat[static_cast<size_t>(c) * n_p + r] =
                        ((r == c) ? (c64(1.0, 0.0) - omega) : c64(0.0, 0.0)) + omega * k_rc;
                }
            }
            std::vector<c64> w_eig(static_cast<size_t>(n_p));
            const char jobn = 'N';
            int ld = 1, lwork = -1, info = 0;
            c64 wq(0.0, 0.0);
            std::vector<double> rwork(static_cast<size_t>(2 * n_p), 0.0);
            zgeev_(&jobn, &jobn, &n_p, G_mat.data(), &n_p, w_eig.data(),
                   nullptr, &ld, nullptr, &ld, &wq, &lwork, rwork.data(), &info);
            lwork = std::max(1, static_cast<int>(wq.real()) + 1);
            std::vector<c64> work(static_cast<size_t>(lwork));
            zgeev_(&jobn, &jobn, &n_p, G_mat.data(), &n_p, w_eig.data(),
                   nullptr, &ld, nullptr, &ld, work.data(), &lwork, rwork.data(), &info);
            check_true(info == 0, "v0.1.6 zgeev_ exact spectral radius reference succeeds");
            double rho_exact = 0.0;
            for (const c64& lam : w_eig) rho_exact = std::max(rho_exact, std::abs(lam));

            double rho_pencil = korringa::estimate_pencil_spectral_radius(
                cl_p, plan_p.get(), nullptr, tm_p, 0, omega, false, 20);
            check_close(rho_pencil, rho_exact, 1e-10,
                        "v0.1.6 estimate_pencil_spectral_radius matches exact zgeev_ (< 1e-10)");
        }
    }

    // 3. Multi-atom COCG (cocg_block_atoms=2) matches DenseLU FP64 (< 1e-10)
    {
        constexpr int l_cocg = 3;
        korringa::ClusterSpec cl_c = make_symmetric_cu001_9atom(l_cocg);
        std::vector<c64> t_c(static_cast<size_t>(l_cocg + 1));
        for (int l = 0; l <= l_cocg; ++l) {
            t_c[static_cast<size_t>(l)] =
                korringa::delta_to_t(c64(0.35 / static_cast<double>(l + 1), 0.02));
        }
        korringa::TMatrixTable tm_c = make_uniform_tmat(cl_c, 120.0, 7.5, t_c);
        auto plan_c = korringa::build_rtr_plan(cl_c, tm_c.k_tilde[0], prop_cfg, &tm_c, 0, nullptr);

        korringa::InitialStateSpec init_c;
        init_c.n_core = 1;
        init_c.l_core = 0;

        korringa::SolverConfig cfg_ref;
        cfg_ref.method = korringa::SolverMethod::DenseLU;
        cfg_ref.precision = korringa::PrecisionMode::FP64;
        cfg_ref.device = korringa::DeviceMode::CPU;
        cfg_ref.thermal_tmatrix = false;
        auto ref_c = korringa::solve_ms_forward(cl_c, init_c, 0, tm_c, 0, *plan_c, cfg_ref, nullptr, nullptr);

        korringa::SolverConfig cfg_cocg2 = cfg_ref;
        cfg_cocg2.method = korringa::SolverMethod::COCG;
        cfg_cocg2.tol = 1e-12;
        cfg_cocg2.max_iters = 250;
        cfg_cocg2.cocg_block_atoms = 2;
        auto cocg2 = korringa::solve_ms_forward(cl_c, init_c, 0, tm_c, 0, *plan_c, cfg_cocg2, nullptr, nullptr);

        check_true(cocg2.timings.method_used == "COCG" &&
                       std::isfinite(cocg2.timings.final_rel_residual) &&
                       cocg2.timings.final_rel_residual < 1e-10,
                   "v0.1.6 multi-atom COCG (cocg_block_atoms=2) converges < 1e-10");
        double d2 = 0.0, r2 = 0.0;
        for (std::size_t i = 0; i < ref_c.C_total.size(); ++i) {
            d2 += std::norm(cocg2.C_total[i] - ref_c.C_total[i]);
            r2 += std::norm(ref_c.C_total[i]);
        }
        check_close(std::sqrt(d2 / std::max(r2, 1e-30)), 0.0, 1e-10,
                    "v0.1.6 multi-atom COCG (cocg_block_atoms=2) matches DenseLU FP64 (< 1e-10)");
    }
}

void test_v050_reciprocity_pcocr_pointgroup_and_shells() {
    std::cout << "\n[v0.5.0] Layer-6 Reciprocity, Block_PCOCR, StarRoot, ±R Half-Storage & Point-Group\n";
    // Build a C4v symmetric 9-atom Cu(001) cluster (1 emitter + 4 NN in-plane + 4 below)
    korringa::ClusterSpec cl;
    cl.l_max = 3;
    cl.V0_eV = 10.0;
    cl.species.push_back({29, "Cu"});
    cl.atoms.push_back({0.0, 0.0, 0.0, 29, 0, -1, -1.0, -1.0});
    const double d = 2.556;
    const double z_sub = -1.807;
    cl.atoms.push_back({ d, 0.0, 0.0, 29, 0, -1, -1.0, -1.0});
    cl.atoms.push_back({-d, 0.0, 0.0, 29, 0, -1, -1.0, -1.0});
    cl.atoms.push_back({0.0,  d, 0.0, 29, 0, -1, -1.0, -1.0});
    cl.atoms.push_back({0.0, -d, 0.0, 29, 0, -1, -1.0, -1.0});
    cl.atoms.push_back({ 0.5 * d,  0.5 * d, z_sub, 29, 0, -1, -1.0, -1.0});
    cl.atoms.push_back({-0.5 * d,  0.5 * d, z_sub, 29, 0, -1, -1.0, -1.0});
    cl.atoms.push_back({ 0.5 * d, -0.5 * d, z_sub, 29, 0, -1, -1.0, -1.0});
    cl.atoms.push_back({-0.5 * d, -0.5 * d, z_sub, 29, 0, -1, -1.0, -1.0});

    // Synthetic smooth low-KE T-matrix (E_k = 20 eV, strong scattering)
    korringa::TMatrixTable tm;
    tm.n_types = 1;
    tm.l_max = cl.l_max;
    tm.energies_ext_eV = {20.0};
    tm.k_tilde = {korringa::c64(2.8, 0.08)};
    tm.t_bare.resize(cl.l_max + 1);
    tm.t_thermal.resize(cl.l_max + 1);
    const korringa::c64 phases[4] = {
        {0.35, -0.22}, {-0.28, -0.18}, {0.42, -0.35}, {0.11, -0.05}
    };
    for (int l = 0; l <= cl.l_max; ++l) {
        tm.t_bare[l] = phases[l];
        tm.t_thermal[l] = phases[l];
    }

    korringa::PropagatorConfig pcfg;
    pcfg.mode = korringa::PropagatorMode::PairRTR;
    pcfg.precision = korringa::PrecisionMode::FP64;
    pcfg.device = korringa::DeviceMode::CPU;
    auto plan_rtr = korringa::build_rtr_plan(cl, tm.k_tilde[0], pcfg, &tm, 0, nullptr);

    // Oracle 1: Live 1e-15 reciprocity probe on A_nat = P_tilde T^{-1} - P_tilde G^0
    double asym = korringa::probe_reciprocity_symmetry(cl, plan_rtr.get(), nullptr, tm, 0, false, 1e-12);
    check_true(std::isfinite(asym) && asym < 1e-13,
               "v0.5.0 Layer-6 reciprocity probe |u^T A_nat v - v^T A_nat u| < 1e-13");

    // Oracle 2: ±R half-storage ShellGEMM vs PairRTR across ALL 4 (transpose, conjugate) flags
    korringa::PropagatorConfig pcfg_sh = pcfg;
    pcfg_sh.mode = korringa::PropagatorMode::ShellGEMM;
    pcfg_sh.shell_min_batch = 2;
    pcfg_sh.device = korringa::DeviceMode::Auto; // activates G_block +-R half-storage when CUDA backend registered
    auto plan_sh = korringa::build_rtr_plan(cl, tm.k_tilde[0], pcfg_sh, &tm, 0, nullptr);
    const int N = plan_rtr->n_dim;
    std::vector<korringa::c64> x(static_cast<size_t>(N) * 2), y_ref(static_cast<size_t>(N) * 2), y_sh(static_cast<size_t>(N) * 2);
    for (int i = 0; i < static_cast<int>(x.size()); ++i) {
        x[i] = korringa::c64(std::sin(0.37 * i + 0.1), std::cos(0.53 * i - 0.2));
    }
    for (int tr = 0; tr <= 1; ++tr) {
        for (int cj = 0; cj <= 1; ++cj) {
            korringa::apply_g0_cpu_f64(*plan_rtr, x.data(), y_ref.data(), 2, tr != 0, cj != 0);
            korringa::apply_g0_cpu_f64(*plan_sh, x.data(), y_sh.data(), 2, tr != 0, cj != 0);
            double d2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                d2 += std::norm(y_sh[i] - y_ref[i]);
                r2 += std::norm(y_ref[i]);
            }
            double rel = std::sqrt(d2 / std::max(r2, 1e-30));
            check_true(rel < 1e-12,
                       (std::string("v0.5.0 +-R ShellGEMM vs PairRTR (tr=") + std::to_string(tr) +
                        ", cj=" + std::to_string(cj) + ") < 1e-12").c_str());
        }
    }

    // Oracle 3: Block_PCOCR & Block_PCOCR_StarTree vs DenseLU FP64 (Forward & Reciprocity)
    korringa::InitialStateSpec init;
    init.emitter_indices = {0};
    init.n_core = 1;
    init.l_core = 1; // p-level (multiple m channels exercising pair2!)

    korringa::SolverConfig cfg_ref;
    cfg_ref.method = korringa::SolverMethod::DenseLU;
    cfg_ref.precision = korringa::PrecisionMode::FP64;
    cfg_ref.device = korringa::DeviceMode::CPU;
    cfg_ref.thermal_tmatrix = false;
    auto ref = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan_rtr, cfg_ref, nullptr, nullptr);

    for (auto meth : {korringa::SolverMethod::Block_PCOCR, korringa::SolverMethod::Block_PCOCR_StarTree}) {
        korringa::SolverConfig cfg = cfg_ref;
        cfg.method = meth;
        cfg.tol = 1e-11;
        cfg.max_iters = 200;
        cfg.pcocr_block_size = 2;
        cfg.star_root_atoms = 5;
        auto sol = korringa::solve_ms_forward(cl, init, 0, tm, 0, *plan_rtr, cfg, nullptr, nullptr);
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < ref.C_total.size(); ++i) {
            d2 += std::norm(sol.C_total[i] - ref.C_total[i]);
            r2 += std::norm(ref.C_total[i]);
        }
        double rel = std::sqrt(d2 / std::max(r2, 1e-30));
        check_true(std::isfinite(rel) && rel < 1e-9,
                   (std::string("v0.5.0 ") + sol.timings.method_used + " matches DenseLU FP64 (< 1e-9)").c_str());
    }

    // Oracle 3b: Ramsauer-Townsend zero t_l=0 exact decoupling
    korringa::TMatrixTable tm_rt = tm;
    tm_rt.t_bare[1] = korringa::c64(0.0, 0.0);
    tm_rt.t_thermal[1] = korringa::c64(0.0, 0.0);
    auto ref_rt = korringa::solve_ms_forward(cl, init, 0, tm_rt, 0, *plan_rtr, cfg_ref, nullptr, nullptr);
    korringa::SolverConfig cfg_rt = cfg_ref;
    cfg_rt.method = korringa::SolverMethod::Block_PCOCR_StarTree;
    cfg_rt.tol = 1e-11;
    cfg_rt.ramsauer_t_cutoff = 1e-12;
    auto sol_rt = korringa::solve_ms_forward(cl, init, 0, tm_rt, 0, *plan_rtr, cfg_rt, nullptr, nullptr);
    {
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < ref_rt.C_total.size(); ++i) {
            d2 += std::norm(sol_rt.C_total[i] - ref_rt.C_total[i]);
            r2 += std::norm(ref_rt.C_total[i]);
        }
        check_true(std::isfinite(d2) && std::sqrt(d2 / std::max(r2, 1e-30)) < 1e-9,
                   "v0.5.0 Ramsauer-Townsend t_1=0 exact decoupling (< 1e-9)");
    }

    // Oracle 4: Point-group detector (C4v, C3v, C1)
    auto pg4 = korringa::detect_surface_point_group(cl, 0, 1e-4);
    check_true(pg4.name == "C4v" && pg4.order == 8 && pg4.n_orbits == 3,
               "v0.5.0 point-group detector identifies Cu(001) C4v (order=8, orbits=3)");

    korringa::ClusterSpec cl3;
    cl3.l_max = 2;
    cl3.species.push_back({29, "Cu"});
    cl3.atoms.push_back({0.0, 0.0, 0.0, 29, 0, -1, -1.0, -1.0});
    for (int k = 0; k < 3; ++k) {
        double ang = 2.0 * 3.14159265358979323846 * k / 3.0;
        cl3.atoms.push_back({2.5 * std::cos(ang), 2.5 * std::sin(ang), -1.0, 29, 0, -1, -1.0, -1.0});
    }
    auto pg3 = korringa::detect_surface_point_group(cl3, 0, 1e-4);
    check_true(pg3.name == "C3v" && pg3.order == 6 && pg3.n_orbits == 2,
               "v0.5.0 point-group detector identifies C3v (order=6, orbits=2)");

    korringa::ClusterSpec cl1 = cl;
    cl1.atoms[1].x += 0.37;
    cl1.atoms[1].y += 0.21;
    auto pg1 = korringa::detect_surface_point_group(cl1, 0, 1e-4);
    check_true(pg1.name == "C1" && pg1.order == 1,
               "v0.5.0 point-group detector falls back cleanly to C1 on broken symmetry");
}

} // namespace

int main() {
    test_codata_2018_and_version();
    test_version_ssot_and_abi_enums();
    test_stage_timings_defaults();
    test_dimer_single_double_scattering_and_symmetry();
    test_cohen_fano_homonuclear_dimer();
    test_p_smtx_reciprocity_3d_cluster();
    test_bessel_balancing_conditioning();
    test_dense_lu_diagonal_balancing_fp32();
    test_sym_ldl_variable_block_pivot_alignment();
    test_high_l_risbo_gaunt_and_nan_fail_fast();
    test_v015_integer_lattice_dedup();
    test_v015_dwr_functional_bound();
    test_v015_subnormal_1e300_krylov_solve();
    test_v016_reflection_2d_sectors();
    test_v016_frame_q_and_axial_symmetry();
    test_v016_cbs_35ev_and_pencil_rho();
    test_v050_reciprocity_pcocr_pointgroup_and_shells();

    if (g_failures > 0) {
        std::cerr << "\ntest_oracles FAILED with " << g_failures << " failure(s).\n";
        return EXIT_FAILURE;
    }
    std::cout << "\ntest_oracles PASSED.\n";
    return EXIT_SUCCESS;
}
