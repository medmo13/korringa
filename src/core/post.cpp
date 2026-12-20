/**
 * @file post.cpp
 * @brief Far-field photoelectron detector projection for Forward and exact algebraic
 *        Helmholtz Reciprocity formulations, 1D smooth quantum surface barrier solver
 *        (SharpSnell, Jennings-Jones-Jepsen saturated image potential, and planar DFT),
 *        goniometer/circular/unpolarized dipole contraction, Gaussian cone blur, and
 *        point-group symmetry domain averaging.
 *
 * Physics & Mathematical Identities:
 *   - Far-field asymptotic wave amplitude at detector direction k_int (inside solid):
 *       psi_mu(k_d) = t_bar(E_perp) * sum_{a, L} (-i)^{l+1} * exp(-i k_r k_int . R_a)
 *                                              * exp(-depth_a / (2 lambda cos theta_int))
 *                                              * Y_L(k_int) * C_{a, L; mu}
 *   - Helmholtz Reciprocity Duality (Pendry 1976; Barton & Shirley 1985):
 *       P^T (I - T G^0)^{-1} C^0 == (C^0)^T (I - (G^0)^T T)^{-1} P
 *     where P[:, d] contains the time-reversed detector functional at all sites a, L,
 *     and (C^0)^T W[:, d] contracts the solved reciprocity vector W against every
 *     localized emitter or coherent multi-center LCAO source simultaneously.
 *   - 1D Smooth Quantum Surface Barrier (Jennings, Jones & Weinert 1988; Jones et al. 1984):
 *     Unconditionally stable Redheffer S-matrix propagation on normal energy
 *     E_perp = E_ext * cos^2(theta_ext) across either the analytical Jennings image barrier
 *     or planar-averaged Kohn-Sham DFT potential bar{V}(z), converging to the Snell step
 *     limit (|t_bar| -> 1, r_bar -> 0) for E_perp >> V_0 while capturing quantum threshold
 *     attenuation and image-state resonances near photoemission threshold.
 *
 * References:
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976)
 *   - J. J. Barton and D. A. Shirley, Phys. Rev. B 32, 1892 (1985)
 *   - P. J. Jennings, R. O. Jones, and M. Weinert, Phys. Rev. B 37, 6113 (1988)
 *   - R. O. Jones, P. J. Jennings, and O. Jepsen, Phys. Rev. B 29, 6474 (1984)
 *   - J. Cohen and U. Fano, Phys. Rev. 150, 30 (1966)
 *   - C. Brouder et al., Phys. Rev. B 37, 2430 (1988)
 */

#include "korringa/post.hpp"
#include "korringa/cuda_backend.hpp"
#include "korringa/potential.hpp"
#include "korringa/threading_blas.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

extern "C" {
void zgemm_(const char* transa, const char* transb,
            const int* m, const int* n, const int* k,
            const korringa::c64* alpha, const korringa::c64* a, const int* lda,
            const korringa::c64* b, const int* ldb,
            const korringa::c64* beta, korringa::c64* c, const int* ldc);
}

namespace korringa {

namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ============================================================================
// Precomputed Gaunt Dipole Table (avoids repeated 3j evaluations in inner loops)
// ============================================================================
struct DipoleGauntTable {
    int l_c = 0;
    int q_rhs = 3;
    std::vector<int8_t> p_val;
    std::vector<double> g_pref;
};

inline DipoleGauntTable build_dipole_gaunt_table(int l_c) {
    DipoleGauntTable tab;
    tab.l_c = l_c;
    tab.q_rhs = dipole_rhs_count(l_c);
    int n_mi = 2 * l_c + 1;
    tab.p_val.resize(static_cast<size_t>(n_mi) * tab.q_rhs, 99);
    tab.g_pref.resize(static_cast<size_t>(n_mi) * tab.q_rhs, 0.0);

    double pref = std::sqrt(FOUR_PI / 3.0);
    for (int im = 0; im < n_mi; ++im) {
        int m_i = im - l_c;
        for (int nu = 0; nu < tab.q_rhs; ++nu) {
            int l_f = 0, m_f = 0;
            dipole_col_to_lm(l_c, nu, l_f, m_f);
            int p = m_f - m_i;
            size_t slot = static_cast<size_t>(im) * tab.q_rhs + nu;
            if (p >= -1 && p <= 1) {
                tab.p_val[slot] = static_cast<int8_t>(p);
                tab.g_pref[slot] = pref * math::gaunt_coeff(l_f, m_f, l_c, m_i, 1, p);
            }
        }
    }
    return tab;
}

inline c64 get_m_rad_direct(int l_c, int l_f, c64 rad_minus, c64 rad_plus) noexcept {
    if (l_c >= 1 && l_f == l_c - 1) return rad_minus;
    return rad_plus;
}

// Evaluates I and I0 from detector channel amplitudes psi[q_rhs] and psi0[q_rhs].
// In coherent Cartesian mode (use_cartesian_pol == true, q_rhs == 3), psi holds the
// three polarization-resolved amplitudes [e_x, e_y, e_z] contracted with eps directly.
inline void contract_polarization_state(const PostConfig& cfg,
                                        bool use_cartesian_pol,
                                        const DipoleGauntTable& dip,
                                        double theta_ext_rad,
                                        double phi_ext_rad,
                                        const c64* psi,
                                        const c64* psi0,
                                        double& I_out,
                                        double& I0_out) noexcept {
    c64 eps1[3], eps2[3];
    int n_pol = 1;
    compute_polarization_vectors(cfg, theta_ext_rad, phi_ext_rad, eps1, eps2, n_pol);

    double sum_I = 0.0;
    double sum_I0 = 0.0;

    if (use_cartesian_pol) {
        for (int ip = 0; ip < n_pol; ++ip) {
            const c64* eps = (ip == 0) ? eps1 : eps2;
            c64 amp = eps[0] * psi[0] + eps[1] * psi[1] + eps[2] * psi[2];
            c64 amp0 = eps[0] * psi0[0] + eps[1] * psi0[1] + eps[2] * psi0[2];
            sum_I += std::norm(amp);
            sum_I0 += std::norm(amp0);
        }
    } else {
        constexpr double inv_rt2 = 0.70710678118654752440;
        int n_mi = 2 * dip.l_c + 1;
        int q_rhs = dip.q_rhs;
        for (int ip = 0; ip < n_pol; ++ip) {
            const c64* eps = (ip == 0) ? eps1 : eps2;
            c64 e_sph[3];
            e_sph[0] = c64(eps[0].real() - eps[1].imag(), eps[0].imag() + eps[1].real()) * inv_rt2;
            e_sph[1] = eps[2];
            e_sph[2] = c64(-eps[0].real() - eps[1].imag(), -eps[0].imag() + eps[1].real()) * inv_rt2;

            for (int im = 0; im < n_mi; ++im) {
                c64 amp(0.0, 0.0);
                c64 amp0(0.0, 0.0);
                size_t base = static_cast<size_t>(im) * q_rhs;
                for (int nu = 0; nu < q_rhs; ++nu) {
                    int p = dip.p_val[base + nu];
                    double gp = dip.g_pref[base + nu];
                    if (p >= -1 && p <= 1 && gp != 0.0) {
                        c64 w = e_sph[p + 1] * gp;
                        amp += w * psi[nu];
                        amp0 += w * psi0[nu];
                    }
                }
                sum_I += std::norm(amp);
                sum_I0 += std::norm(amp0);
            }
        }
    }

    double inv_npol = 1.0 / static_cast<double>(n_pol);
    I_out = sum_I * inv_npol;
    I0_out = sum_I0 * inv_npol;
}

// ============================================================================
// 1D Redheffer Scattering-Matrix Solver for Arbitrary Surface Barrier V(z)
// ============================================================================
// Solves stationary 1D Schrodinger equation (-C0 d^2/dz^2 + U(z)) psi = E_perp_ext psi
// across sampled intervals [z_0 .. z_{M-1}], where U(z) -> U_in inside the solid and
// U(z) -> 0 in vacuum. Returns flux-normalized transmission amplitude t_bar and
// reflection amplitude r_bar, removing the eikonal WKB propagation phase so high-E_k
// cleanly recovers the Snell limit t_bar -> 1 + 0i.
inline void solve_1d_redheffer_barrier(double E_perp_ext_eV,
                                       const std::vector<double>& z_pts,
                                       const std::vector<double>& U_rel_eV,
                                       double k_in_val,
                                       double k_out_val,
                                       c64& t_bar_out,
                                       c64& r_bar_out) noexcept {
    int n_pts = static_cast<int>(z_pts.size());
    if (n_pts < 2 || k_in_val <= 0.0 || k_out_val <= 0.0) {
        t_bar_out = c64(0.0, 0.0);
        r_bar_out = c64(-1.0, 0.0);
        return;
    }

    auto normal_k = [&](double U_eV) -> c64 {
        double eps = E_perp_ext_eV - U_eV;
        if (eps >= 0.0) {
            return c64(std::sqrt(std::max(eps, 1e-18) / HBAR2_2ME), 0.0);
        }
        return c64(0.0, std::sqrt((-eps) / HBAR2_2ME));
    };

    // Total S-matrix connecting left interior asymptotic wave (k_in_val) to right vacuum (k_out_val)
    // Start with identity S-matrix in medium k_in:
    c64 r_tot(0.0, 0.0);
    c64 t_tot(1.0, 0.0);
    c64 rp_tot(0.0, 0.0);
    c64 tp_tot(1.0, 0.0);

    c64 k_prev(k_in_val, 0.0);
    double eikonal_phase = 0.0;

    auto combine_interface = [&](c64 kL, c64 kR) {
        c64 denom_k = kL + kR;
        if (std::abs(denom_k) < 1e-30) denom_k = c64(1e-30, 0.0);
        c64 r_I = (kL - kR) / denom_k;
        c64 t_I = (2.0 * kL) / denom_k;
        c64 rp_I = -r_I;
        c64 tp_I = (2.0 * kR) / denom_k;

        c64 inv = c64(1.0, 0.0) / (c64(1.0, 0.0) - rp_tot * r_I);
        c64 r_new = r_tot + tp_tot * r_I * t_tot * inv;
        c64 t_new = t_I * t_tot * inv;
        c64 rp_new = rp_I + tp_I * rp_tot * t_I * inv;
        c64 tp_new = tp_tot * tp_I * inv;

        r_tot = r_new;
        t_tot = t_new;
        rp_tot = rp_new;
        tp_tot = tp_new;
    };

    for (int m = 0; m + 1 < n_pts; ++m) {
        double dz = z_pts[m + 1] - z_pts[m];
        if (dz <= 0.0) continue;
        double U_mid = 0.5 * (U_rel_eV[m] + U_rel_eV[m + 1]);
        c64 k_m = normal_k(U_mid);

        combine_interface(k_prev, k_m);

        // Propagate across slice m of thickness dz: |exp(i * k_m * dz)| <= 1
        c64 phase_step = std::exp(c64(-k_m.imag() * dz, k_m.real() * dz));
        c64 phase_step2 = phase_step * phase_step;
        t_tot *= phase_step;
        tp_tot *= phase_step;
        rp_tot *= phase_step2;
        eikonal_phase += k_m.real() * dz;

        k_prev = k_m;
    }

    combine_interface(k_prev, c64(k_out_val, 0.0));

    double flux_scale = std::sqrt(k_out_val / k_in_val);
    c64 de_eikonal(std::cos(eikonal_phase), -std::sin(eikonal_phase));
    t_bar_out = t_tot * flux_scale * de_eikonal;
    r_bar_out = r_tot;
}

// ============================================================================
// Sparse Coherent Source Entry for Exact Forward/Reciprocity Correspondence
// ============================================================================
struct SparseSourceEntry {
    int atom_idx = 0;
    int row_idx = 0;
    int L_f = 0;
    int col_nu = 0;
    c64 coeff = {0.0, 0.0};
};

// Builds sparse entries matching solver.cpp::build_initial_state_rhs / build_canonical_rhs
inline void build_sparse_source_for_coherent(const InitialStateSpec& init_state,
                                             const std::vector<int>& atom_lmax,
                                             const std::vector<int>& atom_offset,
                                             c64 rad_minus,
                                             c64 rad_plus,
                                             bool& use_cartesian_pol_out,
                                             int& q_rhs_out,
                                             std::vector<SparseSourceEntry>& entries_out,
                                             std::vector<int>& touched_atoms_out) {
    entries_out.clear();
    touched_atoms_out.clear();
    int n_atoms = static_cast<int>(atom_lmax.size());

    use_cartesian_pol_out = false;
    for (const auto& term : init_state.coherent_terms) {
        if (!term.include_all_m) {
            use_cartesian_pol_out = true;
            break;
        }
    }

    if (use_cartesian_pol_out) {
        q_rhs_out = 3;
        constexpr c64 cart_vecs[3][3] = {
            {c64(1.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0)},
            {c64(0.0, 0.0), c64(1.0, 0.0), c64(0.0, 0.0)},
            {c64(0.0, 0.0), c64(0.0, 0.0), c64(1.0, 0.0)},
        };

        for (const auto& term : init_state.coherent_terms) {
            int a = term.atom_index;
            if (a < 0 || a >= n_atoms) {
                throw std::out_of_range("build_sparse_source_for_coherent: term atom_index out of range");
            }
            int lc = term.l_core;
            int qt = dipole_rhs_count(lc);
            int n_mi = 2 * lc + 1;
            std::vector<c64> A_dip(static_cast<size_t>(n_mi) * qt);

            for (int alpha = 0; alpha < 3; ++alpha) {
                compute_angular_dipole_matrix(lc, cart_vecs[alpha], A_dip.data());
                int m_begin = term.include_all_m ? -lc : term.m_core;
                int m_end = term.include_all_m ? lc : term.m_core;
                for (int mc = m_begin; mc <= m_end; ++mc) {
                    if (mc < -lc || mc > lc) continue;
                    int im = mc + lc;
                    for (int nu = 0; nu < qt; ++nu) {
                        c64 d = A_dip[static_cast<size_t>(im) * qt + nu];
                        if (d == c64(0.0, 0.0)) continue;
                        int l_f = 0, m_f = 0;
                        dipole_col_to_lm(lc, nu, l_f, m_f);
                        if (l_f <= atom_lmax[a]) {
                            int L_f = lm_to_L(l_f, m_f);
                            c64 m_rad = get_m_rad_direct(lc, l_f, rad_minus, rad_plus);
                            c64 val = term.coeff * m_rad * d;
                            if (val != c64(0.0, 0.0)) {
                                entries_out.push_back({a, atom_offset[a] + L_f, L_f, alpha, val});
                            }
                        }
                    }
                }
            }
            touched_atoms_out.push_back(a);
        }
    } else {
        int lc = init_state.l_core;
        q_rhs_out = dipole_rhs_count(lc);
        for (const auto& term : init_state.coherent_terms) {
            int a = term.atom_index;
            if (a < 0 || a >= n_atoms) {
                throw std::out_of_range("build_sparse_source_for_coherent: term atom_index out of range");
            }
            for (int nu = 0; nu < q_rhs_out; ++nu) {
                int l_f = 0, m_f = 0;
                dipole_col_to_lm(lc, nu, l_f, m_f);
                if (l_f <= atom_lmax[a]) {
                    int L_f = lm_to_L(l_f, m_f);
                    c64 m_rad = get_m_rad_direct(lc, l_f, rad_minus, rad_plus);
                    c64 val = term.coeff * m_rad;
                    if (val != c64(0.0, 0.0)) {
                        entries_out.push_back({a, atom_offset[a] + L_f, L_f, nu, val});
                    }
                }
            }
            touched_atoms_out.push_back(a);
        }
    }

    std::sort(touched_atoms_out.begin(), touched_atoms_out.end());
    touched_atoms_out.erase(std::unique(touched_atoms_out.begin(), touched_atoms_out.end()),
                            touched_atoms_out.end());
}

// Evaluates per-angle barrier transmission vector once (deduplicated across identical theta_ext rings)
inline std::vector<c64> compute_barrier_per_angle(const DetectorGrid& grid,
                                                  double E_ext_eV,
                                                  double V0_eV,
                                                  double V_MT0_eV,
                                                  const PostConfig& cfg,
                                                  const DftGridData* dft,
                                                  std::vector<uint8_t>& valid_out,
                                                  std::vector<double>& sin_int_out,
                                                  std::vector<double>& cos_int_out) {
    int n_angles = grid.size();
    std::vector<c64> t_bar(n_angles, c64(0.0, 0.0));
    valid_out.assign(n_angles, 0);
    sin_int_out.assign(n_angles, 0.0);
    cos_int_out.assign(n_angles, 0.0);
    if (n_angles == 0) return t_bar;

    double V_snell = (dft != nullptr && !dft->v_bar_z_eV.empty()) ? V0_eV : (V0_eV - V_MT0_eV);
    // When caller follows SharpSnell convention (V_MT0_eV == 0) this equals V0_eV.

    if (cfg.barrier_model == BarrierModel::SharpSnell ||
        (cfg.barrier_model == BarrierModel::SmoothDFT && (dft == nullptr || dft->v_bar_z_eV.empty()))) {
        parallel_for(0, n_angles, [&](int d) {
            double th_rad = grid.theta_ext_deg[d] * DEG2RAD;
            double st_i = 0.0, ct_i = 0.0;
            if (compute_snell_refraction(th_rad, E_ext_eV, V_snell, st_i, ct_i)) {
                valid_out[d] = 1;
                sin_int_out[d] = st_i;
                cos_int_out[d] = ct_i;
                t_bar[d] = c64(1.0, 0.0);
            }
        }, 64);
        return t_bar;
    }

    // Group angles by theta_ext_deg (stereo/polar grids typically have ~45 unique polar rings)
    std::vector<std::pair<double, int>> th_idx(n_angles);
    for (int d = 0; d < n_angles; ++d) th_idx[d] = {grid.theta_ext_deg[d], d};
    std::sort(th_idx.begin(), th_idx.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<double> uniq_th;
    std::vector<int> map_th(n_angles);
    uniq_th.push_back(th_idx[0].first);
    map_th[th_idx[0].second] = 0;
    for (int i = 1; i < n_angles; ++i) {
        if (std::abs(th_idx[i].first - uniq_th.back()) > 1e-11) {
            uniq_th.push_back(th_idx[i].first);
        }
        map_th[th_idx[i].second] = static_cast<int>(uniq_th.size()) - 1;
    }

    int n_u = static_cast<int>(uniq_th.size());
    std::vector<c64> uniq_t(n_u, c64(0.0, 0.0));
    std::vector<uint8_t> uniq_ok(n_u, 0);
    std::vector<double> uniq_st(n_u, 0.0), uniq_ct(n_u, 0.0);

    parallel_for(0, n_u, [&](int iu) {
        double th_rad = uniq_th[iu] * DEG2RAD;
        double st_i = 0.0, ct_i = 0.0;
        if (compute_snell_refraction(th_rad, E_ext_eV, V_snell, st_i, ct_i)) {
            uniq_ok[iu] = 1;
            uniq_st[iu] = st_i;
            uniq_ct[iu] = ct_i;
            uniq_t[iu] = eval_smooth_barrier_1d(E_ext_eV, th_rad, V0_eV, V_MT0_eV, cfg, dft, nullptr);
        }
    }, 1);

    for (int d = 0; d < n_angles; ++d) {
        int iu = map_th[d];
        valid_out[d] = uniq_ok[iu];
        sin_int_out[d] = uniq_st[iu];
        cos_int_out[d] = uniq_ct[iu];
        t_bar[d] = uniq_t[iu];
    }
    return t_bar;
}

inline void apply_cone_smoothing_post(const DetectorGrid& grid,
                                      double cone_sigma_deg,
                                      const std::vector<uint8_t>& valid,
                                      int n_emit_rows,
                                      std::vector<double>& intensity,
                                      std::vector<double>& intensity_direct,
                                      std::vector<double>& chi,
                                      std::vector<double>* per_emitter_intensity) {
    int n_angles = grid.size();
    if (cone_sigma_deg <= 0.0 || n_angles <= 1) return;

    double sigma_rad = cone_sigma_deg * DEG2RAD;
    double inv_2sig2 = 0.5 / (sigma_rad * sigma_rad);
    double max_gamma = std::min(PI, 5.0 * sigma_rad);
    double cos_cut = std::cos(max_gamma);
    double chord_cut = 2.0 * std::sin(0.5 * max_gamma);

    std::vector<double> ux(n_angles), uy(n_angles), uz(n_angles);
    parallel_for(0, n_angles, [&](int i) {
        double th = grid.theta_ext_deg[i] * DEG2RAD;
        double ph = grid.phi_ext_deg[i] * DEG2RAD;
        double st = std::sin(th);
        ux[i] = st * std::cos(ph);
        uy[i] = st * std::sin(ph);
        uz[i] = std::cos(th);
    }, 256);

    std::vector<double> I_sm(n_angles, 0.0);
    std::vector<double> I0_sm(n_angles, 0.0);
    bool blur_emit = (per_emitter_intensity != nullptr &&
                      static_cast<int>(per_emitter_intensity->size()) == n_emit_rows * n_angles &&
                      n_emit_rows > 0);
    std::vector<double> pe_sm;
    if (blur_emit) pe_sm.assign(per_emitter_intensity->size(), 0.0);

    parallel_for(0, n_angles, [&](int i) {
        if (!valid[i]) return;
        double uxi = ux[i], uyi = uy[i], uzi = uz[i];
        double w_sum = 0.0, i_sum = 0.0, i0_sum = 0.0;
        for (int j = 0; j < n_angles; ++j) {
            if (!valid[j]) continue;
            if (std::abs(uzi - uz[j]) > chord_cut) continue;
            double dot = uxi * ux[j] + uyi * uy[j] + uzi * uz[j];
            if (dot < cos_cut) continue;
            double gamma = std::acos(std::min(1.0, dot));
            double w = std::exp(-gamma * gamma * inv_2sig2);
            w_sum += w;
            i_sum += w * intensity[j];
            i0_sum += w * intensity_direct[j];
            if (blur_emit) {
                for (int r = 0; r < n_emit_rows; ++r) {
                    pe_sm[static_cast<size_t>(r) * n_angles + i] +=
                        w * (*per_emitter_intensity)[static_cast<size_t>(r) * n_angles + j];
                }
            }
        }
        if (w_sum > 0.0) {
            I_sm[i] = i_sum / w_sum;
            I0_sm[i] = i0_sum / w_sum;
            if (blur_emit) {
                for (int r = 0; r < n_emit_rows; ++r) {
                    pe_sm[static_cast<size_t>(r) * n_angles + i] /= w_sum;
                }
            }
        }
    }, 16);

    intensity.swap(I_sm);
    intensity_direct.swap(I0_sm);
    if (blur_emit) per_emitter_intensity->swap(pe_sm);

    for (int i = 0; i < n_angles; ++i) {
        chi[i] = (valid[i] && intensity_direct[i] > 1e-300)
                     ? ((intensity[i] - intensity_direct[i]) / intensity_direct[i])
                     : 0.0;
    }
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

std::vector<uint8_t> compute_surface_free_atoms_mask(const ClusterSpec& cluster) {
    const int n_atoms = cluster.n_atoms();
    std::vector<uint8_t> is_free(static_cast<size_t>(n_atoms), 1);
    for (int j = 0; j < n_atoms; ++j) {
        const double xj = cluster.atoms[j].x;
        const double yj = cluster.atoms[j].y;
        const double zj = cluster.atoms[j].z;
        for (int i = 0; i < n_atoms; ++i) {
            if (i == j) continue;
            const double dz = cluster.atoms[i].z - zj;
            if (dz >= 1e-4 && (dz * dz) < (4.0 + 1e-4)) {
                const double dx = cluster.atoms[i].x - xj;
                const double dy = cluster.atoms[i].y - yj;
                const double dxy2 = dx * dx + dy * dy;
                if (dxy2 < (1.0 + 1e-4)) {
                    is_free[static_cast<size_t>(j)] = 0;
                    break;
                }
            }
        }
    }
    return is_free;
}

double eval_cskz2j_farfield_dw_value(double k_r,
                                     double u2_3d,
                                     double cos_je,
                                     double k_z_hat,
                                     double u_ae_z,
                                     uint8_t is_surface_free,
                                     double r_sj) noexcept {
    if (u2_3d <= 0.0) return 1.0;
    const double u1d_sq = (1.0 / 3.0) * u2_3d;
    const double dz_k = k_z_hat - u_ae_z;
    const double surf_term =
        is_surface_free ? (0.5 * (r_sj - 1.0) * dz_k * dz_k) : 0.0;
    const double arg = k_r * k_r * u1d_sq * ((1.0 - cos_je) + surf_term);
    return (arg > 0.0) ? std::exp(-arg) : 1.0;
}

c64 eval_smooth_barrier_1d(double E_ext_eV,
                           double theta_ext_rad,
                           double V0_eV,
                           double V_MT0_eV,
                           const PostConfig& cfg,
                           const DftGridData* dft,
                           c64* reflection_out) {
    if (E_ext_eV <= 0.0 || std::cos(theta_ext_rad) <= 0.0) {
        if (reflection_out) *reflection_out = c64(-1.0, 0.0);
        return c64(0.0, 0.0);
    }

    double E_perp_ext = E_ext_eV * std::cos(theta_ext_rad) * std::cos(theta_ext_rad);
    double V_step = (dft != nullptr && !dft->v_bar_z_eV.empty()) ? V0_eV : (V0_eV - V_MT0_eV);

    const bool use_smooth_dft =
        (cfg.barrier_model == BarrierModel::SmoothDFT && dft != nullptr &&
         dft->z_bar_A.size() >= 2 && dft->z_bar_A.size() == dft->v_bar_z_eV.size());

    std::vector<double> dft_z_pts;
    std::vector<double> dft_U_rel;
    if (use_smooth_dft) {
        int nz = static_cast<int>(dft->z_bar_A.size());
        double v_vac = (std::abs(dft->v_vac_eV) > 1e-12 || std::abs(dft->v_mt0_eV) > 1e-12)
                           ? dft->v_vac_eV
                           : dft->v_bar_z_eV.back();

        // Handle either monotonic bulk-to-vacuum barriers [0..nz-1] or periodic vacuum-slab-vacuum grids
        int i_start = 0;
        if (dft->v_bar_z_eV.front() > v_vac - 0.5) {
            // Periodic cell with vacuum on left edge: start from the interior subsurface plateau
            int best_i = nz / 2;
            double best_v = dft->v_bar_z_eV[best_i];
            for (int i = nz / 4; i < (3 * nz) / 4; ++i) {
                if (dft->v_bar_z_eV[i] < best_v) {
                    best_v = dft->v_bar_z_eV[i];
                    best_i = i;
                }
            }
            i_start = best_i;
        }

        dft_z_pts.reserve(nz - i_start);
        dft_U_rel.reserve(nz - i_start);
        for (int i = i_start; i < nz; ++i) {
            dft_z_pts.push_back(dft->z_bar_A[i]);
            dft_U_rel.push_back(dft->v_bar_z_eV[i] - v_vac);
        }

        // Align V_step with the DFT interior plateau so Snell refraction and Redheffer k_in agree.
        if (std::abs(V0_eV + dft_U_rel.front()) > 0.05) {
            static std::atomic<bool> s_warned_dft_plateau{false};
            if (!s_warned_dft_plateau.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[korringa] SmoothDFT warning: V0_eV (%.3f) differs from -U_rel.front() (%.3f); "
                             "using V_step = -U_rel.front() consistently for Snell and Redheffer k_in.\n",
                             V0_eV, -dft_U_rel.front());
            }
        }
        V_step = -dft_U_rel.front();
    }

    double st_i = 0.0, ct_i = 0.0;
    if (!compute_snell_refraction(theta_ext_rad, E_ext_eV, V_step, st_i, ct_i)) {
        if (reflection_out) *reflection_out = c64(-1.0, 0.0);
        return c64(0.0, 0.0);
    }

    if (cfg.barrier_model == BarrierModel::SharpSnell) {
        if (reflection_out) {
            double k_out = std::sqrt(std::max(E_perp_ext, 1e-18) / HBAR2_2ME);
            double k_in = std::sqrt(std::max(E_perp_ext + V_step, 1e-18) / HBAR2_2ME);
            *reflection_out = c64((k_in - k_out) / (k_in + k_out), 0.0);
        }
        return c64(1.0, 0.0);
    }

    if (use_smooth_dft) {
        double E_perp_in = E_perp_ext + V_step;
        if (E_perp_in <= 0.0 || E_perp_ext <= 0.0) {
            if (reflection_out) *reflection_out = c64(-1.0, 0.0);
            return c64(0.0, 0.0);
        }
        double k_in = std::sqrt(E_perp_in / HBAR2_2ME);
        double k_out = std::sqrt(E_perp_ext / HBAR2_2ME);

        c64 t_bar, r_bar;
        solve_1d_redheffer_barrier(E_perp_ext, dft_z_pts, dft_U_rel, k_in, k_out, t_bar, r_bar);
        if (reflection_out) *reflection_out = r_bar;
        return t_bar;
    }

    // Jennings-Jones-Weinert (PRB 37, 6113, 1988) saturated image surface barrier
    // C_im = e^2 / (16 pi eps_0) = 0.25 * HARTREE_EV * BOHR_A (~3.599911 eV * A)
    constexpr double C_im = 0.25 * HARTREE_EV * BOHR_A;
    double U0 = V_step;
    if (E_perp_ext + U0 <= 0.0 || E_perp_ext <= 0.0) {
        if (reflection_out) *reflection_out = c64(-1.0, 0.0);
        return c64(0.0, 0.0);
    }

    double z_im = cfg.jennings_z_im_A;
    double lam = std::max(cfg.jennings_lambda_inv_A, 0.05);
    double z_min = z_im - 8.0 / lam;
    double z_max = z_im + std::max(20.0, 12.0 / lam);
    double k_in = std::sqrt((E_perp_ext + U0) / HBAR2_2ME);
    double k_out = std::sqrt(E_perp_ext / HBAR2_2ME);

    // Ensure step resolution dz resolves de Broglie wavelength and barrier smoothness
    int n_pts = std::min(401, std::max(161, static_cast<int>(std::ceil((z_max - z_min) * std::max(k_in, k_out) * 1.5))));
    std::vector<double> z_pts(n_pts), U_rel(n_pts);

    bool use_jennings_c1 = (U0 > C_im * lam + 1e-6);
    double j_A = use_jennings_c1 ? (U0 / (C_im * lam) - 1.0) : 1.0;
    double j_B = use_jennings_c1 ? (U0 / (2.0 * C_im * j_A)) : lam;

    for (int i = 0; i < n_pts; ++i) {
        double z = z_min + (z_max - z_min) * static_cast<double>(i) / static_cast<double>(n_pts - 1);
        z_pts[i] = z;
        double dz_im = z - z_im;
        if (use_jennings_c1) {
            if (dz_im <= 1e-9) {
                double ex = std::exp(std::clamp(j_B * dz_im, -80.0, 80.0));
                U_rel[i] = -U0 / (1.0 + j_A * ex);
            } else {
                U_rel[i] = -C_im * (-std::expm1(-lam * dz_im)) / dz_im;
            }
        } else {
            // Smooth Fermi/Woods-Saxon fallback when U0 <= C_im * lam or repulsive step
            double ex = std::exp(std::clamp(lam * dz_im, -80.0, 80.0));
            U_rel[i] = -U0 / (1.0 + ex);
        }
    }

    c64 t_bar, r_bar;
    solve_1d_redheffer_barrier(E_perp_ext, z_pts, U_rel, k_in, k_out, t_bar, r_bar);
    if (reflection_out) *reflection_out = r_bar;
    return t_bar;
}

namespace {

inline void validate_post_inputs(const PostConfig& cfg,
                                 const TMatrixTable& tmat,
                                 int energy_idx,
                                 const char* caller) {
    if (cfg.use_pol_vec) {
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(cfg.pol_vec[i].real()) || !std::isfinite(cfg.pol_vec[i].imag())) {
                throw std::invalid_argument(
                    std::string(caller) + ": pol_vec must be finite when use_pol_vec is true");
            }
        }
    }
    if (energy_idx >= 0 && energy_idx < static_cast<int>(tmat.imfp_A.size())) {
        const double imfp = tmat.imfp_A[energy_idx];
        if (!std::isfinite(imfp) || imfp < 0.0) {
            throw std::invalid_argument(
                std::string(caller) + ": imfp_A must be finite and non-negative");
        }
    }
}

} // namespace

void build_reciprocity_rhs(const ClusterSpec& cluster,
                           const std::vector<int>& atom_lmax,
                           const std::vector<int>& atom_offset,
                           const TMatrixTable& tmat,
                           int energy_idx,
                           const DetectorGrid& grid,
                           const PostConfig& cfg,
                           const DftGridData* dft,
                           c64* P_out,
                           std::vector<c64>* barrier_trans_out) {
    int n_atoms = cluster.n_atoms();
    int n_angles = grid.size();
    if (static_cast<int>(grid.phi_ext_deg.size()) != n_angles) {
        throw std::invalid_argument("build_reciprocity_rhs: DetectorGrid angle array size mismatch");
    }
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("build_reciprocity_rhs: energy_idx out of range");
    }
    validate_post_inputs(cfg, tmat, energy_idx, "build_reciprocity_rhs");
    if (static_cast<int>(atom_lmax.size()) != n_atoms ||
        static_cast<int>(atom_offset.size()) != n_atoms + 1) {
        throw std::invalid_argument("build_reciprocity_rhs: atom_lmax / atom_offset size mismatch");
    }

    int n_dim = atom_offset.back();
    if (n_atoms == 0 || n_angles == 0 || n_dim == 0) {
        if (barrier_trans_out) barrier_trans_out->assign(n_angles, c64(0.0, 0.0));
        return;
    }
    if (P_out == nullptr) {
        throw std::invalid_argument("build_reciprocity_rhs: P_out is null");
    }

    double E_ext_eV = tmat.energies_ext_eV[energy_idx];
    double V0_eV = tmat.effective_v0(energy_idx);
    c64 k_tilde = tmat.k_tilde[energy_idx];
    double k_r = k_tilde.real();
    double imfp_A = (energy_idx < static_cast<int>(tmat.imfp_A.size())) ? tmat.imfp_A[energy_idx] : -1.0;
    double inv_2imfp = (imfp_A > 0.0 && imfp_A < 1e29)
                           ? (1.0 / (2.0 * imfp_A))
                           : std::max(0.0, k_tilde.imag());

    int max_lmax = 0;
    std::vector<double> ax(n_atoms), ay(n_atoms), az(n_atoms);
    std::vector<int> n_ch_atom(n_atoms);
    for (int a = 0; a < n_atoms; ++a) {
        if (atom_lmax[a] > max_lmax) max_lmax = atom_lmax[a];
        n_ch_atom[a] = n_channels(atom_lmax[a]);
        ax[a] = cluster.atoms[a].x;
        ay[a] = cluster.atoms[a].y;
        az[a] = cluster.atoms[a].z;
    }
    int max_n_ch = n_channels(max_lmax);

    std::vector<uint8_t> valid;
    std::vector<double> sin_int, cos_int;
    std::vector<c64> t_bar = compute_barrier_per_angle(
        grid, E_ext_eV, V0_eV, tmat.v_mt0_eV, cfg, dft, valid, sin_int, cos_int);
    if (barrier_trans_out) *barrier_trans_out = t_bar;

    std::fill_n(P_out, static_cast<size_t>(n_dim) * n_angles, c64(0.0, 0.0));

    parallel_for(0, n_angles, [&](int d) {
        if (!valid[d]) return;
        double st_i = sin_int[d];
        double ct_i = cos_int[d];
        double ph_rad = grid.phi_ext_deg[d] * DEG2RAD;
        double sp = std::sin(ph_rad), cp = std::cos(ph_rad);
        double kx = k_r * st_i * cp;
        double ky = k_r * st_i * sp;
        double kz = k_r * ct_i;

        std::vector<c64> Y_buf(max_n_ch);
        math::sph_harm_all(max_lmax, ct_i, std::abs(st_i), ph_rad, Y_buf.data());
        for (int l = 0; l <= max_lmax; ++l) {
            c64 pm = math::pow_minus_i(l + 1);
            int base = l * l;
            for (int k = 0; k < 2 * l + 1; ++k) Y_buf[base + k] *= pm;
        }

        c64 tb = t_bar[d];
        for (int a = 0; a < n_atoms; ++a) {
            double depth = compute_surface_depth(cluster.z_surf, az[a], cfg.z_surf_softplus_tau_A);
            double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp / ct_i) : 1.0;
            double phase_arg = -(kx * ax[a] + ky * ay[a] + kz * az[a]);
            c64 w_atom = tb * att * c64(std::cos(phase_arg), std::sin(phase_arg));

            int off_a = atom_offset[a];
            int n_ch_a = n_ch_atom[a];
            for (int L = 0; L < n_ch_a; ++L) {
                P_out[static_cast<size_t>(off_a + L) * n_angles + d] = w_atom * Y_buf[L];
            }
        }
    }, 8);
}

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
                             const c64* C_direct,
                             const DftGridData* dft) {
    auto t0 = std::chrono::steady_clock::now();

    int n_atoms = cluster.n_atoms();
    int n_angles = grid.size();
    if (static_cast<int>(grid.phi_ext_deg.size()) != n_angles) {
        throw std::invalid_argument("eval_post_forward: DetectorGrid size mismatch");
    }
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("eval_post_forward: energy_idx out of range");
    }
    if (static_cast<int>(atom_lmax.size()) != n_atoms ||
        static_cast<int>(atom_offset.size()) != n_atoms + 1) {
        throw std::invalid_argument("eval_post_forward: atom_lmax / atom_offset size mismatch");
    }
    if (q_rhs <= 0) {
        throw std::invalid_argument("eval_post_forward: q_rhs must be positive");
    }
    if (C_total == nullptr && n_atoms > 0 && n_angles > 0) {
        throw std::invalid_argument("eval_post_forward: C_total is null");
    }
    if (!tmat.has_radial) {
        throw std::invalid_argument(
            "eval_post_forward: TMatrixTable has has_radial=false (LEED/no-radial mode); "
            "radial dipole matrix elements are required for PED intensity");
    }

    validate_post_inputs(cfg, tmat, energy_idx, "eval_post_forward");

    // Optional GPU forward post-processing dispatch (only when layout & options match GPU hook)
    if (cfg.device != DeviceMode::CPU && dft == nullptr && C_direct == nullptr &&
        !cfg.farfield_dw_correlated &&
        cfg.z_surf_softplus_tau_A <= 0.0 &&
        cfg.barrier_model == BarrierModel::SharpSnell &&
        (cfg.device == DeviceMode::GPU || static_cast<long long>(n_angles) * n_atoms >= 4096LL)) {
        bool layout_matches_tmat = true;
        for (int a = 0; a < n_atoms; ++a) {
            int expected_la = cluster.atom_lmax(a);
            if (!tmat.per_atom_lmax.empty()) {
                expected_la = std::min(expected_la, tmat.atom_effective_lmax(energy_idx, a, n_atoms));
            }
            if (atom_lmax[a] != expected_la) {
                layout_matches_tmat = false;
                break;
            }
        }
        const CudaBackendOps* cuda_ops = get_cuda_backend();
        if (layout_matches_tmat && cuda_ops != nullptr && cuda_ops->eval_post_forward_gpu != nullptr) {
            PostResult gpu_res;
            if (cuda_ops->eval_post_forward_gpu(cluster, init_state, tmat, energy_idx,
                                                C_total, q_rhs, grid, cfg, gpu_res)) {
                gpu_res.timings.post_ms = elapsed_ms(t0);
                gpu_res.timings.total_ms = gpu_res.timings.post_ms;
                gpu_res.timings.host_rss_mib = current_host_rss_mib();
                gpu_res.timings.gpu_vram_mib = gpu_vram_used_mib();
                return gpu_res;
            }
        }
    }

    PostResult res;
    res.energy_ext_eV = tmat.energies_ext_eV[energy_idx];
    res.intensity.assign(n_angles, 0.0);
    res.intensity_direct.assign(n_angles, 0.0);
    res.chi.assign(n_angles, 0.0);
    if (cfg.store_detector_amps) {
        res.detector_amps.assign(static_cast<size_t>(n_angles) * q_rhs, c64(0.0, 0.0));
    }

    if (n_angles == 0 || n_atoms == 0) {
        res.timings.post_ms = elapsed_ms(t0);
        res.timings.total_ms = res.timings.post_ms;
        res.timings.host_rss_mib = current_host_rss_mib();
        return res;
    }

    double E_ext_eV = tmat.energies_ext_eV[energy_idx];
    double V0_eV = tmat.effective_v0(energy_idx);
    c64 k_tilde = tmat.k_tilde[energy_idx];
    double k_r = k_tilde.real();
    double imfp_A = (energy_idx < static_cast<int>(tmat.imfp_A.size())) ? tmat.imfp_A[energy_idx] : -1.0;
    double inv_2imfp = (imfp_A > 0.0 && imfp_A < 1e29)
                           ? (1.0 / (2.0 * imfp_A))
                           : std::max(0.0, k_tilde.imag());

    int max_lmax = 0;
    std::vector<double> ax(n_atoms), ay(n_atoms), az(n_atoms), atom_u2(n_atoms, 0.0);
    std::vector<int> n_ch_atom(n_atoms);
    for (int a = 0; a < n_atoms; ++a) {
        if (atom_lmax[a] > max_lmax) max_lmax = atom_lmax[a];
        n_ch_atom[a] = n_channels(atom_lmax[a]);
        ax[a] = cluster.atoms[a].x;
        ay[a] = cluster.atoms[a].y;
        az[a] = cluster.atoms[a].z;
        if (cfg.farfield_dw) {
            if (cluster.atoms[a].u2_3d_A2 >= 0.0) {
                atom_u2[a] = cluster.atoms[a].u2_3d_A2;
            } else {
                int itype = (a < static_cast<int>(tmat.atom_to_type.size())) ? tmat.atom_to_type[a] : 0;
                if (itype >= 0 && itype < static_cast<int>(tmat.u2_3d_A2.size())) {
                    atom_u2[a] = tmat.u2_3d_A2[itype];
                }
            }
        }
    }
    int max_n_ch = n_channels(max_lmax);

    c64 rad_minus(0.0, 0.0), rad_plus(0.0, 0.0);
    if (energy_idx < static_cast<int>(tmat.radial_dipole_minus.size())) {
        rad_minus = tmat.radial_dipole_minus[energy_idx];
    }
    if (energy_idx < static_cast<int>(tmat.radial_dipole_plus.size())) {
        rad_plus = tmat.radial_dipole_plus[energy_idx];
    }

    // Determine initial-state representation (coherent Cartesian/Canonical vs single emitter)
    bool use_cartesian_pol = false;
    std::vector<SparseSourceEntry> coh_entries;
    std::vector<int> coh_atoms;
    int em_idx = (!init_state.emitter_indices.empty()) ? init_state.emitter_indices[0] : cluster.emitter_index;
    if (!init_state.coherent_terms.empty()) {
        int q_exp = 0;
        build_sparse_source_for_coherent(init_state, atom_lmax, atom_offset, rad_minus, rad_plus,
                                         use_cartesian_pol, q_exp, coh_entries, coh_atoms);
        if (q_exp != q_rhs) {
            throw std::invalid_argument("eval_post_forward: q_rhs does not match coherent initial state");
        }
        em_idx = coh_atoms.empty() ? 0 : coh_atoms[0];
    } else {
        if (em_idx < 0 || em_idx >= n_atoms) {
            throw std::out_of_range("eval_post_forward: emitter atom index out of range");
        }
        if (q_rhs != init_state.q_rhs()) {
            throw std::invalid_argument("eval_post_forward: q_rhs does not match init_state.q_rhs()");
        }
    }

    DipoleGauntTable dip = build_dipole_gaunt_table(init_state.l_core);
    std::vector<uint8_t> valid;
    std::vector<double> sin_int, cos_int;
    std::vector<c64> t_bar = compute_barrier_per_angle(
        grid, E_ext_eV, V0_eV, tmat.v_mt0_eV, cfg, dft, valid, sin_int, cos_int);
    double V_snell = (dft != nullptr && !dft->v_bar_z_eV.empty()) ? V0_eV : (V0_eV - tmat.v_mt0_eV);

    double ex = ax[em_idx], ey = ay[em_idx], ez = az[em_idx];
    std::vector<uint8_t> surface_free;
    if (cfg.farfield_dw && !cfg.farfield_dw_correlated) {
        surface_free = compute_surface_free_atoms_mask(cluster);
    }

    // Adaptive 8 MiB angle-tile buffer & contraction order selection (q_rhs vs max_n_ch)
    constexpr size_t kFarfieldTileBudgetBytes = 8ULL * 1024ULL * 1024ULL;
    const size_t bytes_per_angle =
        (static_cast<size_t>(max_n_ch) + static_cast<size_t>(std::max(max_n_ch, q_rhs)) +
         2ULL * static_cast<size_t>(q_rhs)) *
            sizeof(c64) +
        128ULL;
    const int raw_max_tile =
        static_cast<int>(kFarfieldTileBudgetBytes / std::max<size_t>(bytes_per_angle, 1));
    const int max_tile_angles = std::clamp(raw_max_tile, 16, 512);
    const int n_thr = std::max(1, effective_num_threads());
    const int target_tile = std::max(16, (n_angles + n_thr * 2 - 1) / (n_thr * 2));
    const int tile_angles = std::min(max_tile_angles, target_tile);
    const int n_tiles = (n_angles + tile_angles - 1) / tile_angles;
    const bool contract_y_first = (q_rhs <= max_n_ch);

    SingleThreadBlasGuard blas_guard;
    parallel_for(0, n_tiles, [&](int itile) {
        const int d0 = itile * tile_angles;
        const int t_cnt = std::min(tile_angles, n_angles - d0);

        std::vector<c64> Y_tile(static_cast<size_t>(t_cnt) * max_n_ch, c64(0.0, 0.0));
        std::vector<c64> psi_tile(static_cast<size_t>(t_cnt) * q_rhs, c64(0.0, 0.0));
        std::vector<c64> psi0_tile(static_cast<size_t>(t_cnt) * q_rhs, c64(0.0, 0.0));
        std::vector<c64> tmp_tile;
        std::vector<c64> Yw_tile;
        if (contract_y_first) {
            tmp_tile.resize(static_cast<size_t>(t_cnt) * q_rhs);
        } else {
            Yw_tile.resize(static_cast<size_t>(t_cnt) * max_n_ch);
        }
        std::vector<c64> w_atom_tile(t_cnt, c64(0.0, 0.0));
        std::vector<double> kx_u(t_cnt, 0.0), ky_u(t_cnt, 0.0), kz_u(t_cnt, 0.0);
        std::vector<double> kx(t_cnt, 0.0), ky(t_cnt, 0.0), kz(t_cnt, 0.0);
        std::vector<double> inv_ct(t_cnt, 0.0);

        for (int t = 0; t < t_cnt; ++t) {
            int d = d0 + t;
            if (!valid[d]) continue;
            double ph_rad = grid.phi_ext_deg[d] * DEG2RAD;
            double st_i = sin_int[d];
            double ct_i = cos_int[d];
            double sp = std::sin(ph_rad), cp = std::cos(ph_rad);
            kx_u[t] = st_i * cp;
            ky_u[t] = st_i * sp;
            kz_u[t] = ct_i;
            kx[t] = k_r * kx_u[t];
            ky[t] = k_r * ky_u[t];
            kz[t] = k_r * kz_u[t];
            inv_ct[t] = 1.0 / ct_i;

            c64* Yt = Y_tile.data() + static_cast<size_t>(t) * max_n_ch;
            math::sph_harm_all(max_lmax, ct_i, std::abs(st_i), ph_rad, Yt);
            for (int l = 0; l <= max_lmax; ++l) {
                c64 pm = math::pow_minus_i(l + 1);
                int base = l * l;
                for (int k = 0; k < 2 * l + 1; ++k) Yt[base + k] *= pm;
            }
        }

        const char tN = 'N';
        const c64 one(1.0, 0.0), zero(0.0, 0.0);

        for (int a = 0; a < n_atoms; ++a) {
            double xa = ax[a], ya = ay[a], za = az[a];
            double depth = compute_surface_depth(cluster.z_surf, za, cfg.z_surf_softplus_tau_A);
            const bool eval_dw = (cfg.farfield_dw || cfg.farfield_dw_correlated) &&
                                 init_state.coherent_terms.empty() && a != em_idx;
            double dx = 0.0, dy = 0.0, dz = 0.0, r_ae = 0.0, inv_r = 0.0, u_ae_z = 0.0;
            if (eval_dw) {
                dx = xa - ex;
                dy = ya - ey;
                dz = za - ez;
                r_ae = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r_ae > 1e-12) {
                    inv_r = 1.0 / r_ae;
                    u_ae_z = dz * inv_r;
                }
            }
            const uint8_t s_free =
                (static_cast<size_t>(a) < surface_free.size()) ? surface_free[a] : 0;
            const double u2 = atom_u2[a];

            for (int t = 0; t < t_cnt; ++t) {
                int d = d0 + t;
                if (!valid[d]) {
                    w_atom_tile[t] = c64(0.0, 0.0);
                    continue;
                }
                double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp * inv_ct[t]) : 1.0;
                double dw = 1.0;
                if (eval_dw && r_ae > 1e-12) {
                    double cos_je = (kx_u[t] * dx + ky_u[t] * dy + kz_u[t] * dz) * inv_r;
                    if (cfg.farfield_dw_correlated) {
                        double q_eff = k_r * std::sqrt(std::max(0.0, 1.0 - cos_je));
                        dw = compute_pair_cdw_weight(
                            cluster, em_idx, a, r_ae, q_eff, cluster.temperature_K, 1.0, true);
                    } else if (u2 > 0.0) {
                        dw = eval_cskz2j_farfield_dw_value(
                            k_r, u2, cos_je, kz_u[t], u_ae_z, s_free, 1.0);
                    }
                }
                double phase_arg = -(kx[t] * xa + ky[t] * ya + kz[t] * za);
                w_atom_tile[t] = t_bar[d] * (att * dw) * c64(std::cos(phase_arg), std::sin(phase_arg));
            }

            int off_a = atom_offset[a];
            int n_ch_a = n_ch_atom[a];
            const c64* Ca = C_total + static_cast<size_t>(off_a) * q_rhs;

            if (contract_y_first) {
                if (t_cnt >= 8 && n_ch_a >= 16) {
                    zgemm_(&tN, &tN, &q_rhs, &t_cnt, &n_ch_a, &one,
                           Ca, &q_rhs, Y_tile.data(), &max_n_ch,
                           &zero, tmp_tile.data(), &q_rhs);
                } else {
                    std::fill_n(tmp_tile.data(), static_cast<size_t>(t_cnt) * q_rhs, c64(0.0, 0.0));
                    for (int t = 0; t < t_cnt; ++t) {
                        if (!valid[d0 + t]) continue;
                        const c64* Yt = Y_tile.data() + static_cast<size_t>(t) * max_n_ch;
                        c64* dst = tmp_tile.data() + static_cast<size_t>(t) * q_rhs;
                        for (int L = 0; L < n_ch_a; ++L) {
                            c64 yv = Yt[L];
                            const c64* row = Ca + static_cast<size_t>(L) * q_rhs;
                            for (int nu = 0; nu < q_rhs; ++nu) dst[nu] += yv * row[nu];
                        }
                    }
                }
                for (int t = 0; t < t_cnt; ++t) {
                    if (!valid[d0 + t]) continue;
                    c64 wa = w_atom_tile[t];
                    const c64* src = tmp_tile.data() + static_cast<size_t>(t) * q_rhs;
                    c64* dst = psi_tile.data() + static_cast<size_t>(t) * q_rhs;
                    for (int nu = 0; nu < q_rhs; ++nu) dst[nu] += wa * src[nu];
                }

                if (C_direct != nullptr) {
                    const c64* Ca0 = C_direct + static_cast<size_t>(off_a) * q_rhs;
                    if (t_cnt >= 8 && n_ch_a >= 16) {
                        zgemm_(&tN, &tN, &q_rhs, &t_cnt, &n_ch_a, &one,
                               Ca0, &q_rhs, Y_tile.data(), &max_n_ch,
                               &zero, tmp_tile.data(), &q_rhs);
                    } else {
                        std::fill_n(tmp_tile.data(), static_cast<size_t>(t_cnt) * q_rhs, c64(0.0, 0.0));
                        for (int t = 0; t < t_cnt; ++t) {
                            if (!valid[d0 + t]) continue;
                            const c64* Yt = Y_tile.data() + static_cast<size_t>(t) * max_n_ch;
                            c64* dst = tmp_tile.data() + static_cast<size_t>(t) * q_rhs;
                            for (int L = 0; L < n_ch_a; ++L) {
                                c64 yv = Yt[L];
                                const c64* row0 = Ca0 + static_cast<size_t>(L) * q_rhs;
                                for (int nu = 0; nu < q_rhs; ++nu) dst[nu] += yv * row0[nu];
                            }
                        }
                    }
                    for (int t = 0; t < t_cnt; ++t) {
                        if (!valid[d0 + t]) continue;
                        c64 wa = w_atom_tile[t];
                        const c64* src = tmp_tile.data() + static_cast<size_t>(t) * q_rhs;
                        c64* dst = psi0_tile.data() + static_cast<size_t>(t) * q_rhs;
                        for (int nu = 0; nu < q_rhs; ++nu) dst[nu] += wa * src[nu];
                    }
                }
            } else {
                for (int t = 0; t < t_cnt; ++t) {
                    const c64* Yt = Y_tile.data() + static_cast<size_t>(t) * max_n_ch;
                    c64* Ywt = Yw_tile.data() + static_cast<size_t>(t) * n_ch_a;
                    c64 wa = w_atom_tile[t];
                    for (int L = 0; L < n_ch_a; ++L) Ywt[L] = wa * Yt[L];
                }
                if (t_cnt >= 8 && n_ch_a >= 16) {
                    zgemm_(&tN, &tN, &q_rhs, &t_cnt, &n_ch_a, &one,
                           Ca, &q_rhs, Yw_tile.data(), &n_ch_a,
                           &one, psi_tile.data(), &q_rhs);
                } else {
                    for (int t = 0; t < t_cnt; ++t) {
                        if (!valid[d0 + t]) continue;
                        const c64* Ywt = Yw_tile.data() + static_cast<size_t>(t) * n_ch_a;
                        c64* dst = psi_tile.data() + static_cast<size_t>(t) * q_rhs;
                        for (int L = 0; L < n_ch_a; ++L) {
                            c64 yw = Ywt[L];
                            const c64* row = Ca + static_cast<size_t>(L) * q_rhs;
                            for (int nu = 0; nu < q_rhs; ++nu) dst[nu] += yw * row[nu];
                        }
                    }
                }

                if (C_direct != nullptr) {
                    const c64* Ca0 = C_direct + static_cast<size_t>(off_a) * q_rhs;
                    if (t_cnt >= 8 && n_ch_a >= 16) {
                        zgemm_(&tN, &tN, &q_rhs, &t_cnt, &n_ch_a, &one,
                               Ca0, &q_rhs, Yw_tile.data(), &n_ch_a,
                               &one, psi0_tile.data(), &q_rhs);
                    } else {
                        for (int t = 0; t < t_cnt; ++t) {
                            if (!valid[d0 + t]) continue;
                            const c64* Ywt = Yw_tile.data() + static_cast<size_t>(t) * n_ch_a;
                            c64* dst = psi0_tile.data() + static_cast<size_t>(t) * q_rhs;
                            for (int L = 0; L < n_ch_a; ++L) {
                                c64 yw = Ywt[L];
                                const c64* row0 = Ca0 + static_cast<size_t>(L) * q_rhs;
                                for (int nu = 0; nu < q_rhs; ++nu) dst[nu] += yw * row0[nu];
                            }
                        }
                    }
                }
            }

            if (C_direct == nullptr && init_state.coherent_terms.empty() && a == em_idx) {
                for (int nu = 0; nu < q_rhs; ++nu) {
                    int l_f = 0, m_f = 0;
                    dipole_col_to_lm(init_state.l_core, nu, l_f, m_f);
                    if (l_f <= atom_lmax[a]) {
                        int L_f = lm_to_L(l_f, m_f);
                        c64 m_rad = get_m_rad_direct(init_state.l_core, l_f, rad_minus, rad_plus);
                        for (int t = 0; t < t_cnt; ++t) {
                            if (!valid[d0 + t]) continue;
                            const c64* Yt = Y_tile.data() + static_cast<size_t>(t) * max_n_ch;
                            psi0_tile[static_cast<size_t>(t) * q_rhs + nu] +=
                                w_atom_tile[t] * Yt[L_f] * m_rad;
                        }
                    }
                }
            }
        }

        if (C_direct == nullptr && !init_state.coherent_terms.empty()) {
            for (const auto& se : coh_entries) {
                int a = se.atom_idx;
                double xa = ax[a], ya = ay[a], za = az[a];
                double depth = compute_surface_depth(cluster.z_surf, za, cfg.z_surf_softplus_tau_A);
                for (int t = 0; t < t_cnt; ++t) {
                    int d = d0 + t;
                    if (!valid[d]) continue;
                    double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp * inv_ct[t]) : 1.0;
                    double phase_arg = -(kx[t] * xa + ky[t] * ya + kz[t] * za);
                    c64 w_atom = t_bar[d] * att * c64(std::cos(phase_arg), std::sin(phase_arg));
                    const c64* Yt = Y_tile.data() + static_cast<size_t>(t) * max_n_ch;
                    psi0_tile[static_cast<size_t>(t) * q_rhs + se.col_nu] +=
                        w_atom * Yt[se.L_f] * se.coeff;
                }
            }
        }

        for (int t = 0; t < t_cnt; ++t) {
            int d = d0 + t;
            if (!valid[d]) continue;
            double th_rad = grid.theta_ext_deg[d] * DEG2RAD;
            double ph_rad = grid.phi_ext_deg[d] * DEG2RAD;
            double ct_i = cos_int[d];
            const c64* psi = psi_tile.data() + static_cast<size_t>(t) * q_rhs;
            const c64* psi0 = psi0_tile.data() + static_cast<size_t>(t) * q_rhs;

            double I_val = 0.0, I0_val = 0.0;
            contract_polarization_state(cfg, use_cartesian_pol, dip, th_rad, ph_rad,
                                        psi, psi0, I_val, I0_val);
            if (cfg.apply_snell_jacobian) {
                double jac = compute_snell_jacobian(th_rad, ct_i, E_ext_eV, V_snell);
                I_val *= jac;
                I0_val *= jac;
            }
            res.intensity[d] = I_val;
            res.intensity_direct[d] = I0_val;
            res.chi[d] = (I0_val > 1e-300) ? ((I_val - I0_val) / I0_val) : 0.0;

            if (cfg.store_detector_amps) {
                for (int nu = 0; nu < q_rhs; ++nu) {
                    res.detector_amps[static_cast<size_t>(d) * q_rhs + nu] = psi[nu];
                }
            }
        }
    }, 1);

    if (cfg.store_per_emitter && init_state.coherent_terms.empty()) {
        res.per_emitter_intensity = res.intensity;
    }

    if (cfg.cone_sigma_deg > 0.0) {
        apply_cone_smoothing_post(grid, cfg.cone_sigma_deg, valid, 1,
                                  res.intensity, res.intensity_direct, res.chi,
                                  res.per_emitter_intensity.empty() ? nullptr : &res.per_emitter_intensity);
    }

    res.timings.post_ms = elapsed_ms(t0);
    res.timings.total_ms = res.timings.post_ms;
    res.timings.host_rss_mib = current_host_rss_mib();
    res.timings.gpu_vram_mib = gpu_vram_used_mib();
    return res;
}

PostResult eval_post_reciprocity(const ClusterSpec& cluster,
                                 const InitialStateSpec& init_state,
                                 const std::vector<int>& atom_lmax,
                                 const std::vector<int>& atom_offset,
                                 const TMatrixTable& tmat,
                                 int energy_idx,
                                 const c64* W_reciprocity,
                                 const DetectorGrid& grid,
                                 const PostConfig& cfg,
                                 const DftGridData* dft) {
    auto t0 = std::chrono::steady_clock::now();

    int n_atoms = cluster.n_atoms();
    int n_angles = grid.size();
    if (static_cast<int>(grid.phi_ext_deg.size()) != n_angles) {
        throw std::invalid_argument("eval_post_reciprocity: DetectorGrid size mismatch");
    }
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("eval_post_reciprocity: energy_idx out of range");
    }
    if (static_cast<int>(atom_lmax.size()) != n_atoms ||
        static_cast<int>(atom_offset.size()) != n_atoms + 1) {
        throw std::invalid_argument("eval_post_reciprocity: atom_lmax / atom_offset size mismatch");
    }
    if (W_reciprocity == nullptr && n_atoms > 0 && n_angles > 0) {
        throw std::invalid_argument("eval_post_reciprocity: W_reciprocity is null");
    }
    validate_post_inputs(cfg, tmat, energy_idx, "eval_post_reciprocity");

    double E_ext_eV = tmat.energies_ext_eV[energy_idx];
    double V0_eV = tmat.effective_v0(energy_idx);
    c64 k_tilde = tmat.k_tilde[energy_idx];
    double k_r = k_tilde.real();
    double imfp_A = (energy_idx < static_cast<int>(tmat.imfp_A.size())) ? tmat.imfp_A[energy_idx] : -1.0;
    double inv_2imfp = (imfp_A > 0.0 && imfp_A < 1e29)
                           ? (1.0 / (2.0 * imfp_A))
                           : std::max(0.0, k_tilde.imag());

    if (!tmat.has_radial) {
        throw std::invalid_argument(
            "eval_post_reciprocity: TMatrixTable has has_radial=false (LEED/no-radial mode); "
            "radial dipole matrix elements are required for PED intensity");
    }

    c64 rad_minus(0.0, 0.0), rad_plus(0.0, 0.0);
    if (energy_idx < static_cast<int>(tmat.radial_dipole_minus.size())) {
        rad_minus = tmat.radial_dipole_minus[energy_idx];
    }
    if (energy_idx < static_cast<int>(tmat.radial_dipole_plus.size())) {
        rad_plus = tmat.radial_dipole_plus[energy_idx];
    }

    bool coherent = !init_state.coherent_terms.empty();
    bool use_cartesian_pol = false;
    int q_rhs = init_state.q_rhs();
    std::vector<SparseSourceEntry> coh_entries;
    std::vector<int> coh_atoms;
    int max_emit_lmax = 0;

    std::vector<int> emitters;
    std::vector<double> emit_weights;
    if (coherent) {
        build_sparse_source_for_coherent(init_state, atom_lmax, atom_offset, rad_minus, rad_plus,
                                         use_cartesian_pol, q_rhs, coh_entries, coh_atoms);
        for (int a : coh_atoms) {
            if (atom_lmax[a] > max_emit_lmax) max_emit_lmax = atom_lmax[a];
        }
    } else {
        if (init_state.emitter_indices.empty()) {
            emitters = {cluster.emitter_index};
        } else {
            emitters = init_state.emitter_indices;
        }
        int n_em = static_cast<int>(emitters.size());
        emit_weights.assign(n_em, 1.0);
        if (!init_state.emitter_weights.empty()) {
            if (static_cast<int>(init_state.emitter_weights.size()) != n_em) {
                throw std::invalid_argument("eval_post_reciprocity: emitter_weights size mismatch");
            }
            emit_weights = init_state.emitter_weights;
        }
        for (int a : emitters) {
            if (a < 0 || a >= n_atoms) {
                throw std::out_of_range("eval_post_reciprocity: emitter_index out of range");
            }
            if (atom_lmax[a] > max_emit_lmax) max_emit_lmax = atom_lmax[a];
        }
    }

    int n_emit_rows = coherent ? 1 : static_cast<int>(emitters.size());
    PostResult res;
    res.energy_ext_eV = E_ext_eV;
    res.intensity.assign(n_angles, 0.0);
    res.intensity_direct.assign(n_angles, 0.0);
    res.chi.assign(n_angles, 0.0);
    if (cfg.store_per_emitter && !coherent) {
        res.per_emitter_intensity.assign(static_cast<size_t>(n_emit_rows) * n_angles, 0.0);
    }
    if (cfg.store_detector_amps && (coherent || n_emit_rows == 1)) {
        res.detector_amps.assign(static_cast<size_t>(n_angles) * q_rhs, c64(0.0, 0.0));
    }

    if (n_angles == 0 || n_atoms == 0) {
        res.timings.post_ms = elapsed_ms(t0);
        res.timings.total_ms = res.timings.post_ms;
        res.timings.host_rss_mib = current_host_rss_mib();
        return res;
    }

    DipoleGauntTable dip = build_dipole_gaunt_table(init_state.l_core);
    std::vector<uint8_t> valid;
    std::vector<double> sin_int, cos_int;
    std::vector<c64> t_bar = compute_barrier_per_angle(
        grid, E_ext_eV, V0_eV, tmat.v_mt0_eV, cfg, dft, valid, sin_int, cos_int);
    double V_snell = (dft != nullptr && !dft->v_bar_z_eV.empty()) ? V0_eV : (V0_eV - tmat.v_mt0_eV);

    int max_n_ch_emit = n_channels(max_emit_lmax);
    // Precompute canonical channel metadata for single/multi-emitter loops
    struct CanonEntry {
        int L_f = 0;
        int l_f = 0;
        c64 m_rad = {0.0, 0.0};
    };
    std::vector<CanonEntry> canon;
    if (!coherent) {
        canon.resize(q_rhs);
        for (int nu = 0; nu < q_rhs; ++nu) {
            int lf = 0, mf = 0;
            dipole_col_to_lm(init_state.l_core, nu, lf, mf);
            canon[nu] = {lm_to_L(lf, mf), lf, get_m_rad_direct(init_state.l_core, lf, rad_minus, rad_plus)};
        }
    }

    parallel_for(0, n_angles, [&](int d) {
        if (!valid[d]) return;
        double th_rad = grid.theta_ext_deg[d] * DEG2RAD;
        double ph_rad = grid.phi_ext_deg[d] * DEG2RAD;
        double st_i = sin_int[d], ct_i = cos_int[d];
        double sp = std::sin(ph_rad), cp = std::cos(ph_rad);
        double kx = k_r * st_i * cp;
        double ky = k_r * st_i * sp;
        double kz = k_r * ct_i;

        std::vector<c64> Y_buf(max_n_ch_emit);
        math::sph_harm_all(max_emit_lmax, ct_i, std::abs(st_i), ph_rad, Y_buf.data());
        for (int l = 0; l <= max_emit_lmax; ++l) {
            c64 pm = math::pow_minus_i(l + 1);
            int base = l * l;
            for (int k = 0; k < 2 * l + 1; ++k) Y_buf[base + k] *= pm;
        }

        c64 tb = t_bar[d];
        std::vector<c64> psi(q_rhs, c64(0.0, 0.0));
        std::vector<c64> psi0(q_rhs, c64(0.0, 0.0));

        if (coherent) {
            for (const auto& se : coh_entries) {
                int a = se.atom_idx;
                double xa = cluster.atoms[a].x;
                double ya = cluster.atoms[a].y;
                double za = cluster.atoms[a].z;
                double depth = compute_surface_depth(cluster.z_surf, za, cfg.z_surf_softplus_tau_A);
                double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp / ct_i) : 1.0;
                double phase_arg = -(kx * xa + ky * ya + kz * za);
                c64 p_val = tb * att * c64(std::cos(phase_arg), std::sin(phase_arg)) * Y_buf[se.L_f];

                psi[se.col_nu] += se.coeff * W_reciprocity[static_cast<size_t>(se.row_idx) * n_angles + d];
                psi0[se.col_nu] += se.coeff * p_val;
            }
            double I_val = 0.0, I0_val = 0.0;
            contract_polarization_state(cfg, use_cartesian_pol, dip, th_rad, ph_rad,
                                        psi.data(), psi0.data(), I_val, I0_val);
            if (cfg.apply_snell_jacobian) {
                double jac = compute_snell_jacobian(th_rad, ct_i, E_ext_eV, V_snell);
                I_val *= jac;
                I0_val *= jac;
            }
            res.intensity[d] = I_val;
            res.intensity_direct[d] = I0_val;
            res.chi[d] = (I0_val > 1e-300) ? ((I_val - I0_val) / I0_val) : 0.0;
            if (cfg.store_detector_amps) {
                for (int nu = 0; nu < q_rhs; ++nu) {
                    res.detector_amps[static_cast<size_t>(d) * q_rhs + nu] = psi[nu];
                }
            }
        } else {
            double I_sum = 0.0, I0_sum = 0.0;
            for (int ie = 0; ie < n_emit_rows; ++ie) {
                int em = emitters[ie];
                int off_em = atom_offset[em];
                int l_em = atom_lmax[em];
                double xa = cluster.atoms[em].x;
                double ya = cluster.atoms[em].y;
                double za = cluster.atoms[em].z;
                double depth = compute_surface_depth(cluster.z_surf, za, cfg.z_surf_softplus_tau_A);
                double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp / ct_i) : 1.0;
                double phase_arg = -(kx * xa + ky * ya + kz * za);
                c64 w_em = tb * att * c64(std::cos(phase_arg), std::sin(phase_arg));

                for (int nu = 0; nu < q_rhs; ++nu) {
                    const auto& ce = canon[nu];
                    if (ce.l_f <= l_em) {
                        psi[nu] = ce.m_rad * W_reciprocity[static_cast<size_t>(off_em + ce.L_f) * n_angles + d];
                        psi0[nu] = ce.m_rad * (w_em * Y_buf[ce.L_f]);
                    } else {
                        psi[nu] = c64(0.0, 0.0);
                        psi0[nu] = c64(0.0, 0.0);
                    }
                }

                double I_em = 0.0, I0_em = 0.0;
                contract_polarization_state(cfg, false, dip, th_rad, ph_rad,
                                            psi.data(), psi0.data(), I_em, I0_em);
                if (cfg.apply_snell_jacobian) {
                    double jac = compute_snell_jacobian(th_rad, ct_i, E_ext_eV, V_snell);
                    I_em *= jac;
                    I0_em *= jac;
                }
                if (cfg.store_per_emitter) {
                    res.per_emitter_intensity[static_cast<size_t>(ie) * n_angles + d] = I_em;
                }
                I_sum += emit_weights[ie] * I_em;
                I0_sum += emit_weights[ie] * I0_em;
                if (cfg.store_detector_amps && n_emit_rows == 1) {
                    for (int nu = 0; nu < q_rhs; ++nu) {
                        res.detector_amps[static_cast<size_t>(d) * q_rhs + nu] = psi[nu];
                    }
                }
            }
            res.intensity[d] = I_sum;
            res.intensity_direct[d] = I0_sum;
            res.chi[d] = (I0_sum > 1e-300) ? ((I_sum - I0_sum) / I0_sum) : 0.0;
        }
    }, 8);

    if (cfg.cone_sigma_deg > 0.0) {
        apply_cone_smoothing_post(grid, cfg.cone_sigma_deg, valid, n_emit_rows,
                                  res.intensity, res.intensity_direct, res.chi,
                                  res.per_emitter_intensity.empty() ? nullptr : &res.per_emitter_intensity);
    }

    res.timings.post_ms = elapsed_ms(t0);
    res.timings.total_ms = res.timings.post_ms;
    res.timings.host_rss_mib = current_host_rss_mib();
    res.timings.gpu_vram_mib = gpu_vram_used_mib();
    return res;
}

PostResult apply_symmetry_domain_average(const DetectorGrid& grid,
                                         const PostResult& single_domain,
                                         const std::vector<std::array<double, 9>>& domain_rotations) {
    auto t0 = std::chrono::steady_clock::now();
    int n_angles = grid.size();
    if (domain_rotations.empty() || n_angles == 0 ||
        static_cast<int>(single_domain.intensity.size()) != n_angles) {
        return single_domain;
    }

    PostResult out = single_domain;
    int n_dom = static_cast<int>(domain_rotations.size());
    bool has_direct = (static_cast<int>(single_domain.intensity_direct.size()) == n_angles);
    bool has_emit = (!single_domain.per_emitter_intensity.empty() &&
                     (single_domain.per_emitter_intensity.size() % static_cast<size_t>(n_angles) == 0));
    int n_emit = has_emit ? static_cast<int>(single_domain.per_emitter_intensity.size() / n_angles) : 0;

    std::vector<double> ux(n_angles), uy(n_angles), uz(n_angles);
    parallel_for(0, n_angles, [&](int i) {
        double th = grid.theta_ext_deg[i] * DEG2RAD;
        double ph = grid.phi_ext_deg[i] * DEG2RAD;
        double st = std::sin(th);
        ux[i] = st * std::cos(ph);
        uy[i] = st * std::sin(ph);
        uz[i] = std::cos(th);
    }, 256);

    out.intensity.assign(n_angles, 0.0);
    out.chi.assign(n_angles, 0.0);
    if (has_direct) out.intensity_direct.assign(n_angles, 0.0);
    if (has_emit) out.per_emitter_intensity.assign(single_domain.per_emitter_intensity.size(), 0.0);

    // Build transpose rotation matrices R^T so rotated domain maps detector k -> k_ref = R^T k
    std::vector<std::array<double, 9>> rt_list(n_dom);
    for (int id = 0; id < n_dom; ++id) {
        const auto& R = domain_rotations[id];
        rt_list[id] = {R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]};
    }

    parallel_for(0, n_angles, [&](int i) {
        double k0x = ux[i], k0y = uy[i], k0z = uz[i];
        double sum_I = 0.0, sum_I0 = 0.0;

        for (int id = 0; id < n_dom; ++id) {
            const auto& RT = rt_list[id];
            double qx = RT[0] * k0x + RT[1] * k0y + RT[2] * k0z;
            double qy = RT[3] * k0x + RT[4] * k0y + RT[5] * k0z;
            double qz = RT[6] * k0x + RT[7] * k0y + RT[8] * k0z;

            constexpr int K = 4;
            int best_j[K] = {0, 0, 0, 0};
            double best_d2[K] = {1e30, 1e30, 1e30, 1e30};
            int exact_j = -1;

            for (int j = 0; j < n_angles; ++j) {
                double dx = qx - ux[j], dy = qy - uy[j], dz = qz - uz[j];
                double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < 1e-14) {
                    exact_j = j;
                    break;
                }
                if (d2 < best_d2[K - 1]) {
                    int pos = K - 1;
                    while (pos > 0 && d2 < best_d2[pos - 1]) {
                        best_d2[pos] = best_d2[pos - 1];
                        best_j[pos] = best_j[pos - 1];
                        --pos;
                    }
                    best_d2[pos] = d2;
                    best_j[pos] = j;
                }
            }

            if (exact_j >= 0) {
                sum_I += single_domain.intensity[exact_j];
                if (has_direct) sum_I0 += single_domain.intensity_direct[exact_j];
                for (int e = 0; e < n_emit; ++e) {
                    out.per_emitter_intensity[static_cast<size_t>(e) * n_angles + i] +=
                        single_domain.per_emitter_intensity[static_cast<size_t>(e) * n_angles + exact_j];
                }
            } else {
                int k_use = std::min(K, n_angles);
                double w_sum = 0.0, loc_I = 0.0, loc_I0 = 0.0;
                for (int r = 0; r < k_use; ++r) {
                    double w = 1.0 / (best_d2[r] + 1e-16);
                    int j = best_j[r];
                    w_sum += w;
                    loc_I += w * single_domain.intensity[j];
                    if (has_direct) loc_I0 += w * single_domain.intensity_direct[j];
                }
                if (w_sum > 0.0) {
                    double inv_w = 1.0 / w_sum;
                    sum_I += loc_I * inv_w;
                    if (has_direct) sum_I0 += loc_I0 * inv_w;
                    for (int e = 0; e < n_emit; ++e) {
                        double loc_e = 0.0;
                        for (int r = 0; r < k_use; ++r) {
                            double w = 1.0 / (best_d2[r] + 1e-16);
                            loc_e += w * single_domain.per_emitter_intensity[static_cast<size_t>(e) * n_angles + best_j[r]];
                        }
                        out.per_emitter_intensity[static_cast<size_t>(e) * n_angles + i] += loc_e * inv_w;
                    }
                }
            }
        }

        double inv_dom = 1.0 / static_cast<double>(n_dom);
        out.intensity[i] = sum_I * inv_dom;
        if (has_direct) out.intensity_direct[i] = sum_I0 * inv_dom;
        out.chi[i] = (has_direct && out.intensity_direct[i] > 1e-300)
                         ? ((out.intensity[i] - out.intensity_direct[i]) / out.intensity_direct[i])
                         : 0.0;
        for (int e = 0; e < n_emit; ++e) {
            out.per_emitter_intensity[static_cast<size_t>(e) * n_angles + i] *= inv_dom;
        }
    }, 16);

    out.timings.post_ms += elapsed_ms(t0);
    out.timings.total_ms += elapsed_ms(t0);
    return out;
}

std::vector<double> apply_cone_smoothing_adjoint(const DetectorGrid& grid,
                                                 double cone_sigma_deg,
                                                 const std::vector<uint8_t>& valid,
                                                 const std::vector<double>& grad_out) {
    int n_angles = grid.size();
    if (static_cast<int>(grid.phi_ext_deg.size()) != n_angles) {
        throw std::invalid_argument("apply_cone_smoothing_adjoint: DetectorGrid size mismatch");
    }
    if (static_cast<int>(grad_out.size()) != n_angles) {
        throw std::invalid_argument("apply_cone_smoothing_adjoint: grad_out size mismatch");
    }
    if (!valid.empty() && static_cast<int>(valid.size()) != n_angles) {
        throw std::invalid_argument("apply_cone_smoothing_adjoint: valid mask size mismatch");
    }
    if (cone_sigma_deg <= 0.0 || n_angles <= 1) {
        return grad_out;
    }

    auto is_valid = [&](int idx) -> bool {
        return valid.empty() ? true : (valid[idx] != 0);
    };

    double sigma_rad = cone_sigma_deg * DEG2RAD;
    double inv_2sig2 = 0.5 / (sigma_rad * sigma_rad);
    double max_gamma = std::min(PI, 5.0 * sigma_rad);
    double cos_cut = std::cos(max_gamma);
    double chord_cut = 2.0 * std::sin(0.5 * max_gamma);

    std::vector<double> ux(n_angles), uy(n_angles), uz(n_angles);
    parallel_for(0, n_angles, [&](int i) {
        double th = grid.theta_ext_deg[i] * DEG2RAD;
        double ph = grid.phi_ext_deg[i] * DEG2RAD;
        double st = std::sin(th);
        ux[i] = st * std::cos(ph);
        uy[i] = st * std::sin(ph);
        uz[i] = std::cos(th);
    }, 256);

    std::vector<double> g_scaled(n_angles, 0.0);
    parallel_for(0, n_angles, [&](int i) {
        if (!is_valid(i)) return;
        double uxi = ux[i], uyi = uy[i], uzi = uz[i];
        double w_sum = 0.0;
        for (int j = 0; j < n_angles; ++j) {
            if (!is_valid(j)) continue;
            if (std::abs(uzi - uz[j]) > chord_cut) continue;
            double dot = uxi * ux[j] + uyi * uy[j] + uzi * uz[j];
            if (dot < cos_cut) continue;
            double gamma = std::acos(std::min(1.0, dot));
            w_sum += std::exp(-gamma * gamma * inv_2sig2);
        }
        if (w_sum > 0.0) {
            g_scaled[i] = grad_out[i] / w_sum;
        }
    }, 16);

    std::vector<double> grad_in(n_angles, 0.0);
    parallel_for(0, n_angles, [&](int j) {
        if (!is_valid(j)) return;
        double uxj = ux[j], uyj = uy[j], uzj = uz[j];
        double acc = 0.0;
        for (int i = 0; i < n_angles; ++i) {
            if (!is_valid(i)) continue;
            if (std::abs(uz[i] - uzj) > chord_cut) continue;
            double dot = ux[i] * uxj + uy[i] * uyj + uz[i] * uzj;
            if (dot < cos_cut) continue;
            double gamma = std::acos(std::min(1.0, dot));
            double w = std::exp(-gamma * gamma * inv_2sig2);
            acc += w * g_scaled[i];
        }
        grad_in[j] = acc;
    }, 16);

    return grad_in;
}

std::vector<double> apply_symmetry_domain_average_adjoint(
    const DetectorGrid& grid,
    const std::vector<std::array<double, 9>>& domain_rotations,
    const std::vector<double>& grad_out) {
    int n_angles = grid.size();
    if (static_cast<int>(grid.phi_ext_deg.size()) != n_angles) {
        throw std::invalid_argument("apply_symmetry_domain_average_adjoint: DetectorGrid size mismatch");
    }
    if (static_cast<int>(grad_out.size()) != n_angles) {
        throw std::invalid_argument("apply_symmetry_domain_average_adjoint: grad_out size mismatch");
    }
    if (domain_rotations.empty() || n_angles == 0) {
        return grad_out;
    }

    int n_dom = static_cast<int>(domain_rotations.size());
    std::vector<double> ux(n_angles), uy(n_angles), uz(n_angles);
    parallel_for(0, n_angles, [&](int i) {
        double th = grid.theta_ext_deg[i] * DEG2RAD;
        double ph = grid.phi_ext_deg[i] * DEG2RAD;
        double st = std::sin(th);
        ux[i] = st * std::cos(ph);
        uy[i] = st * std::sin(ph);
        uz[i] = std::cos(th);
    }, 256);

    std::vector<std::array<double, 9>> rt_list(n_dom);
    for (int id = 0; id < n_dom; ++id) {
        const auto& R = domain_rotations[id];
        rt_list[id] = {R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]};
    }

    double inv_dom = 1.0 / static_cast<double>(n_dom);
    std::vector<double> grad_in(n_angles, 0.0);

    auto accum_angle = [&](int i, std::vector<double>& dst) {
        double gi = grad_out[i] * inv_dom;
        if (gi == 0.0) return;
        double k0x = ux[i], k0y = uy[i], k0z = uz[i];

        for (int id = 0; id < n_dom; ++id) {
            const auto& RT = rt_list[id];
            double qx = RT[0] * k0x + RT[1] * k0y + RT[2] * k0z;
            double qy = RT[3] * k0x + RT[4] * k0y + RT[5] * k0z;
            double qz = RT[6] * k0x + RT[7] * k0y + RT[8] * k0z;

            constexpr int K = 4;
            int best_j[K] = {0, 0, 0, 0};
            double best_d2[K] = {1e30, 1e30, 1e30, 1e30};
            int exact_j = -1;

            for (int j = 0; j < n_angles; ++j) {
                double dx = qx - ux[j], dy = qy - uy[j], dz = qz - uz[j];
                double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < 1e-14) {
                    exact_j = j;
                    break;
                }
                if (d2 < best_d2[K - 1]) {
                    int pos = K - 1;
                    while (pos > 0 && d2 < best_d2[pos - 1]) {
                        best_d2[pos] = best_d2[pos - 1];
                        best_j[pos] = best_j[pos - 1];
                        --pos;
                    }
                    best_d2[pos] = d2;
                    best_j[pos] = j;
                }
            }

            if (exact_j >= 0) {
                dst[exact_j] += gi;
            } else {
                int k_use = std::min(K, n_angles);
                double w_sum = 0.0;
                for (int r = 0; r < k_use; ++r) {
                    w_sum += 1.0 / (best_d2[r] + 1e-16);
                }
                if (w_sum > 0.0) {
                    double inv_w = gi / w_sum;
                    for (int r = 0; r < k_use; ++r) {
                        double w = 1.0 / (best_d2[r] + 1e-16);
                        dst[best_j[r]] += w * inv_w;
                    }
                }
            }
        }
    };

#ifdef _OPENMP
    const int n_threads = std::max(1, std::max(effective_num_threads(), omp_get_max_threads()));
    std::vector<std::vector<double>> thr_grad(n_threads, std::vector<double>(n_angles, 0.0));
    parallel_for(0, n_angles, [&](int i) {
        int tid = omp_get_thread_num();
        if (tid >= n_threads) tid = 0;
        accum_angle(i, thr_grad[tid]);
    }, 16);
    for (int t = 0; t < n_threads; ++t) {
        for (int j = 0; j < n_angles; ++j) grad_in[j] += thr_grad[t][j];
    }
#else
    for (int i = 0; i < n_angles; ++i) {
        accum_angle(i, grad_in);
    }
#endif

    return grad_in;
}

} // namespace korringa
