/**
 * @file adjoint.cpp
 * @brief Exact implicit-differentiation (adjoint-state) atomic-position gradients
 *        dL / dR_a and scalar parameter gradients (V0, IMFP, <u^2>_3D, S0^2)
 *        in a single algebraic-transpose solve A^T Lambda = Q.
 *
 * Mathematical Formulation (Wirtinger / complex-linear adjoint):
 *   Forward system:     A(R) C = C^0,       A(R) = I - T G^0(R)
 *   Real loss L(I):     dL = 2 Re( Q^T dC ) + dL_explicit
 *   Adjoint system:     A(R)^T Lambda = Q   (NO complex conjugation on A^T!)
 *                       where A^T = I - (G^0)^T T (reuses solve_ms_reciprocity directly!)
 *                       Reciprocity equivalence: A^{-T} = J T^{-1} A^{-1} T J
 *                       with J_{L,L'} = (-1)^{l+m} delta_{l,l'} delta_{m,-m'}.
 *   Position gradient:
 *     (a) Far-field plane-wave phase + softplus/clamped IMFP escape-depth
 *         + far-field DW (CSKZ2J / correlated CDW w.r.t. both R_a and R_em)
 *     (b) Multiple-scattering propagator derivative:
 *           dL / dR_a += 2 Re( sum_{b != a} [ Lambda_a^T T_a d(w_edge G^0_{ab})/dR_a C_b
 *                                           + Lambda_b^T T_b d(w_edge G^0_{ba})/dR_a C_a ] )
 *         evaluated per edge via 4th-order Cartesian central differences on the
 *         O(l_max^3) bilinear form w_edge(R_{ab}) * sum_nu (T_a Lambda_a)^T G^0_{ab}(R_{ab}) C_b,
 *         which is smooth even along the z-axis (no atan2 coordinate singularity).
 *
 * References:
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976); J. J. Barton & D. A. Shirley, PRB 32, 1892 (1985)
 *   - C. Brouder et al., Phys. Rev. B 37, 2430 (1988)
 *   - G. Beni & P. M. Platzman, Phys. Rev. B 14, 1514 (1976)
 */

#include "korringa/adjoint.hpp"
#include "korringa/math_special.hpp"
#include "korringa/post.hpp"
#include "korringa/threading_blas.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace korringa {

namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

// ============================================================================
// Compact Gaunt Cache for Exact Single-Pair G^0_{ab}(dx, dy, dz) Evaluation
// ============================================================================
struct AdjGaxEnt {
    int l = 0;
    int lp = 0;
    int offset_l_lp = 0;
    int offset_lp_l = 0;
    int lpp_begin = 0;
    int lpp_count = 0;
};

struct AdjGaxCache {
    int l_max = -1;
    std::vector<AdjGaxEnt> entries;
    std::vector<int> lpp_idx;
    std::vector<int> pow_i_phase;
    std::vector<double> weights;
};

const AdjGaxCache& get_adj_gax_cache(int l_max) {
    static std::mutex s_mtx;
    static std::unordered_map<int, AdjGaxCache> s_caches;
    std::lock_guard<std::mutex> lock(s_mtx);
    auto it = s_caches.find(l_max);
    if (it != s_caches.end()) return it->second;

    AdjGaxCache cache;
    cache.l_max = l_max;
    for (int m = 0; m <= l_max; ++m) {
        int m_off = gax_m_offset(l_max, m);
        int dim_m = l_max - m + 1;
        for (int l = m; l <= l_max; ++l) {
            for (int lp = m; lp <= l; ++lp) {
                AdjGaxEnt ent;
                ent.l = l;
                ent.lp = lp;
                ent.offset_l_lp = m_off + (l - m) * dim_m + (lp - m);
                ent.offset_lp_l = m_off + (lp - m) * dim_m + (l - m);
                ent.lpp_begin = static_cast<int>(cache.weights.size());
                double pref = std::sqrt(static_cast<double>(2 * l + 1) * static_cast<double>(2 * lp + 1));
                double m_sign = (m & 1) ? -1.0 : 1.0;
                for (int lpp = l - lp; lpp <= l + lp; lpp += 2) {
                    double g0 = math::wigner_3j_000(lp, l, lpp);
                    if (g0 == 0.0) continue;
                    double gm = (m == 0) ? g0 : math::wigner_3j(lp, l, lpp, -m, m, 0);
                    if (gm == 0.0) continue;
                    double w = m_sign * static_cast<double>(2 * lpp + 1) * pref * g0 * gm;
                    int ph = (l - lp + lpp + 4 * l_max) & 3;
                    cache.lpp_idx.push_back(lpp);
                    cache.pow_i_phase.push_back(ph);
                    cache.weights.push_back(w);
                }
                ent.lpp_count = static_cast<int>(cache.weights.size()) - ent.lpp_begin;
                cache.entries.push_back(ent);
            }
        }
    }
    auto ins = s_caches.emplace(l_max, std::move(cache));
    return ins.first->second;
}

// Evaluates exact bilinear form f(dx, dy, dz) = sum_{nu=0}^{q-1} u_a[:, nu]^T G^0_{ab}(dx, dy, dz) C_b[:, nu]
// in O(l_max^3 * q) matching propagator.cpp's RTR convention bit-for-bit.
struct PairBilinWorkspace {
    std::vector<c64> h_buf;
    std::vector<c64> gax;
    std::vector<double> d_tab;
    std::vector<c64> exp_pos;
    std::vector<c64> x_rot;
    std::vector<c64> u_rot;
    std::vector<c64> v_tilde;
    std::vector<c64> w_tilde;
};

c64 eval_pair_bilinear(int l_max_tab,
                       int la_max,
                       int lb_max,
                       int l_eff,
                       int q_rhs,
                       c64 k_tilde,
                       double dx,
                       double dy,
                       double dz,
                       const AdjGaxCache& cache,
                       const c64* u_a,
                       const c64* c_b,
                       PairBilinWorkspace& ws) {
    int l_cut = std::min(l_eff, std::min(la_max, lb_max));
    double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (r < 1e-12) return c64(0.0, 0.0);
    double cos_b = std::clamp(dz / r, -1.0, 1.0);
    double beta = std::acos(cos_b);
    double phi = std::atan2(dy, dx);

    int gax_stride = gax_size_per_r(l_max_tab);
    int d_stride = math::wigner_d_total_size(l_max_tab);
    if (ws.h_buf.size() < static_cast<size_t>(2 * l_max_tab + 1)) ws.h_buf.resize(2 * l_max_tab + 1);
    if (ws.gax.size() < static_cast<size_t>(gax_stride)) ws.gax.resize(gax_stride);
    if (ws.d_tab.size() < static_cast<size_t>(d_stride)) ws.d_tab.resize(d_stride);

    math::sph_hankel1_array(2 * l_max_tab, k_tilde * r, ws.h_buf.data());
    std::fill_n(ws.gax.data(), gax_stride, c64(0.0, 0.0));
    for (const auto& ent : cache.entries) {
        if (ent.l > l_cut || ent.lp > l_cut) continue;
        c64 sum(0.0, 0.0);
        int end = ent.lpp_begin + ent.lpp_count;
        for (int k = ent.lpp_begin; k < end; ++k) {
            sum += math::pow_i(cache.pow_i_phase[k]) * (ws.h_buf[cache.lpp_idx[k]] * cache.weights[k]);
        }
        ws.gax[ent.offset_l_lp] = sum;
        if (ent.l != ent.lp) {
            ws.gax[ent.offset_lp_l] = (((ent.l - ent.lp) & 1) != 0) ? -sum : sum;
        }
    }

    math::wigner_d_all(l_max_tab, beta, ws.d_tab.data());

    int n_ch_cut = n_channels(l_cut);
    if (ws.exp_pos.size() < static_cast<size_t>(2 * l_cut + 1)) ws.exp_pos.resize(2 * l_cut + 1);
    for (int m = -l_cut; m <= l_cut; ++m) {
        double ang = static_cast<double>(m) * phi;
        ws.exp_pos[m + l_cut] = c64(std::cos(ang), std::sin(ang));
    }
    size_t mat_sz = static_cast<size_t>(n_ch_cut) * q_rhs;
    if (ws.x_rot.size() < mat_sz) ws.x_rot.resize(mat_sz);
    if (ws.u_rot.size() < mat_sz) ws.u_rot.resize(mat_sz);
    if (ws.v_tilde.size() < static_cast<size_t>(l_cut + 1) * q_rhs) ws.v_tilde.resize(static_cast<size_t>(l_cut + 1) * q_rhs);
    if (ws.w_tilde.size() < static_cast<size_t>(l_cut + 1) * q_rhs) ws.w_tilde.resize(static_cast<size_t>(l_cut + 1) * q_rhs);

    // Twist C_b by exp(+i m' phi) and U_a by exp(-i m phi)
    for (int l = 0; l <= l_cut; ++l) {
        int L0 = l * l;
        for (int m = -l; m <= l; ++m) {
            c64 ep = ws.exp_pos[m + l_cut];
            c64 em = std::conj(ep);
            const c64* src_c = c_b + static_cast<size_t>(L0 + m + l) * q_rhs;
            const c64* src_u = u_a + static_cast<size_t>(L0 + m + l) * q_rhs;
            c64* dst_c = ws.x_rot.data() + static_cast<size_t>(L0 + m + l) * q_rhs;
            c64* dst_u = ws.u_rot.data() + static_cast<size_t>(L0 + m + l) * q_rhs;
            for (int nu = 0; nu < q_rhs; ++nu) {
                dst_c[nu] = ep * src_c[nu];
                dst_u[nu] = em * src_u[nu];
            }
        }
    }

    c64 total(0.0, 0.0);
    for (int mu = -l_cut; mu <= l_cut; ++mu) {
        int am = std::abs(mu);
        for (int l = am; l <= l_cut; ++l) {
            const double* d_blk = ws.d_tab.data() + math::wigner_d_offset(l);
            int dim = 2 * l + 1;
            int L0 = l * l;
            c64* vt = ws.v_tilde.data() + static_cast<size_t>(l) * q_rhs;
            c64* wt = ws.w_tilde.data() + static_cast<size_t>(l) * q_rhs;
            std::fill_n(vt, q_rhs, c64(0.0, 0.0));
            std::fill_n(wt, q_rhs, c64(0.0, 0.0));
            for (int m_off = 0; m_off < dim; ++m_off) {
                double dv = d_blk[m_off * dim + (mu + l)];
                const c64* xr = ws.x_rot.data() + static_cast<size_t>(L0 + m_off) * q_rhs;
                const c64* ur = ws.u_rot.data() + static_cast<size_t>(L0 + m_off) * q_rhs;
                for (int nu = 0; nu < q_rhs; ++nu) {
                    vt[nu] += dv * xr[nu];
                    wt[nu] += dv * ur[nu];
                }
            }
        }
        const c64* g_blk = ws.gax.data() + gax_m_offset(l_max_tab, am);
        int g_dim = l_max_tab - am + 1;
        for (int l = am; l <= l_cut; ++l) {
            const c64* wt = ws.w_tilde.data() + static_cast<size_t>(l) * q_rhs;
            for (int lp = am; lp <= l_cut; ++lp) {
                c64 gval = g_blk[(l - am) * g_dim + (lp - am)];
                const c64* vt = ws.v_tilde.data() + static_cast<size_t>(lp) * q_rhs;
                c64 acc(0.0, 0.0);
                for (int nu = 0; nu < q_rhs; ++nu) acc += wt[nu] * vt[nu];
                total += gval * acc;
            }
        }
    }
    return total;
}

// ============================================================================
// Dipole Contraction & Derivatives
// ============================================================================
struct AdjDipoleData {
    int l_core = 0;
    int q_rhs = 0;
    int n_mi = 0;
    std::vector<int8_t> dip_p;
    std::vector<double> dip_g;
};

AdjDipoleData build_adj_dipole(int l_core) {
    AdjDipoleData d;
    d.l_core = l_core;
    d.q_rhs = dipole_rhs_count(l_core);
    d.n_mi = 2 * l_core + 1;
    d.dip_p.assign(static_cast<size_t>(d.n_mi) * d.q_rhs, 0);
    d.dip_g.assign(static_cast<size_t>(d.n_mi) * d.q_rhs, 0.0);
    double pref = std::sqrt(FOUR_PI / 3.0);
    for (int im = 0; im < d.n_mi; ++im) {
        int m_i = im - l_core;
        for (int ku = 0; ku < d.q_rhs; ++ku) {
            int lf = 0, mf = 0;
            dipole_col_to_lm(l_core, ku, lf, mf);
            int pv = mf - m_i;
            if (pv >= -1 && pv <= 1) {
                d.dip_p[static_cast<size_t>(im) * d.q_rhs + ku] = static_cast<int8_t>(pv);
                d.dip_g[static_cast<size_t>(im) * d.q_rhs + ku] = pref * math::gaunt_coeff(lf, mf, l_core, m_i, 1, pv);
            }
        }
    }
    return d;
}

// Evaluates unscaled intensity I from detector channel amplitudes psi[q_rhs].
double eval_I_from_psi(const PostConfig& post_cfg,
                       bool use_cartesian_pol,
                       const AdjDipoleData& dip,
                       double th_rad,
                       double ph_rad,
                       const c64* psi) noexcept {
    c64 eps1[3], eps2[3];
    int n_pol = 1;
    compute_polarization_vectors(post_cfg, th_rad, ph_rad, eps1, eps2, n_pol);
    double sum_I = 0.0;

    if (use_cartesian_pol) {
        for (int ip = 0; ip < n_pol; ++ip) {
            const c64* eps = (ip == 0) ? eps1 : eps2;
            c64 amp = eps[0] * psi[0] + eps[1] * psi[1] + eps[2] * psi[2];
            sum_I += std::norm(amp);
        }
    } else {
        constexpr double inv_rt2 = 0.70710678118654752440;
        for (int ip = 0; ip < n_pol; ++ip) {
            const c64* eps = (ip == 0) ? eps1 : eps2;
            c64 e_sph[3];
            e_sph[0] = c64(eps[0].real() - eps[1].imag(), eps[0].imag() + eps[1].real()) * inv_rt2;
            e_sph[1] = eps[2];
            e_sph[2] = c64(-eps[0].real() - eps[1].imag(), -eps[0].imag() + eps[1].real()) * inv_rt2;
            for (int im = 0; im < dip.n_mi; ++im) {
                size_t base = static_cast<size_t>(im) * dip.q_rhs;
                c64 amp(0.0, 0.0);
                for (int ku = 0; ku < dip.q_rhs; ++ku) {
                    double gp = dip.dip_g[base + ku];
                    if (gp == 0.0) continue;
                    amp += (e_sph[dip.dip_p[base + ku] + 1] * gp) * psi[ku];
                }
                sum_I += std::norm(amp);
            }
        }
    }
    return sum_I / static_cast<double>(n_pol);
}

// Evaluates Wirtinger derivative g_psi[nu] = dI / dpsi[nu] such that dI = 2 Re(sum_nu g_psi[nu] dpsi[nu])
void eval_dI_dpsi(const PostConfig& post_cfg,
                  bool use_cartesian_pol,
                  const AdjDipoleData& dip,
                  double th_rad,
                  double ph_rad,
                  const c64* psi,
                  int q_rhs,
                  c64* g_psi_out) {
    std::fill_n(g_psi_out, q_rhs, c64(0.0, 0.0));
    c64 eps1[3], eps2[3];
    int n_pol = 1;
    compute_polarization_vectors(post_cfg, th_rad, ph_rad, eps1, eps2, n_pol);
    double inv_npol = 1.0 / static_cast<double>(n_pol);

    if (use_cartesian_pol) {
        for (int ip = 0; ip < n_pol; ++ip) {
            const c64* eps = (ip == 0) ? eps1 : eps2;
            c64 amp = eps[0] * psi[0] + eps[1] * psi[1] + eps[2] * psi[2];
            c64 ca = std::conj(amp) * inv_npol;
            g_psi_out[0] += ca * eps[0];
            g_psi_out[1] += ca * eps[1];
            g_psi_out[2] += ca * eps[2];
        }
        return;
    }

    constexpr double inv_rt2 = 0.70710678118654752440;
    for (int ip = 0; ip < n_pol; ++ip) {
        const c64* eps = (ip == 0) ? eps1 : eps2;
        c64 e_sph[3];
        e_sph[0] = c64(eps[0].real() - eps[1].imag(), eps[0].imag() + eps[1].real()) * inv_rt2;
        e_sph[1] = eps[2];
        e_sph[2] = c64(-eps[0].real() - eps[1].imag(), -eps[0].imag() + eps[1].real()) * inv_rt2;
        for (int im = 0; im < dip.n_mi; ++im) {
            size_t base = static_cast<size_t>(im) * dip.q_rhs;
            c64 amp(0.0, 0.0);
            for (int ku = 0; ku < dip.q_rhs; ++ku) {
                double gp = dip.dip_g[base + ku];
                if (gp == 0.0) continue;
                amp += (e_sph[dip.dip_p[base + ku] + 1] * gp) * psi[ku];
            }
            c64 ca = std::conj(amp) * inv_npol;
            for (int ku = 0; ku < dip.q_rhs; ++ku) {
                double gp = dip.dip_g[base + ku];
                if (gp == 0.0) continue;
                g_psi_out[ku] += ca * (e_sph[dip.dip_p[base + ku] + 1] * gp);
            }
        }
    }
}

void extract_t_diag_adj(const ClusterSpec& cluster,
                        const RTRPlan& plan,
                        const TMatrixTable& tmat,
                        int energy_idx,
                        bool thermal,
                        std::vector<c64>& t_diag) {
    int n_atoms = cluster.n_atoms();
    t_diag.assign(plan.n_dim, c64(0.0, 0.0));
    const auto& src = thermal ? tmat.t_thermal : tmat.t_bare;
    int stride_l = tmat.stride_l();
    size_t e_base = static_cast<size_t>(energy_idx) * static_cast<size_t>(tmat.n_types) * stride_l;
    for (int a = 0; a < n_atoms; ++a) {
        int itype = (a < static_cast<int>(tmat.atom_to_type.size())) ? tmat.atom_to_type[a] : 0;
        itype = std::clamp(itype, 0, tmat.n_types - 1);
        const c64* tl = src.data() + e_base + static_cast<size_t>(itype) * stride_l;
        int off_a = plan.atom_offset[a];
        for (int l = 0; l <= plan.atom_lmax[a]; ++l) {
            c64 val = (l <= tmat.l_max) ? tl[l] : c64(0.0, 0.0);
            for (int k = 0; k < 2 * l + 1; ++k) t_diag[off_a + l * l + k] = val;
        }
    }
}

// Evaluates combined edge weight w_edge = w_taper(r) * w_cdw(r, k_r) matching propagator.cpp.
inline double eval_edge_weight(const ClusterSpec& cluster,
                               const PropagatorConfig& cfg,
                               int atom_a,
                               int atom_b,
                               double dx,
                               double dy,
                               double dz,
                               double k_r) {
    double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (r < 1e-12) return 0.0;
    double w = 1.0;
    if (cfg.use_c2_taper && cfg.taper_rc_A > 0.0) {
        if (r >= cfg.taper_rc_A) return 0.0;
        double s = std::clamp((cfg.taper_rc_A - r) / std::max(cfg.taper_width_A, 1e-12), 0.0, 1.0);
        w *= s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
        if (w == 0.0) return 0.0;
    }
    if (cfg.enable_cdw_edges && cfg.cdw_damping_scale > 0.0) {
        double T_cdw = (cfg.cdw_temperature_K >= 0.0) ? cfg.cdw_temperature_K : cluster.temperature_K;
        w *= compute_pair_cdw_weight(
            cluster, atom_a, atom_b, r, k_r, T_cdw, cfg.cdw_damping_scale, cfg.cdw_include_zpm);
    }
    return w;
}

// Resolves per-atom <u^2>_3D (A^2) matching post.cpp::eval_post_forward.
inline std::vector<double> resolve_atom_u2(const ClusterSpec& cluster,
                                           const TMatrixTable& tmat,
                                           bool enabled) {
    int n_atoms = cluster.n_atoms();
    std::vector<double> atom_u2(n_atoms, 0.0);
    if (!enabled) return atom_u2;
    for (int a = 0; a < n_atoms; ++a) {
        if (cluster.atoms[a].u2_3d_A2 >= 0.0) {
            atom_u2[a] = cluster.atoms[a].u2_3d_A2;
        } else {
            int itype = (a < static_cast<int>(tmat.atom_to_type.size())) ? tmat.atom_to_type[a] : 0;
            if (itype >= 0 && itype < static_cast<int>(tmat.u2_3d_A2.size())) {
                atom_u2[a] = tmat.u2_3d_A2[itype];
            }
        }
    }
    return atom_u2;
}

// Precomputes Snell refraction, barrier transmission, and Jacobian per angle (deduplicating theta rings).
inline void precompute_barrier_and_snell(const DetectorGrid& grid,
                                         double E_ext_eV,
                                         double V0_eV,
                                         double V_MT0_eV,
                                         const PostConfig& post_cfg,
                                         const DftGridData* dft,
                                         bool enforce_cos_guard,
                                         const char* caller_name,
                                         std::vector<uint8_t>& valid,
                                         std::vector<double>& sin_int,
                                         std::vector<double>& cos_int,
                                         std::vector<c64>& t_bar,
                                         std::vector<double>& jac_arr) {
    int n_angles = grid.size();
    valid.assign(n_angles, 0);
    sin_int.assign(n_angles, 0.0);
    cos_int.assign(n_angles, 0.0);
    t_bar.assign(n_angles, c64(0.0, 0.0));
    jac_arr.assign(n_angles, 1.0);
    if (n_angles == 0) return;

    double V_snell = (dft != nullptr && !dft->v_bar_z_eV.empty()) ? V0_eV : (V0_eV - V_MT0_eV);

    // Deduplicate unique theta_ext_deg rings for eval_smooth_barrier_1d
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
    std::vector<uint8_t> uniq_ok(n_u, 0);
    std::vector<double> uniq_st(n_u, 0.0), uniq_ct(n_u, 0.0), uniq_jac(n_u, 1.0);
    std::vector<c64> uniq_t(n_u, c64(0.0, 0.0));

    for (int iu = 0; iu < n_u; ++iu) {
        double th_rad = uniq_th[iu] * DEG2RAD;
        double st_i = 0.0, ct_i = 0.0;
        if (compute_snell_refraction(th_rad, E_ext_eV, V_snell, st_i, ct_i)) {
            if (ct_i <= 1e-4) {
                if (enforce_cos_guard) {
                    throw std::invalid_argument(
                        std::string(caller_name) +
                        ": grazing angle with cos(theta_int) <= 1e-4 is unsupported (1/cos(theta_int) singularity)");
                }
                continue;
            }
            uniq_ok[iu] = 1;
            uniq_st[iu] = st_i;
            uniq_ct[iu] = ct_i;
            uniq_t[iu] = eval_smooth_barrier_1d(E_ext_eV, th_rad, V0_eV, V_MT0_eV, post_cfg, dft, nullptr);
            if (post_cfg.apply_snell_jacobian) {
                uniq_jac[iu] = compute_snell_jacobian(th_rad, ct_i, E_ext_eV, V_snell);
            }
        }
    }

    for (int d = 0; d < n_angles; ++d) {
        int iu = map_th[d];
        valid[d] = uniq_ok[iu];
        sin_int[d] = uniq_st[iu];
        cos_int[d] = uniq_ct[iu];
        t_bar[d] = uniq_t[iu];
        jac_arr[d] = uniq_jac[iu];
    }
}

inline void validate_adjoint_inputs(const DetectorGrid& grid,
                                    const TMatrixTable& tmat,
                                    int energy_idx,
                                    const SolverConfig& solver_cfg,
                                    const std::vector<double>& target_intensity,
                                    const std::vector<double>& weights,
                                    const std::vector<double>& custom_dL_dI,
                                    const char* caller_name) {
    const int n_angles = grid.size();
    if (static_cast<int>(grid.phi_ext_deg.size()) != n_angles) {
        throw std::invalid_argument(std::string(caller_name) + ": DetectorGrid size mismatch");
    }
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range(std::string(caller_name) + ": energy_idx out of range");
    }
    if (!target_intensity.empty() && static_cast<int>(target_intensity.size()) != n_angles) {
        throw std::invalid_argument(std::string(caller_name) + ": target_intensity size mismatch");
    }
    if (!weights.empty() && static_cast<int>(weights.size()) != n_angles) {
        throw std::invalid_argument(std::string(caller_name) + ": weights size mismatch");
    }
    if (!custom_dL_dI.empty() && static_cast<int>(custom_dL_dI.size()) != n_angles) {
        throw std::invalid_argument(std::string(caller_name) + ": custom_dL_dI size mismatch");
    }

    const int n_energies = tmat.n_energies();
    if (tmat.n_types <= 0 || tmat.l_max < 0) {
        throw std::invalid_argument(
            std::string(caller_name) + ": invalid TMatrixTable dimensions (n_types/l_max)");
    }
    if (tmat.k_tilde.size() != static_cast<size_t>(n_energies)) {
        throw std::invalid_argument(
            std::string(caller_name) + ": tmat.k_tilde size does not match energies_ext_eV");
    }
    if (!tmat.v0_per_energy_eV.empty() &&
        tmat.v0_per_energy_eV.size() != static_cast<size_t>(n_energies)) {
        throw std::invalid_argument(
            std::string(caller_name) + ": tmat.v0_per_energy_eV size does not match energies_ext_eV");
    }
    if (!tmat.imfp_A.empty() &&
        tmat.imfp_A.size() != static_cast<size_t>(n_energies)) {
        throw std::invalid_argument(
            std::string(caller_name) + ": tmat.imfp_A size does not match energies_ext_eV");
    }
    if (!tmat.radial_dipole_minus.empty() &&
        tmat.radial_dipole_minus.size() != static_cast<size_t>(n_energies)) {
        throw std::invalid_argument(
            std::string(caller_name) + ": tmat.radial_dipole_minus size does not match energies_ext_eV");
    }
    if (!tmat.radial_dipole_plus.empty() &&
        tmat.radial_dipole_plus.size() != static_cast<size_t>(n_energies)) {
        throw std::invalid_argument(
            std::string(caller_name) + ": tmat.radial_dipole_plus size does not match energies_ext_eV");
    }
    {
        const auto& t_src = solver_cfg.thermal_tmatrix ? tmat.t_thermal : tmat.t_bare;
        const size_t expected_t =
            static_cast<size_t>(n_energies) * static_cast<size_t>(tmat.n_types) * static_cast<size_t>(tmat.stride_l());
        if (t_src.size() != expected_t) {
            throw std::invalid_argument(
                std::string(caller_name) +
                ": selected t_matrix array size does not match n_energies * n_types * (l_max + 1)");
        }
    }
    if (solver_cfg.method == SolverMethod::EdgeDP ||
        solver_cfg.method == SolverMethod::EdgeDP_DAG ||
        solver_cfg.method == SolverMethod::SingleScattering) {
        throw std::invalid_argument(
            std::string(caller_name) +
            ": EdgeDP, EdgeDP_DAG, and SingleScattering do not support exact adjoint solves");
    }
}

// Precomputes sig2_CDW(r_ae) and d(sig2_CDW)/d(r_ae) for farfield_dw_correlated.
inline void precompute_correlated_dw_pair_data(const ClusterSpec& cluster,
                                               int em_idx,
                                               bool enable,
                                               std::vector<double>& sig2_ae,
                                               std::vector<double>& dsig2_dr_ae) {
    int n_atoms = cluster.n_atoms();
    sig2_ae.assign(n_atoms, 0.0);
    dsig2_dr_ae.assign(n_atoms, 0.0);
    if (!enable || em_idx < 0 || em_idx >= n_atoms) return;

    double ex = cluster.atoms[em_idx].x;
    double ey = cluster.atoms[em_idx].y;
    double ez = cluster.atoms[em_idx].z;

    for (int a = 0; a < n_atoms; ++a) {
        if (a == em_idx) continue;
        double dx = cluster.atoms[a].x - ex;
        double dy = cluster.atoms[a].y - ey;
        double dz = cluster.atoms[a].z - ez;
        double r_ae = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (r_ae <= 1e-12) continue;

        auto sig2_at = [&](double r_val) -> double {
            if (r_val <= 1e-12) return 0.0;
            double w1 = compute_pair_cdw_weight(
                cluster, em_idx, a, r_val, 1.0, cluster.temperature_K, 1.0, true);
            return (w1 > 0.0 && w1 < 1.0) ? (-2.0 * std::log(w1)) : 0.0;
        };

        sig2_ae[a] = sig2_at(r_ae);
        double h_r = std::min(1e-3, 0.1 * r_ae);
        if (h_r > 1e-12) {
            double sp2 = sig2_at(r_ae + 2.0 * h_r);
            double sp1 = sig2_at(r_ae + h_r);
            double sm1 = sig2_at(r_ae - h_r);
            double sm2 = sig2_at(r_ae - 2.0 * h_r);
            dsig2_dr_ae[a] = (-sp2 + 8.0 * sp1 - 8.0 * sm1 + sm2) / (12.0 * h_r);
        }
    }
}

// Evaluates far-field DW factor and optional derivative d(dw)/d(r_ae) where r_ae = R_a - R_em.
inline double eval_farfield_dw_and_deriv(const ClusterSpec& cluster,
                                         const PostConfig& post_cfg,
                                         int a,
                                         int em_idx,
                                         bool eval_dw,
                                         double k_r,
                                         double kx_u,
                                         double ky_u,
                                         double kz_u,
                                         double dx_ae,
                                         double dy_ae,
                                         double dz_ae,
                                         double r_ae,
                                         double u2_a,
                                         uint8_t s_free,
                                         double sig2_val,
                                         double dsig2_dr,
                                         double ddw_drae_out[3]) noexcept {
    ddw_drae_out[0] = 0.0;
    ddw_drae_out[1] = 0.0;
    ddw_drae_out[2] = 0.0;
    if (!eval_dw || r_ae <= 1e-12) return 1.0;

    double inv_r = 1.0 / r_ae;
    double ux_ae = dx_ae * inv_r;
    double uy_ae = dy_ae * inv_r;
    double uz_ae = dz_ae * inv_r;
    double cos_je = kx_u * ux_ae + ky_u * uy_ae + kz_u * uz_ae;

    if (post_cfg.farfield_dw_correlated) {
        double q_eff = k_r * std::sqrt(std::max(0.0, 1.0 - cos_je));
        double dw = compute_pair_cdw_weight(
            cluster, em_idx, a, r_ae, q_eff, cluster.temperature_K, 1.0, true);
        if (cos_je < 1.0 && k_r > 0.0) {
            double kr2 = k_r * k_r;
            double dcos_x = (kx_u - cos_je * ux_ae) * inv_r;
            double dcos_y = (ky_u - cos_je * uy_ae) * inv_r;
            double dcos_z = (kz_u - cos_je * uz_ae) * inv_r;
            double c1 = -0.5 * kr2 * sig2_val;
            double c2 = 0.5 * kr2 * (1.0 - cos_je) * dsig2_dr;
            ddw_drae_out[0] = -dw * (c1 * dcos_x + c2 * ux_ae);
            ddw_drae_out[1] = -dw * (c1 * dcos_y + c2 * uy_ae);
            ddw_drae_out[2] = -dw * (c1 * dcos_z + c2 * uz_ae);
        }
        return dw;
    }

    if (u2_a > 0.0) {
        constexpr double r_sj = 1.0;
        double dw = eval_cskz2j_farfield_dw_value(
            k_r, u2_a, cos_je, kz_u, uz_ae, s_free, r_sj);
        double u1d_sq = (1.0 / 3.0) * u2_a;
        double pref = dw * k_r * k_r * u1d_sq * inv_r;
        double dcos_x = kx_u - cos_je * ux_ae;
        double dcos_y = ky_u - cos_je * uy_ae;
        double dcos_z = kz_u - cos_je * uz_ae;
        double surf_x = 0.0, surf_y = 0.0, surf_z = 0.0;
        if (s_free) {
            double sc = (r_sj - 1.0) * (kz_u - uz_ae);
            surf_x = sc * (-uz_ae * ux_ae);
            surf_y = sc * (-uz_ae * uy_ae);
            surf_z = sc * (1.0 - uz_ae * uz_ae);
        }
        ddw_drae_out[0] = pref * (dcos_x + surf_x);
        ddw_drae_out[1] = pref * (dcos_y + surf_y);
        ddw_drae_out[2] = pref * (dcos_z + surf_z);
        return dw;
    }
    return 1.0;
}

} // namespace

AdjointGradResult compute_adjoint_position_gradients(
    const ClusterSpec& cluster,
    const InitialStateSpec& init_state,
    const TMatrixTable& tmat,
    int energy_idx,
    const DetectorGrid& grid,
    const SolverConfig& solver_cfg,
    const PropagatorConfig& prop_cfg,
    const PostConfig& post_cfg,
    const std::vector<double>& target_intensity,
    const std::vector<double>& weights,
    const DftGridData* dft,
    const std::vector<double>& custom_dL_dI,
    const std::vector<std::array<double, 9>>& domain_rotations,
    bool domain_average_after) {
    auto t0_total = std::chrono::steady_clock::now();

    validate_adjoint_inputs(
        grid, tmat, energy_idx, solver_cfg, target_intensity, weights, custom_dL_dI,
        "compute_adjoint_position_gradients");

    const int n_atoms = cluster.n_atoms();
    const int n_angles = grid.size();

    AdjointGradResult res;
    res.grad_R.assign(static_cast<size_t>(3) * n_atoms, 0.0);
    res.intensity.assign(n_angles, 0.0);
    res.intensity_direct.assign(n_angles, 0.0);
    res.chi.assign(n_angles, 0.0);
    if (n_atoms == 0 || n_angles == 0) {
        res.timings.method_used = "Adjoint";
        res.timings.requested_method = "Adjoint";
        res.timings.device_used = (solver_cfg.device == DeviceMode::GPU) ? "GPU" : "CPU";
        res.timings.precision_used = (solver_cfg.precision == PrecisionMode::FP64) ? "FP64"
                                     : (solver_cfg.precision == PrecisionMode::FP32) ? "FP32"
                                     : (solver_cfg.precision == PrecisionMode::FP16_FP64) ? "FP16_FP64"
                                     : "MixedFP32_FP64";
        return res;
    }

    const double E_ext_eV = tmat.energies_ext_eV[energy_idx];
    const double V0_eV = tmat.effective_v0(energy_idx);
    const c64 k_tilde = tmat.k_tilde[energy_idx];
    const double k_r = k_tilde.real();
    const double imfp_A = (energy_idx < static_cast<int>(tmat.imfp_A.size())) ? tmat.imfp_A[energy_idx] : -1.0;
    const double inv_2imfp = (imfp_A > 0.0 && imfp_A < 1e29)
                                 ? (1.0 / (2.0 * imfp_A))
                                 : std::max(0.0, k_tilde.imag());

    // Build exact RTRPlan (disable SU(2) Taylor clustering for exact position gradients)
    PropagatorConfig adj_prop = prop_cfg;
    adj_prop.enable_su2_taylor_cluster = false;
    adj_prop.mode = PropagatorMode::PairRTR;
    auto plan = build_rtr_plan(cluster, k_tilde, adj_prop, &tmat, energy_idx, &res.timings);

    std::vector<c64> t_diag;
    extract_t_diag_adj(cluster, *plan, tmat, energy_idx, solver_cfg.thermal_tmatrix, t_diag);

    SolverConfig lin_cfg = solver_cfg;
    lin_cfg.formulation = Formulation::Forward;

    // Handle coherent vs single/multi-emitter ensemble
    const bool coherent = !init_state.coherent_terms.empty();
    bool use_cartesian_pol = false;
    if (coherent) {
        for (const auto& t : init_state.coherent_terms) {
            if (!t.include_all_m) { use_cartesian_pol = true; break; }
        }
    }
    const int n_emit = coherent ? 1 : init_state.n_emitters();
    std::vector<double> emit_w(n_emit, 1.0);
    double w_sum = 0.0;
    if (!coherent) {
        for (int ie = 0; ie < n_emit; ++ie) {
            emit_w[ie] = (ie < static_cast<int>(init_state.emitter_weights.size()))
                             ? init_state.emitter_weights[ie] : 1.0;
            w_sum += emit_w[ie];
        }
        if (w_sum > 0.0) {
            for (double& w : emit_w) w /= w_sum;
        }
    } else {
        w_sum = 1.0;
    }

    // Precompute per-angle Snell refraction, barrier transmission & Snell Jacobian
    std::vector<uint8_t> valid;
    std::vector<double> sin_int, cos_int, jac_arr;
    std::vector<c64> t_bar;
    precompute_barrier_and_snell(
        grid, E_ext_eV, V0_eV, tmat.v_mt0_eV, post_cfg, dft,
        true, "compute_adjoint_position_gradients",
        valid, sin_int, cos_int, t_bar, jac_arr);

    // Forward pass: accumulate total intensity across emitters (includes W_cone if cone_sigma_deg > 0)
    PostConfig fwd_pcfg = post_cfg;
    fwd_pcfg.store_detector_amps = true;
    fwd_pcfg.device = solver_cfg.device;

    std::vector<SolverOutput> fwd_sols(n_emit);
    std::vector<PostResult> fwd_posts(n_emit);

    auto t0_solve = std::chrono::steady_clock::now();
    for (int ie = 0; ie < n_emit; ++ie) {
        int em_idx = coherent ? init_state.coherent_terms[0].atom_index
                              : (init_state.emitter_indices.empty() ? cluster.emitter_index
                                                                    : init_state.emitter_indices[ie]);
        fwd_sols[ie] = solve_ms_forward(cluster, init_state, em_idx, tmat, energy_idx,
                                        *plan, lin_cfg, nullptr, nullptr);
        InitialStateSpec single_is = init_state;
        if (!coherent) {
            single_is.emitter_indices = {em_idx};
            single_is.emitter_weights.clear();
        }
        const c64* c_dir = fwd_sols[ie].C_direct.empty() ? nullptr : fwd_sols[ie].C_direct.data();
        fwd_posts[ie] = eval_post_forward(cluster, single_is, plan->atom_lmax, plan->atom_offset,
                                          tmat, energy_idx, fwd_sols[ie].C_total.data(),
                                          fwd_sols[ie].q_rhs, grid, fwd_pcfg, c_dir, dft);
        for (int d = 0; d < n_angles; ++d) {
            res.intensity[d] += emit_w[ie] * fwd_posts[ie].intensity[d];
            res.intensity_direct[d] += emit_w[ie] * fwd_posts[ie].intensity_direct[d];
        }
    }

    const bool apply_dom = domain_average_after && !domain_rotations.empty();
    if (apply_dom) {
        PostResult single_pr;
        single_pr.energy_ext_eV = E_ext_eV;
        single_pr.intensity = res.intensity;
        single_pr.intensity_direct = res.intensity_direct;
        single_pr.chi = res.chi;
        PostResult dom_pr = apply_symmetry_domain_average(grid, single_pr, domain_rotations);
        res.intensity = std::move(dom_pr.intensity);
        res.intensity_direct = std::move(dom_pr.intensity_direct);
    }

    double loss = 0.0;
    std::vector<double> dL_dI_out(n_angles, 0.0);
    for (int d = 0; d < n_angles; ++d) {
        double i0 = res.intensity_direct[d];
        res.chi[d] = (std::isfinite(i0) && i0 > 1e-300 && std::isfinite(res.intensity[d]))
                         ? ((res.intensity[d] - i0) / i0)
                         : 0.0;
        if (target_intensity.empty()) {
            loss += res.intensity[d];
            dL_dI_out[d] = 1.0;
        } else {
            double wd = weights.empty() ? 1.0 : weights[d];
            double diff = res.intensity[d] - target_intensity[d];
            loss += 0.5 * wd * diff * diff;
            dL_dI_out[d] = wd * diff;
        }
    }
    if (!custom_dL_dI.empty()) {
        dL_dI_out = custom_dL_dI;
    }
    res.loss = loss;

    // Pull back dL/dI through P_m^T (if domain averaged) BEFORE W_cone^T (if cone smoothed)
    std::vector<double> dL_dI = dL_dI_out;
    if (apply_dom) {
        dL_dI = apply_symmetry_domain_average_adjoint(grid, domain_rotations, dL_dI);
    }
    if (post_cfg.cone_sigma_deg > 0.0) {
        dL_dI = apply_cone_smoothing_adjoint(grid, post_cfg.cone_sigma_deg, valid, dL_dI);
    }

    AdjDipoleData dip = build_adj_dipole(init_state.l_core);
    const AdjGaxCache& gax_cache = get_adj_gax_cache(plan->max_lmax);
    const int max_n_ch = plan->max_n_ch;

    const std::vector<double> atom_u2 = resolve_atom_u2(cluster, tmat, post_cfg.farfield_dw);
    std::vector<uint8_t> surface_free;
    if (post_cfg.farfield_dw && !post_cfg.farfield_dw_correlated) {
        surface_free = compute_surface_free_atoms_mask(cluster);
    }

    const bool has_edge_weight_grad =
        (adj_prop.use_c2_taper && adj_prop.taper_rc_A > 0.0) ||
        (adj_prop.enable_cdw_edges && adj_prop.cdw_damping_scale > 0.0);

    // Adjoint pass per emitter (single transpose solve A^T Lambda = Q)
    for (int ie = 0; ie < n_emit; ++ie) {
        const auto& sol = fwd_sols[ie];
        const auto& pr = fwd_posts[ie];
        const int q_rhs = sol.q_rhs;
        const int n_dim = plan->n_dim;
        const double ew = emit_w[ie];
        const int em_idx = coherent ? init_state.coherent_terms[0].atom_index
                                    : (init_state.emitter_indices.empty() ? cluster.emitter_index
                                                                          : init_state.emitter_indices[ie]);

        std::vector<double> sig2_ae, dsig2_dr_ae;
        precompute_correlated_dw_pair_data(
            cluster, em_idx, post_cfg.farfield_dw_correlated && !coherent, sig2_ae, dsig2_dr_ae);

        double ex = (em_idx >= 0 && em_idx < n_atoms) ? cluster.atoms[em_idx].x : 0.0;
        double ey = (em_idx >= 0 && em_idx < n_atoms) ? cluster.atoms[em_idx].y : 0.0;
        double ez = (em_idx >= 0 && em_idx < n_atoms) ? cluster.atoms[em_idx].z : 0.0;

        // 1. Build Wirtinger RHS Q [n_dim x q_rhs] and explicit far-field gradient (a)
        std::vector<c64> Q_rhs(static_cast<size_t>(n_dim) * q_rhs, c64(0.0, 0.0));
        std::vector<c64> g_psi(q_rhs);
        std::vector<c64> Y_buf(max_n_ch);

        for (int d = 0; d < n_angles; ++d) {
            if (!valid[d]) continue;
            double wt_d = ew * dL_dI[d] * jac_arr[d];
            if (wt_d == 0.0) continue;

            double th_rad = grid.theta_ext_deg[d] * DEG2RAD;
            double ph_rad = grid.phi_ext_deg[d] * DEG2RAD;
            double st_i = sin_int[d], ct_i = cos_int[d];
            double kx_u = st_i * std::cos(ph_rad);
            double ky_u = st_i * std::sin(ph_rad);
            double kz_u = ct_i;
            double kx = k_r * kx_u;
            double ky = k_r * ky_u;
            double kz = k_r * kz_u;

            eval_dI_dpsi(post_cfg, use_cartesian_pol, dip, th_rad, ph_rad,
                         pr.detector_amps.data() + static_cast<size_t>(d) * q_rhs,
                         q_rhs, g_psi.data());

            math::sph_harm_all(plan->max_lmax, ct_i, std::abs(st_i), ph_rad, Y_buf.data());
            for (int l = 0; l <= plan->max_lmax; ++l) {
                c64 pm = math::pow_minus_i(l + 1);
                for (int k = 0; k < 2 * l + 1; ++k) Y_buf[l * l + k] *= pm;
            }

            c64 tb = t_bar[d];
            for (int a = 0; a < n_atoms; ++a) {
                double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
                double depth = compute_surface_depth(cluster.z_surf, za, post_cfg.z_surf_softplus_tau_A);
                double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp / ct_i) : 1.0;
                double ph_arg = -(kx * xa + ky * ya + kz * za);
                c64 w_no_dw = tb * att * c64(std::cos(ph_arg), std::sin(ph_arg));

                const bool eval_dw = (post_cfg.farfield_dw || post_cfg.farfield_dw_correlated) &&
                                     !coherent && a != em_idx;
                double dx_ae = xa - ex, dy_ae = ya - ey, dz_ae = za - ez;
                double r_ae = eval_dw ? std::sqrt(dx_ae * dx_ae + dy_ae * dy_ae + dz_ae * dz_ae) : 0.0;
                uint8_t s_free = (static_cast<size_t>(a) < surface_free.size()) ? surface_free[a] : 0;
                double ddw_drae[3] = {0.0, 0.0, 0.0};
                double dw = eval_farfield_dw_and_deriv(
                    cluster, post_cfg, a, em_idx, eval_dw, k_r, kx_u, ky_u, kz_u,
                    dx_ae, dy_ae, dz_ae, r_ae, atom_u2[a], s_free,
                    sig2_ae[a], dsig2_dr_ae[a], ddw_drae);

                c64 w_atom = w_no_dw * dw;

                double dz_att = (inv_2imfp > 0.0)
                                    ? (compute_surface_depth_neg_deriv_za(cluster.z_surf, za, post_cfg.z_surf_softplus_tau_A) *
                                       inv_2imfp / ct_i)
                                    : 0.0;
                c64 dw_dx = c64(0.0, -kx) * w_atom + w_no_dw * ddw_drae[0];
                c64 dw_dy = c64(0.0, -ky) * w_atom + w_no_dw * ddw_drae[1];
                c64 dw_dz = c64(dz_att, -kz) * w_atom + w_no_dw * ddw_drae[2];

                int off_a = plan->atom_offset[a];
                int n_ch_a = n_channels(plan->atom_lmax[a]);
                c64 dot_a(0.0, 0.0);
                const c64* Ca = sol.C_total.data() + static_cast<size_t>(off_a) * q_rhs;
                for (int L = 0; L < n_ch_a; ++L) {
                    c64 yL = Y_buf[L];
                    c64 q_scale = wt_d * w_atom * yL;
                    c64* q_row = Q_rhs.data() + static_cast<size_t>(off_a + L) * q_rhs;
                    const c64* c_row = Ca + static_cast<size_t>(L) * q_rhs;
                    c64 inner(0.0, 0.0);
                    for (int nu = 0; nu < q_rhs; ++nu) {
                        q_row[nu] += q_scale * g_psi[nu];
                        inner += g_psi[nu] * c_row[nu];
                    }
                    dot_a += yL * inner;
                }
                res.grad_R[3 * a + 0] += 2.0 * wt_d * (dw_dx * dot_a).real();
                res.grad_R[3 * a + 1] += 2.0 * wt_d * (dw_dy * dot_a).real();
                res.grad_R[3 * a + 2] += 2.0 * wt_d * (dw_dz * dot_a).real();
                if (eval_dw && em_idx >= 0 && em_idx < n_atoms) {
                    res.grad_R[3 * em_idx + 0] -= 2.0 * wt_d * ((w_no_dw * ddw_drae[0]) * dot_a).real();
                    res.grad_R[3 * em_idx + 1] -= 2.0 * wt_d * ((w_no_dw * ddw_drae[1]) * dot_a).real();
                    res.grad_R[3 * em_idx + 2] -= 2.0 * wt_d * ((w_no_dw * ddw_drae[2]) * dot_a).real();
                }
            }
        }

        // 2. Single exact algebraic-transpose solve A^T Lambda = Q via solve_ms_reciprocity
        SolverConfig adj_cfg = lin_cfg;
        adj_cfg.formulation = Formulation::Reciprocity;
        SolverOutput adj_sol = solve_ms_reciprocity(cluster, tmat, energy_idx, *plan,
                                                    adj_cfg, Q_rhs.data(), q_rhs,
                                                    nullptr, nullptr);

        // Precompute u_a = T_a * Lambda_a
        std::vector<c64> U_mat(static_cast<size_t>(n_dim) * q_rhs);
        for (int i = 0; i < n_dim; ++i) {
            c64 ti = t_diag[i];
            const c64* src = adj_sol.C_total.data() + static_cast<size_t>(i) * q_rhs;
            c64* dst = U_mat.data() + static_cast<size_t>(i) * q_rhs;
            for (int nu = 0; nu < q_rhs; ++nu) dst[nu] = ti * src[nu];
        }

        // 3. Term (b): Multiple-scattering edge derivative via 4th-order Cartesian central FD
        //    Includes edge taper & CDW weights w_edge(r_shifted) when active.
        constexpr double h = 5e-4; // Angstrom (O(h^4) ~ 6e-14 truncation error)
        constexpr double inv_12h = 1.0 / (12.0 * h);

        auto eval_atom_edges = [&](int a, std::vector<double>& tg, PairBilinWorkspace& ws) {
            int la_max = plan->atom_lmax[a];
            int off_a = plan->atom_offset[a];
            double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
            const c64* u_a = U_mat.data() + static_cast<size_t>(off_a) * q_rhs;

            for (int e = plan->row_ptr[a]; e < plan->row_ptr[a + 1]; ++e) {
                double w_edge_0 = static_cast<double>(plan->taper_weights[e]);
                if (w_edge_0 == 0.0 && !has_edge_weight_grad) continue;
                int b = plan->col_idx[e];
                int lb_max = plan->atom_lmax[b];
                int off_b = plan->atom_offset[b];
                int l_eff = plan->edge_l_eff[e];
                double dx = xa - cluster.atoms[b].x;
                double dy = ya - cluster.atoms[b].y;
                double dz = za - cluster.atoms[b].z;
                const c64* c_b = sol.C_total.data() + static_cast<size_t>(off_b) * q_rhs;

                for (int axis = 0; axis < 3; ++axis) {
                    double ox = (axis == 0) ? 1.0 : 0.0;
                    double oy = (axis == 1) ? 1.0 : 0.0;
                    double oz = (axis == 2) ? 1.0 : 0.0;

                    double dxp2 = dx + 2.0 * h * ox, dyp2 = dy + 2.0 * h * oy, dzp2 = dz + 2.0 * h * oz;
                    double dxp1 = dx + h * ox,       dyp1 = dy + h * oy,       dzp1 = dz + h * oz;
                    double dxm1 = dx - h * ox,       dym1 = dy - h * oy,       dzm1 = dz - h * oz;
                    double dxm2 = dx - 2.0 * h * ox, dym2 = dy - 2.0 * h * oy, dzm2 = dz - 2.0 * h * oz;

                    c64 fp2 = eval_pair_bilinear(plan->max_lmax, la_max, lb_max, l_eff, q_rhs, k_tilde,
                                                 dxp2, dyp2, dzp2, gax_cache, u_a, c_b, ws);
                    c64 fp1 = eval_pair_bilinear(plan->max_lmax, la_max, lb_max, l_eff, q_rhs, k_tilde,
                                                 dxp1, dyp1, dzp1, gax_cache, u_a, c_b, ws);
                    c64 fm1 = eval_pair_bilinear(plan->max_lmax, la_max, lb_max, l_eff, q_rhs, k_tilde,
                                                 dxm1, dym1, dzm1, gax_cache, u_a, c_b, ws);
                    c64 fm2 = eval_pair_bilinear(plan->max_lmax, la_max, lb_max, l_eff, q_rhs, k_tilde,
                                                 dxm2, dym2, dzm2, gax_cache, u_a, c_b, ws);

                    c64 df;
                    if (has_edge_weight_grad) {
                        double wp2 = eval_edge_weight(cluster, adj_prop, a, b, dxp2, dyp2, dzp2, k_r);
                        double wp1 = eval_edge_weight(cluster, adj_prop, a, b, dxp1, dyp1, dzp1, k_r);
                        double wm1 = eval_edge_weight(cluster, adj_prop, a, b, dxm1, dym1, dzm1, k_r);
                        double wm2 = eval_edge_weight(cluster, adj_prop, a, b, dxm2, dym2, dzm2, k_r);
                        df = (-wp2 * fp2 + 8.0 * wp1 * fp1 - 8.0 * wm1 * fm1 + wm2 * fm2) * inv_12h;
                    } else {
                        df = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) * (inv_12h * w_edge_0);
                    }
                    double g_val = 2.0 * df.real();
                    tg[3 * a + axis] += g_val;
                    tg[3 * b + axis] -= g_val;
                }
            }
        };

#ifdef _OPENMP
        const int n_threads = std::max(1, std::max(effective_num_threads(), omp_get_max_threads()));
        std::vector<std::vector<double>> thr_grad(n_threads, std::vector<double>(static_cast<size_t>(3) * n_atoms, 0.0));
        std::vector<PairBilinWorkspace> thr_ws(n_threads);
        parallel_for(0, n_atoms, [&](int a) {
            int tid = omp_get_thread_num();
            if (tid >= n_threads) tid = 0;
            eval_atom_edges(a, thr_grad[tid], thr_ws[tid]);
        }, 1);
        for (int t = 0; t < n_threads; ++t) {
            for (int k = 0; k < 3 * n_atoms; ++k) res.grad_R[k] += thr_grad[t][k];
        }
#else
        PairBilinWorkspace ws;
        for (int a = 0; a < n_atoms; ++a) {
            eval_atom_edges(a, res.grad_R, ws);
        }
#endif
    }

    res.timings.solve_ms = elapsed_ms(t0_solve);
    res.timings.total_ms = elapsed_ms(t0_total);
    res.timings.method_used = "Adjoint";
    res.timings.requested_method = "Adjoint";
    if (!fwd_sols.empty()) {
        res.timings.device_used = fwd_sols.front().timings.device_used;
        res.timings.precision_used = fwd_sols.front().timings.precision_used;
        res.timings.fallback_reason = fwd_sols.front().timings.fallback_reason;
    }
    res.timings.formulation_used = "Forward+Reciprocity";
    res.timings.propagator_used = "PairRTR";
    res.timings.host_rss_mib = current_host_rss_mib();
    return res;
}

AdjointParamGradResult compute_parameter_gradients(
    const ClusterSpec& cluster,
    const InitialStateSpec& init_state,
    const TMatrixTable& tmat,
    int energy_idx,
    const DetectorGrid& grid,
    const SolverConfig& solver_cfg,
    const PropagatorConfig& prop_cfg,
    const PostConfig& post_cfg,
    const std::vector<double>& target_intensity,
    const std::vector<double>& weights,
    const DftGridData* dft,
    const std::vector<double>& custom_dL_dI) {
    auto t0_total = std::chrono::steady_clock::now();

    validate_adjoint_inputs(
        grid, tmat, energy_idx, solver_cfg, target_intensity, weights, custom_dL_dI,
        "compute_parameter_gradients");

    const int n_atoms = cluster.n_atoms();
    const int n_angles = grid.size();

    AdjointParamGradResult res;
    res.intensity.assign(n_angles, 0.0);
    res.intensity_direct.assign(n_angles, 0.0);
    if (n_atoms == 0 || n_angles == 0) {
        res.timings.method_used = "AdjointParam";
        res.timings.requested_method = "AdjointParam";
        res.timings.device_used = (solver_cfg.device == DeviceMode::GPU) ? "GPU" : "CPU";
        res.timings.precision_used = (solver_cfg.precision == PrecisionMode::FP64) ? "FP64"
                                     : (solver_cfg.precision == PrecisionMode::FP32) ? "FP32"
                                     : (solver_cfg.precision == PrecisionMode::FP16_FP64) ? "FP16_FP64"
                                     : "MixedFP32_FP64";
        return res;
    }

    const double E_ext_eV = tmat.energies_ext_eV[energy_idx];
    const double V0_eV = tmat.effective_v0(energy_idx);
    const c64 k_tilde = tmat.k_tilde[energy_idx];
    const double k_r = k_tilde.real();
    const double imfp_A = (energy_idx < static_cast<int>(tmat.imfp_A.size())) ? tmat.imfp_A[energy_idx] : -1.0;
    const double inv_2imfp = (imfp_A > 0.0 && imfp_A < 1e29)
                                 ? (1.0 / (2.0 * imfp_A))
                                 : std::max(0.0, k_tilde.imag());
    const double lambda_eff = (imfp_A > 0.0 && imfp_A < 1e29)
                                  ? imfp_A
                                  : ((k_tilde.imag() > 0.0) ? (1.0 / (2.0 * k_tilde.imag())) : -1.0);
    const double E_eff = E_ext_eV + V0_eV - tmat.v_mt0_eV;
    const double dkr_dV0 = (E_eff > 0.1 && k_r > 1e-12) ? (1.0 / (2.0 * HBAR2_2ME * k_r)) : 0.0;
    const double dki_dimfp = (lambda_eff > 0.0 && lambda_eff < 1e29)
                                 ? (-1.0 / (2.0 * lambda_eff * lambda_eff))
                                 : 0.0;

    PropagatorConfig adj_prop = prop_cfg;
    adj_prop.enable_su2_taylor_cluster = false;
    adj_prop.mode = PropagatorMode::PairRTR;
    auto plan = build_rtr_plan(cluster, k_tilde, adj_prop, &tmat, energy_idx, &res.timings);

    std::vector<c64> t_diag;
    extract_t_diag_adj(cluster, *plan, tmat, energy_idx, solver_cfg.thermal_tmatrix, t_diag);

    SolverConfig lin_cfg = solver_cfg;
    lin_cfg.formulation = Formulation::Forward;

    const bool coherent = !init_state.coherent_terms.empty();
    bool use_cartesian_pol = false;
    if (coherent) {
        for (const auto& t : init_state.coherent_terms) {
            if (!t.include_all_m) { use_cartesian_pol = true; break; }
        }
    }
    const int n_emit = coherent ? 1 : init_state.n_emitters();
    std::vector<double> emit_w(n_emit, 1.0);
    double w_sum = 0.0;
    if (!coherent) {
        for (int ie = 0; ie < n_emit; ++ie) {
            emit_w[ie] = (ie < static_cast<int>(init_state.emitter_weights.size()))
                             ? init_state.emitter_weights[ie] : 1.0;
            w_sum += emit_w[ie];
        }
        if (w_sum > 0.0) {
            for (double& w : emit_w) w /= w_sum;
        }
    } else {
        w_sum = 1.0;
    }

    std::vector<uint8_t> valid;
    std::vector<double> sin_int, cos_int, jac_arr;
    std::vector<c64> t_bar;
    precompute_barrier_and_snell(
        grid, E_ext_eV, V0_eV, tmat.v_mt0_eV, post_cfg, dft,
        true, "compute_parameter_gradients",
        valid, sin_int, cos_int, t_bar, jac_arr);

    // Precompute shifted barrier & Snell tables for 4th-order dI_fixed_C / dV0
    const double h_v0 = std::min(1e-3, 0.05 * std::max(0.1, E_eff));
    const double v0_offsets[4] = {2.0 * h_v0, h_v0, -h_v0, -2.0 * h_v0};
    std::vector<uint8_t> valid_v0[4];
    std::vector<double> sin_int_v0[4], cos_int_v0[4], jac_v0[4];
    std::vector<c64> t_bar_v0[4];
    double kr_v0[4];
    for (int s = 0; s < 4; ++s) {
        double V0_s = V0_eV + v0_offsets[s];
        kr_v0[s] = (E_eff > 0.1 && k_r > 1e-12)
                       ? std::sqrt(std::max(1e-12, k_r * k_r + v0_offsets[s] / HBAR2_2ME))
                       : k_r;
        precompute_barrier_and_snell(
            grid, E_ext_eV, V0_s, tmat.v_mt0_eV, post_cfg, dft,
            false, "compute_parameter_gradients",
            valid_v0[s], sin_int_v0[s], cos_int_v0[s], t_bar_v0[s], jac_v0[s]);
    }

    PostConfig fwd_pcfg = post_cfg;
    fwd_pcfg.store_detector_amps = true;
    fwd_pcfg.device = solver_cfg.device;

    std::vector<SolverOutput> fwd_sols(n_emit);
    std::vector<PostResult> fwd_posts(n_emit);

    auto t0_solve = std::chrono::steady_clock::now();
    for (int ie = 0; ie < n_emit; ++ie) {
        int em_idx = coherent ? init_state.coherent_terms[0].atom_index
                              : (init_state.emitter_indices.empty() ? cluster.emitter_index
                                                                    : init_state.emitter_indices[ie]);
        fwd_sols[ie] = solve_ms_forward(cluster, init_state, em_idx, tmat, energy_idx,
                                        *plan, lin_cfg, nullptr, nullptr);
        InitialStateSpec single_is = init_state;
        if (!coherent) {
            single_is.emitter_indices = {em_idx};
            single_is.emitter_weights.clear();
        }
        const c64* c_dir = fwd_sols[ie].C_direct.empty() ? nullptr : fwd_sols[ie].C_direct.data();
        fwd_posts[ie] = eval_post_forward(cluster, single_is, plan->atom_lmax, plan->atom_offset,
                                          tmat, energy_idx, fwd_sols[ie].C_total.data(),
                                          fwd_sols[ie].q_rhs, grid, fwd_pcfg, c_dir, dft);
        for (int d = 0; d < n_angles; ++d) {
            res.intensity[d] += emit_w[ie] * fwd_posts[ie].intensity[d];
            res.intensity_direct[d] += emit_w[ie] * fwd_posts[ie].intensity_direct[d];
        }
    }

    double loss = 0.0;
    std::vector<double> dL_dI_out(n_angles, 0.0);
    for (int d = 0; d < n_angles; ++d) {
        if (target_intensity.empty()) {
            loss += res.intensity[d];
            dL_dI_out[d] = 1.0;
        } else {
            double wd = weights.empty() ? 1.0 : weights[d];
            double diff = res.intensity[d] - target_intensity[d];
            loss += 0.5 * wd * diff * diff;
            dL_dI_out[d] = wd * diff;
        }
    }
    if (!custom_dL_dI.empty()) {
        dL_dI_out = custom_dL_dI;
    }
    res.loss = loss;

    // Exact S0^2 gradient: I(S0^2) = S0^2 * I_calc at S0^2 = 1.0 => dL/d(S0^2) = sum_d (dL/dI_d) * I_d
    double grad_s02 = 0.0;
    for (int d = 0; d < n_angles; ++d) {
        grad_s02 += dL_dI_out[d] * res.intensity[d];
    }
    res.grad_s02 = grad_s02;

    std::vector<double> dL_dI = dL_dI_out;
    if (post_cfg.cone_sigma_deg > 0.0) {
        dL_dI = apply_cone_smoothing_adjoint(grid, post_cfg.cone_sigma_deg, valid, dL_dI);
    }

    AdjDipoleData dip = build_adj_dipole(init_state.l_core);
    const AdjGaxCache& gax_cache = get_adj_gax_cache(plan->max_lmax);
    const int max_n_ch = plan->max_n_ch;

    const std::vector<double> atom_u2 = resolve_atom_u2(cluster, tmat, post_cfg.farfield_dw);
    std::vector<uint8_t> surface_free;
    if (post_cfg.farfield_dw && !post_cfg.farfield_dw_correlated) {
        surface_free = compute_surface_free_atoms_mask(cluster);
    }

    // Precompute d(t_thermal)/d(u2) diagonal across [n_dim] via Brouder (1988) Bessel derivative
    const bool has_t_u2 = solver_cfg.thermal_tmatrix &&
                          !tmat.t_bare.empty() &&
                          tmat.t_bare.size() == static_cast<size_t>(tmat.n_energies()) * tmat.n_types * tmat.stride_l();
    std::vector<c64> dt_du2_diag;
    if (has_t_u2) {
        dt_du2_diag.assign(plan->n_dim, c64(0.0, 0.0));
        const int l_tab = tmat.l_max;
        const int stride_l = tmat.stride_l();
        const int lp_max = 2 * l_tab;
        const size_t e_base = static_cast<size_t>(energy_idx) * static_cast<size_t>(tmat.n_types) * stride_l;
        std::vector<double> g_bess(static_cast<size_t>(lp_max + 2), 0.0);
        std::vector<double> dg_dalpha(static_cast<size_t>(lp_max + 1), 0.0);

        // Cache per-type dt/du2
        std::vector<c64> dt_per_type(static_cast<size_t>(tmat.n_types) * stride_l, c64(0.0, 0.0));
        const double factor_kr2 = (1.0 / 3.0) * k_r * k_r;
        for (int it = 0; it < tmat.n_types; ++it) {
            double u2_t = (it < static_cast<int>(tmat.u2_3d_A2.size())) ? std::max(0.0, tmat.u2_3d_A2[it]) : 0.0;
            double alpha_t = factor_kr2 * u2_t;
            math::mod_sph_bessel_scaled_array(lp_max + 1, alpha_t, g_bess.data());
            dg_dalpha[0] = g_bess[1] - g_bess[0];
            for (int lp = 1; lp <= lp_max; ++lp) {
                dg_dalpha[lp] = (static_cast<double>(lp) * g_bess[lp - 1] +
                                 static_cast<double>(lp + 1) * g_bess[lp + 1]) /
                                    static_cast<double>(2 * lp + 1) -
                                g_bess[lp];
            }
            const c64* t_bare_row = tmat.t_bare.data() + e_base + static_cast<size_t>(it) * stride_l;
            c64* dst_row = dt_per_type.data() + static_cast<size_t>(it) * stride_l;
            for (int l = 0; l <= l_tab; ++l) {
                c64 dt_dalpha(0.0, 0.0);
                for (int lpp = 0; lpp <= l_tab; ++lpp) {
                    c64 tlpp = t_bare_row[lpp] * static_cast<double>(2 * lpp + 1);
                    int lp_min = std::abs(l - lpp);
                    int lp_hi = std::min(l + lpp, lp_max);
                    double w_der = 0.0;
                    for (int lp = lp_min; lp <= lp_hi; lp += 2) {
                        double w3j = math::wigner_3j_000(l, lp, lpp);
                        if (w3j != 0.0) {
                            w_der += static_cast<double>(2 * lp + 1) * dg_dalpha[lp] * (w3j * w3j);
                        }
                    }
                    dt_dalpha += tlpp * w_der;
                }
                dst_row[l] = dt_dalpha * factor_kr2;
            }
        }

        for (int a = 0; a < n_atoms; ++a) {
            int itype = (a < static_cast<int>(tmat.atom_to_type.size())) ? tmat.atom_to_type[a] : 0;
            itype = std::clamp(itype, 0, tmat.n_types - 1);
            const c64* src_row = dt_per_type.data() + static_cast<size_t>(itype) * stride_l;
            int off_a = plan->atom_offset[a];
            for (int l = 0; l <= plan->atom_lmax[a]; ++l) {
                c64 val = (l <= l_tab) ? src_row[l] : c64(0.0, 0.0);
                for (int k = 0; k < 2 * l + 1; ++k) dt_du2_diag[off_a + l * l + k] = val;
            }
        }
    }

    for (int ie = 0; ie < n_emit; ++ie) {
        const auto& sol = fwd_sols[ie];
        const auto& pr = fwd_posts[ie];
        const int q_rhs = sol.q_rhs;
        const int n_dim = plan->n_dim;
        const double ew = emit_w[ie];
        const int em_idx = coherent ? init_state.coherent_terms[0].atom_index
                                    : (init_state.emitter_indices.empty() ? cluster.emitter_index
                                                                          : init_state.emitter_indices[ie]);

        std::vector<double> sig2_ae, dsig2_dr_ae;
        precompute_correlated_dw_pair_data(
            cluster, em_idx, post_cfg.farfield_dw_correlated && !coherent, sig2_ae, dsig2_dr_ae);

        double ex = (em_idx >= 0 && em_idx < n_atoms) ? cluster.atoms[em_idx].x : 0.0;
        double ey = (em_idx >= 0 && em_idx < n_atoms) ? cluster.atoms[em_idx].y : 0.0;
        double ez = (em_idx >= 0 && em_idx < n_atoms) ? cluster.atoms[em_idx].z : 0.0;

        // 1. Build Wirtinger RHS Q and explicit far-field derivatives for IMFP and farfield_dw(u2)
        std::vector<c64> Q_rhs(static_cast<size_t>(n_dim) * q_rhs, c64(0.0, 0.0));
        std::vector<c64> g_psi(q_rhs);
        std::vector<c64> Y_buf(max_n_ch);

        for (int d = 0; d < n_angles; ++d) {
            if (!valid[d]) continue;
            double wt_d = ew * dL_dI[d] * jac_arr[d];
            if (wt_d == 0.0) continue;

            double th_rad = grid.theta_ext_deg[d] * DEG2RAD;
            double ph_rad = grid.phi_ext_deg[d] * DEG2RAD;
            double st_i = sin_int[d], ct_i = cos_int[d];
            double kx_u = st_i * std::cos(ph_rad);
            double ky_u = st_i * std::sin(ph_rad);
            double kz_u = ct_i;
            double kx = k_r * kx_u;
            double ky = k_r * ky_u;
            double kz = k_r * kz_u;

            eval_dI_dpsi(post_cfg, use_cartesian_pol, dip, th_rad, ph_rad,
                         pr.detector_amps.data() + static_cast<size_t>(d) * q_rhs,
                         q_rhs, g_psi.data());

            math::sph_harm_all(plan->max_lmax, ct_i, std::abs(st_i), ph_rad, Y_buf.data());
            for (int l = 0; l <= plan->max_lmax; ++l) {
                c64 pm = math::pow_minus_i(l + 1);
                for (int k = 0; k < 2 * l + 1; ++k) Y_buf[l * l + k] *= pm;
            }

            c64 tb = t_bar[d];
            for (int a = 0; a < n_atoms; ++a) {
                double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
                double depth = compute_surface_depth(cluster.z_surf, za, post_cfg.z_surf_softplus_tau_A);
                double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp / ct_i) : 1.0;
                double ph_arg = -(kx * xa + ky * ya + kz * za);
                c64 w_no_dw = tb * att * c64(std::cos(ph_arg), std::sin(ph_arg));

                const bool eval_dw = (post_cfg.farfield_dw || post_cfg.farfield_dw_correlated) &&
                                     !coherent && a != em_idx;
                double dx_ae = xa - ex, dy_ae = ya - ey, dz_ae = za - ez;
                double r_ae = eval_dw ? std::sqrt(dx_ae * dx_ae + dy_ae * dy_ae + dz_ae * dz_ae) : 0.0;
                uint8_t s_free = (static_cast<size_t>(a) < surface_free.size()) ? surface_free[a] : 0;
                double ddw_drae_unused[3];
                double dw = eval_farfield_dw_and_deriv(
                    cluster, post_cfg, a, em_idx, eval_dw, k_r, kx_u, ky_u, kz_u,
                    dx_ae, dy_ae, dz_ae, r_ae, atom_u2[a], s_free,
                    sig2_ae[a], dsig2_dr_ae[a], ddw_drae_unused);

                c64 w_atom = w_no_dw * dw;

                int off_a = plan->atom_offset[a];
                int n_ch_a = n_channels(plan->atom_lmax[a]);
                c64 dot_a(0.0, 0.0);
                const c64* Ca = sol.C_total.data() + static_cast<size_t>(off_a) * q_rhs;
                for (int L = 0; L < n_ch_a; ++L) {
                    c64 yL = Y_buf[L];
                    c64 q_scale = wt_d * w_atom * yL;
                    c64* q_row = Q_rhs.data() + static_cast<size_t>(off_a + L) * q_rhs;
                    const c64* c_row = Ca + static_cast<size_t>(L) * q_rhs;
                    c64 inner(0.0, 0.0);
                    for (int nu = 0; nu < q_rhs; ++nu) {
                        q_row[nu] += q_scale * g_psi[nu];
                        inner += g_psi[nu] * c_row[nu];
                    }
                    dot_a += yL * inner;
                }

                // Explicit IMFP derivative of far-field attenuation exp(-depth / (2 * imfp * cos_int))
                if (lambda_eff > 0.0 && lambda_eff < 1e29 && depth > 0.0) {
                    double d_att_dlam = (-depth / ct_i) * dki_dimfp;
                    res.grad_imfp += 2.0 * wt_d * ((w_atom * d_att_dlam) * dot_a).real();
                }

                // Explicit farfield_dw derivative w.r.t. global <u^2>_3D
                if (post_cfg.farfield_dw && !post_cfg.farfield_dw_correlated &&
                    !coherent && a != em_idx && r_ae > 1e-12) {
                    double inv_r = 1.0 / r_ae;
                    double cos_je = (kx_u * dx_ae + ky_u * dy_ae + kz_u * dz_ae) * inv_r;
                    double ddw_du2 = -dw * (1.0 / 3.0) * k_r * k_r * std::max(0.0, 1.0 - cos_je);
                    res.grad_u2 += 2.0 * wt_d * ((w_no_dw * ddw_du2) * dot_a).real();
                }
            }
        }

        // 2. Explicit far-field V0 derivative at fixed C_total (includes barrier + Snell + k_r + DW + Jacobian)
        std::vector<double> dI_dV0_fixed(n_angles, 0.0);
        parallel_for(0, n_angles, [&](int d) {
            if (!valid[d] || dL_dI[d] == 0.0) return;
            double th_rad = grid.theta_ext_deg[d] * DEG2RAD;
            double ph_rad = grid.phi_ext_deg[d] * DEG2RAD;

            auto eval_I_at_shift = [&](int s) -> double {
                double st_s = sin_int_v0[s][d], ct_s = cos_int_v0[s][d];
                double kxs_u = st_s * std::cos(ph_rad);
                double kys_u = st_s * std::sin(ph_rad);
                double kzs_u = ct_s;
                double krs = kr_v0[s];
                double kxs = krs * kxs_u, kys = krs * kys_u, kzs = krs * kzs_u;

                std::vector<c64> Ys(max_n_ch);
                math::sph_harm_all(plan->max_lmax, ct_s, std::abs(st_s), ph_rad, Ys.data());
                for (int l = 0; l <= plan->max_lmax; ++l) {
                    c64 pm = math::pow_minus_i(l + 1);
                    for (int k = 0; k < 2 * l + 1; ++k) Ys[l * l + k] *= pm;
                }

                std::vector<c64> psi_s(q_rhs, c64(0.0, 0.0));
                c64 tbs = t_bar_v0[s][d];
                for (int a = 0; a < n_atoms; ++a) {
                    double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
                    double depth = compute_surface_depth(cluster.z_surf, za, post_cfg.z_surf_softplus_tau_A);
                    double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp / ct_s) : 1.0;
                    double ph_arg = -(kxs * xa + kys * ya + kzs * za);
                    c64 w_no_dw = tbs * att * c64(std::cos(ph_arg), std::sin(ph_arg));

                    const bool eval_dw = (post_cfg.farfield_dw || post_cfg.farfield_dw_correlated) &&
                                         !coherent && a != em_idx;
                    double dx_ae = xa - ex, dy_ae = ya - ey, dz_ae = za - ez;
                    double r_ae = eval_dw ? std::sqrt(dx_ae * dx_ae + dy_ae * dy_ae + dz_ae * dz_ae) : 0.0;
                    uint8_t s_free = (static_cast<size_t>(a) < surface_free.size()) ? surface_free[a] : 0;
                    double ddw_unused[3];
                    double dw = eval_farfield_dw_and_deriv(
                        cluster, post_cfg, a, em_idx, eval_dw, krs, kxs_u, kys_u, kzs_u,
                        dx_ae, dy_ae, dz_ae, r_ae, atom_u2[a], s_free,
                        sig2_ae[a], dsig2_dr_ae[a], ddw_unused);
                    c64 w_atom = w_no_dw * dw;

                    int off_a = plan->atom_offset[a];
                    int n_ch_a = n_channels(plan->atom_lmax[a]);
                    const c64* Ca = sol.C_total.data() + static_cast<size_t>(off_a) * q_rhs;
                    for (int L = 0; L < n_ch_a; ++L) {
                        c64 wy = w_atom * Ys[L];
                        const c64* c_row = Ca + static_cast<size_t>(L) * q_rhs;
                        for (int nu = 0; nu < q_rhs; ++nu) {
                            psi_s[nu] += wy * c_row[nu];
                        }
                    }
                }
                return jac_v0[s][d] * eval_I_from_psi(post_cfg, use_cartesian_pol, dip, th_rad, ph_rad, psi_s.data());
            };

            if (valid_v0[0][d] && valid_v0[1][d] && valid_v0[2][d] && valid_v0[3][d]) {
                double ip2 = eval_I_at_shift(0);
                double ip1 = eval_I_at_shift(1);
                double im1 = eval_I_at_shift(2);
                double im2 = eval_I_at_shift(3);
                dI_dV0_fixed[d] = (-ip2 + 8.0 * ip1 - 8.0 * im1 + im2) / (12.0 * h_v0);
            } else if (valid_v0[1][d] && valid_v0[2][d]) {
                double ip1 = eval_I_at_shift(1);
                double im1 = eval_I_at_shift(2);
                dI_dV0_fixed[d] = (ip1 - im1) / (2.0 * h_v0);
            }
        }, 8);

        for (int d = 0; d < n_angles; ++d) {
            res.grad_V0 += ew * dL_dI[d] * dI_dV0_fixed[d];
        }

        // 3. Single exact algebraic-transpose solve A^T Lambda = Q via solve_ms_reciprocity
        SolverConfig adj_cfg = lin_cfg;
        adj_cfg.formulation = Formulation::Reciprocity;
        SolverOutput adj_sol = solve_ms_reciprocity(cluster, tmat, energy_idx, *plan,
                                                    adj_cfg, Q_rhs.data(), q_rhs,
                                                    nullptr, nullptr);

        // 4. Thermal T-matrix <u^2>_3D contribution: 2 Re( Lambda^T (dT/du2) (G^0 C) )
        if (has_t_u2) {
            std::vector<c64> G0_C(static_cast<size_t>(n_dim) * q_rhs, c64(0.0, 0.0));
            apply_g0_cpu_f64(*plan, sol.C_total.data(), G0_C.data(), q_rhs, false, false);
            c64 acc_u2(0.0, 0.0);
            for (int i = 0; i < n_dim; ++i) {
                c64 dt = dt_du2_diag[i];
                if (dt == c64(0.0, 0.0)) continue;
                const c64* lam_row = adj_sol.C_total.data() + static_cast<size_t>(i) * q_rhs;
                const c64* g0c_row = G0_C.data() + static_cast<size_t>(i) * q_rhs;
                for (int nu = 0; nu < q_rhs; ++nu) {
                    acc_u2 += lam_row[nu] * dt * g0c_row[nu];
                }
            }
            res.grad_u2 += 2.0 * acc_u2.real();
        }

        // 5. Multiple-scattering G^0(k_tilde) + edge CDW derivatives for grad_V0 and grad_imfp
        if (dkr_dV0 != 0.0 || dki_dimfp != 0.0) {
            std::vector<c64> U_mat(static_cast<size_t>(n_dim) * q_rhs);
            for (int i = 0; i < n_dim; ++i) {
                c64 ti = t_diag[i];
                const c64* src = adj_sol.C_total.data() + static_cast<size_t>(i) * q_rhs;
                c64* dst = U_mat.data() + static_cast<size_t>(i) * q_rhs;
                for (int nu = 0; nu < q_rhs; ++nu) dst[nu] = ti * src[nu];
            }

            constexpr double hk = 1e-4;
            constexpr double inv_12hk = 1.0 / (12.0 * hk);
            const bool cdw_on = adj_prop.enable_cdw_edges && adj_prop.cdw_damping_scale > 0.0;
            const double T_cdw = (adj_prop.cdw_temperature_K >= 0.0) ? adj_prop.cdw_temperature_K : cluster.temperature_K;

            auto eval_atom_k_edges = [&](int a, double& g_v0_acc, double& g_imfp_acc, PairBilinWorkspace& ws) {
                int la_max = plan->atom_lmax[a];
                int off_a = plan->atom_offset[a];
                double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
                const c64* u_a = U_mat.data() + static_cast<size_t>(off_a) * q_rhs;

                for (int e = plan->row_ptr[a]; e < plan->row_ptr[a + 1]; ++e) {
                    double w_edge = static_cast<double>(plan->taper_weights[e]);
                    if (w_edge == 0.0) continue;
                    int b = plan->col_idx[e];
                    int lb_max = plan->atom_lmax[b];
                    int off_b = plan->atom_offset[b];
                    int l_eff = plan->edge_l_eff[e];
                    double dx = xa - cluster.atoms[b].x;
                    double dy = ya - cluster.atoms[b].y;
                    double dz = za - cluster.atoms[b].z;
                    const c64* c_b = sol.C_total.data() + static_cast<size_t>(off_b) * q_rhs;

                    c64 fp2 = eval_pair_bilinear(plan->max_lmax, la_max, lb_max, l_eff, q_rhs,
                                                 k_tilde + c64(2.0 * hk, 0.0), dx, dy, dz, gax_cache, u_a, c_b, ws);
                    c64 fp1 = eval_pair_bilinear(plan->max_lmax, la_max, lb_max, l_eff, q_rhs,
                                                 k_tilde + c64(hk, 0.0), dx, dy, dz, gax_cache, u_a, c_b, ws);
                    c64 fm1 = eval_pair_bilinear(plan->max_lmax, la_max, lb_max, l_eff, q_rhs,
                                                 k_tilde - c64(hk, 0.0), dx, dy, dz, gax_cache, u_a, c_b, ws);
                    c64 fm2 = eval_pair_bilinear(plan->max_lmax, la_max, lb_max, l_eff, q_rhs,
                                                 k_tilde - c64(2.0 * hk, 0.0), dx, dy, dz, gax_cache, u_a, c_b, ws);
                    c64 df_dkr = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) * inv_12hk;

                    double dw_edge_dkr = 0.0;
                    c64 f0(0.0, 0.0);
                    if (cdw_on && k_r > 1e-12 && dkr_dV0 != 0.0) {
                        double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                        double w_cdw = compute_pair_cdw_weight(
                            cluster, a, b, r, k_r, T_cdw, adj_prop.cdw_damping_scale, adj_prop.cdw_include_zpm);
                        if (w_cdw > 0.0 && w_cdw < 1.0) {
                            f0 = eval_pair_bilinear(plan->max_lmax, la_max, lb_max, l_eff, q_rhs,
                                                    k_tilde, dx, dy, dz, gax_cache, u_a, c_b, ws);
                            dw_edge_dkr = w_edge * (2.0 * std::log(w_cdw) / k_r);
                        }
                    }

                    if (dkr_dV0 != 0.0) {
                        c64 d_v0 = dkr_dV0 * (w_edge * df_dkr + dw_edge_dkr * f0);
                        g_v0_acc += 2.0 * d_v0.real();
                    }
                    if (dki_dimfp != 0.0) {
                        // Cauchy-Riemann: dG^0/dk_i = i * dG^0/dk_r
                        c64 df_dki(-df_dkr.imag(), df_dkr.real());
                        c64 d_imfp = dki_dimfp * w_edge * df_dki;
                        g_imfp_acc += 2.0 * d_imfp.real();
                    }
                }
            };

#ifdef _OPENMP
            const int n_threads = std::max(1, std::max(effective_num_threads(), omp_get_max_threads()));
            std::vector<double> thr_v0(n_threads, 0.0), thr_imfp(n_threads, 0.0);
            std::vector<PairBilinWorkspace> thr_ws(n_threads);
            parallel_for(0, n_atoms, [&](int a) {
                int tid = omp_get_thread_num();
                if (tid >= n_threads) tid = 0;
                eval_atom_k_edges(a, thr_v0[tid], thr_imfp[tid], thr_ws[tid]);
            }, 1);
            for (int t = 0; t < n_threads; ++t) {
                res.grad_V0 += thr_v0[t];
                res.grad_imfp += thr_imfp[t];
            }
#else
            PairBilinWorkspace ws;
            for (int a = 0; a < n_atoms; ++a) {
                eval_atom_k_edges(a, res.grad_V0, res.grad_imfp, ws);
            }
#endif
        }
    }

    res.timings.solve_ms = elapsed_ms(t0_solve);
    res.timings.total_ms = elapsed_ms(t0_total);
    res.timings.method_used = "AdjointParam";
    res.timings.requested_method = "AdjointParam";
    if (!fwd_sols.empty()) {
        res.timings.device_used = fwd_sols.front().timings.device_used;
        res.timings.precision_used = fwd_sols.front().timings.precision_used;
        res.timings.fallback_reason = fwd_sols.front().timings.fallback_reason;
    }
    res.timings.formulation_used = "Forward+Reciprocity";
    res.timings.propagator_used = "PairRTR";
    res.timings.host_rss_mib = current_host_rss_mib();
    return res;
}

} // namespace korringa
