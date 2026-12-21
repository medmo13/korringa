#include "taris/atomic.hpp"
#include "taris/taris.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace taris::atomic {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kDiisMaxHist = 8;
constexpr size_t kScfCacheMaxEntries = 256;

struct ScfCacheKey {
    int z;
    std::string core_hole;
    bool charge_relaxation;
    double ionicity;
    bool relativistic;
    double alpha_xalpha;
    long long core_hole_fraction_q;

    bool operator<(const ScfCacheKey& o) const {
        if (z != o.z) return z < o.z;
        if (core_hole != o.core_hole) return core_hole < o.core_hole;
        if (charge_relaxation != o.charge_relaxation) return charge_relaxation < o.charge_relaxation;
        if (ionicity != o.ionicity) return ionicity < o.ionicity;
        if (relativistic != o.relativistic) return relativistic < o.relativistic;
        if (alpha_xalpha != o.alpha_xalpha) return alpha_xalpha < o.alpha_xalpha;
        return core_hole_fraction_q < o.core_hole_fraction_q;
    }
};

struct ScfCache {
    using Entry = std::pair<ScfCacheKey, std::shared_ptr<const AtomSolution>>;
    using List = std::list<Entry>;
    std::mutex mutex;
    List lru;
    std::map<ScfCacheKey, List::iterator> index;

    std::shared_ptr<const AtomSolution> lookup(const ScfCacheKey& key) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = index.find(key);
        if (it == index.end()) return nullptr;
        lru.splice(lru.begin(), lru, it->second);
        return it->second->second;
    }

    void store(const ScfCacheKey& key, const AtomSolution& sol) {
        auto ptr = std::make_shared<const AtomSolution>(sol);
        std::lock_guard<std::mutex> lock(mutex);
        auto it = index.find(key);
        if (it != index.end()) {
            it->second->second = std::move(ptr);
            lru.splice(lru.begin(), lru, it->second);
            return;
        }
        lru.emplace_front(key, std::move(ptr));
        index.emplace(lru.front().first, lru.begin());
        while (index.size() > kScfCacheMaxEntries) {
            const auto back_it = std::prev(lru.end());
            index.erase(back_it->first);
            lru.pop_back();
        }
    }
};

ScfCache& scf_cache() {
    static ScfCache cache;
    return cache;
}

double normalize_signed_zero(double x) {
    return (x == 0.0) ? 0.0 : x;
}

/**
 * Integrate one radial Dirac eigenstate (P, Q) for trial energy eps (Hartree)
 * on the logarithmic mesh x_i = i * h (r_i = r0 * exp(x_i)).
 * Returns outward node count of P(r) up to turning point i_tp and, when
 * node_count == n_rad and inward matching succeeds, the perturbation update d_eps.
 */
struct DiracTrial {
    int nodes;
    int i_tp;
    double d_eps;
    bool valid_match;
};

DiracTrial integrate_dirac_orbital(
    int n,
    int l,
    int kappa,
    int z,
    double c_au,
    double eps,
    double h,
    const std::vector<double>& r,
    const std::vector<double>& r_mid,
    const std::vector<double>& v_ha,
    const std::vector<double>& v_mid,
    bool store_wf,
    std::vector<double>& p_vec,
    std::vector<double>& q_vec,
    std::vector<double>& p_tail,
    std::vector<double>& q_tail,
    std::vector<double>* out_p,
    std::vector<double>* out_q) {
    const size_t nr = r.size();
    const int n_rad = n - l - 1;
    DiracTrial res{};
    res.nodes = 0;
    res.d_eps = 0.0;
    res.valid_match = false;

    /* Locate classical turning point using effective orbital potential */
    const double l_lp1_half = 0.5 * static_cast<double>(l) * static_cast<double>(l + 1);
    int i_tp = -1;
    for (int i = static_cast<int>(nr) - 40; i >= 20; --i) {
        const double ri = r[static_cast<size_t>(i)];
        const double v_eff = v_ha[static_cast<size_t>(i)] + l_lp1_half / (ri * ri);
        if (v_eff < eps) {
            i_tp = i;
            break;
        }
    }
    if (i_tp < 20) {
        /* Try bare potential if centrifugal barrier shifts peak above eps */
        for (int i = static_cast<int>(nr) - 40; i >= 20; --i) {
            if (v_ha[static_cast<size_t>(i)] < eps) {
                i_tp = i;
                break;
            }
        }
    }
    if (i_tp < 20) {
        res.nodes = 0;
        res.i_tp = 20;
        if (store_wf && out_p && out_q) {
            out_p->assign(nr, 0.0);
            out_q->assign(nr, 0.0);
        }
        return res;
    }
    res.i_tp = i_tp;

    /* Outward RK4 from i = 0 to i_tp */
    const double zeta = static_cast<double>(z) / c_au;
    const double kap = static_cast<double>(kappa);
    const double gamma = std::sqrt(std::max(1e-12, kap * kap - zeta * zeta));

    double p_curr = (kappa < 0) ? 1.0 : (zeta / (gamma + kap));
    double q_curr = (kappa < 0) ? (-zeta / (gamma - kap)) : 1.0;

    if (p_vec.size() < nr) p_vec.resize(nr);
    if (q_vec.size() < nr) q_vec.resize(nr);
    p_vec[0] = p_curr;
    q_vec[0] = q_curr;

    int nodes = 0;
    const double two_c = 2.0 * c_au;
    const double inv_c = 1.0 / c_au;
    const double h_half = 0.5 * h;
    const double h_sixth = h / 6.0;

    for (int i = 0; i < i_tp; ++i) {
        const size_t iu = static_cast<size_t>(i);
        const double r_a = r[iu];
        const double r_b = r[iu + 1];
        const double r_m = r_mid[iu];
        const double v_a = v_ha[iu];
        const double v_b = v_ha[iu + 1];
        const double v_m = v_mid[iu];

        const double ea = (eps - v_a) * inv_c;
        const double em = (eps - v_m) * inv_c;
        const double eb = (eps - v_b) * inv_c;

        const double a_rp = r_a * (two_c + ea);
        const double a_rq = r_a * ea;
        const double m_rp = r_m * (two_c + em);
        const double m_rq = r_m * em;
        const double b_rp = r_b * (two_c + eb);
        const double b_rq = r_b * eb;

        const double k1p = -kap * p_curr + a_rp * q_curr;
        const double k1q = kap * q_curr - a_rq * p_curr;

        const double p2 = p_curr + h_half * k1p;
        const double q2 = q_curr + h_half * k1q;
        const double k2p = -kap * p2 + m_rp * q2;
        const double k2q = kap * q2 - m_rq * p2;

        const double p3 = p_curr + h_half * k2p;
        const double q3 = q_curr + h_half * k2q;
        const double k3p = -kap * p3 + m_rp * q3;
        const double k3q = kap * q3 - m_rq * p3;

        const double p4 = p_curr + h * k3p;
        const double q4 = q_curr + h * k3q;
        const double k4p = -kap * p4 + b_rp * q4;
        const double k4q = kap * q4 - b_rq * p4;

        const double p_next = p_curr + h_sixth * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        const double q_next = q_curr + h_sixth * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);

        if ((p_curr > 0.0 && p_next < 0.0) || (p_curr < 0.0 && p_next > 0.0)) {
            ++nodes;
        }
        p_curr = p_next;
        q_curr = q_next;

        /* Rescale outward buffer cleanly if growing huge */
        const double mag = std::max(std::abs(p_curr), std::abs(q_curr));
        if (mag > 1e80) {
            const double inv = 1.0 / mag;
            p_curr *= inv;
            q_curr *= inv;
            for (int j = 0; j <= i; ++j) {
                p_vec[static_cast<size_t>(j)] *= inv;
                q_vec[static_cast<size_t>(j)] *= inv;
            }
        }
        p_vec[static_cast<size_t>(i + 1)] = p_curr;
        q_vec[static_cast<size_t>(i + 1)] = q_curr;
    }

    res.nodes = nodes;
    if (nodes != n_rad || std::abs(p_curr) < 1e-300) {
        if (store_wf && out_p && out_q) {
            out_p->assign(nr, 0.0);
            out_q->assign(nr, 0.0);
        }
        return res;
    }

    /* Inward RK4 from safe asymptotic tail index i_max down to i_tp */
    const double rest_e = eps * (2.0 + eps / (c_au * c_au));
    const double lam = (rest_e < 0.0) ? std::sqrt(-rest_e) : 1e-4;
    int i_out = static_cast<int>(nr) - 1;
    const double r_tp = r[static_cast<size_t>(i_tp)];
    while (i_out > i_tp + 10 && lam * (r[static_cast<size_t>(i_out)] - r_tp) > 42.0) {
        --i_out;
    }

    double p_inw = 1.0;
    double q_inw = -lam / (two_c + eps * inv_c);
    const size_t n_tail_sz = static_cast<size_t>(i_out - i_tp + 1);
    if (p_tail.size() < n_tail_sz) p_tail.resize(n_tail_sz);
    if (q_tail.size() < n_tail_sz) q_tail.resize(n_tail_sz);
    p_tail[n_tail_sz - 1] = p_inw;
    q_tail[n_tail_sz - 1] = q_inw;

    for (int i = i_out; i > i_tp; --i) {
        const size_t iu = static_cast<size_t>(i);
        const double r_a = r[iu];
        const double r_b = r[iu - 1];
        const double r_m = r_mid[iu - 1];
        const double v_a = v_ha[iu];
        const double v_b = v_ha[iu - 1];
        const double v_m = v_mid[iu - 1];

        const double ea = (eps - v_a) * inv_c;
        const double em = (eps - v_m) * inv_c;
        const double eb = (eps - v_b) * inv_c;

        const double a_rp = r_a * (two_c + ea);
        const double a_rq = r_a * ea;
        const double m_rp = r_m * (two_c + em);
        const double m_rq = r_m * em;
        const double b_rp = r_b * (two_c + eb);
        const double b_rq = r_b * eb;

        const double k1p = -kap * p_inw + a_rp * q_inw;
        const double k1q = kap * q_inw - a_rq * p_inw;

        const double p2 = p_inw - h_half * k1p;
        const double q2 = q_inw - h_half * k1q;
        const double k2p = -kap * p2 + m_rp * q2;
        const double k2q = kap * q2 - m_rq * p2;

        const double p3 = p_inw - h_half * k2p;
        const double q3 = q_inw - h_half * k2q;
        const double k3p = -kap * p3 + m_rp * q3;
        const double k3q = kap * q3 - m_rq * p3;

        const double p4 = p_inw - h * k3p;
        const double q4 = q_inw - h * k3q;
        const double k4p = -kap * p4 + b_rp * q4;
        const double k4q = kap * q4 - b_rq * p4;

        p_inw -= h_sixth * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        q_inw -= h_sixth * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);

        const double mag = std::max(std::abs(p_inw), std::abs(q_inw));
        if (mag > 1e80) {
            const double inv = 1.0 / mag;
            p_inw *= inv;
            q_inw *= inv;
            for (size_t k = static_cast<size_t>(i - i_tp); k < n_tail_sz; ++k) {
                p_tail[k] *= inv;
                q_tail[k] *= inv;
            }
        }
        p_tail[static_cast<size_t>(i - 1 - i_tp)] = p_inw;
        q_tail[static_cast<size_t>(i - 1 - i_tp)] = q_inw;
    }

    if (std::abs(p_inw) < 1e-300) {
        if (store_wf && out_p && out_q) {
            out_p->assign(nr, 0.0);
            out_q->assign(nr, 0.0);
        }
        return res;
    }

    /* Match continuous large component P at r_tp: scale both outward and inward so P(r_tp) = 1 */
    const double scale_out = 1.0 / p_vec[static_cast<size_t>(i_tp)];
    const double scale_inw = 1.0 / p_tail[0];
    for (int i = 0; i <= i_tp; ++i) {
        p_vec[static_cast<size_t>(i)] *= scale_out;
        q_vec[static_cast<size_t>(i)] *= scale_out;
    }
    for (size_t k = 0; k < n_tail_sz; ++k) {
        p_tail[k] *= scale_inw;
        q_tail[k] *= scale_inw;
    }

    /* Compute normalization integral int (P^2 + Q^2) dr = h * int (P^2 + Q^2) r dx via O(h^4) Gregory */
    auto gregory_w = [](int i, int n_pts) -> double {
        if (n_pts < 8) return (i == 0 || i == n_pts - 1) ? 0.5 : 1.0;
        if (i == 0 || i == n_pts - 1) return 3.0 / 8.0;
        if (i == 1 || i == n_pts - 2) return 7.0 / 6.0;
        if (i == 2 || i == n_pts - 3) return 23.0 / 24.0;
        return 1.0;
    };
    double norm_int = 0.0;
    for (int i = 0; i <= i_tp; ++i) {
        const size_t iu = static_cast<size_t>(i);
        const double pi = p_vec[iu];
        const double qi = q_vec[iu];
        norm_int += gregory_w(i, i_tp + 1) * h * r[iu] * (pi * pi + qi * qi);
    }
    const int n_tail = i_out - i_tp + 1;
    for (int i = i_tp; i <= i_out; ++i) {
        const size_t k = static_cast<size_t>(i - i_tp);
        const double pi = p_tail[k];
        const double qi = q_tail[k];
        norm_int += gregory_w(static_cast<int>(k), n_tail) * h * r[static_cast<size_t>(i)] * (pi * pi + qi * qi);
    }
    /* Include analytic nuclear core [0, r0] integral: r0 * (P0^2+Q0^2) / (2*gamma + 1) */
    norm_int += r[0] * (p_vec[0] * p_vec[0] + q_vec[0] * q_vec[0]) / (2.0 * gamma + 1.0);

    const double q_out_m = q_vec[static_cast<size_t>(i_tp)];
    const double q_inw_m = q_tail[0];
    res.d_eps = c_au * (q_out_m - q_inw_m) / std::max(norm_int, 1e-30);
    res.valid_match = std::isfinite(res.d_eps);

    if (store_wf && out_p && out_q) {
        if (out_p->size() != nr) out_p->resize(nr);
        if (out_q->size() != nr) out_q->resize(nr);
        const double inv_sqrt_n = 1.0 / std::sqrt(norm_int);
        for (int i = 0; i <= i_tp; ++i) {
            const size_t iu = static_cast<size_t>(i);
            (*out_p)[iu] = p_vec[iu] * inv_sqrt_n;
            (*out_q)[iu] = q_vec[iu] * inv_sqrt_n;
        }
        for (int i = i_tp + 1; i <= i_out; ++i) {
            const size_t iu = static_cast<size_t>(i);
            const size_t k = static_cast<size_t>(i - i_tp);
            (*out_p)[iu] = p_tail[k] * inv_sqrt_n;
            (*out_q)[iu] = q_tail[k] * inv_sqrt_n;
        }
        for (size_t i = static_cast<size_t>(i_out + 1); i < nr; ++i) {
            (*out_p)[i] = 0.0;
            (*out_q)[i] = 0.0;
        }
    }
    return res;
}

double solve_eigenstate(
    int n,
    int l,
    int kappa,
    int z,
    double c_au,
    double eps_guess,
    double h,
    const std::vector<double>& r,
    const std::vector<double>& r_mid,
    const std::vector<double>& v_ha,
    const std::vector<double>& v_mid,
    double eig_tol,
    std::vector<double>& scratch_p,
    std::vector<double>& scratch_q,
    std::vector<double>& scratch_pt,
    std::vector<double>& scratch_qt,
    std::vector<double>& out_p,
    std::vector<double>& out_q) {
    const int n_rad = n - l - 1;
    double eps_lo = -0.85 * static_cast<double>(z * z) / static_cast<double>(n * n) - 0.5;
    double eps_hi = -1e-6;
    double eps = std::clamp(eps_guess, 0.5 * eps_lo, 0.5 * eps_hi);

    for (int iter = 0; iter < 90; ++iter) {
        const DiracTrial tr = integrate_dirac_orbital(
            n, l, kappa, z, c_au, eps, h, r, r_mid, v_ha, v_mid, false,
            scratch_p, scratch_q, scratch_pt, scratch_qt, nullptr, nullptr);
        if (tr.nodes > n_rad) {
            eps_hi = eps;
            eps = 0.5 * (eps_lo + eps_hi);
        } else if (tr.nodes < n_rad || !tr.valid_match) {
            eps_lo = eps;
            eps = 0.5 * (eps_lo + eps_hi);
        } else {
            if (tr.d_eps > 0.0) {
                eps_lo = std::max(eps_lo, eps);
            } else {
                eps_hi = std::min(eps_hi, eps);
            }
            const double eps_scale = std::max(1.0, std::abs(eps));
            if (std::abs(tr.d_eps) < eig_tol * eps_scale) {
                eps += tr.d_eps;
                break;
            }
            const double eps_next = eps + tr.d_eps;
            if (eps_next > eps_lo && eps_next < eps_hi) {
                eps = eps_next;
            } else {
                eps = 0.5 * (eps_lo + eps_hi);
            }
        }
        if (std::abs(eps_hi - eps_lo) < 0.1 * eig_tol * std::max(1.0, std::abs(eps))) {
            break;
        }
    }

    (void)integrate_dirac_orbital(
        n, l, kappa, z, c_au, eps, h, r, r_mid, v_ha, v_mid, true,
        scratch_p, scratch_q, scratch_pt, scratch_qt, &out_p, &out_q);
    return eps;
}

void compute_coulomb_potential(
    int z,
    double h,
    const std::vector<double>& r,
    const std::vector<double>& rho_rad,
    std::vector<double>& q_in,
    std::vector<double>& w_out,
    std::vector<double>& v_coul_ha) {
    const size_t nr = r.size();
    v_coul_ha.resize(nr);
    if (q_in.size() != nr) q_in.resize(nr);
    if (w_out.size() != nr) w_out.resize(nr);

    /* Q_in(r) = int_0^r rho_rad(r') dr',   W_out(r) = int_r^infty rho_rad(r')/r' dr' */
    q_in[0] = 0.0;
    w_out[nr - 1] = 0.0;

    /* Compute Q_in(r) and W_out(r) on the log grid x = ln(r/r0) in O(nr) with 4th-order cubic quadrature */
    for (size_t i = 0; i + 1 < nr; ++i) {
        double step_c;
        if (i >= 1 && i + 2 < nr) {
            const double fm1 = r[i - 1] * rho_rad[i - 1];
            const double f0 = r[i] * rho_rad[i];
            const double f1 = r[i + 1] * rho_rad[i + 1];
            const double f2 = r[i + 2] * rho_rad[i + 2];
            step_c = (h / 24.0) * (-fm1 + 13.0 * f0 + 13.0 * f1 - f2);
        } else {
            step_c = 0.5 * h * (r[i] * rho_rad[i] + r[i + 1] * rho_rad[i + 1]);
        }
        q_in[i + 1] = q_in[i] + step_c;
    }
    for (size_t i = nr - 1; i > 0; --i) {
        double step_w;
        if (i >= 2 && i + 1 < nr) {
            step_w = (h / 24.0) * (-rho_rad[i - 2] + 13.0 * rho_rad[i - 1] + 13.0 * rho_rad[i] - rho_rad[i + 1]);
        } else {
            step_w = 0.5 * h * (rho_rad[i] + rho_rad[i - 1]);
        }
        w_out[i - 1] = w_out[i] + step_w;
    }

    const double z_d = static_cast<double>(z);
    for (size_t i = 0; i < nr; ++i) {
        v_coul_ha[i] = (-z_d + q_in[i]) / r[i] + w_out[i];
    }
}

/**
 * Solve the Pulay DIIS / Anderson constrained least-squares system:
 *   min || sum_{j=0}^{m-1} c_j f_j ||_2^2  s.t.  sum c_j = 1
 * using the most recent m residual vectors in f_hist (indices [start, start + m)).
 * Returns false if the system is ill-conditioned or coefficients blow up.
 */
bool solve_diis_weights(
    const std::vector<std::vector<double>>& f_hist,
    int start,
    int m,
    std::array<double, kDiisMaxHist>& c_out) {
    if (m < 2 || m > kDiisMaxHist) return false;
    const size_t nr = f_hist[static_cast<size_t>(start)].size();

    std::array<std::array<double, kDiisMaxHist + 1>, kDiisMaxHist + 1> a{};
    std::array<double, kDiisMaxHist + 1> b{};
    double max_diag = 0.0;

    for (int i = 0; i < m; ++i) {
        const auto& fi = f_hist[static_cast<size_t>(start + i)];
        for (int j = i; j < m; ++j) {
            const auto& fj = f_hist[static_cast<size_t>(start + j)];
            double dot = 0.0;
            for (size_t k = 0; k < nr; ++k) dot += fi[k] * fj[k];
            a[static_cast<size_t>(i)][static_cast<size_t>(j)] = dot;
            a[static_cast<size_t>(j)][static_cast<size_t>(i)] = dot;
            if (i == j && dot > max_diag) max_diag = dot;
        }
    }
    if (!std::isfinite(max_diag) || max_diag <= 1e-30) return false;

    const double inv_scale = 1.0 / max_diag;
    const size_t ms = static_cast<size_t>(m);
    for (size_t i = 0; i < ms; ++i) {
        for (size_t j = 0; j < ms; ++j) {
            a[i][j] *= inv_scale;
        }
        a[i][i] += 1e-12;
        a[i][ms] = 1.0;
        a[ms][i] = 1.0;
        b[i] = 0.0;
    }
    a[ms][ms] = 0.0;
    b[ms] = 1.0;

    /* Gaussian elimination with partial pivoting on (m + 1) x (m + 1) */
    const size_t dim = ms + 1;
    for (size_t col = 0; col < dim; ++col) {
        size_t piv_row = col;
        double piv_abs = std::abs(a[col][col]);
        for (size_t row = col + 1; row < dim; ++row) {
            const double val = std::abs(a[row][col]);
            if (val > piv_abs) {
                piv_abs = val;
                piv_row = row;
            }
        }
        if (!std::isfinite(piv_abs) || piv_abs < 1e-14) return false;
        if (piv_row != col) {
            std::swap(a[piv_row], a[col]);
            std::swap(b[piv_row], b[col]);
        }
        const double inv_piv = 1.0 / a[col][col];
        for (size_t row = col + 1; row < dim; ++row) {
            const double fac = a[row][col] * inv_piv;
            a[row][col] = 0.0;
            for (size_t k = col + 1; k < dim; ++k) {
                a[row][k] -= fac * a[col][k];
            }
            b[row] -= fac * b[col];
        }
    }

    /* Back-substitution on the full (m + 1) x (m + 1) system */
    double c_sum = 0.0;
    double c_max = 0.0;
    std::array<double, kDiisMaxHist + 1> sol{};
    for (int i = static_cast<int>(dim) - 1; i >= 0; --i) {
        const size_t iu = static_cast<size_t>(i);
        double rhs = b[iu];
        for (size_t k = iu + 1; k < dim; ++k) {
            rhs -= a[iu][k] * sol[k];
        }
        const double xi = rhs / a[iu][iu];
        if (!std::isfinite(xi)) return false;
        sol[iu] = xi;
    }
    for (size_t i = 0; i < ms; ++i) {
        c_out[i] = sol[i];
        c_sum += sol[i];
        c_max = std::max(c_max, std::abs(sol[i]));
    }
    if (c_max > 50.0 || std::abs(c_sum - 1.0) > 1e-6) return false;
    return true;
}

}  // namespace

AtomSolution solve_atomic_scf(
    int z,
    const char* core_hole,
    bool charge_relaxation,
    double ionicity,
    bool relativistic,
    double alpha_xalpha,
    int* out_err,
    double core_hole_fraction) {
    AtomSolution sol{};
    if (!std::isfinite(alpha_xalpha) || alpha_xalpha < 0.0 ||
        !std::isfinite(ionicity) || !std::isfinite(core_hole_fraction)) {
        if (out_err) *out_err = 5;
        return sol;
    }
    if (z == 0) {
        if (core_hole && *core_hole) {
            if (out_err) *out_err = 2;
            return sol;
        }
        constexpr size_t nr = 900;
        const double r0 = 1e-4;
        const double r_max = 45.0;
        const double h = std::log(r_max / r0) / static_cast<double>(nr - 1);
        sol.z = 0;
        sol.symbol = "X";
        sol.relativistic = relativistic;
        sol.ionicity = 0.0;
        sol.converged = true;
        sol.iterations = 0;
        sol.max_dv_residual = 0.0;
        sol.total_charge = 0.0;
        sol.r.resize(nr);
        for (size_t i = 0; i < nr; ++i) {
            sol.r[i] = r0 * std::exp(static_cast<double>(i) * h);
        }
        sol.rho_rad.assign(nr, 0.0);
        sol.v_coul_ry.assign(nr, 0.0);
        sol.v_total_ry.assign(nr, 0.0);
        if (out_err) *out_err = 0;
        return sol;
    }

    const bool cacheable =
        (z > 0) &&
        std::isfinite(ionicity) &&
        std::isfinite(alpha_xalpha) &&
        std::isfinite(core_hole_fraction) &&
        core_hole_fraction >= 0.0 &&
        core_hole_fraction <= 1.0;

    ScfCacheKey cache_key{};
    if (cacheable) {
        cache_key.z = z;
        cache_key.core_hole = (core_hole && *core_hole) ? std::string(core_hole) : std::string();
        cache_key.charge_relaxation = charge_relaxation;
        cache_key.ionicity = normalize_signed_zero(ionicity);
        cache_key.relativistic = relativistic;
        cache_key.alpha_xalpha = normalize_signed_zero(alpha_xalpha);
        cache_key.core_hole_fraction_q = std::llround(core_hole_fraction * 1.0e12);
        if (auto hit = scf_cache().lookup(cache_key)) {
            if (out_err) *out_err = 0;
            return *hit;
        }
    }

    int cfg_err = 0;
    const std::vector<OrbitalSpec> specs =
        build_configuration(z, core_hole, charge_relaxation, ionicity, &cfg_err, core_hole_fraction);
    if (cfg_err != 0 || specs.empty()) {
        if (out_err) *out_err = (cfg_err != 0) ? cfg_err : 5;
        return sol;
    }

    sol.z = z;
    sol.symbol = z_to_symbol(z);
    sol.relativistic = relativistic;
    sol.ionicity = ionicity;

    double total_e = 0.0;
    for (const auto& s : specs) total_e += s.occupation;
    const double net_charge = static_cast<double>(z) - total_e;
    sol.total_charge = total_e;

    constexpr size_t nr = 900;
    const double r0 = std::min(1e-4, 1e-5 / static_cast<double>(std::max(1, z)));
    const double r_max = 45.0;
    const double h = std::log(r_max / r0) / static_cast<double>(nr - 1);

    sol.r.resize(nr);
    for (size_t i = 0; i < nr; ++i) {
        sol.r[i] = r0 * std::exp(static_cast<double>(i) * h);
    }
    std::vector<double> r_mid(nr - 1);
    for (size_t i = 0; i + 1 < nr; ++i) {
        r_mid[i] = std::sqrt(sol.r[i] * sol.r[i + 1]);
    }
    std::vector<double> v_mid(nr - 1);
    std::vector<double> q_in(nr, 0.0), w_out(nr, 0.0);

    const size_t n_orb = specs.size();
    const int n_orb_i = static_cast<int>(n_orb);
#ifdef _OPENMP
    const bool use_omp = (n_orb >= 12) && !omp_in_parallel() && (omp_get_max_threads() > 1);
    const size_t n_thr = use_omp ? static_cast<size_t>(std::max(1, omp_get_max_threads())) : 1;
#else
    const bool use_omp = false;
    const size_t n_thr = 1;
#endif
    std::vector<std::vector<double>> thr_p(n_thr, std::vector<double>(nr));
    std::vector<std::vector<double>> thr_q(n_thr, std::vector<double>(nr));
    std::vector<std::vector<double>> thr_pt(n_thr, std::vector<double>(nr));
    std::vector<std::vector<double>> thr_qt(n_thr, std::vector<double>(nr));

    /* Effective c: exact CODATA 1/alpha for Dirac-Slater, 1e6 for non-relativistic limit */
    const double c_au = relativistic ? TARIS_SPEED_OF_LIGHT_AU : 1.0e6;

    /* Initial Green-Sellin-Zachor potential (Hartree) with Latter asymptotic floor */
    std::vector<double> v_ha(nr), v_new(nr), v_coul(nr), v_ha_best(nr);
    const double tail_z = std::max(0.0, net_charge) + 1.0;
    if (z == 1) {
        for (size_t i = 0; i < nr; ++i) {
            v_ha[i] = -1.0 / sol.r[i];
        }
    } else {
        const double d_gsz = 0.7;
        const double h_gsz = d_gsz * std::pow(static_cast<double>(z - 1), 0.4);
        for (size_t i = 0; i < nr; ++i) {
            const double ri = sol.r[i];
            const double z_eff = 1.0 + static_cast<double>(z - 1) / (h_gsz * (std::exp(ri / d_gsz) - 1.0) + 1.0);
            v_ha[i] = std::min(-z_eff / ri, -tail_z / ri);
        }
    }
    v_ha_best = v_ha;

    std::vector<double> eps_guesses(n_orb);
    for (size_t io = 0; io < n_orb; ++io) {
        const double z_scr = std::max(1.0, static_cast<double>(z) - 0.5 * static_cast<double>(specs[io].n * specs[io].n));
        eps_guesses[io] = -0.5 * z_scr * z_scr / static_cast<double>(specs[io].n * specs[io].n);
    }

    std::vector<double> rho_rad(nr, 0.0);
    std::vector<std::vector<double>> orb_p(n_orb, std::vector<double>(nr, 0.0));
    std::vector<std::vector<double>> orb_q(n_orb, std::vector<double>(nr, 0.0));

    auto solve_all_orbitals = [&](double eig_tol) {
        for (size_t i = 0; i + 1 < nr; ++i) {
            v_mid[i] = 0.5 * (sol.r[i] * v_ha[i] + sol.r[i + 1] * v_ha[i + 1]) / r_mid[i];
        }
        if (use_omp) {
#ifdef _OPENMP
#pragma omp parallel num_threads(static_cast<int>(n_thr))
            {
                const size_t tid = static_cast<size_t>(omp_get_thread_num());
                auto& sp = thr_p[tid];
                auto& sq = thr_q[tid];
                auto& spt = thr_pt[tid];
                auto& sqt = thr_qt[tid];
#pragma omp for schedule(dynamic, 1)
                for (int io_i = 0; io_i < n_orb_i; ++io_i) {
                    const size_t io = static_cast<size_t>(io_i);
                    eps_guesses[io] = solve_eigenstate(
                        specs[io].n, specs[io].l, specs[io].kappa, z, c_au,
                        eps_guesses[io], h, sol.r, r_mid, v_ha, v_mid,
                        eig_tol, sp, sq, spt, sqt, orb_p[io], orb_q[io]);
                }
            }
#endif
        } else {
            auto& sp = thr_p[0];
            auto& sq = thr_q[0];
            auto& spt = thr_pt[0];
            auto& sqt = thr_qt[0];
            for (size_t io = 0; io < n_orb; ++io) {
                eps_guesses[io] = solve_eigenstate(
                    specs[io].n, specs[io].l, specs[io].kappa, z, c_au,
                    eps_guesses[io], h, sol.r, r_mid, v_ha, v_mid,
                    eig_tol, sp, sq, spt, sqt, orb_p[io], orb_q[io]);
            }
        }
        /* Deterministic sequential density accumulation (bit-identical across thread counts) */
        std::fill(rho_rad.begin(), rho_rad.end(), 0.0);
        for (size_t io = 0; io < n_orb; ++io) {
            const double occ = specs[io].occupation;
            const auto& p_io = orb_p[io];
            const auto& q_io = orb_q[io];
            for (size_t i = 0; i < nr; ++i) {
                rho_rad[i] += occ * (p_io[i] * p_io[i] + q_io[i] * q_io[i]);
            }
        }
    };

    /* Anderson / Pulay DIIS history buffers in the well-conditioned r * V(r) space */
    std::vector<std::vector<double>> x_hist;
    std::vector<std::vector<double>> f_hist;
    x_hist.reserve(static_cast<size_t>(kDiisMaxHist));
    f_hist.reserve(static_cast<size_t>(kDiisMaxHist));
    std::vector<double> x_cur(nr), f_cur(nr), x_next(nr);
    std::array<double, kDiisMaxHist> diis_c{};

    const bool exact_one_electron = (total_e <= 1.0 + 1e-12 && alpha_xalpha == 0.0);
    const double mix_lin = 0.30;
    double mix_diis = 0.70;
    const int max_iters = 250;
    double dv_max = 1.0;
    double prev_dv = 1.0;
    double best_dv = 1e30;
    bool converged = false;
    int iter_done = 0;

    const double xa_pref = -1.5 * alpha_xalpha * std::pow(3.0 / (4.0 * kPi * kPi), 1.0 / 3.0);
    /* Derivation check: V_x(Hartree) = -3/2 * alpha * (3 * rho / pi)^(1/3)
     * with rho = rho_rad / (4*pi*r^2) => (3 * rho_rad / (4*pi^2 * r^2))^(1/3).
     * Note (3 / (4 pi^2))^(1/3) matches above!
     */

    for (int iter = 0; iter < max_iters; ++iter) {
        ++iter_done;

        /* Adaptive shooting tolerance: tighten proportionally to dv_max, full 1e-11 once dv_max < 1e-4 */
        const double eig_tol = (exact_one_electron || prev_dv < 1e-4)
                                   ? 1e-11
                                   : std::clamp(prev_dv * 1e-4, 1e-11, 1e-6);

        solve_all_orbitals(eig_tol);
        compute_coulomb_potential(z, h, sol.r, rho_rad, q_in, w_out, v_coul);

        /* Special exact 1-electron Hydrogen limit (no self-interaction when alpha_xalpha == 0 & total_e <= 1) */
        for (size_t i = 0; i < nr; ++i) {
            const double ri = sol.r[i];
            if (exact_one_electron) {
                v_new[i] = -static_cast<double>(z) / ri;
            } else {
                const double dens_r2 = std::max(0.0, rho_rad[i] / (ri * ri));
                const double v_x = xa_pref * std::cbrt(dens_r2);
                const double v_tot = v_coul[i] + v_x;
                v_new[i] = (alpha_xalpha > 0.0) ? std::min(v_tot, -tail_z / ri) : v_tot;
            }
        }

        dv_max = 0.0;
        bool all_finite = true;
        for (size_t i = 0; i < nr; ++i) {
            const double ri = sol.r[i];
            const double xi = ri * v_ha[i];
            const double fi = ri * (v_new[i] - v_ha[i]);
            x_cur[i] = xi;
            f_cur[i] = fi;
            if (!std::isfinite(fi)) {
                all_finite = false;
            } else {
                const double err = std::abs(fi);
                if (err > dv_max) dv_max = err;
            }
        }

        /* Restart safely from best potential if a trial extrapolation overshot */
        if (!all_finite || (iter > 4 && best_dv < 1.0 && dv_max > 10.0 * best_dv)) {
            if (!all_finite) {
                dv_max = std::numeric_limits<double>::quiet_NaN();
            }
            v_ha = v_ha_best;
            x_hist.clear();
            f_hist.clear();
            mix_diis = std::max(0.2, 0.7 * mix_diis);
            prev_dv = std::max(best_dv, 1e-3);
            continue;
        }

        if (dv_max < best_dv) {
            best_dv = dv_max;
            v_ha_best = v_ha;
        }

        /* Update sliding DIIS history window */
        if (static_cast<int>(x_hist.size()) >= kDiisMaxHist) {
            x_hist.erase(x_hist.begin());
            f_hist.erase(f_hist.begin());
        }
        x_hist.push_back(x_cur);
        f_hist.push_back(f_cur);

        /* Compute Anderson / Pulay DIIS mixed potential with safe linear-mixing fallback */
        bool used_diis = false;
        const int h_sz = static_cast<int>(f_hist.size());
        if (iter >= 2 && h_sz >= 2) {
            for (int m_try = h_sz; m_try >= 2; --m_try) {
                const int start = h_sz - m_try;
                if (solve_diis_weights(f_hist, start, m_try, diis_c)) {
                    for (size_t i = 0; i < nr; ++i) {
                        double xb = 0.0;
                        double fb = 0.0;
                        for (int j = 0; j < m_try; ++j) {
                            const size_t idx = static_cast<size_t>(start + j);
                            const double cj = diis_c[static_cast<size_t>(j)];
                            xb += cj * x_hist[idx][i];
                            fb += cj * f_hist[idx][i];
                        }
                        x_next[i] = xb + mix_diis * fb;
                    }
                    used_diis = true;
                    break;
                }
            }
        }
        if (!used_diis) {
            for (size_t i = 0; i < nr; ++i) {
                x_next[i] = x_cur[i] + mix_lin * f_cur[i];
            }
        }

        bool next_finite = true;
        for (size_t i = 0; i < nr; ++i) {
            if (!std::isfinite(x_next[i])) {
                next_finite = false;
                break;
            }
        }
        if (!next_finite) {
            x_hist.clear();
            f_hist.clear();
            for (size_t i = 0; i < nr; ++i) {
                x_next[i] = x_cur[i] + mix_lin * f_cur[i];
            }
        }

        for (size_t i = 0; i < nr; ++i) {
            const double ri = sol.r[i];
            const double vi = x_next[i] / ri;
            v_ha[i] = (alpha_xalpha > 0.0) ? std::min(vi, -tail_z / ri) : vi;
        }

        if (dv_max < 1e-8 && eig_tol <= 1e-11) {
            converged = true;
            break;
        }
        prev_dv = dv_max;
    }

    /* Final consistent eigenstates on converged potential at full 1e-11 precision */
    solve_all_orbitals(1e-11);
    sol.orbitals.resize(n_orb);
    for (size_t io = 0; io < n_orb; ++io) {
        sol.orbitals[io] = {
            specs[io].n,
            specs[io].l,
            specs[io].kappa,
            specs[io].occupation,
            2.0 * eps_guesses[io], /* Hartree -> Rydberg */
            std::move(orb_p[io]),
            std::move(orb_q[io]),
        };
    }

    compute_coulomb_potential(z, h, sol.r, rho_rad, q_in, w_out, v_coul);
    sol.rho_rad = std::move(rho_rad);
    sol.v_coul_ry.resize(nr);
    sol.v_total_ry.resize(nr);
    for (size_t i = 0; i < nr; ++i) {
        sol.v_coul_ry[i] = 2.0 * v_coul[i];
        sol.v_total_ry[i] = 2.0 * v_ha[i];
    }
    sol.converged = converged;
    sol.iterations = iter_done;
    sol.max_dv_residual = 2.0 * dv_max;

    if (cacheable && converged) {
        scf_cache().store(cache_key, sol);
    }

    if (out_err) *out_err = 0;
    return sol;
}

}  // namespace taris::atomic
