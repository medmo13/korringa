#include "taris/muffintin.hpp"
#include "taris/gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef TARIS_HAS_OPENBLAS
#ifdef TARIS_OPENBLAS_HEADER_OPENBLAS
#include <cblas-openblas.h>
#else
#include <cblas.h>
#endif
#endif

namespace taris::mt {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTailVThresh = 1e-13;    /* Skip neighbor where |r * V| < 1e-13 */
constexpr double kTailRhoThresh = 1e-14;  /* and |rho_rad| < 1e-14 */

bool is_uniform_log_grid(const std::vector<double>& r) {
    if (r.size() < 2) return true;
    if (r.front() <= 0.0) return false;
    for (size_t i = 1; i < r.size(); ++i) {
        if (r[i] <= r[i - 1]) return false;
    }
    if (r.size() == 2) return true;
    const double ratio = std::pow(r.back() / r.front(), 1.0 / static_cast<double>(r.size() - 1));
    for (size_t i = 1; i < r.size(); ++i) {
        const double ri = r[i] / r[i - 1];
        if (std::abs(ri - ratio) > 1e-6 * ratio) return false;
    }
    return true;
}

double eval_g_general(
    const std::vector<double>& r_src,
    const std::vector<double>& f_src,
    bool is_rho_rad,
    double s) {
    auto g_at = [&](size_t idx) -> double {
        return is_rho_rad ? (f_src[idx] / r_src[idx]) : (r_src[idx] * f_src[idx]);
    };
    const size_t n = r_src.size();
    if (s <= r_src.front()) return g_at(0);
    if (s >= r_src.back()) return 0.0;
    auto it = std::upper_bound(r_src.begin(), r_src.end(), s);
    const size_t hi = std::min(static_cast<size_t>(it - r_src.begin()), n - 1);
    const size_t lo = (hi > 0) ? (hi - 1) : 0;
    const double denom = r_src[hi] - r_src[lo];
    if (denom <= 0.0) return g_at(lo);
    const double t = (s - r_src[lo]) / denom;
    return (1.0 - t) * g_at(lo) + t * g_at(hi);
}

double eval_g_on_log_grid(
    const std::vector<double>& r_src,
    const std::vector<double>& f_src,
    bool is_rho_rad,
    double s) {
    auto g_at = [&](size_t idx) -> double {
        return is_rho_rad ? (f_src[idx] / r_src[idx]) : (r_src[idx] * f_src[idx]);
    };
    const size_t n = r_src.size();
    if (s <= r_src.front()) return g_at(0);
    if (s >= r_src.back()) return 0.0;
    const double h = std::log(r_src.back() / r_src.front()) / static_cast<double>(n - 1);
    const double pos = std::log(s / r_src.front()) / h;
    const size_t idx = std::min(static_cast<size_t>(pos), n - 2);
    if (n < 4) {
        const double t = pos - static_cast<double>(idx);
        return (1.0 - t) * g_at(idx) + t * g_at(idx + 1);
    }
    /* 4-point cubic Lagrange in x = ln(r) for O(h^4) accuracy on s*V(s) and rho_rad(s)/s */
    size_t i0 = (idx == 0) ? 0 : idx - 1;
    if (i0 + 3 >= n) i0 = n - 4;
    const double u = pos - static_cast<double>(i0);
    const double u0 = u;
    const double u1 = u - 1.0;
    const double u2 = u - 2.0;
    const double u3 = u - 3.0;
    const double l0 = -(u1 * u2 * u3) / 6.0;
    const double l1 =  (u0 * u2 * u3) * 0.5;
    const double l2 = -(u0 * u1 * u3) * 0.5;
    const double l3 =  (u0 * u1 * u2) / 6.0;
    return l0 * g_at(i0) + l1 * g_at(i0 + 1) + l2 * g_at(i0 + 2) + l3 * g_at(i0 + 3);
}

/**
 * Integrate g(s) = s * f_src(s) (or rho_rad_src(s) / s) over [a, b]
 * cleanly using combined grid + Simpson sampling across the source log mesh.
 */
double integrate_segment(
    const std::vector<double>& r_src,
    const std::vector<double>& f_src,
    double a,
    double b,
    bool is_rho_rad,
    bool log_spaced = true) {
    if (b <= a) return 0.0;
    const double r_max = r_src.back();
    const double b_eff = std::min(b, r_max);
    const double a_eff = std::max(a, 0.0);
    if (b_eff <= a_eff) return 0.0;

    auto integrand = [&](double s) -> double {
        if (s <= 0.0) return is_rho_rad ? 0.0 : (r_src.front() * f_src.front());
        return log_spaced
            ? eval_g_on_log_grid(r_src, f_src, is_rho_rad, s)
            : eval_g_general(r_src, f_src, is_rho_rad, s);
    };

    /* Collect source breakpoints strictly inside (a_eff, b_eff) */
    std::vector<double> pts;
    pts.reserve(128);
    pts.push_back(a_eff);
    auto it_lo = std::upper_bound(r_src.begin(), r_src.end(), a_eff);
    auto it_hi = std::lower_bound(r_src.begin(), r_src.end(), b_eff);
    for (auto it = it_lo; it != it_hi; ++it) {
        pts.push_back(*it);
    }
    pts.push_back(b_eff);

    double total = 0.0;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const double x0 = pts[i];
        const double x1 = pts[i + 1];
        if (x1 <= x0) continue;
        const double xm = 0.5 * (x0 + x1);
        const double g0 = integrand(x0);
        const double gm = integrand(xm);
        const double g1 = integrand(x1);
        total += ((x1 - x0) / 6.0) * (g0 + 4.0 * gm + g1);
    }
    return total;
}

/**
 * Exact analytical integral of piecewise-linear-in-ln(r) f(r) dr over [r_lo, r_hi]
 * directly on the existing log-grid nodes (at most 2 std::log calls total).
 * For f(u) = f_a + m*(u - u_a) with r = r_k * exp(u):
 *   int f(u) r(u) du = (f_b - m)*r_b - (f_a - m)*r_a.
 */
double loggrid_integrate_f(
    const std::vector<double>& r,
    const std::vector<double>& f,
    double r_lo,
    double r_hi) {
    const size_t n = r.size();
    if (n < 2 || r_hi <= r_lo) return 0.0;
    const double r_front = r.front();
    const double r_back = r.back();
    const double h = std::log(r_back / r_front) / static_cast<double>(n - 1);
    const double inv_h = 1.0 / h;

    auto integrate_seg = [](double ra, double rb, double fa, double fb, double du) -> double {
        if (rb <= ra) return 0.0;
        if (du < 1e-9) return 0.5 * (rb - ra) * (fa + fb);
        const double slope = (fb - fa) / du;
        return (fb - slope) * rb - (fa - slope) * ra;
    };
    auto eval_at = [&](double s, size_t& out_idx, double& out_t) -> double {
        if (s <= r_front) {
            out_idx = 0;
            out_t = 0.0;
            return f.front();
        }
        if (s >= r_back) {
            out_idx = n - 2;
            out_t = 1.0;
            return f.back();
        }
        const double pos = std::log(s / r_front) * inv_h;
        out_idx = std::min(static_cast<size_t>(pos), n - 2);
        out_t = std::clamp(pos - static_cast<double>(out_idx), 0.0, 1.0);
        return (1.0 - out_t) * f[out_idx] + out_t * f[out_idx + 1];
    };

    double acc = 0.0;
    double cur_lo = r_lo;
    if (cur_lo < r_front) {
        const double seg_hi = std::min(r_hi, r_front);
        acc += (seg_hi - cur_lo) * f.front();
        cur_lo = seg_hi;
    }
    if (cur_lo < r_hi && cur_lo < r_back) {
        const double cur_hi = std::min(r_hi, r_back);
        size_t i_lo = 0;
        size_t i_hi = 0;
        double t_lo = 0.0;
        double t_hi = 0.0;
        const double f_lo = eval_at(cur_lo, i_lo, t_lo);
        const double f_hi = eval_at(cur_hi, i_hi, t_hi);
        if (i_lo == i_hi) {
            acc += integrate_seg(cur_lo, cur_hi, f_lo, f_hi, (t_hi - t_lo) * h);
        } else {
            acc += integrate_seg(cur_lo, r[i_lo + 1], f_lo, f[i_lo + 1], (1.0 - t_lo) * h);
            for (size_t k = i_lo + 1; k < i_hi; ++k) {
                const double slope = (f[k + 1] - f[k]) * inv_h;
                acc += (f[k + 1] - slope) * r[k + 1] - (f[k] - slope) * r[k];
            }
            acc += integrate_seg(r[i_hi], cur_hi, f[i_hi], f_hi, t_hi * h);
        }
    }
    if (r_hi > r_back) {
        const double seg_lo = std::max(r_lo, r_back);
        acc += (r_hi - seg_lo) * f.back();
    }
    return acc;
}

struct SpeciesLowdinTable {
    size_t n = 0;
    double r0 = 0.0;
    double r_tail = 0.0;
    double r_eff_tail = 0.0;
    double inv_h = 0.0;
    std::vector<double> gv;    /* r * V_coul(r) */
    std::vector<double> grho;  /* rho_rad(r) / r */
    std::vector<double> fv;    /* int_0^{r[i]} gv(s) ds */
    std::vector<double> frho;  /* int_0^{r[i]} grho(s) ds */
};

inline double eval_cubic_log(
    const double* arr,
    size_t n,
    double r0,
    double inv_h,
    double s,
    double zero_val,
    double tail_val) {
    if (s <= 0.0) return zero_val;
    if (s <= r0) {
        const double frac = s / r0;
        return zero_val + frac * (arr[0] - zero_val);
    }
    const double pos = std::log(s / r0) * inv_h;
    if (pos >= static_cast<double>(n - 1)) return tail_val;
    const size_t idx = (pos > 0.0) ? static_cast<size_t>(pos) : 0u;
    if (idx >= n - 1) return tail_val;
    if (n < 4) {
        const double t = pos - static_cast<double>(idx);
        return (1.0 - t) * arr[idx] + t * arr[idx + 1];
    }
    size_t i0 = (idx == 0) ? 0u : (idx - 1u);
    if (i0 + 3 >= n) i0 = n - 4;
    const double u = pos - static_cast<double>(i0);
    const double u0 = u;
    const double u1 = u - 1.0;
    const double u2 = u - 2.0;
    const double u3 = u - 3.0;
    const double l0 = -(u1 * u2 * u3) * (1.0 / 6.0);
    const double l1 =  (u0 * u2 * u3) * 0.5;
    const double l2 = -(u0 * u1 * u3) * 0.5;
    const double l3 =  (u0 * u1 * u2) * (1.0 / 6.0);
    return l0 * arr[i0] + l1 * arr[i0 + 1] + l2 * arr[i0 + 2] + l3 * arr[i0 + 3];
}

struct CubicLogJet {
    double val = 0.0;
    double d2 = 0.0;
};

/* Evaluate g(s) and g''(s) from the 4-point cubic Lagrange stencil in x = ln(s) */
inline void eval_cubic_stencil_weights(
    double pos,
    size_t n,
    size_t& out_i0,
    double l[4],
    double dl[4],
    double ddl[4]) {
    const size_t idx = std::min(static_cast<size_t>(pos), n - 2);
    size_t i0 = (idx == 0) ? 0u : (idx - 1u);
    if (i0 + 3 >= n) i0 = n - 4;
    out_i0 = i0;
    const double u = pos - static_cast<double>(i0);
    const double u0 = u;
    const double u1 = u - 1.0;
    const double u2 = u - 2.0;
    const double u3 = u - 3.0;
    l[0] = -(u1 * u2 * u3) * (1.0 / 6.0);
    l[1] =  (u0 * u2 * u3) * 0.5;
    l[2] = -(u0 * u1 * u3) * 0.5;
    l[3] =  (u0 * u1 * u2) * (1.0 / 6.0);
    const double u2_3 = 3.0 * u * u;
    dl[0] = -(u2_3 - 12.0 * u + 11.0) * (1.0 / 6.0);
    dl[1] =  (u2_3 - 10.0 * u +  6.0) * 0.5;
    dl[2] = -(u2_3 -  8.0 * u +  3.0) * 0.5;
    dl[3] =  (u2_3 -  6.0 * u +  2.0) * (1.0 / 6.0);
    ddl[0] = -(u - 2.0);
    ddl[1] =  3.0 * u - 5.0;
    ddl[2] = -(3.0 * u - 4.0);
    ddl[3] =  u - 1.0;
}

inline CubicLogJet eval_jet_from_stencil(
    const double* arr,
    size_t i0,
    double inv_s,
    double inv_h,
    const double l[4],
    const double dl[4],
    const double ddl[4]) {
    const double y0 = arr[i0];
    const double y1 = arr[i0 + 1];
    const double y2 = arr[i0 + 2];
    const double y3 = arr[i0 + 3];
    const double val = l[0] * y0 + l[1] * y1 + l[2] * y2 + l[3] * y3;
    const double dp = dl[0] * y0 + dl[1] * y1 + dl[2] * y2 + dl[3] * y3;
    const double ddp = ddl[0] * y0 + ddl[1] * y1 + ddl[2] * y2 + ddl[3] * y3;
    const double d2 = (inv_h * inv_s * inv_s) * (inv_h * ddp - dp);
    return {val, d2};
}

SpeciesLowdinTable build_species_lowdin_table(
    const std::vector<double>& r_src,
    const std::vector<double>& v_src,
    const std::vector<double>& rho_src) {
    SpeciesLowdinTable tbl{};
    const size_t n = r_src.size();
    if (n < 2) return tbl;
    tbl.n = n;
    tbl.r0 = r_src.front();
    tbl.r_tail = r_src.back();
    tbl.inv_h = static_cast<double>(n - 1) / std::log(tbl.r_tail / tbl.r0);
    const bool has_v = (v_src.size() == n);
    const bool has_rho = (rho_src.size() == n);
    if (has_v) tbl.gv.resize(n, 0.0);
    if (has_rho) tbl.grho.resize(n, 0.0);
    if (has_v) tbl.fv.assign(n, 0.0);
    if (has_rho) tbl.frho.assign(n, 0.0);

    for (size_t i = 0; i < n; ++i) {
        if (has_v) tbl.gv[i] = r_src[i] * v_src[i];
        if (has_rho) tbl.grho[i] = rho_src[i] / r_src[i];
    }

    size_t last_sig = 0;
    bool any_sig = false;
    for (size_t i = n; i-- > 0;) {
        const bool sig_v = has_v && (std::abs(tbl.gv[i]) >= kTailVThresh);
        const bool sig_r = has_rho && (std::abs(rho_src[i]) >= kTailRhoThresh);
        if (sig_v || sig_r) {
            last_sig = i;
            any_sig = true;
            break;
        }
    }
    if (!any_sig) {
        tbl.r_eff_tail = 0.0;
    } else if (last_sig + 1 < n) {
        tbl.r_eff_tail = r_src[last_sig + 1];
    } else {
        tbl.r_eff_tail = tbl.r_tail;
    }

    /* Segment [0, r0] */
    {
        const double x1 = r_src[0];
        if (has_v) tbl.fv[0] = (x1 / 6.0) * (6.0 * tbl.gv[0]);
        if (has_rho) tbl.frho[0] = (x1 / 6.0) * (5.0 * tbl.grho[0]);
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        const double x0 = r_src[i];
        const double x1 = r_src[i + 1];
        const double xm = 0.5 * (x0 + x1);
        const double w = (x1 - x0) / 6.0;
        if (has_v) {
            const double gm = eval_cubic_log(tbl.gv.data(), n, tbl.r0, tbl.inv_h, xm, tbl.gv[0], 0.0);
            tbl.fv[i + 1] = tbl.fv[i] + w * (tbl.gv[i] + 4.0 * gm + tbl.gv[i + 1]);
        }
        if (has_rho) {
            const double gm = eval_cubic_log(tbl.grho.data(), n, tbl.r0, tbl.inv_h, xm, 0.0, 0.0);
            tbl.frho[i + 1] = tbl.frho[i] + w * (tbl.grho[i] + 4.0 * gm + tbl.grho[i + 1]);
        }
    }
    return tbl;
}

void lowdin_accumulate_from_table_n(
    const SpeciesLowdinTable& tbl,
    double d_bohr,
    const double* r_dst,
    size_t nr_dst,
    double* v_out,
    double* rho_out) {
    if (d_bohr <= 1e-12 || tbl.n < 2 || nr_dst == 0 || tbl.r_eff_tail <= 0.0) return;
    static constexpr double gx0 = 0.33998104358485626;
    static constexpr double gx1 = 0.86113631159405258;
    static constexpr double gw0 = 0.65214515486254614;
    static constexpr double gw1 = 0.34785484513745386;

    const size_t ns = tbl.n;
    const double r0 = tbl.r0;
    const double r_tail = tbl.r_tail;
    const double r_eff_tail = tbl.r_eff_tail;
    const double inv_h = tbl.inv_h;
    const double* gv = tbl.gv.data();
    const double* grho = tbl.grho.data();
    const double* fv = tbl.fv.data();
    const double* frho = tbl.frho.data();
    const double gv0 = gv[0];
    const double fv_tail = fv[ns - 1];
    const double frho_tail = frho[ns - 1];
    const double inv_2d = 0.5 / d_bohr;
    const double inv_d = 1.0 / d_bohr;
    /* Use 2-term Taylor expansion g(d) + (r^2/6)*g''(d) for inner-core points (1 log total per neighbor) */
    const double taylor_r_thresh = 0.025 * d_bohr;
    const double narrow_seg_thresh = 0.1 * std::max(1.0, d_bohr);

    const bool can_taylor = (ns >= 4 && d_bohr > r0 * 1.05 && d_bohr < r_tail);
    CubicLogJet jet_v{};
    CubicLogJet jet_r{};
    if (can_taylor) {
        const double pos_d = std::log(d_bohr / r0) * inv_h;
        size_t i0 = 0;
        double l[4], dl[4], ddl[4];
        eval_cubic_stencil_weights(pos_d, ns, i0, l, dl, ddl);
        jet_v = eval_jet_from_stencil(gv, i0, inv_d, inv_h, l, dl, ddl);
        jet_r = eval_jet_from_stencil(grho, i0, inv_d, inv_h, l, dl, ddl);
    }

    for (size_t i = 0; i < nr_dst; ++i) {
        const double r = r_dst[i];
        const double a = std::abs(d_bohr - r);
        if (a >= r_eff_tail) continue;
        const double b_raw = d_bohr + r;
        const double b = (b_raw < r_tail) ? b_raw : r_tail;
        if (b <= a) continue;

        if (can_taylor && b_raw < r_tail && r < taylor_r_thresh) {
            const double r2 = r * r;
            const double r2_over_6 = r2 * (1.0 / 6.0);
            const double avg_gv = jet_v.val + r2_over_6 * jet_v.d2;
            const double avg_gr = jet_r.val + r2_over_6 * jet_r.d2;
            v_out[i] += avg_gv * inv_d;
            rho_out[i] += (r2 * inv_d) * avg_gr;
        } else if ((b - a) <= narrow_seg_thresh) {
            const double mid = 0.5 * (a + b);
            const double half = 0.5 * (b - a);
            const double sum_gv =
                gw0 * (eval_cubic_log(gv, ns, r0, inv_h, mid - half * gx0, gv0, 0.0) +
                       eval_cubic_log(gv, ns, r0, inv_h, mid + half * gx0, gv0, 0.0)) +
                gw1 * (eval_cubic_log(gv, ns, r0, inv_h, mid - half * gx1, gv0, 0.0) +
                       eval_cubic_log(gv, ns, r0, inv_h, mid + half * gx1, gv0, 0.0));
            const double sum_gr =
                gw0 * (eval_cubic_log(grho, ns, r0, inv_h, mid - half * gx0, 0.0, 0.0) +
                       eval_cubic_log(grho, ns, r0, inv_h, mid + half * gx0, 0.0, 0.0)) +
                gw1 * (eval_cubic_log(grho, ns, r0, inv_h, mid - half * gx1, 0.0, 0.0) +
                       eval_cubic_log(grho, ns, r0, inv_h, mid + half * gx1, 0.0, 0.0));
            v_out[i] += (inv_2d / r) * (half * sum_gv);
            rho_out[i] += (r * inv_2d) * (half * sum_gr);
        } else {
            const double fv_b = (b_raw >= r_tail) ? fv_tail : eval_cubic_log(fv, ns, r0, inv_h, b, 0.0, fv_tail);
            const double fv_a = eval_cubic_log(fv, ns, r0, inv_h, a, 0.0, fv_tail);
            const double fr_b = (b_raw >= r_tail) ? frho_tail : eval_cubic_log(frho, ns, r0, inv_h, b, 0.0, frho_tail);
            const double fr_a = eval_cubic_log(frho, ns, r0, inv_h, a, 0.0, frho_tail);
            v_out[i] += (inv_2d / r) * (fv_b - fv_a);
            rho_out[i] += (r * inv_2d) * (fr_b - fr_a);
        }
    }
}

void lowdin_accumulate_single_from_table(
    const SpeciesLowdinTable& tbl,
    double d_bohr,
    const std::vector<double>& r_dst,
    bool is_rho_rad,
    std::vector<double>& out_add) {
    if (d_bohr <= 1e-12 || tbl.n < 2 || tbl.r_eff_tail <= 0.0) return;
    static constexpr double gx0 = 0.33998104358485626;
    static constexpr double gx1 = 0.86113631159405258;
    static constexpr double gw0 = 0.65214515486254614;
    static constexpr double gw1 = 0.34785484513745386;

    const size_t ns = tbl.n;
    const double r0 = tbl.r0;
    const double r_tail = tbl.r_tail;
    const double r_eff_tail = tbl.r_eff_tail;
    const double inv_h = tbl.inv_h;
    const double* g = is_rho_rad ? tbl.grho.data() : tbl.gv.data();
    const double* f = is_rho_rad ? tbl.frho.data() : tbl.fv.data();
    const double zero_g = is_rho_rad ? 0.0 : g[0];
    const double f_tail = f[ns - 1];
    const double inv_2d = 0.5 / d_bohr;
    const double inv_d = 1.0 / d_bohr;
    const double taylor_r_thresh = 0.025 * d_bohr;
    const double narrow_seg_thresh = 0.1 * std::max(1.0, d_bohr);

    const bool can_taylor = (ns >= 4 && d_bohr > r0 * 1.05 && d_bohr < r_tail);
    CubicLogJet jet{};
    if (can_taylor) {
        const double pos_d = std::log(d_bohr / r0) * inv_h;
        size_t i0 = 0;
        double l[4], dl[4], ddl[4];
        eval_cubic_stencil_weights(pos_d, ns, i0, l, dl, ddl);
        jet = eval_jet_from_stencil(g, i0, inv_d, inv_h, l, dl, ddl);
    }

    for (size_t i = 0; i < r_dst.size(); ++i) {
        const double r = r_dst[i];
        const double a = std::abs(d_bohr - r);
        if (a >= r_eff_tail) continue;
        const double b_raw = d_bohr + r;
        const double b = (b_raw < r_tail) ? b_raw : r_tail;
        if (b <= a) continue;

        double avg_val = 0.0;
        if (can_taylor && b_raw < r_tail && r < taylor_r_thresh) {
            const double r2 = r * r;
            const double avg_g = jet.val + (r2 * (1.0 / 6.0)) * jet.d2;
            avg_val = is_rho_rad ? ((r2 * inv_d) * avg_g) : (avg_g * inv_d);
        } else if ((b - a) <= narrow_seg_thresh) {
            const double mid = 0.5 * (a + b);
            const double half = 0.5 * (b - a);
            const double sum_g =
                gw0 * (eval_cubic_log(g, ns, r0, inv_h, mid - half * gx0, zero_g, 0.0) +
                       eval_cubic_log(g, ns, r0, inv_h, mid + half * gx0, zero_g, 0.0)) +
                gw1 * (eval_cubic_log(g, ns, r0, inv_h, mid - half * gx1, zero_g, 0.0) +
                       eval_cubic_log(g, ns, r0, inv_h, mid + half * gx1, zero_g, 0.0));
            avg_val = is_rho_rad
                ? ((r * inv_2d) * (half * sum_g))
                : ((inv_2d / r) * (half * sum_g));
        } else {
            const double f_b = (b_raw >= r_tail) ? f_tail : eval_cubic_log(f, ns, r0, inv_h, b, 0.0, f_tail);
            const double f_a = eval_cubic_log(f, ns, r0, inv_h, a, 0.0, f_tail);
            avg_val = is_rho_rad
                ? ((r * inv_2d) * (f_b - f_a))
                : ((inv_2d / r) * (f_b - f_a));
        }
        out_add[i] += avg_val;
    }
}

void gemm_fp64_rowmajor(
    size_t m,
    size_t n,
    size_t k,
    const double* a_ptr,
    size_t lda,
    const double* b_ptr,
    size_t ldb,
    double* c_ptr,
    size_t ldc) {
#ifdef TARIS_HAS_OPENBLAS
    cblas_dgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        static_cast<blasint>(m),
        static_cast<blasint>(n),
        static_cast<blasint>(k),
        1.0,
        a_ptr, static_cast<blasint>(lda),
        b_ptr, static_cast<blasint>(ldb),
        0.0,
        c_ptr, static_cast<blasint>(ldc));
#else
    for (size_t i = 0; i < m; ++i) {
        double* ci = c_ptr + i * ldc;
        std::fill_n(ci, n, 0.0);
        const double* ai = a_ptr + i * lda;
        for (size_t kk = 0; kk < k; ++kk) {
            const double w = ai[kk];
            if (w == 0.0) continue;
            const double* bk = b_ptr + kk * ldb;
            for (size_t j = 0; j < n; ++j) {
                ci[j] += w * bk[j];
            }
        }
    }
#endif
}

struct SpeciesRep {
    int z = 0;
    bool charge_relaxation = false;
    double ionicity = 0.0;
    std::string core_hole;
    double ch_frac = 1.0;
};

struct RadialGridGroup {
    const std::vector<double>* r_grid = nullptr;
    std::vector<size_t> pids;
    size_t nr_need_max = 0;
};

}  // namespace

void lowdin_spherical_average(
    const std::vector<double>& r_src,
    const std::vector<double>& f_src,
    double d_bohr,
    const std::vector<double>& r_dst,
    bool is_rho_rad,
    std::vector<double>& out_add) {
    if (d_bohr <= 1e-12 || r_src.empty() || f_src.size() != r_src.size()) {
        return;
    }
    out_add.resize(r_dst.size(), 0.0);
    const bool log_spaced = is_uniform_log_grid(r_src);
    if (log_spaced && r_dst.size() > 16 && r_src.size() >= 2) {
        static const std::vector<double> kEmpty;
        const SpeciesLowdinTable tbl = is_rho_rad
            ? build_species_lowdin_table(r_src, kEmpty, f_src)
            : build_species_lowdin_table(r_src, f_src, kEmpty);
        lowdin_accumulate_single_from_table(tbl, d_bohr, r_dst, is_rho_rad, out_add);
        for (size_t i = 0; i < r_dst.size(); ++i) {
            if (r_dst[i] == 0.0 && !is_rho_rad && d_bohr < r_src.back()) {
                out_add[i] += eval_g_on_log_grid(r_src, f_src, false, d_bohr) / d_bohr;
            }
        }
        return;
    }
    const double r_tail = r_src.back();
    const double inv_2d = 0.5 / d_bohr;

    for (size_t i = 0; i < r_dst.size(); ++i) {
        const double r = r_dst[i];
        if (r == 0.0) {
            if (!is_rho_rad && d_bohr < r_tail) {
                const double g_d = log_spaced
                    ? eval_g_on_log_grid(r_src, f_src, false, d_bohr)
                    : eval_g_general(r_src, f_src, false, d_bohr);
                out_add[i] += g_d / d_bohr;
            }
            continue;
        }
        const double a = std::abs(d_bohr - r);
        if (a >= r_tail) continue;
        const double b = d_bohr + r;
        const double integral = integrate_segment(r_src, f_src, a, b, is_rho_rad, log_spaced);
        if (is_rho_rad) {
            out_add[i] += r * inv_2d * integral;
        } else {
            out_add[i] += (inv_2d / r) * integral;
        }
    }
}

MuffinTinModel build_muffintin_model(
    const std::vector<SiteSpec>& sites,
    XcType xc,
    double radius_overlapping,
    double hydrogen_radius_bohr,
    double alpha_xalpha,
    int* out_err) {
    return build_muffintin_model_ex(
        sites, xc, radius_overlapping, hydrogen_radius_bohr, alpha_xalpha,
        0 /* Cpu */, 0 /* Fp64 */, nullptr, nullptr, nullptr, nullptr, out_err);
}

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
    int mt_mode,
    bool use_prototypes,
    double proto_tol_bohr) {
    if (out_backend_used) *out_backend_used = 0;
    if (out_precision_used) *out_precision_used = precision;
    if (out_gpu_ms) *out_gpu_ms = 0.0;
    if (out_peak_vram_mb) *out_peak_vram_mb = 0.0;
    MuffinTinModel model{};
    if (sites.empty()) {
        if (out_err) *out_err = 1;
        return model;
    }

    const size_t nat = sites.size();
    model.xc = xc;
    model.alpha_xalpha = alpha_xalpha;
    model.radius_overlapping = radius_overlapping;
    model.hydrogen_radius_bohr = hydrogen_radius_bohr;

    if (!std::isfinite(radius_overlapping) || radius_overlapping <= -1.0 ||
        !std::isfinite(hydrogen_radius_bohr) ||
        !std::isfinite(alpha_xalpha) || alpha_xalpha < 0.0 ||
        !std::isfinite(proto_tol_bohr)) {
        if (out_err) *out_err = 1;
        return {};
    }

    for (size_t i = 0; i < nat; ++i) {
        if (!std::isfinite(sites[i].x_bohr) || !std::isfinite(sites[i].y_bohr) ||
            !std::isfinite(sites[i].z_bohr) || !std::isfinite(sites[i].ionicity) ||
            !std::isfinite(sites[i].core_hole_fraction) ||
            !std::isfinite(sites[i].r_mt_override_bohr) ||
            !std::isfinite(sites[i].overlap_override)) {
            if (out_err) *out_err = 1;
            return {};
        }
        if (sites[i].overlap_override >= -1.0 && sites[i].overlap_override < 0.0) {
            /* Negative overlap_override is the documented sentinel for "unset" */
        } else if (sites[i].overlap_override < -1.0) {
            if (out_err) *out_err = 1;
            return {};
        }
        if (sites[i].z == 0 && (sites[i].is_absorber || !sites[i].core_hole.empty())) {
            if (out_err) *out_err = 8;
            return {};
        }
    }

    /* 1. Pairwise distances (Bohr): dense N x N for small clusters (nat <= 512),
     *    or O(N) 3D spatial cell-list CSR (r_cut = 25.0 Bohr) for large clusters
     *    so 10,000+ atoms require ~10 MB instead of 800 MB.
     *    Ref: Hockney & Eastwood, Computer Simulation Using Particles (1988). */
    const bool use_cell_list = (nat > 512);
    constexpr double kCellCutoffBohr = 25.0;
    std::vector<double> dist;
    std::vector<size_t> nbr_ptr;
    std::vector<size_t> nbr_idx;
    std::vector<double> nbr_dist;
    std::vector<double> nn_dist(nat, 1e9);
    std::vector<double> real_nn_dist(nat, 1e9);

    if (!use_cell_list) {
        dist.assign(nat * nat, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nat >= 64)
#endif
        for (size_t i = 0; i < nat; ++i) {
            const double xi = sites[i].x_bohr;
            const double yi = sites[i].y_bohr;
            const double zi = sites[i].z_bohr;
            double* dist_row = dist.data() + i * nat;
            double nn_i = 1e9;
            double real_nn_i = 1e9;
            for (size_t j = 0; j < nat; ++j) {
                if (i == j) {
                    dist_row[j] = 0.0;
                    continue;
                }
                const double dx = xi - sites[j].x_bohr;
                const double dy = yi - sites[j].y_bohr;
                const double dz = zi - sites[j].z_bohr;
                const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
                dist_row[j] = d;
                if (d > 1e-8) {
                    if (d < nn_i) nn_i = d;
                    if (sites[j].z > 0 && d < real_nn_i) real_nn_i = d;
                }
            }
            nn_dist[i] = nn_i;
            real_nn_dist[i] = real_nn_i;
        }
    } else {
        double xmin = sites[0].x_bohr, ymin = sites[0].y_bohr, zmin = sites[0].z_bohr;
        double xmax = xmin, ymax = ymin, zmax = zmin;
        for (size_t i = 1; i < nat; ++i) {
            xmin = std::min(xmin, sites[i].x_bohr); xmax = std::max(xmax, sites[i].x_bohr);
            ymin = std::min(ymin, sites[i].y_bohr); ymax = std::max(ymax, sites[i].y_bohr);
            zmin = std::min(zmin, sites[i].z_bohr); zmax = std::max(zmax, sites[i].z_bohr);
        }
        const double cell_sz = kCellCutoffBohr;
        const double inv_cell = 1.0 / cell_sz;
        const long long nx = std::max<long long>(1, static_cast<long long>((xmax - xmin) * inv_cell) + 1);
        const long long ny = std::max<long long>(1, static_cast<long long>((ymax - ymin) * inv_cell) + 1);
        const long long nz = std::max<long long>(1, static_cast<long long>((zmax - zmin) * inv_cell) + 1);
        const double rcut2 = kCellCutoffBohr * kCellCutoffBohr;

        auto cell_hash = [](long long ix, long long iy, long long iz) -> uint64_t {
            uint64_t h = static_cast<uint64_t>(ix) * 73856093ULL
                       ^ static_cast<uint64_t>(iy) * 19349663ULL
                       ^ static_cast<uint64_t>(iz) * 83492791ULL;
            return h;
        };
        std::unordered_map<uint64_t, std::vector<size_t>> cells;
        cells.reserve(std::min<size_t>(nat * 2, static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz) + 1));
        std::vector<long long> cx(nat), cy(nat), cz(nat);
        for (size_t i = 0; i < nat; ++i) {
            cx[i] = static_cast<long long>(std::floor((sites[i].x_bohr - xmin) * inv_cell));
            cy[i] = static_cast<long long>(std::floor((sites[i].y_bohr - ymin) * inv_cell));
            cz[i] = static_cast<long long>(std::floor((sites[i].z_bohr - zmin) * inv_cell));
            cells[cell_hash(cx[i], cy[i], cz[i])].push_back(i);
        }

        std::vector<std::vector<std::pair<size_t, double>>> adj(nat);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32)
#endif
        for (size_t i = 0; i < nat; ++i) {
            const double xi = sites[i].x_bohr;
            const double yi = sites[i].y_bohr;
            const double zi = sites[i].z_bohr;
            double nn_i = 1e9;
            double real_nn_i = 1e9;
            auto& row = adj[i];
            for (long long dx_c = -1; dx_c <= 1; ++dx_c) {
                const long long qx = cx[i] + dx_c;
                if (qx < 0 || qx >= nx) continue;
                for (long long dy_c = -1; dy_c <= 1; ++dy_c) {
                    const long long qy = cy[i] + dy_c;
                    if (qy < 0 || qy >= ny) continue;
                    for (long long dz_c = -1; dz_c <= 1; ++dz_c) {
                        const long long qz = cz[i] + dz_c;
                        if (qz < 0 || qz >= nz) continue;
                        auto it = cells.find(cell_hash(qx, qy, qz));
                        if (it == cells.end()) continue;
                        for (size_t j : it->second) {
                            if (i == j) continue;
                            const double dx = xi - sites[j].x_bohr;
                            const double dy = yi - sites[j].y_bohr;
                            const double dz = zi - sites[j].z_bohr;
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 > rcut2) continue;
                            const double d = std::sqrt(d2);
                            row.push_back({j, d});
                            if (d > 1e-8) {
                                if (d < nn_i) nn_i = d;
                                if (sites[j].z > 0 && d < real_nn_i) real_nn_i = d;
                            }
                        }
                    }
                }
            }
            nn_dist[i] = nn_i;
            real_nn_dist[i] = real_nn_i;
        }
        nbr_ptr.assign(nat + 1, 0);
        for (size_t i = 0; i < nat; ++i) nbr_ptr[i + 1] = nbr_ptr[i] + adj[i].size();
        const size_t total_nbr = nbr_ptr.back();
        nbr_idx.resize(total_nbr);
        nbr_dist.resize(total_nbr);
        for (size_t i = 0; i < nat; ++i) {
            size_t p = nbr_ptr[i];
            for (const auto& pr : adj[i]) {
                nbr_idx[p] = pr.first;
                nbr_dist[p] = pr.second;
                ++p;
            }
        }
    }

    auto for_each_nbr = [&](size_t i, auto&& fn) {
        if (!use_cell_list) {
            const double* drow = dist.data() + i * nat;
            for (size_t j = 0; j < nat; ++j) {
                if (j == i) continue;
                fn(j, drow[j]);
            }
        } else {
            for (size_t p = nbr_ptr[i]; p < nbr_ptr[i + 1]; ++p) {
                fn(nbr_idx[p], nbr_dist[p]);
            }
        }
    };

    /* 2. Collect unique electronic species and solve Dirac-Slater atomic SCF in parallel */
    using SpeciesKey = std::tuple<int, bool, double, std::string, long long>;
    std::map<SpeciesKey, int> sp_map;
    std::vector<SpeciesRep> unique_species;
    std::vector<int> site_species(nat, 0);
    for (size_t i = 0; i < nat; ++i) {
        const double ch_frac = sites[i].is_absorber ? sites[i].core_hole_fraction : 1.0;
        const std::string ch_str = sites[i].is_absorber ? sites[i].core_hole : std::string("");
        const SpeciesKey key{
            sites[i].z,
            sites[i].charge_relaxation && sites[i].is_absorber,
            sites[i].ionicity,
            ch_str,
            std::llround(ch_frac * 1e6)
        };
        auto it = sp_map.find(key);
        if (it == sp_map.end()) {
            const int sp_idx = static_cast<int>(unique_species.size());
            sp_map[key] = sp_idx;
            unique_species.push_back(SpeciesRep{
                sites[i].z,
                sites[i].charge_relaxation,
                sites[i].ionicity,
                ch_str,
                ch_frac
            });
            site_species[i] = sp_idx;
        } else {
            site_species[i] = it->second;
        }
    }

    const size_t n_species = unique_species.size();
    model.species_atoms.resize(n_species);
    std::vector<int> sp_errs(n_species, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(n_species > 1)
#endif
    for (size_t sp = 0; sp < n_species; ++sp) {
        const auto& rep = unique_species[sp];
        const char* hole_ptr = rep.core_hole.empty() ? nullptr : rep.core_hole.c_str();
        int sp_err = 0;
        model.species_atoms[sp] = atomic::solve_atomic_scf(
            rep.z,
            hole_ptr,
            rep.charge_relaxation,
            rep.ionicity,
            true, /* always compute Dirac-Slater reference species density/Coulomb */
            alpha_xalpha,
            &sp_err,
            rep.ch_frac);
        sp_errs[sp] = sp_err;
    }
    for (size_t sp = 0; sp < n_species; ++sp) {
        if (sp_errs[sp] != 0) {
            if (out_err) *out_err = 10 + sp_errs[sp];
            return {};
        }
    }

    /* 3. Determine muffin-tin and Wigner-Seitz radii per site (Pass 1: real atoms, Pass 2: Z=0 empty spheres) */
    std::vector<double> r_mt_site(nat, 2.5);
    std::vector<double> r_ws_site(nat, 2.5);
    size_t n_real = 0;
    for (size_t i = 0; i < nat; ++i) {
        if (sites[i].z > 0) ++n_real;
    }

    auto resolve_eff_overlap = [&](size_t idx, double r_touch_val, double nn_ref) -> double {
        if (sites[idx].overlap_override >= 0.0) {
            return sites[idx].overlap_override;
        }
        if (mt_mode == 1 /* Touching */) {
            return 0.0;
        }
        if (mt_mode == 2 /* AFOLP */) {
            if (sites[idx].z == 0) {
                return 0.10;
            }
            if (sites[idx].z == 1 && hydrogen_radius_bohr > 0.0) {
                return 0.0;
            }
            const double r_ws_target = 0.56 * nn_ref;
            return std::clamp(r_ws_target / std::max(1e-6, r_touch_val) - 1.0, 0.0, 0.15);
        }
        return radius_overlapping;
    };

    /* Pass 1: real atoms (Z > 0) using only real-atom neighbor distances so empty spheres never shrink real radii */
    for (size_t i = 0; i < nat; ++i) {
        if (sites[i].z == 0) continue;
        if (n_real <= 1 || real_nn_dist[i] > 1e8) {
            const double r0 = (sites[i].r_mt_override_bohr > 0.0)
                              ? sites[i].r_mt_override_bohr
                              : ((sites[i].z == 1 && hydrogen_radius_bohr > 0.0) ? hydrogen_radius_bohr : 2.5);
            r_mt_site[i] = r0;
            r_ws_site[i] = 1.2 * r0;
        } else {
            double r_touch = 0.5 * real_nn_dist[i];
            if (sites[i].z == 1 && hydrogen_radius_bohr > 0.0) {
                r_touch = std::min(r_touch, hydrogen_radius_bohr);
            }
            if (sites[i].r_mt_override_bohr > 0.0) {
                r_mt_site[i] = sites[i].r_mt_override_bohr;
            } else {
                const double eff_ov = resolve_eff_overlap(i, r_touch, real_nn_dist[i]);
                r_mt_site[i] = r_touch * (1.0 + eff_ov);
            }
            r_ws_site[i] = std::max(r_mt_site[i] * 1.15, 0.56 * real_nn_dist[i]);
        }
    }

    /* Pass 2: empty spheres (Z == 0) sized to touching void clearance against Pass-1 real spheres */
    for (size_t i = 0; i < nat; ++i) {
        if (sites[i].z != 0) continue;
        if (sites[i].r_mt_override_bohr > 0.0) {
            r_mt_site[i] = sites[i].r_mt_override_bohr;
        } else {
            double r_touch_es = 1e9;
            for_each_nbr(i, [&](size_t j, double d) {
                if (sites[j].z > 0) {
                    r_touch_es = std::min(r_touch_es, d - r_mt_site[j]);
                } else {
                    r_touch_es = std::min(r_touch_es, 0.5 * d);
                }
            });
            if (r_touch_es > 1e8) r_touch_es = 2.0;
            r_touch_es = std::clamp(r_touch_es, 0.25, 4.5);
            const double eff_ov = resolve_eff_overlap(i, r_touch_es, 2.0 * r_touch_es);
            r_mt_site[i] = r_touch_es * (1.0 + eff_ov);
        }
        r_ws_site[i] = r_mt_site[i] * 1.08;
    }

    /* 4. Symmetry-equivalent prototype deduplication by (species, sorted neighbor-shell distances & Z) */
    model.site_z.resize(nat, 0);
    model.site_x_bohr.resize(nat, 0.0);
    model.site_y_bohr.resize(nat, 0.0);
    model.site_z_bohr.resize(nat, 0.0);
    for (size_t i = 0; i < nat; ++i) {
        model.site_z[i] = sites[i].z;
        model.site_x_bohr[i] = sites[i].x_bohr;
        model.site_y_bohr[i] = sites[i].y_bohr;
        model.site_z_bohr[i] = sites[i].z_bohr;
    }
    std::vector<int> proto_rep_site;
    model.atom_to_proto.resize(nat, 0);

    if (!use_prototypes) {
        proto_rep_site.reserve(nat);
        for (size_t i = 0; i < nat; ++i) {
            proto_rep_site.push_back(static_cast<int>(i));
            model.atom_to_proto[i] = static_cast<int>(i);
        }
    } else {
        const double inv_tol = 1.0 / std::max(1e-8, proto_tol_bohr);
        const double inv_rmt_tol = 10.0 * inv_tol;
        std::vector<std::vector<std::pair<int, long long>>> nbr_sigs(nat);
        std::vector<long long> rmt_bins(nat, 0);
        std::vector<uint64_t> sig_hashes(nat, 0);

        auto hash_combine = [](uint64_t h, uint64_t v) -> uint64_t {
            v += 0x9e3779b97f4a7c15ULL;
            v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
            v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
            v = v ^ (v >> 31);
            return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        };

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nat >= 32)
#endif
        for (size_t i = 0; i < nat; ++i) {
            auto& nbr_sig = nbr_sigs[i];
            nbr_sig.reserve(use_cell_list ? std::min<size_t>(nbr_ptr[i + 1] - nbr_ptr[i], 512) : std::min<size_t>(nat, 512));
            for_each_nbr(i, [&](size_t j, double d) {
                if (d <= 25.0) {
                    nbr_sig.push_back({sites[j].z, std::llround(d * inv_tol)});
                }
            });
            std::sort(nbr_sig.begin(), nbr_sig.end());
            const long long rb = std::llround(r_mt_site[i] * inv_rmt_tol);
            rmt_bins[i] = rb;

            uint64_t h = 0;
            h = hash_combine(h, static_cast<uint64_t>(site_species[i]));
            h = hash_combine(h, static_cast<uint64_t>(sites[i].is_absorber ? 1 : 0));
            h = hash_combine(h, static_cast<uint64_t>(rb));
            h = hash_combine(h, static_cast<uint64_t>(nbr_sig.size()));
            for (const auto& p : nbr_sig) {
                h = hash_combine(h, static_cast<uint64_t>(p.first));
                h = hash_combine(h, static_cast<uint64_t>(p.second));
            }
            sig_hashes[i] = h;
        }

        std::unordered_map<uint64_t, std::vector<int>> buckets;
        buckets.reserve(nat * 2);
        for (size_t i = 0; i < nat; ++i) {
            auto& bucket = buckets[sig_hashes[i]];
            int matched_pid = -1;
            for (int cand_pid : bucket) {
                const size_t rep = static_cast<size_t>(proto_rep_site[static_cast<size_t>(cand_pid)]);
                if (site_species[rep] == site_species[i] &&
                    sites[rep].is_absorber == sites[i].is_absorber &&
                    rmt_bins[rep] == rmt_bins[i] &&
                    nbr_sigs[rep] == nbr_sigs[i]) {
                    matched_pid = cand_pid;
                    break;
                }
            }
            if (matched_pid < 0) {
                const int pid = static_cast<int>(proto_rep_site.size());
                proto_rep_site.push_back(static_cast<int>(i));
                bucket.push_back(pid);
                model.atom_to_proto[i] = pid;
            } else {
                model.atom_to_proto[i] = matched_pid;
            }
        }
    }

    /* Count multiplicity of each prototype across the cluster */
    std::vector<int> proto_mult(proto_rep_site.size(), 0);
    for (int pid : model.atom_to_proto) {
        ++proto_mult[static_cast<size_t>(pid)];
    }

    /* 5. Mattheiss superposition for each unique prototype (CPU OpenMP or Consumer CUDA sm_86 GPU) */
    const size_t n_proto = proto_rep_site.size();
    model.prototypes.resize(n_proto);
    std::vector<double> p_dvol(n_proto, 0.0);
    std::vector<double> p_vint(n_proto, 0.0);
    std::vector<double> p_qint(n_proto, 0.0);

    bool use_gpu = false;
    if (backend == 1 /* Gpu */) {
        if (!taris::gpu::is_available()) {
            if (out_err) *out_err = 90;
            return {};
        }
        use_gpu = true;
    } else if (backend == 2 /* Auto */) {
        use_gpu = !use_cell_list && taris::gpu::is_available() && (n_proto * nat >= 500);
    }

    for (size_t pid = 0; pid < n_proto; ++pid) {
        const size_t rep = static_cast<size_t>(proto_rep_site[pid]);
        const int sp_idx = site_species[rep];
        const auto& at_self = model.species_atoms[static_cast<size_t>(sp_idx)];
        PrototypePotential& pot = model.prototypes[pid];
        pot.proto_index = static_cast<int>(pid);
        pot.z = sites[rep].z;
        pot.is_absorber = sites[rep].is_absorber;
        pot.species_index = sp_idx;
        pot.r_mt_bohr = r_mt_site[rep];
        pot.r_ws_bohr = r_ws_site[rep];
        if (mt_mode == 3 /* NormanCharge */ && pot.z > 0 && real_nn_dist[rep] < 1e8) {
            /* Expand WS cutoff before Step 5 so CPU and GPU superpose rho_rad to the same radius */
            pot.r_ws_bohr = std::max(pot.r_ws_bohr, 0.90 * real_nn_dist[rep] + 0.6);
        }
        pot.r = at_self.r;
        pot.rho_rad = at_self.rho_rad;
        pot.v_coul_ry = at_self.v_coul_ry;
    }

    if (use_gpu && !use_cell_list) {
        std::vector<std::vector<double>> dist_vv(nat, std::vector<double>(nat, 0.0));
        for (size_t i = 0; i < nat; ++i) {
            std::copy_n(dist.data() + i * nat, nat, dist_vv[i].begin());
        }
        taris::gpu::GpuTelemetry tel{};
        const int grc = taris::gpu::lowdin_superpose_gpu(
            model.species_atoms, site_species, proto_rep_site, dist_vv, precision, model.prototypes, &tel);
        if (grc != 0) {
            if (out_err) *out_err = grc;
            return {};
        }
        if (out_backend_used) *out_backend_used = 1;
        if (out_precision_used) *out_precision_used = tel.precision_used;
        if (out_gpu_ms) *out_gpu_ms = tel.mt_gpu_ms;
        if (out_peak_vram_mb) *out_peak_vram_mb = tel.peak_vram_mb;
    } else {
        /* Precompute O(1) cumulative antiderivative tables and r_eff_tail once per species */
        std::vector<SpeciesLowdinTable> sp_tables(n_species);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(n_species > 1)
#endif
        for (size_t sp = 0; sp < n_species; ++sp) {
            const auto& at = model.species_atoms[sp];
            sp_tables[sp] = build_species_lowdin_table(at.r, at.v_coul_ry, at.rho_rad);
        }

        /* Restrict radial accumulation to r <= max(r_ws, r_mt)*1.1 + 0.3 (+1 safety node) */
        std::vector<size_t> proto_nr_need(n_proto, 0);
        for (size_t pid = 0; pid < n_proto; ++pid) {
            const auto& pot = model.prototypes[pid];
            const double r_cut = std::max(pot.r_ws_bohr, pot.r_mt_bohr) * 1.1 + 0.3;
            size_t nr_need = 0;
            while (nr_need < pot.r.size() && pot.r[nr_need] <= r_cut) {
                ++nr_need;
            }
            proto_nr_need[pid] = std::min(pot.r.size(), std::max<size_t>(nr_need + 1, 2));
        }

        /* Group prototypes sharing an identical target radial grid for W x B GEMM Mattheiss */
        std::vector<RadialGridGroup> groups;
        for (size_t pid = 0; pid < n_proto; ++pid) {
            const auto& r_vec = model.prototypes[pid].r;
            size_t g_idx = groups.size();
            for (size_t k = 0; k < groups.size(); ++k) {
                const auto& ref_r = *groups[k].r_grid;
                if (ref_r.size() == r_vec.size() &&
                    ref_r.front() == r_vec.front() &&
                    ref_r.back() == r_vec.back() &&
                    std::equal(ref_r.begin(), ref_r.end(), r_vec.begin())) {
                    g_idx = k;
                    break;
                }
            }
            if (g_idx == groups.size()) {
                groups.push_back(RadialGridGroup{&r_vec, {}, 0});
            }
            groups[g_idx].pids.push_back(pid);
            groups[g_idx].nr_need_max = std::max(groups[g_idx].nr_need_max, proto_nr_need[pid]);
        }

        constexpr size_t kGemmMinNg = 8;
        constexpr size_t kGemmMinEdges = 256;
        constexpr size_t kBasisNodes = 192;

        for (const auto& grp : groups) {
            const size_t ng = grp.pids.size();
            const size_t nr_need = grp.nr_need_max;
            const auto& r_dst = *grp.r_grid;
            const double r_max_need = (nr_need > 0 && nr_need <= r_dst.size()) ? r_dst[nr_need - 1] : 0.0;
            if (nr_need == 0) continue;

            if (ng < kGemmMinNg) {
                /* Direct Lowdin path for small prototype counts */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(ng > 1)
#endif
                for (size_t g = 0; g < ng; ++g) {
                    const size_t pid = grp.pids[g];
                    const size_t rep = static_cast<size_t>(proto_rep_site[pid]);
                    const size_t nr_p = proto_nr_need[pid];
                    const double r_p_max = r_dst[nr_p - 1];
                    auto& pot = model.prototypes[pid];
                    for_each_nbr(rep, [&](size_t j, double d) {
                        if (sites[j].z == 0) return;
                        const auto& tbl = sp_tables[static_cast<size_t>(site_species[j])];
                        const double d_cut = std::min(25.0, r_p_max + tbl.r_eff_tail);
                        if (d > d_cut) return;
                        lowdin_accumulate_from_table_n(
                            tbl, d, r_dst.data(), nr_p, pot.v_coul_ry.data(), pot.rho_rad.data());
                    });
                }
                continue;
            }

            /* Fast distance-grid FP64 W x B Mattheiss per neighbor species */
            const size_t two_nr = 2 * nr_need;
            std::vector<double> W;
            std::vector<double> B;
            std::vector<double> C;

            for (size_t sp_j = 0; sp_j < n_species; ++sp_j) {
                const auto& tbl = sp_tables[sp_j];
                if (tbl.r_eff_tail <= 0.0) continue;

                const double d_cut = std::min(25.0, r_max_need + tbl.r_eff_tail);
                const double d_safe_min = r_max_need * 1.05;

                double d_min = std::numeric_limits<double>::max();
                double d_max = 0.0;
                size_t n_smooth = 0;
                std::vector<std::pair<size_t, double>> close_edges;

                for (size_t g = 0; g < ng; ++g) {
                    const size_t rep = static_cast<size_t>(proto_rep_site[grp.pids[g]]);
                    for_each_nbr(rep, [&](size_t j, double d) {
                        if (sites[j].z == 0 || static_cast<size_t>(site_species[j]) != sp_j) {
                            return;
                        }
                        if (d <= 1e-12 || d > d_cut) return;
                        if (d <= d_safe_min) {
                            close_edges.push_back({g, d});
                        } else {
                            if (d < d_min) d_min = d;
                            if (d > d_max) d_max = d;
                            ++n_smooth;
                        }
                    });
                }

                const bool worth_gemm =
                    (n_smooth >= kGemmMinEdges) &&
                    (n_smooth >= 4 * ng) &&
                    (d_max >= d_min);
                if (worth_gemm) {
                    const bool single_dist = (d_max <= d_min * (1.0 + 1e-12));
                    const size_t M = single_dist ? 1u : ((d_max <= d_min * 1.0001) ? 4u : kBasisNodes);
                    const double inv_hd = single_dist
                        ? 0.0
                        : (static_cast<double>(M - 1) / std::log(d_max / d_min));

                    B.assign(M * two_nr, 0.0);
                    const double log_d0 = std::log(d_min);
                    const double hd = single_dist ? 0.0 : (1.0 / inv_hd);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(M >= 8)
#endif
                    for (size_t m = 0; m < M; ++m) {
                        const double dm = single_dist
                            ? d_min
                            : ((m + 1 == M) ? d_max : std::exp(log_d0 + static_cast<double>(m) * hd));
                        double* b_row = B.data() + m * two_nr;
                        lowdin_accumulate_from_table_n(
                            tbl, dm, r_dst.data(), nr_need, b_row, b_row + nr_need);
                    }

                    W.assign(ng * M, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ng >= 8)
#endif
                    for (size_t g = 0; g < ng; ++g) {
                        const size_t rep = static_cast<size_t>(proto_rep_site[grp.pids[g]]);
                        double* w_row = W.data() + g * M;
                        for_each_nbr(rep, [&](size_t j, double d) {
                            if (sites[j].z == 0 || static_cast<size_t>(site_species[j]) != sp_j) {
                                return;
                            }
                            if (d <= d_safe_min || d > d_cut) return;
                            if (single_dist) {
                                w_row[0] += 1.0;
                            } else if (M >= 6) {
                                /* 6-point quintic Lagrange in ln(d) hits O(h^6) accuracy (<= ~1e-7) with M=192 */
                                const double pos = std::clamp(
                                    std::log(d / d_min) * inv_hd, 0.0, static_cast<double>(M - 1));
                                const size_t idx = std::min(static_cast<size_t>(pos), M - 2);
                                size_t i0 = (idx >= 2u) ? (idx - 2u) : 0u;
                                if (i0 + 5 >= M) i0 = M - 6;
                                const double u0 = pos - static_cast<double>(i0);
                                const double u1 = u0 - 1.0;
                                const double u2 = u0 - 2.0;
                                const double u3 = u0 - 3.0;
                                const double u4 = u0 - 4.0;
                                const double u5 = u0 - 5.0;
                                const double p01 = u0 * u1;
                                const double p23 = u2 * u3;
                                const double p45 = u4 * u5;
                                w_row[i0 + 0] += -(u1 * p23 * p45) * (1.0 / 120.0);
                                w_row[i0 + 1] +=  (u0 * p23 * p45) * (1.0 / 24.0);
                                w_row[i0 + 2] += -(p01 * u3 * p45) * (1.0 / 12.0);
                                w_row[i0 + 3] +=  (p01 * u2 * p45) * (1.0 / 12.0);
                                w_row[i0 + 4] += -(p01 * p23 * u5) * (1.0 / 24.0);
                                w_row[i0 + 5] +=  (p01 * p23 * u4) * (1.0 / 120.0);
                            } else {
                                const double pos = std::clamp(
                                    std::log(d / d_min) * inv_hd, 0.0, static_cast<double>(M - 1));
                                const size_t idx = std::min(static_cast<size_t>(pos), M - 2);
                                size_t i0 = (idx == 0) ? 0u : (idx - 1u);
                                if (i0 + 3 >= M) i0 = M - 4;
                                const double u0 = pos - static_cast<double>(i0);
                                const double u1 = u0 - 1.0;
                                const double u2 = u0 - 2.0;
                                const double u3 = u0 - 3.0;
                                w_row[i0 + 0] += -(u1 * u2 * u3) * (1.0 / 6.0);
                                w_row[i0 + 1] +=  (u0 * u2 * u3) * 0.5;
                                w_row[i0 + 2] += -(u0 * u1 * u3) * 0.5;
                                w_row[i0 + 3] +=  (u0 * u1 * u2) * (1.0 / 6.0);
                            }
                        });
                    }

                    C.resize(ng * two_nr);
                    size_t n_thr = 1;
#ifdef _OPENMP
                    n_thr = static_cast<size_t>(std::max(1, omp_get_max_threads()));
#endif
                    const size_t row_block = std::max<size_t>(1, (ng + n_thr - 1) / n_thr);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ng >= 16 && n_thr > 1)
#endif
                    for (size_t g0 = 0; g0 < ng; g0 += row_block) {
#if defined(TARIS_HAS_OPENBLAS) && defined(TARIS_OPENBLAS_HEADER_OPENBLAS)
                        const int prev_blas_thr = openblas_set_num_threads_local(1);
#endif
                        const size_t rows = std::min(row_block, ng - g0);
                        gemm_fp64_rowmajor(
                            rows, two_nr, M,
                            W.data() + g0 * M, M,
                            B.data(), two_nr,
                            C.data() + g0 * two_nr, two_nr);
#if defined(TARIS_HAS_OPENBLAS) && defined(TARIS_OPENBLAS_HEADER_OPENBLAS)
                        openblas_set_num_threads_local(prev_blas_thr);
#endif
                    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ng >= 16)
#endif
                    for (size_t g = 0; g < ng; ++g) {
                        const size_t pid = grp.pids[g];
                        const size_t nr_p = proto_nr_need[pid];
                        const double* c_row = C.data() + g * two_nr;
                        double* v_dst = model.prototypes[pid].v_coul_ry.data();
                        double* r_dst_rho = model.prototypes[pid].rho_rad.data();
                        for (size_t k = 0; k < nr_p; ++k) {
                            v_dst[k] += c_row[k];
                            r_dst_rho[k] += c_row[nr_need + k];
                        }
                    }

                    /* Apply any close/overlapping edges (d <= 1.05 * r_max_need) directly */
                    for (const auto& edge : close_edges) {
                        const size_t pid = grp.pids[edge.first];
                        const size_t nr_p = proto_nr_need[pid];
                        auto& pot = model.prototypes[pid];
                        lowdin_accumulate_from_table_n(
                            tbl, edge.second, r_dst.data(), nr_p, pot.v_coul_ry.data(), pot.rho_rad.data());
                    }
                } else {
                    /* Direct Lowdin fallback when smooth edge count does not justify basis construction */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(ng > 1)
#endif
                    for (size_t g = 0; g < ng; ++g) {
                        const size_t pid = grp.pids[g];
                        const size_t rep = static_cast<size_t>(proto_rep_site[pid]);
                        const size_t nr_p = proto_nr_need[pid];
                        const double r_p_max = r_dst[nr_p - 1];
                        const double d_cut_p = std::min(25.0, r_p_max + tbl.r_eff_tail);
                        auto& pot = model.prototypes[pid];
                        for_each_nbr(rep, [&](size_t j, double d) {
                            if (sites[j].z == 0 || static_cast<size_t>(site_species[j]) != sp_j) {
                                return;
                            }
                            if (d <= 1e-12 || d > d_cut_p) return;
                            lowdin_accumulate_from_table_n(
                                tbl, d, r_dst.data(), nr_p, pot.v_coul_ry.data(), pot.rho_rad.data());
                        });
                    }
                }
            }
        }
    }

    /* Opt-in charge-proportional Norman radii (mt_mode == 3 / TARIS_MT_NORMAN_CHARGE).
     * Leaves mt_mode == 0, 1, 2 bit-for-bit untouched. Strictly permutation-invariant
     * via min over all real neighbors and matched CPU/GPU radial cutoffs. */
    if (mt_mode == 3 /* NormanCharge */) {
        std::vector<double> r_norman(n_proto, 2.5);
        for (size_t pid = 0; pid < n_proto; ++pid) {
            const auto& pot = model.prototypes[pid];
            if (pot.z <= 0 || pot.r.size() < 2) {
                r_norman[pid] = pot.r_mt_bohr;
                continue;
            }
            const double target_q = static_cast<double>(pot.z);
            const double r_max_hi = pot.r.back();
            double q_acc = 0.0;
            double rn = std::clamp(pot.r_mt_bohr, 0.5 * pot.r_mt_bohr, r_max_hi);
            bool found = false;
            for (size_t k = 0; k + 1 < pot.r.size(); ++k) {
                const double r0 = pot.r[k];
                const double r1 = pot.r[k + 1];
                if (r0 <= 0.0 || r1 <= r0) continue;
                const double du = std::log(r1 / r0);
                const double g0 = pot.rho_rad[k] * r0;
                const double g1 = pot.rho_rad[k + 1] * r1;
                const double dq = 0.5 * (g0 + g1) * du;
                if (q_acc + dq >= target_q && dq > 1e-30) {
                    const double frac = std::clamp((target_q - q_acc) / dq, 0.0, 1.0);
                    rn = r0 * std::exp(frac * du);
                    found = true;
                    break;
                }
                q_acc += dq;
            }
            if (!found) rn = r_max_hi;
            r_norman[pid] = std::clamp(rn, 0.5 * pot.r_mt_bohr, r_max_hi);
        }

        for (size_t i = 0; i < nat; ++i) {
            if (sites[i].z <= 0) continue;
            if (sites[i].r_mt_override_bohr > 0.0) continue;
            if (sites[i].z == 1 && hydrogen_radius_bohr > 0.0) continue;
            if (n_real <= 1 || real_nn_dist[i] >= 1e8) continue;
            const double rn_i = std::max(1e-6, r_norman[static_cast<size_t>(model.atom_to_proto[i])]);
            double r_touch = 1e9;
            for_each_nbr(i, [&](size_t j, double d) {
                if (sites[j].z <= 0 || d <= 1e-8) return;
                const double rn_j = r_norman[static_cast<size_t>(model.atom_to_proto[j])];
                r_touch = std::min(r_touch, d / (1.0 + rn_j / rn_i));
            });
            r_touch = std::clamp(r_touch, 0.25 * real_nn_dist[i], 0.75 * real_nn_dist[i]);
            const double eff_ov = resolve_eff_overlap(i, r_touch, real_nn_dist[i]);
            r_mt_site[i] = r_touch * (1.0 + eff_ov);
            r_ws_site[i] = std::max(r_mt_site[i] * 1.05, rn_i);
        }

        for (size_t i = 0; i < nat; ++i) {
            if (sites[i].z != 0 || sites[i].r_mt_override_bohr > 0.0) continue;
            double r_touch_es = 1e9;
            for_each_nbr(i, [&](size_t j, double d) {
                if (sites[j].z > 0) r_touch_es = std::min(r_touch_es, d - r_mt_site[j]);
                else r_touch_es = std::min(r_touch_es, 0.5 * d);
            });
            if (r_touch_es > 1e8) r_touch_es = 2.0;
            r_touch_es = std::clamp(r_touch_es, 0.25, 4.5);
            const double eff_ov = resolve_eff_overlap(i, r_touch_es, 2.0 * r_touch_es);
            r_mt_site[i] = r_touch_es * (1.0 + eff_ov);
            r_ws_site[i] = r_mt_site[i] * 1.08;
        }

        for (size_t pid = 0; pid < n_proto; ++pid) {
            const size_t rep = static_cast<size_t>(proto_rep_site[pid]);
            auto& pot = model.prototypes[pid];
            pot.r_mt_bohr = r_mt_site[rep];
            pot.r_ws_bohr = std::min(r_ws_site[rep], pot.r.back());
        }
    }

    /* Accumulate interstitial [R_MT, R_WS] averages for V_0 and rho_int */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(n_proto > 1)
#endif
    for (size_t pid = 0; pid < n_proto; ++pid) {
        const auto& pot = model.prototypes[pid];
        const double rm = pot.r_mt_bohr;
        const double rw = std::max(pot.r_ws_bohr, rm + 0.05);
        const double dvol = (4.0 * kPi / 3.0) * (rw * rw * rw - rm * rm * rm);
        const double mult = static_cast<double>(proto_mult[pid]);

        std::vector<double> r2_v(pot.r.size());
        for (size_t k = 0; k < pot.r.size(); ++k) {
            r2_v[k] = 4.0 * kPi * pot.r[k] * pot.r[k] * pot.v_coul_ry[k];
        }
        const double vint = loggrid_integrate_f(pot.r, r2_v, rm, rw);
        const double qint = loggrid_integrate_f(pot.r, pot.rho_rad, rm, rw);

        p_dvol[pid] = mult * dvol;
        p_vint[pid] = mult * vint;
        p_qint[pid] = mult * qint;
    }

    double v_ws_excess_vol = 0.0;
    double v_inter_int = 0.0;
    double q_inter_int = 0.0;
    for (size_t pid = 0; pid < n_proto; ++pid) {
        v_ws_excess_vol += p_dvol[pid];
        v_inter_int += p_vint[pid];
        q_inter_int += p_qint[pid];
    }

    const double vcon_raw = (v_ws_excess_vol > 1e-12) ? (v_inter_int / v_ws_excess_vol) : 0.0;
    const double rocon = std::max(1e-7, (v_ws_excess_vol > 1e-12) ? (q_inter_int / v_ws_excess_vol) : 1e-3);
    model.rho_int = rocon;
    model.rs_int = std::cbrt(3.0 / (4.0 * kPi * rocon));

    double vx_int_re = 0.0;
    eval_exchange_correlation(XcType::XAlphaReal, model.rs_int, 0.0, alpha_xalpha, &vx_int_re, nullptr);
    model.v_cons_ry = vcon_raw + vx_int_re;

    for (auto& p : model.prototypes) {
        p.v0_coul_plus_x_ry = model.v_cons_ry;
    }

    if (xc == XcType::XAlphaReal) {
        model.ef_tr_ry = 0.5 * model.v_cons_ry;
    } else {
        const double kf_int = std::cbrt(3.0 * kPi * kPi * rocon);
        model.ef_tr_ry = model.v_cons_ry + kf_int * (kf_int - 2.16 / kPi);
    }

    if (out_err) *out_err = 0;
    return model;
}

}  // namespace taris::mt
