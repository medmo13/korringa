#include "taris/muffintin.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace taris::mt {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kOneThird = 1.0 / 3.0;
constexpr double kEtaSmall = 1.0e-5;

struct HlKernelParams {
    double wp2;
    double xk;
    double e_half;
    double eta2;
};

double f1_kernel(double x, const HlKernelParams& p) {
    const double yi = 1.0 / x;
    const double yi2 = yi * yi;
    const double wq = std::sqrt(p.wp2 + kOneThird * yi2 + 0.25 * yi2 * yi2);
    const double t1 = 0.5 * (p.xk + yi) * (p.xk + yi) - p.e_half + wq;
    const double t2 = 0.5 * (p.xk - yi) * (p.xk - yi) - p.e_half + wq;
    const double ratio = (t1 * t1 + p.eta2) / (t2 * t2 + p.eta2);
    return 0.5 * std::log(ratio) * yi / wq;
}

double f2_kernel(double x, const HlKernelParams& p) {
    const double x2 = x * x;
    const double wq = std::sqrt(p.wp2 + kOneThird * x2 + 0.25 * x2 * x2);
    const double t1 = 0.5 - p.e_half - wq;
    const double t2 = 0.5 * (p.xk - x) * (p.xk - x) - p.e_half - wq;
    const double t3 = t2 + 2.0 * wq;
    const double t4 = 0.5 - p.e_half + wq;
    const double ratio =
        ((t1 * t1 + p.eta2) * (t3 * t3 + p.eta2)) /
        ((t2 * t2 + p.eta2) * (t4 * t4 + p.eta2));
    return 0.5 * std::log(ratio) / (wq * x);
}

double f3_kernel(double x, const HlKernelParams& p) {
    const double x2 = x * x;
    const double wq = std::sqrt(p.wp2 + kOneThird * x2 + 0.25 * x2 * x2);
    const double t1 = 0.5 * (p.xk + x) * (p.xk + x) - p.e_half + wq;
    const double t2 = 0.5 * (p.xk - x) * (p.xk - x) - p.e_half + wq;
    const double ratio = (t1 * t1 + p.eta2) / (t2 * t2 + p.eta2);
    return 0.5 * std::log(ratio) / (wq * x);
}

template <typename Fn>
double adaptive_gauss8_16(Fn&& fn, double a, double b, const HlKernelParams& p, double tol = 1e-8) {
    /* Symmetric 8-point and 16-point Gauss-Legendre positive abscissae/weights on [-1, 1] */
    static constexpr double kW8[4] = {
        0.10122853629037626, 0.22238103445337447, 0.31370664587788729, 0.36268378337836198
    };
    static constexpr double kX8[4] = {
        0.96028985649753623, 0.79666647741362674, 0.52553240991632899, 0.18343464249564980
    };
    static constexpr double kW16[8] = {
        0.02715245941175409, 0.06225352393864789, 0.09515851168249278, 0.12462897125553387,
        0.14959598881657673, 0.16915651939500254, 0.18260341504492359, 0.18945061045506850
    };
    static constexpr double kX16[8] = {
        0.98940093499164993, 0.94457502307323258, 0.86563120238783174, 0.75540440835500303,
        0.61787624440264375, 0.45801677765722739, 0.28160355077925891, 0.09501250983763744
    };

    if (std::abs(b - a) < 1e-15) return 0.0;
    const double min_sub = 1e-11 * std::abs(b - a);
    double acc = 0.0;

    auto eval_rec = [&](auto& self, double lo, double hi, int depth) -> double {
        const double mid = 0.5 * (lo + hi);
        const double half = 0.5 * (hi - lo);
        double s8 = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double dx = half * kX8[i];
            s8 += kW8[i] * (fn(mid + dx, p) + fn(mid - dx, p));
        }
        s8 *= half;

        double s16 = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double dx = half * kX16[i];
            s16 += kW16[i] * (fn(mid + dx, p) + fn(mid - dx, p));
        }
        s16 *= half;

        if (!std::isfinite(s16 - s8) || !std::isfinite(s16) ||
            std::abs(s16 - s8) <= tol * (1.0 + std::abs(s16)) ||
            depth >= 24 || std::abs(half) <= min_sub) {
            return s16;
        }
        return self(self, lo, mid, depth + 1) + self(self, mid, hi, depth + 1);
    };

    acc = eval_rec(eval_rec, a, b, 0);
    return acc;
}

template <typename Fn>
double integrate_split_graded(
    Fn&& fn,
    double a,
    double b,
    const HlKernelParams& p,
    const double* peaks,
    int n_peaks,
    double tol = 1e-8) {
    if (b <= a) return 0.0;

    /* Collect sorted unique split points inside (a, b) with peak flags */
    double pts[12];
    bool is_pk[12];
    int n_pts = 0;
    pts[n_pts] = a;
    is_pk[n_pts] = false;
    ++n_pts;

    double inner[8];
    int n_inner = 0;
    for (int i = 0; i < n_peaks && n_inner < 8; ++i) {
        if (peaks[i] > a + 1e-14 && peaks[i] < b - 1e-14) {
            inner[n_inner++] = peaks[i];
        }
    }
    for (int i = 1; i < n_inner; ++i) {
        const double key = inner[i];
        int j = i - 1;
        while (j >= 0 && inner[j] > key) {
            inner[j + 1] = inner[j];
            --j;
        }
        inner[j + 1] = key;
    }
    for (int i = 0; i < n_inner; ++i) {
        if (inner[i] - pts[n_pts - 1] > 1e-14) {
            pts[n_pts] = inner[i];
            is_pk[n_pts] = true;
            ++n_pts;
        }
    }
    pts[n_pts] = b;
    is_pk[n_pts] = false;
    ++n_pts;

    double tot = 0.0;
    for (int i = 0; i + 1 < n_pts; ++i) {
        const double u = pts[i];
        const double v = pts[i + 1];
        if (v - u < 1e-15) continue;
        const bool lp = is_pk[i];
        const bool rp = is_pk[i + 1];
        if (lp && rp) {
            const double mid = 0.5 * (u + v);
            const double L = mid - u;
            const double R = v - mid;
            auto gl = [&](double t, const HlKernelParams& pp) {
                const double t2 = t * t;
                return fn(u + L * t2 * t, pp) * (3.0 * L * t2);
            };
            auto gr = [&](double t, const HlKernelParams& pp) {
                const double t2 = t * t;
                return fn(v - R * t2 * t, pp) * (3.0 * R * t2);
            };
            tot += adaptive_gauss8_16(gl, 0.0, 1.0, p, tol);
            tot += adaptive_gauss8_16(gr, 0.0, 1.0, p, tol);
        } else if (lp) {
            const double L = v - u;
            auto gl = [&](double t, const HlKernelParams& pp) {
                const double t2 = t * t;
                return fn(u + L * t2 * t, pp) * (3.0 * L * t2);
            };
            tot += adaptive_gauss8_16(gl, 0.0, 1.0, p, tol);
        } else if (rp) {
            const double R = v - u;
            auto gr = [&](double t, const HlKernelParams& pp) {
                const double t2 = t * t;
                return fn(v - R * t2 * t, pp) * (3.0 * R * t2);
            };
            tot += adaptive_gauss8_16(gr, 0.0, 1.0, p, tol);
        } else {
            tot += adaptive_gauss8_16(fn, u, v, p, tol);
        }
    }
    return tot;
}

int find_hl_log_peaks(double wp2, double xk, double out_peaks[6]) {
    int n_pk = 0;
    /* 1. Exact roots of t3 = 0.5*x^2 - xk*x + wq = 0 => x^3 - A*x^2 + C = 0 */
    const double A = (xk * xk - kOneThird) / xk;
    const double C = wp2 / xk;
    if (A > 0.0) {
        const double xm = (2.0 / 3.0) * A;
        const double val_m = xm * xm * (xm - A) + C;
        if (val_m <= 0.0) {
            const double p = -(A * A) * kOneThird;
            const double q = C - 2.0 * (A * A * A) / 27.0;
            const double rad = std::sqrt(std::max(0.0, -p * kOneThird));
            if (rad > 0.0) {
                const double cos_arg = std::clamp(-q / (2.0 * rad * rad * rad), -1.0, 1.0);
                const double phi = std::acos(cos_arg);
                for (int k = 0; k < 3; ++k) {
                    const double r = A * kOneThird + 2.0 * rad * std::cos((phi - 2.0 * kPi * k) * kOneThird);
                    if (r > 1e-12 && r < 2.0 * xk && n_pk < 6) {
                        out_peaks[n_pk++] = r;
                    }
                }
            }
        } else if (xm > 1e-12 && xm < 2.0 * xk && n_pk < 6) {
            out_peaks[n_pk++] = xm;
        }
    }
    /* 2. Exact root of t4 = 0.5 - 0.5*xk^2 + wq = 0 */
    const double tmp = 0.5 * (xk * xk - 1.0);
    const double rhs2 = tmp * tmp;
    if (rhs2 > wp2) {
        const double disc = (kOneThird * kOneThird) - (wp2 - rhs2);
        if (disc >= 0.0) {
            const double u = (-kOneThird + std::sqrt(disc)) * 2.0;
            if (u > 0.0 && n_pk < 6) {
                out_peaks[n_pk++] = std::sqrt(u);
            }
        }
    }
    /* 3. Small-x plasmon scale wp for f3 when wp << xk */
    const double wp = std::sqrt(wp2);
    if (wp < 0.5 * xk && wp > 1e-12 && n_pk < 6) {
        out_peaks[n_pk++] = wp;
    }
    return n_pk;
}

double hl_xk_minus_xkl(double rs, double e_above_ef_ry) {
    const double alpha_hl = std::cbrt(4.0 / (9.0 * kPi));
    const double sqrt3 = std::sqrt(3.0);
    const double ef = 1.0 / ((alpha_hl * rs) * (alpha_hl * rs));
    const double xk = (e_above_ef_ry <= 0.0) ? 1.0 : std::sqrt(1.0 + e_above_ef_ry / ef);
    const double wp2 = 4.0 * alpha_hl * rs / (3.0 * kPi);
    constexpr double ts2 = 729.0;
    constexpr double t2 = 32.0;
    double xkl = 0.0;
    if (wp2 < t2 / ts2) {
        const double c1 = ts2 * wp2 / 16.0;
        const double phi = std::acos(std::clamp(1.0 - c1, -1.0, 1.0));
        const double phit = phi * kOneThird;
        xkl = 1.0 + (2.0 / 9.0) * (-1.0 + std::cos(phit) + sqrt3 * std::sin(phit));
    } else {
        const double q = (16.0 - ts2 * wp2) / 54.0;
        const double del = (ts2 * wp2 - t2) * wp2 / 4.0;
        const double srdel = std::sqrt(std::max(0.0, del));
        const double v2 = -q - srdel;
        const double v1 = -q + srdel;
        xkl = 7.0 / 9.0 + kOneThird * (
            std::pow(std::max(0.0, v1), kOneThird) +
            std::copysign(std::pow(std::abs(v2), kOneThird), v2));
    }
    return xk - xkl;
}

template <typename Fn>
void fit_chebyshev(Fn&& fn, double a, double b, int n, double* out_c) {
    double ys[HlEnergyTable::kMaxCoeffs];
    double thetas[HlEnergyTable::kMaxCoeffs];
    const double mid = 0.5 * (a + b);
    const double half = 0.5 * (b - a);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel() && n >= 8)
#endif
    for (int k = 0; k < n; ++k) {
        const double th = (2.0 * k + 1.0) * kPi / (2.0 * n);
        thetas[k] = th;
        ys[k] = fn(mid + half * std::cos(th));
    }
    const double scale = 2.0 / static_cast<double>(n);
    for (int j = 0; j < n; ++j) {
        double sum = 0.0;
        for (int k = 0; k < n; ++k) {
            sum += ys[k] * std::cos(static_cast<double>(j) * thetas[k]);
        }
        out_c[j] = scale * sum;
    }
    out_c[0] *= 0.5;
}

double eval_chebyshev(const double* c, int n, double a, double b, double x) {
    const double t = std::clamp((2.0 * x - (a + b)) / (b - a), -1.0, 1.0);
    double b1 = 0.0;
    double b2 = 0.0;
    for (int j = n - 1; j >= 1; --j) {
        const double b0 = 2.0 * t * b1 - b2 + c[j];
        b2 = b1;
        b1 = b0;
    }
    return t * b1 - b2 + c[0];
}

double eval_dirac_hara_real(double rs, double e_above_ef_ry) {
    const double alpha_hl = std::cbrt(4.0 / (9.0 * kPi));
    const double kf = 1.0 / (alpha_hl * rs);
    const double ef = kf * kf;
    const double eta = (e_above_ef_ry <= 0.0) ? 1.0 : std::sqrt(1.0 + e_above_ef_ry / ef);

    double bracket;
    if (std::abs(eta - 1.0) < 1e-7) {
        const double d = eta - 1.0;
        bracket = 0.5 + 0.5 * d * std::log(0.5 * std::max(std::abs(d), 1e-15));
    } else if (eta < 1e-5) {
        bracket = 1.0 - (eta * eta) / 3.0;
    } else {
        bracket = 0.5 + ((1.0 - eta * eta) / (4.0 * eta)) * std::log(std::abs((1.0 + eta) / (1.0 - eta)));
    }
    return -(4.0 * kf / kPi) * bracket;
}

void eval_hl_real_and_imag(
    double rs,
    double e_above_ef_ry,
    bool need_re,
    bool need_im,
    double* out_re,
    double* out_im) {
    const double alpha_hl = std::cbrt(4.0 / (9.0 * kPi));
    const double sqrt3 = std::sqrt(3.0);
    const double ef = 1.0 / ((alpha_hl * rs) * (alpha_hl * rs));
    const double eps = (e_above_ef_ry <= 0.0) ? 0.0 : (e_above_ef_ry / ef);
    const double xk = (eps <= 0.0) ? 1.0 : std::sqrt(1.0 + eps);
    const double xkm_safe = (eps <= 0.0) ? 0.0 : (eps / (xk + 1.0));
    const double wp2 = 4.0 * alpha_hl * rs / (3.0 * kPi);
    const double wp = std::sqrt(wp2);
    const double xk2 = xk * xk;

    if (need_re) {
        const double eta2 = kEtaSmall * kEtaSmall;
        const double xkp = xk + 1.0;
        const double xkm = xkm_safe;
        const double xkpi = 1.0 / xkp;
        const double flg = std::log((xkp + eta2) / (std::max(1e-14, xkm) + eta2));
        const double edxc = (-(xkm * xkp) / xk) * 0.5 * flg;
        const double vedx = 1.5 * wp2 * (1.0 + edxc);

        const HlKernelParams hp{wp2, xk, 0.5 * xk2, eta2};
        double peaks_x[6];
        const int n_pk = find_hl_log_peaks(wp2, xk, peaks_x);
        double peaks_f1[6];
        int n_pk1 = 0;
        for (int i = 0; i < n_pk; ++i) {
            if (peaks_x[i] > 1e-12) peaks_f1[n_pk1++] = 1.0 / peaks_x[i];
        }
        double vsex = 0.0;
        double vch = 0.0;
        if (xkp > xkm) {
            vsex = 0.75 * wp2 * wp2 / xk *
                   integrate_split_graded(f2_kernel, std::max(xkm, 1e-12), xkp, hp, peaks_x, n_pk);
        }
        const double vch1 = integrate_split_graded(f3_kernel, 1e-12, xkp, hp, peaks_x, n_pk);
        const double vch2 = integrate_split_graded(f1_kernel, 1e-12, xkpi, hp, peaks_f1, n_pk1);
        vch = 0.75 * wp2 * wp2 / xk * (vch1 + vch2);
        *out_re = -ef * (vedx + vsex + vch);
    }

    if (need_im) {
        constexpr double ts2 = 729.0;
        constexpr double t2 = 32.0;
        double xkl = 0.0;
        if (wp2 < t2 / ts2) {
            const double c1 = ts2 * wp2 / 16.0;
            const double phi = std::acos(std::clamp(1.0 - c1, -1.0, 1.0));
            const double phit = phi * kOneThird;
            xkl = 1.0 + (2.0 / 9.0) * (-1.0 + std::cos(phit) + sqrt3 * std::sin(phit));
        } else {
            const double q = (16.0 - ts2 * wp2) / 54.0;
            const double del = (ts2 * wp2 - t2) * wp2 / 4.0;
            const double srdel = std::sqrt(std::max(0.0, del));
            const double v2 = -q - srdel;
            const double v1 = -q + srdel;
            xkl = 7.0 / 9.0 + kOneThird * (
                std::pow(std::max(0.0, v1), kOneThird) +
                std::copysign(std::pow(std::abs(v2), kOneThird), v2));
        }

        if (xk <= xkl) {
            *out_im = 0.0;
        } else {
            const double rad_m2 = 4.0 / 9.0 - 4.0 * wp2 + (xk2 - 1.0) * (xk2 - 1.0);
            const double xm2 = -2.0 * kOneThird + std::sqrt(std::max(0.0, rad_m2));
            const double denom = 2.0 * (xk2 - kOneThird) * (xk2 - kOneThird) * (xk2 - kOneThird);
            if (denom <= 1e-15 || xm2 <= 0.0) {
                *out_im = 0.0;
            } else {
                const double c1 = (27.0 * xk2 * wp2) / denom;
                const double phi = std::acos(std::clamp(1.0 - c1, -1.0, 1.0));
                const double phit = kOneThird * phi;
                const double xk1 = (1.0 - std::cos(phit) + sqrt3 * std::sin(phit)) *
                                   (xk2 - kOneThird) / (3.0 * xk);
                const double xk12 = xk1 * xk1;
                const double an = xm2 * (xk12 * (1.0 - 3.0 * wp) + 6.0 * wp * (wp + xk * xk1));
                const double ad = xk12 * (xm2 + 3.0 * wp * (xk2 - 1.0 + 2.0 * wp));
                if (an > 0.0 && ad > 0.0 && an > ad) {
                    *out_im = ef * (3.0 * kPi / 8.0 * (wp * wp * wp) / xk * std::log(an / ad));
                } else {
                    *out_im = 0.0;
                }
            }
        }
    }
}

}  // namespace

double eval_hl_imag_analytic(double rs, double e_above_ef_ry) {
    const double rs_safe = std::max(rs, 1e-6);
    double im = 0.0;
    eval_hl_real_and_imag(rs_safe, e_above_ef_ry, false, true, nullptr, &im);
    return im;
}

HlEnergyTable build_hl_energy_table(double e_above_ef_ry, double rs_min, double rs_max) {
    HlEnergyTable tbl{};
    tbl.e_above_ef_ry = e_above_ef_ry;
    tbl.rs_min = std::max(1e-6, rs_min * 0.98);
    tbl.rs_max = std::max(tbl.rs_min * 1.01, rs_max * 1.02);
    tbl.u_min = std::log(tbl.rs_min);
    tbl.u_max = std::log(tbl.rs_max);

    auto eval_exact_u = [&](double u) -> double {
        double re = 0.0;
        eval_hl_real_and_imag(std::exp(u), e_above_ef_ry, true, false, &re, nullptr);
        return re;
    };

    /* Locate plasmon-threshold cusp rs_c where xk(rs, E) == xkl(wp(rs)) */
    const double f_lo = hl_xk_minus_xkl(tbl.rs_min, e_above_ef_ry);
    const double f_hi = hl_xk_minus_xkl(tbl.rs_max, e_above_ef_ry);
    if (f_lo * f_hi < 0.0) {
        double a = tbl.u_min;
        double b = tbl.u_max;
        double fa = f_lo;
        for (int it = 0; it < 52; ++it) {
            const double m = 0.5 * (a + b);
            const double fm = hl_xk_minus_xkl(std::exp(m), e_above_ef_ry);
            if ((fa <= 0.0 && fm <= 0.0) || (fa >= 0.0 && fm >= 0.0)) {
                a = m;
                fa = fm;
            } else {
                b = m;
            }
        }
        tbl.has_cusp = true;
        tbl.u_cusp = 0.5 * (a + b);
        tbl.n_left = 36;
        tbl.n_right = 36;
        tbl.s_left_max = std::sqrt(std::max(0.0, tbl.u_cusp - tbl.u_min));
        tbl.s_right_max = std::sqrt(std::max(0.0, tbl.u_max - tbl.u_cusp));
        const double uc = tbl.u_cusp;
        fit_chebyshev([&](double s) { return eval_exact_u(uc - s * s); }, 0.0, tbl.s_left_max, tbl.n_left, tbl.c_left);
        fit_chebyshev([&](double s) { return eval_exact_u(uc + s * s); }, 0.0, tbl.s_right_max, tbl.n_right, tbl.c_right);
    } else {
        tbl.has_cusp = false;
        tbl.n_left = 48;
        fit_chebyshev(eval_exact_u, tbl.u_min, tbl.u_max, tbl.n_left, tbl.c_left);
    }
    return tbl;
}

double eval_hl_real_fast(const HlEnergyTable& tbl, double rs) {
    const double rs_safe = std::max(rs, 1e-6);
    if (rs_safe < tbl.rs_min || rs_safe > tbl.rs_max) {
        double re = 0.0;
        eval_hl_real_and_imag(rs_safe, tbl.e_above_ef_ry, true, false, &re, nullptr);
        return re;
    }
    const double u = std::log(rs_safe);
    if (!tbl.has_cusp) {
        return eval_chebyshev(tbl.c_left, tbl.n_left, tbl.u_min, tbl.u_max, u);
    }
    if (u <= tbl.u_cusp) {
        return eval_chebyshev(tbl.c_left, tbl.n_left, 0.0, tbl.s_left_max, std::sqrt(std::max(0.0, tbl.u_cusp - u)));
    }
    return eval_chebyshev(tbl.c_right, tbl.n_right, 0.0, tbl.s_right_max, std::sqrt(std::max(0.0, u - tbl.u_cusp)));
}

void eval_exchange_correlation(
    XcType xc,
    double rs,
    double e_above_ef_ry,
    double alpha_xalpha,
    double* out_re_ry,
    double* out_im_mag_ry) {
    if (!std::isfinite(rs) || !std::isfinite(e_above_ef_ry) || !std::isfinite(alpha_xalpha)) {
        if (out_re_ry) *out_re_ry = std::numeric_limits<double>::quiet_NaN();
        if (out_im_mag_ry) *out_im_mag_ry = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    const double rs_safe = std::max(rs, 1e-6);
    double re = 0.0;
    double im = 0.0;

    switch (xc) {
        case XcType::XAlphaReal: {
            const double alpha_hl = std::cbrt(4.0 / (9.0 * kPi));
            const double kf = 1.0 / (alpha_hl * rs_safe);
            re = -(3.0 * alpha_xalpha / kPi) * kf;
            im = 0.0;
            break;
        }
        case XcType::DiracHaraReal: {
            re = eval_dirac_hara_real(rs_safe, e_above_ef_ry);
            im = 0.0;
            break;
        }
        case XcType::DiracHaraComplex: {
            re = eval_dirac_hara_real(rs_safe, e_above_ef_ry);
            eval_hl_real_and_imag(rs_safe, e_above_ef_ry, false, true, &re, &im);
            /* Preserve Dirac-Hara real part above */
            re = eval_dirac_hara_real(rs_safe, e_above_ef_ry);
            break;
        }
        case XcType::HedinLundqvistReal: {
            eval_hl_real_and_imag(rs_safe, e_above_ef_ry, true, false, &re, &im);
            break;
        }
        case XcType::HedinLundqvistComplex: {
            eval_hl_real_and_imag(rs_safe, e_above_ef_ry, true, true, &re, &im);
            break;
        }
        case XcType::MpseComplex:
        case XcType::MpseReal:
        case XcType::PennComplex: {
            /* Standalone pointwise fallback when called without a PoleSet handle:
             * evaluates exact single-pole HL correlation at local r_s (real-only for MpseReal). */
            eval_hl_real_and_imag(rs_safe, e_above_ef_ry, true, xc != XcType::MpseReal, &re, &im);
            break;
        }
    }

    if (out_re_ry) *out_re_ry = re;
    if (out_im_mag_ry) *out_im_mag_ry = im;
}

}  // namespace taris::mt
