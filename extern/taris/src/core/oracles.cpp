#include "taris/taris.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace taris::detail {

int spherical_bessel_jy_impl(
    double x, int lmax, double* out_j, double* out_y, double* out_dj, double* out_dy);

/**
 * Evaluate modified spherical Bessel log-derivative x * i_l'(x) / i_l(x)
 * via downward continued fraction for repulsive interior barrier (q2 < 0).
 */
double mod_bessel_log_deriv(double x, int l) {
    /* For i_l(x), ratio r_l = i_{l+1}(x) / i_l(x) satisfies:
     *   i_{l-1} - i_{l+1} = (2l+1)/x * i_l  =>  r_{l-1} = 1 / ((2l+1)/x + r_l)
     * and x * i_l'(x)/i_l(x) = l + x * i_{l+1}(x)/i_l(x).
     */
    double r = 0.0;
    const int m_start = l + 60 + static_cast<int>(x);
    for (int m = m_start; m >= l + 1; --m) {
        r = 1.0 / (static_cast<double>(2 * m + 1) / x + r);
    }
    return static_cast<double>(l) + x * r;
}

int square_well_phase_shifts_impl(
    double k_au,
    double v_well_ry,
    double radius_bohr,
    int lmax,
    double* out_delta) {
    if (!std::isfinite(k_au) || k_au <= 0.0 || !std::isfinite(v_well_ry) ||
        !std::isfinite(radius_bohr) || radius_bohr <= 0.0 || lmax < 0 || lmax > 64 || !out_delta) {
        return 1;
    }

    const size_t n = static_cast<size_t>(lmax + 1);
    std::vector<double> j_ext(n), y_ext(n), dj_ext(n), dy_ext(n);
    const double x_ext = k_au * radius_bohr;
    if (spherical_bessel_jy_impl(x_ext, lmax, j_ext.data(), y_ext.data(), dj_ext.data(), dy_ext.data()) != 0) {
        return 2;
    }

    const double q2 = k_au * k_au - v_well_ry;
    if (q2 > 1e-18) {
        const double q = std::sqrt(q2);
        const double x_in = q * radius_bohr;
        std::vector<double> j_in(n), y_in(n), dj_in(n), dy_in(n);
        if (spherical_bessel_jy_impl(x_in, lmax, j_in.data(), y_in.data(), dj_in.data(), dy_in.data()) != 0) {
            return 3;
        }
        for (int l = 0; l <= lmax; ++l) {
            /* Match radial logarithmic derivative r * R'(r) / R(r) without dividing by j_in[l]:
             *   tan(delta) = (x_ext * dj_ext * j_in - x_in * dj_in * j_ext)
             *              / (x_ext * dy_ext * j_in - x_in * dj_in * y_ext)
             */
            const double num = x_ext * dj_ext[l] * j_in[l] - x_in * dj_in[l] * j_ext[l];
            const double den = x_ext * dy_ext[l] * j_in[l] - x_in * dj_in[l] * y_ext[l];
            out_delta[l] = std::atan2(num, den);
        }
    } else if (q2 < -1e-18) {
        const double kappa = std::sqrt(-q2);
        const double x_in = kappa * radius_bohr;
        for (int l = 0; l <= lmax; ++l) {
            const double gamma = mod_bessel_log_deriv(x_in, l);
            const double num = x_ext * dj_ext[l] - gamma * j_ext[l];
            const double den = x_ext * dy_ext[l] - gamma * y_ext[l];
            out_delta[l] = std::atan2(num, den);
        }
    } else {
        /* Zero-energy inside well: R_l(r) ~ r^l => r R_l'/R_l = l */
        for (int l = 0; l <= lmax; ++l) {
            const double gamma = static_cast<double>(l);
            const double num = x_ext * dj_ext[l] - gamma * j_ext[l];
            const double den = x_ext * dy_ext[l] - gamma * y_ext[l];
            out_delta[l] = std::atan2(num, den);
        }
    }
    return 0;
}

int radial_phase_shifts_nr_impl(
    double k_au,
    size_t nr,
    const double* r_bohr,
    const double* v_ry,
    int lmax,
    double* out_delta) {
    if (!std::isfinite(k_au) || k_au <= 0.0 || nr < 8 || !r_bohr || !v_ry ||
        lmax < 0 || lmax > 64 || !out_delta) {
        return 1;
    }
    if (r_bohr[0] <= 0.0) {
        return 2;
    }

    const size_t nl = static_cast<size_t>(lmax + 1);
    const double r_match = r_bohr[nr - 1];
    const double x_match = k_au * r_match;
    std::vector<double> j_m(nl), y_m(nl), dj_m(nl), dy_m(nl);
    if (spherical_bessel_jy_impl(x_match, lmax, j_m.data(), y_m.data(), dj_m.data(), dy_m.data()) != 0) {
        return 3;
    }

    const double k2 = k_au * k_au;

    for (int l = 0; l <= lmax; ++l) {
        const double l_lp1 = static_cast<double>(l) * static_cast<double>(l + 1);

        /* Power-series regular initialization for u_l(r) = r R_l(r) ~ r^(l+1) * (1 + alpha r)
         * around r_0. For finite V_0 or -2Z/r singularity:
         * if V(r) has -2Z/r, effective Z_0 ~ -0.5 * r_0 * V(r_0) (positive if attractive Coulomb).
         */
        const double r0 = r_bohr[0];
        const double v0 = v_ry[0];
        double u = 1.0;
        double du = (static_cast<double>(l + 1) / r0);
        if (v0 * r0 < -0.1 && r0 < 0.05) {
            /* Cusp estimate: u'(r)/u(r) = (l+1)/r - Z_eff / (l+1), with 2 Z_eff ~ -r0 * V0 */
            const double z_est = -0.5 * r0 * v0;
            du -= z_est / static_cast<double>(l + 1);
        } else {
            /* Regular Frobenius correction u_l(r) = r^(l+1) * (1 + (V0 - k^2) r^2 / (2(2l+3))) */
            du += r0 * (v0 - k2) / static_cast<double>(2 * l + 3);
        }

        for (size_t i = 0; i + 1 < nr; ++i) {
            const double ri = r_bohr[i];
            const double rn = r_bohr[i + 1];
            const double dr_full = rn - ri;
            if (dr_full <= 0.0) {
                return 4;
            }
            const double vi = v_ry[i];
            const double vn = v_ry[i + 1];

            /* Subdivide intervals close to r=0 so RK4 maintains step/r <= 0.125 everywhere */
            int nsub = 1;
            if (dr_full > 0.125 * ri) {
                const double target = std::ceil(dr_full / (0.125 * ri));
                nsub = static_cast<int>(std::min(target, 256.0));
            }
            const double dr = dr_full / static_cast<double>(nsub);

            for (int sub = 0; sub < nsub; ++sub) {
                const double t0 = static_cast<double>(sub) / static_cast<double>(nsub);
                const double t1 = static_cast<double>(sub + 1) / static_cast<double>(nsub);
                const double tm = 0.5 * (t0 + t1);
                const double r_a = ri + t0 * dr_full;
                const double r_m = ri + tm * dr_full;
                const double r_b = ri + t1 * dr_full;
                const double v_a = (1.0 - t0) * vi + t0 * vn;
                const double v_m = (1.0 - tm) * vi + tm * vn;
                const double v_b = (1.0 - t1) * vi + t1 * vn;

                auto f_eff = [&](double r_val, double v_val) -> double {
                    return (l_lp1 / (r_val * r_val) + v_val - k2);
                };

                const double fa = f_eff(r_a, v_a);
                const double fm = f_eff(r_m, v_m);
                const double fb = f_eff(r_b, v_b);

                const double k1_u = du;
                const double k1_du = fa * u;

                const double u_2 = u + 0.5 * dr * k1_u;
                const double du_2 = du + 0.5 * dr * k1_du;
                const double k2_u = du_2;
                const double k2_du = fm * u_2;

                const double u_3 = u + 0.5 * dr * k2_u;
                const double du_3 = du + 0.5 * dr * k2_du;
                const double k3_u = du_3;
                const double k3_du = fm * u_3;

                const double u_4 = u + dr * k3_u;
                const double du_4 = du + dr * k3_du;
                const double k4_u = du_4;
                const double k4_du = fb * u_4;

                u += (dr / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u);
                du += (dr / 6.0) * (k1_du + 2.0 * k2_du + 2.0 * k3_du + k4_du);

                const double scale_norm = std::max(std::abs(u), std::abs(du * dr));
                if (scale_norm > 1e100 || (scale_norm > 0.0 && scale_norm < 1e-100)) {
                    u /= scale_norm;
                    du /= scale_norm;
                }
            }
        }

        /* R_l(r) = u_l(r)/r => r R_l'(r) / R_l(r) = r_match * (du/u) - 1;
         * Expressing tan(delta) without dividing by u:
         *   gamma_u * j - k*r * j' vs u * k*r * j' - (r * du - u) * j
         */
        const double r_du_minus_u = r_match * du - u;
        const double num = x_match * dj_m[l] * u - r_du_minus_u * j_m[l];
        const double den = x_match * dy_m[l] * u - r_du_minus_u * y_m[l];
        out_delta[l] = std::atan2(num, den);
    }

    return 0;
}

}  // namespace taris::detail
