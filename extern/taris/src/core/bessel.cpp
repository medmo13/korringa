#include "taris/taris.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace taris::detail {

/**
 * Evaluate spherical Bessel j_l(x), y_l(x) and derivatives dj_l/dx, dy_l/dx
 * for l = 0..lmax at x > 0 using Miller downward recurrence for j_l and
 * stable upward recurrence for y_l.
 */
int spherical_bessel_jy_impl(
    double x,
    int lmax,
    double* out_j,
    double* out_y,
    double* out_dj,
    double* out_dy) {
    if (lmax < 0 || lmax > 64 || !std::isfinite(x) || x <= 0.0) {
        return 1;
    }
    if (!out_j || !out_y || !out_dj || !out_dy) {
        return 2;
    }

    /* Upward recurrence for spherical Neumann y_l(x) is unconditionally stable */
    const double inv_x = 1.0 / x;
    const double sin_x = std::sin(x);
    const double cos_x = std::cos(x);

    const double y0 = -cos_x * inv_x;
    out_y[0] = y0;
    if (lmax >= 1) {
        out_y[1] = (y0 - sin_x) * inv_x;
        for (int l = 1; l < lmax; ++l) {
            out_y[l + 1] = static_cast<double>(2 * l + 1) * inv_x * out_y[l] - out_y[l - 1];
        }
    }

    /* Miller downward recurrence for spherical Bessel j_l(x) */
    const double j0_exact = (x < 1e-4)
        ? (1.0 - (x * x) / 6.0 + (x * x * x * x) / 120.0)
        : (sin_x * inv_x);
    const double j1_exact = (x < 1e-4)
        ? (x * (1.0 / 3.0 - (x * x) / 30.0 + (x * x * x * x) / 840.0))
        : ((j0_exact - cos_x) * inv_x);

    if (lmax == 0) {
        out_j[0] = j0_exact;
    } else if (x > static_cast<double>(lmax) + 8.0) {
        /* Upward recurrence is stable and exact whenever l <= lmax < x */
        out_j[0] = j0_exact;
        out_j[1] = j1_exact;
        for (int l = 1; l < lmax; ++l) {
            out_j[l + 1] = static_cast<double>(2 * l + 1) * inv_x * out_j[l] - out_j[l - 1];
        }
    } else {
        /* Extra head-room when x <= lmax + 8 */
        const int extra = 48 + static_cast<int>(0.5 * x);
        const int m_start = lmax + extra;
        double f_next = 0.0;
        double f_curr = 1e-200;
        double tmp[65] = {};
        for (int l = m_start; l >= 1; --l) {
            double f_prev = static_cast<double>(2 * l + 1) * inv_x * f_curr - f_next;
            if (std::abs(f_prev) > 1e150) {
                f_prev *= 1e-150;
                f_curr *= 1e-150;
                for (int k = l; k <= lmax; ++k) {
                    tmp[k] *= 1e-150;
                }
            }
            if (l - 1 <= lmax) {
                tmp[l - 1] = f_prev;
            }
            f_next = f_curr;
            f_curr = f_prev;
        }
        const double scale = (std::abs(j0_exact) >= std::abs(j1_exact))
            ? (j0_exact / tmp[0])
            : (j1_exact / tmp[1]);
        for (int l = 0; l <= lmax; ++l) {
            out_j[l] = tmp[l] * scale;
        }
    }

    /* Derivatives wrt argument x:
     *   j_0'(x) = -j_1(x),   y_0'(x) = -y_1(x)
     *   f_l'(x) = f_{l-1}(x) - (l + 1)/x * f_l(x)   for l >= 1
     */
    if (lmax == 0) {
        double j1_tmp[2], y1_tmp[2], dj_tmp[2], dy_tmp[2];
        spherical_bessel_jy_impl(x, 1, j1_tmp, y1_tmp, dj_tmp, dy_tmp);
        out_dj[0] = -j1_tmp[1];
        out_dy[0] = -y1_tmp[1];
    } else {
        out_dj[0] = -out_j[1];
        out_dy[0] = -out_y[1];
        for (int l = 1; l <= lmax; ++l) {
            const double lp1_x = static_cast<double>(l + 1) * inv_x;
            out_dj[l] = out_j[l - 1] - lp1_x * out_j[l];
            out_dy[l] = out_y[l - 1] - lp1_x * out_y[l];
        }
    }
    return 0;
}

int complex_bessel_jy_impl(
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
    const std::complex<double> z(z_re, z_im);
    const double az = std::abs(z);
    if (lmax < 0 || lmax > 64 || !std::isfinite(z_re) || !std::isfinite(z_im) || az <= 0.0) {
        return 1;
    }
    if (!out_j_re || !out_j_im || !out_y_re || !out_y_im ||
        !out_dj_re || !out_dj_im || !out_dy_re || !out_dy_im) {
        return 2;
    }

    std::complex<double> j[65];
    std::complex<double> y[65];
    std::complex<double> dj[65];
    std::complex<double> dy[65];

    const std::complex<double> inv_z = 1.0 / z;
    const std::complex<double> sin_z = std::sin(z);
    const std::complex<double> cos_z = std::cos(z);

    /* Upward recurrence for y_l(z) */
    y[0] = -cos_z * inv_z;
    if (lmax >= 1) {
        y[1] = (y[0] - sin_z) * inv_z;
        for (int l = 1; l < lmax; ++l) {
            y[l + 1] = static_cast<double>(2 * l + 1) * inv_z * y[l] - y[l - 1];
        }
    }

    /* Exact j0(z) and j1(z) avoiding sin(z) ~ 0 cancellation */
    const std::complex<double> z2 = z * z;
    const std::complex<double> j0_exact = (az < 1e-4)
        ? (1.0 - z2 / 6.0 + (z2 * z2) / 120.0)
        : (sin_z * inv_z);
    const std::complex<double> j1_exact = (az < 1e-4)
        ? (z * (1.0 / 3.0 - z2 / 30.0 + (z2 * z2) / 840.0))
        : ((j0_exact - cos_z) * inv_z);

    if (lmax == 0) {
        j[0] = j0_exact;
        dj[0] = -j1_exact;
        const std::complex<double> y1_val = (y[0] - sin_z) * inv_z;
        dy[0] = -y1_val;
    } else if (az > static_cast<double>(lmax) + 8.0 && std::abs(z_im) < 1.0) {
        /* Upward recurrence is stable and avoids Miller overflow/int-cast UB for large Re(z) */
        j[0] = j0_exact;
        j[1] = j1_exact;
        for (int l = 1; l < lmax; ++l) {
            j[l + 1] = static_cast<double>(2 * l + 1) * inv_z * j[l] - j[l - 1];
        }

        dj[0] = -j[1];
        dy[0] = -y[1];
        for (int l = 1; l <= lmax; ++l) {
            const std::complex<double> lp1_z = static_cast<double>(l + 1) * inv_z;
            dj[l] = j[l - 1] - lp1_z * j[l];
            dy[l] = y[l - 1] - lp1_z * y[l];
        }
    } else {
        if (az > 1e6) {
            return 1;
        }
        const int az_ceil = static_cast<int>(std::ceil(az));
        const int m_start = std::max(lmax, az_ceil) + 64 + static_cast<int>(0.2 * az);
        std::complex<double> f_next(0.0, 0.0);
        std::complex<double> f_curr(1e-200, 0.0);
        std::complex<double> tmp[65] = {};
        for (int l = m_start; l >= 1; --l) {
            std::complex<double> f_prev =
                static_cast<double>(2 * l + 1) * inv_z * f_curr - f_next;
            const double mag = std::abs(f_prev);
            if (mag > 1e150) {
                f_prev *= 1e-150;
                f_curr *= 1e-150;
                for (int k = l; k <= lmax; ++k) {
                    tmp[k] *= 1e-150;
                }
            }
            if (l - 1 <= lmax) {
                tmp[l - 1] = f_prev;
            }
            f_next = f_curr;
            f_curr = f_prev;
        }
        const std::complex<double> scale =
            (std::abs(j0_exact) >= std::abs(j1_exact))
                ? (j0_exact / tmp[0])
                : (j1_exact / tmp[1]);
        for (int l = 0; l <= lmax; ++l) {
            j[l] = tmp[l] * scale;
        }

        dj[0] = -j[1];
        dy[0] = -y[1];
        for (int l = 1; l <= lmax; ++l) {
            const std::complex<double> lp1_z = static_cast<double>(l + 1) * inv_z;
            dj[l] = j[l - 1] - lp1_z * j[l];
            dy[l] = y[l - 1] - lp1_z * y[l];
        }
    }

    for (int l = 0; l <= lmax; ++l) {
        out_j_re[l] = j[l].real();
        out_j_im[l] = j[l].imag();
        out_y_re[l] = y[l].real();
        out_y_im[l] = y[l].imag();
        out_dj_re[l] = dj[l].real();
        out_dj_im[l] = dj[l].imag();
        out_dy_re[l] = dy[l].real();
        out_dy_im[l] = dy[l].imag();
    }
    return 0;
}

}  // namespace taris::detail
