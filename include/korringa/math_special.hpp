#pragma once

/**
 * @file math_special.hpp
 * @brief High-precision C++20 special functions for multiple-scattering PED/KKR:
 *        complex spherical Bessel/Neumann/Hankel functions, scaled modified spherical
 *        Bessel functions, unphased Ferrers associated Legendre polynomials,
 *        Condon-Shortley spherical harmonics, Risbo Wigner small-d matrices,
 *        Schulten-Gordon Wigner 3j symbols, and Gaunt coefficients.
 *
 * Conventions:
 *   - Condon-Shortley Y_{lm}(theta, phi):
 *       m >= 0: (-1)^m * sqrt((2l+1)/(4*pi) * (l-m)!/(l+m)!) * P_l^m(cos theta) * exp(i*m*phi)
 *       m <  0: (-1)^|m| * conj(Y_{l, |m|})
 *     where P_l^m(x) >= 0 on x in (0, 1) is the unphased Ferrers polynomial.
 *   - Wigner small-d convention: d^l_{m, mp}(beta) = <l, m | exp(-i beta J_y) | l, mp>,
 *     matching Y_{lm}(beta, alpha) = sqrt((2l+1)/(4*pi)) * exp(i*m*alpha) * d^l_{m, 0}(beta).
 *
 * References:
 *   - M. Abramowitz and I. A. Stegun, Handbook of Mathematical Functions (1964)
 *   - A. R. Edmonds, Angular Momentum in Quantum Mechanics (1957)
 *   - T. Risbo, J. Geodesy 70, 383 (1996) [half-spin Wigner-d ladder]
 *   - K. Schulten and R. G. Gordon, J. Math. Phys. 16, 1961 (1975) [3-term 3j recurrence]
 *   - J. H. Luscombe and M. Luban, Phys. Rev. E 57, 7274 (1998)
 */

#include "korringa/types.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace korringa::math {

inline c64 pow_i(int p) noexcept {
    switch (p & 3) {
        case 0: return c64(1.0, 0.0);
        case 1: return c64(0.0, 1.0);
        case 2: return c64(-1.0, 0.0);
        default: return c64(0.0, -1.0);
    }
}

inline c64 pow_minus_i(int p) noexcept {
    switch (p & 3) {
        case 0: return c64(1.0, 0.0);
        case 1: return c64(0.0, -1.0);
        case 2: return c64(-1.0, 0.0);
        default: return c64(0.0, 1.0);
    }
}

// ============================================================================
// Spherical Hankel h_l^{(1)}(z), Bessel j_l(z), Neumann y_l(z), and e^{-x} i_l(x)
// ============================================================================

/// Computes outgoing spherical Hankel functions h_l^{(1)}(z) = j_l(z) + i y_l(z)
/// for l = 0..l_max via direct stable upward recurrence (avoids j_l + i y_l
/// cancellation when Im(z) > 0).
inline void sph_hankel1_array(int l_max, c64 z, c64* h_out) noexcept {
    if (l_max < 0) return;
    double az = std::abs(z);
    if (az < 1e-12) {
        h_out[0] = c64(1.0, 0.0);
        for (int l = 1; l <= l_max; ++l) h_out[l] = c64(0.0, 0.0);
        return;
    }

    c64 eiz = std::exp(c64(-z.imag(), z.real()));
    c64 inv_z = 1.0 / z;
    // h_0^{(1)}(z) = -i * exp(i*z) / z
    c64 h0 = c64(eiz.imag(), -eiz.real()) * inv_z;
    h_out[0] = h0;
    if (l_max == 0) return;

    // h_1^{(1)}(z) = h_0^{(1)}(z) * (1/z - i)
    c64 h1 = h0 * (inv_z - c64(0.0, 1.0));
    h_out[1] = h1;
    for (int l = 1; l < l_max; ++l) {
        h_out[l + 1] = (static_cast<double>(2 * l + 1) * inv_z) * h_out[l] - h_out[l - 1];
    }
}

/// Computes j_l(z) (via Miller downward recurrence, stable for all l even l >> |z|)
/// and y_l(z) (via upward recurrence) for l = 0..l_max.
inline void sph_bessel_jy_array(int l_max, c64 z, c64* j_out, c64* y_out) noexcept {
    if (l_max < 0) return;
    double az = std::abs(z);
    if (az < 1e-10) {
        c64 z2 = z * z;
        c64 term(1.0, 0.0);
        for (int l = 0; l <= l_max; ++l) {
            if (l > 0) term *= z / static_cast<double>(2 * l + 1);
            j_out[l] = term * (1.0 - z2 / static_cast<double>(2 * (2 * l + 3)));
        }
        if (y_out != nullptr) {
            if (az == 0.0) {
                for (int l = 0; l <= l_max; ++l) y_out[l] = c64(-1e300, 0.0);
            } else {
                c64 inv_z = 1.0 / z;
                c64 yterm = -inv_z;
                y_out[0] = yterm;
                for (int l = 1; l <= l_max; ++l) {
                    yterm *= static_cast<double>(2 * l - 1) * inv_z;
                    y_out[l] = yterm;
                }
            }
        }
        return;
    }

    c64 inv_z = 1.0 / z;
    c64 sz = std::sin(z);
    c64 cz = std::cos(z);
    c64 j0_exact = sz * inv_z;
    c64 j1_exact = (j0_exact - cz) * inv_z;

    int m_start = std::max(l_max, static_cast<int>(az)) + 50;
    c64 f_next(0.0, 0.0);
    c64 f_curr(1e-30, 0.0);

    for (int l = m_start; l >= 1; --l) {
        c64 f_prev = (static_cast<double>(2 * l + 1) * inv_z) * f_curr - f_next;
        if (l - 1 <= l_max) j_out[l - 1] = f_prev;
        if (l <= l_max) j_out[l] = f_curr;
        f_next = f_curr;
        f_curr = f_prev;
        if (std::abs(f_curr) > 1e100) {
            f_curr *= 1e-100;
            f_next *= 1e-100;
            for (int k = l - 1; k <= l_max; ++k) {
                if (k >= 0) j_out[k] *= 1e-100;
            }
        }
    }

    if (l_max == 0) {
        j_out[0] = j0_exact;
    } else {
        c64 scale = (std::abs(j_out[0]) >= std::abs(j_out[1])) ? (j0_exact / j_out[0])
                                                               : (j1_exact / j_out[1]);
        for (int l = 0; l <= l_max; ++l) j_out[l] *= scale;
    }

    if (y_out != nullptr) {
        c64 y0 = -cz * inv_z;
        y_out[0] = y0;
        if (l_max >= 1) {
            c64 y1 = (y0 - sz) * inv_z;
            y_out[1] = y1;
            for (int l = 1; l < l_max; ++l) {
                y_out[l + 1] = (static_cast<double>(2 * l + 1) * inv_z) * y_out[l] - y_out[l - 1];
            }
        }
    }
}

/// Computes j_l(z), y_l(z), and derivatives d/dz j_l(z), d/dz y_l(z) for l = 0..l_max.
inline void sph_bessel_jy_deriv_array(int l_max, c64 z,
                                      c64* j_out, c64* y_out,
                                      c64* jp_out, c64* yp_out) noexcept {
    sph_bessel_jy_array(l_max, z, j_out, y_out);
    if (l_max < 0) return;

    c64 inv_z = 1.0 / z;
    if (l_max == 0) {
        c64 sz = std::sin(z);
        c64 cz = std::cos(z);
        c64 j1 = (sz * inv_z - cz) * inv_z;
        c64 y1 = (-cz * inv_z - sz) * inv_z;
        if (jp_out) jp_out[0] = -j1;
        if (yp_out) yp_out[0] = -y1;
        return;
    }
    if (jp_out) {
        jp_out[0] = -j_out[1];
        for (int l = 1; l <= l_max; ++l) {
            jp_out[l] = j_out[l - 1] - (static_cast<double>(l + 1) * inv_z) * j_out[l];
        }
    }
    if (yp_out) {
        yp_out[0] = -y_out[1];
        for (int l = 1; l <= l_max; ++l) {
            yp_out[l] = y_out[l - 1] - (static_cast<double>(l + 1) * inv_z) * y_out[l];
        }
    }
}

/// Computes exponentially scaled modified spherical Bessel function e^{-x} * i_l(x)
/// for x >= 0, l = 0..l_max via Miller's downward recurrence (zero overflow/cancellation).
inline void mod_sph_bessel_scaled_array(int l_max, double x, double* out) noexcept {
    if (l_max < 0) return;
    if (x <= 0.0) {
        out[0] = 1.0;
        for (int l = 1; l <= l_max; ++l) out[l] = 0.0;
        return;
    }
    if (x < 1e-8) {
        double ex = std::exp(-x);
        double x2 = x * x;
        double term = ex;
        for (int l = 0; l <= l_max; ++l) {
            if (l > 0) term *= x / static_cast<double>(2 * l + 1);
            out[l] = term * (1.0 + x2 / static_cast<double>(2 * (2 * l + 3)));
        }
        return;
    }

    double g0_exact = -std::expm1(-2.0 * x) / (2.0 * x);
    if (l_max == 0) {
        out[0] = g0_exact;
        return;
    }

    int m_start = std::max(l_max, static_cast<int>(x)) + 45;
    double inv_x = 1.0 / x;
    double g_next = 0.0;
    double g_curr = 1e-30;

    for (int l = m_start; l >= 1; --l) {
        double g_prev = static_cast<double>(2 * l + 1) * inv_x * g_curr + g_next;
        if (l - 1 <= l_max) out[l - 1] = g_prev;
        if (l <= l_max) out[l] = g_curr;
        g_next = g_curr;
        g_curr = g_prev;
        if (g_curr > 1e100) {
            g_curr *= 1e-100;
            g_next *= 1e-100;
            for (int k = l - 1; k <= l_max; ++k) {
                if (k >= 0) out[k] *= 1e-100;
            }
        }
    }

    double scale = g0_exact / out[0];
    for (int l = 0; l <= l_max; ++l) out[l] *= scale;
}

// ============================================================================
// Unphased Ferrers Polynomials & Condon-Shortley Spherical Harmonics
// ============================================================================

/// Unphased Ferrers associated Legendre polynomial P_l^m(x) >= 0 on x in (0, 1).
inline double ferrers_Plm(int l, int m, double x) noexcept {
    if (m < 0 || m > l) return 0.0;
    x = std::clamp(x, -1.0, 1.0);
    double s = std::sqrt(std::max(0.0, 1.0 - x * x));
    double pmm = 1.0;
    for (int i = 1; i <= m; ++i) pmm *= static_cast<double>(2 * i - 1) * s;
    if (l == m) return pmm;

    double pmp1 = static_cast<double>(2 * m + 1) * x * pmm;
    if (l == m + 1) return pmp1;

    double prev2 = pmm, prev1 = pmp1, curr = 0.0;
    for (int k = m + 2; k <= l; ++k) {
        curr = (static_cast<double>(2 * k - 1) * x * prev1 -
                static_cast<double>(k + m - 1) * prev2) /
               static_cast<double>(k - m);
        prev2 = prev1;
        prev1 = curr;
    }
    return curr;
}

/// Condon-Shortley spherical harmonic Y_{lm}(theta, phi) via overflow-free
/// normalized Legendre recurrence.
inline c64 sph_harm_Ylm(int l, int m, double cos_theta, double sin_theta, double phi) noexcept {
    if (l < 0 || m < -l || m > l) return c64(0.0, 0.0);
    cos_theta = std::clamp(cos_theta, -1.0, 1.0);
    if (sin_theta < 0.0) sin_theta = 0.0;

    int am = (m >= 0) ? m : -m;
    double pmm = 1.0 / std::sqrt(FOUR_PI);
    for (int i = 1; i <= am; ++i) {
        pmm *= std::sqrt(static_cast<double>(2 * i + 1) / static_cast<double>(2 * i)) * sin_theta;
    }

    double plm_norm = pmm;
    if (l > am) {
        double pmp1 = cos_theta * std::sqrt(static_cast<double>(2 * am + 3)) * pmm;
        if (l == am + 1) {
            plm_norm = pmp1;
        } else {
            double prev2 = pmm, prev1 = pmp1;
            double m2 = static_cast<double>(am) * static_cast<double>(am);
            for (int k = am + 2; k <= l; ++k) {
                double k2 = static_cast<double>(k * k);
                double km1_2 = static_cast<double>((k - 1) * (k - 1));
                double a_lm = std::sqrt((4.0 * k2 - 1.0) / (k2 - m2));
                double b_lm = std::sqrt((km1_2 - m2) / (4.0 * km1_2 - 1.0));
                plm_norm = a_lm * (cos_theta * prev1 - b_lm * prev2);
                prev2 = prev1;
                prev1 = plm_norm;
            }
        }
    }

    double phase_sign = (m >= 0 && (am & 1)) ? -1.0 : 1.0;
    double ang = static_cast<double>(m) * phi;
    double mag = phase_sign * plm_norm;
    return c64(mag * std::cos(ang), mag * std::sin(ang));
}

inline c64 sph_harm_Ylm(int l, int m, double theta, double phi) noexcept {
    return sph_harm_Ylm(l, m, std::cos(theta), std::abs(std::sin(theta)), phi);
}

/// Evaluates all Y_L for L = 0..(l_max+1)^2 - 1 in compact ordering L = l*(l+1) + m.
inline void sph_harm_all(int l_max, double cos_theta, double sin_theta, double phi, c64* Y_out) noexcept {
    if (l_max < 0) return;
    cos_theta = std::clamp(cos_theta, -1.0, 1.0);
    if (sin_theta < 0.0) sin_theta = 0.0;

    double c1 = std::cos(phi);
    double s1 = std::sin(phi);
    double pmm = 1.0 / std::sqrt(FOUR_PI);
    double cm = 1.0, sm = 0.0;

    for (int m = 0; m <= l_max; ++m) {
        if (m > 0) {
            pmm *= std::sqrt(static_cast<double>(2 * m + 1) / static_cast<double>(2 * m)) * sin_theta;
            double cm_next = cm * c1 - sm * s1;
            double sm_next = sm * c1 + cm * s1;
            cm = cm_next;
            sm = sm_next;
        }
        double cs_sign = (m & 1) ? -1.0 : 1.0;
        Y_out[lm_to_L(m, m)] = c64(cs_sign * pmm * cm, cs_sign * pmm * sm);
        if (m > 0) Y_out[lm_to_L(m, -m)] = c64(pmm * cm, -pmm * sm);
        if (m == l_max) break;

        double pmp1 = cos_theta * std::sqrt(static_cast<double>(2 * m + 3)) * pmm;
        Y_out[lm_to_L(m + 1, m)] = c64(cs_sign * pmp1 * cm, cs_sign * pmp1 * sm);
        if (m > 0) Y_out[lm_to_L(m + 1, -m)] = c64(pmp1 * cm, -pmp1 * sm);

        double prev2 = pmm, prev1 = pmp1;
        double m2 = static_cast<double>(m) * static_cast<double>(m);
        for (int l = m + 2; l <= l_max; ++l) {
            double l2 = static_cast<double>(l * l);
            double lm1_2 = static_cast<double>((l - 1) * (l - 1));
            double a_lm = std::sqrt((4.0 * l2 - 1.0) / (l2 - m2));
            double b_lm = std::sqrt((lm1_2 - m2) / (4.0 * lm1_2 - 1.0));
            double plm = a_lm * (cos_theta * prev1 - b_lm * prev2);
            prev2 = prev1;
            prev1 = plm;

            Y_out[lm_to_L(l, m)] = c64(cs_sign * plm * cm, cs_sign * plm * sm);
            if (m > 0) Y_out[lm_to_L(l, -m)] = c64(plm * cm, -plm * sm);
        }
    }
}

// ============================================================================
// Risbo Half-Reflection Wigner Small-d Matrix Tower
// ============================================================================
constexpr int wigner_d_offset(int l) noexcept {
    return l * (2 * l - 1) * (2 * l + 1) / 3;
}

constexpr int wigner_d_total_size(int l_max) noexcept {
    return wigner_d_offset(l_max + 1);
}

/// Computes d^l_{m, mp}(beta) for l = 0..l_max using Risbo's (1996) half-spin
/// recurrence on the stable J + M' >= l sector and exact reflection symmetry
/// d^l_{m, mp} = (-1)^{m - mp} d^l_{-m, -mp}. Supports l_max <= 63.
inline void wigner_d_all(int l_max, double beta, double* d_out) noexcept {
    if (l_max < 0) return;
    d_out[0] = 1.0;
    if (l_max == 0) return;

    double half_beta = 0.5 * beta;
    double c = std::cos(half_beta);
    double s = std::sin(half_beta);

    constexpr int MAX_STACK_HALF = 128; // stack fast-path for l_max <= 63
    double half_col_stack[MAX_STACK_HALF];
    std::vector<double> half_col_heap;
    double* half_col = half_col_stack;
    if (2 * l_max > MAX_STACK_HALF) {
        half_col_heap.resize(static_cast<size_t>(2 * l_max));
        half_col = half_col_heap.data();
    }

    for (int l = 1; l <= l_max; ++l) {
        int prev_off = wigner_d_offset(l - 1);
        int curr_off = wigner_d_offset(l);
        int prev_dim = 2 * l - 1;
        int curr_dim = 2 * l + 1;
        int half_len = 2 * l;

        if (l == 1) {
            constexpr double rt2 = 1.41421356237309504880;
            double c2 = c * c, s2 = s * s;
            double cb = c2 - s2;
            double sb_rt2 = rt2 * s * c;
            d_out[curr_off + 0 * 3 + 1] = sb_rt2;
            d_out[curr_off + 1 * 3 + 1] = cb;
            d_out[curr_off + 2 * 3 + 1] = -sb_rt2;
            d_out[curr_off + 0 * 3 + 2] = s2;
            d_out[curr_off + 1 * 3 + 2] = sb_rt2;
            d_out[curr_off + 2 * 3 + 2] = c2;
        } else {
            for (int p = l; p < curr_dim; ++p) {
                double inv_pm1 = 1.0 / static_cast<double>(p - 1);
                int prev_col = p - 2;
                for (int k = 0; k < half_len; ++k) {
                    double v1 = (k >= 1) ? d_out[prev_off + (k - 1) * prev_dim + prev_col] : 0.0;
                    double v2 = (k <= prev_dim - 1) ? d_out[prev_off + k * prev_dim + prev_col] : 0.0;
                    double c1 = std::sqrt(static_cast<double>(k) * inv_pm1);
                    double c2 = std::sqrt(static_cast<double>(half_len - 1 - k) * inv_pm1);
                    half_col[k] = c1 * c * v1 + c2 * s * v2;
                }
                double inv_p = 1.0 / static_cast<double>(p);
                for (int i = 0; i < curr_dim; ++i) {
                    double h1 = (i >= 1) ? half_col[i - 1] : 0.0;
                    double h2 = (i <= half_len - 1) ? half_col[i] : 0.0;
                    double c1 = std::sqrt(static_cast<double>(i) * inv_p);
                    double c2 = std::sqrt(static_cast<double>(curr_dim - 1 - i) * inv_p);
                    d_out[curr_off + i * curr_dim + p] = c1 * c * h1 + c2 * s * h2;
                }
            }
        }

        for (int p = 0; p < l; ++p) {
            int p_sym = curr_dim - 1 - p;
            for (int i = 0; i < curr_dim; ++i) {
                int i_sym = curr_dim - 1 - i;
                double sign = ((i - p) & 1) ? -1.0 : 1.0;
                d_out[curr_off + i * curr_dim + p] =
                    sign * d_out[curr_off + i_sym * curr_dim + p_sym];
            }
        }
    }
}

// ============================================================================
// Wigner 3j Symbols & Gaunt Coefficients (Schulten-Gordon 1975)
// ============================================================================

/// Exact closed-form Wigner 3j (l1 l2 l3 ; 0 0 0) via log-gamma.
inline double wigner_3j_000(int l1, int l2, int l3) noexcept {
    if (l1 < 0 || l2 < 0 || l3 < 0) return 0.0;
    if (l3 < std::abs(l1 - l2) || l3 > l1 + l2) return 0.0;
    int J = l1 + l2 + l3;
    if (J & 1) return 0.0;
    int g = J / 2;
    double log_delta = 0.5 * (std::lgamma(static_cast<double>(J - 2 * l1 + 1)) +
                              std::lgamma(static_cast<double>(J - 2 * l2 + 1)) +
                              std::lgamma(static_cast<double>(J - 2 * l3 + 1)) -
                              std::lgamma(static_cast<double>(J + 2)));
    double log_fac = std::lgamma(static_cast<double>(g + 1)) -
                     std::lgamma(static_cast<double>(g - l1 + 1)) -
                     std::lgamma(static_cast<double>(g - l2 + 1)) -
                     std::lgamma(static_cast<double>(g - l3 + 1));
    return ((g & 1) ? -1.0 : 1.0) * std::exp(log_delta + log_fac);
}

/// General Wigner 3j (l1 l2 l3 ; m1 m2 m3) via Schulten-Gordon 3-term recurrence
/// with turning-point detection and 2-point matching (accurate to ~1e-15 up to l=128).
inline double wigner_3j(int l1, int l2, int l3, int m1, int m2, int m3) noexcept {
    if (l1 < 0 || l2 < 0 || l3 < 0) return 0.0;
    if (m1 + m2 + m3 != 0) return 0.0;
    if ((m1 < -l1 || m1 > l1) || (m2 < -l2 || m2 > l2) || (m3 < -l3 || m3 > l3)) return 0.0;
    int l3_tri_min = std::abs(l1 - l2);
    int l3_max = l1 + l2;
    if (l3 < l3_tri_min || l3 > l3_max) return 0.0;

    if (m1 == 0 && m2 == 0 && m3 == 0) return wigner_3j_000(l1, l2, l3);

    int l3_min = std::max(l3_tri_min, std::abs(m3));
    int n_vals = l3_max - l3_min + 1;
    if (n_vals <= 0) return 0.0;
    if (n_vals == 1) {
        double sign = ((l1 - l2 - m3) & 1) ? -1.0 : 1.0;
        return sign / std::sqrt(static_cast<double>(2 * l3_min + 1));
    }

    constexpr int MAX_3J_SPAN = 260;
    double bwd_arr[MAX_3J_SPAN];
    double f_arr[MAX_3J_SPAN];
    for (int i = 0; i < n_vals; ++i) {
        bwd_arr[i] = 0.0;
        f_arr[i] = 0.0;
    }

    auto calc_A = [&](int L) -> double {
        double dL = static_cast<double>(L);
        double dL2 = dL * dL;
        double ddiff = static_cast<double>(l1 - l2);
        double dsum1 = static_cast<double>(l1 + l2 + 1);
        double dm3 = static_cast<double>(m3);
        double v = (dL2 - ddiff * ddiff) * (dsum1 * dsum1 - dL2) * (dL2 - dm3 * dm3);
        return (v > 0.0) ? std::sqrt(v) : 0.0;
    };

    auto calc_B = [&](int L) -> double {
        double dL = static_cast<double>(L);
        double term1 = static_cast<double>(m3) *
                       static_cast<double>(l1 * (l1 + 1) - l2 * (l2 + 1));
        double term2 = static_cast<double>(m1 - m2) * dL * (dL + 1.0);
        return -(2.0 * dL + 1.0) * (term1 + term2);
    };

    bwd_arr[n_vals - 1] = 1.0;
    int l_match = l3_min;
    for (int L = l3_max; L > l3_min; --L) {
        int idx = L - l3_min;
        double A_L = calc_A(L);
        if (A_L == 0.0) {
            l_match = L;
            break;
        }
        double B_curr = calc_B(L);
        double A_next = (L < l3_max) ? calc_A(L + 1) : 0.0;
        double f_next = (idx + 1 < n_vals) ? bwd_arr[idx + 1] : 0.0;
        double val = -(static_cast<double>(L) * A_next * f_next + B_curr * bwd_arr[idx]) /
                     (static_cast<double>(L + 1) * A_L);
        bwd_arr[idx - 1] = val;
        if (std::fabs(val) > 1e50) {
            for (int j = idx - 1; j < n_vals; ++j) bwd_arr[j] *= 1e-50;
        }
        if (L < l3_max && std::fabs(bwd_arr[idx - 1]) < std::fabs(bwd_arr[idx])) {
            l_match = L - 1;
            break;
        }
    }

    if (l_match > l3_min) {
        int l_fwd_end = (l_match < l3_max) ? (l_match + 1) : l3_max;
        f_arr[0] = 1.0;
        if (l3_min == 0 && n_vals > 1) {
            f_arr[1] = static_cast<double>(m1) /
                       std::sqrt(static_cast<double>(l1) * static_cast<double>(l1 + 1));
        }
        int start_fwd = (l3_min == 0) ? 1 : 0;
        for (int L = l3_min + start_fwd; L < l_fwd_end; ++L) {
            int idx = L - l3_min;
            double A_next = calc_A(L + 1);
            if (A_next == 0.0) {
                l_fwd_end = L;
                break;
            }
            double B_curr = calc_B(L);
            double A_curr = (L > l3_min) ? calc_A(L) : 0.0;
            double f_prev = (idx > 0) ? f_arr[idx - 1] : 0.0;
            double val = -(B_curr * f_arr[idx] + static_cast<double>(L + 1) * A_curr * f_prev) /
                         (static_cast<double>(L) * A_next);
            f_arr[idx + 1] = val;
            if (std::fabs(val) > 1e50) {
                for (int j = 0; j <= idx + 1; ++j) f_arr[j] *= 1e-50;
            }
        }

        int k1 = l_match - l3_min;
        int k2 = l_fwd_end - l3_min;
        int best_k = (std::fabs(f_arr[k2] * bwd_arr[k2]) > std::fabs(f_arr[k1] * bwd_arr[k1]))
                         ? k2
                         : k1;
        if (std::fabs(f_arr[best_k]) > 1e-30 && std::fabs(bwd_arr[best_k]) > 1e-30) {
            double match_scale = bwd_arr[best_k] / f_arr[best_k];
            for (int i = 0; i < best_k; ++i) f_arr[i] *= match_scale;
            for (int i = best_k; i < n_vals; ++i) f_arr[i] = bwd_arr[i];
        } else {
            for (int L = l_match; L > l3_min; --L) {
                int idx = L - l3_min;
                double A_L = calc_A(L);
                if (A_L == 0.0) break;
                double B_curr = calc_B(L);
                double A_next = (L < l3_max) ? calc_A(L + 1) : 0.0;
                double f_next = (idx + 1 < n_vals) ? bwd_arr[idx + 1] : 0.0;
                bwd_arr[idx - 1] = -(static_cast<double>(L) * A_next * f_next + B_curr * bwd_arr[idx]) /
                                   (static_cast<double>(L + 1) * A_L);
                if (std::fabs(bwd_arr[idx - 1]) > 1e50) {
                    for (int j = idx - 1; j < n_vals; ++j) bwd_arr[j] *= 1e-50;
                }
            }
            for (int i = 0; i < n_vals; ++i) f_arr[i] = bwd_arr[i];
        }
    } else {
        for (int i = 0; i < n_vals; ++i) f_arr[i] = bwd_arr[i];
    }

    double norm_sum = 0.0;
    for (int i = 0; i < n_vals; ++i) {
        int L = l3_min + i;
        norm_sum += static_cast<double>(2 * L + 1) * f_arr[i] * f_arr[i];
    }
    if (norm_sum <= 0.0) return 0.0;
    double inv_norm = 1.0 / std::sqrt(norm_sum);
    double expected_sign = ((l1 - l2 - m3) & 1) ? -1.0 : 1.0;
    double actual_sign = (f_arr[n_vals - 1] >= 0.0) ? 1.0 : -1.0;
    return f_arr[l3 - l3_min] * inv_norm * expected_sign * actual_sign;
}

/// Gaunt coefficient C(L1, L2, L3) = \int Y_{L1}^* Y_{L2} Y_{L3} dOmega.
inline double gaunt_coeff(int l1, int m1, int l2, int m2, int l3, int m3) noexcept {
    if (m1 != m2 + m3) return 0.0;
    if ((l1 + l2 + l3) & 1) return 0.0;
    if (l3 < std::abs(l1 - l2) || l3 > l1 + l2) return 0.0;
    if (m1 < -l1 || m1 > l1 || m2 < -l2 || m2 > l2 || m3 < -l3 || m3 > l3) return 0.0;

    double w0 = wigner_3j_000(l1, l2, l3);
    if (w0 == 0.0) return 0.0;
    double wm = wigner_3j(l1, l2, l3, -m1, m2, m3);
    double pref = std::sqrt(static_cast<double>(2 * l1 + 1) *
                            static_cast<double>(2 * l2 + 1) *
                            static_cast<double>(2 * l3 + 1) * INV_4PI);
    double sign = (m1 & 1) ? -1.0 : 1.0;
    return sign * pref * w0 * wm;
}

// ============================================================================
// Parallel CPU Batched Evaluators & Self-Test (src/core/math_special.cpp)
// ============================================================================
void eval_sph_hankel1_batch(int l_max, const std::vector<c64>& z_vals, std::vector<c64>& out);
void eval_sph_bessel_jy_batch(int l_max, const std::vector<c64>& z_vals,
                              std::vector<c64>& j_out, std::vector<c64>& y_out);
void eval_mod_bessel_scaled_batch(int l_max, const std::vector<double>& x_vals,
                                  std::vector<double>& out);
void eval_sph_harm_batch(int l_max, const std::vector<double>& theta_rad,
                         const std::vector<double>& phi_rad, std::vector<c64>& out);
void eval_wigner_d_batch(int l_max, const std::vector<double>& beta_rad,
                         std::vector<double>& out);
void build_wigner_3j_000_sq_table(int l_max, int l_max_in, int l_max_p,
                                  std::vector<double>& table_out);

/// Runs full unit checks: Wronskian, Hankel, scaled i_l, Unsold Y_lm,
/// Wigner-d orthogonality + Y_{lm}(beta,0), Gauss-Legendre Gaunt quadrature,
/// l<=40 3j permutations, and dipole completeness sum rule.
double run_math_special_selftest();

} // namespace korringa::math
