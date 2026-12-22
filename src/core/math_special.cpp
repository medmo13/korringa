/**
 * @file math_special.cpp
 * @brief Parallel CPU implementations of batched special functions and comprehensive
 *        numerical self-tests (Gauss-Legendre Gaunt quadrature, l<=40 3j permutations,
 *        Wigner-d orthogonality & Y_{lm} projection, Wronskian, and dipole completeness).
 *
 * References:
 *   - M. Abramowitz and I. A. Stegun, Handbook of Mathematical Functions (1964)
 *   - D. A. Varshalovich, A. N. Moskalev, and V. K. Khersonskii, Quantum Theory of
 *     Angular Momentum (World Scientific, 1988)
 *   - T. Risbo, J. Geodesy 70, 383 (1996) [stable Wigner-d recursion]
 *   - J. B. Pendry, Low Energy Electron Diffraction (Academic Press, 1974)
 */

#include "korringa/math_special.hpp"
#include "korringa/post.hpp"
#include "korringa/threading_blas.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace korringa::math {

void eval_sph_hankel1_batch(int l_max, const std::vector<c64>& z_vals, std::vector<c64>& out) {
    int n_z = static_cast<int>(z_vals.size());
    int stride = l_max + 1;
    out.resize(static_cast<size_t>(n_z) * stride);
    if (n_z == 0 || l_max < 0) return;

    parallel_for(0, n_z, [&](int i) {
        sph_hankel1_array(l_max, z_vals[i], out.data() + static_cast<size_t>(i) * stride);
    }, 16);
}

void eval_sph_bessel_jy_batch(int l_max, const std::vector<c64>& z_vals,
                              std::vector<c64>& j_out, std::vector<c64>& y_out) {
    int n_z = static_cast<int>(z_vals.size());
    int stride = l_max + 1;
    j_out.resize(static_cast<size_t>(n_z) * stride);
    y_out.resize(static_cast<size_t>(n_z) * stride);
    if (n_z == 0 || l_max < 0) return;

    parallel_for(0, n_z, [&](int i) {
        size_t off = static_cast<size_t>(i) * stride;
        sph_bessel_jy_array(l_max, z_vals[i], j_out.data() + off, y_out.data() + off);
    }, 16);
}

void eval_mod_bessel_scaled_batch(int l_max, const std::vector<double>& x_vals,
                                  std::vector<double>& out) {
    int n_x = static_cast<int>(x_vals.size());
    int stride = l_max + 1;
    out.resize(static_cast<size_t>(n_x) * stride);
    if (n_x == 0 || l_max < 0) return;

    parallel_for(0, n_x, [&](int i) {
        mod_sph_bessel_scaled_array(l_max, x_vals[i], out.data() + static_cast<size_t>(i) * stride);
    }, 16);
}

void eval_sph_harm_batch(int l_max, const std::vector<double>& theta_rad,
                         const std::vector<double>& phi_rad, std::vector<c64>& out) {
    int n_pts = static_cast<int>(theta_rad.size());
    if (static_cast<int>(phi_rad.size()) != n_pts) {
        throw std::invalid_argument("eval_sph_harm_batch: theta_rad and phi_rad size mismatch");
    }
    int n_ch = n_channels(l_max);
    out.resize(static_cast<size_t>(n_pts) * n_ch);
    if (n_pts == 0 || l_max < 0) return;

    parallel_for(0, n_pts, [&](int i) {
        double ct = std::cos(theta_rad[i]);
        double st = std::abs(std::sin(theta_rad[i]));
        sph_harm_all(l_max, ct, st, phi_rad[i], out.data() + static_cast<size_t>(i) * n_ch);
    }, 32);
}

void eval_wigner_d_batch(int l_max, const std::vector<double>& beta_rad,
                         std::vector<double>& out) {
    int n_beta = static_cast<int>(beta_rad.size());
    int d_stride = wigner_d_total_size(l_max);
    out.resize(static_cast<size_t>(n_beta) * d_stride);
    if (n_beta == 0 || l_max < 0) return;
    if (l_max > 63) {
        throw std::invalid_argument("eval_wigner_d_batch supports l_max <= 63");
    }

    parallel_for(0, n_beta, [&](int i) {
        wigner_d_all(l_max, beta_rad[i], out.data() + static_cast<size_t>(i) * d_stride);
    }, 16);
}

void build_wigner_3j_000_sq_table(int l_max, int l_max_in, int l_max_p,
                                  std::vector<double>& table_out) {
    size_t s1 = static_cast<size_t>(l_max + 1);
    size_t s2 = static_cast<size_t>(l_max_in + 1);
    size_t s3 = static_cast<size_t>(l_max_p + 1);
    table_out.assign(s1 * s2 * s3, 0.0);

    parallel_for(0, static_cast<int>(s1), [&](int l) {
        for (int lp = 0; lp <= l_max_in; ++lp) {
            for (int lpp = 0; lpp <= l_max_p; ++lpp) {
                double w = wigner_3j_000(l, lp, lpp);
                table_out[(static_cast<size_t>(l) * s2 + lp) * s3 + lpp] = w * w;
            }
        }
    }, 1);
}

namespace {

/// Computes n-point Gauss-Legendre nodes x_i in (-1, 1) and weights w_i via Newton-Raphson.
void gauss_legendre_rule(int n, std::vector<double>& nodes, std::vector<double>& weights) {
    nodes.resize(n);
    weights.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 50; ++iter) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / static_cast<double>(j);
            }
            pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-15) break;
        }
        nodes[i] = -z;
        nodes[n - 1 - i] = z;
        double w = 2.0 / ((1.0 - z * z) * pp * pp);
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
}

} // namespace

double run_math_special_selftest() {
    double max_err = 0.0;

    // 1. Spherical Bessel Wronskian j_l(z)*y'_l(z) - j'_l(z)*y_l(z) == 1/z^2
    {
        constexpr int LMAX = 40;
        std::vector<c64> j(LMAX + 1), y(LMAX + 1), jp(LMAX + 1), yp(LMAX + 1);
        for (c64 z : {c64(2.3, 0.0), c64(15.7, 0.0), c64(3.1, 0.4), c64(28.5, 1.2)}) {
            sph_bessel_jy_deriv_array(LMAX, z, j.data(), y.data(), jp.data(), yp.data());
            c64 inv_z2 = 1.0 / (z * z);
            for (int l = 0; l <= LMAX; ++l) {
                c64 wr = j[l] * yp[l] - jp[l] * y[l];
                max_err = std::max(max_err, std::abs(wr - inv_z2) / std::abs(inv_z2));
            }
        }
    }

    // 2. Hankel h_l^{(1)}(x) == j_l(x) + i * y_l(x)
    {
        constexpr int LMAX = 25;
        std::vector<c64> h(LMAX + 1), j(LMAX + 1), y(LMAX + 1);
        c64 x(11.4, 0.0);
        sph_hankel1_array(LMAX, x, h.data());
        sph_bessel_jy_array(LMAX, x, j.data(), y.data());
        for (int l = 0; l <= LMAX; ++l) {
            c64 ref = j[l] + c64(0.0, 1.0) * y[l];
            max_err = std::max(max_err, std::abs(h[l] - ref) / std::abs(ref));
        }
    }

    // 3. Modified spherical Bessel sum rule: sum_{l=0}^{\infty} (2l+1) e^{-x} i_l(x) == 1
    {
        constexpr int LMAX = 60;
        std::vector<double> g(LMAX + 1);
        for (double x : {0.01, 1.5, 12.0}) {
            mod_sph_bessel_scaled_array(LMAX, x, g.data());
            double s = 0.0;
            for (int l = 0; l <= LMAX; ++l) s += (2 * l + 1) * g[l];
            max_err = std::max(max_err, std::abs(s - 1.0));
        }
    }

    // 4. Unsold theorem, Condon-Shortley sign, and unphased Ferrers polynomial
    {
        constexpr int LMAX = 40;
        std::vector<c64> Y(n_channels(LMAX));
        double th = 0.73, ph = 1.19;
        sph_harm_all(LMAX, std::cos(th), std::sin(th), ph, Y.data());
        for (int l = 0; l <= LMAX; ++l) {
            double s = 0.0;
            for (int m = -l; m <= l; ++m) s += std::norm(Y[lm_to_L(l, m)]);
            double ref = (2.0 * l + 1.0) / FOUR_PI;
            max_err = std::max(max_err, std::abs(s - ref) / ref);
        }
        c64 y11_ref = -std::sqrt(3.0 / (8.0 * PI)) * std::sin(th) * std::exp(c64(0.0, ph));
        max_err = std::max(max_err, std::abs(Y[lm_to_L(1, 1)] - y11_ref));
        max_err = std::max(max_err, std::abs(ferrers_Plm(3, 2, 0.5) - 5.625));
    }

    // 5. Wigner small-d orthogonality + exact Y_{lm}(beta, 0) relation
    {
        constexpr int LMAX = 35;
        std::vector<double> d(wigner_d_total_size(LMAX));
        std::vector<c64> Y(n_channels(LMAX));
        double beta = 0.87;
        wigner_d_all(LMAX, beta, d.data());
        sph_harm_all(LMAX, std::cos(beta), std::sin(beta), 0.0, Y.data());

        double d1_10 = d[wigner_d_offset(1) + (1 + 1) * 3 + (0 + 1)];
        max_err = std::max(max_err, std::abs(d1_10 + std::sin(beta) / std::sqrt(2.0)));

        for (int l = 0; l <= LMAX; ++l) {
            int dim = 2 * l + 1;
            int off = wigner_d_offset(l);
            for (int m = -l; m <= l; ++m) {
                double y_from_d = std::sqrt((2.0 * l + 1.0) * INV_4PI) *
                                  d[off + (m + l) * dim + (0 + l)];
                max_err = std::max(max_err, std::abs(Y[lm_to_L(l, m)] - c64(y_from_d, 0.0)));
            }
            for (int i = 0; i < dim; ++i) {
                for (int j = 0; j < dim; ++j) {
                    double dot = 0.0;
                    for (int k = 0; k < dim; ++k) {
                        dot += d[off + k * dim + i] * d[off + k * dim + j];
                    }
                    max_err = std::max(max_err, std::abs(dot - ((i == j) ? 1.0 : 0.0)));
                }
            }
        }
    }

    // 6. Gauss-Legendre spherical quadrature vs gaunt_coeff + l<=40 3j permutations + dipole completeness
    {
        constexpr int N_TH = 16;
        constexpr int N_PH = 32;
        std::vector<double> gl_x, gl_w;
        gauss_legendre_rule(N_TH, gl_x, gl_w);

        struct GauntCase { int l1, m1, l2, m2, l3, m3; };
        const GauntCase cases[] = {
            {1, 1, 0, 0, 1, 1},
            {2, -2, 1, -1, 1, -1},
            {4, 1, 3, -1, 3, 2},
            {5, 2, 4, 3, 3, -1},
            {6, -3, 5, -2, 3, -1}
        };
        for (const auto& gc : cases) {
            c64 num_int(0.0, 0.0);
            double dphi = TWO_PI / static_cast<double>(N_PH);
            for (int it = 0; it < N_TH; ++it) {
                double ct = gl_x[it];
                double st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
                c64 phi_sum(0.0, 0.0);
                for (int ip = 0; ip < N_PH; ++ip) {
                    double phi = dphi * static_cast<double>(ip);
                    c64 y1 = sph_harm_Ylm(gc.l1, gc.m1, ct, st, phi);
                    c64 y2 = sph_harm_Ylm(gc.l2, gc.m2, ct, st, phi);
                    c64 y3 = sph_harm_Ylm(gc.l3, gc.m3, ct, st, phi);
                    phi_sum += std::conj(y1) * y2 * y3;
                }
                num_int += gl_w[it] * dphi * phi_sum;
            }
            double analytic = gaunt_coeff(gc.l1, gc.m1, gc.l2, gc.m2, gc.l3, gc.m3);
            max_err = std::max(max_err, std::abs(num_int - c64(analytic, 0.0)));
        }

        // l <= 40 orthogonality & cyclic permutation check + stretched (40, 73, 33)
        for (int l1 = 0; l1 <= 40; l1 += 5) {
            for (int l2 = 0; l2 <= 40; l2 += 5) {
                for (int m1 : {-l1, -l1 / 2, 0, l1 / 3, l1}) {
                    for (int m2 : {-l2, -l2 / 3, 0, l2 / 2, l2}) {
                        int m3 = -(m1 + m2);
                        int l3_min = std::max(std::abs(l1 - l2), std::abs(m3));
                        double norm_sum = 0.0;
                        for (int l3 = l3_min; l3 <= l1 + l2; ++l3) {
                            double w1 = wigner_3j(l1, l2, l3, m1, m2, m3);
                            double w2 = wigner_3j(l2, l3, l1, m2, m3, m1);
                            max_err = std::max(max_err, std::abs(w1 - w2));
                            norm_sum += (2 * l3 + 1) * w1 * w1;
                        }
                        max_err = std::max(max_err, std::abs(norm_sum - 1.0));
                    }
                }
            }
        }
        double w_str1 = wigner_3j(40, 73, 33, -40, 73, -33);
        double w_str2 = wigner_3j(73, 33, 40, 73, -33, -40);
        max_err = std::max(max_err, std::abs(w_str1 - w_str2));

        // Dipole angular matrix completeness sum rule across s, p, d, f
        c64 eps[3] = {c64(0.3, 0.2), c64(-0.5, 0.4), c64(0.6, -0.1)};
        double eps_norm2 = std::norm(eps[0]) + std::norm(eps[1]) + std::norm(eps[2]);
        for (int lc = 0; lc <= 3; ++lc) {
            int q_rhs = dipole_rhs_count(lc);
            std::vector<c64> A_dip((2 * lc + 1) * q_rhs);
            compute_angular_dipole_matrix(lc, eps, A_dip.data());
            double sum2 = 0.0;
            for (const auto& v : A_dip) sum2 += std::norm(v);
            double ref = (2.0 * lc + 1.0) / 3.0 * eps_norm2;
            max_err = std::max(max_err, std::abs(sum2 - ref) / ref);
        }
    }

    return max_err;
}

} // namespace korringa::math
