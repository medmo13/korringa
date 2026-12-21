#include "taris/continuum.hpp"
#include "taris/gpu.hpp"
#include "taris/mpse.hpp"
#include "taris/taris.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace taris::detail {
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
    double* out_dy_im);
}  // namespace taris::detail

namespace taris::cont {

namespace {

using cd = std::complex<double>;
constexpr double kPi = 3.14159265358979323846;

cd matching_tan_delta(cd k_eff, cd log_deriv, cd j_l, cd y_l, cd dj_l, cd dy_l) {
    const cd num = k_eff * dj_l - log_deriv * j_l;
    const cd den = k_eff * dy_l - log_deriv * y_l;
    if (std::abs(den) < 1e-300 && std::abs(num) < 1e-300) {
        return cd(0.0, 0.0);
    }
    return num / den;
}

cd tan_delta_to_t(cd tan_d, cd* out_delta) {
    /* t_l = tan(delta) / (1 - i * tan(delta)) = exp(i * delta) * sin(delta) */
    const cd i_unit(0.0, 1.0);
    const cd t = tan_d / (1.0 - i_unit * tan_d);
    if (out_delta) {
        /* 2i * delta = ln(1 + 2i * t) */
        const cd s = 1.0 + 2.0 * i_unit * t;
        *out_delta = std::log(s) / (2.0 * i_unit);
    }
    return t;
}

/* 4-point O(h^4) cubic Lagrange interpolation of f(x) = r(x) V(x) at x = x_i + t*h, divided by r_target */
cd interp_v_cubic(
    const std::vector<double>& r,
    const std::vector<cd>& v,
    size_t i,
    size_t n_valid,
    double t,
    double r_target) {
    auto f = [&](size_t idx) -> cd { return r[idx] * v[idx]; };
    auto cubic4 = [&](size_t base, double s) -> cd {
        const double w0 = -(s - 1.0) * (s - 2.0) * (s - 3.0) / 6.0;
        const double w1 = s * (s - 2.0) * (s - 3.0) * 0.5;
        const double w2 = -s * (s - 1.0) * (s - 3.0) * 0.5;
        const double w3 = s * (s - 1.0) * (s - 2.0) / 6.0;
        return w0 * f(base) + w1 * f(base + 1) + w2 * f(base + 2) + w3 * f(base + 3);
    };
    cd rv;
    if (i >= 1 && i + 2 < n_valid) {
        rv = cubic4(i - 1, t + 1.0);
    } else if (i + 3 < n_valid) {
        rv = cubic4(i, t);
    } else if (i >= 2 && i + 1 < n_valid) {
        rv = cubic4(i - 2, t + 2.0);
    } else if (i + 1 < n_valid) {
        rv = (1.0 - t) * f(i) + t * f(i + 1);
    } else {
        rv = f(i);
    }
    return rv / r_target;
}

/* Solve complex NR Schrodinger equation on log mesh r[0..i_mt], then take a partial
 * final RK4 step from r[i_mt] to exact r_mt. Returns (log_deriv at r_mt, p_vec[0..nr-1],
 * p'(R_MT) normalized inside p_vec so P(R_MT) = p_mt).
 */
void integrate_nr_channel(
    int l,
    int z,
    double r_mt,
    size_t i_mt,
    size_t n_valid,
    double h,
    cd e_tot_ry,
    const std::vector<double>& r,
    const std::vector<cd>& v_ry,
    cd* out_log_deriv,
    std::vector<cd>& out_p,
    cd* out_p_mt) {
    const size_t nr = r.size();
    out_p.assign(nr, cd(0.0, 0.0));

    const double ll1 = static_cast<double>(l) * static_cast<double>(l + 1);
    const double r0 = r[0];
    cd y1(1.0, 0.0);
    cd y2(static_cast<double>(l + 1) - static_cast<double>(z) * r0 / static_cast<double>(l + 1), 0.0);
    out_p[0] = y1;

    for (size_t i = 0; i < i_mt; ++i) {
        const double ra = r[i];
        const double rb = r[i + 1];
        const double rm = std::sqrt(ra * rb);
        const cd va = v_ry[i];
        const cd vb = v_ry[i + 1];
        const cd vm = interp_v_cubic(r, v_ry, i, n_valid, 0.5, rm);

        auto rhs = [&](double rr, cd vv, cd u1, cd u2, cd& du1, cd& du2) {
            du1 = u2;
            du2 = u2 + (ll1 + (rr * rr) * (vv - e_tot_ry)) * u1;
        };

        cd k1a, k1b, k2a, k2b, k3a, k3b, k4a, k4b;
        rhs(ra, va, y1, y2, k1a, k1b);
        rhs(rm, vm, y1 + 0.5 * h * k1a, y2 + 0.5 * h * k1b, k2a, k2b);
        rhs(rm, vm, y1 + 0.5 * h * k2a, y2 + 0.5 * h * k2b, k3a, k3b);
        rhs(rb, vb, y1 + h * k3a, y2 + h * k3b, k4a, k4b);

        y1 += (h / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a);
        y2 += (h / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b);

        const double mag = std::max(std::abs(y1), std::abs(y2));
        if (mag > 1e80) {
            const double inv = 1.0 / mag;
            y1 *= inv;
            y2 *= inv;
            for (size_t k = 0; k <= i; ++k) out_p[k] *= inv;
        }
        out_p[i + 1] = y1;
    }

    cd y1_mt = y1;
    cd y2_mt = y2;
    const double dx_rem = std::log(r_mt / r[i_mt]);
    if (dx_rem > 1e-12 && i_mt + 1 < nr) {
        const double ra = r[i_mt];
        const double rb = r_mt;
        const double rm = std::sqrt(ra * rb);
        const cd va = v_ry[i_mt];
        const double frac = dx_rem / h;
        const cd vb = interp_v_cubic(r, v_ry, i_mt, n_valid, frac, rb);
        const cd vm = interp_v_cubic(r, v_ry, i_mt, n_valid, 0.5 * frac, rm);

        auto rhs = [&](double rr, cd vv, cd u1, cd u2, cd& du1, cd& du2) {
            du1 = u2;
            du2 = u2 + (ll1 + (rr * rr) * (vv - e_tot_ry)) * u1;
        };
        cd k1a, k1b, k2a, k2b, k3a, k3b, k4a, k4b;
        rhs(ra, va, y1_mt, y2_mt, k1a, k1b);
        rhs(rm, vm, y1_mt + 0.5 * dx_rem * k1a, y2_mt + 0.5 * dx_rem * k1b, k2a, k2b);
        rhs(rm, vm, y1_mt + 0.5 * dx_rem * k2a, y2_mt + 0.5 * dx_rem * k2b, k3a, k3b);
        rhs(rb, vb, y1_mt + dx_rem * k3a, y2_mt + dx_rem * k3b, k4a, k4b);

        y1_mt += (dx_rem / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a);
        y2_mt += (dx_rem / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b);
    }

    *out_p_mt = y1_mt;
    *out_log_deriv = (y2_mt / y1_mt - 1.0) / r_mt;
}

/* Koelling-Harmon scalar-relativistic coupled (P, Phi) in Hartree atomic units */
void integrate_sr_channel(
    int l,
    int z,
    double c_au,
    double r_mt,
    size_t i_mt,
    size_t n_valid,
    double h,
    cd e_tot_ha,
    const std::vector<double>& r,
    const std::vector<cd>& v_ha,
    cd* out_log_deriv,
    std::vector<cd>& out_p,
    std::vector<cd>& out_q,
    cd* out_p_mt) {
    const size_t nr = r.size();
    out_p.assign(nr, cd(0.0, 0.0));
    out_q.assign(nr, cd(0.0, 0.0));

    const double ll1 = static_cast<double>(l) * static_cast<double>(l + 1);
    const double two_c2 = 2.0 * c_au * c_au;
    const double inv_2c2 = 1.0 / two_c2;
    const double zeta = static_cast<double>(z) / c_au;
    const double r0 = r[0];

    cd p(1.0, 0.0);
    cd phi(0.0, 0.0);
    if (z > 0) {
        const double gamma = std::sqrt(std::max(1e-12, ll1 + 1.0 - zeta * zeta));
        const double c2_over_z = (c_au * c_au) / static_cast<double>(z);
        phi = cd(c2_over_z * (gamma - 1.0), 0.0);
    } else {
        const cd m0 = 1.0 + (e_tot_ha - v_ha[0]) * inv_2c2;
        if (l == 0) {
            phi = r0 * (v_ha[0] - e_tot_ha) / 3.0;
        } else {
            phi = static_cast<double>(l) / (2.0 * r0 * m0);
        }
    }
    out_p[0] = p;
    out_q[0] = phi / c_au; /* small component scale Q ~ Phi / c */

    auto rhs = [&](double rr, cd vv, cd pp, cd ph, cd& dp, cd& dph) {
        const cd rM = rr * (1.0 + (e_tot_ha - vv) * inv_2c2);
        dp = pp + 2.0 * rM * ph;
        dph = (ll1 / (2.0 * rM) + rr * (vv - e_tot_ha)) * pp - ph;
    };

    for (size_t i = 0; i < i_mt; ++i) {
        const double ra = r[i];
        const double rb = r[i + 1];
        const double rm = std::sqrt(ra * rb);
        const cd va = v_ha[i];
        const cd vb = v_ha[i + 1];
        const cd vm = interp_v_cubic(r, v_ha, i, n_valid, 0.5, rm);

        cd k1p, k1q, k2p, k2q, k3p, k3q, k4p, k4q;
        rhs(ra, va, p, phi, k1p, k1q);
        rhs(rm, vm, p + 0.5 * h * k1p, phi + 0.5 * h * k1q, k2p, k2q);
        rhs(rm, vm, p + 0.5 * h * k2p, phi + 0.5 * h * k2q, k3p, k3q);
        rhs(rb, vb, p + h * k3p, phi + h * k3q, k4p, k4q);

        p += (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        phi += (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);

        const double mag = std::max(std::abs(p), std::abs(phi));
        if (mag > 1e80) {
            const double inv = 1.0 / mag;
            p *= inv;
            phi *= inv;
            for (size_t k = 0; k <= i; ++k) {
                out_p[k] *= inv;
                out_q[k] *= inv;
            }
        }
        out_p[i + 1] = p;
        out_q[i + 1] = phi / c_au;
    }

    cd p_mt = p;
    cd phi_mt = phi;
    cd v_mt = v_ha[i_mt];
    const double dx_rem = std::log(r_mt / r[i_mt]);
    if (dx_rem > 1e-12 && i_mt + 1 < nr) {
        const double ra = r[i_mt];
        const double rb = r_mt;
        const double rm = std::sqrt(ra * rb);
        const cd va = v_ha[i_mt];
        const double frac = dx_rem / h;
        v_mt = interp_v_cubic(r, v_ha, i_mt, n_valid, frac, rb);
        const cd vm = interp_v_cubic(r, v_ha, i_mt, n_valid, 0.5 * frac, rm);

        cd k1p, k1q, k2p, k2q, k3p, k3q, k4p, k4q;
        rhs(ra, va, p_mt, phi_mt, k1p, k1q);
        rhs(rm, vm, p_mt + 0.5 * dx_rem * k1p, phi_mt + 0.5 * dx_rem * k1q, k2p, k2q);
        rhs(rm, vm, p_mt + 0.5 * dx_rem * k2p, phi_mt + 0.5 * dx_rem * k2q, k3p, k3q);
        rhs(rb, v_mt, p_mt + dx_rem * k3p, phi_mt + dx_rem * k3q, k4p, k4q);

        p_mt += (dx_rem / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        phi_mt += (dx_rem / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);
    }

    const cd m_mt = 1.0 + (e_tot_ha - v_mt) * inv_2c2;
    *out_p_mt = p_mt;
    *out_log_deriv = (2.0 * m_mt * phi_mt) / p_mt;
}

/* Full Dirac coupled (P_kappa, Q_kappa) in Hartree atomic units */
void integrate_dirac_channel(
    int kappa,
    int z,
    double c_au,
    double r_mt,
    size_t i_mt,
    size_t n_valid,
    double h,
    cd e_tot_ha,
    const std::vector<double>& r,
    const std::vector<cd>& v_ha,
    cd v0_ha,
    cd* out_log_deriv,
    std::vector<cd>& out_p,
    std::vector<cd>& out_q,
    cd* out_p_mt) {
    const size_t nr = r.size();
    out_p.assign(nr, cd(0.0, 0.0));
    out_q.assign(nr, cd(0.0, 0.0));

    const double kap = static_cast<double>(kappa);
    const double zeta = static_cast<double>(z) / c_au;
    const double gamma = std::sqrt(std::max(1e-12, kap * kap - zeta * zeta));
    const double two_c = 2.0 * c_au;
    const double inv_c = 1.0 / c_au;
    const double r0 = r[0];

    cd p(0.0, 0.0), q(0.0, 0.0);
    if (z == 0) {
        const cd emv0 = e_tot_ha - v_ha[0];
        if (kappa < 0) {
            p = cd(1.0, 0.0);
            q = -r0 * (emv0 * inv_c) / (2.0 * std::abs(kap) + 1.0);
        } else {
            q = cd(1.0, 0.0);
            p = r0 * (two_c + emv0 * inv_c) / (2.0 * kap + 1.0);
        }
    } else if (kappa < 0) {
        p = cd(1.0, 0.0);
        q = -(cd(zeta, 0.0) + r0 * e_tot_ha * inv_c) / (gamma - kap);
    } else {
        q = cd(1.0, 0.0);
        p = (cd(zeta, 0.0) + r0 * (two_c + e_tot_ha * inv_c)) / (gamma + kap);
    }
    out_p[0] = p;
    out_q[0] = q;

    auto rhs = [&](double rr, cd vv, cd pp, cd qq, cd& dp, cd& dq) {
        const cd emv_c = (e_tot_ha - vv) * inv_c;
        dp = -kap * pp + rr * (two_c + emv_c) * qq;
        dq = kap * qq - rr * emv_c * pp;
    };

    for (size_t i = 0; i < i_mt; ++i) {
        const double ra = r[i];
        const double rb = r[i + 1];
        const double rm = std::sqrt(ra * rb);
        const cd va = v_ha[i];
        const cd vb = v_ha[i + 1];
        const cd vm = interp_v_cubic(r, v_ha, i, n_valid, 0.5, rm);

        cd k1p, k1q, k2p, k2q, k3p, k3q, k4p, k4q;
        rhs(ra, va, p, q, k1p, k1q);
        rhs(rm, vm, p + 0.5 * h * k1p, q + 0.5 * h * k1q, k2p, k2q);
        rhs(rm, vm, p + 0.5 * h * k2p, q + 0.5 * h * k2q, k3p, k3q);
        rhs(rb, vb, p + h * k3p, q + h * k3q, k4p, k4q);

        p += (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        q += (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);

        const double mag = std::max(std::abs(p), std::abs(q));
        if (mag > 1e80) {
            const double inv = 1.0 / mag;
            p *= inv;
            q *= inv;
            for (size_t k = 0; k <= i; ++k) {
                out_p[k] *= inv;
                out_q[k] *= inv;
            }
        }
        out_p[i + 1] = p;
        out_q[i + 1] = q;
    }

    cd p_mt = p;
    cd q_mt = q;
    const double dx_rem = std::log(r_mt / r[i_mt]);
    if (dx_rem > 1e-12 && i_mt + 1 < nr) {
        const double ra = r[i_mt];
        const double rb = r_mt;
        const double rm = std::sqrt(ra * rb);
        const cd va = v_ha[i_mt];
        const double frac = dx_rem / h;
        const cd vb = interp_v_cubic(r, v_ha, i_mt, n_valid, frac, rb);
        const cd vm = interp_v_cubic(r, v_ha, i_mt, n_valid, 0.5 * frac, rm);

        cd k1p, k1q, k2p, k2q, k3p, k3q, k4p, k4q;
        rhs(ra, va, p_mt, q_mt, k1p, k1q);
        rhs(rm, vm, p_mt + 0.5 * dx_rem * k1p, q_mt + 0.5 * dx_rem * k1q, k2p, k2q);
        rhs(rm, vm, p_mt + 0.5 * dx_rem * k2p, q_mt + 0.5 * dx_rem * k2q, k3p, k3q);
        rhs(rb, vb, p_mt + dx_rem * k3p, q_mt + dx_rem * k3q, k4p, k4q);

        p_mt += (dx_rem / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        q_mt += (dx_rem / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);
    }

    *out_p_mt = p_mt;
    *out_log_deriv = (-kap - 1.0) / r_mt + (two_c + (e_tot_ha - v0_ha) * inv_c) * (q_mt / p_mt);
}

struct PrecompNR {
    std::vector<double> a_node_re, a_node_im;
    std::vector<double> a_mid_re, a_mid_im;
    double dx_rem = 0.0;
    double a_rem_b_re = 0.0, a_rem_b_im = 0.0;
    double a_rem_m_re = 0.0, a_rem_m_im = 0.0;
};

struct PrecompSR {
    std::vector<double> two_rM_node_re, two_rM_node_im;
    std::vector<double> inv_2rM_node_re, inv_2rM_node_im;
    std::vector<double> r_vme_node_re, r_vme_node_im;
    std::vector<double> two_rM_mid_re, two_rM_mid_im;
    std::vector<double> inv_2rM_mid_re, inv_2rM_mid_im;
    std::vector<double> r_vme_mid_re, r_vme_mid_im;
    double dx_rem = 0.0;
    double two_rM_rb_re = 0.0, two_rM_rb_im = 0.0;
    double inv_2rM_rb_re = 0.0, inv_2rM_rb_im = 0.0;
    double r_vme_rb_re = 0.0, r_vme_rb_im = 0.0;
    double two_rM_rm_re = 0.0, two_rM_rm_im = 0.0;
    double inv_2rM_rm_re = 0.0, inv_2rM_rm_im = 0.0;
    double r_vme_rm_re = 0.0, r_vme_rm_im = 0.0;
    cd m_mt{};
};

struct PrecompDirac {
    std::vector<double> cp_node_re, cp_node_im;
    std::vector<double> cq_node_re, cq_node_im;
    std::vector<double> cp_mid_re, cp_mid_im;
    std::vector<double> cq_mid_re, cq_mid_im;
    double dx_rem = 0.0;
    double cp_rb_re = 0.0, cp_rb_im = 0.0;
    double cq_rb_re = 0.0, cq_rb_im = 0.0;
    double cp_rm_re = 0.0, cp_rm_im = 0.0;
    double cq_rm_re = 0.0, cq_rm_im = 0.0;
};

struct ProtoCache {
    size_t i_mt = 0;
    size_t i_eval_max = 0;
    double h = 0.0;
    double dx_rem = 0.0;
    bool has_rem = false;
    std::vector<double> r_mid;
    std::vector<double> rs;
    std::vector<double> u_rs;
};

struct SolveScratch {
    std::vector<cd> v_ry;
    std::vector<cd> v_ha;
    std::vector<cd> rv;
    PrecompNR pc_nr;
    PrecompSR pc_sr;
    PrecompDirac pc_dir;
};

ProtoCache build_proto_cache(const mt::PrototypePotential& proto, double* out_rs_min, double* out_rs_max) {
    ProtoCache c{};
    const size_t nr = proto.r.size();
    size_t i_mt = 0;
    while (i_mt + 1 < nr && proto.r[i_mt + 1] <= proto.r_mt_bohr) {
        ++i_mt;
    }
    const size_t i_eval_max = std::min(nr, i_mt + 3);
    c.i_mt = i_mt;
    c.i_eval_max = i_eval_max;
    c.h = std::log(proto.r.back() / proto.r.front()) / static_cast<double>(nr - 1);
    c.dx_rem = std::log(proto.r_mt_bohr / proto.r[i_mt]);
    c.has_rem = (c.dx_rem > 1e-12 && i_mt + 1 < nr);

    c.r_mid.resize(i_mt);
    for (size_t i = 0; i < i_mt; ++i) {
        c.r_mid[i] = std::sqrt(proto.r[i] * proto.r[i + 1]);
    }

    c.rs.resize(i_eval_max);
    c.u_rs.resize(i_eval_max);
    constexpr double kInv4Pi = 1.0 / (4.0 * kPi);
    constexpr double kThreeOver4Pi = 3.0 / (4.0 * kPi);
    double rmin = 1e30;
    double rmax = 0.0;
    for (size_t i = 0; i < i_eval_max; ++i) {
        const double ri = proto.r[i];
        const double rho_i = std::max(1e-30, proto.rho_rad[i] * (kInv4Pi / (ri * ri)));
        const double rs_i = std::cbrt(kThreeOver4Pi / rho_i);
        c.rs[i] = rs_i;
        c.u_rs[i] = std::log(std::max(rs_i, 1e-6));
        if (rs_i < rmin) rmin = rs_i;
        if (rs_i > rmax) rmax = rs_i;
    }
    if (out_rs_min) *out_rs_min = rmin;
    if (out_rs_max) *out_rs_max = rmax;
    return c;
}

inline double eval_chebyshev_local(const double* c, int n, double a, double b, double x) {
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

inline double eval_hl_real_from_u(const mt::HlEnergyTable& tbl, double rs_i, double u_i) {
    const double rs_safe = std::max(rs_i, 1e-6);
    if (rs_safe < tbl.rs_min || rs_safe > tbl.rs_max) {
        return mt::eval_hl_real_fast(tbl, rs_safe);
    }
    if (!tbl.has_cusp) {
        return eval_chebyshev_local(tbl.c_left, tbl.n_left, tbl.u_min, tbl.u_max, u_i);
    }
    if (u_i <= tbl.u_cusp) {
        return eval_chebyshev_local(
            tbl.c_left, tbl.n_left, 0.0, tbl.s_left_max, std::sqrt(std::max(0.0, tbl.u_cusp - u_i)));
    }
    return eval_chebyshev_local(
        tbl.c_right, tbl.n_right, 0.0, tbl.s_right_max, std::sqrt(std::max(0.0, u_i - tbl.u_cusp)));
}

/* 4-point O(h^4) cubic Lagrange interpolation of precomputed rv[idx] = r[idx]*v[idx] at x = x_i + t*h */
inline cd interp_rv_cubic(const std::vector<cd>& rv, size_t i, size_t n_valid, double t) {
    auto cubic4 = [&](size_t base, double s) -> cd {
        const double w0 = -(s - 1.0) * (s - 2.0) * (s - 3.0) / 6.0;
        const double w1 = s * (s - 2.0) * (s - 3.0) * 0.5;
        const double w2 = -s * (s - 1.0) * (s - 3.0) * 0.5;
        const double w3 = s * (s - 1.0) * (s - 2.0) / 6.0;
        return w0 * rv[base] + w1 * rv[base + 1] + w2 * rv[base + 2] + w3 * rv[base + 3];
    };
    if (i >= 1 && i + 2 < n_valid) {
        return cubic4(i - 1, t + 1.0);
    }
    if (i + 3 < n_valid) {
        return cubic4(i, t);
    }
    if (i >= 2 && i + 1 < n_valid) {
        return cubic4(i - 2, t + 2.0);
    }
    if (i + 1 < n_valid) {
        return (1.0 - t) * rv[i] + t * rv[i + 1];
    }
    return rv[i];
}

inline cd interp_rv_mid(const std::vector<cd>& rv, size_t i, size_t n_valid) {
    if (i >= 1 && i + 2 < n_valid) {
        return -0.0625 * rv[i - 1] + 0.5625 * rv[i] + 0.5625 * rv[i + 1] - 0.0625 * rv[i + 2];
    }
    return interp_rv_cubic(rv, i, n_valid, 0.5);
}

constexpr double kRescaleThreshold = 1e80;
constexpr double kRescaleGuard = 0.70710678118654752440e80; /* 1e80 / sqrt(2) */

/* 4-wide SoA SIMD-friendly batched RK4 integrator for NR channels l_arr[0..count-1] (1 <= count <= 4) */
void integrate_nr_batch4(
    const int l_arr[4],
    int count,
    int z,
    double r_mt,
    size_t i_mt,
    size_t nr,
    double h,
    double r0,
    const PrecompNR& pc,
    bool store_wf,
    cd out_log_deriv[4],
    std::vector<cd>* out_p[4],
    cd out_p_mt[4]) {
    if (count <= 0) return;

    alignas(32) double ll1[4];
    alignas(32) double y1r[4], y1i[4], y2r[4], y2i[4];

    for (int j = 0; j < count; ++j) {
        const int l = l_arr[j];
        ll1[j] = static_cast<double>(l) * static_cast<double>(l + 1);
        y1r[j] = 1.0;
        y1i[j] = 0.0;
        y2r[j] = static_cast<double>(l + 1) - static_cast<double>(z) * r0 / static_cast<double>(l + 1);
        y2i[j] = 0.0;
        if (store_wf) {
            out_p[j]->assign(nr, cd(0.0, 0.0));
            (*out_p[j])[0] = cd(1.0, 0.0);
        }
    }
    for (int j = count; j < 4; ++j) {
        ll1[j] = ll1[count - 1];
        y1r[j] = y1r[count - 1];
        y1i[j] = y1i[count - 1];
        y2r[j] = y2r[count - 1];
        y2i[j] = y2i[count - 1];
    }

    const double h_half = 0.5 * h;
    const double h_sixth = h / 6.0;
    const double* __restrict a_nr = pc.a_node_re.data();
    const double* __restrict a_ni = pc.a_node_im.data();
    const double* __restrict a_mr = pc.a_mid_re.data();
    const double* __restrict a_mi = pc.a_mid_im.data();

    double aar = a_nr[0], aai = a_ni[0];
    for (size_t i = 0; i < i_mt; ++i) {
        const double amr = a_mr[i], ami = a_mi[i];
        const double abr = a_nr[i + 1], abi = a_ni[i + 1];

        for (int j = 0; j < 4; ++j) {
            const double aar_j = ll1[j] + aar;
            const double amr_j = ll1[j] + amr;
            const double abr_j = ll1[j] + abr;

            const double u1r = y1r[j], u1i = y1i[j];
            const double u2r = y2r[j], u2i = y2i[j];

            const double k1ar = u2r, k1ai = u2i;
            const double k1br = u2r + aar_j * u1r - aai * u1i;
            const double k1bi = u2i + aar_j * u1i + aai * u1r;

            const double u1r2 = u1r + h_half * k1ar, u1i2 = u1i + h_half * k1ai;
            const double u2r2 = u2r + h_half * k1br, u2i2 = u2i + h_half * k1bi;
            const double k2ar = u2r2, k2ai = u2i2;
            const double k2br = u2r2 + amr_j * u1r2 - ami * u1i2;
            const double k2bi = u2i2 + amr_j * u1i2 + ami * u1r2;

            const double u1r3 = u1r + h_half * k2ar, u1i3 = u1i + h_half * k2ai;
            const double u2r3 = u2r + h_half * k2br, u2i3 = u2i + h_half * k2bi;
            const double k3ar = u2r3, k3ai = u2i3;
            const double k3br = u2r3 + amr_j * u1r3 - ami * u1i3;
            const double k3bi = u2i3 + amr_j * u1i3 + ami * u1r3;

            const double u1r4 = u1r + h * k3ar, u1i4 = u1i + h * k3ai;
            const double u2r4 = u2r + h * k3br, u2i4 = u2i + h * k3bi;
            const double k4ar = u2r4, k4ai = u2i4;
            const double k4br = u2r4 + abr_j * u1r4 - abi * u1i4;
            const double k4bi = u2i4 + abr_j * u1i4 + abi * u1r4;

            y1r[j] = u1r + h_sixth * (k1ar + 2.0 * (k2ar + k3ar) + k4ar);
            y1i[j] = u1i + h_sixth * (k1ai + 2.0 * (k2ai + k3ai) + k4ai);
            y2r[j] = u2r + h_sixth * (k1br + 2.0 * (k2br + k3br) + k4br);
            y2i[j] = u2i + h_sixth * (k1bi + 2.0 * (k2bi + k3bi) + k4bi);
        }

        aar = abr;
        aai = abi;

        double mx = 0.0;
        for (int j = 0; j < 4; ++j) {
            const double m = std::max(
                std::max(std::abs(y1r[j]), std::abs(y1i[j])),
                std::max(std::abs(y2r[j]), std::abs(y2i[j])));
            if (m > mx) mx = m;
        }
        if (mx > kRescaleGuard) {
            for (int j = 0; j < 4; ++j) {
                const double mag = std::max(std::hypot(y1r[j], y1i[j]), std::hypot(y2r[j], y2i[j]));
                if (mag > kRescaleThreshold) {
                    const double inv = 1.0 / mag;
                    y1r[j] *= inv;
                    y1i[j] *= inv;
                    y2r[j] *= inv;
                    y2i[j] *= inv;
                    if (store_wf && j < count) {
                        cd* pj = out_p[j]->data();
                        for (size_t k = 0; k <= i; ++k) pj[k] *= inv;
                    }
                }
            }
        }
        if (store_wf) {
            for (int j = 0; j < count; ++j) {
                (*out_p[j])[i + 1] = cd(y1r[j], y1i[j]);
            }
        }
    }

    if (pc.dx_rem > 1e-12 && i_mt + 1 < nr) {
        const double dr = pc.dx_rem;
        const double dr_half = 0.5 * dr;
        const double dr_sixth = dr / 6.0;
        const double ra_r = a_nr[i_mt], ra_i = a_ni[i_mt];
        const double rm_r = pc.a_rem_m_re, rm_i = pc.a_rem_m_im;
        const double rb_r = pc.a_rem_b_re, rb_i = pc.a_rem_b_im;

        for (int j = 0; j < count; ++j) {
            const double aar_j = ll1[j] + ra_r;
            const double amr_j = ll1[j] + rm_r;
            const double abr_j = ll1[j] + rb_r;

            const double u1r = y1r[j], u1i = y1i[j];
            const double u2r = y2r[j], u2i = y2i[j];

            const double k1ar = u2r, k1ai = u2i;
            const double k1br = u2r + aar_j * u1r - ra_i * u1i;
            const double k1bi = u2i + aar_j * u1i + ra_i * u1r;

            const double u1r2 = u1r + dr_half * k1ar, u1i2 = u1i + dr_half * k1ai;
            const double u2r2 = u2r + dr_half * k1br, u2i2 = u2i + dr_half * k1bi;
            const double k2ar = u2r2, k2ai = u2i2;
            const double k2br = u2r2 + amr_j * u1r2 - rm_i * u1i2;
            const double k2bi = u2i2 + amr_j * u1i2 + rm_i * u1r2;

            const double u1r3 = u1r + dr_half * k2ar, u1i3 = u1i + dr_half * k2ai;
            const double u2r3 = u2r + dr_half * k2br, u2i3 = u2i + dr_half * k2bi;
            const double k3ar = u2r3, k3ai = u2i3;
            const double k3br = u2r3 + amr_j * u1r3 - rm_i * u1i3;
            const double k3bi = u2i3 + amr_j * u1i3 + rm_i * u1r3;

            const double u1r4 = u1r + dr * k3ar, u1i4 = u1i + dr * k3ai;
            const double u2r4 = u2r + dr * k3br, u2i4 = u2i + dr * k3bi;
            const double k4ar = u2r4, k4ai = u2i4;
            const double k4br = u2r4 + abr_j * u1r4 - rb_i * u1i4;
            const double k4bi = u2i4 + abr_j * u1i4 + rb_i * u1r4;

            y1r[j] = u1r + dr_sixth * (k1ar + 2.0 * (k2ar + k3ar) + k4ar);
            y1i[j] = u1i + dr_sixth * (k1ai + 2.0 * (k2ai + k3ai) + k4ai);
            y2r[j] = u2r + dr_sixth * (k1br + 2.0 * (k2br + k3br) + k4br);
            y2i[j] = u2i + dr_sixth * (k1bi + 2.0 * (k2bi + k3bi) + k4bi);
        }
    }

    for (int j = 0; j < count; ++j) {
        const cd y1_mt(y1r[j], y1i[j]);
        const cd y2_mt(y2r[j], y2i[j]);
        out_p_mt[j] = y1_mt;
        out_log_deriv[j] = (y2_mt / y1_mt - 1.0) / r_mt;
    }
}

/* 4-wide SoA SIMD-friendly batched RK4 integrator for Koelling-Harmon SR channels */
void integrate_sr_batch4(
    const int l_arr[4],
    int count,
    int z,
    double c_au,
    size_t i_mt,
    size_t nr,
    double h,
    double r0,
    cd e_tot_ha,
    const cd& v0_ha_node,
    const PrecompSR& pc,
    bool store_wf,
    cd out_log_deriv[4],
    std::vector<cd>* out_p[4],
    std::vector<cd>* out_q[4],
    cd out_p_mt[4]) {
    if (count <= 0) return;

    const double inv_2c2 = 1.0 / (2.0 * c_au * c_au);
    const double inv_c = 1.0 / c_au;
    const double zeta = static_cast<double>(z) * inv_c;

    alignas(32) double ll1[4];
    alignas(32) double pr[4], pi[4], qr[4], qi[4];

    for (int j = 0; j < count; ++j) {
        const int l = l_arr[j];
        ll1[j] = static_cast<double>(l) * static_cast<double>(l + 1);
        cd p(1.0, 0.0);
        cd phi(0.0, 0.0);
        if (z > 0) {
            const double gamma = std::sqrt(std::max(1e-12, ll1[j] + 1.0 - zeta * zeta));
            const double c2_over_z = (c_au * c_au) / static_cast<double>(z);
            phi = cd(c2_over_z * (gamma - 1.0), 0.0);
        } else {
            const cd m0 = 1.0 + (e_tot_ha - v0_ha_node) * inv_2c2;
            if (l == 0) {
                phi = r0 * (v0_ha_node - e_tot_ha) / 3.0;
            } else {
                phi = static_cast<double>(l) / (2.0 * r0 * m0);
            }
        }
        pr[j] = p.real(); pi[j] = p.imag();
        qr[j] = phi.real(); qi[j] = phi.imag();
        if (store_wf) {
            out_p[j]->assign(nr, cd(0.0, 0.0));
            out_q[j]->assign(nr, cd(0.0, 0.0));
            (*out_p[j])[0] = p;
            (*out_q[j])[0] = phi * inv_c;
        }
    }
    for (int j = count; j < 4; ++j) {
        ll1[j] = ll1[count - 1];
        pr[j] = pr[count - 1]; pi[j] = pi[count - 1];
        qr[j] = qr[count - 1]; qi[j] = qi[count - 1];
    }

    const double h_half = 0.5 * h;
    const double h_sixth = h / 6.0;
    const double* __restrict trm_nr = pc.two_rM_node_re.data();
    const double* __restrict trm_ni = pc.two_rM_node_im.data();
    const double* __restrict itr_nr = pc.inv_2rM_node_re.data();
    const double* __restrict itr_ni = pc.inv_2rM_node_im.data();
    const double* __restrict rve_nr = pc.r_vme_node_re.data();
    const double* __restrict rve_ni = pc.r_vme_node_im.data();

    const double* __restrict trm_mr = pc.two_rM_mid_re.data();
    const double* __restrict trm_mi = pc.two_rM_mid_im.data();
    const double* __restrict itr_mr = pc.inv_2rM_mid_re.data();
    const double* __restrict itr_mi = pc.inv_2rM_mid_im.data();
    const double* __restrict rve_mr = pc.r_vme_mid_re.data();
    const double* __restrict rve_mi = pc.r_vme_mid_im.data();

    double a_tr = trm_nr[0], a_ti = trm_ni[0];
    double a_ir = itr_nr[0], a_ii = itr_ni[0];
    double a_vr = rve_nr[0], a_vi = rve_ni[0];

    for (size_t i = 0; i < i_mt; ++i) {
        const double m_tr = trm_mr[i], m_ti = trm_mi[i];
        const double m_ir = itr_mr[i], m_ii = itr_mi[i];
        const double m_vr = rve_mr[i], m_vi = rve_mi[i];
        const double b_tr = trm_nr[i + 1], b_ti = trm_ni[i + 1];
        const double b_ir = itr_nr[i + 1], b_ii = itr_ni[i + 1];
        const double b_vr = rve_nr[i + 1], b_vi = rve_ni[i + 1];

        for (int j = 0; j < 4; ++j) {
            const double lj = ll1[j];
            const double a_pr = lj * a_ir + a_vr, a_pi = lj * a_ii + a_vi;
            const double m_pr = lj * m_ir + m_vr, m_pi = lj * m_ii + m_vi;
            const double b_pr = lj * b_ir + b_vr, b_pi = lj * b_ii + b_vi;

            const double p0r = pr[j], p0i = pi[j];
            const double q0r = qr[j], q0i = qi[j];

            const double k1pr = p0r + a_tr * q0r - a_ti * q0i;
            const double k1pi = p0i + a_tr * q0i + a_ti * q0r;
            const double k1qr = a_pr * p0r - a_pi * p0i - q0r;
            const double k1qi = a_pr * p0i + a_pi * p0r - q0i;

            const double p2r = p0r + h_half * k1pr, p2i = p0i + h_half * k1pi;
            const double q2r = q0r + h_half * k1qr, q2i = q0i + h_half * k1qi;
            const double k2pr = p2r + m_tr * q2r - m_ti * q2i;
            const double k2pi = p2i + m_tr * q2i + m_ti * q2r;
            const double k2qr = m_pr * p2r - m_pi * p2i - q2r;
            const double k2qi = m_pr * p2i + m_pi * p2r - q2i;

            const double p3r = p0r + h_half * k2pr, p3i = p0i + h_half * k2pi;
            const double q3r = q0r + h_half * k2qr, q3i = q0i + h_half * k2qi;
            const double k3pr = p3r + m_tr * q3r - m_ti * q3i;
            const double k3pi = p3i + m_tr * q3i + m_ti * q3r;
            const double k3qr = m_pr * p3r - m_pi * p3i - q3r;
            const double k3qi = m_pr * p3i + m_pi * p3r - q3i;

            const double p4r = p0r + h * k3pr, p4i = p0i + h * k3pi;
            const double q4r = q0r + h * k3qr, q4i = q0i + h * k3qi;
            const double k4pr = p4r + b_tr * q4r - b_ti * q4i;
            const double k4pi = p4i + b_tr * q4i + b_ti * q4r;
            const double k4qr = b_pr * p4r - b_pi * p4i - q4r;
            const double k4qi = b_pr * p4i + b_pi * p4r - q4i;

            pr[j] = p0r + h_sixth * (k1pr + 2.0 * (k2pr + k3pr) + k4pr);
            pi[j] = p0i + h_sixth * (k1pi + 2.0 * (k2pi + k3pi) + k4pi);
            qr[j] = q0r + h_sixth * (k1qr + 2.0 * (k2qr + k3qr) + k4qr);
            qi[j] = q0i + h_sixth * (k1qi + 2.0 * (k2qi + k3qi) + k4qi);
        }

        a_tr = b_tr; a_ti = b_ti;
        a_ir = b_ir; a_ii = b_ii;
        a_vr = b_vr; a_vi = b_vi;

        double mx = 0.0;
        for (int j = 0; j < 4; ++j) {
            const double m = std::max(
                std::max(std::abs(pr[j]), std::abs(pi[j])),
                std::max(std::abs(qr[j]), std::abs(qi[j])));
            if (m > mx) mx = m;
        }
        if (mx > kRescaleGuard) {
            for (int j = 0; j < 4; ++j) {
                const double mag = std::max(std::hypot(pr[j], pi[j]), std::hypot(qr[j], qi[j]));
                if (mag > kRescaleThreshold) {
                    const double inv = 1.0 / mag;
                    pr[j] *= inv; pi[j] *= inv;
                    qr[j] *= inv; qi[j] *= inv;
                    if (store_wf && j < count) {
                        cd* pj = out_p[j]->data();
                        cd* qj = out_q[j]->data();
                        for (size_t k = 0; k <= i; ++k) {
                            pj[k] *= inv;
                            qj[k] *= inv;
                        }
                    }
                }
            }
        }
        if (store_wf) {
            for (int j = 0; j < count; ++j) {
                (*out_p[j])[i + 1] = cd(pr[j], pi[j]);
                (*out_q[j])[i + 1] = cd(qr[j], qi[j]) * inv_c;
            }
        }
    }

    if (pc.dx_rem > 1e-12 && i_mt + 1 < nr) {
        const double dr = pc.dx_rem;
        const double dr_half = 0.5 * dr;
        const double dr_sixth = dr / 6.0;
        const double r_a_tr = trm_nr[i_mt], r_a_ti = trm_ni[i_mt];
        const double r_a_ir = itr_nr[i_mt], r_a_ii = itr_ni[i_mt];
        const double r_a_vr = rve_nr[i_mt], r_a_vi = rve_ni[i_mt];
        const double r_m_tr = pc.two_rM_rm_re, r_m_ti = pc.two_rM_rm_im;
        const double r_m_ir = pc.inv_2rM_rm_re, r_m_ii = pc.inv_2rM_rm_im;
        const double r_m_vr = pc.r_vme_rm_re, r_m_vi = pc.r_vme_rm_im;
        const double r_b_tr = pc.two_rM_rb_re, r_b_ti = pc.two_rM_rb_im;
        const double r_b_ir = pc.inv_2rM_rb_re, r_b_ii = pc.inv_2rM_rb_im;
        const double r_b_vr = pc.r_vme_rb_re, r_b_vi = pc.r_vme_rb_im;

        for (int j = 0; j < count; ++j) {
            const double lj = ll1[j];
            const double a_pr = lj * r_a_ir + r_a_vr, a_pi = lj * r_a_ii + r_a_vi;
            const double m_pr = lj * r_m_ir + r_m_vr, m_pi = lj * r_m_ii + r_m_vi;
            const double b_pr = lj * r_b_ir + r_b_vr, b_pi = lj * r_b_ii + r_b_vi;

            const double p0r = pr[j], p0i = pi[j];
            const double q0r = qr[j], q0i = qi[j];

            const double k1pr = p0r + r_a_tr * q0r - r_a_ti * q0i;
            const double k1pi = p0i + r_a_tr * q0i + r_a_ti * q0r;
            const double k1qr = a_pr * p0r - a_pi * p0i - q0r;
            const double k1qi = a_pr * p0i + a_pi * p0r - q0i;

            const double p2r = p0r + dr_half * k1pr, p2i = p0i + dr_half * k1pi;
            const double q2r = q0r + dr_half * k1qr, q2i = q0i + dr_half * k1qi;
            const double k2pr = p2r + r_m_tr * q2r - r_m_ti * q2i;
            const double k2pi = p2i + r_m_tr * q2i + r_m_ti * q2r;
            const double k2qr = m_pr * p2r - m_pi * p2i - q2r;
            const double k2qi = m_pr * p2i + m_pi * p2r - q2i;

            const double p3r = p0r + dr_half * k2pr, p3i = p0i + dr_half * k2pi;
            const double q3r = q0r + dr_half * k2qr, q3i = q0i + dr_half * k2qi;
            const double k3pr = p3r + r_m_tr * q3r - r_m_ti * q3i;
            const double k3pi = p3i + r_m_tr * q3i + r_m_ti * q3r;
            const double k3qr = m_pr * p3r - m_pi * p3i - q3r;
            const double k3qi = m_pr * p3i + m_pi * p3r - q3i;

            const double p4r = p0r + dr * k3pr, p4i = p0i + dr * k3pi;
            const double q4r = q0r + dr * k3qr, q4i = q0i + dr * k3qi;
            const double k4pr = p4r + r_b_tr * q4r - r_b_ti * q4i;
            const double k4pi = p4i + r_b_tr * q4i + r_b_ti * q4r;
            const double k4qr = b_pr * p4r - b_pi * p4i - q4r;
            const double k4qi = b_pr * p4i + b_pi * p4r - q4i;

            pr[j] = p0r + dr_sixth * (k1pr + 2.0 * (k2pr + k3pr) + k4pr);
            pi[j] = p0i + dr_sixth * (k1pi + 2.0 * (k2pi + k3pi) + k4pi);
            qr[j] = q0r + dr_sixth * (k1qr + 2.0 * (k2qr + k3qr) + k4qr);
            qi[j] = q0i + dr_sixth * (k1qi + 2.0 * (k2qi + k3qi) + k4qi);
        }
    }

    const cd two_m_mt = 2.0 * pc.m_mt;
    for (int j = 0; j < count; ++j) {
        const cd p_mt(pr[j], pi[j]);
        const cd phi_mt(qr[j], qi[j]);
        out_p_mt[j] = p_mt;
        out_log_deriv[j] = (two_m_mt * phi_mt) / p_mt;
    }
}

/* 4-wide SoA SIMD-friendly batched RK4 integrator for full Dirac channels */
void integrate_dirac_batch4(
    const int kappa_arr[4],
    int count,
    int z,
    double c_au,
    double r_mt,
    size_t i_mt,
    size_t nr,
    double h,
    double r0,
    cd e_tot_ha,
    const cd& v0_ha_node,
    const cd& v0_ha,
    const PrecompDirac& pc,
    bool store_wf,
    cd out_log_deriv[4],
    std::vector<cd>* out_p[4],
    std::vector<cd>* out_q[4],
    cd out_p_mt[4]) {
    if (count <= 0) return;

    const double inv_c = 1.0 / c_au;
    const double two_c = 2.0 * c_au;
    const double zeta = static_cast<double>(z) * inv_c;

    alignas(32) double kap[4];
    alignas(32) double pr[4], pi[4], qr[4], qi[4];

    for (int j = 0; j < count; ++j) {
        const int kappa = kappa_arr[j];
        const double kj = static_cast<double>(kappa);
        kap[j] = kj;
        const double gamma = std::sqrt(std::max(1e-12, kj * kj - zeta * zeta));
        cd p(0.0, 0.0), q(0.0, 0.0);
        if (z == 0) {
            const cd emv0 = e_tot_ha - v0_ha_node;
            if (kappa < 0) {
                p = cd(1.0, 0.0);
                q = -r0 * (emv0 * inv_c) / (2.0 * std::abs(kj) + 1.0);
            } else {
                q = cd(1.0, 0.0);
                p = r0 * (two_c + emv0 * inv_c) / (2.0 * kj + 1.0);
            }
        } else if (kappa < 0) {
            p = cd(1.0, 0.0);
            q = -(cd(zeta, 0.0) + r0 * e_tot_ha * inv_c) / (gamma - kj);
        } else {
            q = cd(1.0, 0.0);
            p = (cd(zeta, 0.0) + r0 * (two_c + e_tot_ha * inv_c)) / (gamma + kj);
        }
        pr[j] = p.real(); pi[j] = p.imag();
        qr[j] = q.real(); qi[j] = q.imag();
        if (store_wf) {
            out_p[j]->assign(nr, cd(0.0, 0.0));
            out_q[j]->assign(nr, cd(0.0, 0.0));
            (*out_p[j])[0] = p;
            (*out_q[j])[0] = q;
        }
    }
    for (int j = count; j < 4; ++j) {
        kap[j] = kap[count - 1];
        pr[j] = pr[count - 1]; pi[j] = pi[count - 1];
        qr[j] = qr[count - 1]; qi[j] = qi[count - 1];
    }

    const double h_half = 0.5 * h;
    const double h_sixth = h / 6.0;
    const double* __restrict cp_nr = pc.cp_node_re.data();
    const double* __restrict cp_ni = pc.cp_node_im.data();
    const double* __restrict cq_nr = pc.cq_node_re.data();
    const double* __restrict cq_ni = pc.cq_node_im.data();
    const double* __restrict cp_mr = pc.cp_mid_re.data();
    const double* __restrict cp_mi = pc.cp_mid_im.data();
    const double* __restrict cq_mr = pc.cq_mid_re.data();
    const double* __restrict cq_mi = pc.cq_mid_im.data();

    double cpa_r = cp_nr[0], cpa_i = cp_ni[0];
    double cqa_r = cq_nr[0], cqa_i = cq_ni[0];

    for (size_t i = 0; i < i_mt; ++i) {
        const double cpm_r = cp_mr[i], cpm_i = cp_mi[i];
        const double cqm_r = cq_mr[i], cqm_i = cq_mi[i];
        const double cpb_r = cp_nr[i + 1], cpb_i = cp_ni[i + 1];
        const double cqb_r = cq_nr[i + 1], cqb_i = cq_ni[i + 1];

        for (int j = 0; j < 4; ++j) {
            const double kj = kap[j];
            const double p0r = pr[j], p0i = pi[j];
            const double q0r = qr[j], q0i = qi[j];

            const double k1pr = -kj * p0r + cpa_r * q0r - cpa_i * q0i;
            const double k1pi = -kj * p0i + cpa_r * q0i + cpa_i * q0r;
            const double k1qr =  kj * q0r - (cqa_r * p0r - cqa_i * p0i);
            const double k1qi =  kj * q0i - (cqa_r * p0i + cqa_i * p0r);

            const double p2r = p0r + h_half * k1pr, p2i = p0i + h_half * k1pi;
            const double q2r = q0r + h_half * k1qr, q2i = q0i + h_half * k1qi;
            const double k2pr = -kj * p2r + cpm_r * q2r - cpm_i * q2i;
            const double k2pi = -kj * p2i + cpm_r * q2i + cpm_i * q2r;
            const double k2qr =  kj * q2r - (cqm_r * p2r - cqm_i * p2i);
            const double k2qi =  kj * q2i - (cqm_r * p2i + cqm_i * p2r);

            const double p3r = p0r + h_half * k2pr, p3i = p0i + h_half * k2pi;
            const double q3r = q0r + h_half * k2qr, q3i = q0i + h_half * k2qi;
            const double k3pr = -kj * p3r + cpm_r * q3r - cpm_i * q3i;
            const double k3pi = -kj * p3i + cpm_r * q3i + cpm_i * q3r;
            const double k3qr =  kj * q3r - (cqm_r * p3r - cqm_i * p3i);
            const double k3qi =  kj * q3i - (cqm_r * p3i + cqm_i * p3r);

            const double p4r = p0r + h * k3pr, p4i = p0i + h * k3pi;
            const double q4r = q0r + h * k3qr, q4i = q0i + h * k3qi;
            const double k4pr = -kj * p4r + cpb_r * q4r - cpb_i * q4i;
            const double k4pi = -kj * p4i + cpb_r * q4i + cpb_i * q4r;
            const double k4qr =  kj * q4r - (cqb_r * p4r - cqb_i * p4i);
            const double k4qi =  kj * q4i - (cqb_r * p4i + cqb_i * p4r);

            pr[j] = p0r + h_sixth * (k1pr + 2.0 * (k2pr + k3pr) + k4pr);
            pi[j] = p0i + h_sixth * (k1pi + 2.0 * (k2pi + k3pi) + k4pi);
            qr[j] = q0r + h_sixth * (k1qr + 2.0 * (k2qr + k3qr) + k4qr);
            qi[j] = q0i + h_sixth * (k1qi + 2.0 * (k2qi + k3qi) + k4qi);
        }

        cpa_r = cpb_r; cpa_i = cpb_i;
        cqa_r = cqb_r; cqa_i = cqb_i;

        double mx = 0.0;
        for (int j = 0; j < 4; ++j) {
            const double m = std::max(
                std::max(std::abs(pr[j]), std::abs(pi[j])),
                std::max(std::abs(qr[j]), std::abs(qi[j])));
            if (m > mx) mx = m;
        }
        if (mx > kRescaleGuard) {
            for (int j = 0; j < 4; ++j) {
                const double mag = std::max(std::hypot(pr[j], pi[j]), std::hypot(qr[j], qi[j]));
                if (mag > kRescaleThreshold) {
                    const double inv = 1.0 / mag;
                    pr[j] *= inv; pi[j] *= inv;
                    qr[j] *= inv; qi[j] *= inv;
                    if (store_wf && j < count) {
                        cd* pj = out_p[j]->data();
                        cd* qj = out_q[j]->data();
                        for (size_t k = 0; k <= i; ++k) {
                            pj[k] *= inv;
                            qj[k] *= inv;
                        }
                    }
                }
            }
        }
        if (store_wf) {
            for (int j = 0; j < count; ++j) {
                (*out_p[j])[i + 1] = cd(pr[j], pi[j]);
                (*out_q[j])[i + 1] = cd(qr[j], qi[j]);
            }
        }
    }

    if (pc.dx_rem > 1e-12 && i_mt + 1 < nr) {
        const double dr = pc.dx_rem;
        const double dr_half = 0.5 * dr;
        const double dr_sixth = dr / 6.0;
        const double r_cpa_r = cp_nr[i_mt], r_cpa_i = cp_ni[i_mt];
        const double r_cqa_r = cq_nr[i_mt], r_cqa_i = cq_ni[i_mt];
        const double r_cpm_r = pc.cp_rm_re, r_cpm_i = pc.cp_rm_im;
        const double r_cqm_r = pc.cq_rm_re, r_cqm_i = pc.cq_rm_im;
        const double r_cpb_r = pc.cp_rb_re, r_cpb_i = pc.cp_rb_im;
        const double r_cqb_r = pc.cq_rb_re, r_cqb_i = pc.cq_rb_im;

        for (int j = 0; j < count; ++j) {
            const double kj = kap[j];
            const double p0r = pr[j], p0i = pi[j];
            const double q0r = qr[j], q0i = qi[j];

            const double k1pr = -kj * p0r + r_cpa_r * q0r - r_cpa_i * q0i;
            const double k1pi = -kj * p0i + r_cpa_r * q0i + r_cpa_i * q0r;
            const double k1qr =  kj * q0r - (r_cqa_r * p0r - r_cqa_i * p0i);
            const double k1qi =  kj * q0i - (r_cqa_r * p0i + r_cqa_i * p0r);

            const double p2r = p0r + dr_half * k1pr, p2i = p0i + dr_half * k1pi;
            const double q2r = q0r + dr_half * k1qr, q2i = q0i + dr_half * k1qi;
            const double k2pr = -kj * p2r + r_cpm_r * q2r - r_cpm_i * q2i;
            const double k2pi = -kj * p2i + r_cpm_r * q2i + r_cpm_i * q2r;
            const double k2qr =  kj * q2r - (r_cqm_r * p2r - r_cqm_i * p2i);
            const double k2qi =  kj * q2i - (r_cqm_r * p2i + r_cqm_i * p2r);

            const double p3r = p0r + dr_half * k2pr, p3i = p0i + dr_half * k2pi;
            const double q3r = q0r + dr_half * k2qr, q3i = q0i + dr_half * k2qi;
            const double k3pr = -kj * p3r + r_cpm_r * q3r - r_cpm_i * q3i;
            const double k3pi = -kj * p3i + r_cpm_r * q3i + r_cpm_i * q3r;
            const double k3qr =  kj * q3r - (r_cqm_r * p3r - r_cqm_i * p3i);
            const double k3qi =  kj * q3i - (r_cqm_r * p3i + r_cqm_i * p3r);

            const double p4r = p0r + dr * k3pr, p4i = p0i + dr * k3pi;
            const double q4r = q0r + dr * k3qr, q4i = q0i + dr * k3qi;
            const double k4pr = -kj * p4r + r_cpb_r * q4r - r_cpb_i * q4i;
            const double k4pi = -kj * p4i + r_cpb_r * q4i + r_cpb_i * q4r;
            const double k4qr =  kj * q4r - (r_cqb_r * p4r - r_cqb_i * p4i);
            const double k4qi =  kj * q4i - (r_cqb_r * p4i + r_cqb_i * p4r);

            pr[j] = p0r + dr_sixth * (k1pr + 2.0 * (k2pr + k3pr) + k4pr);
            pi[j] = p0i + dr_sixth * (k1pi + 2.0 * (k2pi + k3pi) + k4pi);
            qr[j] = q0r + dr_sixth * (k1qr + 2.0 * (k2qr + k3qr) + k4qr);
            qi[j] = q0i + dr_sixth * (k1qi + 2.0 * (k2qi + k3qi) + k4qi);
        }
    }

    const cd factor = two_c + (e_tot_ha - v0_ha) * inv_c;
    for (int j = 0; j < count; ++j) {
        const cd p_mt(pr[j], pi[j]);
        const cd q_mt(qr[j], qi[j]);
        out_p_mt[j] = p_mt;
        out_log_deriv[j] = (-kap[j] - 1.0) / r_mt + factor * (q_mt / p_mt);
    }
}

PrototypeEnergyScattering solve_prototype_continuum_impl(
    const mt::MuffinTinModel& mt,
    int proto_idx,
    int energy_idx,
    double e_kin_ry,
    const ContinuumOptions& opt,
    int lmax_override,
    const mt::HlEnergyTable* hl_tbl,
    const mpse::MpseEnergyTable* mpse_tbl,
    const double* pre_v0_re_xc,
    const double* pre_v0_im_xc,
    double pre_vx_static,
    const ProtoCache* pcache,
    SolveScratch* scratch) {
    const auto& proto = mt.prototypes[static_cast<size_t>(proto_idx)];
    const size_t nr = proto.r.size();
    const double gamma = std::max(0.0, opt.gamma_ry);

    ProtoCache local_cache{};
    if (!pcache) {
        local_cache = build_proto_cache(proto, nullptr, nullptr);
        pcache = &local_cache;
    }
    const size_t i_mt = pcache->i_mt;
    const size_t i_eval_max = pcache->i_eval_max;
    const double h = pcache->h;
    const double r0 = proto.r[0];
    const double r_mt = proto.r_mt_bohr;
    const double dx_rem = pcache->dx_rem;
    const bool has_rem = pcache->has_rem;

    SolveScratch local_scratch{};
    if (!scratch) scratch = &local_scratch;

    double v0_re_xc = 0.0, v0_im_xc = 0.0;
    double vx_static = pre_vx_static;
    if (pre_v0_re_xc && pre_v0_im_xc) {
        v0_re_xc = *pre_v0_re_xc;
        v0_im_xc = *pre_v0_im_xc;
    } else {
        mt::eval_exchange_correlation(mt.xc, mt.rs_int, e_kin_ry, mt.alpha_xalpha, &v0_re_xc, &v0_im_xc);
        mt::eval_exchange_correlation(mt::XcType::XAlphaReal, mt.rs_int, 0.0, mt.alpha_xalpha, &vx_static, nullptr);
    }

    const double v0_re_val = (mt.v_cons_ry - vx_static) + v0_re_xc + opt.v0_shift_ry;
    const double e_tot_val = e_kin_ry + mt.ef_tr_ry;
    const bool use_imfp_override =
        (energy_idx >= 0) &&
        (static_cast<size_t>(energy_idx) < opt.imfp_override_bohr.size()) &&
        (opt.imfp_override_bohr[static_cast<size_t>(energy_idx)] > 0.0);
    double v_im_total_ry = gamma + v0_im_xc;
    double v_im_override_ry = -1.0;
    if (use_imfp_override) {
        v_im_total_ry = imfp_bohr_to_vim_ry(
            e_tot_val, v0_re_val, opt.imfp_override_bohr[static_cast<size_t>(energy_idx)], opt.mode);
        v_im_override_ry = v_im_total_ry;
    }

    const bool is_hl_re = (mt.xc == mt::XcType::HedinLundqvistReal);
    const bool is_hl_cx = (mt.xc == mt::XcType::HedinLundqvistComplex);
    const bool use_fast_hl = (mpse_tbl == nullptr) && (hl_tbl != nullptr) && (is_hl_re || is_hl_cx);
    const bool use_mpse_tbl = (mpse_tbl != nullptr);

    auto& v_ry = scratch->v_ry;
    auto& v_ha = scratch->v_ha;
    auto& rv = scratch->rv;
    v_ry.resize(i_eval_max);
    v_ha.resize(i_eval_max);
    rv.resize(i_eval_max);

    for (size_t i = 0; i < i_eval_max; ++i) {
        const double ri = proto.r[i];
        const double rs_i = pcache->rs[i];
        const double u_i = pcache->u_rs[i];
        double vxc_re = 0.0, vxc_im = 0.0;
        if (use_mpse_tbl) {
            mpse::eval_mpse_table_fast(*mpse_tbl, rs_i, &vxc_re, &vxc_im);
        } else if (use_fast_hl) {
            vxc_re = eval_hl_real_from_u(*hl_tbl, rs_i, u_i);
            if (is_hl_cx && !use_imfp_override) {
                vxc_im = mt::eval_hl_imag_analytic(rs_i, e_kin_ry);
            }
        } else {
            mt::eval_exchange_correlation(mt.xc, rs_i, e_kin_ry, mt.alpha_xalpha, &vxc_re, &vxc_im);
        }
        const double im_mag = use_imfp_override ? v_im_override_ry : (gamma + vxc_im);
        const cd vr(proto.v_coul_ry[i] + vxc_re, -im_mag);
        const cd vh = 0.5 * vr;
        v_ry[i] = vr;
        v_ha[i] = vh;
        rv[i] = (opt.mode == RelativisticMode::NR) ? (ri * vr) : (ri * vh);
    }

    const cd v0_ry(v0_re_val, -v_im_total_ry);
    const cd v0_ha = 0.5 * v0_ry;

    const cd e_tot_ry(e_tot_val, 0.0);
    const cd e_tot_ha = 0.5 * e_tot_ry;
    const cd de_ry = e_tot_ry - v0_ry;

    const double c_au = TARIS_SPEED_OF_LIGHT_AU;
    cd k2 = de_ry;
    if (opt.mode != RelativisticMode::NR) {
        const cd de_ha = 0.5 * de_ry;
        k2 = de_ry * (1.0 + de_ha / (2.0 * c_au * c_au));
    }
    cd k_eff = std::sqrt(k2);
    if (k_eff.imag() < 0.0) k_eff = -k_eff;
    if (std::abs(k_eff) < 1e-6) k_eff = cd(1e-6, 0.0);

    const int l_cap = (lmax_override >= 0)
        ? std::clamp(lmax_override, 0, 64)
        : choose_energy_lmax(proto, k_eff.real(), opt);

    const cd z_mt = k_eff * proto.r_mt_bohr;
    double jr[65] = {}, ji[65] = {}, yr[65] = {}, yi[65] = {};
    double djr[65] = {}, dji[65] = {}, dyr[65] = {}, dyi[65] = {};
    if (detail::complex_bessel_jy_impl(
            z_mt.real(), z_mt.imag(), l_cap,
            jr, ji, yr, yi, djr, dji, dyr, dyi) != 0) {
        PrototypeEnergyScattering fail{};
        fail.lmax_used = -1;
        return fail;
    }

    const bool store_wf_proto = proto.is_absorber;

    /* Precompute l-independent SoA RK4 arrays once per (proto, E) */
    auto& pc_nr = scratch->pc_nr;
    auto& pc_sr = scratch->pc_sr;
    auto& pc_dir = scratch->pc_dir;
    if (opt.mode == RelativisticMode::NR) {
        pc_nr.a_node_re.resize(i_mt + 1);
        pc_nr.a_node_im.resize(i_mt + 1);
        pc_nr.a_mid_re.resize(i_mt);
        pc_nr.a_mid_im.resize(i_mt);
        for (size_t i = 0; i <= i_mt; ++i) {
            const double ri = proto.r[i];
            const cd val = (ri * ri) * (v_ry[i] - e_tot_ry);
            pc_nr.a_node_re[i] = val.real();
            pc_nr.a_node_im[i] = val.imag();
        }
        for (size_t i = 0; i < i_mt; ++i) {
            const double rm = pcache->r_mid[i];
            const cd rv_m = interp_rv_mid(rv, i, i_eval_max);
            const cd val = rm * (rv_m - rm * e_tot_ry);
            pc_nr.a_mid_re[i] = val.real();
            pc_nr.a_mid_im[i] = val.imag();
        }
        pc_nr.dx_rem = dx_rem;
        if (has_rem) {
            const double rm = std::sqrt(proto.r[i_mt] * r_mt);
            const double frac = dx_rem / h;
            const cd rv_b = interp_rv_cubic(rv, i_mt, i_eval_max, frac);
            const cd rv_m = interp_rv_cubic(rv, i_mt, i_eval_max, 0.5 * frac);
            const cd val_b = r_mt * (rv_b - r_mt * e_tot_ry);
            const cd val_m = rm * (rv_m - rm * e_tot_ry);
            pc_nr.a_rem_b_re = val_b.real(); pc_nr.a_rem_b_im = val_b.imag();
            pc_nr.a_rem_m_re = val_m.real(); pc_nr.a_rem_m_im = val_m.imag();
        }
    } else if (opt.mode == RelativisticMode::SR) {
        const double inv_2c2 = 1.0 / (2.0 * c_au * c_au);
        pc_sr.two_rM_node_re.resize(i_mt + 1); pc_sr.two_rM_node_im.resize(i_mt + 1);
        pc_sr.inv_2rM_node_re.resize(i_mt + 1); pc_sr.inv_2rM_node_im.resize(i_mt + 1);
        pc_sr.r_vme_node_re.resize(i_mt + 1); pc_sr.r_vme_node_im.resize(i_mt + 1);
        pc_sr.two_rM_mid_re.resize(i_mt); pc_sr.two_rM_mid_im.resize(i_mt);
        pc_sr.inv_2rM_mid_re.resize(i_mt); pc_sr.inv_2rM_mid_im.resize(i_mt);
        pc_sr.r_vme_mid_re.resize(i_mt); pc_sr.r_vme_mid_im.resize(i_mt);
        for (size_t i = 0; i <= i_mt; ++i) {
            const double ri = proto.r[i];
            const cd trm = 2.0 * ri * (1.0 + (e_tot_ha - v_ha[i]) * inv_2c2);
            const cd itr = 1.0 / trm;
            const cd rve = ri * (v_ha[i] - e_tot_ha);
            pc_sr.two_rM_node_re[i] = trm.real(); pc_sr.two_rM_node_im[i] = trm.imag();
            pc_sr.inv_2rM_node_re[i] = itr.real(); pc_sr.inv_2rM_node_im[i] = itr.imag();
            pc_sr.r_vme_node_re[i] = rve.real(); pc_sr.r_vme_node_im[i] = rve.imag();
        }
        for (size_t i = 0; i < i_mt; ++i) {
            const double rm = pcache->r_mid[i];
            const cd rv_m = interp_rv_mid(rv, i, i_eval_max);
            const cd rm_emv = rm * e_tot_ha - rv_m;
            const cd trm = 2.0 * (rm + rm_emv * inv_2c2);
            const cd itr = 1.0 / trm;
            const cd rve = -rm_emv;
            pc_sr.two_rM_mid_re[i] = trm.real(); pc_sr.two_rM_mid_im[i] = trm.imag();
            pc_sr.inv_2rM_mid_re[i] = itr.real(); pc_sr.inv_2rM_mid_im[i] = itr.imag();
            pc_sr.r_vme_mid_re[i] = rve.real(); pc_sr.r_vme_mid_im[i] = rve.imag();
        }
        pc_sr.dx_rem = dx_rem;
        cd v_mt = v_ha[i_mt];
        if (has_rem) {
            const double rm = std::sqrt(proto.r[i_mt] * r_mt);
            const double frac = dx_rem / h;
            const cd rv_b = interp_rv_cubic(rv, i_mt, i_eval_max, frac);
            const cd rv_m = interp_rv_cubic(rv, i_mt, i_eval_max, 0.5 * frac);
            v_mt = rv_b / r_mt;
            const cd rb_emv = r_mt * e_tot_ha - rv_b;
            const cd trm_rb = 2.0 * (r_mt + rb_emv * inv_2c2);
            const cd itr_rb = 1.0 / trm_rb;
            const cd rve_rb = -rb_emv;
            pc_sr.two_rM_rb_re = trm_rb.real(); pc_sr.two_rM_rb_im = trm_rb.imag();
            pc_sr.inv_2rM_rb_re = itr_rb.real(); pc_sr.inv_2rM_rb_im = itr_rb.imag();
            pc_sr.r_vme_rb_re = rve_rb.real(); pc_sr.r_vme_rb_im = rve_rb.imag();

            const cd rm_emv = rm * e_tot_ha - rv_m;
            const cd trm_rm = 2.0 * (rm + rm_emv * inv_2c2);
            const cd itr_rm = 1.0 / trm_rm;
            const cd rve_rm = -rm_emv;
            pc_sr.two_rM_rm_re = trm_rm.real(); pc_sr.two_rM_rm_im = trm_rm.imag();
            pc_sr.inv_2rM_rm_re = itr_rm.real(); pc_sr.inv_2rM_rm_im = itr_rm.imag();
            pc_sr.r_vme_rm_re = rve_rm.real(); pc_sr.r_vme_rm_im = rve_rm.imag();
        }
        pc_sr.m_mt = 1.0 + (e_tot_ha - v_mt) * inv_2c2;
    } else {
        const double inv_c = 1.0 / c_au;
        const double two_c = 2.0 * c_au;
        pc_dir.cp_node_re.resize(i_mt + 1); pc_dir.cp_node_im.resize(i_mt + 1);
        pc_dir.cq_node_re.resize(i_mt + 1); pc_dir.cq_node_im.resize(i_mt + 1);
        pc_dir.cp_mid_re.resize(i_mt); pc_dir.cp_mid_im.resize(i_mt);
        pc_dir.cq_mid_re.resize(i_mt); pc_dir.cq_mid_im.resize(i_mt);
        for (size_t i = 0; i <= i_mt; ++i) {
            const double ri = proto.r[i];
            const cd emv_c = (e_tot_ha - v_ha[i]) * inv_c;
            const cd cp = ri * (two_c + emv_c);
            const cd cq = ri * emv_c;
            pc_dir.cp_node_re[i] = cp.real(); pc_dir.cp_node_im[i] = cp.imag();
            pc_dir.cq_node_re[i] = cq.real(); pc_dir.cq_node_im[i] = cq.imag();
        }
        for (size_t i = 0; i < i_mt; ++i) {
            const double rm = pcache->r_mid[i];
            const cd rv_m = interp_rv_mid(rv, i, i_eval_max);
            const cd cq = (rm * e_tot_ha - rv_m) * inv_c;
            const cd cp = two_c * rm + cq;
            pc_dir.cp_mid_re[i] = cp.real(); pc_dir.cp_mid_im[i] = cp.imag();
            pc_dir.cq_mid_re[i] = cq.real(); pc_dir.cq_mid_im[i] = cq.imag();
        }
        pc_dir.dx_rem = dx_rem;
        if (has_rem) {
            const double rm = std::sqrt(proto.r[i_mt] * r_mt);
            const double frac = dx_rem / h;
            const cd rv_b = interp_rv_cubic(rv, i_mt, i_eval_max, frac);
            const cd rv_m = interp_rv_cubic(rv, i_mt, i_eval_max, 0.5 * frac);
            const cd cq_b = (r_mt * e_tot_ha - rv_b) * inv_c;
            const cd cp_b = two_c * r_mt + cq_b;
            const cd cq_m = (rm * e_tot_ha - rv_m) * inv_c;
            const cd cp_m = two_c * rm + cq_m;
            pc_dir.cp_rb_re = cp_b.real(); pc_dir.cp_rb_im = cp_b.imag();
            pc_dir.cq_rb_re = cq_b.real(); pc_dir.cq_rb_im = cq_b.imag();
            pc_dir.cp_rm_re = cp_m.real(); pc_dir.cp_rm_im = cp_m.imag();
            pc_dir.cq_rm_re = cq_m.real(); pc_dir.cq_rm_im = cq_m.imag();
        }
    }

    PrototypeEnergyScattering out{};
    out.proto_idx = proto_idx;
    out.energy_idx = energy_idx;
    out.e_kin_ry = e_kin_ry;
    out.k_eff = k_eff;
    out.v0_ry = v0_ry;
    out.channels.reserve(static_cast<size_t>(l_cap + 1));

    const cd i_unit(0.0, 1.0);
    int consecutive_small = 0;
    bool stopped = false;

    for (int l_base = 0; l_base <= l_cap && !stopped; l_base += 4) {
        const int count = std::min(4, l_cap + 1 - l_base);
        int l_arr[4];
        EnergyChannelResult ch_batch[4];
        std::vector<cd>* p_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        std::vector<cd>* q_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        cd log_dp[4] = {};
        cd p_mtp[4] = {};

        for (int j = 0; j < count; ++j) {
            l_arr[j] = l_base + j;
            ch_batch[j].l = l_arr[j];
            p_ptrs[j] = &ch_batch[j].p_plus;
            q_ptrs[j] = &ch_batch[j].q_plus;
        }

        const bool store_wf = store_wf_proto && (l_base <= 5); /* E1/E2 only touch l_f <= l_c+2 <= 5 */
        if (opt.mode == RelativisticMode::NR) {
            integrate_nr_batch4(
                l_arr, count, proto.z, r_mt, i_mt, nr, h, r0, pc_nr, store_wf,
                log_dp, p_ptrs, p_mtp);
        } else if (opt.mode == RelativisticMode::SR) {
            integrate_sr_batch4(
                l_arr, count, proto.z, c_au, i_mt, nr, h, r0, e_tot_ha, v_ha[0], pc_sr, store_wf,
                log_dp, p_ptrs, q_ptrs, p_mtp);
        } else {
            int kap_p[4] = {};
            for (int j = 0; j < count; ++j) kap_p[j] = -(l_arr[j] + 1);
            integrate_dirac_batch4(
                kap_p, count, proto.z, c_au, r_mt, i_mt, nr, h, r0, e_tot_ha, v_ha[0], v0_ha,
                pc_dir, store_wf, log_dp, p_ptrs, q_ptrs, p_mtp);

            int kap_m[4] = {};
            int m_idx[4] = {};
            std::vector<cd>* pm_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            std::vector<cd>* qm_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            int m_count = 0;
            for (int j = 0; j < count; ++j) {
                if (l_arr[j] >= 1) {
                    kap_m[m_count] = l_arr[j];
                    m_idx[m_count] = j;
                    pm_ptrs[m_count] = &ch_batch[j].p_minus;
                    qm_ptrs[m_count] = &ch_batch[j].q_minus;
                    ++m_count;
                }
            }
            cd log_dm[4] = {};
            cd p_mtm[4] = {};
            if (m_count > 0) {
                integrate_dirac_batch4(
                    kap_m, m_count, proto.z, c_au, r_mt, i_mt, nr, h, r0, e_tot_ha, v_ha[0], v0_ha,
                    pc_dir, store_wf, log_dm, pm_ptrs, qm_ptrs, p_mtm);
            }

            for (int j = 0; j < count; ++j) {
                const int l = l_arr[j];
                const cd j_l(jr[l], ji[l]);
                const cd y_l(yr[l], yi[l]);
                const cd dj_l(djr[l], dji[l]);
                const cd dy_l(dyr[l], dyi[l]);
                const cd h_plus = j_l + i_unit * y_l;
                auto& ch = ch_batch[j];

                const cd tan_dp = matching_tan_delta(k_eff, log_dp[j], j_l, y_l, dj_l, dy_l);
                ch.t = tan_delta_to_t(tan_dp, &ch.delta);
                if (opt.real_phases_only) {
                    const double dre = ch.delta.real();
                    ch.delta = cd(dre, 0.0);
                    ch.t = cd(std::cos(dre), std::sin(dre)) * std::sin(dre);
                }
                const bool store_wf = store_wf_proto && (l_base <= 5);
                if (store_wf) {
                    const cd ext_p = r_mt * (j_l + i_unit * ch.t * h_plus);
                    const cd norm_p = (std::abs(p_mtp[j]) > 1e-300) ? (ext_p / p_mtp[j]) : cd(1.0, 0.0);
                    for (size_t k = 0; k <= i_mt; ++k) {
                        ch.p_plus[k] *= norm_p;
                        ch.q_plus[k] *= norm_p;
                    }
                }
                if (l == 0) {
                    ch.t_minus = cd(0.0, 0.0);
                    ch.delta_minus = cd(0.0, 0.0);
                    if (store_wf) {
                        ch.p_minus.assign(nr, cd(0.0, 0.0));
                        ch.q_minus.assign(nr, cd(0.0, 0.0));
                    }
                }
            }
            for (int m = 0; m < m_count; ++m) {
                const int j = m_idx[m];
                const int l = l_arr[j];
                const cd j_l(jr[l], ji[l]);
                const cd y_l(yr[l], yi[l]);
                const cd dj_l(djr[l], dji[l]);
                const cd dy_l(dyr[l], dyi[l]);
                const cd h_plus = j_l + i_unit * y_l;
                auto& ch = ch_batch[j];

                const cd tan_dm = matching_tan_delta(k_eff, log_dm[m], j_l, y_l, dj_l, dy_l);
                ch.t_minus = tan_delta_to_t(tan_dm, &ch.delta_minus);
                if (opt.real_phases_only) {
                    const double dre = ch.delta_minus.real();
                    ch.delta_minus = cd(dre, 0.0);
                    ch.t_minus = cd(std::cos(dre), std::sin(dre)) * std::sin(dre);
                }
                const bool store_wf = store_wf_proto && (l_base <= 5);
                if (store_wf) {
                    const cd ext_m = r_mt * (j_l + i_unit * ch.t_minus * h_plus);
                    const cd norm_m = (std::abs(p_mtm[m]) > 1e-300) ? (ext_m / p_mtm[m]) : cd(1.0, 0.0);
                    for (size_t k = 0; k <= i_mt; ++k) {
                        ch.p_minus[k] *= norm_m;
                        ch.q_minus[k] *= norm_m;
                    }
                }
            }
        }

        if (opt.mode != RelativisticMode::SO) {
            for (int j = 0; j < count; ++j) {
                const bool store_wf = store_wf_proto && (l_base <= 5);
                const int l = l_arr[j];
                const cd j_l(jr[l], ji[l]);
                const cd y_l(yr[l], yi[l]);
                const cd dj_l(djr[l], dji[l]);
                const cd dy_l(dyr[l], dyi[l]);
                const cd h_plus = j_l + i_unit * y_l;
                auto& ch = ch_batch[j];

                const cd tan_d = matching_tan_delta(k_eff, log_dp[j], j_l, y_l, dj_l, dy_l);
                ch.t = tan_delta_to_t(tan_d, &ch.delta);
                if (opt.real_phases_only) {
                    const double dre = ch.delta.real();
                    ch.delta = cd(dre, 0.0);
                    ch.t = cd(std::cos(dre), std::sin(dre)) * std::sin(dre);
                }
                ch.t_minus = ch.t;
                ch.delta_minus = ch.delta;
                if (store_wf) {
                    const cd ext_mt = r_mt * (j_l + i_unit * ch.t * h_plus);
                    const cd norm = (std::abs(p_mtp[j]) > 1e-300) ? (ext_mt / p_mtp[j]) : cd(1.0, 0.0);
                    for (size_t k = 0; k <= i_mt; ++k) ch.p_plus[k] *= norm;
                    const bool store_wf_j = store_wf_proto && (l_base <= 5); /* E1/E2 only touch l_f <= l_c+2 <= 5 */
                    (void)store_wf_j;
        if (opt.mode == RelativisticMode::NR) {
                        ch.q_plus.assign(nr, cd(0.0, 0.0));
                    } else {
                        for (size_t k = 0; k <= i_mt; ++k) ch.q_plus[k] *= norm;
                    }
                    ch.p_minus = ch.p_plus;
                    ch.q_minus = ch.q_plus;
                }
            }
        }

        for (int j = 0; j < count; ++j) {
            const int l = l_arr[j];
            const double mag_t = std::max(std::abs(ch_batch[j].t), std::abs(ch_batch[j].t_minus));
            out.channels.push_back(std::move(ch_batch[j]));

            if (opt.lmax_mode == LmaxMode::TrueKe && lmax_override < 0) {
                if (static_cast<double>(l) > std::max(1.0, k_eff.real()) * proto.r_mt_bohr + 1.0 &&
                    mag_t < opt.tl_threshold) {
                    ++consecutive_small;
                    if (consecutive_small >= 2) {
                        stopped = true;
                        break;
                    }
                } else {
                    consecutive_small = 0;
                }
            }
        }
    }

    out.lmax_used = static_cast<int>(out.channels.size()) - 1;
    return out;
}

}  // namespace

int choose_energy_lmax(
    const mt::PrototypePotential& proto,
    double k_re,
    const ContinuumOptions& opt) {
    const int cap = std::clamp(opt.max_tl, 0, 64);
    if (opt.lmax_mode == LmaxMode::Imposed) {
        return std::clamp(opt.imposed_lmax, 0, cap);
    }
    /* Wiscombe (1980) Mie-scattering truncation criterion (Appl. Opt. 19, 1505):
     *   l_eff(E) = ceil(k*R_mt + 3.5*(k*R_mt)^(1/3)) + 2
     * Tighter than kr + 8 while preserving |delta_l| > 1e-12 across all regimes. */
    const double x = std::max(0.5, k_re) * proto.r_mt_bohr;
    const int l_wiscombe = static_cast<int>(std::ceil(x + 3.5 * std::cbrt(x))) + 2;
    return std::clamp(l_wiscombe, 4, cap);
}

double imfp_bohr_to_vim_ry(
    double e_tot_ry,
    double v0_re_ry,
    double imfp_bohr,
    RelativisticMode mode) {
    if (imfp_bohr <= 0.0) return 0.0;
    const double k2_target = 0.5 / imfp_bohr;
    const double e_delta = e_tot_ry - v0_re_ry;
    const double k1_nr = std::sqrt(std::max(1e-16, e_delta + k2_target * k2_target));
    double v_im = 2.0 * k1_nr * k2_target;
    if (mode == RelativisticMode::NR) {
        return v_im;
    }
    const double c_au = TARIS_SPEED_OF_LIGHT_AU;
    const double inv_2c2 = 1.0 / (2.0 * c_au * c_au);
    const double inv_4c2 = 0.5 * inv_2c2;
    v_im /= std::max(1.0, 1.0 + std::max(0.0, e_delta) * inv_2c2);
    for (int it = 0; it < 6; ++it) {
        const cd de(e_delta, v_im);
        const cd k2 = de * (1.0 + de * inv_4c2);
        cd k = std::sqrt(k2);
        if (k.imag() < 0.0) k = -k;
        const double f = k.imag() - k2_target;
        if (std::abs(f) <= 1e-15 * std::max(1.0, k2_target)) break;
        const cd dk_dv = cd(0.0, 1.0) * (1.0 + de * inv_2c2) / (2.0 * k);
        const double df = dk_dv.imag();
        if (std::abs(df) < 1e-30) break;
        v_im = std::max(0.0, v_im - f / df);
    }
    return v_im;
}

PrototypeEnergyScattering solve_prototype_continuum(
    const mt::MuffinTinModel& mt,
    int proto_idx,
    int energy_idx,
    double e_kin_ry,
    const ContinuumOptions& opt,
    int lmax_override) {
    return solve_prototype_continuum_impl(
        mt, proto_idx, energy_idx, e_kin_ry, opt, lmax_override,
        nullptr, nullptr, nullptr, nullptr, 0.0, nullptr, nullptr);
}

TMatrixSolution compute_tmatrix(
    const mt::MuffinTinModel& mt,
    const std::vector<double>& energies_ry,
    const ContinuumOptions& opt,
    int* out_err) {
    return compute_tmatrix_ex(
        mt, energies_ry, opt, 0 /* Cpu */, 0 /* Fp64 */,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out_err);
}

TMatrixSolution compute_tmatrix_ex(
    const mt::MuffinTinModel& mt,
    const std::vector<double>& energies_ry,
    const ContinuumOptions& opt,
    int backend,
    int precision,
    int* out_backend_used,
    int* out_precision_used,
    int* out_promoted_l_count,
    double* out_gpu_ms,
    double* out_peak_vram_mb,
    double* out_max_unitarity_err,
    int* out_err) {
    if (out_backend_used) *out_backend_used = 0;
    if (out_precision_used) *out_precision_used = precision;
    if (out_promoted_l_count) *out_promoted_l_count = 0;
    if (out_gpu_ms) *out_gpu_ms = 0.0;
    if (out_peak_vram_mb) *out_peak_vram_mb = 0.0;
    if (out_max_unitarity_err) *out_max_unitarity_err = 0.0;

    TMatrixSolution sol{};
    if (mt.prototypes.empty() || energies_ry.empty()) {
        if (out_err) *out_err = 1;
        return sol;
    }
    for (double e : energies_ry) {
        if (!std::isfinite(e)) {
            if (out_err) *out_err = 1;
            return sol;
        }
    }

    bool use_gpu = false;
    if (backend == 1 /* Gpu */) {
        if (!taris::gpu::is_available()) {
            if (out_err) *out_err = 90;
            return sol;
        }
        use_gpu = true;
    } else if (backend == 2 /* Auto */) {
        use_gpu = taris::gpu::is_available() &&
                  (energies_ry.size() * mt.prototypes.size() >= 16);
    }

    if (use_gpu) {
        taris::gpu::GpuTelemetry tel{};
        const int grc = taris::gpu::compute_tmatrix_gpu(mt, energies_ry, opt, precision, sol, &tel);
        if (out_err) *out_err = grc;
        if (grc != 0) return {};
        if (out_backend_used) *out_backend_used = 1;
        if (out_precision_used) *out_precision_used = tel.precision_used;
        if (out_promoted_l_count) *out_promoted_l_count = tel.promoted_l_count;
        if (out_gpu_ms) *out_gpu_ms = tel.cont_gpu_ms;
        if (out_peak_vram_mb) *out_peak_vram_mb = tel.peak_vram_mb;
        if (out_max_unitarity_err) *out_max_unitarity_err = tel.max_unitarity_err;
        return sol;
    }

    sol.options = opt;
    sol.energies_ry = energies_ry;
    sol.n_energies = static_cast<int>(energies_ry.size());
    sol.n_prototypes = static_cast<int>(mt.prototypes.size());
    sol.atom_to_proto.assign(mt.atom_to_proto.begin(), mt.atom_to_proto.end());
    sol.table.resize(static_cast<size_t>(sol.n_energies) * static_cast<size_t>(sol.n_prototypes));
    sol.k_eff_per_energy.resize(static_cast<size_t>(sol.n_energies));
    sol.v0_ry_per_energy.resize(static_cast<size_t>(sol.n_energies));

    int l_max_ke_override = -1;
    if (opt.lmax_mode == LmaxMode::MaxKe) {
        const double e_max = *std::max_element(energies_ry.begin(), energies_ry.end());
        double r_max_mt = 0.0;
        for (const auto& p : mt.prototypes) r_max_mt = std::max(r_max_mt, p.r_mt_bohr);
        const double k_approx = std::sqrt(std::max(1.0, e_max + mt.ef_tr_ry - (mt.v_cons_ry + opt.v0_shift_ry)));
        l_max_ke_override = std::clamp(
            static_cast<int>(std::ceil(k_approx * r_max_mt)) + 8,
            4,
            std::clamp(opt.max_tl, 0, 64));
    }

    /* Precompute prototype-invariant grid metrics, rs[ip][i], and u_rs[ip][i] = log(rs) once */
    const int n_protos = sol.n_prototypes;
    std::vector<ProtoCache> proto_caches(static_cast<size_t>(n_protos));
    double rs_min = 1e30;
    double rs_max = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(min:rs_min) reduction(max:rs_max) if(n_protos > 8)
#endif
    for (int ip = 0; ip < n_protos; ++ip) {
        double pmin = 1e30;
        double pmax = 0.0;
        proto_caches[static_cast<size_t>(ip)] =
            build_proto_cache(mt.prototypes[static_cast<size_t>(ip)], &pmin, &pmax);
        if (pmin < rs_min) rs_min = pmin;
        if (pmax > rs_max) rs_max = pmax;
    }

    /* Resolve MPSE / Penn pole set and config once per t-matrix call (mt stays immutable). */
    const bool use_mpse =
        (opt.poles_override != nullptr) ||
        (mt.xc == mt::XcType::MpseComplex) ||
        (mt.xc == mt::XcType::MpseReal) ||
        (mt.xc == mt::XcType::PennComplex);
    const bool mpse_real_only = (mt.xc == mt::XcType::MpseReal);
    mpse::PoleSet auto_poles{};
    const mpse::PoleSet* active_poles = opt.poles_override;
    mpse::MpseConfig active_mpse_cfg{};
    if (opt.mpse_override) {
        active_mpse_cfg = *opt.mpse_override;
    } else if (mt.xc == mt::XcType::PennComplex) {
        active_mpse_cfg.dispersion = mpse::DispersionMode::PennFpa;
    }
    if (use_mpse && !active_poles) {
        if (mpse::build_auto_poles_from_mt(
                mt, active_mpse_cfg.atomic_density_bohr3, 0.0, 16, auto_poles) != 0) {
            if (out_err) *out_err = 3;
            return {};
        }
        active_poles = &auto_poles;
    }

    /* Hoist interstitial static XAlpha and per-energy V0_xc once per energy (eliminates n_protos repeats). */
    double vx_static_int = 0.0;
    mt::eval_exchange_correlation(mt::XcType::XAlphaReal, mt.rs_int, 0.0, mt.alpha_xalpha, &vx_static_int, nullptr);
    std::vector<double> v0_re_xc_per_e(static_cast<size_t>(sol.n_energies), 0.0);
    std::vector<double> v0_im_xc_per_e(static_cast<size_t>(sol.n_energies), 0.0);

    /* Build shared per-energy Chebyshev tables for HL or MPSE Re/Im Sigma(rs, E) */
    const bool use_hl_table =
        !use_mpse && (mt.xc == mt::XcType::HedinLundqvistReal || mt.xc == mt::XcType::HedinLundqvistComplex);
    std::vector<mt::HlEnergyTable> hl_tables;
    std::vector<mpse::MpseEnergyTable> mpse_tables;
    if (use_mpse && rs_min <= rs_max && rs_max > 0.0) {
        mpse_tables.resize(static_cast<size_t>(sol.n_energies));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(sol.n_energies > 1)
#endif
        for (int ie = 0; ie < sol.n_energies; ++ie) {
            const double e_ie = energies_ry[static_cast<size_t>(ie)];
            mpse_tables[static_cast<size_t>(ie)] = mpse::build_mpse_energy_table(
                *active_poles, active_mpse_cfg, mt.rs_int, e_ie, rs_min, rs_max,
                static_cast<int>(opt.mode), mpse_real_only);
            const auto pt = mpse::eval_mpse_point(
                *active_poles, active_mpse_cfg, mt.rs_int, mt.rs_int, e_ie,
                static_cast<int>(opt.mode), mpse_real_only);
            v0_re_xc_per_e[static_cast<size_t>(ie)] = pt.re_ry;
            v0_im_xc_per_e[static_cast<size_t>(ie)] = pt.im_mag_ry;
        }
    } else {
        if (use_hl_table && rs_min <= rs_max && rs_max > 0.0) {
            hl_tables.resize(static_cast<size_t>(sol.n_energies));
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(sol.n_energies > 1)
#endif
        for (int ie = 0; ie < sol.n_energies; ++ie) {
            const double e_ie = energies_ry[static_cast<size_t>(ie)];
            if (!hl_tables.empty()) {
                hl_tables[static_cast<size_t>(ie)] = mt::build_hl_energy_table(e_ie, rs_min, rs_max);
            }
            mt::eval_exchange_correlation(
                mt.xc, mt.rs_int, e_ie, mt.alpha_xalpha,
                &v0_re_xc_per_e[static_cast<size_t>(ie)],
                &v0_im_xc_per_e[static_cast<size_t>(ie)]);
        }
    }

    const int total = sol.n_energies * n_protos;
#ifdef _OPENMP
#pragma omp parallel if(total > 1)
#endif
    {
        SolveScratch scratch{};
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (int idx = 0; idx < total; ++idx) {
            const int ie = idx / n_protos;
            const int ip = idx % n_protos;
            const mt::HlEnergyTable* tbl_ptr =
                hl_tables.empty() ? nullptr : &hl_tables[static_cast<size_t>(ie)];
            const mpse::MpseEnergyTable* mpse_ptr =
                mpse_tables.empty() ? nullptr : &mpse_tables[static_cast<size_t>(ie)];
            sol.table[static_cast<size_t>(idx)] = solve_prototype_continuum_impl(
                mt, ip, ie, energies_ry[static_cast<size_t>(ie)], opt, l_max_ke_override,
                tbl_ptr, mpse_ptr,
                &v0_re_xc_per_e[static_cast<size_t>(ie)],
                &v0_im_xc_per_e[static_cast<size_t>(ie)],
                vx_static_int,
                &proto_caches[static_cast<size_t>(ip)], &scratch);
        }
    }

    int global_l = 0;
    for (int ie = 0; ie < sol.n_energies; ++ie) {
        for (int ip = 0; ip < sol.n_prototypes; ++ip) {
            const auto& res = sol.table[static_cast<size_t>(ie) * static_cast<size_t>(sol.n_prototypes) +
                                        static_cast<size_t>(ip)];
            if (res.lmax_used < 0) {
                if (out_err) *out_err = 4;
                return {};
            }
            global_l = std::max(global_l, res.lmax_used);
            if (ip == 0) {
                sol.k_eff_per_energy[static_cast<size_t>(ie)] = res.k_eff;
                sol.v0_ry_per_energy[static_cast<size_t>(ie)] = res.v0_ry;
            }
        }
    }
    sol.max_l_global = global_l;
    if (out_max_unitarity_err) {
        bool has_imfp_override = false;
        for (double lam : opt.imfp_override_bohr) {
            if (lam > 0.0) { has_imfp_override = true; break; }
        }
        const bool is_real_pot = opt.real_phases_only || ((!has_imfp_override) && (opt.gamma_ry <= 0.0) && (
            mt.xc == mt::XcType::XAlphaReal ||
            mt.xc == mt::XcType::DiracHaraReal ||
            mt.xc == mt::XcType::HedinLundqvistReal ||
            mt.xc == mt::XcType::MpseReal));
        double max_u = 0.0;
        for (const auto& entry : sol.table) {
            for (const auto& ch : entry.channels) {
                const double mag2 = std::norm(ch.t);
                const double err = is_real_pot ? std::abs(ch.t.imag() - mag2)
                                               : std::max(0.0, mag2 - ch.t.imag());
                max_u = std::max(max_u, err);
                if (opt.mode == RelativisticMode::SO && ch.l >= 1) {
                    const double mag2m = std::norm(ch.t_minus);
                    const double errm = is_real_pot ? std::abs(ch.t_minus.imag() - mag2m)
                                                    : std::max(0.0, mag2m - ch.t_minus.imag());
                    max_u = std::max(max_u, errm);
                }
            }
        }
        *out_max_unitarity_err = max_u;
    }
    if (out_err) *out_err = 0;
    return sol;
}

namespace {

cd gregory_loggrid_dipole(
    const double* bound_p,
    const double* bound_q,
    const std::vector<cd>& cont_p,
    const std::vector<cd>& cont_q,
    const std::vector<double>& r,
    size_t i_mt,
    double h,
    bool include_q) {
    const size_t n = i_mt + 1;
    std::vector<cd> g(n);
    for (size_t k = 0; k < n; ++k) {
        const double rk = r[k];
        cd val = bound_p[k] * cont_p[k];
        if (include_q && bound_q && k < cont_q.size()) {
            val += bound_q[k] * cont_q[k];
        }
        g[k] = val * (rk * rk);
    }
    if (n < 2) return cd(0.0, 0.0);
    if (n < 8) {
        cd s = 0.5 * (g.front() + g.back());
        for (size_t i = 1; i + 1 < n; ++i) s += g[i];
        return s * h;
    }
    cd sum(0.0, 0.0);
    sum += (9.0 / 24.0) * (g[0] + g[n - 1]);
    sum += (28.0 / 24.0) * (g[1] + g[n - 2]);
    sum += (23.0 / 24.0) * (g[2] + g[n - 3]);
    for (size_t i = 3; i + 3 < n; ++i) {
        sum += g[i];
    }
    return sum * h;
}

}  // namespace

int solve_custom_potential_continuum(
    size_t nr,
    const double* r_bohr,
    double r_mt_bohr,
    int z_cusp,
    const double* v_re_ry,
    const double* v_im_mag_ry,
    double e_tot_ry_val,
    double v0_re_ry_val,
    double v0_im_mag_ry_val,
    RelativisticMode mode,
    int lmax,
    int rad_l_target,
    const double* bound_p,
    const double* bound_q,
    cd* out_k_eff,
    double* out_t_re,
    double* out_t_im,
    double* out_t_minus_re,
    double* out_t_minus_im,
    double* out_delta_re,
    double* out_delta_im,
    double* out_delta_minus_re,
    double* out_delta_minus_im,
    cd* out_e1) {
    if (nr < 8 || !r_bohr || !v_re_ry ||
        !std::isfinite(r_bohr[0]) || r_bohr[0] <= 0.0 ||
        !std::isfinite(r_mt_bohr) || r_mt_bohr <= r_bohr[0] ||
        !std::isfinite(e_tot_ry_val) || !std::isfinite(v0_re_ry_val) ||
        !std::isfinite(v0_im_mag_ry_val) ||
        lmax < 0 || lmax > 64) {
        return 1;
    }
    for (size_t i = 0; i < nr; ++i) {
        if (!std::isfinite(r_bohr[i]) || !std::isfinite(v_re_ry[i]) ||
            (v_im_mag_ry && !std::isfinite(v_im_mag_ry[i]))) {
            return 1;
        }
        if (i > 0 && r_bohr[i] <= r_bohr[i - 1]) {
            return 1;
        }
    }
    if (r_mt_bohr > r_bohr[nr - 1] * (1.0 + 1e-12)) {
        return 1;
    }

    std::vector<double> r(r_bohr, r_bohr + nr);
    std::vector<cd> v_ry(nr), v_ha(nr);
    for (size_t i = 0; i < nr; ++i) {
        const double vim = v_im_mag_ry ? -std::abs(v_im_mag_ry[i]) : 0.0;
        v_ry[i] = cd(v_re_ry[i], vim);
        v_ha[i] = 0.5 * v_ry[i];
    }

    size_t i_mt = 0;
    while (i_mt + 1 < nr && r[i_mt + 1] <= r_mt_bohr) {
        ++i_mt;
    }
    const double h = std::log(r.back() / r.front()) / static_cast<double>(nr - 1);

    const cd v0_ry(v0_re_ry_val, -std::abs(v0_im_mag_ry_val));
    const cd v0_ha = 0.5 * v0_ry;
    const cd e_tot_ry(e_tot_ry_val, 0.0);
    const cd e_tot_ha = 0.5 * e_tot_ry;
    const cd de_ry = e_tot_ry - v0_ry;

    const double c_au = TARIS_SPEED_OF_LIGHT_AU;
    cd k2 = de_ry;
    if (mode != RelativisticMode::NR) {
        const cd de_ha = 0.5 * de_ry;
        k2 = de_ry * (1.0 + de_ha / (2.0 * c_au * c_au));
    }
    cd k_eff = std::sqrt(k2);
    if (k_eff.imag() < 0.0) k_eff = -k_eff;
    if (std::abs(k_eff) < 1e-8) k_eff = cd(1e-8, 0.0);
    if (out_k_eff) *out_k_eff = k_eff;

    const cd z_mt = k_eff * r_mt_bohr;
    double jr[65], ji[65], yr[65], yi[65];
    double djr[65], dji[65], dyr[65], dyi[65];
    if (detail::complex_bessel_jy_impl(
            z_mt.real(), z_mt.imag(), lmax,
            jr, ji, yr, yi, djr, dji, dyr, dyi) != 0) {
        return 2;
    }

    const cd i_unit(0.0, 1.0);
    if (out_e1) *out_e1 = cd(0.0, 0.0);

    for (int l = 0; l <= lmax; ++l) {
        const cd j_l(jr[l], ji[l]);
        const cd y_l(yr[l], yi[l]);
        const cd dj_l(djr[l], dji[l]);
        const cd dy_l(dyr[l], dyi[l]);
        const cd h_plus = j_l + i_unit * y_l;

        cd t(0.0, 0.0), tm(0.0, 0.0), del(0.0, 0.0), delm(0.0, 0.0);
        std::vector<cd> p_plus, q_plus, p_minus, q_minus;

        if (mode == RelativisticMode::NR) {
            cd log_d, p_mt;
            integrate_nr_channel(l, z_cusp, r_mt_bohr, i_mt, nr, h, e_tot_ry, r, v_ry,
                                 &log_d, p_plus, &p_mt);
            const cd tan_d = matching_tan_delta(k_eff, log_d, j_l, y_l, dj_l, dy_l);
            t = tan_delta_to_t(tan_d, &del);
            tm = t;
            delm = del;
            const cd ext_mt = r_mt_bohr * (j_l + i_unit * t * h_plus);
            const cd norm = (std::abs(p_mt) > 1e-300) ? (ext_mt / p_mt) : cd(1.0, 0.0);
            for (size_t k = 0; k <= i_mt; ++k) p_plus[k] *= norm;
        } else if (mode == RelativisticMode::SR) {
            cd log_d, p_mt;
            integrate_sr_channel(l, z_cusp, c_au, r_mt_bohr, i_mt, nr, h, e_tot_ha, r, v_ha,
                                 &log_d, p_plus, q_plus, &p_mt);
            const cd tan_d = matching_tan_delta(k_eff, log_d, j_l, y_l, dj_l, dy_l);
            t = tan_delta_to_t(tan_d, &del);
            tm = t;
            delm = del;
            const cd ext_mt = r_mt_bohr * (j_l + i_unit * t * h_plus);
            const cd norm = (std::abs(p_mt) > 1e-300) ? (ext_mt / p_mt) : cd(1.0, 0.0);
            for (size_t k = 0; k <= i_mt; ++k) {
                p_plus[k] *= norm;
                q_plus[k] *= norm;
            }
        } else {
            cd log_dp, p_mtp;
            integrate_dirac_channel(-(l + 1), z_cusp, c_au, r_mt_bohr, i_mt, nr, h, e_tot_ha,
                                    r, v_ha, v0_ha, &log_dp, p_plus, q_plus, &p_mtp);
            const cd tan_dp = matching_tan_delta(k_eff, log_dp, j_l, y_l, dj_l, dy_l);
            t = tan_delta_to_t(tan_dp, &del);
            const cd ext_p = r_mt_bohr * (j_l + i_unit * t * h_plus);
            const cd norm_p = (std::abs(p_mtp) > 1e-300) ? (ext_p / p_mtp) : cd(1.0, 0.0);
            for (size_t k = 0; k <= i_mt; ++k) {
                p_plus[k] *= norm_p;
                q_plus[k] *= norm_p;
            }
            if (l >= 1) {
                cd log_dm, p_mtm;
                integrate_dirac_channel(l, z_cusp, c_au, r_mt_bohr, i_mt, nr, h, e_tot_ha,
                                        r, v_ha, v0_ha, &log_dm, p_minus, q_minus, &p_mtm);
                const cd tan_dm = matching_tan_delta(k_eff, log_dm, j_l, y_l, dj_l, dy_l);
                tm = tan_delta_to_t(tan_dm, &delm);
            }
        }

        if (out_t_re) out_t_re[l] = t.real();
        if (out_t_im) out_t_im[l] = t.imag();
        if (out_t_minus_re) out_t_minus_re[l] = tm.real();
        if (out_t_minus_im) out_t_minus_im[l] = tm.imag();
        if (out_delta_re) out_delta_re[l] = del.real();
        if (out_delta_im) out_delta_im[l] = del.imag();
        if (out_delta_minus_re) out_delta_minus_re[l] = delm.real();
        if (out_delta_minus_im) out_delta_minus_im[l] = delm.imag();

        if (out_e1 && bound_p && l == rad_l_target) {
            *out_e1 = gregory_loggrid_dipole(
                bound_p, bound_q, p_plus, q_plus, r, i_mt, h, mode != RelativisticMode::NR);
        }
    }
    return 0;
}

}  // namespace taris::cont
