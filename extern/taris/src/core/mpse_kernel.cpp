#include "taris/mpse.hpp"
#include "taris/continuum.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <numeric>

namespace taris::mpse {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kOneThird = 1.0 / 3.0;
constexpr double kSqrt3 = 1.7320508075688772935274463415059;
constexpr double kSpeedOfLightAu = 137.035999084;
constexpr double kTwoOverPi = 2.0 / kPi;

/* Symmetric Gauss-Legendre rules on [-1, 1] */
constexpr double kX8[4] = {
    0.96028985649753623, 0.79666647741362674, 0.52553240991632899, 0.18343464249564980
};
constexpr double kW8[4] = {
    0.10122853629037626, 0.22238103445337447, 0.31370664587788729, 0.36268378337836198
};
constexpr double kX16[8] = {
    0.98940093499164993, 0.94457502307323258, 0.86563120238783174, 0.75540440835500303,
    0.61787624440264375, 0.45801677765722739, 0.28160355077925891, 0.09501250983763744
};
constexpr double kW16[8] = {
    0.02715245941175409, 0.06225352393864789, 0.09515851168249278, 0.12462897125553387,
    0.14959598881657673, 0.16915651939500254, 0.18260341504492359, 0.18945061045506850
};
constexpr double kX32[16] = {
    0.99726386184948156, 0.98561151154526834, 0.96476225558750643, 0.93490607593773969,
    0.89632115576605212, 0.84936761373256997, 0.79448379596794241, 0.73218211874028968,
    0.66304426693021520, 0.58771575724076233, 0.50689990893222939, 0.42135127613063535,
    0.33186860228212765, 0.23928736225213707, 0.14447196158279649, 0.04830766568773832
};
constexpr double kW32[16] = {
    0.00701861000947010, 0.01627439473090567, 0.02539206530926206, 0.03427386291302143,
    0.04283589802222668, 0.05099805926237618, 0.05868409347853555, 0.06582222277636185,
    0.07234579410884851, 0.07819389578707031, 0.08331192422694676, 0.08765209300440381,
    0.09117387869576388, 0.09384439908080457, 0.09563872007927486, 0.09654008851472780
};

inline double eval_cheb1d(const double* c, int n, double x) {
    double b1 = 0.0, b2 = 0.0;
    const double x2 = 2.0 * x;
    for (int j = n - 1; j >= 1; --j) {
        const double b0 = x2 * b1 - b2 + c[j];
        b2 = b1;
        b1 = b0;
    }
    return x * b1 - b2 + 0.5 * c[0];
}

/* Exact Branch-1 Pauli-edge root x_A(wt): (x_A - 1) * sqrt(x_A - 1/3) = wt */
double lundqvist_xa_of_wt(double wt) {
    if (wt <= 0.0) return 1.0;
    double lo = 1.0;
    double hi = std::max(3.0, 2.0 + 2.0 * std::cbrt(wt * wt));
    while ((hi - 1.0) * std::sqrt(hi - kOneThird) < wt) hi *= 2.0;
    for (int i = 0; i < 64; ++i) {
        const double m = 0.5 * (lo + hi);
        if ((m - 1.0) * std::sqrt(m - kOneThird) < wt) lo = m;
        else hi = m;
    }
    return 0.5 * (lo + hi);
}

/* Smooth positive scaling factor for zero-subtraction 2D Chebyshev table */
inline double cheb2d_scale(double xk, double wt) {
    return wt * std::sqrt(wt + xk * xk);
}

inline double wq_lund(double q, double wt) {
    const double q2 = q * q;
    return std::sqrt(wt * wt + kOneThird * q2 + 0.25 * q2 * q2);
}

/* Exact universal antiderivative H(q; wt) for d(-ln H)/dq = 2*wt / (q * wq(q)) */
inline double h_viete(double q, double wt) {
    const double q2 = q * q;
    const double w = std::sqrt(wt * wt + kOneThird * q2 + 0.25 * q2 * q2);
    return (2.0 * wt * wt + kOneThird * q2 + 2.0 * wt * w) / q2;
}

template <typename Fn>
double adaptive_gl(Fn&& fn, double a, double b, double tol = 1e-13, int max_depth = 24) {
    if (b <= a) return 0.0;
    const double min_half = 1e-14 * std::max(1.0, std::abs(b) + std::abs(a));
    auto rec = [&](auto& self, double lo, double hi, int depth) -> double {
        const double mid = 0.5 * (lo + hi);
        const double half = 0.5 * (hi - lo);
        double s8 = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double dx = half * kX8[i];
            s8 += kW8[i] * (fn(mid + dx) + fn(mid - dx));
        }
        s8 *= half;
        double s16 = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double dx = half * kX16[i];
            s16 += kW16[i] * (fn(mid + dx) + fn(mid - dx));
        }
        s16 *= half;
        if (!std::isfinite(s16 - s8) || !std::isfinite(s16) ||
            std::abs(s16 - s8) <= tol * (1.0e-3 + std::abs(s16)) ||
            depth >= max_depth || half <= min_half) {
            return s16;
        }
        return self(self, lo, mid, depth + 1) + self(self, mid, hi, depth + 1);
    };
    return rec(rec, a, b, 0);
}

template <typename Fn>
double graded_split_quad(
    Fn&& fn,
    double a,
    double b,
    const double* splits,
    int n_splits,
    double tol = 1e-13) {
    if (b <= a) return 0.0;
    double pts[16];
    bool sing[16];
    int n = 0;
    pts[n] = a; sing[n] = true; ++n;
    double inner[12];
    int ni = 0;
    for (int i = 0; i < n_splits && ni < 12; ++i) {
        if (splits[i] > a + 1e-14 && splits[i] < b - 1e-14) inner[ni++] = splits[i];
    }
    std::sort(inner, inner + ni);
    for (int i = 0; i < ni; ++i) {
        if (inner[i] - pts[n - 1] > 1e-14 * (1.0 + std::abs(pts[n - 1]))) {
            pts[n] = inner[i]; sing[n] = true; ++n;
        }
    }
    pts[n] = b; sing[n] = true; ++n;
    double tot = 0.0;
    for (int i = 0; i + 1 < n; ++i) {
        const double u = pts[i], v = pts[i + 1];
        if (v <= u) continue;
        const double len = v - u;
        if (sing[i] && sing[i + 1]) {
            const double h = 0.5 * len;
            auto fl = [&](double t) {
                const double t2 = t * t;
                return fn(u + h * t2 * t) * (3.0 * h * t2);
            };
            auto fr = [&](double t) {
                const double t2 = t * t;
                return fn(v - h * t2 * t) * (3.0 * h * t2);
            };
            tot += adaptive_gl(fl, 0.0, 1.0, tol) + adaptive_gl(fr, 0.0, 1.0, tol);
        } else {
            tot += adaptive_gl(fn, u, v, tol);
        }
    }
    return tot;
}

/* Normalized Drude-Lorentz spectral density L_j(w') (raw numerator, before / N_j(Eg)) */
inline double drude_lorentz_raw(double w, double wj, double gj) {
    const double w2 = w * w;
    const double diff = w2 - wj * wj;
    const double gw = gj * w;
    return kTwoOverPi * (gj * w2) / (diff * diff + gw * gw);
}

/* Exact kinematic mapping (NR or relativistic velocity scaling for SR/SO) */
inline void eval_kinematics(
    double ef_ry,
    double e_above_ef_ry,
    int rel_mode,
    double& out_xk,
    double& out_xkm,
    double& out_gamma_rel) {
    const double e_pos = (e_above_ef_ry <= 0.0) ? 0.0 : e_above_ef_ry;
    if (rel_mode == 0 || e_pos == 0.0) {
        const double eps = e_pos / ef_ry;
        out_xk = (eps <= 0.0) ? 1.0 : std::sqrt(1.0 + eps);
        out_xkm = (eps <= 0.0) ? 0.0 : (eps / (out_xk + 1.0));
        out_gamma_rel = 1.0;
    } else {
        const double c2 = kSpeedOfLightAu * kSpeedOfLightAu;
        const double eps_rel = (e_pos * (1.0 + e_pos / (4.0 * c2))) / ef_ry;
        out_xk = std::sqrt(1.0 + eps_rel);
        out_xkm = eps_rel / (out_xk + 1.0);
        out_gamma_rel = 1.0 + e_pos / (2.0 * c2);
    }
}

/* Local pole parameters under Kas-Clamped or Uniform spatial mapping */
inline void map_local_poles(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_bohr,
    double rs_int_bohr,
    double& out_wp_ref_ry,
    double& out_wp_int_ry,
    double& out_dw2,
    double& out_scale_a) {
    out_wp_ref_ry = poles.omega_p_ref_ry;
    const double wp_ref2 = out_wp_ref_ry * out_wp_ref_ry;
    const double rs_ref_int = (rs_int_bohr > 1e-6 && std::isfinite(rs_int_bohr)) ? rs_int_bohr : poles.rs_ref_bohr;
    out_wp_int_ry = rs_to_wp_ry(rs_ref_int);
    if (cfg.scaling == ScalingMode::Uniform) {
        out_dw2 = 0.0;
        const double rs_cut = std::max(1.0, cfg.rs_empty_cutoff_bohr);
        if (rs_bohr > rs_cut) {
            const double ratio = rs_cut / rs_bohr;
            out_scale_a = wp_ref2 * ratio * ratio * ratio;
        } else {
            out_scale_a = wp_ref2;
        }
        return;
    }
    /* Kas-Clamped: continuous at rs == rs_int, linear n(r)/n_int decay for rs > rs_int */
    if (rs_bohr <= rs_ref_int) {
        const double wp_loc = rs_to_wp_ry(rs_bohr);
        out_dw2 = std::max(0.0, wp_loc * wp_loc - out_wp_int_ry * out_wp_int_ry);
        out_scale_a = wp_ref2 + out_dw2;
    } else {
        out_dw2 = 0.0;
        const double ratio = rs_ref_int / rs_bohr;
        out_scale_a = wp_ref2 * ratio * ratio * ratio;
    }
}

/* Quadratic recoil dispersion omega_q = wt + 0.5*q^2 (analytic/quadrature fallback) */
void eval_quad_disp_hat(double xk, double xkm, double wt, bool need_re, bool need_im, double* out_re, double* out_im) {
    const double xkp = xk + 1.0;
    auto wq_q2 = [&](double q) { return wt + 0.5 * q * q; };
    if (need_im) {
        if (xk <= 1.0) {
            *out_im = 0.0;
        } else {
            /* t3 = 0.5*q^2 - xk*q + wt + 0.5*q^2 = q^2 - xk*q + wt = 0 */
            const double disc = xk * xk - 4.0 * wt;
            const double qp2 = xkm * xkp - 2.0 * wt;
            if (disc <= 0.0 || qp2 <= 0.0) {
                *out_im = 0.0;
            } else {
                const double sdisc = std::sqrt(disc);
                const double q1 = 0.5 * (xk - sdisc);
                const double q2 = 0.5 * (xk + sdisc);
                const double q_hi = std::min(q2, std::sqrt(qp2));
                if (q_hi <= q1 || q1 <= 0.0) {
                    *out_im = 0.0;
                } else {
                    auto Hq = [&](double q) {
                        const double q2v = q * q;
                        return q2v / (2.0 * wt + q2v);
                    };
                    *out_im = (kPi / (2.0 * xk * wt)) * std::log(Hq(q_hi) / Hq(q1));
                }
            }
        }
    }
    if (need_re) {
        const double em = -0.5 * xkm * xkp;
        auto f2 = [&](double q) {
            const double w = wq_q2(q);
            const double t1 = em - w;
            const double t2 = 0.5 * q * (q - 2.0 * xk) - w;
            const double t3 = t2 + 2.0 * w;
            const double t4 = em + w;
            const double num = std::abs(t1 * t3);
            const double den = std::abs(t2 * t4);
            if (num == 0.0 || den == 0.0) return 0.0;
            return std::log(num / den) / (w * q);
        };
        auto f3 = [&](double q) {
            const double w = wq_q2(q);
            const double t1 = std::abs(0.5 * q * (q + 2.0 * xk) + w);
            const double t2 = std::abs(0.5 * q * (q - 2.0 * xk) + w);
            if (t1 == 0.0 || t2 == 0.0) return 0.0;
            return std::log(t1 / t2) / (w * q);
        };
        auto f1 = [&](double y) {
            const double q = 1.0 / y;
            return f3(q) * q * q;
        };
        double splits[6];
        int ns = 0;
        if (xk * xk > 4.0 * wt) {
            const double s = std::sqrt(xk * xk - 4.0 * wt);
            splits[ns++] = 0.5 * (xk - s);
            splits[ns++] = 0.5 * (xk + s);
        }
        const double qp2 = xkm * xkp - 2.0 * wt;
        if (qp2 > 0.0) splits[ns++] = std::sqrt(qp2);
        const double I2 = graded_split_quad(f2, xkm, xkp, splits, ns, 1e-10);
        const double I3 = graded_split_quad(f3, 0.0, xkp, splits, ns, 1e-10);
        double sp1[4];
        int ns1 = 0;
        for (int i = 0; i < ns; ++i) {
            if (splits[i] > xkp) sp1[ns1++] = 1.0 / splits[i];
        }
        const double I1 = graded_split_quad(f1, 0.0, 1.0 / xkp, sp1, ns1, 1e-10);
        *out_re = -(I2 + I3 + I1) / xk;
    }
}

/* Cancellation-free helper: R(z) = (1 - z^2) * ln|(1+z)/(1-z)| + 2*z */
inline double r_lind(double z) {
    const double az = std::abs(z);
    if (az > 20.0) {
        const double inv = 1.0 / z;
        const double inv2 = inv * inv;
        return inv * ((4.0 / 3.0) + inv2 * ((4.0 / 15.0) + inv2 * ((4.0 / 35.0) + inv2 * (4.0 / 63.0))));
    }
    if (std::abs(az - 1.0) < 1e-14) return 2.0 * z;
    return (1.0 - z * z) * std::log(std::abs((1.0 + z) / (1.0 - z))) + 2.0 * z;
}

/* Lindhard complex dielectric function eps_Lind(q_dim, w_dim) at dimensionless units:
 * q_dim = q / k_F, w_dim = w_Ha / (2 E_F_Ha) = w_Ry / (2 E_F_Ry),
 * wp2_dim = (4 * alpha_HL * rs) / (3 * pi). Exact Q->0 limit: 1 - wp2_dim / w_dim^2. */
inline void lindhard_eps(double q, double w, double wp2_dim, double& eps_r, double& eps_i) {
    if (q <= 1e-12) {
        const double w2 = std::max(1e-24, w * w);
        eps_r = 1.0 - wp2_dim / w2;
        eps_i = 0.0;
        return;
    }
    const double q2 = q * q;
    const double zm = (w / q) - 0.5 * q;
    const double zp = (w / q) + 0.5 * q;
    const double pref0 = 1.5 * wp2_dim / q2;
    eps_r = 1.0 + pref0 * (0.5 / q) * (r_lind(zp) - r_lind(zm));
    const double im_m = (std::abs(zm) < 1.0) ? (1.0 - zm * zm) : 0.0;
    const double im_p = (std::abs(zp) < 1.0) ? (1.0 - zp * zp) : 0.0;
    eps_i = pref0 * (kPi * 0.5 / q) * (im_m - im_p);
}

/* Penn-SPA and exact Lindhard Full Penn Algorithm (FPA) single-pole loss kernel.
 * Returns sigma_hat_re/im normalized identically to Lundqvist SPP so linear pole sum applies. */
void eval_penn_single_hat(
    double rs_bohr,
    double xk,
    double xkm,
    double wt,
    bool full_lindhard,
    bool need_re,
    bool need_im,
    double* out_re,
    double* out_im) {
    if (!full_lindhard) {
        /* Penn-SPA uses exact Lundqvist single-pole dispersion with local r_s shift (already in wt). */
        if (need_re) *out_re = eval_spp_universal_re_cheb2d(xk, xkm, wt);
        if (need_im) *out_im = eval_spp_universal_im_viete(xk, xkm, wt);
        return;
    }
    if (need_re) {
        /* Universal 2D Chebyshev SPP real part (exact f-sum-preserving Hilbert partner). */
        *out_re = eval_spp_universal_re_cheb2d(xk, xkm, wt);
    }
    if (!need_im) return;

    if (xk <= 1.0 || wt <= 1e-12 || rs_bohr <= 0.0) {
        *out_im = 0.0;
        return;
    }
    /* Component HEG defined by plasma frequency w_p_ry = wt * 2 * ef_host_ry */
    const double ef_host_ry = rs_to_ef_ry(rs_bohr);
    const double w_p_ry = wt * 2.0 * ef_host_ry;
    const double e_above_ef_ry = ef_host_ry * xkm * (xk + 1.0);
    if (w_p_ry <= 1e-12 || e_above_ef_ry <= 0.0) {
        *out_im = 0.0;
        return;
    }

    const double rs_p = std::cbrt(12.0 / (w_p_ry * w_p_ry));
    const double kf_p = 1.0 / (hl_alpha() * rs_p);
    const double ef_p_ha = 0.5 * kf_p * kf_p;
    const double wp2_dim = (4.0 * hl_alpha() * rs_p) / (3.0 * kPi);
    const double wp_dim = std::sqrt(wp2_dim);
    const double e_ha = ef_p_ha + 0.5 * e_above_ef_ry;
    const double xp = std::sqrt(2.0 * e_ha) / kf_p;
    const double w_max = 0.5 * (xp * xp - 1.0);
    if (w_max <= 0.0) {
        *out_im = 0.0;
        return;
    }

    auto er_at_ph_edge = [&](double w_val) -> double {
        const double qph_lo = std::sqrt(1.0 + 2.0 * w_val) - 1.0;
        double er = 0.0, ei = 0.0;
        lindhard_eps(qph_lo * (1.0 - 1e-7), w_val, wp2_dim, er, ei);
        return er;
    };
    auto er_at_qlo = [&](double w_val) -> double {
        const double q_lo = xp - std::sqrt(std::max(0.0, xp * xp - 2.0 * w_val));
        double er = 0.0, ei = 0.0;
        lindhard_eps(q_lo, w_val, wp2_dim, er, ei);
        return er;
    };

    /* Exact plasmon-Landau cutoff W_cut where eps_r(qph_lo-, W) = 0 */
    double w_cut = wp_dim;
    if (w_max > wp_dim && er_at_ph_edge(wp_dim * 1.0001) < 0.0) {
        double lo = wp_dim * 1.0001;
        double hi = std::min(w_max, std::max(4.0 * wp_dim, wp_dim + 4.0));
        while (hi < w_max && er_at_ph_edge(hi) < 0.0) {
            hi = std::min(w_max, hi * 2.0);
        }
        if (er_at_ph_edge(hi) >= 0.0) {
            for (int it = 0; it < 28; ++it) {
                const double m = 0.5 * (lo + hi);
                if (er_at_ph_edge(m) < 0.0) lo = m;
                else hi = m;
            }
            w_cut = 0.5 * (lo + hi);
        } else {
            w_cut = hi;
        }
    }

    /* Exact kinematic plasmon onset W_on in [wp_dim, w_cut] where eps_r(Q_-(W), W) crosses 0 */
    double w_on = wp_dim;
    if (w_cut > wp_dim * 1.0001) {
        const double e_lo = er_at_qlo(wp_dim * 1.0001);
        const double e_hi = er_at_qlo(w_cut);
        if (e_lo > 0.0 && e_hi < 0.0) {
            double lo = wp_dim * 1.0001, hi = w_cut;
            for (int it = 0; it < 24; ++it) {
                const double m = 0.5 * (lo + hi);
                if (er_at_qlo(m) > 0.0) lo = m;
                else hi = m;
            }
            w_on = 0.5 * (lo + hi);
        } else if (e_lo > 0.0 && e_hi >= 0.0) {
            w_on = w_cut;
        }
    }

    auto q_integral = [&](double w_val, bool include_plasmon) -> double {
        const double sq = std::sqrt(std::max(0.0, xp * xp - 2.0 * w_val));
        const double q_lo = xp - sq;
        const double q_hi = xp + sq;
        const double qph_lo = std::sqrt(1.0 + 2.0 * w_val) - 1.0;
        const double qph_hi = std::sqrt(1.0 + 2.0 * w_val) + 1.0;
        const double a = std::max(q_lo, qph_lo);
        const double b = std::min(q_hi, qph_hi);
        double tot = 0.0;
        if (b > a) {
            const double la = std::log(std::max(a, 1e-12));
            const double lb = std::log(b);
            const double mid = 0.5 * (la + lb);
            const double half = 0.5 * (lb - la);
            for (int i = 0; i < 8; ++i) {
                for (int sgn : {-1, +1}) {
                    const double qv = std::exp(mid + sgn * half * kX16[i]);
                    double er = 0.0, ei = 0.0;
                    lindhard_eps(qv, w_val, wp2_dim, er, ei);
                    if (ei > 0.0) {
                        tot += kW16[i] * half * (ei / (er * er + ei * ei));
                    }
                }
            }
        }
        if (include_plasmon && w_val > wp_dim && qph_lo > 1e-9) {
            const double q_edge = qph_lo * (1.0 - 1e-7);
            double er_e = 0.0, ei_e = 0.0;
            lindhard_eps(q_edge, w_val, wp2_dim, er_e, ei_e);
            if (er_e < 0.0) {
                double lo = 1e-9, hi = q_edge;
                for (int it = 0; it < 44; ++it) {
                    const double m = 0.5 * (lo + hi);
                    double erm = 0.0, eim = 0.0;
                    lindhard_eps(m, w_val, wp2_dim, erm, eim);
                    if (erm > 0.0) lo = m;
                    else hi = m;
                }
                const double qp = 0.5 * (lo + hi);
                if (qp >= q_lo && qp <= q_hi) {
                    const double dq = std::max(1e-6 * qp, 1e-9);
                    const double q_p = std::min(q_edge, qp + dq);
                    const double q_m = std::max(1e-10, qp - dq);
                    double ep = 0.0, em = 0.0, tmp = 0.0;
                    lindhard_eps(q_p, w_val, wp2_dim, ep, tmp);
                    lindhard_eps(q_m, w_val, wp2_dim, em, tmp);
                    const double der = std::abs((ep - em) / (q_p - q_m));
                    if (der > 1e-15) {
                        tot += kPi / (qp * der);
                    }
                }
            }
        }
        return tot;
    };

    auto integrate_w_seg = [&](double wa, double wb, bool has_pl) -> double {
        if (wb <= wa) return 0.0;
        double acc = 0.0;
        if (!has_pl && wa > 0.0 && wb / wa > 4.0) {
            const double la = std::log(wa);
            const double lb = std::log(wb);
            const double mid = 0.5 * (la + lb);
            const double half = 0.5 * (lb - la);
            for (int i = 0; i < 8; ++i) {
                for (int sgn : {-1, +1}) {
                    const double wv = std::exp(mid + sgn * half * kX16[i]);
                    acc += kW16[i] * half * wv * q_integral(wv, false);
                }
            }
        } else {
            const double mid = 0.5 * (wa + wb);
            const double half = 0.5 * (wb - wa);
            for (int i = 0; i < 8; ++i) {
                for (int sgn : {-1, +1}) {
                    const double wv = mid + sgn * half * kX16[i];
                    acc += kW16[i] * half * q_integral(wv, has_pl);
                }
            }
        }
        return acc;
    };

    double w_tot = 0.0;
    w_tot += integrate_w_seg(0.0, std::min(w_max, wp_dim), false);
    if (w_max > wp_dim) {
        w_tot += integrate_w_seg(wp_dim, std::min(w_max, w_on), false);
    }
    if (w_max > w_on && w_cut > w_on) {
        w_tot += integrate_w_seg(w_on, std::min(w_max, w_cut), true);
    }
    if (w_max > w_cut) {
        w_tot += integrate_w_seg(w_cut, w_max, false);
    }

    const double inv_lambda_bohr = (2.0 * ef_p_ha / (kPi * e_ha)) * w_tot;
    const double k_bohr = xk * std::sqrt(ef_host_ry);
    const double wp2_host = (4.0 * hl_alpha() * rs_bohr) / (3.0 * kPi);
    *out_im = (k_bohr * inv_lambda_bohr) / std::max(1e-30, ef_host_ry * 0.75 * wp2_host * wt * wt);
}

/* Evaluate normalized composite density integral on [Eg, inf) split at w_max.
 * Uses mapped Gauss-Legendre on Region I [Eg, w_max] and Region II [w_max, inf). */
template <typename KernelFn>
void integrate_broadened_spectral(
    const PoleSet& poles,
    const double* local_w,
    const double* local_a,
    double eg_ry,
    double w_max_ry,
    int n_pts_per_reg,
    bool need_re,
    bool need_im,
    KernelFn&& eval_hat,
    double& out_re_sum,
    double& out_im_sum,
    double* out_pole_re,
    double* out_pole_im) {
    out_re_sum = 0.0;
    out_im_sum = 0.0;
    const size_t np = poles.omega_ry.size();
    if (out_pole_re) std::fill(out_pole_re, out_pole_re + np, 0.0);
    if (out_pole_im) std::fill(out_pole_im, out_pole_im + np, 0.0);

    bool any_broad = false;
    double w_scale = 1.0;
    for (size_t j = 0; j < np; ++j) {
        const double gj = poles.gamma_ry[j];
        if (gj <= 1e-12 * local_w[j]) {
            /* Sharp pole: direct exact evaluation at w' = max(local_w[j], eg_ry) */
            const double w_eval = std::max(local_w[j], eg_ry);
            double sre = 0.0, sim = 0.0;
            eval_hat(w_eval, need_re, need_im && (w_eval < w_max_ry), &sre, &sim);
            const double re_j = local_a[j] * sre;
            const double im_j = (w_eval < w_max_ry) ? (local_a[j] * sim) : 0.0;
            out_re_sum += re_j;
            out_im_sum += im_j;
            if (out_pole_re) out_pole_re[j] = re_j;
            if (out_pole_im) out_pole_im[j] = im_j;
        } else {
            any_broad = true;
            w_scale = std::max(w_scale, local_w[j] + gj);
        }
    }
    if (!any_broad) return;

    /* Helper: map t in [0, 1] onto [a, b] with log/tan stretching for infinite tails */
    auto eval_node = [&](double w_p, double jac_w, bool in_reg1) {
        double sre = 0.0, sim = 0.0;
        eval_hat(w_p, need_re, need_im && in_reg1, &sre, &sim);
        if (!in_reg1) sim = 0.0;
        double w_density = 0.0;
        for (size_t j = 0; j < np; ++j) {
            const double gj = poles.gamma_ry[j];
            if (gj <= 1e-12 * local_w[j]) continue;
            const double dj = local_a[j] * drude_lorentz_raw(w_p, local_w[j], gj) / poles.gap_norm[j];
            w_density += dj;
            if (out_pole_re) out_pole_re[j] += dj * jac_w * sre;
            if (out_pole_im && in_reg1) out_pole_im[j] += dj * jac_w * sim;
        }
        out_re_sum += w_density * jac_w * sre;
        if (in_reg1) out_im_sum += w_density * jac_w * sim;
    };

    /* Exact Cauchy-mapped Gauss-Legendre helper on [a, b] centered at (w_c, g_c) */
    auto quad_cauchy = [&](double a, double b, double w_c, double g_c, bool in_reg1, int n_order_16,
                           auto&& weight_fn) {
        if (b <= a) return;
        const double sc = std::max(1e-12, g_c);
        const double t0 = std::atan((a - w_c) / sc);
        const double t1 = std::atan((b - w_c) / sc);
        if (t1 <= t0) return;
        const double mid = 0.5 * (t0 + t1);
        const double half = 0.5 * (t1 - t0);
        const double* ax = (n_order_16 <= 16) ? kX16 : kX32;
        const double* aw = (n_order_16 <= 16) ? kW16 : kW32;
        const int ng_loc = (n_order_16 <= 16) ? 8 : 16;
        for (int i = 0; i < ng_loc; ++i) {
            for (int sgn : {-1, +1}) {
                const double t = mid + sgn * half * ax[i];
                const double ct = std::cos(t);
                const double w_p = w_c + sc * std::tan(t);
                if (w_p > a && w_p < b && std::isfinite(w_p)) {
                    const double jac = half * aw[i] * sc / (ct * ct);
                    weight_fn(w_p, jac, in_reg1);
                }
            }
        }
    };

    int n_broad = 0;
    size_t first_broad = 0;
    double w_min_b = 1e30, g_min_b = 1e30;
    for (size_t j = 0; j < np; ++j) {
        if (poles.gamma_ry[j] > 1e-12 * local_w[j]) {
            if (n_broad == 0) first_broad = j;
            ++n_broad;
            w_min_b = std::min(w_min_b, local_w[j]);
            g_min_b = std::min(g_min_b, poles.gamma_ry[j]);
        }
    }

    if (n_broad == 1) {
        const double w_c = local_w[first_broad];
        const double g_c = poles.gamma_ry[first_broad];
        const double w_inf = std::max(w_max_ry, eg_ry) + 1.0e5 * std::max(w_scale, w_c + g_c);
        if (w_max_ry > eg_ry) {
            quad_cauchy(eg_ry, w_max_ry, w_c, g_c, true, n_pts_per_reg, eval_node);
        }
        quad_cauchy(std::max(eg_ry, w_max_ry), w_inf, w_c, g_c, false, n_pts_per_reg, eval_node);
        return;
    }

    /* Unified composite peak-bracketed Cauchy quadrature for all n_broad >= 2.
     * Merges nearby poles (within 0.35 * max(g_a, g_b)), splits Region I and Region II
     * at midpoints between consecutive merged centers, and evaluates eval_hat once per
     * quadrature node while summing all broadened Lorentzian weights. */
    struct BroadCluster {
        double w_c;
        double g_c;
    };
    std::vector<BroadCluster> raw_c;
    raw_c.reserve(np);
    for (size_t j = 0; j < np; ++j) {
        const double gj = poles.gamma_ry[j];
        if (gj > 1e-12 * local_w[j]) {
            raw_c.push_back(BroadCluster{local_w[j], gj});
        }
    }
    std::sort(raw_c.begin(), raw_c.end(), [](const BroadCluster& a, const BroadCluster& b) {
        return a.w_c < b.w_c;
    });
    std::vector<BroadCluster> merged;
    merged.reserve(raw_c.size());
    for (const auto& c : raw_c) {
        if (!merged.empty() &&
            std::abs(c.w_c - merged.back().w_c) <= 0.35 * std::max(c.g_c, merged.back().g_c)) {
            merged.back().w_c = 0.5 * (merged.back().w_c + c.w_c);
            merged.back().g_c = std::min(merged.back().g_c, c.g_c);
        } else {
            merged.push_back(c);
        }
    }

    const int n_order = (n_pts_per_reg >= 24 && merged.size() <= 4) ? 32 : 16;

    auto integrate_region = [&](double r_lo, double r_hi, bool in_reg1) {
        if (r_hi <= r_lo) return;
        std::vector<double> reg_edges;
        reg_edges.reserve(merged.size() + 2);
        reg_edges.push_back(r_lo);
        for (size_t k = 0; k + 1 < merged.size(); ++k) {
            const double mid = 0.5 * (merged[k].w_c + merged[k + 1].w_c);
            if (mid > reg_edges.back() + 1e-12 && mid < r_hi - 1e-12) {
                reg_edges.push_back(mid);
            }
        }
        reg_edges.push_back(r_hi);

        for (size_t s = 0; s + 1 < reg_edges.size(); ++s) {
            const double sa = reg_edges[s];
            const double sb = reg_edges[s + 1];
            const double smid = 0.5 * (sa + sb);
            /* Pick the merged pole center inside [sa, sb], or the nearest center */
            size_t best_k = 0;
            double best_d = 1e300;
            bool found_in = false;
            for (size_t k = 0; k < merged.size(); ++k) {
                const bool inside = (merged[k].w_c >= sa && merged[k].w_c <= sb);
                const double d = std::abs(merged[k].w_c - smid);
                if (inside && (!found_in || merged[k].g_c < merged[best_k].g_c)) {
                    best_k = k;
                    best_d = d;
                    found_in = true;
                } else if (!found_in && d < best_d) {
                    best_k = k;
                    best_d = d;
                }
            }
            const double wc = merged[best_k].w_c;
            const double gc = std::max(merged[best_k].g_c, 1e-12);
            /* Split wide sub-intervals at the Cauchy center so each half is strictly monotone */
            if (wc > sa + 1e-12 && wc < sb - 1e-12) {
                quad_cauchy(sa, wc, wc, gc, in_reg1, n_order, eval_node);
                quad_cauchy(wc, sb, wc, gc, in_reg1, n_order, eval_node);
            } else {
                quad_cauchy(sa, sb, wc, gc, in_reg1, n_order, eval_node);
            }
        }
    };

    if (w_max_ry > eg_ry) {
        integrate_region(std::max(eg_ry, 1e-12), w_max_ry, true);
    }
    {
        const double a2 = std::max(eg_ry, w_max_ry);
        const double w_hi_max = a2 + 1.0e5 * std::max(w_scale, a2 + 1.0);
        integrate_region(a2, w_hi_max, false);
    }
}

/* Compute exact Chebyshev coefficients of fn on [a, b] */
template <typename Fn>
void fit_cheb1d(Fn&& fn, double a, double b, int n, double* coeffs) {
    double vals[MpseEnergyTable::kMaxDeg];
    const double mid = 0.5 * (a + b);
    const double half = 0.5 * (b - a);
    for (int k = 0; k < n; ++k) {
        const double xk = std::cos(kPi * (k + 0.5) / n);
        vals[k] = fn(mid + half * xk);
    }
    const double scale = 2.0 / n;
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int k = 0; k < n; ++k) {
            s += vals[k] * std::cos(kPi * j * (k + 0.5) / n);
        }
        coeffs[j] = s * scale;
    }
}

double eval_cheb2d_table(int bi, int pi, double un, double vn) {
    const int nu = cheb2d::kNU;
    const int nv = cheb2d::kNV;
    const int p_global = cheb2d::kBandPatchOffsets[bi] + pi;
    const double* base = &cheb2d::kPatchCoeffs[p_global * nu * nv];
    double row[32];
    for (int jv = 0; jv < nv; ++jv) {
        row[jv] = eval_cheb1d(base + jv * nu, nu, un);
    }
    return eval_cheb1d(row, nv, vn);
}

/* Map a panel parameter t in [0,1] to u in [u0, u1] with optional sqrt cusp stretching */
inline double panel_u_from_t(double t, double u0, double u1, bool sl, bool sr) {
    if (sl) return u0 + (u1 - u0) * (t * t);
    if (sr) {
        const double s = 1.0 - t;
        return u1 - (u1 - u0) * (s * s);
    }
    return u0 + (u1 - u0) * t;
}

inline double panel_t_from_u(double u, double u0, double u1, bool sl, bool sr) {
    const double inv = 1.0 / std::max(1e-30, u1 - u0);
    if (sl) return std::sqrt(std::clamp((u - u0) * inv, 0.0, 1.0));
    if (sr) return 1.0 - std::sqrt(std::clamp((u1 - u) * inv, 0.0, 1.0));
    return std::clamp((u - u0) * inv, 0.0, 1.0);
}

}  // namespace

double hl_alpha() {
    static const double a = std::cbrt(4.0 / (9.0 * kPi));
    return a;
}

double rs_to_ef_ry(double rs_bohr) {
    const double k = hl_alpha() * std::max(rs_bohr, 1e-6);
    return 1.0 / (k * k);
}

double rs_to_wp_ry(double rs_bohr) {
    const double r = std::max(rs_bohr, 1e-6);
    return 2.0 * std::sqrt(3.0 / (r * r * r));
}

double wp_ry_to_rs(double wp_ry) {
    const double w_ha = 0.5 * std::max(wp_ry, 1e-12);
    return std::cbrt(3.0 / (w_ha * w_ha));
}

double lundqvist_wt_max(double xk, double xkm) {
    if (xk <= 1.0 || xkm <= 0.0) return 0.0;
    if (xk <= kXkStar) {
        return xkm * std::sqrt(std::max(0.0, xk - kOneThird));
    }
    const double d = xk * xk - kOneThird;
    return (2.0 / (3.0 * kSqrt3 * xk)) * d * std::sqrt(d);
}

double lundqvist_xc_of_wt(double wt) {
    if (wt <= 0.0) return 1.0;
    if (wt <= cheb2d::kWtStar) {
        double lo = 1.0, hi = cheb2d::kXkStar;
        for (int i = 0; i < 64; ++i) {
            const double m = 0.5 * (lo + hi);
            if ((m - 1.0) * std::sqrt(m - kOneThird) < wt) lo = m;
            else hi = m;
        }
        return 0.5 * (lo + hi);
    }
    double lo = cheb2d::kXkStar;
    double hi = std::max(cheb2d::kXkStar * 2.0, 2.0 + 3.0 * wt);
    for (int i = 0; i < 64; ++i) {
        const double m = 0.5 * (lo + hi);
        const double d = m * m - kOneThird;
        const double val = (2.0 / (3.0 * kSqrt3 * m)) * d * std::sqrt(d);
        if (val < wt) lo = m;
        else hi = m;
    }
    return 0.5 * (lo + hi);
}

double eval_dirac_hara_ex_ry(double rs_bohr, double xk, double xkm) {
    const double rs = std::max(rs_bohr, 1e-6);
    const double ef = rs_to_ef_ry(rs);
    const double wp2 = (4.0 * hl_alpha() * rs) / (3.0 * kPi);
    if (xkm <= 1e-15) {
        return -1.5 * ef * wp2;
    }
    const double xkp = xk + 1.0;
    const double flg = std::log(xkp / xkm);
    const double edxc = -(xkm * xkp / (2.0 * xk)) * flg;
    return -1.5 * ef * wp2 * (1.0 + edxc);
}

double eval_spp_universal_im_viete(double xk, double xkm, double wt) {
    if (xk <= 1.0 || xkm <= 0.0 || wt <= 0.0) return 0.0;
    const double wt_max = lundqvist_wt_max(xk, xkm);
    if (wt >= wt_max) return 0.0;

    const double xk2 = xk * xk;
    const double d = xk2 - kOneThird;
    const double denom = 2.0 * d * d * d;
    if (denom <= 1e-30) return 0.0;

    const double c1 = (27.0 * xk2 * wt * wt) / denom;
    const double phi = std::acos(std::clamp(1.0 - c1, -1.0, 1.0));
    const double phit = phi * kOneThird;
    const double cp = std::cos(phit);
    const double sp = std::sin(phit);
    const double A = d / xk;
    const double q1 = (A * kOneThird) * (1.0 - cp + kSqrt3 * sp);
    const double q2 = (A * kOneThird) * (1.0 + 2.0 * cp);

    const double xk2m1 = xkm * (xk + 1.0);
    const double rad = (4.0 / 9.0) - 4.0 * wt * wt + xk2m1 * xk2m1;
    const double qp2 = -(2.0 * kOneThird) + std::sqrt(std::max(0.0, rad));
    const double q_hi = std::min(q2, std::sqrt(std::max(0.0, qp2)));
    if (q1 <= 0.0 || q_hi <= q1) return 0.0;

    const double h_lo = h_viete(q1, wt);
    const double h_hi = h_viete(q_hi, wt);
    if (h_lo <= h_hi || h_hi <= 0.0) return 0.0;
    return (kPi / (2.0 * xk * wt)) * std::log(h_lo / h_hi);
}

double eval_spp_universal_re_analytic(double xk, double xkm, double wt) {
    if (wt <= 0.0) return 0.0;
    const double xk_c = std::max(1.0, xk);
    const double xkm_c = std::max(0.0, xkm);
    const double xkp = xk_c + 1.0;
    const double em = -0.5 * xkm_c * xkp;

    auto f2 = [&](double q) -> double {
        const double w = wq_lund(q, wt);
        const double t1 = em - w;
        const double t2 = 0.5 * q * (q - 2.0 * xk_c) - w;
        const double t3 = t2 + 2.0 * w;
        const double t4 = em + w;
        const double den = t2 * t4;
        const double num = t1 * t3;
        if (den == 0.0 || num == 0.0) return 0.0;
        const double ratio = std::abs(num / den);
        if (ratio <= 0.0 || !std::isfinite(ratio)) return 0.0;
        return std::log(ratio) / (w * q);
    };
    auto f3 = [&](double q) -> double {
        const double w = wq_lund(q, wt);
        const double t1 = 0.5 * q * (q + 2.0 * xk_c) + w;
        const double t2 = 0.5 * q * (q - 2.0 * xk_c) + w;
        if (t1 == 0.0 || t2 == 0.0) return 0.0;
        const double ratio = std::abs(t1 / t2);
        if (ratio <= 0.0 || !std::isfinite(ratio)) return 0.0;
        return std::log(ratio) / (w * q);
    };
    auto f1 = [&](double y) -> double {
        const double q = 1.0 / y;
        return f3(q) * q * q;
    };

    double rs[8];
    int nr = 0;
    const double A = (xk_c * xk_c - kOneThird) / xk_c;
    const double C = (wt * wt) / xk_c;
    if (A > 0.0) {
        const double qm = (2.0 * kOneThird) * A;
        if (qm * qm * (qm - A) + C <= 0.0) {
            const double c1 = (27.0 * C) / (2.0 * A * A * A);
            const double phi = std::acos(std::clamp(1.0 - c1, -1.0, 1.0));
            const double phit = phi * kOneThird;
            rs[nr++] = (A * kOneThird) * (1.0 - std::cos(phit) + kSqrt3 * std::sin(phit));
            rs[nr++] = (A * kOneThird) * (1.0 + 2.0 * std::cos(phit));
        } else if (qm > 0.0 && qm < 2.0 * xk_c) {
            rs[nr++] = qm;
        }
    }
    const double rhs = 0.5 * xkm_c * xkp;
    if (rhs > wt) {
        const double disc = (kOneThird * kOneThird) - (wt * wt - rhs * rhs);
        if (disc >= 0.0) {
            const double u = 2.0 * (-kOneThird + std::sqrt(disc));
            if (u > 0.0) rs[nr++] = std::sqrt(u);
        }
    }
    if (wt < xkp * 10.0) rs[nr++] = wt;

    double sp1[8];
    int n1 = 0;
    for (int i = 0; i < nr; ++i) {
        if (rs[i] > xkp) sp1[n1++] = 1.0 / rs[i];
    }

    const double I2 = graded_split_quad(f2, xkm_c, xkp, rs, nr, 1e-13);
    const double I3 = graded_split_quad(f3, 0.0, xkp, rs, nr, 1e-13);
    const double I1 = graded_split_quad(f1, 0.0, 1.0 / xkp, sp1, n1, 1e-13);
    return -(I2 + I3 + I1) / xk_c;
}

double eval_spp_universal_re_cheb2d(double xk, double xkm, double wt) {
    if (wt <= 0.0) return 0.0;
    const double xk_c = std::max(1.0, xk);
    const double xkm_c = std::max(0.0, xkm);

    /* Outside-box asymptotic 1: large w_tilde >> x_k^2 (exact C_CH tail curve) */
    if (wt >= cheb2d::kWtMax) {
        if (wt > 4.0 * xk_c * xk_c) {
            const double t = 1.0 / std::sqrt(wt);
            const double t_max = 1.0 / std::sqrt(cheb2d::kWtMax);
            const double tn = std::clamp(2.0 * (t / t_max) - 1.0, -1.0, 1.0);
            const double c_eff = eval_cheb1d(cheb2d::kTailCoeffs, cheb2d::kNTail, tn);
            return -c_eff / (wt * std::sqrt(wt));
        }
        return eval_spp_universal_re_analytic(xk_c, xkm_c, wt);
    }

    /* Outside-box asymptotic 2: dilute / ultra-high x_k */
    if (xkm_c > cheb2d::kXkmMax) {
        const double zeta = (2.0 * wt) / (xk_c * xk_c);
        if (zeta >= 1e-4 && zeta <= 1e2) {
            const double u = (std::log10(zeta) + 4.0) / 6.0;
            const double un = std::clamp(2.0 * u - 1.0, -1.0, 1.0);
            const double g = eval_cheb1d(cheb2d::kDiluteCoeffs, cheb2d::kNDilute, un);
            return g / (xk_c * xk_c * xk_c);
        }
        return eval_spp_universal_re_analytic(xk_c, xkm_c, wt);
    }

    /* Clamp tiny wt below box to static limit */
    const double wt_q = (wt < cheb2d::kWtMin) ? cheb2d::kWtMin : wt;

    int bi = cheb2d::kNBands - 1;
    for (int i = 0; i < cheb2d::kNBands; ++i) {
        if (wt_q <= cheb2d::kWtEdges[i + 1]) {
            bi = i;
            break;
        }
    }
    const double w0 = cheb2d::kWtEdges[bi];
    const double w1 = cheb2d::kWtEdges[bi + 1];
    double vn = 0.0;
    if (bi == cheb2d::kSqrtBandIdx) {
        const double tv = std::sqrt(std::max(0.0, wt_q - w0) / std::max(1e-30, w1 - w0));
        vn = std::clamp(2.0 * tv - 1.0, -1.0, 1.0);
    } else {
        const double v0 = std::log(w0);
        const double v1 = std::log(w1);
        vn = std::clamp((2.0 * std::log(wt_q) - (v0 + v1)) / (v1 - v0), -1.0, 1.0);
    }

    const double x_max = 1.0 + cheb2d::kXkmMax;
    const double xA = lundqvist_xa_of_wt(wt_q);
    const double x_mid = xA + (4.0 * (xA - 1.0) * (x_max - xA)) / (x_max + 3.0 * xA - 4.0);

    int pi = 0;
    double t = 0.0;
    if (bi < cheb2d::kSqrtBandIdx) {
        const double x_half = 0.5 * (1.0 + xA);
        if (xk_c <= x_half) {
            pi = 0;
            t = std::sqrt(std::sqrt(std::clamp((xk_c - 1.0) / std::max(1e-30, x_half - 1.0), 0.0, 1.0)));
        } else if (xk_c <= xA) {
            pi = 1;
            t = 1.0 - std::sqrt(std::sqrt(std::clamp((xA - xk_c) / std::max(1e-30, xA - x_half), 0.0, 1.0)));
        } else if (xk_c <= x_mid) {
            pi = 2;
            t = std::sqrt(std::sqrt(std::clamp((xk_c - xA) / std::max(1e-30, x_mid - xA), 0.0, 1.0)));
        } else {
            pi = 3;
            const double ln0 = std::log(std::max(1e-30, x_mid - 1.0));
            const double ln1 = std::log(x_max - 1.0);
            t = (std::log(std::max(1e-30, xk_c - 1.0)) - ln0) / (ln1 - ln0);
        }
    } else {
        const double xB = lundqvist_xc_of_wt(wt_q);
        const double x_half = 0.5 * (1.0 + xB);
        if (xk_c <= x_half) {
            pi = 0;
            t = std::sqrt(std::sqrt(std::clamp((xk_c - 1.0) / std::max(1e-30, x_half - 1.0), 0.0, 1.0)));
        } else if (xk_c <= xB) {
            pi = 1;
            t = 1.0 - std::sqrt(std::sqrt(std::clamp((xB - xk_c) / std::max(1e-30, xB - x_half), 0.0, 1.0)));
        } else if (xk_c <= xA) {
            pi = 2;
            t = 1.0 - std::sqrt(std::sqrt(std::clamp((xA - xk_c) / std::max(1e-30, xA - xB), 0.0, 1.0)));
        } else if (xk_c <= x_mid) {
            pi = 3;
            t = std::sqrt(std::sqrt(std::clamp((xk_c - xA) / std::max(1e-30, x_mid - xA), 0.0, 1.0)));
        } else {
            pi = 4;
            const double ln0 = std::log(std::max(1e-30, x_mid - 1.0));
            const double ln1 = std::log(x_max - 1.0);
            t = (std::log(std::max(1e-30, xk_c - 1.0)) - ln0) / (ln1 - ln0);
        }
    }
    const double un = std::clamp(2.0 * t - 1.0, -1.0, 1.0);
    return eval_cheb2d_table(bi, pi, un, vn) / cheb2d_scale(xk_c, wt_q);
}

SelfEnergyPoint eval_mpse_point(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_bohr,
    double rs_int_bohr,
    double e_above_ef_ry,
    int rel_mode,
    bool real_only,
    double* out_pole_re_ry,
    double* out_pole_im_mag_ry) {
    SelfEnergyPoint out{};
    if (poles.omega_ry.empty() || !std::isfinite(rs_bohr) || !std::isfinite(e_above_ef_ry)) {
        out.re_ry = std::numeric_limits<double>::quiet_NaN();
        out.im_mag_ry = std::numeric_limits<double>::quiet_NaN();
        return out;
    }
    const double rs = std::max(rs_bohr, 1e-6);
    const double ef = rs_to_ef_ry(rs);
    const double wp2 = (4.0 * hl_alpha() * rs) / (3.0 * kPi);
    const double two_ef = 2.0 * ef;
    const double inv_two_ef = 1.0 / two_ef;
    const double inv_two_ef2 = inv_two_ef * inv_two_ef;

    double xk = 1.0, xkm = 0.0, gamma_rel = 1.0;
    eval_kinematics(ef, e_above_ef_ry, rel_mode, xk, xkm, gamma_rel);

    out.re_ex_ry = eval_dirac_hara_ex_ry(rs, xk, xkm);

    double wp_ref = 0.0, wp_int = 0.0, dw2 = 0.0, scale_a = 0.0;
    map_local_poles(poles, cfg, rs, rs_int_bohr, wp_ref, wp_int, dw2, scale_a);

    const size_t np = poles.omega_ry.size();
    double local_w[kMaxPoles];
    double local_a[kMaxPoles];
    for (size_t j = 0; j < np; ++j) {
        local_w[j] = std::sqrt(poles.omega_ry[j] * poles.omega_ry[j] + dw2);
        local_a[j] = poles.weight[j] * scale_a;
    }

    const double wt_max = (cfg.dispersion == DispersionMode::Quadratic)
        ? ((xk > 1.0) ? std::max(0.0, 0.5 * (std::sqrt(std::max(0.0, xk * xk - 1.0)))) : 0.0)
        : lundqvist_wt_max(xk, xkm);
    const double w_max_ry = two_ef * wt_max;
    const double eg_ry = std::max(0.0, poles.gap_ry);

    const double c_pref = gamma_rel * ef * 0.75 * wp2 * inv_two_ef2;
    const bool use_analytic = (cfg.eval_mode == EvalMode::Analytic);

    auto eval_hat = [&](double w_p, bool need_re, bool need_im, double* sre, double* sim) {
        const double wt = w_p * inv_two_ef;
        switch (cfg.dispersion) {
            case DispersionMode::Lundqvist:
                if (need_re) *sre = use_analytic ? eval_spp_universal_re_analytic(xk, xkm, wt)
                                                 : eval_spp_universal_re_cheb2d(xk, xkm, wt);
                if (need_im) *sim = eval_spp_universal_im_viete(xk, xkm, wt);
                break;
            case DispersionMode::Quadratic:
                eval_quad_disp_hat(xk, xkm, wt, need_re, need_im, sre, sim);
                break;
            case DispersionMode::PennSpa:
                eval_penn_single_hat(rs, xk, xkm, wt, false, need_re, need_im, sre, sim);
                break;
            case DispersionMode::PennFpa:
                eval_penn_single_hat(rs, xk, xkm, wt, true, need_re, need_im, sre, sim);
                break;
        }
    };

    double re_sum = 0.0, im_sum = 0.0;
    const int n_pts = use_analytic ? 32 : 24;
    integrate_broadened_spectral(
        poles, local_w, local_a, eg_ry, w_max_ry, n_pts,
        true, !real_only, eval_hat,
        re_sum, im_sum, out_pole_re_ry, out_pole_im_mag_ry);

    out.re_corr_ry = c_pref * re_sum;
    out.re_ry = out.re_ex_ry + out.re_corr_ry;
    out.im_mag_ry = real_only ? 0.0 : std::max(0.0, c_pref * im_sum);

    if (out_pole_re_ry) {
        for (size_t j = 0; j < np; ++j) out_pole_re_ry[j] *= c_pref;
    }
    if (out_pole_im_mag_ry) {
        for (size_t j = 0; j < np; ++j) {
            out_pole_im_mag_ry[j] = real_only ? 0.0 : std::max(0.0, out_pole_im_mag_ry[j] * c_pref);
        }
    }

    if (cfg.onshell_dyson) {
        /* Quasiparticle renormalization factor Z(E) = (1 - d Re Sigma / dE)^{-1} */
        const double de = std::max(1e-4, 1e-3 * (ef + std::max(0.0, e_above_ef_ry)));
        MpseConfig no_dyson = cfg;
        no_dyson.onshell_dyson = false;
        const double e_lo = std::max(0.0, e_above_ef_ry - de);
        const double e_hi = e_above_ef_ry + de;
        const auto s_lo = eval_mpse_point(poles, no_dyson, rs, rs_int_bohr, e_lo, rel_mode, true);
        const auto s_hi = eval_mpse_point(poles, no_dyson, rs, rs_int_bohr, e_hi, rel_mode, true);
        const double dsdE = (s_hi.re_ry - s_lo.re_ry) / (e_hi - e_lo);
        out.z_qp = std::clamp(1.0 / (1.0 - dsdE), 0.05, 1.0);
    } else {
        out.z_qp = 1.0;
    }
    return out;
}

void eval_mpse_offshell(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_bohr,
    double rs_int_bohr,
    double k_bohr,
    double e_tot_ry,
    double* out_re_ry,
    double* out_im_mag_ry) {
    const double rs = std::max(rs_bohr, 1e-6);
    const double kf = 1.0 / (hl_alpha() * rs);
    const double ef = kf * kf;
    const double two_ef = 2.0 * ef;
    const double wp2 = (4.0 * hl_alpha() * rs) / (3.0 * kPi);
    const double xk = std::max(1e-6, k_bohr / kf);
    const double e_half = e_tot_ry / two_ef;  /* Fermi level is at e_half = 0.5 */

    double wp_ref = 0.0, wp_int = 0.0, dw2 = 0.0, scale_a = 0.0;
    map_local_poles(poles, cfg, rs, rs_int_bohr, wp_ref, wp_int, dw2, scale_a);
    const size_t np = poles.omega_ry.size();

    const bool need_re = (out_re_ry != nullptr);
    const bool need_im = (out_im_mag_ry != nullptr);
    if (!need_re && !need_im) return;

    auto bisect_root = [](auto&& fn, double a, double b) -> double {
        double lo = a, hi = b;
        double fl = fn(lo);
        for (int it = 0; it < 64; ++it) {
            const double m = 0.5 * (lo + hi);
            const double fm = fn(m);
            if (fl * fm <= 0.0) {
                hi = m;
            } else {
                lo = m;
                fl = fm;
            }
        }
        return 0.5 * (lo + hi);
    };

    auto eval_single_offshell = [&](double wt, double& sre, double& sim) {
        const double xkm = std::abs(xk - 1.0);
        const double xkp = xk + 1.0;
        sre = 0.0;
        sim = 0.0;

        if (need_re) {
            /* Real part: exact PV integral over q (both Coulomb-hole & screened-exchange) */
            auto f_ch = [&](double q) -> double {
                const double w = wq_lund(q, wt);
                const double t1 = 0.5 * (xk + q) * (xk + q) - e_half + w;
                const double t2 = 0.5 * (xk - q) * (xk - q) - e_half + w;
                if (t1 == 0.0 || t2 == 0.0) return 0.0;
                return std::log(std::abs(t1 / t2)) / (w * q);
            };
            auto f_ch_inf = [&](double y) -> double {
                const double q = 1.0 / y;
                return f_ch(q) * q * q;
            };
            auto f_sex = [&](double q) -> double {
                const double w = wq_lund(q, wt);
                const double t1 = 0.5 - e_half - w;
                const double t2 = 0.5 * (xk - q) * (xk - q) - e_half - w;
                const double t3 = 0.5 * (xk - q) * (xk - q) - e_half + w;
                const double t4 = 0.5 - e_half + w;
                const double num = std::abs(t1 * t3);
                const double den = std::abs(t2 * t4);
                if (num == 0.0 || den == 0.0) return 0.0;
                return std::log(num / den) / (w * q);
            };

            /* Collect singular points of f_ch and f_sex */
            double splits[12];
            int ns = 0;
            auto add_quad_roots = [&](double sgn_w) {
                /* Solve 0.5*u^2 - e_half + sgn_w*wq(|u-xk|) = 0 by quick scan + bisection */
                const double q_hi = std::max(xkp + 2.0, std::sqrt(std::max(0.0, 2.0 * std::abs(e_half))) + 4.0);
                auto g = [&](double q) { return 0.5 * (xk - q) * (xk - q) - e_half + sgn_w * wq_lund(q, wt); };
                double prev = g(0.0);
                const int nscan = 64;
                for (int i = 1; i <= nscan && ns < 10; ++i) {
                    const double qa = q_hi * (i - 1) / nscan;
                    const double qb = q_hi * i / nscan;
                    const double cur = g(qb);
                    if (prev * cur <= 0.0) {
                        splits[ns++] = bisect_root(g, qa, qb);
                    }
                    prev = cur;
                }
            };
            add_quad_roots(+1.0);
            add_quad_roots(-1.0);
            /* Also root of 0.5 - e_half +/- wq(q) = 0 */
            for (double sgn : {-1.0, +1.0}) {
                const double rhs = sgn * (e_half - 0.5);
                if (rhs > wt && ns < 12) {
                    const double disc = (kOneThird * kOneThird) - (wt * wt - rhs * rhs);
                    if (disc >= 0.0) {
                        const double u = 2.0 * (-kOneThird + std::sqrt(disc));
                        if (u > 0.0) splits[ns++] = std::sqrt(u);
                    }
                }
            }
            double sp1[12];
            int n1 = 0;
            for (int i = 0; i < ns; ++i) {
                if (splits[i] > xkp) sp1[n1++] = 1.0 / splits[i];
            }
            const double I_ch = graded_split_quad(f_ch, 0.0, xkp, splits, ns, 1e-10) +
                                graded_split_quad(f_ch_inf, 0.0, 1.0 / xkp, sp1, n1, 1e-10);
            const double I_sex = graded_split_quad(f_sex, xkm, xkp, splits, ns, 1e-10);
            sre = -(I_ch + I_sex) / xk;
        }

        if (need_im) {
            /* Imaginary part magnitude |Im Sigma_c^R(k, E)| >= 0:
             * Particle branch: e_half > 0.5 + wt; Hole branch: e_half < 0.5 - wt. */
            double im_tot = 0.0;
            if (e_half > 0.5 + wt) {
                /* Particle: max(1, (xk-q)^2) + 2*wq < 2*e_half < (xk+q)^2 + 2*wq */
                double q_lo = 0.0;
                if (0.5 * xk * xk + wt < e_half) {
                    double lo = 0.0, hi = std::sqrt(2.0 * (e_half - 0.5)) + xk + 2.0;
                    for (int it = 0; it < 64; ++it) {
                        const double m = 0.5 * (lo + hi);
                        if (0.5 * (xk + m) * (xk + m) + wq_lund(m, wt) < e_half) lo = m;
                        else hi = m;
                    }
                    q_lo = 0.5 * (lo + hi);
                }
                const double q_hi_max = std::max(xkp + 2.0, std::sqrt(2.0 * e_half) + xk + 4.0);
                auto gp = [&](double q) {
                    const double kmq2 = (xk - q) * (xk - q);
                    return 0.5 * std::max(1.0, kmq2) + wq_lund(q, wt) - e_half;
                };
                double pts[16];
                int npts = 0;
                auto add_pt = [&](double q) {
                    if (q >= q_lo && q <= q_hi_max && npts < 16) pts[npts++] = q;
                };
                add_pt(q_lo);
                add_pt(xkm);
                add_pt(xkp);
                add_pt(q_hi_max);

                /* Piece A (xk > 1): [0, xk - 1], strictly convex */
                if (xk > 1.0) {
                    const double qa_end = xk - 1.0;
                    auto gp_d = [&](double q) {
                        return (q - xk) + q * (kOneThird + 0.5 * q * q) / wq_lund(q, wt);
                    };
                    const double q_min = (gp_d(qa_end) <= 0.0) ? qa_end : bisect_root(gp_d, 0.0, qa_end);
                    add_pt(q_min);
                    if (gp(0.0) * gp(q_min) <= 0.0) add_pt(bisect_root(gp, 0.0, q_min));
                    if (q_min < qa_end && gp(q_min) * gp(qa_end) <= 0.0) add_pt(bisect_root(gp, q_min, qa_end));
                }

                /* Piece B: [xkm, xkp], 0.5 + wq(q) - e_half = 0 strictly increasing */
                const double rhs = e_half - 0.5;
                if (rhs > wt) {
                    const double disc = (kOneThird * kOneThird) - (wt * wt - rhs * rhs);
                    if (disc >= 0.0) {
                        const double u = 2.0 * (-kOneThird + std::sqrt(disc));
                        if (u > 0.0) {
                            const double q4 = std::sqrt(u);
                            if (q4 >= xkm && q4 <= xkp) add_pt(q4);
                        }
                    }
                }

                /* Piece C: [xkp, q_hi_max], strictly increasing */
                if (gp(xkp) <= 0.0 && gp(q_hi_max) >= 0.0) {
                    add_pt(bisect_root(gp, xkp, q_hi_max));
                }

                std::sort(pts, pts + npts);
                for (int i = 0; i + 1 < npts; ++i) {
                    const double a = pts[i];
                    const double b = pts[i + 1];
                    if (b - a <= 1e-15 * std::max(1.0, b)) continue;
                    const double mid = 0.5 * (a + b);
                    if (mid > 0.0 && gp(mid) < 0.0) {
                        const double ha = h_viete(std::max(1e-30, a), wt);
                        const double hb = h_viete(b, wt);
                        if (ha > hb && hb > 0.0) im_tot += std::log(ha / hb);
                    }
                }
            } else if (e_half < 0.5 - wt) {
                /* Hole: q in [|xk-1|, xk+1] with 0.5*(xk-q)^2 - wq < e_half < 0.5 - wq */
                const double rhs = 0.5 - e_half;
                if (rhs > wt) {
                    const double disc = (kOneThird * kOneThird) - (wt * wt - rhs * rhs);
                    const double u = (disc >= 0.0) ? (2.0 * (-kOneThird + std::sqrt(disc))) : -1.0;
                    const double q4 = (u > 0.0) ? std::sqrt(u) : -1.0;
                    const double q_upper = std::min(xkp, q4);
                    if (q_upper > xkm) {
                        auto gh = [&](double q) { return 0.5 * (xk - q) * (xk - q) - wq_lund(q, wt) - e_half; };
                        auto ght = [&](double q) { return 0.5 - wq_lund(q, wt) - e_half; };
                        double pts[16];
                        int npts = 0;
                        auto add_pt = [&](double q) {
                            if (q >= xkm && q <= q_upper && npts < 16) pts[npts++] = q;
                        };
                        add_pt(xkm);
                        add_pt(q_upper);

                        /* Strictly decreasing piece: [xkm, min(xk, q_upper)] */
                        const double q_dec_hi = std::min(xk, q_upper);
                        if (q_dec_hi > xkm) {
                            add_pt(q_dec_hi);
                            if (gh(xkm) * gh(q_dec_hi) <= 0.0) {
                                add_pt(bisect_root(gh, xkm, q_dec_hi));
                            }
                        }

                        /* Remaining bounded piece: [max(xkm, xk), q_upper] (width <= 1.0) */
                        const double q_rem_lo = std::max(xkm, xk);
                        if (q_upper > q_rem_lo) {
                            add_pt(q_rem_lo);
                            const int nscan = 32;
                            double prev = gh(q_rem_lo);
                            for (int i = 1; i <= nscan && npts < 15; ++i) {
                                const double qa = q_rem_lo + (q_upper - q_rem_lo) * (i - 1) / nscan;
                                const double qb = q_rem_lo + (q_upper - q_rem_lo) * i / nscan;
                                const double cur = gh(qb);
                                if (prev * cur <= 0.0) {
                                    add_pt(bisect_root(gh, qa, qb));
                                }
                                prev = cur;
                            }
                        }

                        std::sort(pts, pts + npts);
                        for (int i = 0; i + 1 < npts; ++i) {
                            const double a = pts[i];
                            const double b = pts[i + 1];
                            if (b - a <= 1e-15 * std::max(1.0, b)) continue;
                            const double mid = 0.5 * (a + b);
                            if (mid > 0.0 && gh(mid) < 0.0 && ght(mid) > 0.0) {
                                const double ha = h_viete(std::max(1e-30, a), wt);
                                const double hb = h_viete(b, wt);
                                if (ha > hb && hb > 0.0) im_tot += std::log(ha / hb);
                            }
                        }
                    }
                }
            }
            sim = (kPi / (2.0 * xk * wt)) * im_tot;
        }
    };

    const double c_pref = ef * 0.75 * wp2 / (two_ef * two_ef);
    double re_sum = 0.0, im_sum = 0.0;
    for (size_t j = 0; j < np; ++j) {
        const double wj = std::sqrt(poles.omega_ry[j] * poles.omega_ry[j] + dw2);
        const double aj = poles.weight[j] * scale_a;
        const double gj = poles.gamma_ry[j];
        if (gj <= 1e-12 * wj) {
            double sre = 0.0, sim = 0.0;
            eval_single_offshell(wj / two_ef, sre, sim);
            re_sum += aj * sre;
            im_sum += aj * sim;
        } else {
            /* Cauchy-tangent 32-pt average over w' in [Eg, inf) */
            const double eg = std::max(0.0, poles.gap_ry);
            const double c = std::max(wj + gj, 1.0);
            const double t0 = std::atan(eg / c);
            const double t1 = 0.5 * kPi - 1e-12;
            const double mid = 0.5 * (t0 + t1);
            const double half = 0.5 * (t1 - t0);
            double rj = 0.0, ij = 0.0;
            for (int i = 0; i < 16; ++i) {
                for (int sgn : {-1, +1}) {
                    const double t = mid + sgn * half * kX32[i];
                    const double ct = std::cos(t);
                    const double w_p = c * std::tan(t);
                    if (w_p <= eg || !std::isfinite(w_p)) continue;
                    const double jac = half * kW32[i] * c / (ct * ct);
                    const double dens = drude_lorentz_raw(w_p, wj, gj) / poles.gap_norm[j];
                    double sre = 0.0, sim = 0.0;
                    eval_single_offshell(w_p / two_ef, sre, sim);
                    rj += dens * jac * sre;
                    ij += dens * jac * sim;
                }
            }
            re_sum += aj * rj;
            im_sum += aj * ij;
        }
    }
    if (out_re_ry) *out_re_ry = c_pref * re_sum;
    if (out_im_mag_ry) *out_im_mag_ry = std::max(0.0, c_pref * im_sum);
}

MpseEnergyTable build_mpse_energy_table(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_int_bohr,
    double e_above_ef_ry,
    double rs_min,
    double rs_max,
    int rel_mode,
    bool real_only) {
    MpseEnergyTable tbl{};
    tbl.e_above_ef_ry = e_above_ef_ry;
    tbl.rs_cut = std::max(1.0, cfg.rs_empty_cutoff_bohr);
    tbl.rs_min = std::max(1e-6, rs_min * 0.98);
    tbl.rs_max = std::min(tbl.rs_cut, std::max(tbl.rs_min * 1.01, rs_max * 1.02));
    tbl.u_min = std::log(tbl.rs_min);
    tbl.u_max = std::log(std::max(tbl.rs_min * 1.01, tbl.rs_max));
    tbl.rel_mode = rel_mode;
    tbl.real_only = real_only;

    /* Precompute dilute linear-in-density scales at rs = rs_cut */
    const auto dil = eval_mpse_point(poles, cfg, tbl.rs_cut, rs_int_bohr, e_above_ef_ry, rel_mode, real_only);
    tbl.dilute_re_corr_scale = dil.re_corr_ry;
    tbl.dilute_im_scale = dil.im_mag_ry;

    /* Collect cusp split points inside (u_min, u_max):
     *   - Kas-Clamped transition u = ln(rs_int)
     *   - Sharp-pole kinematic onset where wt_max(xk(rs)) == w_j(rs) / (2 E_F(rs)) */
    double splits[16];
    int ns = 0;
    const double u_int = std::log(std::max(1e-6, rs_int_bohr));
    if (cfg.scaling == ScalingMode::KasShift && u_int > tbl.u_min + 1e-6 && u_int < tbl.u_max - 1e-6) {
        splits[ns++] = u_int;
    }
    double wp_ref = 0.0, wp_int = 0.0;
    wp_ref = poles.omega_p_ref_ry;
    wp_int = rs_to_wp_ry(rs_int_bohr);
    for (size_t j = 0; j < poles.omega_ry.size() && ns < 12; ++j) {
        /* Split at the kinematic plasmon onset wt_max(xk(rs)) == w_j(rs) / (2 E_F(rs)) for both
         * sharp AND broadened poles (broadened poles still exhibit a strong onset knee!). */
        auto diff_fn = [&](double u) -> double {
            const double rs = std::exp(u);
            const double ef = rs_to_ef_ry(rs);
            double xk = 1.0, xkm = 0.0, gr = 1.0;
            eval_kinematics(ef, e_above_ef_ry, rel_mode, xk, xkm, gr);
            const double w_max = 2.0 * ef * lundqvist_wt_max(xk, xkm);
            double dw2 = 0.0;
            if (cfg.scaling == ScalingMode::KasShift && rs <= rs_int_bohr) {
                const double wpl = rs_to_wp_ry(rs);
                dw2 = std::max(0.0, wpl * wpl - wp_int * wp_int);
            }
            const double wj = std::max(poles.gap_ry, std::sqrt(poles.omega_ry[j] * poles.omega_ry[j] + dw2));
            return w_max - wj;
        };
        const int nscan = 24;
        double prev = diff_fn(tbl.u_min);
        for (int s = 1; s <= nscan && ns < 12; ++s) {
            const double ua = tbl.u_min + (tbl.u_max - tbl.u_min) * (s - 1) / nscan;
            const double ub = tbl.u_min + (tbl.u_max - tbl.u_min) * s / nscan;
            const double cur = diff_fn(ub);
            if (prev * cur <= 0.0) {
                double lo = ua, hi = ub, fl = prev;
                for (int it = 0; it < 48; ++it) {
                    const double m = 0.5 * (lo + hi);
                    const double fm = diff_fn(m);
                    if (fl * fm <= 0.0) hi = m;
                    else { lo = m; fl = fm; }
                }
                splits[ns++] = 0.5 * (lo + hi);
            }
            prev = cur;
        }
    }
    (void)wp_ref;
    std::sort(splits, splits + ns);

    /* Build up to kMaxPanels sorted unique edges covering [u_min, u_max] */
    std::vector<double> edges;
    edges.push_back(tbl.u_min);
    for (int i = 0; i < ns; ++i) {
        if (splits[i] - edges.back() > 1e-6 && tbl.u_max - splits[i] > 1e-6) {
            edges.push_back(splits[i]);
        }
    }
    edges.push_back(tbl.u_max);

    /* Subdivide wide intervals so each panel covers <= ~1.0 in ln(rs) */
    std::vector<double> final_edges;
    final_edges.push_back(edges[0]);
    for (size_t i = 0; i + 1 < edges.size(); ++i) {
        const double span = edges[i + 1] - edges[i];
        const int max_more = MpseEnergyTable::kMaxPanels - static_cast<int>(final_edges.size());
        int nsub = std::max(1, static_cast<int>(std::ceil(span / 1.0)));
        if (nsub > std::max(1, max_more - static_cast<int>(edges.size() - 2 - i))) {
            nsub = std::max(1, max_more - static_cast<int>(edges.size() - 2 - i));
        }
        for (int k = 1; k <= nsub; ++k) {
            final_edges.push_back(edges[i] + span * k / nsub);
        }
    }
    if (static_cast<int>(final_edges.size()) > MpseEnergyTable::kMaxPanels + 1) {
        final_edges.resize(MpseEnergyTable::kMaxPanels + 1);
        final_edges.back() = tbl.u_max;
    }

    tbl.n_panels = static_cast<int>(final_edges.size()) - 1;
    for (int i = 0; i <= tbl.n_panels; ++i) tbl.u_edges[i] = final_edges[static_cast<size_t>(i)];

    const int deg = MpseEnergyTable::kMaxDeg;
    for (int p = 0; p < tbl.n_panels; ++p) {
        const double u0 = tbl.u_edges[p];
        const double u1 = tbl.u_edges[p + 1];
        /* Use sqrt stretching only at interior cusp boundaries */
        const bool sl = (p > 0) && (std::abs(u0 - u_int) > 1e-4);
        const bool sr = (p + 1 < tbl.n_panels) && (std::abs(u1 - u_int) > 1e-4) && !sl;
        tbl.sqrt_left[p] = sl;
        tbl.sqrt_right[p] = sr;
        tbl.deg_re[p] = deg;
        tbl.deg_im[p] = real_only ? 0 : deg;

        if (!real_only) {
            double vre[MpseEnergyTable::kMaxDeg];
            double vim[MpseEnergyTable::kMaxDeg];
            for (int k = 0; k < deg; ++k) {
                const double xk = std::cos(kPi * (k + 0.5) / deg);
                const double t = 0.5 + 0.5 * xk;
                const double u = panel_u_from_t(t, u0, u1, sl, sr);
                const double rs = std::exp(u);
                const auto pt = eval_mpse_point(poles, cfg, rs, rs_int_bohr, e_above_ef_ry, rel_mode, false);
                vre[k] = pt.re_ry;
                vim[k] = pt.im_mag_ry;
            }
            const double scale = 2.0 / deg;
            for (int j = 0; j < deg; ++j) {
                double sr_acc = 0.0, si_acc = 0.0;
                for (int k = 0; k < deg; ++k) {
                    const double cjk = std::cos(kPi * j * (k + 0.5) / deg);
                    sr_acc += vre[k] * cjk;
                    si_acc += vim[k] * cjk;
                }
                tbl.c_re[p][j] = sr_acc * scale;
                tbl.c_im[p][j] = si_acc * scale;
            }
        } else {
            auto eval_re = [&](double t) -> double {
                const double u = panel_u_from_t(t, u0, u1, sl, sr);
                const double rs = std::exp(u);
                return eval_mpse_point(poles, cfg, rs, rs_int_bohr, e_above_ef_ry, rel_mode, true).re_ry;
            };
            fit_cheb1d(eval_re, 0.0, 1.0, deg, tbl.c_re[p]);
        }
    }
    return tbl;
}

std::vector<MpseEnergyTable> build_mpse_energy_tables(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_int_bohr,
    const double* energies_above_ef_ry,
    size_t n_e,
    double rs_min,
    double rs_max,
    int rel_mode,
    bool real_only) {
    std::vector<MpseEnergyTable> tbls(n_e);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(n_e > 1)
#endif
    for (ptrdiff_t ie = 0; ie < static_cast<ptrdiff_t>(n_e); ++ie) {
        tbls[static_cast<size_t>(ie)] = build_mpse_energy_table(
            poles, cfg, rs_int_bohr, energies_above_ef_ry[ie],
            rs_min, rs_max, rel_mode, real_only);
    }
    return tbls;
}

void eval_mpse_table_fast(
    const MpseEnergyTable& tbl,
    double rs_bohr,
    double* out_re_ry,
    double* out_im_mag_ry) {
    const double rs = std::max(rs_bohr, 1e-6);
    if (rs > tbl.rs_cut) {
        /* Exact linear-in-density dilute scaling (warp-coherent, zero overflow at rs = 1e9) */
        const double ratio_r = tbl.rs_cut / rs;
        const double ratio_n = ratio_r * ratio_r * ratio_r;
        double xk = 1.0, xkm = 0.0, gr = 1.0;
        eval_kinematics(rs_to_ef_ry(rs), tbl.e_above_ef_ry, tbl.rel_mode, xk, xkm, gr);
        if (out_re_ry) *out_re_ry = eval_dirac_hara_ex_ry(rs, xk, xkm) + tbl.dilute_re_corr_scale * ratio_n;
        if (out_im_mag_ry) *out_im_mag_ry = tbl.real_only ? 0.0 : std::max(0.0, tbl.dilute_im_scale * ratio_n);
        return;
    }
    const double u = std::clamp(std::log(rs), tbl.u_min, tbl.u_max);
    int p = tbl.n_panels - 1;
    for (int i = 0; i < tbl.n_panels; ++i) {
        if (u <= tbl.u_edges[i + 1]) {
            p = i;
            break;
        }
    }
    const double t = panel_t_from_u(u, tbl.u_edges[p], tbl.u_edges[p + 1], tbl.sqrt_left[p], tbl.sqrt_right[p]);
    const double x = 2.0 * t - 1.0;
    if (out_re_ry) *out_re_ry = eval_cheb1d(tbl.c_re[p], tbl.deg_re[p], x);
    if (out_im_mag_ry) {
        *out_im_mag_ry = tbl.real_only ? 0.0 : std::max(0.0, eval_cheb1d(tbl.c_im[p], tbl.deg_im[p], x));
    }
}

uint64_t hash_mpse_key(
    const PoleSet& poles,
    const MpseConfig& cfg,
    double rs_int_bohr,
    double rs_min,
    double rs_max,
    int rel_mode,
    bool real_only,
    size_t n_energies,
    const double* energies_ry) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const void* ptr, size_t n) {
        const auto* b = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(b[i]);
            h *= 1099511628211ULL;
        }
    };
    auto mix_d = [&](double v) { mix_bytes(&v, sizeof(double)); };
    auto mix_i = [&](int v) { mix_bytes(&v, sizeof(int)); };
    mix_bytes(&poles.hash, sizeof(uint64_t));
    mix_i(static_cast<int>(cfg.dispersion));
    mix_i(static_cast<int>(cfg.scaling));
    mix_i(static_cast<int>(cfg.eval_mode));
    mix_i(cfg.onshell_dyson ? 1 : 0);
    mix_d(cfg.rs_empty_cutoff_bohr);
    mix_d(cfg.cheb_tol_ry);
    mix_d(rs_int_bohr);
    mix_d(rs_min);
    mix_d(rs_max);
    mix_i(rel_mode);
    mix_i(real_only ? 1 : 0);
    mix_bytes(&n_energies, sizeof(size_t));
    if (energies_ry && n_energies > 0) {
        mix_bytes(energies_ry, n_energies * sizeof(double));
    }
    return h;
}

}  // namespace taris::mpse
