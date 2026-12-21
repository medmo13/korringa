#include "taris/mpse.hpp"
#include "taris/atomic.hpp"
#include "taris/muffintin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace taris::mpse {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kEvToRy = 1.0 / 13.605693122994;
constexpr double kTwoOverPi = 2.0 / kPi;

constexpr double kX16[8] = {
    0.98940093499164993, 0.94457502307323258, 0.86563120238783174, 0.75540440835500303,
    0.61787624440264375, 0.45801677765722739, 0.28160355077925891, 0.09501250983763744
};
constexpr double kW16[8] = {
    0.02715245941175409, 0.06225352393864789, 0.09515851168249278, 0.12462897125553387,
    0.14959598881657673, 0.16915651939500254, 0.18260341504492359, 0.18945061045506850
};

inline double drude_lorentz_raw(double w, double wj, double gj) {
    const double w2 = w * w;
    const double d = w2 - wj * wj;
    const double gw = gj * w;
    return kTwoOverPi * (gj * w2) / (d * d + gw * gw);
}

/* Compute exact normalization N_j(Eg) = int_{Eg}^{inf} (2/pi) g*w^2/((w^2-wj^2)^2+g^2*w^2) dw */
double compute_gap_norm(double wj, double gj, double eg) {
    if (gj <= 1e-12 * wj) return 1.0;
    if (eg <= 1e-15) return 1.0;
    const double c = std::max(wj + gj, 1.0);
    const double t0 = std::atan(eg / c);
    const double t1 = 0.5 * kPi - 1e-12;
    double tot = 0.0;
    const int nsub = 8;
    const double dt = (t1 - t0) / nsub;
    for (int s = 0; s < nsub; ++s) {
        const double a = t0 + s * dt;
        const double b = a + dt;
        const double mid = 0.5 * (a + b);
        const double half = 0.5 * (b - a);
        for (int i = 0; i < 8; ++i) {
            for (int sgn : {-1, +1}) {
                const double t = mid + sgn * half * kX16[i];
                const double ct = std::cos(t);
                const double w = c * std::tan(t);
                tot += half * kW16[i] * drude_lorentz_raw(w, wj, gj) * c / (ct * ct);
            }
        }
    }
    return std::max(1e-12, tot);
}

uint64_t compute_pole_hash(const PoleSet& p) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void* ptr, size_t n) {
        const auto* b = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(b[i]);
            h *= 1099511628211ULL;
        }
    };
    const size_t n = p.omega_ry.size();
    mix(&n, sizeof(n));
    mix(&p.omega_p_ref_ry, sizeof(double));
    mix(&p.gap_ry, sizeof(double));
    if (n > 0) {
        mix(p.omega_ry.data(), n * sizeof(double));
        mix(p.gamma_ry.data(), n * sizeof(double));
        mix(p.weight.data(), n * sizeof(double));
    }
    return h;
}

void finalize_diagnostics(PoleSet& p, double raw_f_sum_ratio, double elf_l2_err) {
    const size_t n = p.omega_ry.size();
    p.gap_norm.resize(n, 1.0);
    double kk_ps = 0.0;
    double ln_i = 0.0;
    const double wp2 = p.omega_p_ref_ry * p.omega_p_ref_ry;
    for (size_t j = 0; j < n; ++j) {
        p.gap_norm[j] = compute_gap_norm(p.omega_ry[j], p.gamma_ry[j], p.gap_ry);
        kk_ps += (p.weight[j] * wp2) / (p.omega_ry[j] * p.omega_ry[j]);
        ln_i += p.weight[j] * std::log(p.omega_ry[j]);
    }
    p.diag.n_poles = n;
    p.diag.omega_p_ref_ry = p.omega_p_ref_ry;
    p.diag.rs_ref_bohr = p.rs_ref_bohr;
    p.diag.gap_ry = p.gap_ry;
    p.diag.f_sum_ratio = raw_f_sum_ratio;
    p.diag.kk_ps_sum = kk_ps;
    p.diag.bethe_mean_exc_ry = std::exp(ln_i);
    p.diag.elf_l2_rel_err = elf_l2_err;
    p.hash = compute_pole_hash(p);
}

/* =========================================================================
 * Exact 3D Half-Space-Clipped Convex Polyhedron (Tier-2 Voronoi cell)
 * Zero external dependencies. Computes exact volume of a bounded Voronoi
 * cell of an interior atom clipped by up to 26 neighbor bisector planes.
 * ========================================================================= */
struct Vec3 {
    double x, y, z;
};

inline Vec3 vsub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 vadd(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 vmul(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double vdot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 vcross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct HalfSpace {
    Vec3 n;   /* outward unit normal */
    double d; /* n . p <= d */
};

/* Compute exact volume of intersection of a list of half-spaces using
 * Sutherland-Hodgman face polygon clipping (exact for <= 32 faces). */
bool compute_polyhedron_volume(
    const std::vector<HalfSpace>& planes,
    double& out_volume,
    bool& out_hits_box,
    double box_half) {
    const size_t np = planes.size();
    out_volume = 0.0;
    out_hits_box = false;

    for (size_t fi = 0; fi < np; ++fi) {
        const Vec3 n = planes[fi].n;
        const double d = planes[fi].d;
        /* Build orthonormal tangent frame (u, v) on plane fi */
        const Vec3 ref = (std::abs(n.x) < 0.8) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        Vec3 u = vcross(n, ref);
        const double ul = std::sqrt(vdot(u, u));
        if (ul < 1e-14) continue;
        u = vmul(u, 1.0 / ul);
        const Vec3 v = vcross(n, u);

        const double R = 4.0 * box_half;
        const Vec3 p0 = vmul(n, d);
        std::vector<Vec3> poly = {
            vadd(p0, vadd(vmul(u, -R), vmul(v, -R))),
            vadd(p0, vadd(vmul(u,  R), vmul(v, -R))),
            vadd(p0, vadd(vmul(u,  R), vmul(v,  R))),
            vadd(p0, vadd(vmul(u, -R), vmul(v,  R))),
        };

        /* Clip polygon against every other half-space */
        for (size_t fj = 0; fj < np && !poly.empty(); ++fj) {
            if (fj == fi) continue;
            const Vec3 nj = planes[fj].n;
            const double dj = planes[fj].d;
            std::vector<Vec3> next;
            next.reserve(poly.size() + 1);
            const size_t m = poly.size();
            for (size_t k = 0; k < m; ++k) {
                const Vec3& a = poly[k];
                const Vec3& b = poly[(k + 1) % m];
                const double da = vdot(nj, a) - dj;
                const double db = vdot(nj, b) - dj;
                const bool ina = (da <= 1e-11);
                const bool inb = (db <= 1e-11);
                if (ina && inb) {
                    next.push_back(b);
                } else if (ina && !inb) {
                    const double t = da / (da - db);
                    next.push_back(vadd(a, vmul(vsub(b, a), t)));
                } else if (!ina && inb) {
                    const double t = da / (da - db);
                    next.push_back(vadd(a, vmul(vsub(b, a), t)));
                    next.push_back(b);
                }
            }
            poly.swap(next);
        }

        if (poly.size() < 3) continue;
        /* If face fi itself is one of the 6 outer bounding-box planes and has non-zero area, cell is open! */
        double area2 = 0.0;
        const Vec3& orig = poly[0];
        for (size_t k = 1; k + 1 < poly.size(); ++k) {
            const Vec3 c = vcross(vsub(poly[k], orig), vsub(poly[k + 1], orig));
            area2 += vdot(n, c);
        }
        const double face_area = 0.5 * std::max(0.0, area2);
        if (fi < 6 && face_area > 1e-9) {
            out_hits_box = true;
        }
        /* Divergence theorem contribution: V = (1/3) sum d_i * Area_i (origin inside cell => d_i > 0) */
        out_volume += (d * face_area) / 3.0;
    }
    return (out_volume > 0.0 && std::isfinite(out_volume));
}

bool is_noble_gas(int z) {
    return (z == 2 || z == 10 || z == 18 || z == 36 || z == 54 || z == 86);
}

}  // namespace

int create_pole_set(
    size_t n_poles,
    const double* omega_ry,
    const double* gamma_ry,
    const double* weight,
    double omega_p_ref_ry,
    double gap_ry,
    PoleSet& out_poles) {
    if (n_poles == 0 || n_poles > kMaxPoles || !omega_ry || !weight) return 1;
    if (!std::isfinite(omega_p_ref_ry) || omega_p_ref_ry <= 0.0) return 1;
    if (!std::isfinite(gap_ry) || gap_ry < 0.0) return 1;

    struct RawPole { double w, g, wt; };
    std::vector<RawPole> raw(n_poles);
    double w_sum = 0.0;
    for (size_t j = 0; j < n_poles; ++j) {
        const double w = omega_ry[j];
        const double g = gamma_ry ? gamma_ry[j] : 0.0;
        const double wt = weight[j];
        if (!std::isfinite(w) || w <= 0.0) return 1;
        if (!std::isfinite(g) || g < 0.0) return 1;
        if (!std::isfinite(wt) || wt <= 0.0) return 1;
        raw[j] = {w, g, wt};
        w_sum += wt;
    }
    if (!std::isfinite(w_sum) || w_sum <= 0.0) return 1;

    std::stable_sort(raw.begin(), raw.end(), [](const RawPole& a, const RawPole& b) {
        return a.w < b.w;
    });

    PoleSet p{};
    p.omega_ry.resize(n_poles);
    p.gamma_ry.resize(n_poles);
    p.weight.resize(n_poles);
    for (size_t j = 0; j < n_poles; ++j) {
        p.omega_ry[j] = raw[j].w;
        p.gamma_ry[j] = raw[j].g;
        p.weight[j] = raw[j].wt / w_sum;
    }
    p.omega_p_ref_ry = omega_p_ref_ry;
    p.rs_ref_bohr = wp_ry_to_rs(omega_p_ref_ry);
    p.gap_ry = gap_ry;
    finalize_diagnostics(p, w_sum, 0.0);
    out_poles = std::move(p);
    return 0;
}

int fit_poles_from_elf(
    size_t n_grid,
    const double* omega_ry,
    const double* elf,
    double omega_p_ref_ry,
    double gap_ry,
    size_t n_poles,
    ElfFitMethod method,
    bool broaden_poles,
    double min_gamma_ry,
    bool enforce_fsum,
    PoleSet& out_poles) {
    if (n_grid < 4 || !omega_ry || !elf || n_poles == 0 || n_poles > kMaxPoles) return 1;
    if (!std::isfinite(gap_ry) || gap_ry < 0.0) return 1;
    if (!std::isfinite(min_gamma_ry) || min_gamma_ry < 0.0) return 1;

    std::vector<double> w(n_grid), l(n_grid);
    for (size_t i = 0; i < n_grid; ++i) {
        if (!std::isfinite(omega_ry[i]) || omega_ry[i] <= 0.0) return 1;
        if (i > 0 && omega_ry[i] <= omega_ry[i - 1]) return 1;
        if (!std::isfinite(elf[i]) || elf[i] < -1e-12) return 1;
        w[i] = omega_ry[i];
        l[i] = std::max(0.0, elf[i]);
    }

    /* Compute cumulative inverse-frequency KK (M_-1) and f-sum (M_1) moments.
     * Per Kas et al., PRB 76, 195116 (2007) / FEFF10 MkExc, equal-area pole placement
     * uses M_-1 = (2/pi) int [L(w)/w] dw, with pole position sqrt(M_1,j / M_-1,j)
     * and exact f-sum oscillator weight M_1,j = (2/pi) int_bin w L(w) dw. */
    std::vector<double> cum_mm1(n_grid, 0.0);
    std::vector<double> cum_m1(n_grid, 0.0);
    for (size_t i = 1; i < n_grid; ++i) {
        const double dw = w[i] - w[i - 1];
        const double g0 = kTwoOverPi * l[i - 1] / w[i - 1];
        const double g1 = kTwoOverPi * l[i] / w[i];
        const double f0 = kTwoOverPi * w[i - 1] * l[i - 1];
        const double f1 = kTwoOverPi * w[i] * l[i];
        cum_mm1[i] = cum_mm1[i - 1] + 0.5 * (g0 + g1) * dw;
        cum_m1[i] = cum_m1[i - 1] + 0.5 * (f0 + f1) * dw;
    }
    const double total_mm1_all = cum_mm1.back();
    const double total_m1_all = cum_m1.back();
    if (total_mm1_all <= 1e-24 || total_m1_all <= 1e-24) return 1;

    /* Match Kas MkExc (m_SelfEnergy.f90:154): truncate ultra-high core tails (>1 keV)
     * when >= 99% of the Kramers-Kronig M_-1 area already lies below 1 keV. */
    size_t n_use = n_grid;
    const double w_cut_ry = 1000.0 * kEvToRy;
    if (w.back() > w_cut_ry) {
        size_t i_cut = static_cast<size_t>(
            std::upper_bound(w.begin(), w.end(), w_cut_ry) - w.begin());
        if (i_cut >= 4 && cum_mm1[i_cut - 1] >= 0.99 * total_mm1_all) {
            n_use = i_cut;
        }
    }
    const double total_mm1 = cum_mm1[n_use - 1];
    const double total_m1 = cum_m1[n_use - 1];
    if (total_mm1 <= 1e-24 || total_m1 <= 1e-24) return 1;

    /* Step 1: Kas M_-1 equal-area pole placement with exact interpolated bin integrals */
    const size_t np = std::min(n_poles, n_use);
    std::vector<double> pw(np, 0.0), pg(np, 0.0), wt(np, 0.0), f_raw(np, 0.0);
    const double bin_mm1 = total_mm1 / static_cast<double>(np);

    auto interp_m1_at_mm1 = [&](double target_mm1) -> double {
        if (target_mm1 <= 0.0) return 0.0;
        if (target_mm1 >= total_mm1) return total_m1;
        auto it = std::lower_bound(cum_mm1.begin(), cum_mm1.begin() + static_cast<ptrdiff_t>(n_use), target_mm1);
        const size_t hi = std::min(n_use - 1, static_cast<size_t>(it - cum_mm1.begin()));
        if (hi == 0) return cum_m1[0];
        const size_t lo = hi - 1;
        const double dg = std::max(1e-30, cum_mm1[hi] - cum_mm1[lo]);
        const double t = std::clamp((target_mm1 - cum_mm1[lo]) / dg, 0.0, 1.0);
        return cum_m1[lo] + t * (cum_m1[hi] - cum_m1[lo]);
    };

    double prev_m1 = 0.0;
    double total_f_bins = 0.0;
    for (size_t j = 0; j < np; ++j) {
        const double g_lo = static_cast<double>(j) * bin_mm1;
        const double g_hi = (j + 1 == np) ? total_mm1 : static_cast<double>(j + 1) * bin_mm1;
        const double mm1_j = std::max(1e-30, g_hi - g_lo);
        const double cur_m1 = interp_m1_at_mm1(g_hi);
        const double m1_j = std::max(1e-30, cur_m1 - prev_m1);
        prev_m1 = cur_m1;
        pw[j] = std::max(w[0], std::sqrt(m1_j / mm1_j));
        f_raw[j] = m1_j;
        total_f_bins += m1_j;
    }

    const double wp2_ref = (omega_p_ref_ry > 0.0 && std::isfinite(omega_p_ref_ry) && enforce_fsum)
        ? (omega_p_ref_ry * omega_p_ref_ry)
        : total_f_bins;
    const double wp_ref = std::sqrt(wp2_ref);
    const double raw_f_sum_ratio = total_f_bins / std::max(1e-30, (omega_p_ref_ry > 0.0 ? omega_p_ref_ry * omega_p_ref_ry : total_f_bins));

    for (size_t j = 0; j < np; ++j) {
        wt[j] = (total_f_bins > 0.0) ? (f_raw[j] / total_f_bins) : (1.0 / static_cast<double>(np));
    }

    /* Assign widths from bin spacing (capped to avoid over-broadening high-energy tail poles) */
    if (broaden_poles) {
        for (size_t j = 0; j < np; ++j) {
            double spacing = 0.0;
            if (np == 1) {
                spacing = 0.25 * pw[0];
            } else if (j == 0) {
                spacing = pw[1] - pw[0];
            } else if (j + 1 == np) {
                spacing = pw[np - 1] - pw[np - 2];
            } else {
                spacing = 0.5 * (pw[j + 1] - pw[j - 1]);
            }
            pg[j] = std::max(min_gamma_ry, std::min(0.35 * pw[j], std::max(1e-6 * pw[j], 0.5 * spacing)));
        }
    } else {
        std::fill(pg.begin(), pg.end(), 0.0);
    }

    /* Step 2: Optional projected-gradient NNLS refinement of pole weights for method == NnlsLorentz */
    if (method == ElfFitMethod::NnlsLorentz && broaden_poles && np >= 1) {
        std::vector<double> basis(n_grid * np, 0.0);
        for (size_t j = 0; j < np; ++j) {
            const double gn = compute_gap_norm(pw[j], pg[j], gap_ry);
            for (size_t i = 0; i < n_grid; ++i) {
                /* Drude-Lorentz contribution to L(w) per unit weight */
                basis[i * np + j] = (wp2_ref / std::max(1e-12, w[i])) * drude_lorentz_raw(w[i], pw[j], pg[j]) / gn;
            }
        }
        /* Estimate Lipschitz step size from Frobenius norm^2 */
        double frob2 = 0.0;
        for (double v : basis) frob2 += v * v;
        const double lr = (frob2 > 1e-30) ? (0.5 / frob2) : 0.0;
        std::vector<double> pred(n_grid), grad(np);
        for (int it = 0; it < 200; ++it) {
            std::fill(grad.begin(), grad.end(), 0.0);
            for (size_t i = 0; i < n_grid; ++i) {
                double p_i = 0.0;
                for (size_t j = 0; j < np; ++j) p_i += basis[i * np + j] * wt[j];
                const double r_i = p_i - l[i];
                for (size_t j = 0; j < np; ++j) grad[j] += basis[i * np + j] * r_i;
            }
            for (size_t j = 0; j < np; ++j) {
                wt[j] = std::max(1e-8, wt[j] - lr * grad[j]);
            }
            if (enforce_fsum) {
                double ws = std::accumulate(wt.begin(), wt.end(), 0.0);
                if (ws > 0.0) {
                    for (double& x : wt) x /= ws;
                }
            }
        }
    }

    /* Evaluate L2 relative fit error against input ELF */
    double num2 = 0.0, den2 = 0.0;
    for (size_t i = 0; i < n_grid; ++i) {
        double fit_i = 0.0;
        if (broaden_poles) {
            for (size_t j = 0; j < np; ++j) {
                const double gn = compute_gap_norm(pw[j], pg[j], gap_ry);
                fit_i += (wt[j] * wp2_ref / std::max(1e-12, w[i])) * drude_lorentz_raw(w[i], pw[j], pg[j]) / gn;
            }
        }
        const double diff = fit_i - l[i];
        num2 += diff * diff;
        den2 += l[i] * l[i];
    }
    const double l2_err = (den2 > 1e-30 && broaden_poles) ? std::sqrt(num2 / den2) : 0.0;

    PoleSet p{};
    const int rc = create_pole_set(np, pw.data(), pg.data(), wt.data(), wp_ref, gap_ry, p);
    if (rc != 0) return rc;
    p.diag.f_sum_ratio = raw_f_sum_ratio;
    p.diag.elf_l2_rel_err = l2_err;
    out_poles = std::move(p);
    return 0;
}

double estimate_atomic_volume_bohr3(
    const mt::MuffinTinModel& mt,
    double explicit_atomic_density_bohr3) {
    /* Tier 1: Explicit user override */
    if (explicit_atomic_density_bohr3 > 0.0 && std::isfinite(explicit_atomic_density_bohr3)) {
        return 1.0 / explicit_atomic_density_bohr3;
    }

    /* Collect real atoms (Z > 0) */
    std::vector<size_t> real_idx;
    real_idx.reserve(mt.site_z.size());
    for (size_t i = 0; i < mt.site_z.size(); ++i) {
        if (mt.site_z[i] > 0) real_idx.push_back(i);
    }

    /* Detect carbon sp2 vs sp3 bond length if Z == 6 is present */
    double min_cc_bohr = 1e9;
    for (size_t a = 0; a < real_idx.size(); ++a) {
        const size_t ia = real_idx[a];
        if (mt.site_z[ia] != 6) continue;
        for (size_t b = a + 1; b < real_idx.size(); ++b) {
            const size_t ib = real_idx[b];
            if (mt.site_z[ib] != 6) continue;
            const double dx = mt.site_x_bohr[ib] - mt.site_x_bohr[ia];
            const double dy = mt.site_y_bohr[ib] - mt.site_y_bohr[ia];
            const double dz = mt.site_z_bohr[ib] - mt.site_z_bohr[ia];
            min_cc_bohr = std::min(min_cc_bohr, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
    }
    const bool carbon_sp2 = (min_cc_bohr < 1e8 && min_cc_bohr <= 2.796795);  /* 1.48 A */

    /* Compute Tier-3 stoichiometry-weighted Vegard atomic volume */
    double vol_vegard = 0.0;
    size_t n_veg = 0;
    if (!real_idx.empty()) {
        for (size_t ia : real_idx) {
            const double v0 = atomic::standard_atomic_volume_bohr3(mt.site_z[ia], carbon_sp2);
            if (v0 > 0.0) {
                vol_vegard += v0;
                ++n_veg;
            }
        }
    } else {
        for (const auto& p : mt.prototypes) {
            if (p.z > 0) {
                const double v0 = atomic::standard_atomic_volume_bohr3(p.z, false);
                if (v0 > 0.0) {
                    vol_vegard += v0;
                    ++n_veg;
                }
            }
        }
    }
    if (n_veg > 0) vol_vegard /= static_cast<double>(n_veg);
    else vol_vegard = 79.7;  /* Cu fallback */

    /* Tier 2: Exact interior 3D half-space-clipped Voronoi polyhedron for N_real >= 8 */
    if (real_idx.size() >= 8 && mt.site_x_bohr.size() == mt.site_z.size()) {
        Vec3 centroid{0.0, 0.0, 0.0};
        for (size_t ia : real_idx) {
            centroid.x += mt.site_x_bohr[ia];
            centroid.y += mt.site_y_bohr[ia];
            centroid.z += mt.site_z_bohr[ia];
        }
        centroid = vmul(centroid, 1.0 / static_cast<double>(real_idx.size()));

        /* Pick the deepest interior real atom (closest to cluster centroid) */
        size_t center_i = real_idx[0];
        double best_c2 = 1e300;
        for (size_t ia : real_idx) {
            const Vec3 dr = vsub({mt.site_x_bohr[ia], mt.site_y_bohr[ia], mt.site_z_bohr[ia]}, centroid);
            const double d2 = vdot(dr, dr);
            if (d2 < best_c2) {
                best_c2 = d2;
                center_i = ia;
            }
        }

        const Vec3 rc{mt.site_x_bohr[center_i], mt.site_y_bohr[center_i], mt.site_z_bohr[center_i]};
        struct Nbr { double d; Vec3 dr; };
        std::vector<Nbr> nbrs;
        nbrs.reserve(real_idx.size());
        for (size_t ib : real_idx) {
            if (ib == center_i) continue;
            const Vec3 dr = vsub({mt.site_x_bohr[ib], mt.site_y_bohr[ib], mt.site_z_bohr[ib]}, rc);
            const double d = std::sqrt(vdot(dr, dr));
            if (d > 1e-6) nbrs.push_back({d, dr});
        }
        std::sort(nbrs.begin(), nbrs.end(), [](const Nbr& a, const Nbr& b) { return a.d < b.d; });
        if (!nbrs.empty()) {
            const double d_nn = nbrs[0].d;
            const double r_cut = 2.5 * d_nn;
            const double box_half = 3.5 * d_nn;
            std::vector<HalfSpace> planes;
            planes.reserve(32);
            /* 6 outer bounding-box planes to detect open vacuum faces */
            planes.push_back({{ 1.0,  0.0,  0.0}, box_half});
            planes.push_back({{-1.0,  0.0,  0.0}, box_half});
            planes.push_back({{ 0.0,  1.0,  0.0}, box_half});
            planes.push_back({{ 0.0, -1.0,  0.0}, box_half});
            planes.push_back({{ 0.0,  0.0,  1.0}, box_half});
            planes.push_back({{ 0.0,  0.0, -1.0}, box_half});

            for (size_t k = 0; k < nbrs.size() && k < 26; ++k) {
                if (nbrs[k].d > r_cut) break;
                const Vec3 n = vmul(nbrs[k].dr, 1.0 / nbrs[k].d);
                planes.push_back({n, 0.5 * nbrs[k].d});
            }

            double vol_vor = 0.0;
            bool hits_box = false;
            if (compute_polyhedron_volume(planes, vol_vor, hits_box, box_half) &&
                !hits_box &&
                vol_vor >= 0.4 * vol_vegard &&
                vol_vor <= 2.5 * vol_vegard) {
                return vol_vor;
            }
        }
    }

    /* Tier 3: Compiled 103-element STP solid atomic volume */
    return vol_vegard;
}

int build_auto_poles_from_mt(
    const mt::MuffinTinModel& mt,
    double atomic_density_bohr3,
    double gap_ry,
    size_t n_poles,
    PoleSet& out_poles) {
    if (n_poles == 0 || n_poles > kMaxPoles) return 1;
    const double eg_ry = std::max(0.0, gap_ry);
    const double omega_at = estimate_atomic_volume_bohr3(mt, atomic_density_bohr3);
    if (!std::isfinite(omega_at) || omega_at <= 0.0) return 1;
    const double n_at = 1.0 / omega_at;

    /* Count stoichiometry over real atoms (ignoring Z=0 empty spheres) */
    double z_bar = 0.0;
    double n_real = 0.0;
    bool all_noble = true;
    double min_homo_ry = 1e9;
    std::vector<std::pair<double, double>> core_shells;  /* (binding_ry, eff_occ) */

    std::vector<int> species_counts(mt.species_atoms.size(), 0);
    if (!mt.site_z.empty() && !mt.atom_to_proto.empty()) {
        for (size_t i = 0; i < mt.atom_to_proto.size(); ++i) {
            const int pid = mt.atom_to_proto[i];
            if (pid < 0 || static_cast<size_t>(pid) >= mt.prototypes.size()) continue;
            const auto& proto = mt.prototypes[static_cast<size_t>(pid)];
            if (proto.z <= 0) continue;
            if (proto.species_index >= 0 && static_cast<size_t>(proto.species_index) < species_counts.size()) {
                species_counts[static_cast<size_t>(proto.species_index)] += 1;
            }
            z_bar += static_cast<double>(proto.z);
            n_real += 1.0;
            if (!is_noble_gas(proto.z)) all_noble = false;
        }
    }
    if (n_real <= 0.0) {
        for (const auto& atom : mt.species_atoms) {
            if (atom.z <= 0) continue;
            z_bar += static_cast<double>(atom.z);
            n_real += 1.0;
            if (!is_noble_gas(atom.z)) all_noble = false;
        }
        std::fill(species_counts.begin(), species_counts.end(), 1);
    }
    if (n_real <= 0.0) {
        /* Degenerate pure-empty-sphere fallback: single interstitial HL pole */
        const double wp_int = rs_to_wp_ry(mt.rs_int);
        const double w1 = wp_ry_to_rs(wp_int) > 0.0 ? wp_int : 1.0;
        const double g1 = 0.0;
        const double wt1 = 1.0;
        return create_pole_set(1, &w1, &g1, &wt1, w1, eg_ry, out_poles);
    }

    z_bar /= n_real;
    const double wp_tot_ha = std::sqrt(4.0 * kPi * n_at * z_bar);
    const double wp_tot_ry = 2.0 * wp_tot_ha;

    /* Collect shallow-core / semicore / deep-core SCF shells with binding >= 10 eV */
    const double core_cut_ry = 10.0 * kEvToRy;
    double n_core = 0.0;
    for (size_t s = 0; s < mt.species_atoms.size(); ++s) {
        const auto& atom = mt.species_atoms[s];
        if (atom.z <= 0 || species_counts[s] <= 0) continue;
        const double frac = static_cast<double>(species_counts[s]) / n_real;
        for (const auto& orb : atom.orbitals) {
            const double bind_ry = std::abs(orb.eigenvalue_ry);
            if (orb.occupation <= 1e-6) continue;
            min_homo_ry = std::min(min_homo_ry, bind_ry);
            if (bind_ry >= core_cut_ry) {
                core_shells.emplace_back(bind_ry, frac * orb.occupation);
                n_core += frac * orb.occupation;
            }
        }
    }

    /* Group/limit core shells to fit inside n_poles - 1 slots (leaving 1 slot for valence plasmon) */
    std::sort(core_shells.begin(), core_shells.end());
    std::vector<double> pw, pg, wt;
    const size_t max_core_slots = (n_poles > 1) ? (n_poles - 1) : 0;

    if (max_core_slots > 0 && !core_shells.empty()) {
        /* Merge close shells if count exceeds max_core_slots */
        std::vector<std::pair<double, double>> merged;
        if (core_shells.size() <= max_core_slots) {
            merged = core_shells;
        } else {
            const double per = static_cast<double>(core_shells.size()) / static_cast<double>(max_core_slots);
            for (size_t b = 0; b < max_core_slots; ++b) {
                const size_t i0 = static_cast<size_t>(std::floor(b * per));
                const size_t i1 = (b + 1 == max_core_slots)
                    ? core_shells.size()
                    : std::min(core_shells.size(), static_cast<size_t>(std::floor((b + 1) * per)));
                double o_sum = 0.0, w_acc = 0.0;
                for (size_t k = i0; k < i1; ++k) {
                    o_sum += core_shells[k].second;
                    w_acc += core_shells[k].second * std::log(core_shells[k].first);
                }
                if (o_sum > 0.0) merged.emplace_back(std::exp(w_acc / o_sum), o_sum);
            }
        }

        for (const auto& [bind_ry, occ] : merged) {
            const double w_eff = std::max(1.25 * bind_ry, eg_ry + 0.05);
            const double g_eff = std::max(0.05, 0.28 * w_eff);
            pw.push_back(w_eff);
            pg.push_back(g_eff);
            wt.push_back(occ / z_bar);
        }
    } else {
        n_core = 0.0;
    }

    /* Algebraic passivity bound (guarantees sum_j g_j <= 1 across ALL Z = 1..103):
     *   g_j = wt_j * wp_tot_ry^2 / pw_j^2. */
    double g_core = 0.0;
    for (size_t j = 0; j < pw.size(); ++j) {
        g_core += wt[j] * (wp_tot_ry * wp_tot_ry) / (pw[j] * pw[j]);
    }
    if (g_core >= 0.99) {
        /* Shift any overly low-frequency core shells upward to preserve exact causality */
        const double scale_w = std::sqrt(g_core / 0.85);
        g_core = 0.0;
        for (size_t j = 0; j < pw.size(); ++j) {
            pw[j] *= scale_w;
            pg[j] = std::max(0.05, 0.28 * pw[j]);
            g_core += wt[j] * (wp_tot_ry * wp_tot_ry) / (pw[j] * pw[j]);
        }
    }

    const double n_val = std::max(0.0, z_bar - n_core);
    if (n_val > 1e-6 || pw.empty()) {
        const double wt_val = (pw.empty()) ? 1.0 : std::max(1e-6, n_val / z_bar);
        const double a_val = wt_val * wp_tot_ry * wp_tot_ry;
        const double eg_eff = (eg_ry > 0.0) ? eg_ry : (all_noble ? std::min(1.5, std::max(0.5, min_homo_ry)) : 0.0);
        const double wp_val = 2.0 * std::sqrt(4.0 * kPi * n_at * std::max(n_val, 1.0));
        const double eps_inv_target = (eg_eff > 0.0) ? (1.0 / (1.0 + (wp_val * wp_val) / (eg_eff * eg_eff))) : 0.0;
        const double g_rem = std::max(1e-6, (1.0 - eps_inv_target) - g_core);
        const double w_val_min = std::sqrt(a_val / g_rem);
        const double w_val_base = std::max(wp_val, w_val_min);
        const double w_val = (eg_eff > 0.0) ? std::sqrt(w_val_base * w_val_base + eg_eff * eg_eff) : w_val_base;
        const double g_val = (n_poles == 1) ? 0.0 : std::max(0.05, 0.22 * w_val);
        pw.push_back(w_val);
        pg.push_back(g_val);
        wt.push_back(wt_val);
    }

    /* Final strict algebraic safeguard so sum_j g_j <= 1.0 holds unconditionally */
    double w_sum = std::accumulate(wt.begin(), wt.end(), 0.0);
    double g_tot = 0.0;
    for (size_t j = 0; j < pw.size(); ++j) {
        g_tot += (wt[j] / w_sum) * (wp_tot_ry * wp_tot_ry) / (pw[j] * pw[j]);
    }
    if (g_tot > 1.0) {
        const double sw = std::sqrt(g_tot * (1.0 + 1e-12));
        for (size_t j = 0; j < pw.size(); ++j) {
            pw[j] *= sw;
            if (pg[j] > 0.0) pg[j] *= sw;
        }
    }

    return create_pole_set(pw.size(), pw.data(), pg.data(), wt.data(), wp_tot_ry, eg_ry, out_poles);
}

}  // namespace taris::mpse
