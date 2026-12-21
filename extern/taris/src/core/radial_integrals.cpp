#include "taris/radial_integrals.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <string>
#include <vector>

namespace taris::rad {

namespace {

using cd = std::complex<double>;

int subshell_char_to_l(char ch) {
    switch (std::tolower(static_cast<unsigned char>(ch))) {
        case 's': return 0;
        case 'p': return 1;
        case 'd': return 2;
        case 'f': return 3;
        case 'g': return 4;
        default: return -1;
    }
}

const atomic::OrbitalSolution* find_orbital(
    const atomic::AtomSolution& atom,
    int n0,
    int l0,
    int kappa_want) {
    const atomic::OrbitalSolution* fallback = nullptr;
    for (const auto& orb : atom.orbitals) {
        if (orb.n == n0 && orb.l == l0) {
            if (kappa_want == 0 || orb.kappa == kappa_want) {
                return &orb;
            }
            if (!fallback) fallback = &orb;
        }
    }
    return fallback;
}

/* Single-pass 4th-order Gregory quadrature on uniform x = ln(r/r0) grid over [0, i_mt] */
cd compute_multipole_overlap(
    const atomic::OrbitalSolution* orb,
    const std::vector<cd>& p_cont,
    const std::vector<cd>& q_cont,
    const std::vector<double>& r,
    size_t i_mt,
    double h,
    int lambda_pow,
    bool include_small_q) {
    if (!orb || p_cont.size() < i_mt + 1) return cd(0.0, 0.0);
    const size_t n = i_mt + 1;
    if (n < 2) return cd(0.0, 0.0);
    const bool use_q = include_small_q && !orb->q.empty();
    const size_t q_sz = q_cont.size();
    const double* p_orb = orb->p.data();
    const double* q_orb = use_q ? orb->q.data() : nullptr;
    const cd* p_c = p_cont.data();
    const cd* q_c = q_cont.data();
    const double* rp = r.data();

    auto eval_term = [&](size_t k) -> cd {
        const double rk = rp[k];
        const double rpow = (lambda_pow == 1) ? (rk * rk) : (rk * rk * rk); /* dr = r dx => r^lambda * r */
        cd integrand = p_orb[k] * p_c[k];
        if (q_orb && k < q_sz) {
            integrand += q_orb[k] * q_c[k];
        }
        return integrand * rpow;
    };

    if (n < 8) {
        cd s = 0.5 * (eval_term(0) + eval_term(n - 1));
        for (size_t k = 1; k + 1 < n; ++k) s += eval_term(k);
        return s * h;
    }
    cd sum = (9.0 / 24.0) * (eval_term(0) + eval_term(n - 1))
           + (28.0 / 24.0) * (eval_term(1) + eval_term(n - 2))
           + (23.0 / 24.0) * (eval_term(2) + eval_term(n - 3));
    for (size_t k = 3; k + 3 < n; ++k) {
        sum += eval_term(k);
    }
    return sum * h;
}

/* Statistical spin-averaged overlap when NR/SR is selected on a Dirac atom */
cd compute_spin_avg_multipole(
    const atomic::AtomSolution& atom,
    int n0,
    int l0,
    const std::vector<cd>& p_cont,
    const std::vector<cd>& q_cont,
    const std::vector<double>& r,
    size_t i_mt,
    double h,
    int lambda_pow,
    bool include_small_q) {
    const auto* orb_p = find_orbital(atom, n0, l0, -(l0 + 1));
    if (!orb_p) return cd(0.0, 0.0);
    if (l0 == 0) {
        return compute_multipole_overlap(orb_p, p_cont, q_cont, r, i_mt, h, lambda_pow, include_small_q);
    }
    const auto* orb_m = find_orbital(atom, n0, l0, l0);
    if (!orb_m) {
        return compute_multipole_overlap(orb_p, p_cont, q_cont, r, i_mt, h, lambda_pow, include_small_q);
    }
    /* Align signs of P_core(r) between j+ and j- near the peak before degeneracy weighting */
    const double wp = static_cast<double>(2 * l0 + 2);
    const double wm = static_cast<double>(2 * l0);
    cd val_p = compute_multipole_overlap(orb_p, p_cont, q_cont, r, i_mt, h, lambda_pow, include_small_q);
    cd val_m = compute_multipole_overlap(orb_m, p_cont, q_cont, r, i_mt, h, lambda_pow, include_small_q);

    double dot_pm = 0.0;
    for (size_t k = 0; k <= i_mt; ++k) dot_pm += orb_p->p[k] * orb_m->p[k];
    if (dot_pm < 0.0) val_m = -val_m;
    return (wp * val_p + wm * val_m) / (wp + wm);
}

}  // namespace

int parse_core_hole_spec(const char* label, CoreHoleSpec* out_spec) {
    if (!label || !label[0] || !out_spec) return 1;
    std::string s(label);
    /* Trim whitespace */
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); }), s.end());
    if (s.size() < 2 || !std::isdigit(static_cast<unsigned char>(s[0]))) return 2;

    size_t idx = 0;
    int n = 0;
    while (idx < s.size() && std::isdigit(static_cast<unsigned char>(s[idx]))) {
        n = n * 10 + (s[idx] - '0');
        ++idx;
    }
    if (idx >= s.size()) return 3;
    const int l = subshell_char_to_l(s[idx]);
    if (l < 0 || n <= l) return 4;
    ++idx;

    int kappa_pref = 0;
    if (idx < s.size()) {
        std::string rest = s.substr(idx);
        if (rest == "1/2" && l == 0) kappa_pref = -1;
        else if (rest == "1/2" && l == 1) kappa_pref = 1;
        else if (rest == "3/2" && l == 1) kappa_pref = -2;
        else if (rest == "3/2" && l == 2) kappa_pref = 2;
        else if (rest == "5/2" && l == 2) kappa_pref = -3;
        else if (rest == "5/2" && l == 3) kappa_pref = 3;
        else if (rest == "7/2" && l == 3) kappa_pref = -4;
        else return 5;
    }
    out_spec->n = n;
    out_spec->l = l;
    out_spec->kappa_pref = kappa_pref;
    return 0;
}

RadialIntegralsSolution compute_radial_integrals(
    const mt::MuffinTinModel& mt,
    const cont::TMatrixSolution& tm,
    int absorber_proto_idx,
    const char* core_hole_label,
    SpectroscopyType spec,
    int* out_err) {
    RadialIntegralsSolution sol{};
    sol.spectroscopy = spec;
    sol.rel_mode = tm.options.mode;
    sol.proto_idx = absorber_proto_idx;
    sol.n_energies = tm.n_energies;

    if (absorber_proto_idx < 0 ||
        static_cast<size_t>(absorber_proto_idx) >= mt.prototypes.size() ||
        tm.n_prototypes != static_cast<int>(mt.prototypes.size()) ||
        tm.n_energies <= 0) {
        if (out_err) *out_err = 1;
        return sol;
    }

    if (spec == SpectroscopyType::LEED) {
        sol.level_label = "leed";
        sol.entries.resize(static_cast<size_t>(tm.n_energies));
        for (int ie = 0; ie < tm.n_energies; ++ie) {
            sol.entries[static_cast<size_t>(ie)].energy_idx = ie;
            sol.entries[static_cast<size_t>(ie)].e_kin_ry = tm.energies_ry[static_cast<size_t>(ie)];
            sol.entries[static_cast<size_t>(ie)].k_eff = tm.k_eff_per_energy[static_cast<size_t>(ie)];
        }
        if (out_err) *out_err = 0;
        return sol;
    }

    CoreHoleSpec hole{};
    const char* eff_label = (core_hole_label && core_hole_label[0]) ? core_hole_label : "1s";
    if (parse_core_hole_spec(eff_label, &hole) != 0) {
        if (out_err) *out_err = 2;
        return sol;
    }
    sol.core_hole = hole;
    sol.level_label = eff_label;

    const auto& proto = mt.prototypes[static_cast<size_t>(absorber_proto_idx)];
    const auto& atom = mt.species_atoms[static_cast<size_t>(proto.species_index)];
    const size_t nr = proto.r.size();
    size_t i_mt = 0;
    while (i_mt + 1 < nr && proto.r[i_mt + 1] <= proto.r_mt_bohr) ++i_mt;
    const double h = std::log(proto.r.back() / proto.r.front()) / static_cast<double>(nr - 1);

    const bool include_q = (tm.options.mode != cont::RelativisticMode::NR);
    const int l0 = hole.l;
    const int n0 = hole.n;

    if (!find_orbital(atom, n0, l0, hole.kappa_pref)) {
        if (out_err) *out_err = 3;
        return sol;
    }

    const atomic::OrbitalSolution* orb_plus = find_orbital(atom, n0, l0, -(l0 + 1));
    const atomic::OrbitalSolution* orb_minus = (l0 >= 1) ? find_orbital(atom, n0, l0, l0) : nullptr;

    sol.entries.resize(static_cast<size_t>(tm.n_energies));

    for (int ie = 0; ie < tm.n_energies; ++ie) {
        const auto& sc = tm.table[static_cast<size_t>(ie) * static_cast<size_t>(tm.n_prototypes) +
                                  static_cast<size_t>(absorber_proto_idx)];
        EnergyRadialMatrix em{};
        em.energy_idx = ie;
        em.e_kin_ry = sc.e_kin_ry;
        em.k_eff = sc.k_eff;

        auto eval_channel = [&](int l_target, bool use_so_minus, int lambda_pow, cd* out_t) -> cd {
            if (l_target < 0 || l_target > sc.lmax_used) {
                if (out_t) *out_t = cd(0.0, 0.0);
                return cd(0.0, 0.0);
            }
            const auto& ch = sc.channels[static_cast<size_t>(l_target)];
            const auto& p_c = use_so_minus ? ch.p_minus : ch.p_plus;
            const auto& q_c = use_so_minus ? ch.q_minus : ch.q_plus;
            if (out_t) *out_t = use_so_minus ? ch.t_minus : ch.t;

            if (use_so_minus && l_target == 0) {
                if (out_t) *out_t = cd(0.0, 0.0);
                return cd(0.0, 0.0);
            }

            if (tm.options.mode == cont::RelativisticMode::SO) {
                const atomic::OrbitalSolution* orb_use =
                    use_so_minus ? (orb_minus ? orb_minus : orb_plus) : orb_plus;
                if (hole.kappa_pref != 0) {
                    const atomic::OrbitalSolution* forced = find_orbital(atom, n0, l0, hole.kappa_pref);
                    if (forced) orb_use = forced;
                }
                return compute_multipole_overlap(orb_use, p_c, q_c, proto.r, i_mt, h, lambda_pow, true);
            }
            if (hole.kappa_pref != 0) {
                const auto* forced = find_orbital(atom, n0, l0, hole.kappa_pref);
                return compute_multipole_overlap(forced, p_c, q_c, proto.r, i_mt, h, lambda_pow, include_q);
            }
            return compute_spin_avg_multipole(atom, n0, l0, p_c, q_c, proto.r, i_mt, h, lambda_pow, include_q);
        };

        /* E1: l0 -> l0 - 1, l0 + 1 */
        em.e1_minus = eval_channel(l0 - 1, false, 1, &em.t_e1_minus);
        em.e1_plus  = eval_channel(l0 + 1, false, 1, &em.t_e1_plus);
        /* E2: l0 -> l0 - 2, l0, l0 + 2 */
        em.e2_m2 = eval_channel(l0 - 2, false, 2, &em.t_e2_m2);
        em.e2_0  = eval_channel(l0,     false, 2, &em.t_e2_0);
        em.e2_p2 = eval_channel(l0 + 2, false, 2, &em.t_e2_p2);

        if (tm.options.mode == cont::RelativisticMode::SO) {
            em.e1_minus_so = eval_channel(l0 - 1, true, 1, &em.t_e1_minus_so);
            em.e1_plus_so  = eval_channel(l0 + 1, true, 1, &em.t_e1_plus_so);
            em.e2_m2_so = eval_channel(l0 - 2, true, 2, &em.t_e2_m2_so);
            em.e2_0_so  = eval_channel(l0,     true, 2, &em.t_e2_0_so);
            em.e2_p2_so = eval_channel(l0 + 2, true, 2, &em.t_e2_p2_so);
        } else {
            em.e1_minus_so = em.e1_minus;
            em.e1_plus_so  = em.e1_plus;
            em.e2_m2_so    = em.e2_m2;
            em.e2_0_so     = em.e2_0;
            em.e2_p2_so    = em.e2_p2;
            em.t_e1_minus_so = em.t_e1_minus;
            em.t_e1_plus_so  = em.t_e1_plus;
            em.t_e2_m2_so    = em.t_e2_m2;
            em.t_e2_0_so     = em.t_e2_0;
            em.t_e2_p2_so    = em.t_e2_p2;
        }

        sol.entries[static_cast<size_t>(ie)] = em;
    }

    if (out_err) *out_err = 0;
    return sol;
}

}  // namespace taris::rad
