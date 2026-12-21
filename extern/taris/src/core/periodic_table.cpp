#include "taris/atomic.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace taris::atomic {

namespace {

constexpr const char* kSymbols[104] = {
    "X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
    "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca",
    "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr"
};

struct NLSubshell {
    int n;
    int l;
    int occ;
};

constexpr NLSubshell kMadelungOrder[] = {
    {1, 0, 2},  {2, 0, 2},  {2, 1, 6},  {3, 0, 2},  {3, 1, 6},  {4, 0, 2},
    {3, 2, 10}, {4, 1, 6},  {5, 0, 2},  {4, 2, 10}, {5, 1, 6},  {6, 0, 2},
    {4, 3, 14}, {5, 2, 10}, {6, 1, 6},  {7, 0, 2},  {5, 3, 14}, {6, 2, 10},
    {7, 1, 6},
};

struct ExceptionRule {
    int z;
    int s_n, s_l, s_delta;
    int d_n, d_l, d_delta;
};

/* Ground-state Aufbau exceptions across Z = 1..103 */
constexpr ExceptionRule kExceptions[] = {
    {24, 4, 0, -1, 3, 2, +1}, /* Cr: 4s1 3d5 */
    {29, 4, 0, -1, 3, 2, +1}, /* Cu: 4s1 3d10 */
    {41, 5, 0, -1, 4, 2, +1}, /* Nb: 5s1 4d4 */
    {42, 5, 0, -1, 4, 2, +1}, /* Mo: 5s1 4d5 */
    {44, 5, 0, -1, 4, 2, +1}, /* Ru: 5s1 4d7 */
    {45, 5, 0, -1, 4, 2, +1}, /* Rh: 5s1 4d8 */
    {46, 5, 0, -2, 4, 2, +2}, /* Pd: 5s0 4d10 */
    {47, 5, 0, -1, 4, 2, +1}, /* Ag: 5s1 4d10 */
    {57, 4, 3, -1, 5, 2, +1}, /* La: 5d1 4f0 */
    {58, 4, 3, -1, 5, 2, +1}, /* Ce: 4f1 5d1 */
    {64, 4, 3, -1, 5, 2, +1}, /* Gd: 4f7 5d1 */
    {78, 6, 0, -1, 5, 2, +1}, /* Pt: 6s1 5d9 */
    {79, 6, 0, -1, 5, 2, +1}, /* Au: 6s1 5d10 */
    {89, 5, 3, -1, 6, 2, +1}, /* Ac: 6d1 5f0 */
    {90, 5, 3, -2, 6, 2, +2}, /* Th: 6d2 5f0 */
    {91, 5, 3, -1, 6, 2, +1}, /* Pa: 5f2 6d1 */
    {92, 5, 3, -1, 6, 2, +1}, /* U : 5f3 6d1 */
    {93, 5, 3, -1, 6, 2, +1}, /* Np: 5f4 6d1 */
    {96, 5, 3, -1, 6, 2, +1}, /* Cm: 5f7 6d1 */
    {103, 6, 2, 0, 7, 1, 0},  /* Lr already via 5f14 6d1 or 7p1; standard 7s2 5f14 7p1 */
};

int l_from_char(char c) {
    switch (std::tolower(static_cast<unsigned char>(c))) {
        case 's': return 0;
        case 'p': return 1;
        case 'd': return 2;
        case 'f': return 3;
        default: return -1;
    }
}

bool parse_core_hole(const char* label, int* out_n, int* out_l, int* out_kappa) {
    if (!label || !*label) {
        return true;
    }
    std::string s(label);
    if (s.size() < 2 || !std::isdigit(static_cast<unsigned char>(s[0]))) {
        return false;
    }
    int n = s[0] - '0';
    int l = l_from_char(s[1]);
    if (n < 1 || l < 0 || l >= n) {
        return false;
    }
    int kappa = 0; /* 0 = unspecified spin-orbit branch */
    if (s.size() > 2) {
        std::string tail = s.substr(2);
        if (tail == "1/2" && l == 0) kappa = -1;
        else if (tail == "1/2" && l == 1) kappa = 1;
        else if (tail == "3/2" && l == 1) kappa = -2;
        else if (tail == "3/2" && l == 2) kappa = 2;
        else if (tail == "5/2" && l == 2) kappa = -3;
        else if (tail == "5/2" && l == 3) kappa = 3;
        else if (tail == "7/2" && l == 3) kappa = -4;
        else return false;
    }
    *out_n = n;
    *out_l = l;
    *out_kappa = kappa;
    return true;
}

}  // namespace

int symbol_to_z(const char* symbol) {
    if (!symbol || !*symbol) {
        return -1;
    }
    std::string sym(symbol);
    while (!sym.empty() && std::isspace(static_cast<unsigned char>(sym.back()))) sym.pop_back();
    size_t start = 0;
    while (start < sym.size() && std::isspace(static_cast<unsigned char>(sym[start]))) ++start;
    sym = sym.substr(start);
    if (sym.empty()) {
        return -1;
    }
    sym[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(sym[0])));
    for (size_t i = 1; i < sym.size(); ++i) {
        sym[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sym[i])));
    }
    if (sym == "X" || sym == "Vc" || sym == "Vac" || sym == "Empty") {
        return 0;
    }
    for (int z = 1; z <= 103; ++z) {
        if (sym == kSymbols[z]) {
            return z;
        }
    }
    return -1;
}

const char* z_to_symbol(int z) {
    if (z < 0 || z > 103) {
        return "";
    }
    return kSymbols[z];
}

std::vector<OrbitalSpec> build_configuration(
    int z,
    const char* core_hole,
    bool charge_relaxation,
    double ionicity,
    int* out_err,
    double core_hole_fraction) {
    std::vector<OrbitalSpec> out;
    if (z == 0) {
        if (core_hole && *core_hole) {
            if (out_err) *out_err = 2;
            return out;
        }
        if (out_err) *out_err = 0;
        return out;
    }
    if (z < 1 || z > 103) {
        if (out_err) *out_err = 1;
        return out;
    }
    if (!std::isfinite(core_hole_fraction) || core_hole_fraction < -1e-12 || core_hole_fraction > 1.0 + 1e-12) {
        if (out_err) *out_err = 6;
        return out;
    }
    if (!std::isfinite(ionicity)) {
        if (out_err) *out_err = 4;
        return out;
    }
    const double frac = std::clamp(core_hole_fraction, 0.0, 1.0);

    int hole_n = 0, hole_l = -1, hole_kappa = 0;
    if (!parse_core_hole(core_hole, &hole_n, &hole_l, &hole_kappa)) {
        if (out_err) *out_err = 2;
        return out;
    }

    /* Populate non-relativistic shell occupations in Madelung order */
    struct ShellOcc { int n; int l; double occ; };
    std::vector<ShellOcc> shells;
    int rem = z;
    for (const auto& sub : kMadelungOrder) {
        if (rem <= 0) break;
        const int take = std::min(rem, sub.occ);
        shells.push_back({sub.n, sub.l, static_cast<double>(take)});
        rem -= take;
    }

    /* Apply ground-state Aufbau promotion exceptions */
    auto add_occ = [&](int n, int l, double delta) {
        for (auto& s : shells) {
            if (s.n == n && s.l == l) {
                s.occ += delta;
                return;
            }
        }
        if (delta > 0.0) {
            shells.push_back({n, l, delta});
        }
    };
    for (const auto& ex : kExceptions) {
        if (ex.z == z) {
            if (ex.s_delta != 0) add_occ(ex.s_n, ex.s_l, static_cast<double>(ex.s_delta));
            if (ex.d_delta != 0) add_occ(ex.d_n, ex.d_l, static_cast<double>(ex.d_delta));
        }
    }

    /* Remove empty shells from exceptions (e.g., Pd 5s0) */
    shells.erase(
        std::remove_if(shells.begin(), shells.end(), [](const ShellOcc& s) { return s.occ <= 0.0; }),
        shells.end());

    /* Expand into relativistic (n, l, kappa) shells */
    for (const auto& sh : shells) {
        if (sh.l == 0) {
            out.push_back({sh.n, 0, -1, sh.occ});
        } else {
            const int cap_minus = 2 * sh.l;       /* kappa = +l, j = l - 1/2 */
            const int cap_plus = 2 * sh.l + 2;    /* kappa = -l-1, j = l + 1/2 */
            /* Fill j = l - 1/2 first, then j = l + 1/2 */
            const double occ_m = std::min(sh.occ, static_cast<double>(cap_minus));
            const double occ_p = std::max(0.0, sh.occ - occ_m);
            if (occ_m > 0.0) {
                out.push_back({sh.n, sh.l, sh.l, occ_m});
            }
            if (occ_p > 0.0) {
                (void)cap_plus;
                out.push_back({sh.n, sh.l, -(sh.l + 1), occ_p});
            }
        }
    }

    /* Apply optional core hole (remove `frac` electron, e.g., 1.0 full or 0.5 Slater transition) */
    if (hole_l >= 0 && frac > 1e-12) {
        if (hole_kappa != 0) {
            bool found = false;
            for (auto& orb : out) {
                if (orb.n == hole_n && orb.l == hole_l && orb.kappa == hole_kappa && orb.occupation >= frac - 1e-12) {
                    orb.occupation = std::max(0.0, orb.occupation - frac);
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (out_err) *out_err = 3;
                return {};
            }
        } else {
            double total_sub = 0.0;
            for (const auto& orb : out) {
                if (orb.n == hole_n && orb.l == hole_l) total_sub += orb.occupation;
            }
            if (total_sub < frac - 1e-12) {
                if (out_err) *out_err = 3;
                return {};
            }
            for (auto& orb : out) {
                if (orb.n == hole_n && orb.l == hole_l) {
                    orb.occupation = std::max(0.0, orb.occupation - frac * (orb.occupation / total_sub));
                }
            }
        }
        /* Charge relaxation: place `frac` screening electron in the outermost valence orbital */
        if (charge_relaxation) {
            double rem_add = frac;
            for (auto it = out.rbegin(); it != out.rend() && rem_add > 1e-12; ++it) {
                const int cap = 2 * std::abs(it->kappa);
                const double room = std::max(0.0, static_cast<double>(cap) - it->occupation);
                if (room > 1e-12 && (it->n != hole_n || it->l != hole_l)) {
                    const double put = std::min(room, rem_add);
                    it->occupation += put;
                    rem_add -= put;
                }
            }
            if (rem_add > 1e-12) {
                int max_n = 1;
                for (const auto& orb : out) max_n = std::max(max_n, orb.n);
                out.push_back({max_n + 1, 0, -1, rem_add});
            }
        }
    }

    /* Apply ionicity (positive removes electrons from outermost shells, negative adds) */
    if (std::abs(ionicity) > 1e-12) {
        if (ionicity > 0.0) {
            double to_remove = ionicity;
            for (auto it = out.rbegin(); it != out.rend() && to_remove > 1e-12; ++it) {
                const double take = std::min(it->occupation, to_remove);
                it->occupation -= take;
                to_remove -= take;
            }
            if (to_remove > 1e-9) {
                if (out_err) *out_err = 4;
                return {};
            }
        } else {
            double to_add = -ionicity;
            for (auto it = out.rbegin(); it != out.rend() && to_add > 1e-12; ++it) {
                const double cap = static_cast<double>(2 * std::abs(it->kappa));
                const double room = std::max(0.0, cap - it->occupation);
                const double put = std::min(room, to_add);
                it->occupation += put;
                to_add -= put;
            }
            if (to_add > 1e-9) {
                int max_n = 1;
                for (const auto& orb : out) max_n = std::max(max_n, orb.n);
                out.push_back({max_n + 1, 0, -1, to_add});
            }
        }
    }

    out.erase(
        std::remove_if(out.begin(), out.end(), [](const OrbitalSpec& o) { return o.occupation <= 1e-12; }),
        out.end());

    /* Canonical sort by (n, l, -kappa) */
    std::sort(out.begin(), out.end(), [](const OrbitalSpec& a, const OrbitalSpec& b) {
        if (a.n != b.n) return a.n < b.n;
        if (a.l != b.l) return a.l < b.l;
        return a.kappa > b.kappa;
    });

    if (out_err) *out_err = 0;
    return out;
}

double standard_atomic_volume_bohr3(int z, bool carbon_sp2) {
    /* Standard STP solid atomic volume Omega_0(Z) in Bohr^3 (1 A^3 = 6.7483345 Bohr^3).
     * Z = 0 (empty sphere) returns 0.0; Z = 6 defaults to diamond sp^3 (38.26 Bohr^3),
     * or graphite sp^2 (59.35 Bohr^3) when carbon_sp2 == true.
     * For noble gases / light gases, uses condensed-solid / covalent STP reference volume. */
    static constexpr double kAtomicVolBohr3[104] = {
        /* 0: X */ 0.0,
        /* 1-10: H..Ne */
        158.0, 211.0, 146.1, 54.6, 51.3, 38.26, 152.0, 121.0, 117.0, 152.0,
        /* 11-20: Na..Ca */
        266.0, 156.9, 112.1, 135.1, 129.0, 174.0, 200.0, 255.0, 509.0, 293.0,
        /* 21-30: Sc..Zn */
        169.0, 119.3, 93.4, 80.9, 82.6, 79.4, 74.9, 73.7, 79.7, 102.6,
        /* 31-40: Ga..Zr */
        132.2, 152.7, 145.6, 184.4, 224.0, 307.0, 626.0, 378.0, 222.8, 157.0,
        /* 41-50: Nb..Sn */
        121.1, 105.5, 96.7, 91.5, 92.9, 99.3, 115.2, 145.6, 176.6, 182.6,
        /* 51-60: Sb..Nd */
        203.7, 229.0, 287.0, 405.0, 791.0, 429.0, 252.0, 232.0, 233.0, 230.0,
        /* 61-70: Pm..Yb */
        227.0, 223.0, 325.0, 223.0, 216.0, 213.0, 210.0, 206.0, 203.0, 279.0,
        /* 71-80: Lu..Hg */
        199.0, 150.5, 121.5, 106.7, 99.2, 94.6, 95.3, 101.9, 114.5, 158.0,
        /* 81-90: Tl..Th */
        193.0, 204.6, 239.0, 254.0, 270.0, 430.0, 810.0, 460.0, 253.0, 222.0,
        /* 91-103: Pa..Lr */
        170.0, 140.4, 129.0, 134.0, 198.0, 203.0, 189.0, 184.0, 180.0, 175.0,
        171.0, 168.0, 165.0
    };
    if (z <= 0 || z > 103) return 0.0;
    if (z == 6 && carbon_sp2) return 59.35;
    return kAtomicVolBohr3[z];
}

}  // namespace taris::atomic
