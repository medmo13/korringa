/**
 * @file potential.cpp
 * @brief Muffin-tin potential construction (Mattheiss atomic superposition & 3D DFT import),
 *        Z=1..92 Dirac-Slater free-atom Kohn-Sham SCF solver, emitter core-hole screening
 *        (Neutral, Z+1 equivalent-core, Slater transition-state), dynamic Hedin-Lundqvist
 *        inner potential V0(E), TPP-2M/Seah-Dench/HL IMFP, batched scalar-relativistic
 *        Numerov radial solver, adaptive per-site l_max truncation, Brouder thermal T-matrix,
 *        and PHAGEN/EDAC reference phase-shift parsers.
 *
 * Physics & Algorithmic Design (Zero CUDA compile-time dependencies):
 *   1. Free-atom Z=1..92 Kohn-Sham + scalar-relativistic Koelling-Harmon (1977) radial solver
 *      with Slater (1930) screening initialization and C^2 smooth Latter (-1/r) tail, producing
 *      exact neutral and core-hole relaxed electron densities rho(r), Coulomb potentials V_coul(r),
 *      Lowdin (1956) cumulative antiderivatives F_rho(r) & F_V(r), and core wavefunctions u_{nl}(r).
 *   2. Core-hole screening (Slater 1972 transition-state q_h=0.5, Z+1 equivalent-core q_h=1.0):
 *      promotes q_h core electrons from (n_c, l_c) to the lowest available valence screening orbital
 *      so emitter sites receive a dedicated type in atom_to_type with contracted u_{n_c l_c}(r)
 *      and screened continuum scattering phase shifts delta_l^emit(E).
 *   3. Mattheiss (1964) superposition via Lowdin radial averaging + Norman (1976) / Touching /
 *      Fixed MT radii with strict non-overlapping sphere enforcement (R_t + R_u <= d_min(t, u)),
 *      or 3D DFT potential/density import (Gaussian .cube / VASP LOCPOT/CHGCAR via DftGridData).
 *   4. Hedin-Lundqvist (1971) single-plasmon-pole self-energy Sigma_HL(E, r_s) evaluated via
 *      root-split Duffy Gauss-Legendre 2D table cache, driving both complex V_xc(r, E) and
 *      energy-dependent inner potential V0(E).
 *   5. Outward scalar-relativistic Numerov integration on log grid with 5-point ghost-step
 *      logarithmic derivative matching at R_MT -> complex delta_l(E) (strictly passive Im >= 0)
 *      and radial dipole elements R_{l_c +- 1}(E) * exp(i * delta_{l_c +- 1}^emit).
 *   6. Brouder (1988) / Pendry thermal T-matrix renormalization:
 *        t_l^th(E, T) = exp(-alpha_T) * sum_{l',l''} (2l'+1)(2l''+1) i_{l'}(alpha_T)
 *                                       * (l l' l''; 0 0 0)^2 * t_{l''}(E, 0)
 *      with alpha_T = (1/3) * k_r^2 * <u^2>_{3D} = k_r^2 * <u_{1D}^2>.
 *
 * References:
 *   - J. Korringa, Physica 13, 392 (1947); W. Kohn & N. Rostoker, Phys. Rev. 94, 1111 (1954)
 *   - J. C. Slater, Phys. Rev. 36, 57 (1930); Adv. Quantum Chem. 6, 1 (1972)
 *   - P.-O. Lowdin, Adv. Phys. 5, 1 (1956); L. F. Mattheiss, Phys. Rev. 133, A1399 (1964)
 *   - D. D. Koelling and B. N. Harmon, J. Phys. C 10, 3107 (1977)
 *   - D. Norman, Mol. Phys. 31, 1191 (1976)
 *   - L. Hedin and B. I. Lundqvist, J. Phys. C 4, 2064 (1971)
 *   - J. P. Perdew and A. Zunger, Phys. Rev. B 23, 5048 (1981)
 *   - S. Tanuma, C. J. Powell, and D. R. Penn, Surf. Interface Anal. 21, 165 (1994) [TPP-2M]
 *   - M. P. Seah and W. A. Dench, Surf. Interface Anal. 1, 2 (1979)
 *   - C. Brouder et al., Phys. Rev. B 37, 2430 (1988)
 */

#include "korringa/potential.hpp"
#include "korringa/cuda_backend.hpp"
#include "korringa/threading_blas.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace korringa {
namespace {

// ============================================================================
// Internal Constants, Timing & Gauss-Legendre Quadratures
// ============================================================================
constexpr int kMaxL = 40;
constexpr int kAtomGridN = 641;
constexpr double kAtomRMinBohr = 1e-5;
constexpr double kAtomRMaxBohr = 60.0;
constexpr double kHalfAlpha2 = 0.5 * ALPHA_FS * ALPHA_FS;

// Precomputed 16-point Gauss-Legendre nodes & weights on [-1, 1]
constexpr int kGL16 = 16;
constexpr double kGL16Nodes[kGL16] = {
    -0.989400934991649932596, -0.944575023073232576078,
    -0.865631202387831743880, -0.755404408355003033895,
    -0.617876244402643748447, -0.458016777657227386342,
    -0.281603550779258913230, -0.095012509837637440185,
     0.095012509837637440185,  0.281603550779258913230,
     0.458016777657227386342,  0.617876244402643748447,
     0.755404408355003033895,  0.865631202387831743880,
     0.944575023073232576078,  0.989400934991649932596
};
constexpr double kGL16Weights[kGL16] = {
    0.027152459411754094852, 0.062253523938647892863,
    0.095158511682492784810, 0.124628971255533872052,
    0.149595988816576732081, 0.169156519395002538189,
    0.182603415044923588867, 0.189450610455068496285,
    0.189450610455068496285, 0.182603415044923588867,
    0.169156519395002538189, 0.149595988816576732081,
    0.124628971255533872052, 0.095158511682492784810,
    0.062253523938647892863, 0.027152459411754094852
};

// Precomputed 8-point Gauss-Legendre nodes & weights on [-1, 1] for spherical DFT averaging
constexpr int kGL8 = 8;
constexpr double kGL8Nodes[kGL8] = {
    -0.960289856497536231684, -0.796666477413626739592,
    -0.525532409916328985818, -0.183434642495649804939,
     0.183434642495649804939,  0.525532409916328985818,
     0.796666477413626739592,  0.960289856497536231684
};
constexpr double kGL8Weights[kGL8] = {
    0.101228536290376259153, 0.222381034453374470544,
    0.313706645877887287338, 0.362683783378361982965,
    0.362683783378361982965, 0.313706645877887287338,
    0.222381034453374470544, 0.101228536290376259153
};

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

inline void update_telemetry(StageTimings* timings, bool used_gpu) {
    if (!timings) return;
    timings->host_rss_mib = std::max(timings->host_rss_mib, peak_host_rss_mib());
    if (used_gpu && cuda_available()) {
        timings->gpu_vram_mib = std::max(timings->gpu_vram_mib, gpu_vram_used_mib());
    }
    if (timings->simd_isa_used.empty()) {
        timings->simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
    }
}

/// Thread-safe cache of squared Wigner 3j(l, l', l''; 0, 0, 0)^2 tables indexed by l_max.
std::shared_ptr<const std::vector<double>> get_cached_w3j_sq(int l_max) {
    static std::mutex mtx;
    static std::unordered_map<int, std::shared_ptr<const std::vector<double>>> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(l_max);
    if (it != cache.end()) return it->second;
    auto tab = std::make_shared<std::vector<double>>();
    math::build_wigner_3j_000_sq_table(l_max, l_max, 2 * l_max, *tab);
    cache.emplace(l_max, tab);
    return tab;
}

// ============================================================================
// Z = 1..92 Element Table & Neutral / Core-Hole Electronic Configurations
// ============================================================================
struct ElementEntry {
    const char* symbol;
    double mass_amu;
    double density_g_cm3;
    double n_valence;
    double debye_temp_K;
    double r_cov_A;
};

constexpr ElementEntry kElements[92] = {
    {"H",   1.0080,  0.0708,  1.0,  110.0, 0.37}, // 1
    {"He",  4.0026,  0.1250,  2.0,   30.0, 0.32}, // 2
    {"Li",  6.9400,  0.5340,  1.0,  344.0, 1.34}, // 3
    {"Be",  9.0122,  1.8500,  2.0, 1440.0, 0.90}, // 4
    {"B",  10.8100,  2.3400,  3.0, 1250.0, 0.82}, // 5
    {"C",  12.0110,  2.2670,  4.0, 2230.0, 0.77}, // 6
    {"N",  14.0070,  1.0260,  5.0,   80.0, 0.71}, // 7
    {"O",  15.9990,  1.4290,  6.0,  500.0, 0.66}, // 8
    {"F",  18.9984,  1.5050,  7.0,  100.0, 0.64}, // 9
    {"Ne", 20.1797,  1.2070,  8.0,   75.0, 0.69}, // 10
    {"Na", 22.9898,  0.9680,  1.0,  158.0, 1.54}, // 11
    {"Mg", 24.3050,  1.7380,  2.0,  400.0, 1.36}, // 12
    {"Al", 26.9815,  2.7000,  3.0,  428.0, 1.21}, // 13
    {"Si", 28.0850,  2.3290,  4.0,  645.0, 1.11}, // 14
    {"P",  30.9738,  1.8230,  5.0,  200.0, 1.06}, // 15
    {"S",  32.0600,  2.0700,  6.0,  200.0, 1.02}, // 16
    {"Cl", 35.4500,  1.5600,  7.0,  115.0, 0.99}, // 17
    {"Ar", 39.9480,  1.6560,  8.0,   92.0, 0.97}, // 18
    {"K",  39.0983,  0.8620,  1.0,   91.0, 1.96}, // 19
    {"Ca", 40.0780,  1.5500,  2.0,  230.0, 1.74}, // 20
    {"Sc", 44.9559,  2.9850,  3.0,  360.0, 1.44}, // 21
    {"Ti", 47.8670,  4.5060,  4.0,  420.0, 1.36}, // 22
    {"V",  50.9415,  6.1100,  5.0,  380.0, 1.25}, // 23
    {"Cr", 51.9961,  7.1900,  6.0,  630.0, 1.27}, // 24
    {"Mn", 54.9380,  7.2100,  7.0,  410.0, 1.39}, // 25
    {"Fe", 55.8450,  7.8740,  8.0,  470.0, 1.25}, // 26
    {"Co", 58.9332,  8.9000,  9.0,  445.0, 1.26}, // 27
    {"Ni", 58.6934,  8.9080, 10.0,  450.0, 1.21}, // 28
    {"Cu", 63.5460,  8.9600, 11.0,  343.0, 1.28}, // 29
    {"Zn", 65.3800,  7.1400, 12.0,  327.0, 1.22}, // 30
    {"Ga", 69.7230,  5.9100,  3.0,  320.0, 1.22}, // 31
    {"Ge", 72.6300,  5.3230,  4.0,  374.0, 1.22}, // 32
    {"As", 74.9216,  5.7270,  5.0,  282.0, 1.19}, // 33
    {"Se", 78.9710,  4.8100,  6.0,   90.0, 1.16}, // 34
    {"Br", 79.9040,  3.1028,  7.0,  110.0, 1.14}, // 35
    {"Kr", 83.7980,  2.4130,  8.0,   72.0, 1.10}, // 36
    {"Rb", 85.4678,  1.5320,  1.0,   56.0, 2.11}, // 37
    {"Sr", 87.6200,  2.6400,  2.0,  147.0, 1.92}, // 38
    {"Y",  88.9058,  4.4720,  3.0,  280.0, 1.62}, // 39
    {"Zr", 91.2240,  6.5200,  4.0,  291.0, 1.48}, // 40
    {"Nb", 92.9064,  8.5700,  5.0,  275.0, 1.37}, // 41
    {"Mo", 95.9500, 10.2800,  6.0,  450.0, 1.45}, // 42
    {"Tc", 98.0000, 11.5000,  7.0,  350.0, 1.56}, // 43
    {"Ru",101.0700, 12.4500,  8.0,  600.0, 1.26}, // 44
    {"Rh",102.9055, 12.4100,  9.0,  480.0, 1.35}, // 45
    {"Pd",106.4200, 12.0230, 10.0,  274.0, 1.31}, // 46
    {"Ag",107.8682, 10.4900, 11.0,  225.0, 1.44}, // 47
    {"Cd",112.4140,  8.6500, 12.0,  209.0, 1.48}, // 48
    {"In",114.8180,  7.3100,  3.0,  108.0, 1.44}, // 49
    {"Sn",118.7100,  7.3100,  4.0,  200.0, 1.41}, // 50
    {"Sb",121.7600,  6.6970,  5.0,  211.0, 1.38}, // 51
    {"Te",127.6000,  6.2400,  6.0,  153.0, 1.35}, // 52
    {"I", 126.9045,  4.9330,  7.0,  106.0, 1.33}, // 53
    {"Xe",131.2930,  2.9420,  8.0,   64.0, 1.30}, // 54
    {"Cs",132.9055,  1.9300,  1.0,   38.0, 2.25}, // 55
    {"Ba",137.3270,  3.5100,  2.0,  110.0, 1.98}, // 56
    {"La",138.9055,  6.1620,  3.0,  142.0, 1.69}, // 57
    {"Ce",140.1160,  6.7700,  4.0,  140.0, 1.65}, // 58
    {"Pr",140.9077,  6.7700,  3.0,  145.0, 1.65}, // 59
    {"Nd",144.2420,  7.0100,  3.0,  150.0, 1.64}, // 60
    {"Pm",145.0000,  7.2600,  3.0,  150.0, 1.63}, // 61
    {"Sm",150.3600,  7.5200,  3.0,  150.0, 1.62}, // 62
    {"Eu",151.9640,  5.2640,  2.0,  120.0, 1.85}, // 63
    {"Gd",157.2500,  7.9000,  3.0,  200.0, 1.61}, // 64
    {"Tb",158.9254,  8.2300,  3.0,  160.0, 1.59}, // 65
    {"Dy",162.5000,  8.5400,  3.0,  210.0, 1.59}, // 66
    {"Ho",164.9303,  8.7900,  3.0,  180.0, 1.58}, // 67
    {"Er",167.2590,  9.0660,  3.0,  190.0, 1.57}, // 68
    {"Tm",168.9342,  9.3200,  3.0,  200.0, 1.56}, // 69
    {"Yb",173.0450,  6.9000,  2.0,  120.0, 1.74}, // 70
    {"Lu",174.9668,  9.8410,  3.0,  210.0, 1.56}, // 71
    {"Hf",178.4900, 13.3100,  4.0,  252.0, 1.44}, // 72
    {"Ta",180.9479, 16.6900,  5.0,  240.0, 1.38}, // 73
    {"W", 183.8400, 19.2500,  6.0,  400.0, 1.37}, // 74
    {"Re",186.2070, 21.0200,  7.0,  430.0, 1.38}, // 75
    {"Os",190.2300, 22.5900,  8.0,  500.0, 1.28}, // 76
    {"Ir",192.2170, 22.5600,  9.0,  420.0, 1.37}, // 77
    {"Pt",195.0840, 21.4500, 10.0,  240.0, 1.38}, // 78
    {"Au",196.9666, 19.3000, 11.0,  165.0, 1.44}, // 79
    {"Hg",200.5920, 13.5340, 12.0,   71.9, 1.49}, // 80
    {"Tl",204.3800, 11.8500,  3.0,   78.5, 1.48}, // 81
    {"Pb",207.2000, 11.3400,  4.0,  105.0, 1.47}, // 82
    {"Bi",208.9804,  9.7800,  5.0,  119.0, 1.46}, // 83
    {"Po",209.0000,  9.1960,  6.0,  100.0, 1.46}, // 84
    {"At",210.0000,  7.0000,  7.0,   90.0, 1.47}, // 85
    {"Rn",222.0000,  4.4000,  8.0,   60.0, 1.45}, // 86
    {"Fr",223.0000,  1.8700,  1.0,   35.0, 2.40}, // 87
    {"Ra",226.0000,  5.5000,  2.0,  100.0, 2.00}, // 88
    {"Ac",227.0000, 10.0700,  3.0,  124.0, 1.86}, // 89
    {"Th",232.0377, 11.7200,  4.0,  163.0, 1.75}, // 90
    {"Pa",231.0359, 15.3700,  5.0,  185.0, 1.69}, // 91
    {"U", 238.0289, 19.1000,  6.0,  207.0, 1.70}  // 92
};

inline const ElementEntry& get_element(int z) {
    if (z < 1 || z > 92) {
        throw std::invalid_argument("Atomic number Z out of supported range 1..92: " + std::to_string(z));
    }
    return kElements[z - 1];
}

struct ShellOcc {
    int n;
    int l;
    double occ;
};

struct SubshellDef {
    int n;
    int l;
};

constexpr SubshellDef kMadelungOrder[19] = {
    {1,0}, {2,0}, {2,1}, {3,0}, {3,1}, {4,0}, {3,2}, {4,1},
    {5,0}, {4,2}, {5,1}, {6,0}, {4,3}, {5,2}, {6,1}, {7,0},
    {5,3}, {6,2}, {7,1}
};

/// Ground-state and core-hole screened electronic configurations (Slater 1972 / Z+1).
/// Removes `hole_frac` (0.0 Neutral, 0.5 SlaterTransition, 1.0 ZPlusOne) from core shell
/// `(hole_n, hole_l)` and promotes `hole_frac` screening charge to the lowest available
/// valence orbital so the core-excited atom remains globally neutral in the solid.
std::vector<ShellOcc> get_atomic_config_screened(int Z, int hole_n, int hole_l, double hole_frac) {
    if (Z < 1 || Z > 92) {
        throw std::invalid_argument("get_atomic_config_screened: Z must be in 1..92");
    }

    double occ[19] = {};
    int rem = Z;
    for (int i = 0; i < 19 && rem > 0; ++i) {
        int cap = 2 * (2 * kMadelungOrder[i].l + 1);
        int take = std::min(rem, cap);
        occ[i] = static_cast<double>(take);
        rem -= take;
    }

    auto shift_occ = [&](int from, int to, int amt) {
        occ[from] -= static_cast<double>(amt);
        occ[to] += static_cast<double>(amt);
    };
    switch (Z) {
        case 24: shift_occ(5, 6, 1); break;  // Cr: 4s1 3d5
        case 29: shift_occ(5, 6, 1); break;  // Cu: 4s1 3d10
        case 41: shift_occ(8, 9, 1); break;  // Nb: 5s1 4d4
        case 42: shift_occ(8, 9, 1); break;  // Mo: 5s1 4d5
        case 44: shift_occ(8, 9, 1); break;  // Ru: 5s1 4d7
        case 45: shift_occ(8, 9, 1); break;  // Rh: 5s1 4d8
        case 46: shift_occ(8, 9, 2); break;  // Pd: 5s0 4d10
        case 47: shift_occ(8, 9, 1); break;  // Ag: 5s1 4d10
        case 57: shift_occ(12, 13, 1); break;// La: 5d1
        case 58: shift_occ(12, 13, 1); break;// Ce: 4f1 5d1
        case 64: shift_occ(12, 13, 1); break;// Gd: 4f7 5d1
        case 78: shift_occ(11, 13, 1); break;// Pt: 6s1 5d9
        case 79: shift_occ(11, 13, 1); break;// Au: 6s1 5d10
        case 89: shift_occ(16, 17, 1); break;// Ac: 6d1
        case 90: shift_occ(16, 17, 2); break;// Th: 6d2
        case 91: shift_occ(16, 17, 1); break;// Pa: 5f2 6d1
        case 92: shift_occ(16, 17, 1); break;// U:  5f3 6d1
        default: break;
    }

    if (hole_frac > 0.0 && hole_n >= 1 && hole_l >= 0) {
        int core_idx = -1;
        int max_occ_idx = 0;
        for (int i = 0; i < 19; ++i) {
            if (kMadelungOrder[i].n == hole_n && kMadelungOrder[i].l == hole_l) {
                core_idx = i;
            }
            if (occ[i] > 0.0) max_occ_idx = i;
        }
        if (core_idx >= 0 && occ[core_idx] > 1e-6) {
            double h = std::min(hole_frac, occ[core_idx]);
            occ[core_idx] -= h;

            // Find screening orbital: prefer highest partially filled valence orbital,
            // otherwise lowest unoccupied subshell above max_occ_idx (or empty 5s in Pd).
            int screen_idx = -1;
            int max_n_val = kMadelungOrder[max_occ_idx].n;
            for (int i = max_occ_idx; i >= 0; --i) {
                if (i == core_idx) continue;
                int cap = 2 * (2 * kMadelungOrder[i].l + 1);
                if (kMadelungOrder[i].n >= max_n_val - 1 && occ[i] > 0.0 && occ[i] + h <= cap + 1e-9) {
                    screen_idx = i;
                    break;
                }
            }
            if (screen_idx < 0) {
                for (int i = 0; i < 19; ++i) {
                    if (i == core_idx) continue;
                    int cap = 2 * (2 * kMadelungOrder[i].l + 1);
                    if ((i > max_occ_idx || (occ[i] == 0.0 && kMadelungOrder[i].n >= max_n_val)) &&
                        occ[i] + h <= cap + 1e-9) {
                        screen_idx = i;
                        break;
                    }
                }
            }
            if (screen_idx >= 0) {
                occ[screen_idx] += h;
            } else {
                occ[core_idx] += h; // Fallback if no screening shell exists
            }
        }
    }

    std::vector<ShellOcc> res;
    for (int i = 0; i < 19; ++i) {
        if (occ[i] > 1e-9) {
            res.push_back({kMadelungOrder[i].n, kMadelungOrder[i].l, occ[i]});
        }
    }
    return res;
}

/// Slater (1930) Phys. Rev. 36, 57 screening rule for effective nuclear charge Z*.
double slater_zeff(int Z, int n, int l, const std::vector<ShellOcc>& cfg) {
    auto group_idx = [](int nn, int ll) -> int {
        if (nn == 1) return 0;
        if (ll <= 1) return 2 * nn - 1;
        return 2 * nn;
    };
    int my_grp = group_idx(n, l);
    double sigma = 0.0;
    for (const auto& sh : cfg) {
        int g = group_idx(sh.n, sh.l);
        double count = sh.occ;
        if (sh.n == n && sh.l == l) count -= 1.0;
        if (count <= 0.0) continue;

        if (g == my_grp) {
            sigma += count * ((n == 1) ? 0.30 : 0.35);
        } else if (g < my_grp) {
            if (l <= 1) {
                if (sh.n == n - 1) sigma += count * 0.85;
                else if (sh.n < n - 1) sigma += count * 1.00;
                else sigma += count * 0.35;
            } else {
                sigma += count * 1.00;
            }
        }
    }
    return std::max(0.5, static_cast<double>(Z) - sigma);
}

// ============================================================================
// Static & Dynamic Hedin-Lundqvist Exchange-Correlation Self-Energy
// ============================================================================

/// Static Hedin-Lundqvist (1971) J. Phys. C 4, 2064 exchange-correlation potential V_xc(rho) in Ha.
inline double hl_static_xc_ha(double rho_bohr) {
    if (rho_bohr <= 1e-24) return 0.0;
    double rs = std::cbrt(3.0 / (FOUR_PI * rho_bohr));
    constexpr double c_x = 0.6108870574913426; // (9*pi/4)^(1/3) / pi in Ha
    double vx = -c_x / rs;
    double x = rs / 21.0;
    double beta = 1.0 + 0.7734 * x * std::log1p(1.0 / x);
    return beta * vx;
}

/// Slater X-alpha exchange potential (Slater 1972) in Ha.
inline double xalpha_xc_ha(double rho_bohr, double alpha_val = 0.7) {
    if (rho_bohr <= 1e-24) return 0.0;
    double rs = std::cbrt(3.0 / (FOUR_PI * rho_bohr));
    constexpr double c_x = 0.6108870574913426;
    return -1.5 * alpha_val * c_x / rs;
}

/// Perdew-Zunger (1981) Phys. Rev. B 23, 5048 LDA exchange-correlation potential in Ha.
inline double pz81_lda_xc_ha(double rho_bohr) {
    if (rho_bohr <= 1e-24) return 0.0;
    double rs = std::cbrt(3.0 / (FOUR_PI * rho_bohr));
    constexpr double c_x = 0.6108870574913426;
    double vx = -c_x / rs;
    double vc = 0.0;
    if (rs >= 1.0) {
        double srt = std::sqrt(rs);
        constexpr double gamma = -0.1423;
        constexpr double b1 = 1.0529;
        constexpr double b2 = 0.3334;
        double denom = 1.0 + b1 * srt + b2 * rs;
        double ec = gamma / denom;
        vc = ec * (1.0 + (7.0 / 6.0) * b1 * srt + (4.0 / 3.0) * b2 * rs) / denom;
    } else {
        constexpr double A = 0.0311;
        constexpr double B = -0.0480;
        constexpr double C = 0.0020;
        constexpr double D = -0.0116;
        double lrs = std::log(rs);
        vc = A * lrs + (B - A / 3.0) + (2.0 / 3.0) * C * rs * lrs + ((2.0 * D - C) / 3.0) * rs;
    }
    return vx + vc;
}

/// Exact single-plasmon-pole correlation self-energy Sigma_c(rs, x) in Hartree,
/// where x = p / k_F >= 1.0, via root splitting and Duffy Gauss-Legendre quadrature.
/// Formulation: B. I. Lundqvist, Phys. Kondens. Mater. 6, 193 (1967);
/// L. Hedin and B. I. Lundqvist, J. Phys. C: Solid State Phys. 4, 2064 (1971).
c64 compute_hl_correlation_exact(double rs, double x) {
    if (x < 1.0) x = 1.0;
    constexpr double alpha_F = 1.9191582926775128; // (9*pi/4)^(1/3)
    double kf = alpha_F / rs;
    double Ef = 0.5 * kf * kf;
    double wp = std::sqrt(3.0 / (rs * rs * rs));
    double gamma = wp / Ef;

    auto w_tilde = [gamma](double u) -> double {
        double u2 = u * u;
        return std::sqrt(gamma * gamma + (4.0 / 3.0) * u2 + u2 * u2);
    };

    double pts_buf[16];
    int n_pts = 0;
    auto push_pt = [&](double v) {
        if (v > 1e-7 && v < 40.0 && n_pts < 14) {
            pts_buf[n_pts++] = v;
        }
    };
    pts_buf[n_pts++] = 0.0;
    if (x > 1.0) {
        push_pt(x - 1.0);
        push_pt(x + 1.0);
        double xm1 = x * x - 1.0;
        if (xm1 > gamma) {
            double disc = (4.0 / 9.0) + xm1 * xm1 - gamma * gamma;
            if (disc > 0.0) {
                double u2_top = std::sqrt(disc) - 2.0 / 3.0;
                if (u2_top > 0.0) push_pt(std::sqrt(u2_top));
            }
        }
        double u_lim = std::min(x - 1.0, 2.0 * x);
        if (u_lim > 1e-6) {
            constexpr int n_scan = 48;
            double du = u_lim / n_scan;
            double prev_u = 0.0;
            double prev_f = -gamma;
            for (int k = 1; k <= n_scan; ++k) {
                double u = k * du;
                double f = 2.0 * x * u - u * u - w_tilde(u);
                if (prev_f * f <= 0.0) {
                    double lo = prev_u, hi = u;
                    double flo = prev_f;
                    for (int it = 0; it < 28; ++it) {
                        double mid = 0.5 * (lo + hi);
                        double fmid = 2.0 * x * mid - mid * mid - w_tilde(mid);
                        if (flo * fmid <= 0.0) {
                            hi = mid;
                        } else {
                            lo = mid;
                            flo = fmid;
                        }
                    }
                    push_pt(0.5 * (lo + hi));
                }
                prev_u = u;
                prev_f = f;
            }
        }
    } else {
        push_pt(2.0);
    }
    push_pt(2.0 * x + 2.0);
    double c_tail = std::max(40.0, 4.0 * x + 6.0);
    pts_buf[n_pts++] = c_tail;

    // In-place stack deduplication avoids 4,000+ small heap allocations during HLTableCache init.
    std::sort(pts_buf, pts_buf + n_pts);
    int n_clean = 1;
    for (int i = 1; i < n_pts; ++i) {
        if (pts_buf[i] - pts_buf[n_clean - 1] > 1e-6) {
            pts_buf[n_clean++] = pts_buf[i];
        }
    }

    auto integrand_re = [&](double u) -> double {
        if (u < 1e-14) u = 1e-14;
        double wu = w_tilde(u);
        double emin = (x - u) * (x - u);
        double emax = (x + u) * (x + u);
        double ep_lo = std::max(1.0, emin);
        double tp = 0.0;
        if (emax > ep_lo) {
            double a = std::abs(x * x - ep_lo - wu);
            double b = std::abs(x * x - emax - wu);
            tp = -std::log(std::max(b, 1e-30) / std::max(a, 1e-30));
        }
        double eh_hi = std::min(1.0, emax);
        double th = 0.0;
        if (eh_hi > emin) {
            double ah = std::abs(x * x - emin + wu);
            double bh = std::abs(x * x - eh_hi + wu);
            th = -std::log(std::max(bh, 1e-30) / std::max(ah, 1e-30));
        }
        return (tp + th) / (u * wu);
    };

    auto integrand_im = [&](double u) -> double {
        if (u < 1e-14) u = 1e-14;
        double wu = w_tilde(u);
        double ep_lo = std::max(1.0, (x - u) * (x - u));
        double emax = (x + u) * (x + u);
        if (emax <= ep_lo) return 0.0;
        double a = x * x - ep_lo - wu;
        double b = x * x - emax - wu;
        return (a > 0.0 && b < 0.0) ? (-PI / (u * wu)) : 0.0;
    };

    double re_sum = 0.0;
    double im_sum = 0.0;
    for (int k = 0; k + 1 < n_clean; ++k) {
        double a0 = pts_buf[k];
        double b0 = pts_buf[k + 1];
        double mid = 0.5 * (a0 + b0);
        double half_l = mid - a0;
        double half_r = b0 - mid;
        for (int g = 0; g < kGL16; ++g) {
            double t = 0.5 * (kGL16Nodes[g] + 1.0);
            double wt = 0.5 * kGL16Weights[g];
            double ul = a0 + half_l * t * t;
            re_sum += wt * (2.0 * half_l * t) * integrand_re(ul);
            double ur = b0 - half_r * t * t;
            re_sum += wt * (2.0 * half_r * t) * integrand_re(ur);
            double u_lin = mid + 0.5 * (b0 - a0) * kGL16Nodes[g];
            im_sum += 0.5 * (b0 - a0) * kGL16Weights[g] * integrand_im(u_lin);
        }
    }
    for (int g = 0; g < kGL16; ++g) {
        double t = 0.5 * (kGL16Nodes[g] + 1.0);
        double wt = 0.5 * kGL16Weights[g];
        double u = c_tail / t;
        re_sum += wt * (c_tail / (t * t)) * integrand_re(u);
    }

    double pref = kf * gamma * gamma / (FOUR_PI * x);
    return c64(pref * re_sum, pref * im_sum);
}

/// Fast 2D lookup table in (ln(rs), x) for dimensionless correlation Sigma_c / E_F.
/// Uses the B. I. Lundqvist (1967) / Hedin & Lundqvist (1971) single-plasmon-pole
/// self-energy, initialized in parallel on first use via nested-safe parallel_for.
struct HLTableCache {
    static constexpr int kNRs = 56;
    static constexpr int kNX  = 72;
    static constexpr double kLnRsMin = -11.512925464970229; // ln(1e-5)
    static constexpr double kLnRsMax =  2.995732273553991; // ln(20.0)
    static constexpr double kXMin    = 1.0;
    static constexpr double kXMax    = 40.0;

    std::vector<c64> data;
    std::vector<double> x_grid;

    static const HLTableCache& instance() {
        static HLTableCache inst;
        return inst;
    }

    c64 eval(double rho_bohr, double p_over_kf) const {
        if (rho_bohr <= 1e-24) return c64(0.0, 0.0);
        constexpr double alpha_F = 1.9191582926775128;
        double rs = std::cbrt(3.0 / (FOUR_PI * rho_bohr));
        double kf = alpha_F / rs;
        double Ef = 0.5 * kf * kf;
        double x = (p_over_kf < 1.0) ? 1.0 : p_over_kf;

        double sig_x = -kf / PI;
        if (x > 1.0 + 1e-8) {
            sig_x = -(kf / PI) * (1.0 + ((1.0 - x * x) / (2.0 * x)) * std::log((x + 1.0) / (x - 1.0)));
        }

        double lrs = std::log(rs);
        double u_rs = (lrs - kLnRsMin) / (kLnRsMax - kLnRsMin) * (kNRs - 1);
        u_rs = std::clamp(u_rs, 0.0, static_cast<double>(kNRs - 1) - 1e-9);
        int ir0 = static_cast<int>(u_rs);
        int ir1 = std::min(ir0 + 1, kNRs - 1);
        double fr = u_rs - ir0;

        if (x >= kXMax) {
            c64 c0 = data[ir0 * kNX + (kNX - 1)];
            c64 c1 = data[ir1 * kNX + (kNX - 1)];
            c64 c_end = c0 * (1.0 - fr) + c1 * fr;
            double ratio = kXMax / x;
            double re_scale = ratio * ratio;
            double im_scale = ratio * (std::log(x) / std::log(kXMax));
            return c64(sig_x + Ef * c_end.real() * re_scale, Ef * c_end.imag() * im_scale);
        }

        double s = std::sqrt((x - kXMin) / (kXMax - kXMin));
        double u_x = s * (kNX - 1);
        u_x = std::clamp(u_x, 0.0, static_cast<double>(kNX - 1) - 1e-9);
        int ix0 = static_cast<int>(u_x);
        int ix1 = std::min(ix0 + 1, kNX - 1);
        double fx = u_x - ix0;

        c64 v00 = data[ir0 * kNX + ix0];
        c64 v01 = data[ir0 * kNX + ix1];
        c64 v10 = data[ir1 * kNX + ix0];
        c64 v11 = data[ir1 * kNX + ix1];
        c64 c_dimless = (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fr) +
                        (v10 * (1.0 - fx) + v11 * fx) * fr;
        return c64(sig_x + Ef * c_dimless.real(), Ef * c_dimless.imag());
    }

private:
    HLTableCache() {
        data.resize(static_cast<size_t>(kNRs) * kNX);
        x_grid.resize(kNX);
        for (int ix = 0; ix < kNX; ++ix) {
            double s = static_cast<double>(ix) / (kNX - 1);
            x_grid[ix] = kXMin + (kXMax - kXMin) * s * s;
        }
        parallel_for(0, kNRs * kNX, [&](int idx) {
            int ir = idx / kNX;
            int ix = idx % kNX;
            double lrs = kLnRsMin + (kLnRsMax - kLnRsMin) * (static_cast<double>(ir) / (kNRs - 1));
            double rs = std::exp(lrs);
            double kf = 1.9191582926775128 / rs;
            double Ef = 0.5 * kf * kf;
            c64 sc = compute_hl_correlation_exact(rs, x_grid[ix]);
            data[idx] = sc / Ef;
        }, 4);
    }
};

// ============================================================================
// Free-Atom Radial Kohn-Sham / Scalar-Relativistic SCF Solver (Z = 1..92)
// ============================================================================
struct FreeAtomSolution {
    int z_atomic = 1;
    bool scalar_rel = true;
    int hole_n = 0;
    int hole_l = 0;
    double hole_frac = 0.0;
    double dx = 0.0;
    std::vector<double> r_bohr;
    std::vector<double> rho_bohr;
    std::vector<double> v_coul_ha;
    std::vector<double> v_eff_ha;
    std::vector<double> lowdin_F_rho; // int_0^r s rho(s) ds (a0^-1)
    std::vector<double> lowdin_F_V;   // int_0^r s v_coul(s) ds (Ha * a0^2)

    struct Orbital {
        int n;
        int l;
        double occ;
        double energy_ha;
        std::vector<double> u_bohr;
    };
    std::vector<Orbital> orbitals;
};

/// 5-point 4th-order central derivatives on uniform log coordinate x.
inline void deriv5_uniform(const std::vector<double>& f, double dx,
                           std::vector<double>& fp, std::vector<double>& fpp) {
    int n = static_cast<int>(f.size());
    fp.assign(n, 0.0);
    fpp.assign(n, 0.0);
    if (n < 5) return;
    double inv12dx = 1.0 / (12.0 * dx);
    double inv12dx2 = 1.0 / (12.0 * dx * dx);
    for (int i = 2; i < n - 2; ++i) {
        fp[i] = (-f[i + 2] + 8.0 * f[i + 1] - 8.0 * f[i - 1] + f[i - 2]) * inv12dx;
        fpp[i] = (-f[i + 2] + 16.0 * f[i + 1] - 30.0 * f[i] + 16.0 * f[i - 1] - f[i - 2]) * inv12dx2;
    }
    fp[0] = (-25.0 * f[0] + 48.0 * f[1] - 36.0 * f[2] + 16.0 * f[3] - 3.0 * f[4]) * inv12dx;
    fp[1] = (-3.0 * f[0] - 10.0 * f[1] + 18.0 * f[2] - 6.0 * f[3] + f[4]) * inv12dx;
    fp[n - 2] = (-f[n - 5] + 6.0 * f[n - 4] - 18.0 * f[n - 3] + 10.0 * f[n - 2] + 3.0 * f[n - 1]) * inv12dx;
    fp[n - 1] = (3.0 * f[n - 5] - 16.0 * f[n - 4] + 36.0 * f[n - 3] - 48.0 * f[n - 2] + 25.0 * f[n - 1]) * inv12dx;

    fpp[0] = (35.0 * f[0] - 104.0 * f[1] + 114.0 * f[2] - 56.0 * f[3] + 11.0 * f[4]) * inv12dx2;
    fpp[1] = (11.0 * f[0] - 20.0 * f[1] + 6.0 * f[2] + 4.0 * f[3] - 1.0 * f[4]) * inv12dx2;
    fpp[n - 2] = (-1.0 * f[n - 5] + 4.0 * f[n - 4] + 6.0 * f[n - 3] - 20.0 * f[n - 2] + 11.0 * f[n - 1]) * inv12dx2;
    fpp[n - 1] = (11.0 * f[n - 5] - 56.0 * f[n - 4] + 114.0 * f[n - 3] - 104.0 * f[n - 2] + 35.0 * f[n - 1]) * inv12dx2;
}

/// Cooley-Numerov shooting eigenstate solver on logarithmic grid (Koelling & Harmon 1977).
bool solve_bound_orbital(int Z, int n_qn, int l_qn, bool scalar_rel,
                         const std::vector<double>& r, double dx,
                         const std::vector<double>& V,
                         const std::vector<double>& U_x,
                         const std::vector<double>& U_xx,
                         double& eps_ha, std::vector<double>& u_out) {
    const int N = static_cast<int>(r.size());
    const int target_nodes = n_qn - l_qn - 1;
    if (target_nodes < 0) return false;

    double lp_half_sq = (l_qn + 0.5) * (l_qn + 0.5);
    double h2 = dx * dx / 12.0;
    double dx2 = dx * dx;

    double e_lo = -0.80 * static_cast<double>(Z * Z) / static_cast<double>(n_qn * n_qn) - 2.5;
    double e_hi = -1e-6;
    if (!(eps_ha > e_lo && eps_ha < e_hi)) {
        eps_ha = 0.5 * (e_lo + e_hi);
    }

    std::vector<double> g(N), M_arr(N), y_out(N), y_in(N);

    auto setup_g = [&](double E) {
        for (int i = 0; i < N; ++i) {
            if (scalar_rel) {
                double m_val = std::max(0.05, 1.0 + kHalfAlpha2 * (E - V[i]));
                M_arr[i] = m_val;
                double U_val = r[i] * V[i];
                double mx = -kHalfAlpha2 * (U_x[i] - U_val) / r[i];
                double mxx = -kHalfAlpha2 * (U_xx[i] - 2.0 * U_x[i] + U_val) / r[i];
                double ratio = mx / m_val;
                double rel_corr = -0.5 * (mx + mxx) / m_val + 0.75 * ratio * ratio;
                g[i] = lp_half_sq + 2.0 * r[i] * r[i] * m_val * (V[i] - E) + rel_corr;
            } else {
                M_arr[i] = 1.0;
                g[i] = lp_half_sq + 2.0 * r[i] * r[i] * (V[i] - E);
            }
        }
    };

    double az = ALPHA_FS * static_cast<double>(Z);
    double gamma_cusp = scalar_rel
                            ? std::sqrt(std::max(0.05, static_cast<double>(l_qn * (l_qn + 1) + 1) - az * az))
                            : (static_cast<double>(l_qn) + 0.5);

    double best_eps = eps_ha;
    int best_nodes_err = 999999;

    for (int iter = 0; iter < 80; ++iter) {
        setup_g(eps_ha);

        int i_turn = -1;
        for (int i = N - 10; i >= 4; --i) {
            if (g[i] < 0.0) {
                i_turn = i;
                break;
            }
        }
        if (i_turn < 4) {
            e_lo = eps_ha;
            eps_ha = 0.5 * (e_lo + e_hi);
            continue;
        }

        int i_start = 0;
        for (int i = 0; i < i_turn - 6; ++i) {
            if (std::pow(r[i] / r[i_turn], gamma_cusp) < 1e-22) {
                i_start = i;
            } else {
                break;
            }
        }
        std::fill(y_out.begin(), y_out.end(), 0.0);
        y_out[i_start] = 1.0;
        double slope0 = (g[i_start] > 0.0 && g[i_start + 1] > 0.0)
                            ? std::sqrt(0.5 * (g[i_start] + g[i_start + 1]))
                            : gamma_cusp;
        y_out[i_start + 1] = std::exp(slope0 * dx);

        double w_prev = (1.0 - h2 * g[i_start]) * y_out[i_start];
        double w_curr = (1.0 - h2 * g[i_start + 1]) * y_out[i_start + 1];
        int nodes = 0;
        for (int i = i_start + 1; i < i_turn; ++i) {
            double w_next = 2.0 * w_curr - w_prev + dx2 * g[i] * y_out[i];
            double y_next = w_next / (1.0 - h2 * g[i + 1]);
            y_out[i + 1] = y_next;
            if ((y_next > 0.0 && y_out[i] <= 0.0) || (y_next < 0.0 && y_out[i] >= 0.0)) {
                ++nodes;
            }
            w_prev = w_curr;
            w_curr = w_next;
            if (std::abs(y_next) > 1e50) {
                for (int k = i_start; k <= i + 1; ++k) y_out[k] *= 1e-50;
                w_prev *= 1e-50;
                w_curr *= 1e-50;
            }
        }

        int node_diff = std::abs(nodes - target_nodes);
        if (node_diff < best_nodes_err) {
            best_nodes_err = node_diff;
            best_eps = eps_ha;
        }

        if (nodes > target_nodes) {
            e_hi = eps_ha;
            eps_ha = 0.5 * (e_lo + e_hi);
            continue;
        }
        if (nodes < target_nodes) {
            e_lo = eps_ha;
            eps_ha = 0.5 * (e_lo + e_hi);
            continue;
        }

        double kappa = std::sqrt(std::max(1e-10, -2.0 * eps_ha));
        int i_end = N - 1;
        while (i_end > i_turn + 12 && kappa * r[i_end - 1] > 45.0) {
            --i_end;
        }
        std::fill(y_in.begin(), y_in.end(), 0.0);
        y_in[i_end] = 1.0;
        double d_end = std::sqrt(std::max(0.0, 0.5 * (g[i_end] + g[i_end - 1])));
        y_in[i_end - 1] = std::exp(d_end * dx);
        double wi_prev = (1.0 - h2 * g[i_end]) * y_in[i_end];
        double wi_curr = (1.0 - h2 * g[i_end - 1]) * y_in[i_end - 1];
        for (int i = i_end - 1; i > i_turn; --i) {
            double wi_next = 2.0 * wi_curr - wi_prev + dx2 * g[i] * y_in[i];
            double yi_next = wi_next / (1.0 - h2 * g[i - 1]);
            y_in[i - 1] = yi_next;
            wi_prev = wi_curr;
            wi_curr = wi_next;
            if (std::abs(yi_next) > 1e50) {
                for (int k = i - 1; k <= i_end; ++k) y_in[k] *= 1e-50;
                wi_prev *= 1e-50;
                wi_curr *= 1e-50;
            }
        }

        if (std::abs(y_in[i_turn]) < 1e-300 || std::abs(y_out[i_turn]) < 1e-300) {
            eps_ha = 0.5 * (e_lo + e_hi);
            continue;
        }
        double scale = y_out[i_turn] / y_in[i_turn];
        for (int i = i_turn; i <= i_end; ++i) {
            y_in[i] *= scale;
        }

        u_out.assign(N, 0.0);
        double norm_sq = 0.0;
        for (int i = i_start; i <= i_end; ++i) {
            double yi = (i <= i_turn) ? y_out[i] : y_in[i];
            double u2 = r[i] * r[i] * M_arr[i] * yi * yi;
            double wt = (i == i_start || i == i_end) ? 0.5 : 1.0;
            norm_sq += wt * u2 * dx;
        }

        double Y_m1 = (1.0 - h2 * g[i_turn - 1]) * y_out[i_turn - 1];
        double Y_0  = (1.0 - h2 * g[i_turn])     * y_out[i_turn];
        double Y_p1 = (1.0 - h2 * g[i_turn + 1]) * y_in[i_turn + 1];
        double ym = y_out[i_turn];
        double disc = Y_p1 - 2.0 * Y_0 + Y_m1 - dx2 * g[i_turn] * ym;
        double dE = -ym * disc / (2.0 * dx * std::max(norm_sq, 1e-300));

        if (dE > 0.0) e_lo = std::max(e_lo, eps_ha);
        else if (dE < 0.0) e_hi = std::min(e_hi, eps_ha);

        if (std::abs(dE) < 1e-10 * std::max(1.0, std::abs(eps_ha)) ||
            (e_hi - e_lo) < 1e-11 * std::max(1.0, std::abs(eps_ha))) {
            double inv_norm = 1.0 / std::sqrt(std::max(norm_sq, 1e-300));
            for (int i = i_start; i <= i_end; ++i) {
                double yi = (i <= i_turn) ? y_out[i] : y_in[i];
                u_out[i] = std::sqrt(r[i] * M_arr[i]) * yi * inv_norm;
            }
            int first_nz = i_start;
            while (first_nz < i_end && std::abs(u_out[first_nz]) < 1e-20) ++first_nz;
            if (u_out[first_nz] < 0.0) {
                for (double& v : u_out) v = -v;
            }
            return true;
        }

        double eps_next = eps_ha + dE;
        if (eps_next <= e_lo || eps_next >= e_hi || std::abs(dE) > 0.25 * std::abs(eps_ha)) {
            eps_next = 0.5 * (e_lo + e_hi);
        }
        eps_ha = eps_next;
    }

    setup_g(best_eps);
    eps_ha = best_eps;
    if (u_out.size() != static_cast<size_t>(N)) u_out.assign(N, 0.0);
    return true;
}

void compute_hartree_potential(const std::vector<double>& r, double dx,
                               const std::vector<double>& rho,
                               std::vector<double>& V_H) {
    const int N = static_cast<int>(r.size());
    V_H.assign(N, 0.0);
    std::vector<double> Q(N, 0.0);
    Q[0] = (FOUR_PI / 3.0) * r[0] * r[0] * r[0] * rho[0];
    for (int i = 1; i < N; ++i) {
        double f0 = FOUR_PI * r[i - 1] * r[i - 1] * r[i - 1] * rho[i - 1];
        double f1 = FOUR_PI * r[i] * r[i] * r[i] * rho[i];
        Q[i] = Q[i - 1] + 0.5 * (f0 + f1) * dx;
    }
    double W = 0.0;
    V_H[N - 1] = Q[N - 1] / r[N - 1];
    for (int i = N - 2; i >= 0; --i) {
        double g0 = FOUR_PI * r[i] * r[i] * rho[i];
        double g1 = FOUR_PI * r[i + 1] * r[i + 1] * rho[i + 1];
        W += 0.5 * (g0 + g1) * dx;
        V_H[i] = Q[i] / r[i] + W;
    }
}

FreeAtomSolution solve_free_atom_scf(int Z, bool scalar_rel,
                                     int hole_n = 0, int hole_l = 0, double hole_frac = 0.0) {
    FreeAtomSolution sol;
    sol.z_atomic = Z;
    sol.scalar_rel = scalar_rel;
    sol.hole_n = hole_n;
    sol.hole_l = hole_l;
    sol.hole_frac = hole_frac;
    sol.r_bohr.resize(kAtomGridN);
    sol.dx = std::log(kAtomRMaxBohr / kAtomRMinBohr) / (kAtomGridN - 1);
    for (int i = 0; i < kAtomGridN; ++i) {
        sol.r_bohr[i] = kAtomRMinBohr * std::exp(i * sol.dx);
    }

    auto cfg = get_atomic_config_screened(Z, hole_n, hole_l, hole_frac);
    sol.orbitals.resize(cfg.size());

    sol.rho_bohr.assign(kAtomGridN, 0.0);
    for (size_t s = 0; s < cfg.size(); ++s) {
        sol.orbitals[s].n = cfg[s].n;
        sol.orbitals[s].l = cfg[s].l;
        sol.orbitals[s].occ = cfg[s].occ;
        double zeff = slater_zeff(Z, cfg[s].n, cfg[s].l, cfg);
        sol.orbitals[s].energy_ha = -0.5 * (zeff * zeff) / (cfg[s].n * cfg[s].n);
        sol.orbitals[s].u_bohr.assign(kAtomGridN, 0.0);

        double alpha_sl = zeff / cfg[s].n;
        double norm_sq = 0.0;
        for (int i = 0; i < kAtomGridN; ++i) {
            double r = sol.r_bohr[i];
            double val = std::pow(r, cfg[s].n) * std::exp(-alpha_sl * r);
            sol.orbitals[s].u_bohr[i] = val;
            double wt = (i == 0 || i == kAtomGridN - 1) ? 0.5 : 1.0;
            norm_sq += wt * val * val * r * sol.dx;
        }
        double inv = 1.0 / std::sqrt(std::max(norm_sq, 1e-300));
        for (int i = 0; i < kAtomGridN; ++i) {
            double u = sol.orbitals[s].u_bohr[i] * inv;
            sol.orbitals[s].u_bohr[i] = u;
            sol.rho_bohr[i] += cfg[s].occ * u * u / (FOUR_PI * sol.r_bohr[i] * sol.r_bohr[i]);
        }
    }

    std::vector<double> V_H(kAtomGridN), V_eff(kAtomGridN), U_grid(kAtomGridN), U_x, U_xx;
    std::vector<double> rho_new(kAtomGridN);

    double mix = 0.35;
    double prev_res = 1e30;
    for (int scf = 0; scf < 90; ++scf) {
        compute_hartree_potential(sol.r_bohr, sol.dx, sol.rho_bohr, V_H);
        for (int i = 0; i < kAtomGridN; ++i) {
            double r = sol.r_bohr[i];
            double v_raw = -static_cast<double>(Z) / r + V_H[i] + hl_static_xc_ha(sol.rho_bohr[i]);
            double v_lat = -1.0 / r;
            constexpr double eps_s = 1e-4;
            double diff = v_raw - v_lat;
            double v_sm = 0.5 * (v_raw + v_lat - std::sqrt(diff * diff + eps_s * eps_s));
            V_eff[i] = v_sm;
            U_grid[i] = r * v_sm;
        }
        deriv5_uniform(U_grid, sol.dx, U_x, U_xx);

        std::fill(rho_new.begin(), rho_new.end(), 0.0);
        for (size_t s = 0; s < sol.orbitals.size(); ++s) {
            auto& orb = sol.orbitals[s];
            solve_bound_orbital(Z, orb.n, orb.l, scalar_rel, sol.r_bohr, sol.dx,
                                V_eff, U_x, U_xx, orb.energy_ha, orb.u_bohr);
            for (int i = 0; i < kAtomGridN; ++i) {
                double r = sol.r_bohr[i];
                rho_new[i] += orb.occ * orb.u_bohr[i] * orb.u_bohr[i] / (FOUR_PI * r * r);
            }
        }

        double q_tot = 0.0;
        for (int i = 0; i < kAtomGridN; ++i) {
            double wt = (i == 0 || i == kAtomGridN - 1) ? 0.5 : 1.0;
            q_tot += wt * FOUR_PI * sol.r_bohr[i] * sol.r_bohr[i] * sol.r_bohr[i] * rho_new[i] * sol.dx;
        }
        if (q_tot > 0.0) {
            double q_scale = static_cast<double>(Z) / q_tot;
            for (double& val : rho_new) val *= q_scale;
        }

        double max_diff = 0.0;
        for (int i = 0; i < kAtomGridN; ++i) {
            double d = sol.r_bohr[i] * sol.r_bohr[i] * std::abs(rho_new[i] - sol.rho_bohr[i]);
            if (d > max_diff) max_diff = d;
        }
        if (max_diff > prev_res * 1.05 && mix > 0.12) {
            mix *= 0.7;
        } else if (max_diff < prev_res * 0.7 && mix < 0.45) {
            mix = std::min(0.45, mix * 1.1);
        }
        prev_res = max_diff;

        for (int i = 0; i < kAtomGridN; ++i) {
            sol.rho_bohr[i] = (1.0 - mix) * sol.rho_bohr[i] + mix * rho_new[i];
        }
        if (max_diff < 1e-7 && scf >= 8) break;
    }

    compute_hartree_potential(sol.r_bohr, sol.dx, sol.rho_bohr, V_H);
    sol.v_coul_ha.resize(kAtomGridN);
    sol.v_eff_ha.resize(kAtomGridN);
    for (int i = 0; i < kAtomGridN; ++i) {
        double r = sol.r_bohr[i];
        sol.v_coul_ha[i] = -static_cast<double>(Z) / r + V_H[i];
        double v_raw = sol.v_coul_ha[i] + hl_static_xc_ha(sol.rho_bohr[i]);
        double v_lat = -1.0 / r;
        constexpr double eps_s = 1e-4;
        double diff = v_raw - v_lat;
        sol.v_eff_ha[i] = 0.5 * (v_raw + v_lat - std::sqrt(diff * diff + eps_s * eps_s));
    }

    sol.lowdin_F_rho.assign(kAtomGridN, 0.0);
    sol.lowdin_F_V.assign(kAtomGridN, 0.0);
    sol.lowdin_F_rho[0] = 0.5 * sol.r_bohr[0] * sol.r_bohr[0] * sol.rho_bohr[0];
    sol.lowdin_F_V[0] = -static_cast<double>(Z) * sol.r_bohr[0];
    for (int i = 1; i < kAtomGridN; ++i) {
        double r0 = sol.r_bohr[i - 1], r1 = sol.r_bohr[i];
        double fr0 = r0 * r0 * sol.rho_bohr[i - 1];
        double fr1 = r1 * r1 * sol.rho_bohr[i];
        sol.lowdin_F_rho[i] = sol.lowdin_F_rho[i - 1] + 0.5 * (fr0 + fr1) * sol.dx;

        double fv0 = r0 * r0 * sol.v_coul_ha[i - 1];
        double fv1 = r1 * r1 * sol.v_coul_ha[i];
        sol.lowdin_F_V[i] = sol.lowdin_F_V[i - 1] + 0.5 * (fv0 + fv1) * sol.dx;
    }

    return sol;
}

const FreeAtomSolution& get_cached_free_atom(int Z, bool scalar_rel,
                                             EmitterScreening screening = EmitterScreening::Neutral,
                                             int hole_n = 0, int hole_l = 0) {
    int hole_steps = 0;
    double hole_frac = 0.0;
    if (screening == EmitterScreening::SlaterTransition) {
        hole_steps = 1;
        hole_frac = 0.5;
    } else if (screening == EmitterScreening::ZPlusOne) {
        hole_steps = 2;
        hole_frac = 1.0;
    } else {
        hole_n = 0;
        hole_l = 0;
    }
    uint64_t key = (static_cast<uint64_t>(Z) << 24) |
                   (static_cast<uint64_t>(scalar_rel ? 1 : 0) << 20) |
                   (static_cast<uint64_t>(hole_steps) << 16) |
                   (static_cast<uint64_t>(hole_n & 0xff) << 8) |
                   static_cast<uint64_t>(hole_l & 0xff);

    static std::mutex mtx;
    static std::unordered_map<uint64_t, FreeAtomSolution> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    auto inserted = cache.emplace(
        key, solve_free_atom_scf(Z, scalar_rel, hole_n, hole_l, hole_frac));
    return inserted.first->second;
}

inline double eval_log_grid(const std::vector<double>& r_grid, double dx,
                            const std::vector<double>& vals, double r_query) {
    if (r_query <= r_grid.front()) return vals.front();
    if (r_query >= r_grid.back()) return vals.back();
    double pos = std::log(r_query / r_grid[0]) / dx;
    int n = static_cast<int>(r_grid.size());
    int idx = std::clamp(static_cast<int>(pos), 0, n - 2);
    double t = pos - idx;
    if (idx >= 1 && idx + 2 < n) {
        double y0 = vals[idx - 1], y1 = vals[idx], y2 = vals[idx + 1], y3 = vals[idx + 2];
        double a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
        double a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        double a2 = -0.5 * y0 + 0.5 * y2;
        double a3 = y1;
        return ((a0 * t + a1) * t + a2) * t + a3;
    }
    return vals[idx] * (1.0 - t) + vals[idx + 1] * t;
}

std::vector<double> extract_core_wavefunction_on_mesh(const FreeAtomSolution& atom,
                                                      int n_core, int l_core,
                                                      const std::vector<double>& r_grid_A) {
    std::vector<double> u_bohr;
    bool found = false;
    for (const auto& orb : atom.orbitals) {
        if (orb.n == n_core && orb.l == l_core) {
            u_bohr = orb.u_bohr;
            found = true;
            break;
        }
    }
    if (!found) {
        if (n_core < l_core + 1 || l_core < 0) {
            throw std::invalid_argument("Invalid core quantum numbers (n_core, l_core)");
        }
        std::vector<double> U_grid(kAtomGridN), U_x, U_xx;
        for (int i = 0; i < kAtomGridN; ++i) U_grid[i] = atom.r_bohr[i] * atom.v_eff_ha[i];
        deriv5_uniform(U_grid, atom.dx, U_x, U_xx);
        double eps_guess = -0.5 * static_cast<double>(atom.z_atomic * atom.z_atomic) /
                           static_cast<double>(n_core * n_core);
        eps_guess = std::min(eps_guess, -0.05);
        solve_bound_orbital(atom.z_atomic, n_core, l_core, atom.scalar_rel,
                            atom.r_bohr, atom.dx, atom.v_eff_ha, U_x, U_xx,
                            eps_guess, u_bohr);
    }

    const int n_rad = static_cast<int>(r_grid_A.size());
    std::vector<double> u_ang(n_rad, 0.0);
    double inv_sqrt_bohr = 1.0 / std::sqrt(BOHR_A);
    for (int i = 0; i < n_rad; ++i) {
        double r_bo = r_grid_A[i] / BOHR_A;
        if (r_bo < atom.r_bohr.front()) {
            double ratio = r_bo / atom.r_bohr.front();
            u_ang[i] = u_bohr[0] * std::pow(ratio, l_core + 1) * inv_sqrt_bohr;
        } else if (r_bo > atom.r_bohr.back()) {
            u_ang[i] = 0.0;
        } else {
            u_ang[i] = eval_log_grid(atom.r_bohr, atom.dx, u_bohr, r_bo) * inv_sqrt_bohr;
        }
    }
    return u_ang;
}

// ============================================================================
// Radial Numerov Core Routine (Pure C++20)
// ============================================================================
inline void numerov_solve_single(int n_rad, int l, double dx,
                                 const double* __restrict__ r_grid,
                                 const c64* __restrict__ G0_rad,
                                 const double* __restrict__ M_x_over_M,
                                 const double* __restrict__ M_re,
                                 const c64& k_match,
                                 double r_mt,
                                 const c64& j_l, const c64& y_l,
                                 const c64& jp_l, const c64& yp_l,
                                 bool compute_dipole,
                                 const double* __restrict__ core_u,
                                 c64& delta_out,
                                 c64& rad_dip_out) {
    const double lp_half_sq = (static_cast<double>(l) + 0.5) * (static_cast<double>(l) + 0.5);
    const double dx2 = dx * dx;
    const double h2 = dx2 / 12.0;

    int i_start = 0;
    if (l >= 4) {
        double thresh = -25.0 * 2.302585092994046 / (static_cast<double>(l) + 0.5);
        double r_target = r_mt * std::exp(thresh);
        for (int i = 0; i < n_rad - 24; ++i) {
            if (r_grid[i] < r_target) i_start = i;
            else break;
        }
    }

    auto get_g = [&](int idx) -> c64 {
        c64 g0 = G0_rad[idx];
        return c64(lp_half_sq + g0.real(), g0.imag());
    };

    c64 g0 = get_g(i_start);
    c64 g1 = get_g(i_start + 1);
    c64 slope = std::sqrt(0.5 * (g0 + g1));
    if (slope.real() < 0.0) slope = -slope;

    c64 y_prev(1.0, 0.0);
    c64 y_curr = std::exp(slope * dx);
    c64 w_prev = (c64(1.0, 0.0) - h2 * g0) * y_prev;
    c64 w_curr = (c64(1.0, 0.0) - h2 * g1) * y_curr;

    c64 y_nm2(0.0, 0.0), y_nm1(0.0, 0.0), y_nm0(0.0, 0.0);
    c64 dip_raw(0.0, 0.0);

    auto sqrt_rM = [&](int idx) -> double {
        return std::sqrt(r_grid[idx] * M_re[idx]);
    };

    if (compute_dipole && core_u) {
        double f_prev_w = core_u[i_start] * r_grid[i_start] * r_grid[i_start] * sqrt_rM(i_start);
        double f_curr_w = core_u[i_start + 1] * r_grid[i_start + 1] * r_grid[i_start + 1] * sqrt_rM(i_start + 1);
        dip_raw += (0.5 * f_prev_w * y_prev + 0.5 * f_curr_w * y_curr) * dx;
        if (i_start + 1 < n_rad - 1) {
            dip_raw += (0.5 * f_curr_w * y_curr) * dx;
        }
    }

    for (int i = i_start + 1; i < n_rad - 1; ++i) {
        c64 gi = get_g(i);
        c64 gnext = get_g(i + 1);
        c64 w_next = 2.0 * w_curr - w_prev + dx2 * gi * y_curr;

        // 1 - h2 * gnext is ~1.0, so direct conjugate multiply avoids branchy Smith complex division
        double d_re = 1.0 - h2 * gnext.real();
        double d_im = -h2 * gnext.imag();
        double inv_d2 = 1.0 / (d_re * d_re + d_im * d_im);
        c64 y_next((w_next.real() * d_re + w_next.imag() * d_im) * inv_d2,
                   (w_next.imag() * d_re - w_next.real() * d_im) * inv_d2);

        if (i + 1 == n_rad - 3) y_nm2 = y_next;
        if (i + 1 == n_rad - 2) y_nm1 = y_next;

        if (compute_dipole && core_u) {
            double wt = (i + 1 == n_rad - 1) ? 0.5 : 1.0;
            double f_w = wt * core_u[i + 1] * r_grid[i + 1] * r_grid[i + 1] * sqrt_rM(i + 1) * dx;
            dip_raw += y_next * f_w;
        }

        y_prev = y_curr;
        y_curr = y_next;
        w_prev = w_curr;
        w_curr = w_next;

        double ay = std::abs(y_curr);
        if (ay > 1e80) {
            constexpr double inv_s = 1e-80;
            y_prev *= inv_s;
            y_curr *= inv_s;
            w_prev *= inv_s;
            w_curr *= inv_s;
            y_nm2 *= inv_s;
            y_nm1 *= inv_s;
            dip_raw *= inv_s;
        } else if (ay > 0.0 && ay < 1e-80) {
            constexpr double up_s = 1e80;
            y_prev *= up_s;
            y_curr *= up_s;
            w_prev *= up_s;
            w_curr *= up_s;
            y_nm2 *= up_s;
            y_nm1 *= up_s;
            dip_raw *= up_s;
        }
    }
    y_nm0 = y_curr;

    // 2 free-space ghost steps past R_MT for 5-point O(dx^4) central derivative at R_MT
    c64 k2 = k_match * k_match;
    auto get_g_ghost = [&](int step) -> c64 {
        double rg = r_mt * std::exp(static_cast<double>(step) * dx);
        return c64(lp_half_sq, 0.0) - (rg * rg) * k2;
    };

    c64 g_n = get_g(n_rad - 1);
    c64 g_p1 = get_g_ghost(1);
    c64 g_p2 = get_g_ghost(2);

    c64 w_p1 = 2.0 * w_curr - w_prev + dx2 * g_n * y_nm0;
    c64 y_p1 = w_p1 / (c64(1.0, 0.0) - h2 * g_p1);
    c64 w_p2 = 2.0 * w_p1 - w_curr + dx2 * g_p1 * y_p1;
    c64 y_p2 = w_p2 / (c64(1.0, 0.0) - h2 * g_p2);

    c64 dy_dx = (-y_p2 + 8.0 * y_p1 - 8.0 * y_nm1 + y_nm2) / (12.0 * dx);

    double mx_m = M_x_over_M ? M_x_over_M[n_rad - 1] : 0.0;
    c64 y_ratio = dy_dx / y_nm0;
    c64 gamma_l = (c64(-0.5 + 0.5 * mx_m, 0.0) + y_ratio) / r_mt;

    c64 num = k_match * jp_l - gamma_l * j_l;
    c64 den = k_match * yp_l - gamma_l * y_l;

    double anum = std::abs(num);
    double aden = std::abs(den);
    c64 delta(0.0, 0.0);
    if (anum < 1e-4 * aden && aden > 0.0) {
        c64 t_d = num / den;
        c64 t2 = t_d * t_d;
        delta = t_d * (c64(1.0, 0.0) - t2 * (c64(1.0 / 3.0, 0.0) -
                       t2 * (c64(0.2, 0.0) - t2 * (1.0 / 7.0))));
    } else if (anum > 0.0 || aden > 0.0) {
        c64 i_num(-num.imag(), num.real());
        c64 s_val = (den + i_num) / (den - i_num);
        c64 lg = std::log(s_val);
        delta = c64(0.5 * lg.imag(), -0.5 * lg.real());
    }
    delta_out = delta;

    if (compute_dipole) {
        c64 cd = std::cos(delta);
        c64 sd = std::sin(delta);
        c64 f_val = cd * j_l - sd * y_l;
        c64 f_der = k_match * (cd * jp_l - sd * yp_l);

        c64 u_val = (sqrt_rM(n_rad - 1) / r_mt) * y_nm0;
        c64 u_der = gamma_l * u_val;
        double denom_norm = std::norm(u_val) + std::norm(u_der);
        c64 scale = (denom_norm > 0.0)
                        ? ((std::conj(u_val) * f_val + std::conj(u_der) * f_der) / denom_norm)
                        : c64(0.0, 0.0);

        c64 r_dip = dip_raw * scale;
        c64 exp_i_delta = std::exp(c64(-delta.imag(), delta.real()));
        rad_dip_out = r_dip * exp_i_delta;
    } else {
        rad_dip_out = c64(0.0, 0.0);
    }
}

// ============================================================================
// String / Parser Utilities & 3D Lattice Periodic Sampling Helpers
// ============================================================================
inline std::string to_lower_copy(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

inline std::vector<std::string> split_ws(const std::string& line) {
    std::vector<std::string> toks;
    std::istringstream iss(line);
    std::string tok;
    while (iss >> tok) toks.push_back(tok);
    return toks;
}

inline double parse_double_str(const std::string& s) {
    std::string t = s;
    for (char& ch : t) {
        if (ch == 'D' || ch == 'd') ch = 'e';
    }
    return std::stod(t);
}

inline bool is_all_integers(const std::vector<std::string>& toks) {
    if (toks.empty()) return false;
    for (const auto& t : toks) {
        size_t pos = 0;
        try {
            (void)std::stoi(t, &pos);
        } catch (...) {
            return false;
        }
        if (pos != t.size()) return false;
    }
    return true;
}

struct LatticeTransform {
    double M[3][3] = {};    // Columns are a1, a2, a3
    double Minv[3][3] = {}; // Inverse of M
    double origin[3] = {};
    bool valid = false;

    void init(const double cell_A[3][3], const double origin_A[3]) {
        for (int i = 0; i < 3; ++i) {
            origin[i] = origin_A[i];
            for (int j = 0; j < 3; ++j) {
                M[i][j] = cell_A[j][i]; // Transpose row vectors into column matrix
            }
        }
        double c00 = M[1][1] * M[2][2] - M[1][2] * M[2][1];
        double c01 = M[1][2] * M[2][0] - M[1][0] * M[2][2];
        double c02 = M[1][0] * M[2][1] - M[1][1] * M[2][0];
        double det = M[0][0] * c00 + M[0][1] * c01 + M[0][2] * c02;
        if (std::abs(det) < 1e-18) {
            valid = false;
            return;
        }
        double inv_det = 1.0 / det;
        Minv[0][0] = c00 * inv_det;
        Minv[0][1] = (M[0][2] * M[2][1] - M[0][1] * M[2][2]) * inv_det;
        Minv[0][2] = (M[0][1] * M[1][2] - M[0][2] * M[1][1]) * inv_det;
        Minv[1][0] = c01 * inv_det;
        Minv[1][1] = (M[0][0] * M[2][2] - M[0][2] * M[2][0]) * inv_det;
        Minv[1][2] = (M[0][2] * M[1][0] - M[0][0] * M[1][2]) * inv_det;
        Minv[2][0] = c02 * inv_det;
        Minv[2][1] = (M[0][1] * M[2][0] - M[0][0] * M[2][1]) * inv_det;
        Minv[2][2] = (M[0][0] * M[1][1] - M[0][1] * M[1][0]) * inv_det;
        valid = true;
    }

    void to_frac(double x, double y, double z, double& f0, double& f1, double& f2) const noexcept {
        double dx = x - origin[0];
        double dy = y - origin[1];
        double dz = z - origin[2];
        f0 = Minv[0][0] * dx + Minv[0][1] * dy + Minv[0][2] * dz;
        f1 = Minv[1][0] * dx + Minv[1][1] * dy + Minv[1][2] * dz;
        f2 = Minv[2][0] * dx + Minv[2][1] * dy + Minv[2][2] * dz;
    }

    double periodic_dist(double x1, double y1, double z1,
                         double x2, double y2, double z2) const noexcept {
        double dx = x1 - x2, dy = y1 - y2, dz = z1 - z2;
        if (!valid) return std::sqrt(dx * dx + dy * dy + dz * dz);
        double f0 = Minv[0][0] * dx + Minv[0][1] * dy + Minv[0][2] * dz;
        double f1 = Minv[1][0] * dx + Minv[1][1] * dy + Minv[1][2] * dz;
        double f2 = Minv[2][0] * dx + Minv[2][1] * dy + Minv[2][2] * dz;
        double w0 = f0 - std::round(f0);
        double w1 = f1 - std::round(f1);
        double w2 = f2 - std::round(f2);
        double best_d2 = 1e300;
        for (int s0 = -1; s0 <= 1; ++s0) {
            double u0 = w0 + s0;
            for (int s1 = -1; s1 <= 1; ++s1) {
                double u1 = w1 + s1;
                double cx = M[0][0] * u0 + M[0][1] * u1 + M[0][2] * w2;
                double cy = M[1][0] * u0 + M[1][1] * u1 + M[1][2] * w2;
                double cz = M[2][0] * u0 + M[2][1] * u1 + M[2][2] * w2;
                double d2 = cx * cx + cy * cy + cz * cz;
                if (d2 < best_d2) best_d2 = d2;
            }
        }
        return std::sqrt(best_d2);
    }
};

inline double sample_grid_trilinear(const std::vector<double>& grid, int nx, int ny, int nz,
                                    const LatticeTransform& lat,
                                    double x, double y, double z) noexcept {
    double f0 = 0.0, f1 = 0.0, f2 = 0.0;
    lat.to_frac(x, y, z, f0, f1, f2);
    auto wrap01 = [](double v) -> double {
        v -= std::floor(v);
        if (v >= 1.0) v -= 1.0;
        if (v < 0.0) v = 0.0;
        return v;
    };
    double gx = wrap01(f0) * nx;
    double gy = wrap01(f1) * ny;
    double gz = wrap01(f2) * nz;
    int ix0 = static_cast<int>(std::floor(gx)) % nx;
    int iy0 = static_cast<int>(std::floor(gy)) % ny;
    int iz0 = static_cast<int>(std::floor(gz)) % nz;
    int ix1 = (ix0 + 1) % nx;
    int iy1 = (iy0 + 1) % ny;
    int iz1 = (iz0 + 1) % nz;
    double tx = gx - std::floor(gx);
    double ty = gy - std::floor(gy);
    double tz = gz - std::floor(gz);

    auto at = [&](int ix, int iy, int iz) -> double {
        return grid[(static_cast<size_t>(ix) * ny + iy) * nz + iz];
    };
    double c00 = at(ix0, iy0, iz0) * (1.0 - tz) + at(ix0, iy0, iz1) * tz;
    double c01 = at(ix0, iy1, iz0) * (1.0 - tz) + at(ix0, iy1, iz1) * tz;
    double c10 = at(ix1, iy0, iz0) * (1.0 - tz) + at(ix1, iy0, iz1) * tz;
    double c11 = at(ix1, iy1, iz0) * (1.0 - tz) + at(ix1, iy1, iz1) * tz;
    double c0 = c00 * (1.0 - ty) + c01 * ty;
    double c1 = c10 * (1.0 - ty) + c11 * ty;
    return c0 * (1.0 - tx) + c1 * tx;
}

// Helper: resolves effective emitter screening mode & distinct emitter atoms/channels.
struct EmitterInfo {
    int atom_idx = 0;
    int n_core = 1;
    int l_core = 0;
};

inline EmitterScreening resolve_effective_screening(const InitialStateSpec& init_state,
                                                    const PotentialConfig& cfg) noexcept {
    return (init_state.screening != EmitterScreening::Neutral)
               ? init_state.screening
               : cfg.emitter_screening;
}

inline std::vector<EmitterInfo> collect_emitter_atoms(const ClusterSpec& cluster,
                                                      const InitialStateSpec& init_state) {
    const int n_atoms = cluster.n_atoms();
    std::vector<EmitterInfo> out;
    auto push_unique = [&](int idx, int nc, int lc) {
        if (idx < 0 || idx >= n_atoms) return;
        for (const auto& e : out) {
            if (e.atom_idx == idx && e.n_core == nc && e.l_core == lc) return;
        }
        out.push_back({idx, nc, lc});
    };

    if (!init_state.coherent_terms.empty()) {
        for (const auto& term : init_state.coherent_terms) {
            push_unique(term.atom_index, term.n_core, term.l_core);
        }
    } else if (!init_state.emitter_indices.empty()) {
        for (int idx : init_state.emitter_indices) {
            push_unique(idx, init_state.n_core, init_state.l_core);
        }
    } else if (cluster.emitter_index >= 0 && cluster.emitter_index < n_atoms) {
        push_unique(cluster.emitter_index, init_state.n_core, init_state.l_core);
    }
    return out;
}

/// Core shared builder: sets up base species types, optional dedicated emitter types for
/// Z+1 / SlaterTransition core-hole screening, neighbor geometry, and non-overlapping R_MT.
struct PreparedTypes {
    int n_base_types = 0;
    std::vector<SpeciesSpec> type_specs;
    std::vector<int> atom_to_type;
    std::vector<int> atom_to_base_type;
    std::vector<int> base_type_of;
    std::vector<bool> is_emitter_type;
    std::vector<int> type_core_n;
    std::vector<int> type_core_l;
    std::vector<EmitterScreening> type_screening;
    std::vector<int> rep_atom;
    std::vector<int> base_rep_atom;
    std::vector<double> base_type_dmin;
    std::vector<std::vector<double>> base_pair_dmin;
    EmitterScreening screening_applied = EmitterScreening::Neutral;
};

PreparedTypes prepare_cluster_types_and_geometry(const ClusterSpec& cluster,
                                                   const InitialStateSpec& init_state,
                                                   const PotentialConfig& cfg) {
    PreparedTypes prep;
    const int n_atoms = cluster.n_atoms();
    if (n_atoms <= 0 && cluster.species.empty()) {
        throw std::invalid_argument("build_cluster_potential: cluster has zero atoms and zero species");
    }

    prep.atom_to_type.assign(n_atoms, 0);
    if (!cluster.species.empty()) {
        prep.type_specs = cluster.species;
        for (int a = 0; a < n_atoms; ++a) {
            int sid = cluster.atoms[a].species_id;
            if (sid >= 0 && sid < static_cast<int>(prep.type_specs.size())) {
                prep.atom_to_type[a] = sid;
            } else {
                int z = cluster.atoms[a].z_atomic;
                int found = -1;
                for (int t = 0; t < static_cast<int>(prep.type_specs.size()); ++t) {
                    if (prep.type_specs[t].z_atomic == z) { found = t; break; }
                }
                if (found < 0) {
                    SpeciesSpec sp;
                    sp.z_atomic = z;
                    sp.symbol = get_element(z).symbol;
                    prep.type_specs.push_back(sp);
                    found = static_cast<int>(prep.type_specs.size()) - 1;
                }
                prep.atom_to_type[a] = found;
            }
        }
    } else {
        std::unordered_map<int, int> z_to_type;
        for (int a = 0; a < n_atoms; ++a) {
            int z = cluster.atoms[a].z_atomic;
            auto it = z_to_type.find(z);
            if (it == z_to_type.end()) {
                int tid = static_cast<int>(prep.type_specs.size());
                z_to_type[z] = tid;
                SpeciesSpec sp;
                sp.z_atomic = z;
                sp.symbol = get_element(z).symbol;
                prep.type_specs.push_back(sp);
                prep.atom_to_type[a] = tid;
            } else {
                prep.atom_to_type[a] = it->second;
            }
        }
    }

    const int n_base = static_cast<int>(prep.type_specs.size());
    prep.n_base_types = n_base;
    prep.atom_to_base_type = prep.atom_to_type;
    prep.base_type_of.resize(n_base);
    for (int bt = 0; bt < n_base; ++bt) prep.base_type_of[bt] = bt;

    // Track per-atom emitter role and split dedicated site types under core-hole screening
    prep.screening_applied = resolve_effective_screening(init_state, cfg);
    auto emitters = collect_emitter_atoms(cluster, init_state);
    std::vector<int> atom_emit_n(n_atoms, -1);
    std::vector<int> atom_emit_l(n_atoms, -1);
    for (const auto& em : emitters) {
        if (atom_emit_n[em.atom_idx] < 0) {
            atom_emit_n[em.atom_idx] = em.n_core;
            atom_emit_l[em.atom_idx] = em.l_core;
        }
    }

    prep.is_emitter_type.assign(n_base, false);
    prep.type_core_n.assign(n_base, init_state.n_core);
    prep.type_core_l.assign(n_base, init_state.l_core);
    prep.type_screening.assign(n_base, EmitterScreening::Neutral);

    if (n_atoms > 0 && !emitters.empty()) {
        std::vector<bool> base_has_non_emitter(n_base, false);
        for (int a = 0; a < n_atoms; ++a) {
            int bt = prep.atom_to_type[a];
            if (atom_emit_n[a] < 0) base_has_non_emitter[bt] = true;
        }

        if (prep.screening_applied != EmitterScreening::Neutral) {
            std::unordered_map<uint64_t, int> emit_key_to_type;
            for (const auto& em : emitters) {
                int a = em.atom_idx;
                int bt = prep.atom_to_type[a];
                uint64_t ek = (static_cast<uint64_t>(bt) << 16) |
                              (static_cast<uint64_t>(em.n_core & 0xff) << 8) |
                              static_cast<uint64_t>(em.l_core & 0xff);
                auto it = emit_key_to_type.find(ek);
                if (it != emit_key_to_type.end()) {
                    prep.atom_to_type[a] = it->second;
                    continue;
                }
                int tid = bt;
                if (base_has_non_emitter[bt] || prep.is_emitter_type[bt]) {
                    tid = static_cast<int>(prep.type_specs.size());
                    prep.type_specs.push_back(prep.type_specs[bt]);
                    prep.base_type_of.push_back(bt);
                    prep.is_emitter_type.push_back(true);
                    prep.type_core_n.push_back(em.n_core);
                    prep.type_core_l.push_back(em.l_core);
                    prep.type_screening.push_back(prep.screening_applied);
                } else {
                    prep.is_emitter_type[bt] = true;
                    prep.type_core_n[bt] = em.n_core;
                    prep.type_core_l[bt] = em.l_core;
                    prep.type_screening[bt] = prep.screening_applied;
                }
                emit_key_to_type[ek] = tid;
                prep.atom_to_type[a] = tid;
            }
        } else {
            for (const auto& em : emitters) {
                int bt = prep.atom_to_type[em.atom_idx];
                prep.is_emitter_type[bt] = true;
                prep.type_core_n[bt] = em.n_core;
                prep.type_core_l[bt] = em.l_core;
            }
        }
    } else if (n_base > 0) {
        prep.is_emitter_type[0] = true;
        prep.type_screening[0] = prep.screening_applied;
    }

    const int n_types = static_cast<int>(prep.type_specs.size());
    prep.rep_atom.assign(n_types, -1);
    prep.base_rep_atom.assign(n_base, -1);
    prep.base_type_dmin.assign(n_base, 1e30);
    prep.base_pair_dmin.assign(n_base, std::vector<double>(n_base, 1e30));

    if (n_atoms > 0) {
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (const auto& at : cluster.atoms) {
            cx += at.x; cy += at.y; cz += at.z;
        }
        cx /= n_atoms; cy /= n_atoms; cz /= n_atoms;

        std::vector<int> coord_count(n_atoms, 0);
        std::vector<double> atom_dmin(n_atoms, 1e30);

        if (n_atoms <= 512) {
            for (int a = 0; a < n_atoms; ++a) {
                int ba = prep.atom_to_base_type[a];
                for (int b = a + 1; b < n_atoms; ++b) {
                    int bb = prep.atom_to_base_type[b];
                    double dx = cluster.atoms[a].x - cluster.atoms[b].x;
                    double dy = cluster.atoms[a].y - cluster.atoms[b].y;
                    double dz = cluster.atoms[a].z - cluster.atoms[b].z;
                    double d = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (d < 1e-6) continue;
                    atom_dmin[a] = std::min(atom_dmin[a], d);
                    atom_dmin[b] = std::min(atom_dmin[b], d);
                    prep.base_pair_dmin[ba][bb] = std::min(prep.base_pair_dmin[ba][bb], d);
                    prep.base_pair_dmin[bb][ba] = std::min(prep.base_pair_dmin[bb][ba], d);
                    prep.base_type_dmin[ba] = std::min(prep.base_type_dmin[ba], d);
                    prep.base_type_dmin[bb] = std::min(prep.base_type_dmin[bb], d);
                }
            }
            for (int a = 0; a < n_atoms; ++a) {
                double thr2 = (1.32 * atom_dmin[a]) * (1.32 * atom_dmin[a]);
                for (int b = 0; b < n_atoms; ++b) {
                    if (a == b) continue;
                    double dx = cluster.atoms[a].x - cluster.atoms[b].x;
                    double dy = cluster.atoms[a].y - cluster.atoms[b].y;
                    double dz = cluster.atoms[a].z - cluster.atoms[b].z;
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 <= thr2) coord_count[a] += 1;
                }
            }
        } else {
            // O(N) spatial hash cell list (h = 5.2 A > 2*r_mt_max) for large clusters (N up to 10,000+)
            constexpr double kCellH = 5.2;
            constexpr double kInvH = 1.0 / kCellH;
            constexpr double kCellH2 = kCellH * kCellH;
            auto cell_key = [](int64_t ix, int64_t iy, int64_t iz) -> uint64_t {
                uint64_t ux = static_cast<uint64_t>(ix + 1048576) & 0x1FFFFFULL;
                uint64_t uy = static_cast<uint64_t>(iy + 1048576) & 0x1FFFFFULL;
                uint64_t uz = static_cast<uint64_t>(iz + 1048576) & 0x1FFFFFULL;
                return (ux << 42) | (uy << 21) | uz;
            };
            std::unordered_map<uint64_t, std::vector<int>> cells;
            cells.reserve(static_cast<size_t>(n_atoms) / 2 + 16);
            std::vector<int64_t> cix(n_atoms), ciy(n_atoms), ciz(n_atoms);
            for (int a = 0; a < n_atoms; ++a) {
                cix[a] = static_cast<int64_t>(std::floor(cluster.atoms[a].x * kInvH));
                ciy[a] = static_cast<int64_t>(std::floor(cluster.atoms[a].y * kInvH));
                ciz[a] = static_cast<int64_t>(std::floor(cluster.atoms[a].z * kInvH));
                cells[cell_key(cix[a], ciy[a], ciz[a])].push_back(a);
            }

            std::vector<double> local_pair(static_cast<size_t>(n_atoms) * n_base * n_base, 1e30);
            std::vector<int> needs_fallback(n_atoms, 0);

            parallel_for(0, n_atoms, [&](int a) {
                int ba = prep.atom_to_base_type[a];
                double ax = cluster.atoms[a].x, ay = cluster.atoms[a].y, az = cluster.atoms[a].z;
                double dmin2 = 1e30;
                double* p_row = local_pair.data() + static_cast<size_t>(a) * n_base * n_base;

                for (int64_t dx = -1; dx <= 1; ++dx) {
                    for (int64_t dy = -1; dy <= 1; ++dy) {
                        for (int64_t dz = -1; dz <= 1; ++dz) {
                            auto it = cells.find(cell_key(cix[a] + dx, ciy[a] + dy, ciz[a] + dz));
                            if (it == cells.end()) continue;
                            for (int b : it->second) {
                                if (b == a) continue;
                                double rx = ax - cluster.atoms[b].x;
                                double ry = ay - cluster.atoms[b].y;
                                double rz = az - cluster.atoms[b].z;
                                double d2 = rx * rx + ry * ry + rz * rz;
                                if (d2 < 1e-12 || d2 > kCellH2) continue;
                                double d = std::sqrt(d2);
                                int bb = prep.atom_to_base_type[b];
                                if (d2 < dmin2) dmin2 = d2;
                                double& pd = p_row[ba * n_base + bb];
                                if (d < pd) pd = d;
                            }
                        }
                    }
                }

                if (dmin2 >= 1e29 || 1.32 * std::sqrt(dmin2) > kCellH) {
                    needs_fallback[a] = 1;
                    return;
                }
                atom_dmin[a] = std::sqrt(dmin2);
                double thr2 = 1.7424 * dmin2; // (1.32 * dmin)^2
                int cnt = 0;
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    for (int64_t dy = -1; dy <= 1; ++dy) {
                        for (int64_t dz = -1; dz <= 1; ++dz) {
                            auto it = cells.find(cell_key(cix[a] + dx, ciy[a] + dy, ciz[a] + dz));
                            if (it == cells.end()) continue;
                            for (int b : it->second) {
                                if (b == a) continue;
                                double rx = ax - cluster.atoms[b].x;
                                double ry = ay - cluster.atoms[b].y;
                                double rz = az - cluster.atoms[b].z;
                                double d2 = rx * rx + ry * ry + rz * rz;
                                if (d2 >= 1e-12 && d2 <= thr2) ++cnt;
                            }
                        }
                    }
                }
                coord_count[a] = cnt;
            }, 32);

            for (int a = 0; a < n_atoms; ++a) {
                if (needs_fallback[a]) {
                    int ba = prep.atom_to_base_type[a];
                    double ax = cluster.atoms[a].x, ay = cluster.atoms[a].y, az = cluster.atoms[a].z;
                    double dmin2 = 1e30;
                    double* p_row = local_pair.data() + static_cast<size_t>(a) * n_base * n_base;
                    for (int b = 0; b < n_atoms; ++b) {
                        if (b == a) continue;
                        double rx = ax - cluster.atoms[b].x;
                        double ry = ay - cluster.atoms[b].y;
                        double rz = az - cluster.atoms[b].z;
                        double d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 < 1e-12) continue;
                        double d = std::sqrt(d2);
                        int bb = prep.atom_to_base_type[b];
                        if (d2 < dmin2) dmin2 = d2;
                        if (d < p_row[ba * n_base + bb]) p_row[ba * n_base + bb] = d;
                    }
                    atom_dmin[a] = std::sqrt(dmin2);
                    double thr2 = 1.7424 * dmin2;
                    int cnt = 0;
                    for (int b = 0; b < n_atoms; ++b) {
                        if (b == a) continue;
                        double rx = ax - cluster.atoms[b].x;
                        double ry = ay - cluster.atoms[b].y;
                        double rz = az - cluster.atoms[b].z;
                        double d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 >= 1e-12 && d2 <= thr2) ++cnt;
                    }
                    coord_count[a] = cnt;
                }
            }

            for (int a = 0; a < n_atoms; ++a) {
                const double* p_row = local_pair.data() + static_cast<size_t>(a) * n_base * n_base;
                for (int ba = 0; ba < n_base; ++ba) {
                    for (int bb = 0; bb < n_base; ++bb) {
                        double d = p_row[ba * n_base + bb];
                        if (d < prep.base_pair_dmin[ba][bb]) {
                            prep.base_pair_dmin[ba][bb] = d;
                            prep.base_pair_dmin[bb][ba] = d;
                            prep.base_type_dmin[ba] = std::min(prep.base_type_dmin[ba], d);
                            prep.base_type_dmin[bb] = std::min(prep.base_type_dmin[bb], d);
                        }
                    }
                }
            }
        }

        std::vector<int> best_base_coord(n_base, -1);
        std::vector<double> best_base_dc(n_base, 1e30);
        std::vector<int> best_coord(n_types, -1);
        std::vector<double> best_dist_center(n_types, 1e30);
        for (int a = 0; a < n_atoms; ++a) {
            int bt = prep.atom_to_base_type[a];
            int t = prep.atom_to_type[a];
            double dx = cluster.atoms[a].x - cx;
            double dy = cluster.atoms[a].y - cy;
            double dz = cluster.atoms[a].z - cz;
            double dc = dx * dx + dy * dy + dz * dz;
            if (coord_count[a] > best_base_coord[bt] ||
                (coord_count[a] == best_base_coord[bt] && dc < best_base_dc[bt])) {
                best_base_coord[bt] = coord_count[a];
                best_base_dc[bt] = dc;
                prep.base_rep_atom[bt] = a;
            }
            if (coord_count[a] > best_coord[t] ||
                (coord_count[a] == best_coord[t] && dc < best_dist_center[t])) {
                best_coord[t] = coord_count[a];
                best_dist_center[t] = dc;
                prep.rep_atom[t] = a;
            }
        }
    }
    return prep;
}

void enforce_non_overlapping_rmt_base(const PreparedTypes& prep,
                                      const PotentialConfig& cfg,
                                      std::vector<double>& r_mt_base) {
    const int n_base = prep.n_base_types;
    std::vector<bool> fixed(n_base, false);
    for (int t = 0; t < n_base; ++t) {
        fixed[t] = (prep.type_specs[t].r_mt_A > 0.0);
        if (fixed[t] || cfg.mt_rule == MtRadiusRule::Fixed) continue;
        if (cfg.mt_rule == MtRadiusRule::Touching) {
            if (prep.base_type_dmin[t] > 10.0) {
                r_mt_base[t] = get_element(prep.type_specs[t].z_atomic).r_cov_A;
            } else if (prep.base_pair_dmin[t][t] <= 20.0) {
                // Same-species touching initialization depends only on (t, t), so it is permutation-invariant.
                r_mt_base[t] = 0.5 * 0.9999 * prep.base_pair_dmin[t][t];
            }
        }
    }

    // Simultaneous (Jacobi) pairwise min-cap updates: strictly invariant to atom/species ordering.
    std::vector<double> cap(n_base);
    for (int pass = 0; pass < 8; ++pass) {
        cap = r_mt_base;
        bool changed = false;
        for (int t = 0; t < n_base; ++t) {
            for (int u = t; u < n_base; ++u) {
                const double d_min = prep.base_pair_dmin[t][u];
                if (d_min > 20.0) continue;
                const double target_sum = 0.9999 * d_min;
                const double sum_r = r_mt_base[t] + r_mt_base[u];
                if (sum_r <= target_sum || sum_r <= 0.0) continue;

                const double sc = target_sum / sum_r;
                if (t == u) {
                    if (!fixed[t]) {
                        cap[t] = std::min(cap[t], 0.5 * target_sum);
                    }
                } else if (!fixed[t] && !fixed[u]) {
                    cap[t] = std::min(cap[t], r_mt_base[t] * sc);
                    cap[u] = std::min(cap[u], r_mt_base[u] * sc);
                } else if (!fixed[t]) {
                    cap[t] = std::min(cap[t], std::max(0.35, target_sum - r_mt_base[u]));
                } else if (!fixed[u]) {
                    cap[u] = std::min(cap[u], std::max(0.35, target_sum - r_mt_base[t]));
                }
            }
        }
        for (int t = 0; t < n_base; ++t) {
            if (cap[t] != r_mt_base[t]) {
                r_mt_base[t] = cap[t];
                changed = true;
            }
        }
        if (!changed) break;
    }
}

inline double eval_single_atom_rho_A3(const FreeAtomSolution& fa, double r_A) {
    double r_bo = r_A / BOHR_A;
    double rho_bo = (r_bo <= fa.r_bohr.front())
                        ? fa.rho_bohr.front()
                        : ((r_bo >= fa.r_bohr.back())
                               ? 0.0
                               : eval_log_grid(fa.r_bohr, fa.dx, fa.rho_bohr, r_bo));
    return rho_bo / (BOHR_A * BOHR_A * BOHR_A);
}

inline double eval_single_atom_vcoul_eV(const FreeAtomSolution& fa, double r_A) {
    double r_bo = r_A / BOHR_A;
    double vc_ha = (r_bo <= fa.r_bohr.front())
                       ? (-static_cast<double>(fa.z_atomic) / std::max(r_bo, 1e-12))
                       : ((r_bo >= fa.r_bohr.back())
                              ? 0.0
                              : eval_log_grid(fa.r_bohr, fa.dx, fa.v_coul_ha, r_bo));
    return vc_ha * HARTREE_EV;
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

double compute_imfp(ImfpModel model, double E_kin_eV, int z_avg,
                    double density_g_cm3, double molar_mass_g,
                    double n_valence, double bandgap_eV,
                    double override_imfp_A) {
    if (!std::isfinite(override_imfp_A) ||
        (override_imfp_A < 0.0 && override_imfp_A != -1.0)) {
        throw std::invalid_argument(
            "compute_imfp: override_imfp_A must be finite and >= 0 (or -1.0 sentinel for unset)");
    }
    if (override_imfp_A > 0.0) {
        return override_imfp_A;
    }
    if (model == ImfpModel::Fixed) {
        return 10.0;
    }

    int z_clamped = std::clamp(z_avg, 1, 92);
    const ElementEntry& el = get_element(z_clamped);
    double rho = (density_g_cm3 > 0.0) ? density_g_cm3 : el.density_g_cm3;
    double M   = (molar_mass_g > 0.0) ? molar_mass_g : el.mass_amu;
    double Nv  = (n_valence > 0.0) ? n_valence : el.n_valence;
    double E   = std::max(E_kin_eV, 5.0);

    if (model == ImfpModel::SeahDench) {
        // Seah & Dench (1979), Surf. Interface Anal. 1, 2
        double a_A = std::cbrt(M / (0.602214076 * rho));
        double a_nm = 0.1 * a_A;
        if (bandgap_eV > 0.5) {
            return a_A * (2170.0 / (E * E) + 0.72 * std::sqrt(a_nm * E));
        }
        return a_A * (538.0 / (E * E) + 0.41 * std::sqrt(a_nm * E));
    }

    if (model == ImfpModel::HedinLundqvist) {
        // Hedin & Lundqvist (1971), J. Phys. C 4, 2064
        double n_val_A3 = (Nv * rho * 0.602214076) / M;
        double rho_bohr = std::max(1e-6, n_val_A3 * BOHR_A * BOHR_A * BOHR_A);
        double rs = std::cbrt(3.0 / (FOUR_PI * rho_bohr));
        double kf = 1.9191582926775128 / rs;
        double Ef_eV = 0.5 * kf * kf * HARTREE_EV;
        double E_loc_eV = Ef_eV + E;
        double x = std::sqrt(std::max(1.0, E_loc_eV / Ef_eV));
        c64 sig_ha = HLTableCache::instance().eval(rho_bohr, x);
        double im_eV = -sig_ha.imag() * HARTREE_EV;
        double kr = std::sqrt(E / HBAR2_2ME);
        if (im_eV > 1e-4) {
            return (kr * HBAR2_2ME) / im_eV;
        }
    }

    // TPP-2M: Tanuma, Powell & Penn (1994), Surf. Interface Anal. 21, 165
    auto eval_tpp2m_at = [&](double e_eval) -> double {
        double U = (Nv * rho) / M;
        double Ep = 28.816 * std::sqrt(U);
        double beta = -0.10 + 0.944 / std::sqrt(Ep * Ep + bandgap_eV * bandgap_eV)
                      + 0.069 * std::pow(rho, 0.1);
        double gamma = 0.191 / std::sqrt(rho);
        double C = 1.97 - 0.91 * U;
        double D = 53.4 - 20.8 * U;
        double denom = beta * std::log(std::max(gamma * e_eval, 1e-6)) - C / e_eval + D / (e_eval * e_eval);
        if (denom <= 1e-5) return -1.0;
        return e_eval / (Ep * Ep * denom);
    };

    if (E >= 50.0) {
        double val = eval_tpp2m_at(E);
        if (val > 0.0) return val;
    }
    double lam50 = eval_tpp2m_at(50.0);
    if (lam50 <= 0.0) {
        double a_A = std::cbrt(M / (0.602214076 * rho));
        double a_nm = 0.1 * a_A;
        return a_A * (538.0 / (E * E) + 0.41 * std::sqrt(a_nm * E));
    }
    double lam_low = lam50 * std::pow(50.0 / E, 0.35);
    double lam_raw = eval_tpp2m_at(E);
    return (lam_raw > 0.0) ? std::max(lam_raw, lam_low) : lam_low;
}

double compute_debye_u2_3d(double mass_amu,
                           double debye_temp_K,
                           double temperature_K,
                           bool include_zpm) {
    if (mass_amu <= 0.0 || debye_temp_K <= 0.0) return 0.0;
    double T = std::max(0.0, temperature_K);
    // 3D correlated isotropic Debye MSD:
    //   <u^2>_3D = (9 hbar^2) / (M k_B Theta_D) * [0.25 * zpm + (T/Theta_D)^2 * Phi_1(Theta_D/T)]
    constexpr double kPref3D = 436.5758405;
    double factor = include_zpm ? 0.25 : 0.0;
    if (T > 1e-8) {
        double x = debye_temp_K / T;
        double phi1 = 0.0;
        if (x < 1e-4) {
            phi1 = x - 0.25 * x * x + (x * x * x) / 36.0;
        } else if (x > 40.0) {
            phi1 = (PI * PI) / 6.0;
        } else {
            double half_x = 0.5 * x;
            for (int g = 0; g < kGL16; ++g) {
                double t = half_x * (kGL16Nodes[g] + 1.0);
                double denom = std::expm1(t);
                double val = (denom > 1e-15) ? (t / denom) : 1.0;
                phi1 += half_x * kGL16Weights[g] * val;
            }
        }
        double ratio = T / debye_temp_K;
        factor += ratio * ratio * phi1;
    }
    return (kPref3D / (mass_amu * debye_temp_K)) * factor;
}

double compute_einstein_u2_3d(double mass_amu,
                              double einstein_temp_K,
                              double temperature_K,
                              bool include_zpm) {
    if (mass_amu <= 0.0 || einstein_temp_K <= 0.0) return 0.0;
    double T = std::max(0.0, temperature_K);
    // 3D isotropic Einstein harmonic oscillator:
    //   <u^2>_3D = (3 hbar^2) / (M k_B Theta_E) * [0.5 * zpm + 1 / (exp(Theta_E / T) - 1)]
    // Wait: matches high-T Debye equipartition 436.5758405*T/(M*Theta_D^2) when Theta_E = Theta_D / sqrt(3).
    constexpr double kPref1Dx3 = 436.5758405 / 3.0;
    double factor = include_zpm ? 0.5 : 0.0;
    if (T > 1e-8) {
        double x = einstein_temp_K / T;
        if (x < 1e-4) {
            factor += (1.0 / x) - 0.5 + x / 12.0;
        } else if (x < 60.0) {
            factor += 1.0 / std::expm1(x);
        }
    }
    return (kPref1Dx3 / (mass_amu * einstein_temp_K)) * factor;
}

double compute_correlated_debye_msrd(double R_A,
                                     double mass_a_amu,
                                     double mass_b_amu,
                                     double debye_temp_K,
                                     double temperature_K,
                                     double rho_g_cm3,
                                     bool include_zpm) {
    if (R_A <= 1e-12 || mass_a_amu <= 0.0 || debye_temp_K <= 0.0) return 0.0;
    double mb = (mass_b_amu > 0.0) ? mass_b_amu : mass_a_amu;
    double m_avg = 0.5 * (mass_a_amu + mb);
    double inv_m_avg = 0.5 * (1.0 / mass_a_amu + 1.0 / mb);
    double rho = (rho_g_cm3 > 0.0) ? rho_g_cm3 : 8.0;

    // Beni & Platzman (1976) PRB 14, 1514 correlated isotropic Debye MSRD:
    //   q_D = (6 pi^2 N_A * 1e-24 * rho / M_avg)^(1/3) [A^-1]
    //   sigma^2_CDW(R, T) = (6 hbar^2 / k_B Theta_D) * inv_m_avg *
    //                       int_0^1 x [0.5*zpm + 1/(exp(x*Theta_D/T)-1)] * (1 - sin(q_D*R*x)/(q_D*R*x)) dx
    // Exact asymptotic limits: 0 as R -> 0, and (<u_a,1D^2> + <u_b,1D^2>) as R -> inf.
    constexpr double kPrefPair = (2.0 / 3.0) * 436.5758405; // 291.050560333 A^2 * K * amu
    constexpr double kQdConst = 35.661689056; // 6 * pi^2 * 0.602214076
    double qD_R = std::cbrt(kQdConst * rho / m_avg) * R_A;
    double T = std::max(0.0, temperature_K);

    int n_panels = std::clamp(static_cast<int>(std::ceil(qD_R / 4.0)), 4, 32);
    double h = 1.0 / static_cast<double>(n_panels);
    double integral = 0.0;
    for (int p = 0; p < n_panels; ++p) {
        double a = static_cast<double>(p) * h;
        double half_h = 0.5 * h;
        for (int g = 0; g < kGL16; ++g) {
            double x = a + half_h * (kGL16Nodes[g] + 1.0);
            double w = half_h * kGL16Weights[g];
            double n_bose = 0.0;
            if (T > 1e-8) {
                double arg = x * debye_temp_K / T;
                if (arg < 1e-5) {
                    n_bose = (1.0 / arg) - 0.5 + arg / 12.0;
                } else if (arg < 60.0) {
                    n_bose = 1.0 / std::expm1(arg);
                }
            }
            double occ = (include_zpm ? 0.5 : 0.0) + n_bose;
            double u = qD_R * x;
            double corr = (u < 1e-4) ? ((u * u) / 6.0 - (u * u * u * u) / 120.0)
                                     : (1.0 - std::sin(u) / u);
            integral += w * x * occ * corr;
        }
    }
    return (kPrefPair * inv_m_avg / debye_temp_K) * integral;
}

double compute_pair_cdw_weight(const ClusterSpec& cluster,
                               int atom_a,
                               int atom_b,
                               double R_A,
                               double k_r_Ainv,
                               double temperature_K,
                               double damping_scale,
                               bool include_zpm) {
    if (R_A <= 1e-12 || k_r_Ainv <= 0.0 || damping_scale <= 0.0) return 1.0;
    const int n_atoms = cluster.n_atoms();
    auto resolve_params = [&](int a, double& mass, double& theta, double& rho) {
        int z = (a >= 0 && a < n_atoms) ? cluster.atoms[a].z_atomic : 29;
        const ElementEntry& el = get_element(z);
        mass = el.mass_amu;
        theta = el.debye_temp_K;
        rho = el.density_g_cm3;
        if (a >= 0 && a < n_atoms) {
            int sid = cluster.atoms[a].species_id;
            if (sid >= 0 && sid < static_cast<int>(cluster.species.size())) {
                const auto& sp = cluster.species[sid];
                const ElementEntry& sp_el = get_element(sp.z_atomic);
                mass = (sp.mass_amu > 0.0) ? sp.mass_amu : sp_el.mass_amu;
                theta = (sp.debye_temp_K > 0.0) ? sp.debye_temp_K : sp_el.debye_temp_K;
                rho = (sp.density_g_cm3 > 0.0) ? sp.density_g_cm3 : sp_el.density_g_cm3;
            }
        }
    };
    double ma = 63.546, ta = 343.0, ra = 8.96;
    double mb = 63.546, tb = 343.0, rb = 8.96;
    resolve_params(atom_a, ma, ta, ra);
    resolve_params(atom_b, mb, tb, rb);
    double t_eff = 0.5 * (ta + tb);
    double r_eff = 0.5 * (ra + rb);
    double sig2 = compute_correlated_debye_msrd(R_A, ma, mb, t_eff, temperature_K, r_eff, include_zpm);
    double arg = 0.5 * damping_scale * k_r_Ainv * k_r_Ainv * sig2;
    return (arg > 0.0) ? std::exp(-arg) : 1.0;
}

DftGridData parse_cube_dft_file(const std::string& vtot_cube_path,
                                const std::string& rho_cube_path) {
    auto read_single_cube = [](const std::string& path,
                               bool is_potential,
                               int& nx_out, int& ny_out, int& nz_out,
                               double cell_out[3][3], double orig_out[3],
                               std::vector<AtomSite>& atoms_out,
                               std::vector<double>& values_out) {
        std::ifstream ifs(path);
        if (!ifs.is_open()) {
            throw std::runtime_error("parse_cube_dft_file: failed to open " + path);
        }

        std::string c1, c2;
        if (!std::getline(ifs, c1) || !std::getline(ifs, c2)) {
            throw std::runtime_error("parse_cube_dft_file: truncated comment header in " + path);
        }
        std::string hdr_low = to_lower_copy(c1 + " " + c2);

        std::string ln;
        if (!std::getline(ifs, ln)) {
            throw std::runtime_error("parse_cube_dft_file: missing atom count line in " + path);
        }
        auto nat_toks = split_ws(ln);
        if (nat_toks.size() < 4) {
            throw std::runtime_error("parse_cube_dft_file: invalid atom/origin line in " + path);
        }
        int nat_signed = std::stoi(nat_toks[0]);
        int nat = std::abs(nat_signed);
        double ox = parse_double_str(nat_toks[1]);
        double oy = parse_double_str(nat_toks[2]);
        double oz = parse_double_str(nat_toks[3]);

        int nv[3] = {0, 0, 0};
        double vstep[3][3] = {};
        bool any_neg_nv = false;
        bool any_pos_nv = false;
        for (int ax = 0; ax < 3; ++ax) {
            if (!std::getline(ifs, ln)) {
                throw std::runtime_error("parse_cube_dft_file: missing voxel axis line in " + path);
            }
            auto toks = split_ws(ln);
            if (toks.size() < 4) {
                throw std::runtime_error("parse_cube_dft_file: invalid voxel axis line in " + path);
            }
            int cnt = std::stoi(toks[0]);
            if (cnt == 0) {
                throw std::runtime_error("parse_cube_dft_file: zero voxel count in " + path);
            }
            if (cnt < 0) any_neg_nv = true;
            else any_pos_nv = true;
            nv[ax] = std::abs(cnt);
            double s = (cnt > 0) ? BOHR_A : 1.0;
            vstep[ax][0] = parse_double_str(toks[1]) * s;
            vstep[ax][1] = parse_double_str(toks[2]) * s;
            vstep[ax][2] = parse_double_str(toks[3]) * s;
        }
        double orig_scale = (any_neg_nv && !any_pos_nv) ? 1.0 : BOHR_A;
        orig_out[0] = ox * orig_scale;
        orig_out[1] = oy * orig_scale;
        orig_out[2] = oz * orig_scale;

        nx_out = nv[0];
        ny_out = nv[1];
        nz_out = nv[2];
        for (int ax = 0; ax < 3; ++ax) {
            for (int j = 0; j < 3; ++j) {
                cell_out[ax][j] = static_cast<double>(nv[ax]) * vstep[ax][j];
            }
        }

        atoms_out.clear();
        atoms_out.reserve(nat);
        for (int a = 0; a < nat; ++a) {
            if (!std::getline(ifs, ln)) {
                throw std::runtime_error("parse_cube_dft_file: truncated atom table in " + path);
            }
            auto toks = split_ws(ln);
            if (toks.size() < 5) {
                throw std::runtime_error("parse_cube_dft_file: invalid atom line in " + path);
            }
            AtomSite site;
            site.z_atomic = std::clamp(std::stoi(toks[0]), 1, 92);
            site.species_id = 0;
            site.x = parse_double_str(toks[2]) * orig_scale;
            site.y = parse_double_str(toks[3]) * orig_scale;
            site.z = parse_double_str(toks[4]) * orig_scale;
            atoms_out.push_back(site);
        }

        if (nat_signed < 0) {
            // Optional MO count header in negative-nat Gaussian cubes
            int nmo = 0;
            if (ifs >> nmo) {
                for (int m = 0; m < nmo; ++m) {
                    int mo_id = 0;
                    ifs >> mo_id;
                }
            }
        }

        // Convert volumetric scalars from standard atomic units (Ha / Bohr^-3) unless header states eV / Ry / A^-3
        double val_scale = 1.0;
        if (is_potential) {
            if (hdr_low.find("[ev]") != std::string::npos ||
                hdr_low.find("(ev)") != std::string::npos ||
                hdr_low.find("unit=ev") != std::string::npos ||
                hdr_low.find("units=ev") != std::string::npos ||
                hdr_low.find("units: ev") != std::string::npos) {
                val_scale = 1.0;
            } else if (hdr_low.find("[ry]") != std::string::npos ||
                       hdr_low.find("(ry)") != std::string::npos ||
                       hdr_low.find("rydberg") != std::string::npos) {
                val_scale = RYDBERG_EV;
            } else {
                val_scale = HARTREE_EV;
            }
        } else {
            if (hdr_low.find("a^-3") != std::string::npos ||
                hdr_low.find("ang^-3") != std::string::npos) {
                val_scale = 1.0;
            } else {
                val_scale = 1.0 / (BOHR_A * BOHR_A * BOHR_A);
            }
        }

        size_t total = static_cast<size_t>(nx_out) * ny_out * nz_out;
        values_out.resize(total);
        std::string tok;
        size_t count = 0;
        while (count < total && (ifs >> tok)) {
            values_out[count++] = parse_double_str(tok) * val_scale;
        }
        if (count < total) {
            throw std::runtime_error("parse_cube_dft_file: expected " + std::to_string(total) +
                                     " voxels, got " + std::to_string(count) + " in " + path);
        }
    };

    DftGridData dft;
    read_single_cube(vtot_cube_path, true, dft.nx, dft.ny, dft.nz,
                     dft.cell_A, dft.origin_A, dft.atoms, dft.v_tot_eV);

    if (!rho_cube_path.empty()) {
        int rnx = 0, rny = 0, rnz = 0;
        double rcell[3][3] = {}, rorig[3] = {};
        std::vector<AtomSite> ratoms;
        read_single_cube(rho_cube_path, false, rnx, rny, rnz,
                         rcell, rorig, ratoms, dft.rho_A3);
        if (rnx != dft.nx || rny != dft.ny || rnz != dft.nz) {
            throw std::invalid_argument("parse_cube_dft_file: density and potential cube grid dimensions differ");
        }
    }

    // Populate planar average z_bar_A / v_bar_z_eV and vacuum / interstitial estimates immediately
    dft.z_bar_A.resize(dft.nz);
    dft.v_bar_z_eV.resize(dft.nz, 0.0);
    double inv_xy = 1.0 / static_cast<double>(static_cast<size_t>(dft.nx) * dft.ny);
    for (int iz = 0; iz < dft.nz; ++iz) {
        dft.z_bar_A[iz] = dft.origin_A[2] + (static_cast<double>(iz) / dft.nz) * dft.cell_A[2][2];
        double sum = 0.0;
        for (int ix = 0; ix < dft.nx; ++ix) {
            for (int iy = 0; iy < dft.ny; ++iy) {
                sum += dft.v_tot_eV[(static_cast<size_t>(ix) * dft.ny + iy) * dft.nz + iz];
            }
        }
        dft.v_bar_z_eV[iz] = sum * inv_xy;
    }

    double lz = std::abs(dft.cell_A[2][2]);
    if (!dft.atoms.empty() && lz > 1e-6) {
        std::vector<double> z_dist(dft.nz, 1e30);
        double max_zd = 0.0;
        for (int iz = 0; iz < dft.nz; ++iz) {
            for (const auto& at : dft.atoms) {
                double dz = dft.z_bar_A[iz] - at.z;
                dz -= lz * std::round(dz / lz);
                z_dist[iz] = std::min(z_dist[iz], std::abs(dz));
            }
            max_zd = std::max(max_zd, z_dist[iz]);
        }
        double vac_sum = 0.0;
        int vac_cnt = 0;
        for (int iz = 0; iz < dft.nz; ++iz) {
            if (z_dist[iz] >= 0.80 * max_zd) {
                vac_sum += dft.v_bar_z_eV[iz];
                ++vac_cnt;
            }
        }
        if (vac_cnt > 0) dft.v_vac_eV = vac_sum / vac_cnt;
    } else if (!dft.v_bar_z_eV.empty()) {
        dft.v_vac_eV = *std::max_element(dft.v_bar_z_eV.begin(), dft.v_bar_z_eV.end());
    }

    return dft;
}

ClusterPotentialData extract_muffin_tin_from_dft(const DftGridData& dft,
                                                 const ClusterSpec& cluster,
                                                 const InitialStateSpec& init_state,
                                                 const PotentialConfig& cfg,
                                                 DftGridData* dft_updated) {
    if (dft.empty()) {
        throw std::invalid_argument("extract_muffin_tin_from_dft: input DftGridData is empty");
    }
    const size_t expected_vox = static_cast<size_t>(dft.nx) * dft.ny * dft.nz;
    if (dft.v_tot_eV.size() != expected_vox) {
        throw std::invalid_argument("extract_muffin_tin_from_dft: v_tot_eV size mismatch");
    }

    LatticeTransform lat;
    lat.init(dft.cell_A, dft.origin_A);
    if (!lat.valid) {
        throw std::invalid_argument("extract_muffin_tin_from_dft: singular cell_A matrix");
    }

    const int n_atoms = cluster.n_atoms();
    PreparedTypes prep = prepare_cluster_types_and_geometry(cluster, init_state, cfg);
    const int n_types = static_cast<int>(prep.type_specs.size());

    // 1. Planar average V_bar(z) and vacuum potential V_vac from slices maximally distant from atoms
    std::vector<double> z_bar(dft.nz), v_bar(dft.nz, 0.0);
    double inv_xy = 1.0 / static_cast<double>(static_cast<size_t>(dft.nx) * dft.ny);
    parallel_for(0, dft.nz, [&](int iz) {
        z_bar[iz] = dft.origin_A[2] + (static_cast<double>(iz) / dft.nz) * dft.cell_A[2][2];
        double sum = 0.0;
        for (int ix = 0; ix < dft.nx; ++ix) {
            for (int iy = 0; iy < dft.ny; ++iy) {
                sum += dft.v_tot_eV[(static_cast<size_t>(ix) * dft.ny + iy) * dft.nz + iz];
            }
        }
        v_bar[iz] = sum * inv_xy;
    }, 4);

    const std::vector<AtomSite>& ref_atoms = !dft.atoms.empty() ? dft.atoms : cluster.atoms;
    double lz = std::abs(dft.cell_A[2][2]);
    double v_vac_raw = v_bar.back();
    if (!ref_atoms.empty() && lz > 1e-6) {
        std::vector<double> z_dist(dft.nz, 1e30);
        double max_zd = 0.0;
        for (int iz = 0; iz < dft.nz; ++iz) {
            for (const auto& at : ref_atoms) {
                double dz = z_bar[iz] - at.z;
                dz -= lz * std::round(dz / lz);
                z_dist[iz] = std::min(z_dist[iz], std::abs(dz));
            }
            max_zd = std::max(max_zd, z_dist[iz]);
        }
        double vac_sum = 0.0;
        int vac_cnt = 0;
        for (int iz = 0; iz < dft.nz; ++iz) {
            if (z_dist[iz] >= 0.80 * max_zd) {
                vac_sum += v_bar[iz];
                ++vac_cnt;
            }
        }
        if (vac_cnt > 0) v_vac_raw = vac_sum / vac_cnt;
    }

    // 2. Fetch free-atom solutions (used for core cusp below voxel resolution & screening delta)
    std::vector<const FreeAtomSolution*> neutral_atoms(n_types, nullptr);
    std::vector<const FreeAtomSolution*> self_atoms(n_types, nullptr);
    for (int t = 0; t < n_types; ++t) {
        int z = prep.type_specs[t].z_atomic;
        neutral_atoms[t] = &get_cached_free_atom(z, cfg.scalar_relativistic);
        self_atoms[t] = (prep.type_screening[t] != EmitterScreening::Neutral)
                            ? &get_cached_free_atom(z, cfg.scalar_relativistic,
                                                    prep.type_screening[t],
                                                    prep.type_core_n[t], prep.type_core_l[t])
                            : neutral_atoms[t];
    }

    // Map each type's spherical averaging center to either cluster.atoms[rep] (wrapped into cell)
    // or the matching atom in dft.atoms if cluster and dft coordinates differ by an offset.
    std::vector<std::array<double, 3>> sample_center(n_types, {0.0, 0.0, 0.0});
    for (int t = 0; t < n_types; ++t) {
        int z_t = prep.type_specs[t].z_atomic;
        int a_rep = prep.rep_atom[t];
        if (a_rep >= 0) {
            const auto& cat = cluster.atoms[a_rep];
            if (!dft.atoms.empty()) {
                double best_d = 1e30;
                int best_idx = -1;
                for (size_t da = 0; da < dft.atoms.size(); ++da) {
                    if (dft.atoms[da].z_atomic != z_t) continue;
                    double d = lat.periodic_dist(cat.x, cat.y, cat.z,
                                                 dft.atoms[da].x, dft.atoms[da].y, dft.atoms[da].z);
                    if (d < best_d) {
                        best_d = d;
                        best_idx = static_cast<int>(da);
                    }
                }
                if (best_idx >= 0 && best_d > 0.35) {
                    sample_center[t] = {dft.atoms[best_idx].x, dft.atoms[best_idx].y, dft.atoms[best_idx].z};
                } else {
                    sample_center[t] = {cat.x, cat.y, cat.z};
                }
            } else {
                sample_center[t] = {cat.x, cat.y, cat.z};
            }
        } else if (!dft.atoms.empty()) {
            for (const auto& dat : dft.atoms) {
                if (dat.z_atomic == z_t) {
                    sample_center[t] = {dat.x, dat.y, dat.z};
                    break;
                }
            }
        }
    }

    bool has_rho = (dft.rho_A3.size() == expected_vox);
    auto sample_dft_sphere = [&](const std::vector<double>& grid, const std::array<double, 3>& ctr,
                                 double r_A) -> double {
        constexpr int kNPhi = 16;
        double sum = 0.0;
        for (int it = 0; it < kGL8; ++it) {
            double ct = kGL8Nodes[it];
            double st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
            double phi_sum = 0.0;
            for (int ip = 0; ip < kNPhi; ++ip) {
                double phi = TWO_PI * static_cast<double>(ip) / kNPhi;
                double x = ctr[0] + r_A * st * std::cos(phi);
                double y = ctr[1] + r_A * st * std::sin(phi);
                double z = ctr[2] + r_A * ct;
                phi_sum += sample_grid_trilinear(grid, dft.nx, dft.ny, dft.nz, lat, x, y, z);
            }
            sum += (0.5 * kGL8Weights[it]) * (phi_sum / kNPhi);
        }
        return sum;
    };

    // 3. Determine MT radii R_MT over base chemical types (Norman / Touching / Fixed),
    // so core-hole emitter splitting preserves neutral bulk sphere radii identically.
    auto eval_rho_mattheiss_base_A3 = [&](int bt, double r_A) -> double {
        double rho_A3 = eval_single_atom_rho_A3(*neutral_atoms[bt], r_A);
        int a_rep = prep.base_rep_atom[bt];
        if (a_rep >= 0 && n_atoms > 1) {
            double r_bo = r_A / BOHR_A;
            const auto& center = cluster.atoms[a_rep];
            for (int b = 0; b < n_atoms; ++b) {
                if (b == a_rep) continue;
                double dx = cluster.atoms[b].x - center.x;
                double dy = cluster.atoms[b].y - center.y;
                double dz = cluster.atoms[b].z - center.z;
                double d_A = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (d_A < 1e-6 || d_A > cfg.mattheiss_cutoff_A) continue;
                double d_bo = d_A / BOHR_A;
                const FreeAtomSolution& nb = *neutral_atoms[prep.atom_to_base_type[b]];
                double s_lo = std::abs(d_bo - r_bo);
                double s_hi = d_bo + r_bo;
                if (r_bo > 1e-4 * d_bo && s_lo < nb.r_bohr.back()) {
                    double F_hi = (s_hi >= nb.r_bohr.back()) ? nb.lowdin_F_rho.back()
                                                             : eval_log_grid(nb.r_bohr, nb.dx, nb.lowdin_F_rho, s_hi);
                    double F_lo = (s_lo <= nb.r_bohr.front()) ? 0.0
                                                              : eval_log_grid(nb.r_bohr, nb.dx, nb.lowdin_F_rho, s_lo);
                    double drho_bo = (F_hi - F_lo) / (2.0 * r_bo * d_bo);
                    rho_A3 += drho_bo / (BOHR_A * BOHR_A * BOHR_A);
                }
            }
        }
        return rho_A3;
    };

    auto eval_rho_mattheiss_A3 = [&](int t, double r_A) -> double {
        double rho_A3 = eval_single_atom_rho_A3(*neutral_atoms[t], r_A);
        int a_rep = prep.rep_atom[t];
        if (a_rep >= 0 && n_atoms > 1) {
            double r_bo = r_A / BOHR_A;
            const auto& center = cluster.atoms[a_rep];
            for (int b = 0; b < n_atoms; ++b) {
                if (b == a_rep) continue;
                double dx = cluster.atoms[b].x - center.x;
                double dy = cluster.atoms[b].y - center.y;
                double dz = cluster.atoms[b].z - center.z;
                double d_A = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (d_A < 1e-6 || d_A > cfg.mattheiss_cutoff_A) continue;
                double d_bo = d_A / BOHR_A;
                const FreeAtomSolution& nb = *neutral_atoms[prep.atom_to_base_type[b]];
                double s_lo = std::abs(d_bo - r_bo);
                double s_hi = d_bo + r_bo;
                if (r_bo > 1e-4 * d_bo && s_lo < nb.r_bohr.back()) {
                    double F_hi = (s_hi >= nb.r_bohr.back()) ? nb.lowdin_F_rho.back()
                                                             : eval_log_grid(nb.r_bohr, nb.dx, nb.lowdin_F_rho, s_hi);
                    double F_lo = (s_lo <= nb.r_bohr.front()) ? 0.0
                                                              : eval_log_grid(nb.r_bohr, nb.dx, nb.lowdin_F_rho, s_lo);
                    double drho_bo = (F_hi - F_lo) / (2.0 * r_bo * d_bo);
                    rho_A3 += drho_bo / (BOHR_A * BOHR_A * BOHR_A);
                }
            }
        }
        return rho_A3;
    };

    double ax_h = 0.0;
    for (int ax = 0; ax < 3; ++ax) {
        double L_ax = std::sqrt(dft.cell_A[ax][0] * dft.cell_A[ax][0] +
                                dft.cell_A[ax][1] * dft.cell_A[ax][1] +
                                dft.cell_A[ax][2] * dft.cell_A[ax][2]);
        int n_ax = (ax == 0) ? dft.nx : ((ax == 1) ? dft.ny : dft.nz);
        ax_h = std::max(ax_h, L_ax / std::max(1, n_ax));
    }

    std::vector<double> r_mt_base(prep.n_base_types, 1.3);
    for (int bt = 0; bt < prep.n_base_types; ++bt) {
        const ElementEntry& el = get_element(prep.type_specs[bt].z_atomic);
        if (prep.type_specs[bt].r_mt_A > 0.0) {
            r_mt_base[bt] = prep.type_specs[bt].r_mt_A;
            continue;
        }
        if (cfg.mt_rule == MtRadiusRule::Touching) {
            r_mt_base[bt] = el.r_cov_A;
            continue;
        }
        double z_target = static_cast<double>(prep.type_specs[bt].z_atomic);
        double r_lo = std::max(1e-4, cfg.r_min_A);
        double r_hi = std::min(2.8, (prep.base_type_dmin[bt] < 10.0) ? (0.95 * prep.base_type_dmin[bt]) : 2.5);
        constexpr int kNormN = 120;
        double dx_n = std::log(r_hi / r_lo) / (kNormN - 1);
        double q_prev = 0.0, f_prev = 0.0;
        double r_norman = r_hi;
        double r_core_cut = std::clamp(1.2 * ax_h, 0.15, 0.45 * r_hi);
        for (int i = 0; i < kNormN; ++i) {
            double r = r_lo * std::exp(i * dx_n);
            double rho_A3 = (has_rho && r >= r_core_cut)
                                ? std::max(0.0, sample_dft_sphere(dft.rho_A3, sample_center[bt], r))
                                : eval_rho_mattheiss_base_A3(bt, r);
            double f_curr = FOUR_PI * r * r * r * rho_A3;
            double q_curr = (i == 0) ? (FOUR_PI / 3.0 * r * r * r * rho_A3)
                                     : (q_prev + 0.5 * (f_prev + f_curr) * dx_n);
            if (q_curr >= z_target && i > 0) {
                double r_prev = r_lo * std::exp((i - 1) * dx_n);
                double frac = (z_target - q_prev) / std::max(q_curr - q_prev, 1e-12);
                r_norman = r_prev + frac * (r - r_prev);
                break;
            }
            q_prev = q_curr;
            f_prev = f_curr;
        }
        r_mt_base[bt] = std::clamp(r_norman, 0.45, 2.5);
    }
    enforce_non_overlapping_rmt_base(prep, cfg, r_mt_base);
    std::vector<double> r_mt_vec(n_types);
    for (int t = 0; t < n_types; ++t) r_mt_vec[t] = r_mt_base[prep.base_type_of[t]];

    // 4. Compute crystal interstitial V_MT0 outside all MT spheres & inside solid bond network
    double max_nn_dist = 2.6;
    if (ref_atoms.size() >= 2) {
        double nn_hi = 0.0;
        for (size_t i = 0; i < ref_atoms.size(); ++i) {
            double dmin = 1e30;
            for (size_t j = 0; j < ref_atoms.size(); ++j) {
                if (i == j) continue;
                double d = lat.periodic_dist(ref_atoms[i].x, ref_atoms[i].y, ref_atoms[i].z,
                                             ref_atoms[j].x, ref_atoms[j].y, ref_atoms[j].z);
                if (d > 0.3) dmin = std::min(dmin, d);
            }
            if (dmin < 10.0) nn_hi = std::max(nn_hi, dmin);
        }
        if (nn_hi > 0.5) max_nn_dist = std::min(3.8, std::max(2.5, 1.18 * nn_hi));
    }

    std::vector<double> ref_rmt(ref_atoms.size(), 1.25);
    for (size_t i = 0; i < ref_atoms.size(); ++i) {
        double r_found = r_mt_vec[0];
        for (int t = 0; t < n_types; ++t) {
            if (prep.type_specs[t].z_atomic == ref_atoms[i].z_atomic && !prep.is_emitter_type[t]) {
                r_found = r_mt_vec[t];
                break;
            }
        }
        ref_rmt[i] = r_found;
    }

    double v_mt0_raw = 0.0;
    double rho_int_dft_A3 = 0.0;
    size_t int_count = 0;
    if (!ref_atoms.empty()) {
        int step = (expected_vox > 400000) ? 2 : 1;
        int n_x_samples = (dft.nx + step - 1) / step;
        std::vector<double> part_v(n_x_samples, 0.0);
        std::vector<double> part_rho(n_x_samples, 0.0);
        std::vector<size_t> part_cnt(n_x_samples, 0);

        parallel_for(0, n_x_samples, [&](int sx) {
            int ix = sx * step;
            double f0 = static_cast<double>(ix) / dft.nx;
            double lv = 0.0, lr = 0.0;
            size_t lc = 0;
            for (int iy = 0; iy < dft.ny; iy += step) {
                double f1 = static_cast<double>(iy) / dft.ny;
                for (int iz = 0; iz < dft.nz; iz += step) {
                    double f2 = static_cast<double>(iz) / dft.nz;
                    double rx = dft.origin_A[0] + f0 * dft.cell_A[0][0] + f1 * dft.cell_A[1][0] + f2 * dft.cell_A[2][0];
                    double ry = dft.origin_A[1] + f0 * dft.cell_A[0][1] + f1 * dft.cell_A[1][1] + f2 * dft.cell_A[2][1];
                    double rz = dft.origin_A[2] + f0 * dft.cell_A[0][2] + f1 * dft.cell_A[1][2] + f2 * dft.cell_A[2][2];

                    bool inside_mt = false;
                    double d_min = 1e30;
                    for (size_t ia = 0; ia < ref_atoms.size(); ++ia) {
                        double d = lat.periodic_dist(rx, ry, rz,
                                                     ref_atoms[ia].x, ref_atoms[ia].y, ref_atoms[ia].z);
                        if (d < ref_rmt[ia]) {
                            inside_mt = true;
                            break;
                        }
                        d_min = std::min(d_min, d);
                    }
                    if (!inside_mt && d_min <= max_nn_dist) {
                        size_t vox = (static_cast<size_t>(ix) * dft.ny + iy) * dft.nz + iz;
                        lv += dft.v_tot_eV[vox];
                        if (has_rho) lr += std::max(0.0, dft.rho_A3[vox]);
                        ++lc;
                    }
                }
            }
            part_v[sx] = lv;
            part_rho[sx] = lr;
            part_cnt[sx] = lc;
        }, 1);

        double sum_v = 0.0, sum_r = 0.0;
        for (int sx = 0; sx < n_x_samples; ++sx) {
            sum_v += part_v[sx];
            sum_r += part_rho[sx];
            int_count += part_cnt[sx];
        }
        if (int_count > 0) {
            v_mt0_raw = sum_v / static_cast<double>(int_count);
            if (has_rho) rho_int_dft_A3 = sum_r / static_cast<double>(int_count);
        }
    }
    if (int_count == 0) {
        // Coarse-grid fallback: evaluate spherical average directly on the MT boundary
        double sum_v = 0.0, sum_r = 0.0;
        for (int t = 0; t < n_types; ++t) {
            sum_v += sample_dft_sphere(dft.v_tot_eV, sample_center[t], r_mt_vec[t]);
            if (has_rho) sum_r += std::max(0.0, sample_dft_sphere(dft.rho_A3, sample_center[t], r_mt_vec[t]));
        }
        v_mt0_raw = sum_v / std::max(1, n_types);
        if (has_rho) rho_int_dft_A3 = sum_r / std::max(1, n_types);
    }

    double dft_v0 = v_vac_raw - v_mt0_raw;
    if (dft_updated) {
        *dft_updated = dft;
        dft_updated->z_bar_A = z_bar;
        dft_updated->v_bar_z_eV = v_bar;
        dft_updated->v_mt0_eV = v_mt0_raw;
        dft_updated->v_vac_eV = v_vac_raw;
        dft_updated->v0_eV = dft_v0;
    }

    // 5. Assemble ClusterPotentialData with Level-1 radial shells from 3D DFT + core cusp blend
    // Note: Scattering energy gauge shifts MT zero to 0.0 (unless overridden by cfg.v_mt0_override_eV)
    // and encodes (V_vac - V_MT0) directly in out.v0_eV so compute_k_tilde never double-subtracts V_MT0.
    ClusterPotentialData out;
    out.screening_applied = prep.screening_applied;
    out.v_mt0_eV = cfg.use_v_mt0_override ? cfg.v_mt0_override_eV : 0.0;
    out.v0_eV = (cfg.v0_override_eV >= 0.0) ? cfg.v0_override_eV : dft_v0;
    out.species_pots.resize(n_types);

    const int n_rad = std::max(101, cfg.radial_grid_points);
    const double r_min = std::max(1e-7, cfg.r_min_A);

    for (int t = 0; t < n_types; ++t) {
        auto& pot = out.species_pots[t];
        const auto& sp = prep.type_specs[t];
        const ElementEntry& el = get_element(sp.z_atomic);

        pot.species_id = t;
        pot.z_atomic = sp.z_atomic;
        pot.is_emitter_type = prep.is_emitter_type[t];
        pot.r_mt_A = r_mt_vec[t];
        pot.v_mt0_eV = out.v_mt0_eV;
        pot.bandgap_eV = sp.bandgap_eV;
        pot.density_g_cm3 = (sp.density_g_cm3 > 0.0) ? sp.density_g_cm3 : el.density_g_cm3;
        pot.molar_mass_g = (sp.mass_amu > 0.0) ? sp.mass_amu : el.mass_amu;
        pot.n_valence = (sp.n_valence > 0.0) ? sp.n_valence : el.n_valence;

        pot.r_grid_A.resize(n_rad);
        pot.v_coul_eV.resize(n_rad);
        pot.rho_electron_A3.resize(n_rad);

        double dx_rad = std::log(pot.r_mt_A / r_min) / (n_rad - 1);
        double r_b0 = std::max(0.10, 0.5 * ax_h);
        double r_b1 = std::max(r_b0 + 0.15, 1.5 * ax_h);

        std::vector<double> rho_mat(n_rad), vc_mat(n_rad), vc_dft(n_rad), rho_dft(n_rad);
        parallel_for(0, n_rad, [&](int i) {
            double r = r_min * std::exp(i * dx_rad);
            pot.r_grid_A[i] = r;

            // Core-screened atomic difference when Final-State screening is enabled on emitter
            double drho_hole = eval_single_atom_rho_A3(*self_atoms[t], r) -
                               eval_single_atom_rho_A3(*neutral_atoms[t], r);
            double dvc_hole  = eval_single_atom_vcoul_eV(*self_atoms[t], r) -
                               eval_single_atom_vcoul_eV(*neutral_atoms[t], r);

            rho_mat[i] = std::max(1e-24, eval_rho_mattheiss_A3(t, r) + drho_hole);
            vc_mat[i] = eval_single_atom_vcoul_eV(*self_atoms[t], r);

            double r_samp = std::max(r, std::min(r_b0, 0.5 * pot.r_mt_A));
            double v_ks_sph = sample_dft_sphere(dft.v_tot_eV, sample_center[t], r_samp);
            double r_loc = has_rho ? std::max(1e-24, sample_dft_sphere(dft.rho_A3, sample_center[t], r_samp))
                                   : rho_mat[i];
            rho_dft[i] = std::max(1e-24, r_loc + drho_hole);
            // Strip ground-state DFT LDA XC so compute_phase_shifts can apply HL self-energy without double-counting
            double r_loc_bo = r_loc * BOHR_A * BOHR_A * BOHR_A;
            double v_xc_dft_eV = pz81_lda_xc_ha(r_loc_bo) * HARTREE_EV;
            vc_dft[i] = (v_ks_sph - v_xc_dft_eV) + dvc_hole;
        }, 16);

        // Align core Coulomb reference continuously to DFT shell at anchor radius
        double r_anchor = std::min(std::max(r_b0, 0.25 * pot.r_mt_A), 0.75 * pot.r_mt_A);
        int idx_b = static_cast<int>(std::clamp(std::log(r_anchor / r_min) / dx_rad, 0.0, static_cast<double>(n_rad - 1)));
        double shift_core = vc_dft[idx_b] - vc_mat[idx_b];

        for (int i = 0; i < n_rad; ++i) {
            double r = pot.r_grid_A[i];
            double w = 0.0;
            if (r >= r_b1) w = 1.0;
            else if (r > r_b0) {
                double s = (r - r_b0) / (r_b1 - r_b0);
                w = s * s * s * (10.0 + s * (-15.0 + 6.0 * s)); // C^2 quintic blend
            }
            pot.rho_electron_A3[i] = (1.0 - w) * rho_mat[i] + w * rho_dft[i];
            pot.v_coul_eV[i] = (1.0 - w) * (vc_mat[i] + shift_core) + w * vc_dft[i];
        }

        double v_coul_edge = pot.v_coul_eV.back();
        for (double& v : pot.v_coul_eV) v -= v_coul_edge;

        double rho_edge_A3 = (int_count > 0 && has_rho) ? rho_int_dft_A3 : pot.rho_electron_A3.back();
        double rho_int_bohr = std::max(1e-6, rho_edge_A3 * BOHR_A * BOHR_A * BOHR_A);
        pot.r_s_interstitial = std::cbrt(3.0 / (FOUR_PI * rho_int_bohr));
        double kf_int = std::cbrt(3.0 * PI * PI * rho_int_bohr);
        double ef_est = 0.5 * kf_int * kf_int * HARTREE_EV;
        if (dft.e_fermi_eV != 0.0 && (dft.e_fermi_eV - v_mt0_raw) > 1.0 && (dft.e_fermi_eV - v_mt0_raw) < 30.0) {
            pot.fermi_energy_eV = dft.e_fermi_eV - v_mt0_raw;
        } else {
            pot.fermi_energy_eV = ef_est;
        }

        if (pot.is_emitter_type && prep.type_core_n[t] >= 1) {
            pot.core_n = prep.type_core_n[t];
            pot.core_l = prep.type_core_l[t];
            pot.core_wf_u = extract_core_wavefunction_on_mesh(
                *self_atoms[t], pot.core_n, pot.core_l, pot.r_grid_A);
        }
    }

    out.atom_to_type = std::move(prep.atom_to_type);

    // Compute atom-weighted interstitial Wigner-Seitz radius r_s_avg
    double rs_sum = 0.0;
    if (!out.atom_to_type.empty()) {
        for (int tid : out.atom_to_type) rs_sum += out.species_pots[tid].r_s_interstitial;
        out.r_s_avg = rs_sum / static_cast<double>(out.atom_to_type.size());
    } else {
        for (const auto& sp : out.species_pots) rs_sum += sp.r_s_interstitial;
        out.r_s_avg = rs_sum / std::max(1, n_types);
    }

    return out;
}

ClusterPotentialData build_cluster_potential(const ClusterSpec& cluster,
                                             const InitialStateSpec& init_state,
                                             const PotentialConfig& cfg,
                                             const DftGridData* dft,
                                             StageTimings* timings) {
    auto t0 = std::chrono::steady_clock::now();

    if (dft != nullptr && !dft->empty()) {
        ClusterPotentialData out = extract_muffin_tin_from_dft(*dft, cluster, init_state, cfg, nullptr);
        if (timings) {
            timings->potential_ms = elapsed_ms(t0);
            update_telemetry(timings, false);
        }
        return out;
    }

    const int n_atoms = cluster.n_atoms();
    PreparedTypes prep = prepare_cluster_types_and_geometry(cluster, init_state, cfg);
    const int n_types = static_cast<int>(prep.type_specs.size());

    ClusterPotentialData out;
    out.v0_eV = (cfg.v0_override_eV >= 0.0) ? cfg.v0_override_eV : cluster.V0_eV;
    out.v_mt0_eV = cfg.use_v_mt0_override ? cfg.v_mt0_override_eV : 0.0;
    out.atom_to_type = std::move(prep.atom_to_type);
    out.screening_applied = prep.screening_applied;
    out.species_pots.resize(n_types);

    // Solve/fetch free-atom Kohn-Sham solutions (neutral neighbors + core-hole screened emitters)
    std::vector<const FreeAtomSolution*> neutral_atoms(n_types, nullptr);
    std::vector<const FreeAtomSolution*> self_atoms(n_types, nullptr);
    for (int t = 0; t < n_types; ++t) {
        int z = prep.type_specs[t].z_atomic;
        neutral_atoms[t] = &get_cached_free_atom(z, cfg.scalar_relativistic);
        self_atoms[t] = (prep.type_screening[t] != EmitterScreening::Neutral)
                            ? &get_cached_free_atom(z, cfg.scalar_relativistic,
                                                    prep.type_screening[t],
                                                    prep.type_core_n[t], prep.type_core_l[t])
                            : neutral_atoms[t];
    }

    // Precollect neighbors within mattheiss_cutoff_A once per representative atom so
    // Norman and radial-mesh loops run O(|N_cut|) instead of O(N_atoms) even for 10k+ clusters.
    struct MattheissNeighbor {
        int nb_type;
        double d_bo;
    };
    auto collect_neighbors = [&](int a_rep) -> std::vector<MattheissNeighbor> {
        std::vector<MattheissNeighbor> nbs;
        if (a_rep < 0 || a_rep >= n_atoms) return nbs;
        const auto& center = cluster.atoms[a_rep];
        double cut2 = cfg.mattheiss_cutoff_A * cfg.mattheiss_cutoff_A;
        nbs.reserve(256);
        for (int b = 0; b < n_atoms; ++b) {
            if (b == a_rep) continue;
            double dx = cluster.atoms[b].x - center.x;
            double dy = cluster.atoms[b].y - center.y;
            double dz = cluster.atoms[b].z - center.z;
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= 1e-12 && d2 <= cut2) {
                nbs.push_back({out.atom_to_type[b], std::sqrt(d2) / BOHR_A});
            }
        }
        return nbs;
    };

    // Mattheiss superposition via Lowdin radial expansion using prefiltered neighbor shell
    auto eval_superposed_nbs = [&](int self_type, const std::vector<MattheissNeighbor>& nbs,
                                   double r_A, bool use_self_screened,
                                   double& rho_A3_out, double& v_coul_eV_out) {
        const FreeAtomSolution& self_atom = use_self_screened ? *self_atoms[self_type] : *neutral_atoms[self_type];
        double r_bo = r_A / BOHR_A;
        double rho_bo = (r_bo <= self_atom.r_bohr.front())
                            ? self_atom.rho_bohr.front()
                            : ((r_bo >= self_atom.r_bohr.back())
                                   ? 0.0
                                   : eval_log_grid(self_atom.r_bohr, self_atom.dx, self_atom.rho_bohr, r_bo));
        double vc_ha = (r_bo <= self_atom.r_bohr.front())
                           ? (-static_cast<double>(self_atom.z_atomic) / std::max(r_bo, 1e-12))
                           : ((r_bo >= self_atom.r_bohr.back())
                                  ? 0.0
                                  : eval_log_grid(self_atom.r_bohr, self_atom.dx, self_atom.v_coul_ha, r_bo));

        for (const auto& nb : nbs) {
            double d_bo = nb.d_bo;
            const FreeAtomSolution& nb_atom = *neutral_atoms[nb.nb_type];
            if (r_bo < 1e-4 * d_bo) {
                if (d_bo < nb_atom.r_bohr.back()) {
                    rho_bo += eval_log_grid(nb_atom.r_bohr, nb_atom.dx, nb_atom.rho_bohr, d_bo);
                    vc_ha += eval_log_grid(nb_atom.r_bohr, nb_atom.dx, nb_atom.v_coul_ha, d_bo);
                }
            } else {
                double s_lo = std::abs(d_bo - r_bo);
                double s_hi = d_bo + r_bo;
                if (s_lo < nb_atom.r_bohr.back()) {
                    double F_r_hi = (s_hi >= nb_atom.r_bohr.back())
                                        ? nb_atom.lowdin_F_rho.back()
                                        : eval_log_grid(nb_atom.r_bohr, nb_atom.dx, nb_atom.lowdin_F_rho, s_hi);
                    double F_r_lo = (s_lo <= nb_atom.r_bohr.front())
                                        ? 0.0
                                        : eval_log_grid(nb_atom.r_bohr, nb_atom.dx, nb_atom.lowdin_F_rho, s_lo);
                    rho_bo += (F_r_hi - F_r_lo) / (2.0 * r_bo * d_bo);

                    double F_v_hi = (s_hi >= nb_atom.r_bohr.back())
                                        ? nb_atom.lowdin_F_V.back()
                                        : eval_log_grid(nb_atom.r_bohr, nb_atom.dx, nb_atom.lowdin_F_V, s_hi);
                    double F_v_lo = (s_lo <= nb_atom.r_bohr.front())
                                        ? (-static_cast<double>(nb_atom.z_atomic) * s_lo)
                                        : eval_log_grid(nb_atom.r_bohr, nb_atom.dx, nb_atom.lowdin_F_V, s_lo);
                    vc_ha += (F_v_hi - F_v_lo) / (2.0 * r_bo * d_bo);
                }
            }
        }
        rho_A3_out = rho_bo / (BOHR_A * BOHR_A * BOHR_A);
        v_coul_eV_out = vc_ha * HARTREE_EV;
    };

    // Determine Muffin-Tin radii R_MT over base chemical types (preserves scatterer R_MT under core-hole split)
    std::vector<double> r_mt_base(prep.n_base_types, 1.3);
    for (int bt = 0; bt < prep.n_base_types; ++bt) {
        const ElementEntry& el = get_element(prep.type_specs[bt].z_atomic);
        if (prep.type_specs[bt].r_mt_A > 0.0) {
            r_mt_base[bt] = prep.type_specs[bt].r_mt_A;
            continue;
        }
        if (cfg.mt_rule == MtRadiusRule::Touching) {
            r_mt_base[bt] = el.r_cov_A;
            continue;
        }
        auto base_nbs = collect_neighbors(prep.base_rep_atom[bt]);
        double z_target = static_cast<double>(prep.type_specs[bt].z_atomic);
        double r_lo = std::max(1e-4, cfg.r_min_A);
        double r_hi = std::min(2.8, (prep.base_type_dmin[bt] < 10.0) ? (0.95 * prep.base_type_dmin[bt]) : 2.5);
        constexpr int kNormN = 160;
        double dx_n = std::log(r_hi / r_lo) / (kNormN - 1);
        double q_prev = 0.0, f_prev = 0.0;
        double r_norman = r_hi;
        for (int i = 0; i < kNormN; ++i) {
            double r = r_lo * std::exp(i * dx_n);
            double rho_A3 = 0.0, vc_eV = 0.0;
            eval_superposed_nbs(bt, base_nbs, r, false, rho_A3, vc_eV);
            double f_curr = FOUR_PI * r * r * r * rho_A3;
            double q_curr = (i == 0) ? (FOUR_PI / 3.0 * r * r * r * rho_A3)
                                     : (q_prev + 0.5 * (f_prev + f_curr) * dx_n);
            if (q_curr >= z_target && i > 0) {
                double r_prev = r_lo * std::exp((i - 1) * dx_n);
                double frac = (z_target - q_prev) / std::max(q_curr - q_prev, 1e-12);
                r_norman = r_prev + frac * (r - r_prev);
                break;
            }
            q_prev = q_curr;
            f_prev = f_curr;
        }
        r_mt_base[bt] = std::clamp(r_norman, 0.45, 2.5);
    }
    enforce_non_overlapping_rmt_base(prep, cfg, r_mt_base);
    std::vector<double> r_mt_vec(n_types);
    for (int t = 0; t < n_types; ++t) r_mt_vec[t] = r_mt_base[prep.base_type_of[t]];

    // Build MuffinTinPotential radial grids & core wavefunctions
    const int n_rad = std::max(101, cfg.radial_grid_points);
    const double r_min = std::max(1e-7, cfg.r_min_A);

    for (int t = 0; t < n_types; ++t) {
        auto& pot = out.species_pots[t];
        const auto& sp = prep.type_specs[t];
        const ElementEntry& el = get_element(sp.z_atomic);

        pot.species_id = t;
        pot.z_atomic = sp.z_atomic;
        pot.is_emitter_type = prep.is_emitter_type[t];
        pot.r_mt_A = r_mt_vec[t];
        pot.v_mt0_eV = out.v_mt0_eV;
        pot.bandgap_eV = sp.bandgap_eV;
        pot.density_g_cm3 = (sp.density_g_cm3 > 0.0) ? sp.density_g_cm3 : el.density_g_cm3;
        pot.molar_mass_g = (sp.mass_amu > 0.0) ? sp.mass_amu : el.mass_amu;
        pot.n_valence = (sp.n_valence > 0.0) ? sp.n_valence : el.n_valence;

        pot.r_grid_A.resize(n_rad);
        pot.v_coul_eV.resize(n_rad);
        pot.rho_electron_A3.resize(n_rad);

        auto type_nbs = collect_neighbors(prep.rep_atom[t]);
        double dx_rad = std::log(pot.r_mt_A / r_min) / (n_rad - 1);
        auto fill_grid = [&](int i) {
            double r = r_min * std::exp(i * dx_rad);
            pot.r_grid_A[i] = r;
            eval_superposed_nbs(t, type_nbs, r,
                                (prep.type_screening[t] != EmitterScreening::Neutral),
                                pot.rho_electron_A3[i], pot.v_coul_eV[i]);
        };
        if (static_cast<size_t>(n_rad) * (type_nbs.size() + 1) >= 8192) {
            parallel_for(0, n_rad, fill_grid, 16);
        } else {
            for (int i = 0; i < n_rad; ++i) fill_grid(i);
        }

        double v_coul_edge = pot.v_coul_eV.back();
        for (double& v : pot.v_coul_eV) v -= v_coul_edge;

        double rho_int_bohr = std::max(1e-6, pot.rho_electron_A3.back() * BOHR_A * BOHR_A * BOHR_A);
        pot.r_s_interstitial = std::cbrt(3.0 / (FOUR_PI * rho_int_bohr));
        double kf_int = std::cbrt(3.0 * PI * PI * rho_int_bohr);
        pot.fermi_energy_eV = 0.5 * kf_int * kf_int * HARTREE_EV;

        if (pot.is_emitter_type && prep.type_core_n[t] >= 1) {
            pot.core_n = prep.type_core_n[t];
            pot.core_l = prep.type_core_l[t];
            pot.core_wf_u = extract_core_wavefunction_on_mesh(
                *self_atoms[t], pot.core_n, pot.core_l, pot.r_grid_A);
        }
    }

    double rs_sum = 0.0;
    if (!out.atom_to_type.empty()) {
        for (int tid : out.atom_to_type) rs_sum += out.species_pots[tid].r_s_interstitial;
        out.r_s_avg = rs_sum / static_cast<double>(out.atom_to_type.size());
    } else {
        for (const auto& sp : out.species_pots) rs_sum += sp.r_s_interstitial;
        out.r_s_avg = rs_sum / std::max(1, n_types);
    }

    if (timings) {
        timings->potential_ms = elapsed_ms(t0);
        update_telemetry(timings, false);
    }
    return out;
}

PhaseShiftTable compute_phase_shifts(const ClusterSpec& cluster,
                                     const ClusterPotentialData& pot,
                                     const InitialStateSpec& init_state,
                                     const std::vector<double>& energies_ext_eV,
                                     const PotentialConfig& cfg,
                                     StageTimings* timings) {
    auto t0 = std::chrono::steady_clock::now();
    const int n_energies = static_cast<int>(energies_ext_eV.size());
    const int n_types = static_cast<int>(pot.species_pots.size());
    if (n_types <= 0) {
        throw std::invalid_argument("compute_phase_shifts: pot.species_pots is empty");
    }

    int max_site_lmax = std::max(cfg.l_max, cluster.l_max);
    for (int a = 0; a < cluster.n_atoms(); ++a) {
        max_site_lmax = std::max(max_site_lmax, cluster.atom_lmax(a));
    }
    int l_max = std::clamp(max_site_lmax, 0, kMaxL);

    double v0_base = (cfg.v0_override_eV >= 0.0) ? cfg.v0_override_eV : pot.v0_eV;
    double v_mt0 = cfg.use_v_mt0_override ? cfg.v_mt0_override_eV : pot.v_mt0_eV;

    PhaseShiftTable table;
    table.energies_ext_eV = energies_ext_eV;
    table.n_types = n_types;
    table.l_max = l_max;
    table.v_mt0_eV = v_mt0;
    table.v0_eV = v0_base;
    table.v0_per_energy_eV.assign(n_energies, v0_base);
    table.atom_to_type = pot.atom_to_type;
    table.k_tilde.resize(n_energies);
    table.imfp_A.resize(n_energies);
    table.delta_l.assign(static_cast<size_t>(n_energies) * n_types * (l_max + 1), c64(0.0, 0.0));
    table.radial_dipole_minus.assign(n_energies, c64(0.0, 0.0));
    table.radial_dipole_plus.assign(n_energies, c64(0.0, 0.0));

    if (n_energies == 0) {
        if (timings) {
            timings->phase_shifts_ms = elapsed_ms(t0);
            update_telemetry(timings, false);
        }
        return table;
    }

    // Warm Hedin-Lundqvist table cache before parallel loops
    if (cfg.v0_model == V0Model::HedinLundqvistDynamic ||
        cfg.xc_model == XcModel::HedinLundqvistReal ||
        cfg.xc_model == XcModel::HedinLundqvistComplex ||
        cfg.imfp_model == ImfpModel::HedinLundqvist) {
        (void)HLTableCache::instance();
    }

    // Average material parameters for IMFP
    double avg_z = 0.0, avg_rho = 0.0, avg_M = 0.0, avg_Nv = 0.0, avg_Eg = 0.0;
    if (!pot.atom_to_type.empty()) {
        for (int tid : pot.atom_to_type) {
            const auto& sp = pot.species_pots[tid];
            avg_z += sp.z_atomic;
            avg_rho += sp.density_g_cm3;
            avg_M += sp.molar_mass_g;
            avg_Nv += sp.n_valence;
            avg_Eg += sp.bandgap_eV;
        }
        double inv = 1.0 / static_cast<double>(pot.atom_to_type.size());
        avg_z *= inv; avg_rho *= inv; avg_M *= inv; avg_Nv *= inv; avg_Eg *= inv;
    } else {
        for (const auto& sp : pot.species_pots) {
            avg_z += sp.z_atomic;
            avg_rho += sp.density_g_cm3;
            avg_M += sp.molar_mass_g;
            avg_Nv += sp.n_valence;
            avg_Eg += sp.bandgap_eV;
        }
        double inv = 1.0 / static_cast<double>(n_types);
        avg_z *= inv; avg_rho *= inv; avg_M *= inv; avg_Nv *= inv; avg_Eg *= inv;
    }

    double rs_avg = std::clamp((pot.r_s_avg > 0.1) ? pot.r_s_avg : 2.5, 0.5, 10.0);
    double rho_avg_bo = 3.0 / (FOUR_PI * rs_avg * rs_avg * rs_avg);
    double kf_avg = 1.9191582926775128 / rs_avg;
    double ef_avg_ha = 0.5 * kf_avg * kf_avg;
    double sig_fermi_eV = (cfg.v0_model == V0Model::HedinLundqvistDynamic)
                              ? (HLTableCache::instance().eval(rho_avg_bo, 1.0).real() * HARTREE_EV)
                              : 0.0;

    for (int ie = 0; ie < n_energies; ++ie) {
        double v0_ie = v0_base;
        if (cfg.v0_model == V0Model::HedinLundqvistDynamic) {
            // Quasiparticle real inner potential dispersion via Hedin-Lundqvist (1971):
            //   V0(E) = V0(E_F) - [Re Sigma_HL(E, r_s) - Re Sigma_HL(E_F, r_s)]
            for (int it = 0; it < 3; ++it) {
                double e_eff_ha = std::max(0.1, energies_ext_eV[ie] + v0_ie - v_mt0) / HARTREE_EV;
                double x = std::sqrt(std::max(1.0, e_eff_ha / std::max(ef_avg_ha, 1e-8)));
                double sig_e_eV = HLTableCache::instance().eval(rho_avg_bo, x).real() * HARTREE_EV;
                v0_ie = std::max(0.5, v0_base - (sig_e_eV - sig_fermi_eV));
            }
        }
        table.v0_per_energy_eV[ie] = v0_ie;

        double E_int = energies_ext_eV[ie] + v0_ie;
        double E_eff = std::max(E_int - v_mt0, 0.1);
        double imfp = compute_imfp(cfg.imfp_model, E_eff, static_cast<int>(std::llround(avg_z)),
                                   avg_rho, avg_M, avg_Nv, avg_Eg, cfg.imfp_override_A);
        table.imfp_A[ie] = imfp;
        table.k_tilde[ie] = compute_k_tilde(energies_ext_eV[ie], v0_ie, v_mt0, imfp);
    }

    // Dispatch GPU phase-shift integration only when batch size amortizes CUDA setup
    // and host-to-device radial/HL transfer (~198 ms vs ~1-2 ms single-energy CPU).
    // Python Simulation and benchmarks propagate device="gpu" into PotentialConfig even on
    // single-energy solves (n_et <= 4, total_tasks < 256), so require batch parallelism or
    // explicit KORRINGA_FORCE_GPU_PHASES override before invoking CUDA.
    const int n_et = n_energies * n_types;
    const int n_l = l_max + 1;
    const int total_tasks = n_et * n_l;
    const char* force_env = std::getenv("KORRINGA_FORCE_GPU_PHASES");
    const bool force_gpu_phases =
        (force_env != nullptr && force_env[0] != '\0' && std::strcmp(force_env, "0") != 0 &&
         std::strcmp(force_env, "false") != 0 && std::strcmp(force_env, "FALSE") != 0);
    const bool large_auto_batch = (cfg.device == DeviceMode::Auto) && (n_et >= 16 && total_tasks >= 256);
    const bool worth_gpu_mode   = (cfg.device == DeviceMode::GPU) && (n_et >= 8 || total_tasks >= 256);
    const CudaBackendOps* gpu_ops = get_cuda_backend();
    const bool try_gpu = (cfg.device != DeviceMode::CPU) &&
                         (force_gpu_phases || large_auto_batch || worth_gpu_mode) &&
                         cuda_available() &&
                         gpu_ops != nullptr &&
                         gpu_ops->compute_phase_shifts_gpu != nullptr;
    if (try_gpu) {
        PotentialConfig gpu_cfg = cfg;
        if (force_gpu_phases) gpu_cfg.device = DeviceMode::GPU;
        if (gpu_ops->compute_phase_shifts_gpu(cluster, pot, init_state, energies_ext_eV, gpu_cfg, table)) {
            if (timings) {
                timings->phase_shifts_ms = elapsed_ms(t0);
                update_telemetry(timings, true);
            }
            return table;
        }
    }

    // Validate radial grids & select primary emitter type for core radial dipole
    const int n_rad = static_cast<int>(pot.species_pots[0].r_grid_A.size());
    for (int t = 1; t < n_types; ++t) {
        if (static_cast<int>(pot.species_pots[t].r_grid_A.size()) != n_rad) {
            throw std::invalid_argument("compute_phase_shifts: species radial grids must have equal size");
        }
    }

    int primary_emit_atom = cluster.emitter_index;
    if (!init_state.coherent_terms.empty()) {
        primary_emit_atom = init_state.coherent_terms[0].atom_index;
    } else if (!init_state.emitter_indices.empty()) {
        primary_emit_atom = init_state.emitter_indices[0];
    }
    int emitter_type = 0;
    if (primary_emit_atom >= 0 && primary_emit_atom < static_cast<int>(pot.atom_to_type.size())) {
        emitter_type = pot.atom_to_type[primary_emit_atom];
    } else {
        for (int t = 0; t < n_types; ++t) {
            if (pot.species_pots[t].is_emitter_type) {
                emitter_type = t;
                break;
            }
        }
    }

    std::vector<double> core_u;
    if (pot.species_pots[emitter_type].core_n == init_state.n_core &&
        pot.species_pots[emitter_type].core_l == init_state.l_core &&
        static_cast<int>(pot.species_pots[emitter_type].core_wf_u.size()) == n_rad) {
        core_u = pot.species_pots[emitter_type].core_wf_u;
    } else if (init_state.n_core >= 1) {
        EmitterScreening scr = resolve_effective_screening(init_state, cfg);
        const auto& fa = get_cached_free_atom(pot.species_pots[emitter_type].z_atomic,
                                              cfg.scalar_relativistic, scr,
                                              init_state.n_core, init_state.l_core);
        core_u = extract_core_wavefunction_on_mesh(fa, init_state.n_core, init_state.l_core,
                                                   pot.species_pots[emitter_type].r_grid_A);
    } else {
        core_u.assign(n_rad, 0.0);
    }

    std::vector<c64> G0_rad(static_cast<size_t>(n_et) * n_rad);
    std::vector<double> M_re(static_cast<size_t>(n_et) * n_rad, 1.0);
    std::vector<double> M_x_over_M(static_cast<size_t>(n_et) * n_rad, 0.0);
    std::vector<c64> k_match_arr(n_et);
    std::vector<int> et_to_type(n_et);
    std::vector<double> dx_arr(n_types);
    std::vector<double> r_mt_arr(n_types);

    for (int t = 0; t < n_types; ++t) {
        const auto& sp = pot.species_pots[t];
        r_mt_arr[t] = sp.r_mt_A;
        dx_arr[t] = std::log(sp.r_mt_A / sp.r_grid_A.front()) / (n_rad - 1);
    }

    auto build_radial_pot = [&](int et) {
        int ie = et / n_types;
        int t = et % n_types;
        et_to_type[et] = t;
        const auto& sp = pot.species_pots[t];
        double dx = dx_arr[t];
        double v0_ie = table.effective_v0(ie);
        double E_eff_eV = std::max(energies_ext_eV[ie] + v0_ie - v_mt0, 0.1);
        double E_eff_ha = E_eff_eV / HARTREE_EV;
        double Ef_int_ha = sp.fermi_energy_eV / HARTREE_EV;

        double m_ext = cfg.scalar_relativistic ? (1.0 + kHalfAlpha2 * E_eff_ha) : 1.0;
        double kr_match = std::sqrt(m_ext * E_eff_ha / HBAR2_2ME * HARTREE_EV);
        k_match_arr[et] = c64(kr_match, 0.0);

        std::vector<double> V_re(n_rad), V_im(n_rad, 0.0), U_re(n_rad);
        double rho_edge_bo = std::max(1e-12, sp.rho_electron_A3.back() * BOHR_A * BOHR_A * BOHR_A);

        auto eval_xc_at = [&](double rho_bo) -> c64 {
            if (cfg.xc_model == XcModel::XAlpha) {
                return c64(xalpha_xc_ha(rho_bo, 0.7) * HARTREE_EV, 0.0);
            }
            if (cfg.xc_model == XcModel::SlaterLDA) {
                return c64(pz81_lda_xc_ha(rho_bo) * HARTREE_EV, 0.0);
            }
            double kf = 1.9191582926775128 / std::cbrt(3.0 / (FOUR_PI * std::max(rho_bo, 1e-24)));
            double Ef_loc = 0.5 * kf * kf;
            double x_sq = 1.0 + (E_eff_ha - Ef_int_ha) / std::max(Ef_loc, 1e-8);
            double x = std::sqrt(std::max(1.0, x_sq));
            c64 sig_ha = HLTableCache::instance().eval(rho_bo, x);
            if (cfg.xc_model == XcModel::HedinLundqvistReal) sig_ha = c64(sig_ha.real(), 0.0);
            return sig_ha * HARTREE_EV;
        };

        c64 xc_edge = eval_xc_at(rho_edge_bo);
        for (int i = 0; i < n_rad; ++i) {
            double rho_bo = std::max(1e-24, sp.rho_electron_A3[i] * BOHR_A * BOHR_A * BOHR_A);
            c64 xc = eval_xc_at(rho_bo);
            V_re[i] = sp.v_coul_eV[i] + (xc.real() - xc_edge.real());
            // Keep Im(V) <= 0 everywhere for strict passivity Im(delta_l) >= 0 (|S_l| <= 1)
            V_im[i] = std::min(0.0, xc.imag());
            U_re[i] = sp.r_grid_A[i] * V_re[i];
        }

        std::vector<double> U_x, U_xx;
        if (cfg.scalar_relativistic) {
            deriv5_uniform(U_re, dx, U_x, U_xx);
        }

        size_t base = static_cast<size_t>(et) * n_rad;
        for (int i = 0; i < n_rad; ++i) {
            double r = sp.r_grid_A[i];
            c64 V_minus_E(V_re[i] - E_eff_eV, V_im[i]);
            if (cfg.scalar_relativistic) {
                double e_minus_v_ha = (E_eff_eV - V_re[i]) / HARTREE_EV;
                double m_r = std::max(0.05, 1.0 + kHalfAlpha2 * e_minus_v_ha);
                double mx = -kHalfAlpha2 * (U_x[i] - U_re[i]) / (r * HARTREE_EV);
                double mxx = -kHalfAlpha2 * (U_xx[i] - 2.0 * U_x[i] + U_re[i]) / (r * HARTREE_EV);
                double ratio = mx / m_r;
                double rel_corr = -0.5 * (mx + mxx) / m_r + 0.75 * ratio * ratio;

                M_re[base + i] = m_r;
                M_x_over_M[base + i] = ratio;
                c64 M_c(m_r, -kHalfAlpha2 * (V_im[i] / HARTREE_EV));
                c64 prod = M_c * V_minus_E * (r * r / HBAR2_2ME);
                G0_rad[base + i] = c64(prod.real() + rel_corr, prod.imag());
            } else {
                M_re[base + i] = 1.0;
                M_x_over_M[base + i] = 0.0;
                G0_rad[base + i] = V_minus_E * (r * r / HBAR2_2ME);
            }
        }
    };

    if (n_et >= 8) {
        parallel_for(0, n_et, build_radial_pot, 1);
    } else {
        for (int et = 0; et < n_et; ++et) build_radial_pot(et);
    }

    std::vector<c64> j_tab(static_cast<size_t>(n_et) * n_l);
    std::vector<c64> y_tab(static_cast<size_t>(n_et) * n_l);
    std::vector<c64> jp_tab(static_cast<size_t>(n_et) * n_l);
    std::vector<c64> yp_tab(static_cast<size_t>(n_et) * n_l);

    auto build_bessel = [&](int et) {
        int t = et_to_type[et];
        c64 z = k_match_arr[et] * r_mt_arr[t];
        size_t off = static_cast<size_t>(et) * n_l;
        math::sph_bessel_jy_deriv_array(l_max, z,
                                        j_tab.data() + off, y_tab.data() + off,
                                        jp_tab.data() + off, yp_tab.data() + off);
    };
    if (n_et >= 8) {
        parallel_for(0, n_et, build_bessel, 1);
    } else {
        for (int et = 0; et < n_et; ++et) build_bessel(et);
    }

    auto solve_tid = [&](int tid) {
        int l = tid % n_l;
        int rem = tid / n_l;
        int t = rem % n_types;
        int ie = rem / n_types;
        int et = ie * n_types + t;

        size_t rad_off = static_cast<size_t>(et) * n_rad;
        size_t bessel_idx = static_cast<size_t>(et) * n_l + l;

        bool is_minus = (t == emitter_type && init_state.l_core >= 1 && l == init_state.l_core - 1);
        bool is_plus  = (t == emitter_type && l == init_state.l_core + 1);

        c64 delta(0.0, 0.0), dip(0.0, 0.0);
        numerov_solve_single(
            n_rad, l, dx_arr[t],
            pot.species_pots[t].r_grid_A.data(),
            G0_rad.data() + rad_off,
            M_x_over_M.data() + rad_off,
            M_re.data() + rad_off,
            k_match_arr[et],
            r_mt_arr[t],
            j_tab[bessel_idx], y_tab[bessel_idx], jp_tab[bessel_idx], yp_tab[bessel_idx],
            (is_minus || is_plus),
            core_u.data(),
            delta, dip);

        table.delta_l[tid] = delta;
        if (is_minus) table.radial_dipole_minus[ie] = dip;
        if (is_plus)  table.radial_dipole_plus[ie] = dip;
    };

    if (total_tasks >= 64) {
        parallel_for(0, total_tasks, solve_tid, 1);
    } else {
        for (int tid = 0; tid < total_tasks; ++tid) solve_tid(tid);
    }

    if (timings) {
        timings->phase_shifts_ms = elapsed_ms(t0);
        update_telemetry(timings, false);
    }
    return table;
}

TMatrixTable compute_tmatrix(const PhaseShiftTable& phases,
                             const ClusterSpec& cluster,
                             const PotentialConfig& cfg,
                             double temperature_K,
                             bool thermal_enabled,
                             StageTimings* timings) {
    auto t0 = std::chrono::steady_clock::now();
    validate_tmatrix_norm_mode(phases.norm_mode);
    const int n_energies = phases.n_energies();
    const int n_phase_types = phases.n_types;
    const int l_max = phases.l_max;
    const int n_l = l_max + 1;
    const int n_atoms = cluster.n_atoms();

    // Binding-agnostic array-length validation (protects mutable Python/nanobind structs)
    if (n_energies < 0 || n_phase_types < 0 || l_max < 0) {
        throw std::invalid_argument(
            "compute_tmatrix: invalid negative dimensions in PhaseShiftTable (n_energies/n_types/l_max)");
    }
    if (n_energies > 0) {
        if (phases.k_tilde.size() != static_cast<size_t>(n_energies)) {
            throw std::invalid_argument(
                "compute_tmatrix: phases.k_tilde length does not match energies_ext_eV");
        }
        if (!phases.v0_per_energy_eV.empty() &&
            phases.v0_per_energy_eV.size() != static_cast<size_t>(n_energies)) {
            throw std::invalid_argument(
                "compute_tmatrix: phases.v0_per_energy_eV length does not match energies_ext_eV");
        }
        if (!phases.imfp_A.empty() &&
            phases.imfp_A.size() != static_cast<size_t>(n_energies)) {
            throw std::invalid_argument(
                "compute_tmatrix: phases.imfp_A length does not match energies_ext_eV");
        }
        if (!phases.radial_dipole_minus.empty() &&
            phases.radial_dipole_minus.size() != static_cast<size_t>(n_energies)) {
            throw std::invalid_argument(
                "compute_tmatrix: phases.radial_dipole_minus length does not match energies_ext_eV");
        }
        if (!phases.radial_dipole_plus.empty() &&
            phases.radial_dipole_plus.size() != static_cast<size_t>(n_energies)) {
            throw std::invalid_argument(
                "compute_tmatrix: phases.radial_dipole_plus length does not match energies_ext_eV");
        }
        if (n_phase_types > 0) {
            const size_t expected_delta =
                static_cast<size_t>(n_energies) * static_cast<size_t>(n_phase_types) * static_cast<size_t>(n_l);
            if (phases.delta_l.size() != expected_delta) {
                throw std::invalid_argument(
                    "compute_tmatrix: phases.delta_l length does not match n_energies * n_types * (l_max + 1)");
            }
        }
    }

    TMatrixTable tmat;
    tmat.energies_ext_eV = phases.energies_ext_eV;
    tmat.temperature_K = temperature_K;
    tmat.l_max = l_max;
    tmat.v_mt0_eV = phases.v_mt0_eV;
    tmat.v0_eV = phases.v0_eV;
    tmat.v0_per_energy_eV = phases.v0_per_energy_eV;
    tmat.k_tilde = phases.k_tilde;
    tmat.imfp_A = phases.imfp_A;
    tmat.radial_dipole_minus = phases.radial_dipole_minus;
    tmat.radial_dipole_plus = phases.radial_dipole_plus;
    tmat.has_radial = phases.has_radial;
    tmat.t_basis = phases.t_basis;
    tmat.norm_mode = phases.norm_mode;
    tmat.tmatrix_symmetry = phases.tmatrix_symmetry;

    const bool use_tmat_thermal =
        thermal_enabled &&
        (cfg.thermal_model != ThermalModel::Static) &&
        (cfg.thermal_model != ThermalModel::CorrelatedDebyeEdge);

    // Group atoms sharing identical (phase_type, <u^2>_3D)
    auto resolve_u2 = [&](int a, int ptype) -> double {
        if (!use_tmat_thermal) return 0.0;
        if (a >= 0 && a < n_atoms && cluster.atoms[a].u2_3d_A2 >= 0.0) {
            return cluster.atoms[a].u2_3d_A2;
        }
        double mass = 0.0;
        double theta_bulk = 0.0;
        int sid = (a >= 0 && a < n_atoms) ? cluster.atoms[a].species_id : ptype;
        if (sid >= 0 && sid < static_cast<int>(cluster.species.size())) {
            const auto& sp = cluster.species[sid];
            if (sp.u2_3d_A2 >= 0.0) return sp.u2_3d_A2;
            const ElementEntry& el = get_element(sp.z_atomic);
            mass = (sp.mass_amu > 0.0) ? sp.mass_amu : el.mass_amu;
            theta_bulk = (sp.debye_temp_K > 0.0) ? sp.debye_temp_K : el.debye_temp_K;
        } else if (a >= 0 && a < n_atoms) {
            const ElementEntry& el = get_element(cluster.atoms[a].z_atomic);
            mass = el.mass_amu;
            theta_bulk = el.debye_temp_K;
        } else {
            return 0.0;
        }

        if (cfg.thermal_model == ThermalModel::BrouderEinstein) {
            double theta_e = (cfg.einstein_temp_K > 0.0)
                                 ? cfg.einstein_temp_K
                                 : (theta_bulk / std::sqrt(3.0));
            return compute_einstein_u2_3d(mass, theta_e, temperature_K, cfg.include_zpm);
        }
        if (cfg.thermal_model == ThermalModel::SurfaceDebyeBrouder) {
            double depth = (a >= 0 && a < n_atoms && cluster.z_surf > cluster.atoms[a].z)
                               ? (cluster.z_surf - cluster.atoms[a].z)
                               : 0.0;
            double lambda_s = std::max(cfg.surface_decay_length_A, 1e-6);
            double ratio = std::clamp(cfg.surface_debye_ratio, 0.1, 2.0);
            double theta_z = theta_bulk * (1.0 - (1.0 - ratio) * std::exp(-depth / lambda_s));
            return compute_debye_u2_3d(mass, theta_z, temperature_K, cfg.include_zpm);
        }
        return compute_debye_u2_3d(mass, theta_bulk, temperature_K, cfg.include_zpm);
    };

    std::vector<int> atom_ptype(n_atoms, 0);
    for (int a = 0; a < n_atoms; ++a) {
        if (a < static_cast<int>(phases.atom_to_type.size())) {
            atom_ptype[a] = std::clamp(phases.atom_to_type[a], 0, std::max(0, n_phase_types - 1));
        } else if (cluster.atoms[a].species_id >= 0 &&
                   cluster.atoms[a].species_id < n_phase_types) {
            atom_ptype[a] = cluster.atoms[a].species_id;
        }
    }

    std::vector<int> type_to_phase;
    if (n_atoms == 0) {
        tmat.n_types = n_phase_types;
        tmat.u2_3d_A2.assign(n_phase_types, 0.0);
        type_to_phase.resize(n_phase_types);
        for (int t = 0; t < n_phase_types; ++t) {
            type_to_phase[t] = t;
            tmat.u2_3d_A2[t] = resolve_u2(-1, t);
        }
    } else {
        tmat.atom_to_type.resize(n_atoms);
        for (int a = 0; a < n_atoms; ++a) {
            int pt = atom_ptype[a];
            double u2 = resolve_u2(a, pt);
            int matched = -1;
            for (int t = 0; t < static_cast<int>(type_to_phase.size()); ++t) {
                if (type_to_phase[t] == pt && std::abs(tmat.u2_3d_A2[t] - u2) <= 1e-12) {
                    matched = t;
                    break;
                }
            }
            if (matched < 0) {
                matched = static_cast<int>(type_to_phase.size());
                type_to_phase.push_back(pt);
                tmat.u2_3d_A2.push_back(u2);
            }
            tmat.atom_to_type[a] = matched;
        }
        tmat.n_types = static_cast<int>(type_to_phase.size());
    }

    const int n_out_types = tmat.n_types;
    const size_t n_bare_total = static_cast<size_t>(n_energies) * n_phase_types * n_l;
    const size_t n_out_total  = static_cast<size_t>(n_energies) * n_out_types * n_l;
    tmat.t_bare.resize(n_out_total);
    tmat.t_thermal.resize(n_out_total);

    if (n_energies == 0 || n_out_types == 0) {
        if (timings) {
            timings->tmatrix_ms = elapsed_ms(t0);
            update_telemetry(timings, false);
        }
        return tmat;
    }

    bool used_gpu = false;
    bool any_nonzero_u2 = false;
    if (use_tmat_thermal) {
        for (double u2 : tmat.u2_3d_A2) {
            if (u2 > 0.0) { any_nonzero_u2 = true; break; }
        }
    }

    const CudaBackendOps* gpu_ops = get_cuda_backend();
    bool try_gpu = any_nonzero_u2 &&
                   (cfg.device != DeviceMode::CPU) &&
                   ((cfg.device == DeviceMode::GPU) || (n_out_total >= 4096)) &&
                   cuda_available() &&
                   gpu_ops != nullptr &&
                   gpu_ops->compute_tmatrix_gpu != nullptr;

    if (try_gpu && gpu_ops->compute_tmatrix_gpu(phases, cluster, temperature_K, use_tmat_thermal, tmat)) {
        used_gpu = true;
        if (tmat.v0_per_energy_eV.empty()) {
            tmat.v0_per_energy_eV = phases.v0_per_energy_eV;
        }
    } else {
        // Compute bare dimensionless T-matrix t_l = i * exp(i * delta_l) * sin(delta_l) = 0.5*(exp(2i*delta_l)-1)
        std::vector<c64> t_bare_phase(n_bare_total);
        if (n_bare_total > 1024) {
            parallel_for(0, static_cast<int>(n_bare_total), [&](int i) {
                t_bare_phase[i] = delta_to_t(phases.delta_l[i]);
            }, 64);
        } else {
            for (size_t i = 0; i < n_bare_total; ++i) {
                t_bare_phase[i] = delta_to_t(phases.delta_l[i]);
            }
        }

        for (int ie = 0; ie < n_energies; ++ie) {
            for (int t = 0; t < n_out_types; ++t) {
                int pt = type_to_phase[t];
                const c64* src = t_bare_phase.data() + static_cast<size_t>(ie * n_phase_types + pt) * n_l;
                c64* dst = tmat.t_bare.data() + static_cast<size_t>(ie * n_out_types + t) * n_l;
                std::copy(src, src + n_l, dst);
            }
        }

        if (!use_tmat_thermal || !any_nonzero_u2) {
            tmat.t_thermal = tmat.t_bare;
        } else {
            // Brouder (1988) / Pendry Debye-Waller thermal T-matrix renormalization:
            //   alpha_T = (1/3) * k_r^2 * <u^2>_3D = k_r^2 * <u_1D^2>
            const int lp_max = 2 * l_max;
            const int n_et = n_energies * n_out_types;
            std::vector<double> alpha_arr(n_et);
            for (int ie = 0; ie < n_energies; ++ie) {
                double kr = phases.k_tilde[ie].real();
                double kr2 = kr * kr;
                for (int t = 0; t < n_out_types; ++t) {
                    alpha_arr[ie * n_out_types + t] = (1.0 / 3.0) * kr2 * tmat.u2_3d_A2[t];
                }
            }

            auto w3j_sq_ptr = get_cached_w3j_sq(l_max);
            const std::vector<double>& w3j_sq = *w3j_sq_ptr;
            std::vector<double> g_scaled;
            math::eval_mod_bessel_scaled_batch(lp_max, alpha_arr, g_scaled);

            auto eval_tm_row = [&](int tid) {
                int l = tid % n_l;
                int rem = tid / n_l;
                int itype = rem % n_out_types;
                int ie = rem / n_out_types;

                int ptype = type_to_phase[itype];
                const c64* t_in = t_bare_phase.data() + static_cast<size_t>(ie * n_phase_types + ptype) * n_l;
                const double* g_row = g_scaled.data() + static_cast<size_t>(ie * n_out_types + itype) * (lp_max + 1);
                const double* w_l = w3j_sq.data() + static_cast<size_t>(l) * n_l * (lp_max + 1);

                c64 sum(0.0, 0.0);
                for (int lpp = 0; lpp <= l_max; ++lpp) {
                    c64 tlpp = t_in[lpp] * static_cast<double>(2 * lpp + 1);
                    int lp_min = (l > lpp) ? (l - lpp) : (lpp - l);
                    int lp_hi = std::min(l + lpp, lp_max);
                    const double* w_row = w_l + static_cast<size_t>(lpp) * (lp_max + 1);
                    double weight = 0.0;
                    for (int lp = lp_min; lp <= lp_hi; lp += 2) {
                        weight += static_cast<double>(2 * lp + 1) * g_row[lp] * w_row[lp];
                    }
                    sum += tlpp * weight;
                }
                tmat.t_thermal[tid] = sum;
            };

            if (n_out_total >= 512) {
                parallel_for(0, static_cast<int>(n_out_total), eval_tm_row, 8);
            } else {
                for (int tid = 0; tid < static_cast<int>(n_out_total); ++tid) eval_tm_row(tid);
            }
        }
    }

    // Adaptive per-site l_max truncation and certified Frobenius tail bound
    if (n_atoms > 0 && (cfg.adaptive_lmax || !cluster.is_uniform_lmax())) {
        tmat.per_atom_lmax.resize(static_cast<size_t>(n_energies) * n_atoms);
        tmat.tail_t_norm.resize(static_cast<size_t>(n_energies) * n_atoms);

        for (int ie = 0; ie < n_energies; ++ie) {
            std::vector<int> type_leff(n_out_types, l_max);
            std::vector<double> type_tail(n_out_types, 0.0);

            if (cfg.adaptive_lmax) {
                for (int t = 0; t < n_out_types; ++t) {
                    const c64* row = &tmat.t_at(ie, t, 0, thermal_enabled);
                    type_leff[t] = compute_adaptive_lmax_for_t(
                        row, l_max, cfg.l_max_min, cfg.lmax_trunc_eps, type_tail[t]);
                }
            }

            for (int a = 0; a < n_atoms; ++a) {
                int t = (a < static_cast<int>(tmat.atom_to_type.size())) ? tmat.atom_to_type[a] : 0;
                int cap_l = cluster.atom_lmax(a);
                cap_l = std::clamp(cap_l, 0, l_max);

                if (cfg.adaptive_lmax) {
                    if (cap_l >= type_leff[t]) {
                        tmat.per_atom_lmax[static_cast<size_t>(ie) * n_atoms + a] = type_leff[t];
                        tmat.tail_t_norm[static_cast<size_t>(ie) * n_atoms + a] = type_tail[t];
                    } else {
                        const c64* row = &tmat.t_at(ie, t, 0, thermal_enabled);
                        double tail_sq = 0.0;
                        for (int l = cap_l + 1; l <= l_max; ++l) {
                            tail_sq += static_cast<double>(2 * l + 1) * std::norm(row[l]);
                        }
                        tmat.per_atom_lmax[static_cast<size_t>(ie) * n_atoms + a] = cap_l;
                        tmat.tail_t_norm[static_cast<size_t>(ie) * n_atoms + a] = std::sqrt(tail_sq);
                    }
                } else {
                    const c64* row = &tmat.t_at(ie, t, 0, thermal_enabled);
                    double tail_sq = 0.0;
                    for (int l = cap_l + 1; l <= l_max; ++l) {
                        tail_sq += static_cast<double>(2 * l + 1) * std::norm(row[l]);
                    }
                    tmat.per_atom_lmax[static_cast<size_t>(ie) * n_atoms + a] = cap_l;
                    tmat.tail_t_norm[static_cast<size_t>(ie) * n_atoms + a] = std::sqrt(tail_sq);
                }
            }
        }
    }

    if (timings) {
        timings->tmatrix_ms = elapsed_ms(t0);
        update_telemetry(timings, used_gpu);
    }
    return tmat;
}

std::vector<double> compute_bessel_balance_weights(c64 k_tilde,
                                                   const std::vector<double>& r_b_A,
                                                   int l_max) {
    if (l_max < 0) {
        throw std::invalid_argument("compute_bessel_balance_weights: l_max must be >= 0");
    }
    if (!std::isfinite(k_tilde.real()) || !std::isfinite(k_tilde.imag())) {
        throw std::invalid_argument("compute_bessel_balance_weights: k_tilde must be finite");
    }
    const int n_sites = static_cast<int>(r_b_A.size());
    const int n_l = l_max + 1;
    std::vector<double> weights(static_cast<size_t>(n_sites) * n_l, 1.0);
    if (n_sites == 0) return weights;

    const double k_abs = std::hypot(k_tilde.real(), k_tilde.imag());
    std::vector<c64> j_arr(static_cast<size_t>(n_l));
    std::vector<c64> jp_arr(static_cast<size_t>(n_l));

    for (int i = 0; i < n_sites; ++i) {
        const double r_b = r_b_A[static_cast<size_t>(i)];
        if (!std::isfinite(r_b) || r_b < 0.0) {
            throw std::invalid_argument(
                "compute_bessel_balance_weights: r_b_A entries must be finite and >= 0");
        }
        const double x_i = std::max(k_abs * r_b, 1e-4);
        math::sph_bessel_jy_deriv_array(
            l_max, c64(x_i, 0.0), j_arr.data(), nullptr, jp_arr.data(), nullptr);
        const size_t base = static_cast<size_t>(i) * n_l;
        for (int l = 0; l <= l_max; ++l) {
            const double c = x_i / static_cast<double>(l + 1);
            const double env = std::norm(j_arr[static_cast<size_t>(l)]) +
                               c * c * std::norm(jp_arr[static_cast<size_t>(l)]) + 1e-300;
            weights[base + static_cast<size_t>(l)] = std::sqrt(env);
        }
    }
    return weights;
}

std::vector<double> apply_bessel_balancing(TMatrixTable& tmat,
                                           const std::vector<double>& r_b_A) {
    validate_tmatrix_norm_mode(tmat.norm_mode);
    const int n_energies = tmat.n_energies();
    const int n_types = tmat.n_types;
    const int l_max = tmat.l_max;
    if (n_energies <= 0 || n_types <= 0 || l_max < 0 || r_b_A.empty()) {
        return {};
    }
    if (static_cast<int>(tmat.k_tilde.size()) < n_energies) {
        throw std::invalid_argument("apply_bessel_balancing: k_tilde size mismatch");
    }

    std::vector<double> type_rb(static_cast<size_t>(n_types), -1.0);
    if (static_cast<int>(r_b_A.size()) == n_types) {
        type_rb = r_b_A;
    } else if (!tmat.atom_to_type.empty() &&
               r_b_A.size() == tmat.atom_to_type.size()) {
        for (size_t a = 0; a < tmat.atom_to_type.size(); ++a) {
            const int it = tmat.atom_to_type[a];
            if (it >= 0 && it < n_types && type_rb[static_cast<size_t>(it)] < 0.0) {
                type_rb[static_cast<size_t>(it)] = r_b_A[a];
            }
        }
        for (int t = 0; t < n_types; ++t) {
            if (type_rb[static_cast<size_t>(t)] < 0.0) {
                type_rb[static_cast<size_t>(t)] = r_b_A[0];
            }
        }
    } else if (r_b_A.size() == 1) {
        std::fill(type_rb.begin(), type_rb.end(), r_b_A[0]);
    } else {
        throw std::invalid_argument(
            "apply_bessel_balancing: r_b_A size does not match n_types or atom_to_type");
    }

    const int n_l = l_max + 1;
    std::vector<double> all_weights(static_cast<size_t>(n_energies) * n_types * n_l, 1.0);
    for (int ie = 0; ie < n_energies; ++ie) {
        std::vector<double> w =
            compute_bessel_balance_weights(tmat.k_tilde[static_cast<size_t>(ie)], type_rb, l_max);
        const size_t e_off = static_cast<size_t>(ie) * n_types * n_l;
        std::copy(w.begin(), w.end(), all_weights.begin() + static_cast<std::ptrdiff_t>(e_off));

        for (int t = 0; t < n_types; ++t) {
            for (int l = 0; l <= l_max; ++l) {
                const double dl = w[static_cast<size_t>(t) * n_l + l];
                const double inv_dl2 = 1.0 / (dl * dl);
                const size_t idx = e_off + static_cast<size_t>(t) * n_l + l;
                if (idx < tmat.t_bare.size()) tmat.t_bare[idx] *= inv_dl2;
                if (idx < tmat.t_thermal.size()) tmat.t_thermal[idx] *= inv_dl2;
            }
        }
    }
    return all_weights;
}

// ============================================================================
// External Reference Phase-Shift Parsers (PHAGEN & EDAC)
// ============================================================================
PhaseShiftTable parse_phagen_file(const std::string& path, int l_max_target) {
    namespace fs = std::filesystem;
    fs::path p(path);
    fs::path tl_path = p;
    if (fs::is_directory(p)) {
        tl_path = p / "tmatrix.tl";
    }
    if (!fs::exists(tl_path)) {
        throw std::runtime_error("parse_phagen_file: file not found: " + tl_path.string());
    }

    std::ifstream ifs(tl_path);
    if (!ifs.is_open()) {
        throw std::runtime_error("parse_phagen_file: failed to open " + tl_path.string());
    }

    std::vector<std::string> lines;
    std::string ln;
    while (std::getline(ifs, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (!split_ws(ln).empty()) {
            lines.push_back(ln);
        }
    }
    if (lines.empty()) {
        throw std::runtime_error("parse_phagen_file: empty tmatrix.tl file: " + tl_path.string());
    }

    struct BlockData {
        c64 k_tilde;
        std::vector<std::vector<c64>> deltas_per_atom;
    };
    std::vector<BlockData> blocks;

    size_t idx = 0;
    int max_file_lmax = 0;
    int n_types = -1;
    int expected_ne = -1;
    bool has_phagen_hdr = false;

    // Detect standard PHAGEN 5-int header: NAT1 NE1 ITL IPOTC LMAX_MODE
    {
        int n_int_lines = 0;
        while (idx + static_cast<size_t>(n_int_lines) < lines.size()) {
            const std::string& cur = lines[idx + static_cast<size_t>(n_int_lines)];
            if (cur.find("ATOM") != std::string::npos || cur.find("---") != std::string::npos) break;
            if (!is_all_integers(split_ws(cur))) break;
            ++n_int_lines;
        }
        if (n_int_lines >= 2) {
            auto hdr0 = split_ws(lines[0]);
            if (hdr0.size() == 5) {
                int nat_hdr = std::stoi(hdr0[0]);
                int ne_hdr  = std::stoi(hdr0[1]);
                if (nat_hdr >= 1 && ne_hdr >= 1 && (1 + (nat_hdr + 3) / 4 == n_int_lines)) {
                    has_phagen_hdr = true;
                    n_types = nat_hdr;
                    expected_ne = ne_hdr;
                    idx = 1;
                }
            }
        }
    }

    while (idx < lines.size()) {
        if (expected_ne > 0 && static_cast<int>(blocks.size()) >= expected_ne) {
            break;
        }
        std::vector<int> lmax_list;
        if (has_phagen_hdr) {
            int n_lmax_lines = (n_types + 3) / 4;
            for (int lline = 0; lline < n_lmax_lines && idx < lines.size(); ++lline) {
                const std::string& cur = lines[idx];
                if (cur.find("ATOM") != std::string::npos || cur.find("---") != std::string::npos) {
                    break;
                }
                auto toks = split_ws(cur);
                if (!is_all_integers(toks)) break;
                for (const auto& t : toks) lmax_list.push_back(std::stoi(t));
                ++idx;
            }
            if (static_cast<int>(lmax_list.size()) > n_types) {
                lmax_list.resize(static_cast<size_t>(n_types));
            }
        } else {
            while (idx < lines.size()) {
                const std::string& cur = lines[idx];
                if (cur.find("ATOM") != std::string::npos || cur.find("---") != std::string::npos) {
                    break;
                }
                auto toks = split_ws(cur);
                if (is_all_integers(toks)) {
                    for (const auto& t : toks) lmax_list.push_back(std::stoi(t));
                    ++idx;
                } else {
                    ++idx;
                }
            }
            if (n_types < 0 && !lmax_list.empty()) {
                n_types = static_cast<int>(lmax_list.size());
            } else if (n_types > 0 && static_cast<int>(lmax_list.size()) > n_types) {
                lmax_list.resize(static_cast<size_t>(n_types));
            }
        }
        if (lmax_list.empty()) break;

        int block_nat = static_cast<int>(lmax_list.size());

        BlockData blk;
        blk.deltas_per_atom.resize(block_nat);
        bool have_k = false;

        for (int ia = 0; ia < block_nat; ++ia) {
            if (idx < lines.size() &&
                (lines[idx].find("ATOM") != std::string::npos || lines[idx].find("---") != std::string::npos)) {
                ++idx;
            }
            int lm = lmax_list[ia];
            if (lm > max_file_lmax) max_file_lmax = lm;
            blk.deltas_per_atom[ia].assign(lm + 1, c64(0.0, 0.0));
            for (int l = 0; l <= lm; ++l) {
                if (idx >= lines.size()) {
                    throw std::runtime_error("parse_phagen_file: unexpected EOF in atom block");
                }
                auto toks = split_ws(lines[idx++]);
                if (toks.size() < 4) {
                    throw std::runtime_error("parse_phagen_file: expected 4 floats per l line");
                }
                // tmatrix.tl stores CONJG(k) and CONJG(t_msspec), where t_msspec = sin(d)*exp(i*d)
                double kr = parse_double_str(toks[0]);
                double ki = -parse_double_str(toks[1]);
                double tr = parse_double_str(toks[2]);
                double ti = -parse_double_str(toks[3]);
                if (!have_k) {
                    blk.k_tilde = c64(kr, ki);
                    have_k = true;
                }
                // t_korringa = i * t_msspec = (-Im(t_msspec), Re(t_msspec))
                c64 t_v(-ti, tr);
                blk.deltas_per_atom[ia][l] = t_to_delta(t_v);
            }
        }
        blocks.push_back(std::move(blk));
    }

    if (blocks.empty() || n_types <= 0) {
        throw std::runtime_error("parse_phagen_file: failed to parse any energy blocks from " + tl_path.string());
    }

    int n_energies = static_cast<int>(blocks.size());
    int out_lmax = (l_max_target >= 0) ? l_max_target : max_file_lmax;

    PhaseShiftTable table;
    table.n_types = n_types;
    table.l_max = out_lmax;
    table.v_mt0_eV = 0.0;
    table.v0_eV = 0.0;
    table.v0_per_energy_eV.assign(n_energies, 0.0);
    table.energies_ext_eV.resize(n_energies);
    table.k_tilde.resize(n_energies);
    table.imfp_A.resize(n_energies);
    table.delta_l.assign(static_cast<size_t>(n_energies) * n_types * (out_lmax + 1), c64(0.0, 0.0));
    table.radial_dipole_minus.assign(n_energies, c64(0.0, 0.0));
    table.radial_dipole_plus.assign(n_energies, c64(1.0, 0.0));

    for (int ie = 0; ie < n_energies; ++ie) {
        c64 kt = blocks[ie].k_tilde;
        table.k_tilde[ie] = kt;
        table.energies_ext_eV[ie] = kt.real() * kt.real() * HBAR2_2ME;
        table.imfp_A[ie] = (kt.imag() > 1e-12) ? (1.0 / (2.0 * kt.imag())) : 1e30;

        int copy_nat = std::min(n_types, static_cast<int>(blocks[ie].deltas_per_atom.size()));
        for (int ia = 0; ia < copy_nat; ++ia) {
            int copy_l = std::min(out_lmax + 1, static_cast<int>(blocks[ie].deltas_per_atom[ia].size()));
            for (int l = 0; l < copy_l; ++l) {
                table.delta(ie, ia, l) = blocks[ie].deltas_per_atom[ia][l];
            }
        }
    }

    // Companion tmatrix.rad in same directory stores CONJG(RHOR)
    fs::path rad_path = tl_path.parent_path() / "tmatrix.rad";
    if (!fs::exists(rad_path)) {
        fs::path alt_rad = tl_path;
        alt_rad.replace_extension(".rad");
        if (fs::exists(alt_rad)) rad_path = alt_rad;
    }
    if (fs::exists(rad_path)) {
        std::ifstream rfs(rad_path);
        if (rfs.is_open()) {
            std::vector<std::string> rlines;
            std::string rln;
            while (std::getline(rfs, rln)) {
                if (!rln.empty() && rln.back() == '\r') rln.pop_back();
                rlines.push_back(rln);
            }
            int ie_rad = 0;
            for (size_t i = (rlines.size() > 7 ? 7 : rlines.size()); i < rlines.size() && ie_rad < n_energies; ++i) {
                const std::string& s = rlines[i];
                if (s.find("+++") != std::string::npos ||
                    s.find("off-diagonal") != std::string::npos ||
                    s.find("l_E1") != std::string::npos) {
                    continue;
                }
                auto toks = split_ws(s);
                if (toks.size() >= 4) {
                    table.radial_dipole_minus[ie_rad] = c64(parse_double_str(toks[0]), -parse_double_str(toks[1]));
                    table.radial_dipole_plus[ie_rad]  = c64(parse_double_str(toks[2]), -parse_double_str(toks[3]));
                    ++ie_rad;
                }
            }
        }
    }

    return table;
}

PhaseShiftTable parse_edac_phase_file(const std::string& path, int l_max_target) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("parse_edac_phase_file: failed to open " + path);
    }

    std::vector<std::string> toks;
    std::string ln;
    while (std::getline(ifs, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        auto hash_pos = ln.find('#');
        if (hash_pos != std::string::npos) ln = ln.substr(0, hash_pos);
        auto line_toks = split_ws(ln);
        for (const auto& t : line_toks) toks.push_back(t);
    }
    if (toks.size() < 4) {
        throw std::runtime_error("parse_edac_phase_file: invalid or empty EDAC phase file: " + path);
    }

    size_t pos = 0;
    int n_k = std::stoi(toks[pos++]);
    if (n_k <= 0) {
        throw std::runtime_error("parse_edac_phase_file: n_k must be >= 1");
    }

    std::string units = "E(eV)";
    bool next_is_int = is_all_integers({toks[pos]});
    if (!next_is_int) {
        units = toks[pos++];
    }
    if (pos + 3 > toks.size()) {
        throw std::runtime_error("parse_edac_phase_file: incomplete header in " + path);
    }

    int file_lmax = std::stoi(toks[pos++]);
    std::string kind = to_lower_copy(toks[pos++]);
    std::string comp = to_lower_copy(toks[pos++]);

    int n_c = 1;
    if (kind == "regular" || kind == "reg") n_c = 1;
    else if (kind == "ex" || kind == "so" || kind == "spin") n_c = 2;
    else {
        throw std::runtime_error("parse_edac_phase_file: unsupported kind '" + kind + "'");
    }

    int vals_per_l = 1;
    bool is_complex = false;
    bool is_tl = false;
    if (comp == "real") {
        vals_per_l = 1;
    } else if (comp == "complex" || comp == "cmplx") {
        vals_per_l = 2;
        is_complex = true;
    } else if (comp == "tl" || comp == "tmatrix") {
        vals_per_l = 2;
        is_tl = true;
    } else {
        throw std::runtime_error("parse_edac_phase_file: unsupported comp '" + comp + "'");
    }

    int entries_per_rec = n_c * (file_lmax + 1) * vals_per_l;
    size_t rem_toks = toks.size() - pos;
    bool has_k_col = true;
    if (n_k == 1 && static_cast<int>(rem_toks) == entries_per_rec) {
        has_k_col = false;
    } else if (static_cast<int>(rem_toks) < n_k * (entries_per_rec + 1)) {
        if (static_cast<int>(rem_toks) == n_k * entries_per_rec) {
            has_k_col = false;
        } else {
            throw std::runtime_error("parse_edac_phase_file: insufficient data tokens in " + path);
        }
    }

    int out_lmax = (l_max_target >= 0) ? l_max_target : file_lmax;
    PhaseShiftTable table;
    table.n_types = 1;
    table.l_max = out_lmax;
    table.v_mt0_eV = 0.0;
    table.v0_eV = 0.0;
    table.v0_per_energy_eV.assign(n_k, 0.0);
    table.energies_ext_eV.resize(n_k);
    table.k_tilde.resize(n_k);
    table.imfp_A.assign(n_k, 1e30);
    table.delta_l.assign(static_cast<size_t>(n_k) * (out_lmax + 1), c64(0.0, 0.0));
    table.radial_dipole_minus.assign(n_k, c64(1.0, 0.0));
    table.radial_dipole_plus.assign(n_k, c64(1.0, 0.0));

    std::string u_low = to_lower_copy(units);
    auto convert_unit_to_eV_kA = [&](double val, double& E_eV_out, double& k_A_out) {
        if (u_low == "e(ev)" || u_low == "ev") {
            E_eV_out = val;
            k_A_out = std::sqrt(std::max(E_eV_out, 0.1) / HBAR2_2ME);
        } else if (u_low == "e(ry)" || u_low == "ry") {
            E_eV_out = val * RYDBERG_EV;
            k_A_out = std::sqrt(std::max(E_eV_out, 0.1) / HBAR2_2ME);
        } else if (u_low == "e(au)" || u_low == "e(ha)" || u_low == "au" || u_low == "ha") {
            E_eV_out = val * HARTREE_EV;
            k_A_out = std::sqrt(std::max(E_eV_out, 0.1) / HBAR2_2ME);
        } else if (u_low == "k(a)" || u_low == "k(ang)" || u_low == "a^-1") {
            k_A_out = val;
            E_eV_out = k_A_out * k_A_out * HBAR2_2ME;
        } else if (u_low == "k(au)") {
            k_A_out = val / BOHR_A;
            E_eV_out = k_A_out * k_A_out * HBAR2_2ME;
        } else {
            throw std::runtime_error("parse_edac_phase_file: unsupported units '" + units + "'");
        }
    };

    for (int ie = 0; ie < n_k; ++ie) {
        double E_eV = 100.0;
        double k_r = std::sqrt(E_eV / HBAR2_2ME);
        if (has_k_col) {
            double kv = parse_double_str(toks[pos++]);
            convert_unit_to_eV_kA(kv, E_eV, k_r);
        }
        table.energies_ext_eV[ie] = E_eV;
        table.k_tilde[ie] = c64(k_r, 0.0);

        std::vector<std::vector<c64>> ch_deltas(n_c, std::vector<c64>(file_lmax + 1));
        for (int ic = 0; ic < n_c; ++ic) {
            for (int l = 0; l <= file_lmax; ++l) {
                if (is_tl) {
                    double re = parse_double_str(toks[pos++]);
                    double im = parse_double_str(toks[pos++]);
                    // t_edac = sin(d)*exp(i*d) => t_korringa = i * t_edac = (-im, re)
                    ch_deltas[ic][l] = t_to_delta(c64(-im, re));
                } else if (is_complex) {
                    double dr = parse_double_str(toks[pos++]);
                    double di = parse_double_str(toks[pos++]);
                    ch_deltas[ic][l] = c64(dr, di);
                } else {
                    double dr = parse_double_str(toks[pos++]);
                    ch_deltas[ic][l] = c64(dr, 0.0);
                }
            }
        }

        int copy_l = std::min(out_lmax, file_lmax);
        for (int l = 0; l <= copy_l; ++l) {
            if (n_c == 1) {
                table.delta(ie, 0, l) = ch_deltas[0][l];
            } else if (kind == "so") {
                if (l == 0) {
                    table.delta(ie, 0, l) = ch_deltas[1][l];
                } else {
                    table.delta(ie, 0, l) = (static_cast<double>(l) * ch_deltas[0][l] +
                                             static_cast<double>(l + 1) * ch_deltas[1][l]) /
                                            static_cast<double>(2 * l + 1);
                }
            } else {
                table.delta(ie, 0, l) = 0.5 * (ch_deltas[0][l] + ch_deltas[1][l]);
            }
        }
    }

    return table;
}

} // namespace korringa
