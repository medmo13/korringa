#ifndef TARIS_ATOMIC_HPP
#define TARIS_ATOMIC_HPP

#include <string>
#include <vector>

namespace taris::atomic {

struct OrbitalSpec {
    int n;
    int l;
    int kappa;
    double occupation;
};

struct OrbitalSolution {
    int n;
    int l;
    int kappa;
    double occupation;
    double eigenvalue_ry;
    std::vector<double> p; /* Large component P(r), normalized int (P^2+Q^2) dr = 1 */
    std::vector<double> q; /* Small component Q(r) */
};

struct AtomSolution {
    int z;
    std::string symbol;
    bool relativistic;
    bool converged;
    int iterations;
    double max_dv_residual;
    double total_charge;
    double ionicity;
    std::vector<double> r;          /* Radial grid (Bohr), length nr */
    std::vector<double> rho_rad;    /* 4*pi*r^2*rho(r) (electrons / Bohr) */
    std::vector<double> v_coul_ry;  /* Nuclear + Hartree potential (Ry) */
    std::vector<double> v_total_ry; /* Total potential V_coul + V_xc with Latter tail (Ry) */
    std::vector<OrbitalSolution> orbitals;
};

int symbol_to_z(const char* symbol);
const char* z_to_symbol(int z);

/**
 * Standard STP solid atomic volume Omega_0(Z) in Bohr^3 (Z = 1..103).
 * Used as Tier-3 fallback in the geometry-accurate MPSE density estimator.
 * For Carbon (Z = 6), returns diamond sp^3 volume (38.26 Bohr^3) by default;
 * use standard_atomic_volume_bohr3(6, true) for sp^2 graphite (59.35 Bohr^3).
 */
double standard_atomic_volume_bohr3(int z, bool carbon_sp2 = false);

/**
 * Build relativistic (n, l, kappa, occ) shell list for element Z (1..103),
 * optionally creating a fractional core hole (fraction in [0, 1], default 1.0)
 * with charge_relaxation (+fraction electron added to outermost valence shell)
 * and adding/removing fractional `ionicity` electrons.
 */
std::vector<OrbitalSpec> build_configuration(
    int z,
    const char* core_hole,
    bool charge_relaxation,
    double ionicity,
    int* out_err,
    double core_hole_fraction = 1.0);

AtomSolution solve_atomic_scf(
    int z,
    const char* core_hole,
    bool charge_relaxation,
    double ionicity,
    bool relativistic,
    double alpha_xalpha,
    int* out_err,
    double core_hole_fraction = 1.0);

}  // namespace taris::atomic

#endif /* TARIS_ATOMIC_HPP */
