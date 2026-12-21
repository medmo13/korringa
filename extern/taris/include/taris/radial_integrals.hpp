#ifndef TARIS_RADIAL_INTEGRALS_HPP
#define TARIS_RADIAL_INTEGRALS_HPP

#include "taris/continuum.hpp"
#include "taris/muffintin.hpp"

#include <complex>
#include <string>
#include <vector>

namespace taris::rad {

enum class SpectroscopyType : int {
    PED = 0,
    XAS = 1,
    LEED = 2,
    AED = 3,
    EIG = 4,
};

struct CoreHoleSpec {
    int n = 1;
    int l = 0;
    int kappa_pref = 0; /* 0 = both/spin-averaged, <0 = l+1/2, >0 = l-1/2 */
};

struct EnergyRadialMatrix {
    int energy_idx = 0;
    double e_kin_ry = 0.0;
    std::complex<double> k_eff{0.0, 0.0};

    /* Canonical E1 dipole integrals int_0^{R_MT} (P_c P_f + Q_c Q_f) r dr [Bohr] */
    std::complex<double> e1_minus{0.0, 0.0}; /* l0 -> l0 - 1 (0 if l0 == 0) */
    std::complex<double> e1_plus{0.0, 0.0};  /* l0 -> l0 + 1 */

    /* Spin-orbit companion branch (j0 = l0 - 1/2 -> j' = l' - 1/2 when applicable) */
    std::complex<double> e1_minus_so{0.0, 0.0};
    std::complex<double> e1_plus_so{0.0, 0.0};

    /* Canonical E2 quadrupole integrals int_0^{R_MT} (P_c P_f + Q_c Q_f) r^2 dr [Bohr^2] */
    std::complex<double> e2_m2{0.0, 0.0}; /* l0 -> l0 - 2 (0 if l0 < 2) */
    std::complex<double> e2_0{0.0, 0.0};  /* l0 -> l0 */
    std::complex<double> e2_p2{0.0, 0.0}; /* l0 -> l0 + 2 */

    std::complex<double> e2_m2_so{0.0, 0.0};
    std::complex<double> e2_0_so{0.0, 0.0};
    std::complex<double> e2_p2_so{0.0, 0.0};

    /* Corresponding continuum phase shifts / t-matrices for fast normalization adapters */
    std::complex<double> t_e1_minus{0.0, 0.0};
    std::complex<double> t_e1_plus{0.0, 0.0};
    std::complex<double> t_e2_m2{0.0, 0.0};
    std::complex<double> t_e2_0{0.0, 0.0};
    std::complex<double> t_e2_p2{0.0, 0.0};

    std::complex<double> t_e1_minus_so{0.0, 0.0};
    std::complex<double> t_e1_plus_so{0.0, 0.0};
    std::complex<double> t_e2_m2_so{0.0, 0.0};
    std::complex<double> t_e2_0_so{0.0, 0.0};
    std::complex<double> t_e2_p2_so{0.0, 0.0};
};

struct RadialIntegralsSolution {
    SpectroscopyType spectroscopy = SpectroscopyType::PED;
    cont::RelativisticMode rel_mode = cont::RelativisticMode::SR;
    int proto_idx = 0;
    CoreHoleSpec core_hole;
    std::string level_label;
    int n_energies = 0;
    std::vector<EnergyRadialMatrix> entries;
};

int parse_core_hole_spec(const char* label, CoreHoleSpec* out_spec);

RadialIntegralsSolution compute_radial_integrals(
    const mt::MuffinTinModel& mt,
    const cont::TMatrixSolution& tm,
    int absorber_proto_idx,
    const char* core_hole_label,
    SpectroscopyType spec,
    int* out_err);

}  // namespace taris::rad

#endif /* TARIS_RADIAL_INTEGRALS_HPP */
