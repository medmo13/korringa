/**
 * @file bindings_nanobind.cpp
 * @brief Primary CMake/pip nanobind C++20 bindings for `_korringa`.
 *
 * Mirrors every enum, configuration struct, C++ container, and solver/post/scan
 * function exposed by the legacy fallback `pybind_capi.cpp` (deprecated in
 * v0.2.1 and scheduled for removal once `nanobind` is universally present in
 * downstream packaging) using `nanobind` + `nb::ndarray` and
 * `nb::gil_scoped_release`. Selected automatically by `CMakeLists.txt` when
 * `nanobind_FOUND` is true; GNU Make builds `_korringa.so` via the legacy
 * `src/python/pybind_capi.cpp` fallback when `nanobind` is absent.
 */

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "korringa/adjoint.hpp"
#include "korringa/cuda_backend.hpp"
#include "korringa/fmm.hpp"
#include "korringa/math_special.hpp"
#include "korringa/post.hpp"
#include "korringa/potential.hpp"
#include "korringa/propagator.hpp"
#include "korringa/solver.hpp"
#include "korringa/solvers_ext.hpp"
#include "korringa/threading_blas.hpp"
#include "korringa/types.hpp"

#include <cctype>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace korringa;

namespace {

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> vec_to_nb1d(std::vector<T> data) {
    auto* owner = new std::vector<T>(std::move(data));
    nb::capsule deleter(owner, [](void* p) noexcept {
        delete static_cast<std::vector<T>*>(p);
    });
    size_t shape[1] = {owner->size()};
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(owner->data(), 1, shape, std::move(deleter));
}

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<2>> vec_to_nb2d(std::vector<T> data, size_t d0, size_t d1) {
    auto* owner = new std::vector<T>(std::move(data));
    nb::capsule deleter(owner, [](void* p) noexcept {
        delete static_cast<std::vector<T>*>(p);
    });
    size_t shape[2] = {d0, d1};
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(owner->data(), 2, shape, std::move(deleter));
}

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<3>> vec_to_nb3d(std::vector<T> data,
                                                   size_t d0, size_t d1, size_t d2) {
    auto* owner = new std::vector<T>(std::move(data));
    nb::capsule deleter(owner, [](void* p) noexcept {
        delete static_cast<std::vector<T>*>(p);
    });
    size_t shape[3] = {d0, d1, d2};
    return nb::ndarray<nb::numpy, T, nb::ndim<3>>(owner->data(), 3, shape, std::move(deleter));
}

DeviceMode parse_device_mode_nb(nb::handle obj) {
    if (!obj || obj.is_none()) return DeviceMode::Auto;
    if (nb::isinstance<DeviceMode>(obj)) return nb::cast<DeviceMode>(obj);
    if (nb::isinstance<nb::str>(obj)) {
        std::string raw = nb::cast<std::string>(obj);
        std::string tok;
        tok.reserve(raw.size());
        for (unsigned char ch : raw) {
            if (ch == '_' || ch == '-' || std::isspace(ch)) continue;
            tok.push_back(static_cast<char>(std::tolower(ch)));
        }
        if (tok == "auto") return DeviceMode::Auto;
        if (tok == "cpu") return DeviceMode::CPU;
        if (tok == "gpu" || tok == "cuda") return DeviceMode::GPU;
        throw std::invalid_argument("Unknown device: " + raw);
    }
    if (nb::isinstance<nb::int_>(obj)) {
        return static_cast<DeviceMode>(nb::cast<int>(obj));
    }
    throw std::invalid_argument("device must be 'auto', 'cpu', 'gpu', or DeviceMode");
}

std::vector<double> parse_opt_vec_double_nb(nb::handle obj, const char* name) {
    if (!obj || obj.is_none()) return {};
    nb::ndarray<const double, nb::ndim<1>> arr;
    if (nb::try_cast(obj, arr)) {
        const size_t n = arr.shape(0);
        const int64_t s0 = arr.stride(0);
        const double* p = arr.data();
        std::vector<double> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = p[static_cast<int64_t>(i) * s0];
        }
        return out;
    }
    std::vector<double> out;
    if (nb::try_cast(obj, out)) return out;
    throw std::invalid_argument(std::string(name) + " must be a 1D float64 sequence/ndarray or None");
}

std::vector<std::array<double, 9>> parse_opt_domain_rotations_nb(nb::handle obj) {
    if (!obj || obj.is_none()) return {};
    nb::ndarray<const double, nb::ndim<3>> arr;
    if (nb::try_cast(obj, arr)) {
        if (arr.shape(1) != 3 || arr.shape(2) != 3) {
            throw std::invalid_argument("domain_rotations must have shape (n_domains, 3, 3)");
        }
        const size_t ndom = arr.shape(0);
        const int64_t s0 = arr.stride(0);
        const int64_t s1 = arr.stride(1);
        const int64_t s2 = arr.stride(2);
        const double* p = arr.data();
        std::vector<std::array<double, 9>> out(ndom);
        for (size_t k = 0; k < ndom; ++k) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    out[k][static_cast<size_t>(r * 3 + c)] =
                        p[static_cast<int64_t>(k) * s0 + static_cast<int64_t>(r) * s1 +
                          static_cast<int64_t>(c) * s2];
                }
            }
        }
        return out;
    }
    std::vector<std::array<double, 9>> out;
    if (nb::try_cast(obj, out)) return out;
    throw std::invalid_argument("domain_rotations must have shape (n_domains, 3, 3) or None");
}

nb::dict timings_to_nbdict(const StageTimings& t) {
    nb::dict td;
    td["potential_ms"] = t.potential_ms;
    td["phase_shifts_ms"] = t.phase_shifts_ms;
    td["tmatrix_ms"] = t.tmatrix_ms;
    td["propagator_build_ms"] = t.propagator_build_ms;
    td["fmm_build_ms"] = t.fmm_build_ms;
    td["preconditioner_ms"] = t.preconditioner_ms;
    td["solve_ms"] = t.solve_ms;
    td["post_ms"] = t.post_ms;
    td["total_ms"] = t.total_ms;
    td["host_rss_mib"] = t.host_rss_mib;
    td["gpu_vram_mib"] = t.gpu_vram_mib;
    td["iterations"] = t.iterations;
    td["restart_cycles"] = t.restart_cycles;
    td["final_rel_residual"] = t.final_rel_residual;
    td["estimated_spectral_radius"] = t.estimated_spectral_radius;
    td["requested_method"] = t.requested_method;
    td["method_used"] = t.method_used;
    td["device_used"] = t.device_used;
    td["precision_used"] = t.precision_used;
    td["fallback_reason"] = t.fallback_reason;
    td["formulation_used"] = t.formulation_used;
    td["propagator_used"] = t.propagator_used;
    td["simd_isa_used"] = t.simd_isa_used;
    return td;
}

} // namespace

NB_MODULE(_korringa, m) {
    m.doc() = "C++20 / OpenMP / CUDA Multiple-Scattering Photoelectron Diffraction engine.";

    // =========================================================================
    // Enumerations
    // =========================================================================
    nb::enum_<Formulation>(m, "Formulation")
        .value("Auto", Formulation::Auto)
        .value("Forward", Formulation::Forward)
        .value("Reciprocity", Formulation::Reciprocity);

    nb::enum_<EmitterScreening>(m, "EmitterScreening")
        .value("Neutral", EmitterScreening::Neutral)
        .value("ZPlusOne", EmitterScreening::ZPlusOne)
        .value("SlaterTransition", EmitterScreening::SlaterTransition);

    nb::enum_<V0Model>(m, "V0Model")
        .value("Constant", V0Model::Constant)
        .value("HedinLundqvistDynamic", V0Model::HedinLundqvistDynamic)
        .value("DftProjected", V0Model::DftProjected);

    nb::enum_<BarrierModel>(m, "BarrierModel")
        .value("SharpSnell", BarrierModel::SharpSnell)
        .value("SmoothDFT", BarrierModel::SmoothDFT)
        .value("JenningsImage", BarrierModel::JenningsImage);

    nb::enum_<PropagatorMode>(m, "PropagatorMode")
        .value("Auto", PropagatorMode::Auto)
        .value("PairRTR", PropagatorMode::PairRTR)
        .value("ShellGEMM", PropagatorMode::ShellGEMM)
        .value("FmmOctree", PropagatorMode::FmmOctree)
        .value("EdgeDP", PropagatorMode::EdgeDP);

    nb::enum_<SolverMethod>(m, "SolverMethod")
        .value("Auto", SolverMethod::Auto)
        .value("SingleScattering", SolverMethod::SingleScattering)
        .value("DenseLU", SolverMethod::DenseLU)
        .value("DenseLU_FP16", SolverMethod::DenseLU_FP16)
        .value("FGMRES_P3_Ord2", SolverMethod::FGMRES_P3_Ord2)
        .value("FGMRES_P2_Core", SolverMethod::FGMRES_P2_Core)
        .value("CBS", SolverMethod::CBS)
        .value("EdgeDP", SolverMethod::EdgeDP)
        .value("SymLDL", SolverMethod::SymLDL)
        .value("COCG", SolverMethod::COCG)
        .value("BiCGSTAB_Tree", SolverMethod::BiCGSTAB_Tree)
        .value("FGMRES_Tree", SolverMethod::FGMRES_Tree)
        .value("FGMRES_PMultigrid", SolverMethod::FGMRES_PMultigrid)
        .value("OutwardSweep", SolverMethod::OutwardSweep)
        .value("FGMRES_Sweep", SolverMethod::FGMRES_Sweep)
        .value("RenormSeries_Omega", SolverMethod::RenormSeries_Omega)
        .value("EdgeDP_DAG", SolverMethod::EdgeDP_DAG)
        .value("Block_PCOCR", SolverMethod::Block_PCOCR)
        .value("Block_PCOCR_StarTree", SolverMethod::Block_PCOCR_StarTree)
        .value("Tree_Cheb4_RRE", SolverMethod::Tree_Cheb4_RRE);

    nb::enum_<DeviceMode>(m, "DeviceMode")
        .value("Auto", DeviceMode::Auto)
        .value("CPU", DeviceMode::CPU)
        .value("GPU", DeviceMode::GPU);

    nb::enum_<PrecisionMode>(m, "PrecisionMode")
        .value("FP64", PrecisionMode::FP64)
        .value("FP32", PrecisionMode::FP32)
        .value("MixedFP32_FP64", PrecisionMode::MixedFP32_FP64)
        .value("FP16_FP64", PrecisionMode::FP16_FP64);

    nb::enum_<ImfpModel>(m, "ImfpModel")
        .value("Fixed", ImfpModel::Fixed)
        .value("TPP2M", ImfpModel::TPP2M)
        .value("SeahDench", ImfpModel::SeahDench)
        .value("HedinLundqvist", ImfpModel::HedinLundqvist);

    nb::enum_<XcModel>(m, "XcModel")
        .value("HedinLundqvistReal", XcModel::HedinLundqvistReal)
        .value("HedinLundqvistComplex", XcModel::HedinLundqvistComplex)
        .value("XAlpha", XcModel::XAlpha)
        .value("SlaterLDA", XcModel::SlaterLDA);

    nb::enum_<MtRadiusRule>(m, "MtRadiusRule")
        .value("Norman", MtRadiusRule::Norman)
        .value("Touching", MtRadiusRule::Touching)
        .value("Fixed", MtRadiusRule::Fixed);

    nb::enum_<PolarizationMode>(m, "PolarizationMode")
        .value("FixedLinear", PolarizationMode::FixedLinear)
        .value("GoniometerLinear", PolarizationMode::GoniometerLinear)
        .value("Unpolarized", PolarizationMode::Unpolarized)
        .value("CircularPlus", PolarizationMode::CircularPlus)
        .value("CircularMinus", PolarizationMode::CircularMinus);

    nb::enum_<ThermalModel>(m, "ThermalModel")
        .value("Static", ThermalModel::Static)
        .value("BrouderDebye", ThermalModel::BrouderDebye)
        .value("BrouderEinstein", ThermalModel::BrouderEinstein)
        .value("SurfaceDebyeBrouder", ThermalModel::SurfaceDebyeBrouder)
        .value("CorrelatedDebyeEdge", ThermalModel::CorrelatedDebyeEdge);

    // =========================================================================
    // Data & Configuration Structs
    // =========================================================================
    nb::class_<AtomSite>(m, "AtomSite")
        .def(nb::init<>())
        .def_rw("x", &AtomSite::x)
        .def_rw("y", &AtomSite::y)
        .def_rw("z", &AtomSite::z)
        .def_rw("z_atomic", &AtomSite::z_atomic)
        .def_rw("species_id", &AtomSite::species_id)
        .def_rw("l_max", &AtomSite::l_max)
        .def_rw("u2_3d_A2", &AtomSite::u2_3d_A2)
        .def_rw("r_mt_A", &AtomSite::r_mt_A);

    nb::class_<SpeciesSpec>(m, "SpeciesSpec")
        .def(nb::init<>())
        .def_rw("z_atomic", &SpeciesSpec::z_atomic)
        .def_rw("symbol", &SpeciesSpec::symbol)
        .def_rw("mass_amu", &SpeciesSpec::mass_amu)
        .def_rw("debye_temp_K", &SpeciesSpec::debye_temp_K)
        .def_rw("u2_3d_A2", &SpeciesSpec::u2_3d_A2)
        .def_rw("r_mt_A", &SpeciesSpec::r_mt_A)
        .def_rw("density_g_cm3", &SpeciesSpec::density_g_cm3)
        .def_rw("n_valence", &SpeciesSpec::n_valence)
        .def_rw("bandgap_eV", &SpeciesSpec::bandgap_eV)
        .def_rw("l_max", &SpeciesSpec::l_max);

    nb::class_<OrbitalTerm>(m, "OrbitalTerm")
        .def(nb::init<>())
        .def_rw("atom_index", &OrbitalTerm::atom_index)
        .def_rw("n_core", &OrbitalTerm::n_core)
        .def_rw("l_core", &OrbitalTerm::l_core)
        .def_rw("m_core", &OrbitalTerm::m_core)
        .def_rw("coeff", &OrbitalTerm::coeff)
        .def_rw("include_all_m", &OrbitalTerm::include_all_m);

    nb::class_<InitialStateSpec>(m, "InitialStateSpec")
        .def(nb::init<>())
        .def_rw("n_core", &InitialStateSpec::n_core)
        .def_rw("l_core", &InitialStateSpec::l_core)
        .def_rw("j_core", &InitialStateSpec::j_core)
        .def_rw("screening", &InitialStateSpec::screening)
        .def_rw("emitter_indices", &InitialStateSpec::emitter_indices)
        .def_rw("emitter_weights", &InitialStateSpec::emitter_weights)
        .def_rw("coherent_terms", &InitialStateSpec::coherent_terms)
        .def("is_coherent_multicenter", &InitialStateSpec::is_coherent_multicenter)
        .def("n_emitters", &InitialStateSpec::n_emitters)
        .def("q_rhs", &InitialStateSpec::q_rhs);

    nb::class_<ClusterSpec>(m, "ClusterSpec")
        .def(nb::init<>())
        .def_rw("atoms", &ClusterSpec::atoms)
        .def_rw("species", &ClusterSpec::species)
        .def_rw("emitter_index", &ClusterSpec::emitter_index)
        .def_rw("l_max", &ClusterSpec::l_max)
        .def_rw("z_surf", &ClusterSpec::z_surf)
        .def_rw("V0_eV", &ClusterSpec::V0_eV)
        .def_rw("temperature_K", &ClusterSpec::temperature_K)
        .def("n_atoms", &ClusterSpec::n_atoms)
        .def("total_unknowns", &ClusterSpec::total_unknowns)
        .def("atom_offsets", &ClusterSpec::atom_offsets);

    nb::class_<DftGridData>(m, "DftGridData")
        .def(nb::init<>())
        .def_rw("nx", &DftGridData::nx)
        .def_rw("ny", &DftGridData::ny)
        .def_rw("nz", &DftGridData::nz)
        .def_rw("atoms", &DftGridData::atoms)
        .def_rw("v_tot_eV", &DftGridData::v_tot_eV)
        .def_rw("rho_A3", &DftGridData::rho_A3)
        .def_rw("v_mt0_eV", &DftGridData::v_mt0_eV)
        .def_rw("v_vac_eV", &DftGridData::v_vac_eV)
        .def_rw("v0_eV", &DftGridData::v0_eV)
        .def_rw("e_fermi_eV", &DftGridData::e_fermi_eV)
        .def_rw("z_bar_A", &DftGridData::z_bar_A)
        .def_rw("v_bar_z_eV", &DftGridData::v_bar_z_eV);

    nb::class_<PotentialConfig>(m, "PotentialConfig")
        .def(nb::init<>())
        .def_rw("xc_model", &PotentialConfig::xc_model)
        .def_rw("mt_rule", &PotentialConfig::mt_rule)
        .def_rw("imfp_model", &PotentialConfig::imfp_model)
        .def_rw("v0_model", &PotentialConfig::v0_model)
        .def_rw("emitter_screening", &PotentialConfig::emitter_screening)
        .def_rw("imfp_override_A", &PotentialConfig::imfp_override_A)
        .def_rw("use_v_mt0_override", &PotentialConfig::use_v_mt0_override)
        .def_rw("v_mt0_override_eV", &PotentialConfig::v_mt0_override_eV)
        .def_rw("v0_override_eV", &PotentialConfig::v0_override_eV)
        .def_rw("scalar_relativistic", &PotentialConfig::scalar_relativistic)
        .def_rw("radial_grid_points", &PotentialConfig::radial_grid_points)
        .def_rw("r_min_A", &PotentialConfig::r_min_A)
        .def_rw("mattheiss_cutoff_A", &PotentialConfig::mattheiss_cutoff_A)
        .def_rw("l_max", &PotentialConfig::l_max)
        .def_rw("l_max_thermal_pad", &PotentialConfig::l_max_thermal_pad)
        .def_rw("adaptive_lmax", &PotentialConfig::adaptive_lmax)
        .def_rw("lmax_trunc_eps", &PotentialConfig::lmax_trunc_eps)
        .def_rw("l_max_min", &PotentialConfig::l_max_min)
        .def_rw("thermal_model", &PotentialConfig::thermal_model)
        .def_rw("include_zpm", &PotentialConfig::include_zpm)
        .def_rw("einstein_temp_K", &PotentialConfig::einstein_temp_K)
        .def_rw("surface_debye_ratio", &PotentialConfig::surface_debye_ratio)
        .def_rw("surface_decay_length_A", &PotentialConfig::surface_decay_length_A)
        .def_rw("device", &PotentialConfig::device);

    nb::class_<ClusterPotentialData>(m, "ClusterPotentialData")
        .def(nb::init<>())
        .def_ro("v_mt0_eV", &ClusterPotentialData::v_mt0_eV)
        .def_ro("v0_eV", &ClusterPotentialData::v0_eV)
        .def_ro("r_s_avg", &ClusterPotentialData::r_s_avg)
        .def_ro("atom_to_type", &ClusterPotentialData::atom_to_type);

    nb::class_<PhaseShiftTable>(m, "PhaseShiftTable")
        .def(nb::init<>())
        .def_rw("energies_ext_eV", &PhaseShiftTable::energies_ext_eV)
        .def_rw("n_types", &PhaseShiftTable::n_types)
        .def_rw("l_max", &PhaseShiftTable::l_max)
        .def_rw("v_mt0_eV", &PhaseShiftTable::v_mt0_eV)
        .def_rw("v0_eV", &PhaseShiftTable::v0_eV)
        .def_rw("v0_per_energy_eV", &PhaseShiftTable::v0_per_energy_eV)
        .def_rw("k_tilde", &PhaseShiftTable::k_tilde)
        .def_rw("imfp_A", &PhaseShiftTable::imfp_A)
        .def_rw("atom_to_type", &PhaseShiftTable::atom_to_type)
        .def_rw("delta_l", &PhaseShiftTable::delta_l)
        .def_rw("radial_dipole_minus", &PhaseShiftTable::radial_dipole_minus)
        .def_rw("radial_dipole_plus", &PhaseShiftTable::radial_dipole_plus)
        .def_rw("has_radial", &PhaseShiftTable::has_radial);

    nb::class_<TMatrixTable>(m, "TMatrixTable")
        .def(nb::init<>())
        .def_rw("energies_ext_eV", &TMatrixTable::energies_ext_eV)
        .def_rw("temperature_K", &TMatrixTable::temperature_K)
        .def_rw("n_types", &TMatrixTable::n_types)
        .def_rw("l_max", &TMatrixTable::l_max)
        .def_rw("v_mt0_eV", &TMatrixTable::v_mt0_eV)
        .def_rw("v0_eV", &TMatrixTable::v0_eV)
        .def_rw("v0_per_energy_eV", &TMatrixTable::v0_per_energy_eV)
        .def_rw("k_tilde", &TMatrixTable::k_tilde)
        .def_rw("imfp_A", &TMatrixTable::imfp_A)
        .def_rw("atom_to_type", &TMatrixTable::atom_to_type)
        .def_rw("u2_3d_A2", &TMatrixTable::u2_3d_A2)
        .def_rw("t_bare", &TMatrixTable::t_bare)
        .def_rw("t_thermal", &TMatrixTable::t_thermal)
        .def_rw("per_atom_lmax", &TMatrixTable::per_atom_lmax)
        .def_rw("tail_t_norm", &TMatrixTable::tail_t_norm)
        .def_rw("radial_dipole_minus", &TMatrixTable::radial_dipole_minus)
        .def_rw("radial_dipole_plus", &TMatrixTable::radial_dipole_plus)
        .def_rw("has_radial", &TMatrixTable::has_radial);

    nb::class_<PropagatorConfig>(m, "PropagatorConfig")
        .def(nb::init<>())
        .def_rw("mode", &PropagatorConfig::mode)
        .def_rw("precision", &PropagatorConfig::precision)
        .def_rw("device", &PropagatorConfig::device)
        .def_rw("enable_k3_dedup", &PropagatorConfig::enable_k3_dedup)
        .def_rw("dedup_tol", &PropagatorConfig::dedup_tol)
        .def_rw("enable_k5_prune", &PropagatorConfig::enable_k5_prune)
        .def_rw("prune_tau", &PropagatorConfig::prune_tau)
        .def_rw("enable_k5_ltrunc", &PropagatorConfig::enable_k5_ltrunc)
        .def_rw("born_ltrunc_tol", &PropagatorConfig::born_ltrunc_tol)
        .def_rw("use_c2_taper", &PropagatorConfig::use_c2_taper)
        .def_rw("taper_rc_A", &PropagatorConfig::taper_rc_A)
        .def_rw("taper_width_A", &PropagatorConfig::taper_width_A)
        .def_rw("enable_cdw_edges", &PropagatorConfig::enable_cdw_edges)
        .def_rw("cdw_damping_scale", &PropagatorConfig::cdw_damping_scale)
        .def_rw("cdw_include_zpm", &PropagatorConfig::cdw_include_zpm)
        .def_rw("cdw_temperature_K", &PropagatorConfig::cdw_temperature_K)
        .def_rw("near_neighbor_cutoff_factor", &PropagatorConfig::near_neighbor_cutoff_factor)
        .def_rw("shell_gemm_tol_A", &PropagatorConfig::shell_gemm_tol_A)
        .def_rw("shell_min_batch", &PropagatorConfig::shell_min_batch)
        .def_rw("shell_gemm_max_mb", &PropagatorConfig::shell_gemm_max_mb)
        .def_rw("lattice_spacing_A", &PropagatorConfig::lattice_spacing_A)
        .def_rw("ra_nu", &PropagatorConfig::ra_nu)
        .def_rw("max_scattering_order", &PropagatorConfig::max_scattering_order)
        .def_rw("edgedp_wynn_pade", &PropagatorConfig::edgedp_wynn_pade)
        .def_rw("edgedp_max_gb", &PropagatorConfig::edgedp_max_gb)
        .def_rw("edgedp_ss_bootstrap", &PropagatorConfig::edgedp_ss_bootstrap)
        .def_rw("enable_su2_taylor_cluster", &PropagatorConfig::enable_su2_taylor_cluster)
        .def_rw("su2_taylor_tol", &PropagatorConfig::su2_taylor_tol)
        .def_rw("edgedp_extrap_mode", &PropagatorConfig::edgedp_extrap_mode);

    nb::class_<RTRPlan>(m, "RTRPlan")
        .def_ro("n_atoms", &RTRPlan::n_atoms)
        .def_ro("max_lmax", &RTRPlan::max_lmax)
        .def_ro("n_dim", &RTRPlan::n_dim)
        .def_ro("n_edges", &RTRPlan::n_edges)
        .def_ro("n_nn_edges", &RTRPlan::n_nn_edges)
        .def_ro("r_nn_A", &RTRPlan::r_nn_A)
        .def_ro("prune_ratio", &RTRPlan::prune_ratio)
        .def_ro("dof_compression_ratio", &RTRPlan::dof_compression_ratio)
        .def_ro("lattice_spacing_A", &RTRPlan::lattice_spacing_A)
        .def_ro("atom_lmax", &RTRPlan::atom_lmax)
        .def_ro("atom_offset", &RTRPlan::atom_offset);

    nb::class_<FmmConfig>(m, "FmmConfig")
        .def(nb::init<>())
        .def_rw("leaf_max_atoms", &FmmConfig::leaf_max_atoms)
        .def_rw("multipole_order", &FmmConfig::multipole_order)
        .def_rw("fmm_eps", &FmmConfig::fmm_eps)
        .def_rw("mac_theta", &FmmConfig::mac_theta)
        .def_rw("imfp_prune_tau", &FmmConfig::imfp_prune_tau)
        .def_rw("precision", &FmmConfig::precision)
        .def_rw("device", &FmmConfig::device);

    nb::class_<FmmPlan>(m, "FmmPlan")
        .def_ro("n_atoms", &FmmPlan::n_atoms)
        .def_ro("max_lmax", &FmmPlan::max_lmax)
        .def_ro("n_dim", &FmmPlan::n_dim)
        .def_ro("max_p", &FmmPlan::max_p)
        .def_ro("n_levels", &FmmPlan::n_levels)
        .def_ro("multipole_error_bound", &FmmPlan::multipole_error_bound)
        .def_ro("atom_lmax", &FmmPlan::atom_lmax)
        .def_ro("atom_offset", &FmmPlan::atom_offset);

    nb::class_<SolverConfig>(m, "SolverConfig")
        .def(nb::init<>())
        .def_rw("formulation", &SolverConfig::formulation)
        .def_rw("method", &SolverConfig::method)
        .def_rw("device", &SolverConfig::device)
        .def_rw("precision", &SolverConfig::precision)
        .def_rw("thermal_tmatrix", &SolverConfig::thermal_tmatrix)
        .def_rw("tol", &SolverConfig::tol)
        .def_rw("gmres_restart", &SolverConfig::gmres_restart)
        .def_rw("max_iters", &SolverConfig::max_iters)
        .def_rw("max_refinement_steps", &SolverConfig::max_refinement_steps)
        .def_rw("refinement_tol", &SolverConfig::refinement_tol)
        .def_rw("fp16_refine", &SolverConfig::fp16_refine)
        .def_rw("p2_core_atoms", &SolverConfig::p2_core_atoms)
        .def_rw("p3_order", &SolverConfig::p3_order)
        .def_rw("cbs_alpha_re", &SolverConfig::cbs_alpha_re)
        .def_rw("cbs_alpha_im", &SolverConfig::cbs_alpha_im)
        .def_rw("cbs_t_cutoff", &SolverConfig::cbs_t_cutoff)
        .def_rw("auto_dense_lu_max_n", &SolverConfig::auto_dense_lu_max_n)
        .def_rw("auto_rho_crossover", &SolverConfig::auto_rho_crossover)
        .def_rw("warm_start", &SolverConfig::warm_start)
        .def_rw("compute_I0_direct", &SolverConfig::compute_I0_direct)
        .def_rw("compute_dwr_bound", &SolverConfig::compute_dwr_bound)
        .def_rw("use_diagonal_balancing", &SolverConfig::use_diagonal_balancing)
        .def_rw("use_r0_start", &SolverConfig::use_r0_start)
        .def_rw("adaptive_tol", &SolverConfig::adaptive_tol)
        .def_rw("warm_start_max_dE_eV", &SolverConfig::warm_start_max_dE_eV)
        .def_rw("pmg_l_coarse", &SolverConfig::pmg_l_coarse)
        .def_rw("pmg_t_thresh", &SolverConfig::pmg_t_thresh)
        .def_rw("sweep_group_size", &SolverConfig::sweep_group_size)
        .def_rw("sweep_max_order", &SolverConfig::sweep_max_order)
        .def_rw("sweep_omega", &SolverConfig::sweep_omega)
        .def_rw("omega_arnoldi_m", &SolverConfig::omega_arnoldi_m)
        .def_rw("dag_ordering", &SolverConfig::dag_ordering)
        .def_rw("dag_symmetric_sgs", &SolverConfig::dag_symmetric_sgs)
        .def_rw("dag_max_sweeps", &SolverConfig::dag_max_sweeps)
        .def_rw("enable_reflection_symmetry", &SolverConfig::enable_reflection_symmetry)
        .def_rw("cbs_use_osnabrugge_shift", &SolverConfig::cbs_use_osnabrugge_shift)
        .def_rw("cocg_block_atoms", &SolverConfig::cocg_block_atoms)
        .def_rw("pcocr_block_size", &SolverConfig::pcocr_block_size)
        .def_rw("pcocr_recycle_k", &SolverConfig::pcocr_recycle_k)
        .def_rw("star_root_atoms", &SolverConfig::star_root_atoms)
        .def_rw("ramsauer_t_cutoff", &SolverConfig::ramsauer_t_cutoff);

    nb::class_<DetectorGrid>(m, "DetectorGrid")
        .def(nb::init<>())
        .def_rw("theta_ext_deg", &DetectorGrid::theta_ext_deg)
        .def_rw("phi_ext_deg", &DetectorGrid::phi_ext_deg)
        .def("size", &DetectorGrid::size);

    nb::class_<PostConfig>(m, "PostConfig")
        .def(nb::init<>())
        .def_rw("pol_mode", &PostConfig::pol_mode)
        .def_rw("pol_theta_deg", &PostConfig::pol_theta_deg)
        .def_rw("pol_phi_deg", &PostConfig::pol_phi_deg)
        .def_rw("use_pol_vec", &PostConfig::use_pol_vec)
        .def_rw("light_theta_deg", &PostConfig::light_theta_deg)
        .def_rw("light_phi_deg", &PostConfig::light_phi_deg)
        .def_rw("light_pol_alpha_deg", &PostConfig::light_pol_alpha_deg)
        .def_rw("fixed_crystal", &PostConfig::fixed_crystal)
        .def_rw("barrier_model", &PostConfig::barrier_model)
        .def_rw("jennings_z_im_A", &PostConfig::jennings_z_im_A)
        .def_rw("jennings_lambda_inv_A", &PostConfig::jennings_lambda_inv_A)
        .def_rw("z_surf_softplus_tau_A", &PostConfig::z_surf_softplus_tau_A)
        .def_rw("apply_snell_jacobian", &PostConfig::apply_snell_jacobian)
        .def_rw("cone_sigma_deg", &PostConfig::cone_sigma_deg)
        .def_rw("farfield_dw", &PostConfig::farfield_dw)
        .def_rw("farfield_dw_correlated", &PostConfig::farfield_dw_correlated)
        .def_rw("store_detector_amps", &PostConfig::store_detector_amps)
        .def_rw("store_per_emitter", &PostConfig::store_per_emitter)
        .def_rw("device", &PostConfig::device);

    nb::class_<ErrorCertificate>(m, "ErrorCertificate")
        .def(nb::init<>())
        .def_ro("krylov_rel_residual", &ErrorCertificate::krylov_rel_residual)
        .def_ro("lmax_truncation_bound", &ErrorCertificate::lmax_truncation_bound)
        .def_ro("fmm_multipole_bound", &ErrorCertificate::fmm_multipole_bound)
        .def_ro("total_estimated_bound", &ErrorCertificate::total_estimated_bound)
        .def_ro("dof_compression_ratio", &ErrorCertificate::dof_compression_ratio)
        .def_ro("lmax_min_used", &ErrorCertificate::lmax_min_used)
        .def_ro("lmax_max_used", &ErrorCertificate::lmax_max_used)
        .def_ro("dwr_functional_bound", &ErrorCertificate::dwr_functional_bound);

    nb::class_<StageTimings>(m, "StageTimings")
        .def(nb::init<>())
        .def_ro("potential_ms", &StageTimings::potential_ms)
        .def_ro("phase_shifts_ms", &StageTimings::phase_shifts_ms)
        .def_ro("tmatrix_ms", &StageTimings::tmatrix_ms)
        .def_ro("propagator_build_ms", &StageTimings::propagator_build_ms)
        .def_ro("fmm_build_ms", &StageTimings::fmm_build_ms)
        .def_ro("preconditioner_ms", &StageTimings::preconditioner_ms)
        .def_ro("solve_ms", &StageTimings::solve_ms)
        .def_ro("post_ms", &StageTimings::post_ms)
        .def_ro("total_ms", &StageTimings::total_ms)
        .def_ro("host_rss_mib", &StageTimings::host_rss_mib)
        .def_ro("gpu_vram_mib", &StageTimings::gpu_vram_mib)
        .def_ro("iterations", &StageTimings::iterations)
        .def_ro("restart_cycles", &StageTimings::restart_cycles)
        .def_ro("final_rel_residual", &StageTimings::final_rel_residual)
        .def_ro("estimated_spectral_radius", &StageTimings::estimated_spectral_radius)
        .def_ro("requested_method", &StageTimings::requested_method)
        .def_ro("method_used", &StageTimings::method_used)
        .def_ro("device_used", &StageTimings::device_used)
        .def_ro("precision_used", &StageTimings::precision_used)
        .def_ro("fallback_reason", &StageTimings::fallback_reason)
        .def_ro("formulation_used", &StageTimings::formulation_used)
        .def_ro("propagator_used", &StageTimings::propagator_used)
        .def_ro("simd_isa_used", &StageTimings::simd_isa_used);

    nb::class_<SolverOutput>(m, "SolverOutput")
        .def_ro("n_atoms", &SolverOutput::n_atoms)
        .def_ro("n_dim", &SolverOutput::n_dim)
        .def_ro("q_rhs", &SolverOutput::q_rhs)
        .def_ro("formulation_used", &SolverOutput::formulation_used)
        .def_ro("C_total", &SolverOutput::C_total)
        .def_ro("C_direct", &SolverOutput::C_direct)
        .def_ro("certificate", &SolverOutput::certificate)
        .def_ro("timings", &SolverOutput::timings);

    nb::class_<PostResult>(m, "PostResult")
        .def_ro("energy_ext_eV", &PostResult::energy_ext_eV)
        .def_ro("intensity", &PostResult::intensity)
        .def_ro("intensity_direct", &PostResult::intensity_direct)
        .def_ro("chi", &PostResult::chi)
        .def_ro("per_emitter_intensity", &PostResult::per_emitter_intensity)
        .def_ro("detector_amps", &PostResult::detector_amps)
        .def_ro("certificate", &PostResult::certificate)
        .def_ro("timings", &PostResult::timings);

    nb::class_<EdgeDPResult>(m, "EdgeDPResult")
        .def_ro("post", &EdgeDPResult::post)
        .def_ro("n_orders", &EdgeDPResult::n_orders)
        .def_ro("q_rhs", &EdgeDPResult::q_rhs)
        .def_ro("order_amps", &EdgeDPResult::order_amps)
        .def_ro("timings", &EdgeDPResult::timings);

    // =========================================================================
    // Pipeline, Propagator, Solver, Post, Special Math & Telemetry APIs
    // =========================================================================
    m.def("parse_phagen",
          [](const std::string& path, int l_max_target) {
              nb::gil_scoped_release release;
              return parse_phagen_file(path, l_max_target);
          },
          nb::arg("path"), nb::arg("l_max_target") = -1);

    m.def("parse_edac",
          [](const std::string& path, int l_max_target) {
              nb::gil_scoped_release release;
              return parse_edac_phase_file(path, l_max_target);
          },
          nb::arg("path"), nb::arg("l_max_target") = -1);

    m.def("parse_cube_dft",
          [](const std::string& vtot_path, const std::string& rho_path) {
              nb::gil_scoped_release release;
              return parse_cube_dft_file(vtot_path, rho_path);
          },
          nb::arg("vtot_path"), nb::arg("rho_path") = "");

    m.def("compute_potential",
          [](const ClusterSpec& cluster, const InitialStateSpec& init_state,
             const PotentialConfig& cfg, const DftGridData* dft) {
              nb::gil_scoped_release release;
              return build_cluster_potential(cluster, init_state, cfg, dft, nullptr);
          },
          nb::arg("cluster"), nb::arg("init_state"),
          nb::arg("pot_cfg") = PotentialConfig(), nb::arg("dft_grid") = nullptr);

    m.def("compute_phase_shifts",
          [](const ClusterSpec& cluster, const ClusterPotentialData& pot,
             const InitialStateSpec& init_state, const std::vector<double>& energies,
             const PotentialConfig& cfg) {
              nb::gil_scoped_release release;
              return compute_phase_shifts(cluster, pot, init_state, energies, cfg, nullptr);
          },
          nb::arg("cluster"), nb::arg("pot"), nb::arg("init_state"),
          nb::arg("energies"), nb::arg("pot_cfg") = PotentialConfig());

    m.def("compute_tmatrix",
          [](const PhaseShiftTable& phases, const ClusterSpec& cluster,
             const PotentialConfig& cfg, double temperature_K, bool thermal_enabled) {
              nb::gil_scoped_release release;
              return compute_tmatrix(phases, cluster, cfg, temperature_K, thermal_enabled, nullptr);
          },
          nb::arg("phases"), nb::arg("cluster"),
          nb::arg("pot_cfg") = PotentialConfig(),
          nb::arg("temperature_K") = 300.0, nb::arg("thermal_enabled") = true);

    m.def("build_rtr_plan",
          [](const ClusterSpec& cluster, c64 k_tilde, const PropagatorConfig& cfg,
             const TMatrixTable* tmat, int energy_idx) {
              nb::gil_scoped_release release;
              return build_rtr_plan(cluster, k_tilde, cfg, tmat, energy_idx, nullptr);
          },
          nb::arg("cluster"), nb::arg("k_tilde"),
          nb::arg("prop_cfg") = PropagatorConfig(),
          nb::arg("tmat") = nullptr, nb::arg("energy_idx") = 0);

    m.def("update_rtr_energy",
          [](RTRPlan& plan, const ClusterSpec& cluster, c64 k_tilde,
             const PropagatorConfig& cfg, const TMatrixTable* tmat, int energy_idx) {
              nb::gil_scoped_release release;
              update_rtr_energy(plan, cluster, k_tilde, cfg, tmat, energy_idx);
          },
          nb::arg("plan"), nb::arg("cluster"), nb::arg("k_tilde"),
          nb::arg("prop_cfg") = PropagatorConfig(),
          nb::arg("tmat") = nullptr, nb::arg("energy_idx") = 0);

    m.def("apply_g0",
          [](const RTRPlan& plan,
             nb::ndarray<const c64, nb::device::cpu> x,
             bool transpose,
             bool conjugate,
             nb::object device_obj) -> nb::object {
              const size_t ndim = x.ndim();
              if (ndim != 1 && ndim != 2) {
                  throw std::invalid_argument(
                      "apply_g0: x must be a 1D [n_dim] or 2D [n_dim, q] complex128 array");
              }
              const size_t n_dim = x.shape(0);
              if (n_dim != static_cast<size_t>(plan.n_dim)) {
                  throw std::invalid_argument("apply_g0: x.shape[0] does not match plan.n_dim");
              }
              const size_t q = (ndim == 1) ? 1 : x.shape(1);
              DeviceMode dev = parse_device_mode_nb(device_obj);
              if (q == 0 || n_dim == 0) {
                  if (ndim == 1) {
                      return nb::cast(vec_to_nb1d(std::vector<c64>(n_dim, c64(0.0, 0.0))));
                  }
                  return nb::cast(vec_to_nb2d(std::vector<c64>(n_dim * q, c64(0.0, 0.0)), n_dim, q));
              }

              std::vector<c64> x_buf(n_dim * q);
              const int64_t s0 = x.stride(0);
              const c64* ptr = x.data();
              if (ndim == 1) {
                  for (size_t i = 0; i < n_dim; ++i) {
                      x_buf[i] = ptr[static_cast<int64_t>(i) * s0];
                  }
              } else {
                  const int64_t s1 = x.stride(1);
                  for (size_t i = 0; i < n_dim; ++i) {
                      for (size_t j = 0; j < q; ++j) {
                          x_buf[i * q + j] =
                              ptr[static_cast<int64_t>(i) * s0 + static_cast<int64_t>(j) * s1];
                      }
                  }
              }

              std::vector<c64> y_buf(n_dim * q, c64(0.0, 0.0));
              {
                  nb::gil_scoped_release release;
                  bool used_gpu = false;
                  if (dev == DeviceMode::GPU && cuda_available()) {
                      const CudaBackendOps* ops = get_cuda_backend();
                      if (ops && ops->apply_g0_host_f64) {
                          used_gpu = ops->apply_g0_host_f64(
                              plan, x_buf.data(), y_buf.data(), static_cast<int>(q), transpose, conjugate);
                      }
                  }
                  if (!used_gpu) {
                      apply_g0_cpu_f64(plan, x_buf.data(), y_buf.data(),
                                       static_cast<int>(q), transpose, conjugate);
                  }
              }

              if (ndim == 1) {
                  return nb::cast(vec_to_nb1d(std::move(y_buf)));
              }
              return nb::cast(vec_to_nb2d(std::move(y_buf), n_dim, q));
          },
          nb::arg("plan"), nb::arg("x"),
          nb::arg("transpose") = false, nb::arg("conjugate") = false,
          nb::arg("device") = "auto");

    m.def("apply_g0",
          [](const FmmPlan& plan,
             nb::ndarray<const c64, nb::device::cpu> x,
             bool transpose,
             bool conjugate,
             nb::object device_obj) -> nb::object {
              const size_t ndim = x.ndim();
              if (ndim != 1 && ndim != 2) {
                  throw std::invalid_argument(
                      "apply_g0: x must be a 1D [n_dim] or 2D [n_dim, q] complex128 array");
              }
              const size_t n_dim = x.shape(0);
              if (n_dim != static_cast<size_t>(plan.n_dim)) {
                  throw std::invalid_argument("apply_g0: x.shape[0] does not match plan.n_dim");
              }
              const size_t q = (ndim == 1) ? 1 : x.shape(1);
              (void)parse_device_mode_nb(device_obj);
              if (q == 0 || n_dim == 0) {
                  if (ndim == 1) {
                      return nb::cast(vec_to_nb1d(std::vector<c64>(n_dim, c64(0.0, 0.0))));
                  }
                  return nb::cast(vec_to_nb2d(std::vector<c64>(n_dim * q, c64(0.0, 0.0)), n_dim, q));
              }

              std::vector<c64> x_buf(n_dim * q);
              const int64_t s0 = x.stride(0);
              const c64* ptr = x.data();
              if (ndim == 1) {
                  for (size_t i = 0; i < n_dim; ++i) {
                      x_buf[i] = ptr[static_cast<int64_t>(i) * s0];
                  }
              } else {
                  const int64_t s1 = x.stride(1);
                  for (size_t i = 0; i < n_dim; ++i) {
                      for (size_t j = 0; j < q; ++j) {
                          x_buf[i * q + j] =
                              ptr[static_cast<int64_t>(i) * s0 + static_cast<int64_t>(j) * s1];
                      }
                  }
              }

              std::vector<c64> y_buf(n_dim * q, c64(0.0, 0.0));
              {
                  nb::gil_scoped_release release;
                  apply_g0_fmm(plan, x_buf.data(), y_buf.data(),
                               static_cast<int>(q), transpose, conjugate);
              }

              if (ndim == 1) {
                  return nb::cast(vec_to_nb1d(std::move(y_buf)));
              }
              return nb::cast(vec_to_nb2d(std::move(y_buf), n_dim, q));
          },
          nb::arg("plan"), nb::arg("x"),
          nb::arg("transpose") = false, nb::arg("conjugate") = false,
          nb::arg("device") = "auto");

    m.def("build_fmm_plan",
          [](const ClusterSpec& cluster, c64 k_tilde, const FmmConfig& fmm_cfg,
             const PropagatorConfig& prop_cfg, const TMatrixTable* tmat, int energy_idx) {
              nb::gil_scoped_release release;
              return build_fmm_plan(cluster, k_tilde, fmm_cfg, prop_cfg, tmat, energy_idx, nullptr);
          },
          nb::arg("cluster"), nb::arg("k_tilde"),
          nb::arg("fmm_cfg") = FmmConfig(), nb::arg("prop_cfg") = PropagatorConfig(),
          nb::arg("tmat") = nullptr, nb::arg("energy_idx") = 0);

    m.def("update_fmm_energy",
          [](FmmPlan& plan, const ClusterSpec& cluster, c64 k_tilde,
             const FmmConfig& fmm_cfg, const PropagatorConfig& prop_cfg,
             const TMatrixTable* tmat, int energy_idx) {
              nb::gil_scoped_release release;
              update_fmm_energy(plan, cluster, k_tilde, fmm_cfg, prop_cfg, tmat, energy_idx);
          },
          nb::arg("fmm_plan"), nb::arg("cluster"), nb::arg("k_tilde"),
          nb::arg("fmm_cfg") = FmmConfig(), nb::arg("prop_cfg") = PropagatorConfig(),
          nb::arg("tmat") = nullptr, nb::arg("energy_idx") = 0);

    m.def("build_canonical_rhs",
          [](const ClusterSpec& cluster, int emitter_atom_idx, int l_core,
             const std::vector<int>& atom_lmax, const std::vector<int>& atom_offset,
             const TMatrixTable& tmat, int energy_idx) {
              std::vector<c64> C0;
              int q = 0;
              {
                  nb::gil_scoped_release release;
                  build_canonical_rhs(cluster, emitter_atom_idx, l_core, atom_lmax,
                                      atom_offset, tmat, energy_idx, C0, q);
              }
              return vec_to_nb2d(std::move(C0), static_cast<size_t>(atom_offset.back()),
                                 static_cast<size_t>(q));
          });

    m.def("build_initial_state_rhs",
          [](const ClusterSpec& cluster, const InitialStateSpec& init_state,
             const std::vector<int>& atom_lmax, const std::vector<int>& atom_offset,
             const TMatrixTable& tmat, int energy_idx) {
              std::vector<c64> C0;
              int q = 0;
              {
                  nb::gil_scoped_release release;
                  build_initial_state_rhs(cluster, init_state, atom_lmax, atom_offset,
                                          tmat, energy_idx, C0, q);
              }
              return vec_to_nb2d(std::move(C0), static_cast<size_t>(atom_offset.back()),
                                 static_cast<size_t>(q));
          });

    m.def("build_reciprocity_rhs",
          [](const ClusterSpec& cluster, const std::vector<int>& atom_lmax,
             const std::vector<int>& atom_offset, const TMatrixTable& tmat,
             int energy_idx, const DetectorGrid& grid, const PostConfig& post_cfg,
             const DftGridData* dft) {
              size_t n_dim = static_cast<size_t>(atom_offset.back());
              size_t m_det = static_cast<size_t>(grid.size());
              std::vector<c64> P(n_dim * m_det);
              {
                  nb::gil_scoped_release release;
                  build_reciprocity_rhs(cluster, atom_lmax, atom_offset, tmat, energy_idx,
                                        grid, post_cfg, dft, P.data(), nullptr);
              }
              return vec_to_nb2d(std::move(P), n_dim, m_det);
          },
          nb::arg("cluster"), nb::arg("atom_lmax"), nb::arg("atom_offset"),
          nb::arg("tmat"), nb::arg("energy_idx"), nb::arg("grid"),
          nb::arg("post_cfg") = PostConfig(), nb::arg("dft_grid") = nullptr);

    m.def("estimate_spectral_radius",
          [](const RTRPlan& plan, const TMatrixTable& tmat, int energy_idx,
             bool thermal, int n_power_steps, const FmmPlan* fmm_plan) {
              nb::gil_scoped_release release;
              return estimate_spectral_radius(plan, tmat, energy_idx, thermal, n_power_steps, fmm_plan);
          },
          nb::arg("plan"), nb::arg("tmat"), nb::arg("energy_idx") = 0,
          nb::arg("thermal") = true, nb::arg("n_power_steps") = 3,
          nb::arg("fmm_plan") = nullptr);

    m.def("run_solver",
          [](const ClusterSpec& cluster, const InitialStateSpec& init_state,
             const TMatrixTable& tmat, int energy_idx, const RTRPlan& plan,
             const SolverConfig& cfg, const FmmPlan* fmm_plan,
             const std::vector<c64>* warm_guess, int emitter_atom_idx) {
              nb::gil_scoped_release release;
              return solve_ms_forward(cluster, init_state, emitter_atom_idx, tmat,
                                      energy_idx, plan, cfg, fmm_plan, warm_guess);
          },
          nb::arg("cluster"), nb::arg("init_state"), nb::arg("tmat"),
          nb::arg("energy_idx"), nb::arg("plan"),
          nb::arg("solv_cfg") = SolverConfig(), nb::arg("fmm_plan") = nullptr,
          nb::arg("warm_guess") = nullptr, nb::arg("emitter_atom_idx") = -1);

    m.def("run_reciprocity_solver",
          [](const ClusterSpec& cluster, const TMatrixTable& tmat, int energy_idx,
             const RTRPlan& plan,
             nb::ndarray<c64, nb::ndim<2>, nb::c_contig, nb::device::cpu> P_rhs,
             const SolverConfig& cfg, const FmmPlan* fmm_plan,
             const std::vector<c64>* warm_guess) {
              int m_det = static_cast<int>(P_rhs.shape(1));
              const c64* ptr = P_rhs.data();
              nb::gil_scoped_release release;
              return solve_ms_reciprocity(cluster, tmat, energy_idx, plan, cfg,
                                          ptr, m_det, fmm_plan, warm_guess);
          },
          nb::arg("cluster"), nb::arg("tmat"), nb::arg("energy_idx"),
          nb::arg("plan"), nb::arg("P_rhs"),
          nb::arg("solv_cfg") = SolverConfig(), nb::arg("fmm_plan") = nullptr,
          nb::arg("warm_guess") = nullptr);

    m.def("run_edgedp",
          [](const ClusterSpec& cluster, const InitialStateSpec& init_state,
             const TMatrixTable& tmat, int energy_idx, const DetectorGrid& grid,
             const PropagatorConfig& prop_cfg, const PostConfig& post_cfg) {
              nb::gil_scoped_release release;
              return run_edgedp(cluster, init_state, tmat, energy_idx, grid, prop_cfg, post_cfg);
          },
          nb::arg("cluster"), nb::arg("init_state"), nb::arg("tmat"),
          nb::arg("energy_idx"), nb::arg("grid"),
          nb::arg("prop_cfg") = PropagatorConfig(), nb::arg("post_cfg") = PostConfig());

    m.def("run_post",
          [](const ClusterSpec& cluster, const InitialStateSpec& init_state,
             const TMatrixTable& tmat, int energy_idx,
             nb::ndarray<c64, nb::ndim<2>, nb::c_contig, nb::device::cpu> coeffs,
             const DetectorGrid& grid, const PostConfig& post_cfg,
             std::vector<int> atom_lmax, std::vector<int> atom_offset,
             const std::vector<c64>* C_direct, const DftGridData* dft,
             bool is_reciprocity) {
              if (atom_lmax.empty() || atom_offset.empty()) {
                  int n_at = cluster.n_atoms();
                  atom_lmax.resize(n_at);
                  atom_offset.assign(n_at + 1, 0);
                  for (int a = 0; a < n_at; ++a) {
                      int l_site = !tmat.per_atom_lmax.empty()
                                       ? tmat.atom_effective_lmax(energy_idx, a, n_at)
                                       : cluster.atom_lmax(a);
                      atom_lmax[a] = l_site;
                      atom_offset[a + 1] = atom_offset[a] + n_channels(l_site);
                  }
              }
              int q_cols = static_cast<int>(coeffs.shape(1));
              const c64* ptr = coeffs.data();
              nb::gil_scoped_release release;
              if (is_reciprocity) {
                  return eval_post_reciprocity(cluster, init_state, atom_lmax, atom_offset,
                                               tmat, energy_idx, ptr, grid, post_cfg, dft);
              }
              return eval_post_forward(cluster, init_state, atom_lmax, atom_offset, tmat,
                                       energy_idx, ptr, q_cols, grid, post_cfg,
                                       C_direct ? C_direct->data() : nullptr, dft);
          },
          nb::arg("cluster"), nb::arg("init_state"), nb::arg("tmat"),
          nb::arg("energy_idx"), nb::arg("coeffs"), nb::arg("grid"),
          nb::arg("post_cfg") = PostConfig(),
          nb::arg("atom_lmax") = std::vector<int>{},
          nb::arg("atom_offset") = std::vector<int>{},
          nb::arg("C_direct") = nullptr,
          nb::arg("dft_grid") = nullptr, nb::arg("is_reciprocity") = false);

    m.def("apply_domain_average",
          [](const DetectorGrid& grid, PostResult single_domain,
             const std::vector<std::array<double, 9>>& domain_rotations) {
              if (single_domain.chi.size() != single_domain.intensity.size()) {
                  single_domain.chi.assign(single_domain.intensity.size(), 0.0);
              }
              nb::gil_scoped_release release;
              return apply_symmetry_domain_average(grid, single_domain, domain_rotations);
          },
          nb::arg("grid"), nb::arg("single_domain"), nb::arg("domain_rotations"));

    m.def("eval_smooth_barrier_1d",
          [](double E_ext_eV, double theta_ext_rad, double V0_eV, double V_MT0_eV,
             const PostConfig& cfg, const DftGridData* dft) {
              c64 r_bar(0.0, 0.0);
              c64 t_bar(0.0, 0.0);
              {
                  nb::gil_scoped_release release;
                  t_bar = eval_smooth_barrier_1d(E_ext_eV, theta_ext_rad, V0_eV,
                                                 V_MT0_eV, cfg, dft, &r_bar);
              }
              return std::make_pair(t_bar, r_bar);
          },
          nb::arg("E_ext_eV"), nb::arg("theta_ext_rad"), nb::arg("V0_eV"),
          nb::arg("V_MT0_eV") = 0.0, nb::arg("post_cfg") = PostConfig(),
          nb::arg("dft_grid") = nullptr);

    m.def("compute_adjoint_gradients",
          [](const ClusterSpec& cluster, const InitialStateSpec& init_state,
             const TMatrixTable& tmat, int energy_idx, const DetectorGrid& grid,
             const SolverConfig& solv_cfg, const PropagatorConfig& prop_cfg,
             const PostConfig& post_cfg,
             nb::object target_obj,
             nb::object weights_obj,
             const DftGridData* dft_grid,
             nb::object custom_dl_obj,
             nb::object domain_rot_obj,
             bool domain_average_after) {
              std::vector<double> target_intensity = parse_opt_vec_double_nb(target_obj, "target_intensity");
              std::vector<double> weights = parse_opt_vec_double_nb(weights_obj, "weights");
              std::vector<double> custom_dL_dI = parse_opt_vec_double_nb(custom_dl_obj, "custom_dL_dI");
              std::vector<std::array<double, 9>> domain_rotations = parse_opt_domain_rotations_nb(domain_rot_obj);
              AdjointGradResult res;
              {
                  nb::gil_scoped_release release;
                  res = compute_adjoint_position_gradients(
                      cluster, init_state, tmat, energy_idx, grid, solv_cfg, prop_cfg, post_cfg,
                      target_intensity, weights, dft_grid, custom_dL_dI, domain_rotations,
                      domain_average_after);
              }
              nb::dict d;
              d["grad_R"] = vec_to_nb2d(std::move(res.grad_R),
                                        static_cast<size_t>(cluster.n_atoms()), 3);
              d["intensity"] = vec_to_nb1d(std::move(res.intensity));
              d["intensity_direct"] = vec_to_nb1d(std::move(res.intensity_direct));
              d["chi"] = vec_to_nb1d(std::move(res.chi));
              d["loss"] = res.loss;
              d["timings"] = timings_to_nbdict(res.timings);
              return d;
          },
          nb::arg("cluster"), nb::arg("init_state"), nb::arg("tmat"),
          nb::arg("energy_idx"), nb::arg("grid"),
          nb::arg("solv_cfg") = SolverConfig(), nb::arg("prop_cfg") = PropagatorConfig(),
          nb::arg("post_cfg") = PostConfig(),
          nb::arg("target_intensity") = nb::none(),
          nb::arg("weights") = nb::none(),
          nb::arg("dft_grid") = nullptr,
          nb::arg("custom_dL_dI") = nb::none(),
          nb::arg("domain_rotations") = nb::none(),
          nb::arg("domain_average_after") = false);

    m.def("compute_parameter_gradients",
          [](const ClusterSpec& cluster, const InitialStateSpec& init_state,
             const TMatrixTable& tmat, int energy_idx, const DetectorGrid& grid,
             const SolverConfig& solv_cfg, const PropagatorConfig& prop_cfg,
             const PostConfig& post_cfg,
             nb::object target_obj,
             nb::object weights_obj,
             const DftGridData* dft_grid,
             nb::object custom_dl_obj) {
              std::vector<double> target_intensity = parse_opt_vec_double_nb(target_obj, "target_intensity");
              std::vector<double> weights = parse_opt_vec_double_nb(weights_obj, "weights");
              std::vector<double> custom_dL_dI = parse_opt_vec_double_nb(custom_dl_obj, "custom_dL_dI");
              AdjointParamGradResult res;
              {
                  nb::gil_scoped_release release;
                  res = compute_parameter_gradients(
                      cluster, init_state, tmat, energy_idx, grid, solv_cfg, prop_cfg, post_cfg,
                      target_intensity, weights, dft_grid, custom_dL_dI);
              }
              nb::dict d;
              d["loss"] = res.loss;
              d["grad_V0"] = res.grad_V0;
              d["grad_imfp"] = res.grad_imfp;
              d["grad_u2"] = res.grad_u2;
              d["grad_s02"] = res.grad_s02;
              d["intensity"] = vec_to_nb1d(std::move(res.intensity));
              d["intensity_direct"] = vec_to_nb1d(std::move(res.intensity_direct));
              d["timings"] = timings_to_nbdict(res.timings);
              return d;
          },
          nb::arg("cluster"), nb::arg("init_state"), nb::arg("tmat"),
          nb::arg("energy_idx"), nb::arg("grid"),
          nb::arg("solv_cfg") = SolverConfig(), nb::arg("prop_cfg") = PropagatorConfig(),
          nb::arg("post_cfg") = PostConfig(),
          nb::arg("target_intensity") = nb::none(),
          nb::arg("weights") = nb::none(),
          nb::arg("dft_grid") = nullptr,
          nb::arg("custom_dL_dI") = nb::none());

    m.def("run_ped_scan",
          [](const ClusterSpec& cluster, const InitialStateSpec& init_state,
             const PotentialConfig& pot_cfg, const PropagatorConfig& prop_cfg,
             const FmmConfig& fmm_cfg, const SolverConfig& solv_cfg,
             const PostConfig& post_cfg, const DetectorGrid& grid,
             const std::vector<double>& energies_ext_eV,
             const PhaseShiftTable* external_phases, const DftGridData* dft) {
              if (grid.size() <= 0) throw std::invalid_argument("grid must be non-empty");
              if (energies_ext_eV.empty()) throw std::invalid_argument("energies must be non-empty");
              nb::gil_scoped_release release;
              return run_ped_scan(cluster, init_state, pot_cfg, prop_cfg, fmm_cfg,
                                  solv_cfg, post_cfg, grid, energies_ext_eV,
                                  external_phases, dft);
          },
          nb::arg("cluster"), nb::arg("init_state"),
          nb::arg("pot_cfg") = PotentialConfig(), nb::arg("prop_cfg") = PropagatorConfig(),
          nb::arg("fmm_cfg") = FmmConfig(), nb::arg("solv_cfg") = SolverConfig(),
          nb::arg("post_cfg") = PostConfig(), nb::arg("grid") = DetectorGrid(),
          nb::arg("energies") = std::vector<double>{}, nb::arg("external_phases") = nullptr,
          nb::arg("dft_grid") = nullptr);

    m.def("math_special_selftest", []() {
        nb::gil_scoped_release release;
        return math::run_math_special_selftest();
    });

    m.def("eval_sph_harm",
          [](int l_max, const std::vector<double>& theta_rad,
             const std::vector<double>& phi_rad) {
              std::vector<c64> out;
              {
                  nb::gil_scoped_release release;
                  math::eval_sph_harm_batch(l_max, theta_rad, phi_rad, out);
              }
              return vec_to_nb2d(std::move(out), theta_rad.size(),
                                 static_cast<size_t>(n_channels(l_max)));
          });

    m.def("eval_sph_hankel1",
          [](int l_max, const std::vector<c64>& z) {
              std::vector<c64> out;
              {
                  nb::gil_scoped_release release;
                  math::eval_sph_hankel1_batch(l_max, z, out);
              }
              return vec_to_nb2d(std::move(out), z.size(), static_cast<size_t>(l_max + 1));
          });

    m.def("eval_wigner_d",
          [](int l_max, const std::vector<double>& beta_rad) {
              std::vector<double> out;
              {
                  nb::gil_scoped_release release;
                  math::eval_wigner_d_batch(l_max, beta_rad, out);
              }
              return vec_to_nb2d(std::move(out), beta_rad.size(),
                                 static_cast<size_t>(math::wigner_d_total_size(l_max)));
          });

    m.def("gaunt_coeff", &math::gaunt_coeff);
    m.def("compute_debye_u2_3d", &compute_debye_u2_3d,
          nb::arg("mass_amu"), nb::arg("debye_temp_K"), nb::arg("temperature_K"),
          nb::arg("include_zpm") = true);
    m.def("compute_einstein_u2_3d", &compute_einstein_u2_3d,
          nb::arg("mass_amu"), nb::arg("einstein_temp_K"), nb::arg("temperature_K"),
          nb::arg("include_zpm") = true);
    m.def("compute_correlated_debye_msrd", &compute_correlated_debye_msrd,
          nb::arg("R_A"), nb::arg("mass_a_amu"), nb::arg("mass_b_amu"),
          nb::arg("debye_temp_K"), nb::arg("temperature_K"),
          nb::arg("rho_g_cm3") = 0.0, nb::arg("include_zpm") = true);

    m.def("cpu_info", []() {
        CpuCapabilities caps = detect_cpu_capabilities();
        BlasThreadStatus bt = query_blas_threads();
        nb::dict d;
        d["simd_isa"] = simd_isa_name(caps.best_isa);
        d["hw_threads"] = caps.hw_threads;
        d["sse42"] = caps.has_sse42;
        d["avx2"] = caps.has_avx2;
        d["fma"] = caps.has_fma;
        d["avx512f"] = caps.has_avx512f;
        d["has_openblas"] = bt.has_openblas;
        d["openblas_threads"] = bt.openblas_threads;
        d["has_mkl"] = bt.has_mkl;
        d["mkl_threads"] = bt.mkl_threads;
        d["has_blis"] = bt.has_blis;
        d["blis_threads"] = bt.blis_threads;
        return d;
    });

    m.def("gpu_info", []() {
        nb::dict d;
        d["cuda_compiled"] = cuda_compiled();
        d["cuda_available"] = cuda_available();
        d["vram_used_mib"] = gpu_vram_used_mib();
        d["vram_free_mib"] = gpu_vram_free_mib();
        d["vram_total_mib"] = gpu_vram_total_mib();
        return d;
    });

    m.def("trim_workspace_pool", []() {
        nb::gil_scoped_release release;
        korringa::trim_workspace_pool();
    });

    m.def("detect_surface_point_group",
          [](const ClusterSpec& cluster, int emitter_atom_idx, double tol_A) {
              PointGroupInfo pg = detect_surface_point_group(cluster, emitter_atom_idx, tol_A);
              nb::dict d;
              d["name"] = pg.name;
              d["point_group"] = pg.name;
              d["order"] = pg.order;
              d["group_order"] = pg.order;
              d["n_fold"] = pg.n_fold;
              d["has_mirror"] = pg.has_mirror;
              d["n_orbits"] = pg.n_orbits;
              d["atom_to_orbit"] = pg.atom_to_orbit;
              d["orbit_rep"] = pg.orbit_rep;
              d["orbit_mult"] = pg.orbit_mult;
              return d;
          },
          nb::arg("cluster"),
          nb::arg("emitter_atom_idx") = 0,
          nb::arg("tol_A") = 1e-4,
          "Detect exact surface point-group symmetry (C_6v..C_1) centered on the emitter atom.");

    m.def("backend_info", []() {
        CpuCapabilities caps = detect_cpu_capabilities();
        nb::dict d;
        d["cuda_compiled"] = cuda_compiled();
        d["cuda_available"] = cuda_available();
        d["simd_isa"] = simd_isa_name(caps.best_isa);
        d["hw_threads"] = caps.hw_threads;
        d["avx2"] = caps.has_avx2;
        d["fma"] = caps.has_fma;
        d["avx512f"] = caps.has_avx512f;
        d["vram_used_mib"] = gpu_vram_used_mib();
        d["vram_free_mib"] = gpu_vram_free_mib();
        d["vram_total_mib"] = gpu_vram_total_mib();
        d["host_rss_mib"] = current_host_rss_mib();
        d["peak_host_rss_mib"] = peak_host_rss_mib();
        return d;
    });

    m.def("version", []() { return std::string(korringa::version()); });
    m.def("abi_version", []() { return 1; });
    m.attr("__version__") = std::string(korringa::version());
    m.attr("_BINDING_BACKEND") = "nanobind";
    m.attr("_PYBIND_CAPI_DEPRECATED") = true;
    m.attr("DEVICE_MISMATCH_STATUS") = 92;
}
