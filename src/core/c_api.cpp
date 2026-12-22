/* SPDX-License-Identifier: GPL-3.0-or-later */

/**
 * @file c_api.cpp
 * @brief C17/C23 public ABI implementation (`libkorringa.so`) with version-negotiated
 *        structs, thread-local error capture, and C++20 exception boundaries.
 *
 * References:
 *   - J. Korringa, Physica 13, 392 (1947); W. Kohn and N. Rostoker, Phys. Rev. 94, 1111 (1954)
 *   - Versioned struct ABI negotiation (`copy_struct_from_user` pattern, ISO C17/C23).
 */

#include "korringa/korringa.h"

#include "korringa/cuda_backend.hpp"
#include "korringa/fmm.hpp"
#include "korringa/post.hpp"
#include "korringa/potential.hpp"
#include "korringa/propagator.hpp"
#include "korringa/solver.hpp"
#include "korringa/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

struct korringa_context {
    korringa::ClusterSpec cluster;
    korringa::InitialStateSpec init_state;
    uint32_t dirty_mask = KORRINGA_DIRTY_ALL;
};

namespace {

using namespace korringa;

static_assert(sizeof(int32_t) == sizeof(int) && alignof(int32_t) == alignof(int),
              "korringa C ABI assumes 32-bit int");

thread_local std::string g_last_error;

void clear_last_error() noexcept {
    g_last_error.clear();
}

void set_last_error(const char* msg) noexcept {
    try {
        g_last_error = (msg != nullptr) ? msg : "Unknown error";
    } catch (...) {
        // Never allow allocation failure in error reporting to unwind across C ABI.
    }
}

void set_last_error(const std::string& msg) noexcept {
    try {
        g_last_error = msg;
    } catch (...) {
    }
}

template <typename T>
korringa_status_t copy_struct_from_user(const T* user_ptr, T& out) noexcept {
    if (user_ptr == nullptr) {
        return KORRINGA_STATUS_NULL_POINTER;
    }
    uint32_t user_size = 0;
    std::memcpy(&user_size, user_ptr, sizeof(uint32_t));
    if (user_size < sizeof(uint32_t) || user_size > sizeof(T)) {
        return KORRINGA_STATUS_BAD_STRUCT_SIZE;
    }
    std::memset(&out, 0, sizeof(T));
    const size_t copy_bytes = std::min<size_t>(user_size, sizeof(T));
    std::memcpy(&out, user_ptr, copy_bytes);
    out.struct_size = sizeof(T);
    return KORRINGA_STATUS_OK;
}

korringa_status_t validate_output_result_header(const korringa_scan_result_t* out_res,
                                                uint32_t& user_size_out) noexcept {
    if (out_res == nullptr) {
        return KORRINGA_STATUS_NULL_POINTER;
    }
    uint32_t user_size = 0;
    std::memcpy(&user_size, out_res, sizeof(uint32_t));
    if (user_size < sizeof(uint32_t) || user_size > sizeof(korringa_scan_result_t)) {
        return KORRINGA_STATUS_BAD_STRUCT_SIZE;
    }
    user_size_out = user_size;
    return KORRINGA_STATUS_OK;
}

int32_t method_name_to_code(const std::string& name, SolverMethod requested) noexcept {
    if (name == "Auto") return static_cast<int32_t>(SolverMethod::Auto);
    if (name == "SS" || name == "SingleScattering") {
        return static_cast<int32_t>(SolverMethod::SingleScattering);
    }
    if (name == "DenseLU") return static_cast<int32_t>(SolverMethod::DenseLU);
    if (name == "DenseLU_FP16") return static_cast<int32_t>(SolverMethod::DenseLU_FP16);
    if (name == "FGMRES_P3_Ord2") return static_cast<int32_t>(SolverMethod::FGMRES_P3_Ord2);
    if (name == "FGMRES_P2_Core") return static_cast<int32_t>(SolverMethod::FGMRES_P2_Core);
    if (name == "CBS") return static_cast<int32_t>(SolverMethod::CBS);
    if (name == "EdgeDP" || name == "EdgeDP_Wynn") {
        return static_cast<int32_t>(SolverMethod::EdgeDP);
    }
    if (name == "SymLDL") return static_cast<int32_t>(SolverMethod::SymLDL);
    if (name == "COCG") return static_cast<int32_t>(SolverMethod::COCG);
    if (name == "BiCGSTAB_Tree") return static_cast<int32_t>(SolverMethod::BiCGSTAB_Tree);
    if (name == "FGMRES_Tree") return static_cast<int32_t>(SolverMethod::FGMRES_Tree);
    if (name == "FGMRES_PMultigrid") return static_cast<int32_t>(SolverMethod::FGMRES_PMultigrid);
    if (name == "OutwardSweep") return static_cast<int32_t>(SolverMethod::OutwardSweep);
    if (name == "FGMRES_Sweep") return static_cast<int32_t>(SolverMethod::FGMRES_Sweep);
    if (name == "RenormSeries_Omega") return static_cast<int32_t>(SolverMethod::RenormSeries_Omega);
    if (name == "EdgeDP_DAG") return static_cast<int32_t>(SolverMethod::EdgeDP_DAG);
    if (name == "Block_PCOCR" || name == "Block_PCOCR_pair2" || name == "Block_PCOCR_pair4") {
        return static_cast<int32_t>(SolverMethod::Block_PCOCR);
    }
    if (name == "Block_PCOCR_StarTree") {
        return static_cast<int32_t>(SolverMethod::Block_PCOCR_StarTree);
    }
    if (name == "Tree_Cheb4_RRE") {
        return static_cast<int32_t>(SolverMethod::Tree_Cheb4_RRE);
    }
    if (name == "Reflection2D") return static_cast<int32_t>(SolverMethod::DenseLU);
    return static_cast<int32_t>(requested);
}

int32_t device_name_to_code(const std::string& name, DeviceMode requested) noexcept {
    if (name == "CPU") return static_cast<int32_t>(DeviceMode::CPU);
    if (name == "GPU") return static_cast<int32_t>(DeviceMode::GPU);
    return static_cast<int32_t>(requested);
}

korringa_status_t parse_solver_options(const korringa_solver_options_t* opts,
                                       SolverConfig& solv_cfg,
                                       PropagatorConfig& prop_cfg,
                                       FmmConfig& fmm_cfg,
                                       PotentialConfig& pot_cfg,
                                       PostConfig& post_cfg) {
    if (opts == nullptr) {
        return KORRINGA_STATUS_OK;
    }

    korringa_solver_options_t o{};
    korringa_status_t st = copy_struct_from_user(opts, o);
    if (st != KORRINGA_STATUS_OK) {
        set_last_error("Invalid struct_size in korringa_solver_options_t");
        return st;
    }

    if (o.method_id < 0 || o.method_id > static_cast<int32_t>(SolverMethod::Tree_Cheb4_RRE)) {
        set_last_error("korringa_solver_options_t::method_id out of range");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }
    if (o.formulation_id < 0 || o.formulation_id > static_cast<int32_t>(Formulation::Reciprocity)) {
        set_last_error("korringa_solver_options_t::formulation_id out of range");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }
    if (o.precision_id < 0 || o.precision_id > static_cast<int32_t>(PrecisionMode::FP16_FP64)) {
        set_last_error("korringa_solver_options_t::precision_id out of range");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }
    if (o.device_id < 0 || o.device_id > static_cast<int32_t>(DeviceMode::GPU)) {
        set_last_error("korringa_solver_options_t::device_id out of range (expected 0=Auto, 1=CPU, 2=GPU)");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }
    if (o.max_iters < 0) {
        set_last_error("korringa_solver_options_t::max_iters must be >= 0");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(o.tol) || o.tol < 0.0) {
        set_last_error("korringa_solver_options_t::tol must be finite and >= 0");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }

    solv_cfg.method = static_cast<SolverMethod>(o.method_id);
    solv_cfg.formulation = static_cast<Formulation>(o.formulation_id);
    solv_cfg.precision = static_cast<PrecisionMode>(o.precision_id);
    solv_cfg.device = static_cast<DeviceMode>(o.device_id);
    if (o.max_iters > 0) {
        solv_cfg.max_iters = o.max_iters;
    }
    if (o.tol > 0.0) {
        solv_cfg.tol = o.tol;
    }
    solv_cfg.compute_dwr_bound = (o.use_dwr_bound != 0);
    solv_cfg.enable_reflection_symmetry = (o.enable_reflection_symmetry != 0);

    prop_cfg.precision = solv_cfg.precision;
    prop_cfg.device = solv_cfg.device;
    fmm_cfg.precision = solv_cfg.precision;
    fmm_cfg.device = solv_cfg.device;
    pot_cfg.device = solv_cfg.device;
    post_cfg.device = solv_cfg.device;
    return KORRINGA_STATUS_OK;
}

korringa_status_t validate_angle_grid(double ke_eV,
                                      size_t n_angles,
                                      const double* theta_deg,
                                      const double* phi_deg,
                                      DetectorGrid& grid) {
    if (!std::isfinite(ke_eV) || ke_eV <= 0.0) {
        set_last_error("ke_eV must be finite and > 0");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }
    if (n_angles == 0 || n_angles > static_cast<size_t>(std::numeric_limits<int>::max())) {
        set_last_error("n_angles must be in [1, INT_MAX]");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }
    if (theta_deg == nullptr || phi_deg == nullptr) {
        set_last_error("theta_deg and phi_deg must be non-null");
        return KORRINGA_STATUS_NULL_POINTER;
    }

    grid.theta_ext_deg.resize(n_angles);
    grid.phi_ext_deg.resize(n_angles);
    for (size_t i = 0; i < n_angles; ++i) {
        const double th = theta_deg[i];
        const double ph = phi_deg[i];
        if (!std::isfinite(th) || !std::isfinite(ph)) {
            set_last_error("theta_deg and phi_deg must contain only finite values");
            return KORRINGA_STATUS_INVALID_ARGUMENT;
        }
        grid.theta_ext_deg[i] = th;
        grid.phi_ext_deg[i] = ph;
    }
    return KORRINGA_STATUS_OK;
}

korringa_status_t write_scan_result(const PostResult& pr,
                                    SolverMethod requested_method,
                                    DeviceMode requested_device,
                                    uint32_t user_out_size,
                                    korringa_scan_result_t* out_res) {
    const size_t n_pts = pr.intensity.size();
    double* buf = nullptr;
    if (n_pts > 0) {
        buf = static_cast<double*>(std::malloc(n_pts * sizeof(double)));
        if (buf == nullptr) {
            set_last_error("Out of host memory allocating scan result intensity buffer");
            return KORRINGA_STATUS_RUNTIME_ERROR;
        }
        std::memcpy(buf, pr.intensity.data(), n_pts * sizeof(double));
    }

    korringa_scan_result_t tmp{};
    tmp.struct_size = user_out_size;
    tmp.n_points = n_pts;
    tmp.intensity = buf;
    tmp.iterations = static_cast<int32_t>(pr.timings.iterations);
    tmp.final_rel_residual = pr.timings.final_rel_residual;
    tmp.method_used_code = method_name_to_code(pr.timings.method_used, requested_method);
    tmp.device_used_code = device_name_to_code(pr.timings.device_used, requested_device);
    tmp.solve_ms = pr.timings.solve_ms;

    // If caller passed a truncated older struct that cannot receive `intensity`,
    // avoid leaking the malloc'd buffer.
    if (user_out_size < offsetof(korringa_scan_result_t, intensity) + sizeof(double*)) {
        std::free(buf);
    }

    std::memcpy(out_res, &tmp, std::min<size_t>(user_out_size, sizeof(korringa_scan_result_t)));
    return KORRINGA_STATUS_OK;
}

korringa_status_t validate_device_view_impl(const korringa_device_tmatrix_view_t* view,
                                            korringa_device_tmatrix_view_t& v) {
    korringa_status_t st = copy_struct_from_user(view, v);
    if (st != KORRINGA_STATUS_OK) {
        set_last_error("Invalid struct_size in korringa_device_tmatrix_view_t");
        return st;
    }

    const CudaBackendOps* ops = get_cuda_backend();
    if (ops == nullptr || ops->validate_device_tmat_ptrs == nullptr) {
        if (v.device_id >= 0 && v.device_id != korringa::active_device_id()) {
            set_last_error("Device ID mismatch: requested GPU device does not match active device");
            return KORRINGA_STATUS_DEVICE_MISMATCH;
        }
        set_last_error("CUDA device T-matrix backend is not available in this build");
        return KORRINGA_STATUS_NOT_SUPPORTED;
    }

    const int active_dev = korringa::active_device_id();
    if (v.device_id >= 0 && v.device_id != active_dev) {
        set_last_error("Device ID mismatch: view->device_id does not match active CUDA device");
        return KORRINGA_STATUS_DEVICE_MISMATCH;
    }

    const int ptr_rc = ops->validate_device_tmat_ptrs(v.device_id, v.d_k_eff, v.d_t_plus, v.d_t_minus);
    if (ptr_rc == static_cast<int>(KORRINGA_STATUS_DEVICE_MISMATCH)) {
        set_last_error("Device ID mismatch reported by CUDA backend");
        return KORRINGA_STATUS_DEVICE_MISMATCH;
    }
    if (ptr_rc != 0) {
        set_last_error("Device T-matrix pointer validation failed in CUDA backend");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }

    if (v.n_energies <= 0 || v.n_proto <= 0 || v.n_lmax_stride <= 0) {
        set_last_error("korringa_device_tmatrix_view_t dimensions must be > 0");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(v.imfp_A) || v.imfp_A <= 0.0 || !std::isfinite(v.v0_eV)) {
        set_last_error("korringa_device_tmatrix_view_t imfp_A (>0) and v0_eV must be finite");
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    }
    if (v.d_k_eff == nullptr || v.d_t_plus == nullptr || v.d_t_minus == nullptr) {
        set_last_error("korringa_device_tmatrix_view_t device pointers must be non-null");
        return KORRINGA_STATUS_NULL_POINTER;
    }
    return KORRINGA_STATUS_OK;
}

} // namespace

extern "C" {

KORRINGA_API uint32_t korringa_abi_version(void) {
    return 1U;
}

KORRINGA_API const char* korringa_version_string(void) {
    return korringa::version();
}

KORRINGA_API const char* korringa_last_error(void) {
    return g_last_error.c_str();
}

KORRINGA_API int32_t korringa_active_device_id(void) {
    return static_cast<int32_t>(korringa::active_device_id());
}

KORRINGA_API void korringa_trim_workspace_pool(void) {
    korringa::trim_workspace_pool();
}

KORRINGA_API korringa_status_t korringa_context_create(
    const korringa_cluster_desc_t* desc,
    korringa_context_t** out_ctx) {
    try {
        clear_last_error();
        if (out_ctx == nullptr) {
            set_last_error("out_ctx must be non-null");
            return KORRINGA_STATUS_NULL_POINTER;
        }
        *out_ctx = nullptr;

        korringa_cluster_desc_t d{};
        korringa_status_t st = copy_struct_from_user(desc, d);
        if (st != KORRINGA_STATUS_OK) {
            set_last_error(st == KORRINGA_STATUS_NULL_POINTER
                               ? "desc must be non-null"
                               : "Invalid struct_size in korringa_cluster_desc_t");
            return st;
        }

        if (d.n_atoms == 0 || d.n_atoms > static_cast<size_t>(std::numeric_limits<int>::max())) {
            set_last_error("n_atoms must be in [1, INT_MAX]");
            return KORRINGA_STATUS_INVALID_ARGUMENT;
        }
        if (d.positions_angstrom == nullptr || d.atomic_numbers == nullptr) {
            set_last_error("positions_angstrom and atomic_numbers must be non-null");
            return KORRINGA_STATUS_NULL_POINTER;
        }
        if (d.emitter_index < 0 || static_cast<size_t>(d.emitter_index) >= d.n_atoms) {
            set_last_error("emitter_index out of bounds");
            return KORRINGA_STATUS_INVALID_ARGUMENT;
        }
        if (d.l_max < 0 || d.l_max > 40) {
            set_last_error("l_max must be in [0, 40]");
            return KORRINGA_STATUS_INVALID_ARGUMENT;
        }
        if (!std::isfinite(d.v0_eV)) {
            set_last_error("v0_eV must be finite");
            return KORRINGA_STATUS_INVALID_ARGUMENT;
        }
        if (!std::isfinite(d.temperature_K) || d.temperature_K < 0.0) {
            set_last_error("temperature_K must be finite and >= 0");
            return KORRINGA_STATUS_INVALID_ARGUMENT;
        }
        if (d.core_n0 < 0 || d.core_l0 < 0 || d.core_l0 > 4 ||
            (d.core_n0 == 0 && d.core_l0 > 0) ||
            (d.core_n0 > 0 && d.core_n0 < d.core_l0 + 1)) {
            set_last_error("Invalid core_n0/core_l0 quantum numbers");
            return KORRINGA_STATUS_INVALID_ARGUMENT;
        }

        ClusterSpec cluster;
        cluster.atoms.resize(d.n_atoms);
        double max_z = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < d.n_atoms; ++i) {
            const double x = d.positions_angstrom[3 * i + 0];
            const double y = d.positions_angstrom[3 * i + 1];
            const double z = d.positions_angstrom[3 * i + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                set_last_error("positions_angstrom contains non-finite coordinates");
                return KORRINGA_STATUS_INVALID_ARGUMENT;
            }
            const int32_t z_at = d.atomic_numbers[i];
            if (z_at < 1 || z_at > 92) {
                set_last_error("atomic_numbers entries must be in [1, 92]");
                return KORRINGA_STATUS_INVALID_ARGUMENT;
            }
            AtomSite& site = cluster.atoms[i];
            site.x = x;
            site.y = y;
            site.z = z;
            site.z_atomic = z_at;
            site.species_id = -1;
            site.l_max = d.l_max;
            max_z = std::max(max_z, z);
        }

        cluster.emitter_index = d.emitter_index;
        cluster.l_max = d.l_max;
        cluster.z_surf = max_z;
        cluster.V0_eV = d.v0_eV;
        cluster.temperature_K = d.temperature_K;

        InitialStateSpec init_state;
        if (d.core_n0 == 0) {
            init_state.n_core = 1;
            init_state.l_core = 0;
        } else {
            init_state.n_core = d.core_n0;
            init_state.l_core = d.core_l0;
        }

        auto* ctx = new korringa_context();
        ctx->cluster = std::move(cluster);
        ctx->init_state = std::move(init_state);
        ctx->dirty_mask = KORRINGA_DIRTY_ALL;
        *out_ctx = ctx;
        return KORRINGA_STATUS_OK;
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory in korringa_context_create");
        return KORRINGA_STATUS_RUNTIME_ERROR;
    } catch (const std::invalid_argument& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_RUNTIME_ERROR;
    } catch (...) {
        set_last_error("Unknown C++ exception in korringa_context_create");
        return KORRINGA_STATUS_RUNTIME_ERROR;
    }
}

KORRINGA_API void korringa_context_destroy(korringa_context_t* ctx) {
    delete ctx;
}

KORRINGA_API korringa_status_t korringa_context_update_positions(
    korringa_context_t* ctx,
    size_t n_atoms,
    const double* xyz_angstrom) {
    try {
        clear_last_error();
        if (ctx == nullptr || xyz_angstrom == nullptr) {
            set_last_error("ctx and xyz_angstrom must be non-null");
            return KORRINGA_STATUS_NULL_POINTER;
        }
        if (n_atoms != ctx->cluster.atoms.size()) {
            set_last_error("n_atoms does not match context cluster atom count");
            return KORRINGA_STATUS_INVALID_ARGUMENT;
        }

        double max_z = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n_atoms; ++i) {
            const double x = xyz_angstrom[3 * i + 0];
            const double y = xyz_angstrom[3 * i + 1];
            const double z = xyz_angstrom[3 * i + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                set_last_error("xyz_angstrom contains non-finite coordinates");
                return KORRINGA_STATUS_INVALID_ARGUMENT;
            }
            max_z = std::max(max_z, z);
        }

        for (size_t i = 0; i < n_atoms; ++i) {
            ctx->cluster.atoms[i].x = xyz_angstrom[3 * i + 0];
            ctx->cluster.atoms[i].y = xyz_angstrom[3 * i + 1];
            ctx->cluster.atoms[i].z = xyz_angstrom[3 * i + 2];
        }
        ctx->cluster.z_surf = max_z;
        ctx->dirty_mask |= static_cast<uint32_t>(KORRINGA_DIRTY_POSITIONS | KORRINGA_DIRTY_PROPAGATOR);
        return KORRINGA_STATUS_OK;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_RUNTIME_ERROR;
    } catch (...) {
        set_last_error("Unknown C++ exception in korringa_context_update_positions");
        return KORRINGA_STATUS_RUNTIME_ERROR;
    }
}

KORRINGA_API uint32_t korringa_context_dirty_mask(const korringa_context_t* ctx) {
    if (ctx == nullptr) {
        return KORRINGA_DIRTY_NONE;
    }
    return ctx->dirty_mask;
}

KORRINGA_API korringa_status_t korringa_context_validate_device_tmat(
    const korringa_context_t* ctx,
    const korringa_device_tmatrix_view_t* view) {
    try {
        clear_last_error();
        if (ctx == nullptr || view == nullptr) {
            set_last_error("ctx and view must be non-null");
            return KORRINGA_STATUS_NULL_POINTER;
        }
        korringa_device_tmatrix_view_t v{};
        return validate_device_view_impl(view, v);
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_RUNTIME_ERROR;
    } catch (...) {
        set_last_error("Unknown C++ exception in korringa_context_validate_device_tmat");
        return KORRINGA_STATUS_RUNTIME_ERROR;
    }
}

KORRINGA_API korringa_status_t korringa_context_run_polar_scan(
    korringa_context_t* ctx,
    double ke_eV,
    size_t n_angles,
    const double* theta_deg,
    const double* phi_deg,
    const korringa_solver_options_t* opts,
    korringa_scan_result_t* out_res) {
    try {
        clear_last_error();
        if (ctx == nullptr) {
            set_last_error("ctx must be non-null");
            return KORRINGA_STATUS_NULL_POINTER;
        }
        uint32_t user_out_size = 0;
        korringa_status_t st = validate_output_result_header(out_res, user_out_size);
        if (st != KORRINGA_STATUS_OK) {
            set_last_error(st == KORRINGA_STATUS_NULL_POINTER
                               ? "out_res must be non-null"
                               : "Invalid struct_size in korringa_scan_result_t");
            return st;
        }

        DetectorGrid grid;
        st = validate_angle_grid(ke_eV, n_angles, theta_deg, phi_deg, grid);
        if (st != KORRINGA_STATUS_OK) {
            return st;
        }

        PotentialConfig pot_cfg;
        pot_cfg.l_max = ctx->cluster.l_max;
        PropagatorConfig prop_cfg;
        FmmConfig fmm_cfg;
        SolverConfig solv_cfg;
        PostConfig post_cfg;

        st = parse_solver_options(opts, solv_cfg, prop_cfg, fmm_cfg, pot_cfg, post_cfg);
        if (st != KORRINGA_STATUS_OK) {
            return st;
        }

        const std::vector<double> energies = {ke_eV};
        std::vector<PostResult> results = run_ped_scan(
            ctx->cluster, ctx->init_state, pot_cfg, prop_cfg, fmm_cfg, solv_cfg, post_cfg,
            grid, energies, nullptr, nullptr);
        if (results.empty()) {
            set_last_error("run_ped_scan returned empty results");
            return KORRINGA_STATUS_RUNTIME_ERROR;
        }

        st = write_scan_result(results.front(), solv_cfg.method, solv_cfg.device, user_out_size, out_res);
        if (st == KORRINGA_STATUS_OK) {
            ctx->dirty_mask = KORRINGA_DIRTY_NONE;
        }
        return st;
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory in korringa_context_run_polar_scan");
        return KORRINGA_STATUS_RUNTIME_ERROR;
    } catch (const std::invalid_argument& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    } catch (const std::out_of_range& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_RUNTIME_ERROR;
    } catch (...) {
        set_last_error("Unknown C++ exception in korringa_context_run_polar_scan");
        return KORRINGA_STATUS_RUNTIME_ERROR;
    }
}

KORRINGA_API korringa_status_t korringa_context_run_device_scan(
    korringa_context_t* ctx,
    const korringa_device_tmatrix_view_t* tmat_view,
    int32_t energy_idx,
    double ke_eV,
    size_t n_angles,
    const double* theta_deg,
    const double* phi_deg,
    const korringa_solver_options_t* opts,
    korringa_scan_result_t* out_res) {
    try {
        clear_last_error();
        if (ctx == nullptr || tmat_view == nullptr) {
            set_last_error("ctx and tmat_view must be non-null");
            return KORRINGA_STATUS_NULL_POINTER;
        }
        uint32_t user_out_size = 0;
        korringa_status_t st = validate_output_result_header(out_res, user_out_size);
        if (st != KORRINGA_STATUS_OK) {
            set_last_error(st == KORRINGA_STATUS_NULL_POINTER
                               ? "out_res must be non-null"
                               : "Invalid struct_size in korringa_scan_result_t");
            return st;
        }

        korringa_device_tmatrix_view_t v{};
        st = validate_device_view_impl(tmat_view, v);
        if (st != KORRINGA_STATUS_OK) {
            return st;
        }

        const CudaBackendOps* ops = get_cuda_backend();
        if (ops == nullptr || ops->solve_device_tmat_gpu == nullptr) {
            set_last_error("CUDA device T-matrix solver is not available in this build");
            return KORRINGA_STATUS_NOT_SUPPORTED;
        }

        if (energy_idx < 0 || energy_idx >= v.n_energies) {
            set_last_error("energy_idx out of bounds for device T-matrix view");
            return KORRINGA_STATUS_INVALID_ARGUMENT;
        }

        DetectorGrid grid;
        st = validate_angle_grid(ke_eV, n_angles, theta_deg, phi_deg, grid);
        if (st != KORRINGA_STATUS_OK) {
            return st;
        }

        PotentialConfig pot_cfg;
        pot_cfg.l_max = ctx->cluster.l_max;
        PropagatorConfig prop_cfg;
        FmmConfig fmm_cfg;
        SolverConfig solv_cfg;
        PostConfig post_cfg;

        st = parse_solver_options(opts, solv_cfg, prop_cfg, fmm_cfg, pot_cfg, post_cfg);
        if (st != KORRINGA_STATUS_OK) {
            return st;
        }

        SolverOutput out;
        const int rc = ops->solve_device_tmat_gpu(
            ctx->cluster,
            ctx->init_state,
            v.n_energies,
            energy_idx,
            v.device_id,
            v.d_k_eff,
            v.d_t_plus,
            v.d_t_minus,
            reinterpret_cast<const int*>(v.d_lmax_used),
            reinterpret_cast<const int*>(v.d_atom_to_proto),
            v.n_proto,
            v.n_lmax_stride,
            v.imfp_A,
            v.v0_eV,
            solv_cfg,
            out);
        if (rc == static_cast<int>(KORRINGA_STATUS_DEVICE_MISMATCH)) {
            set_last_error("Device ID mismatch in solve_device_tmat_gpu");
            return KORRINGA_STATUS_DEVICE_MISMATCH;
        }
        if (rc != 0) {
            set_last_error("solve_device_tmat_gpu failed with code " + std::to_string(rc));
            return KORRINGA_STATUS_RUNTIME_ERROR;
        }

        const int n_atoms = ctx->cluster.n_atoms();
        std::vector<int> atom_lmax(n_atoms);
        for (int a = 0; a < n_atoms; ++a) {
            atom_lmax[a] = ctx->cluster.atom_lmax(a);
        }
        std::vector<int> atom_offset = ctx->cluster.atom_offsets();
        if (out.n_dim != atom_offset.back()) {
            if (n_atoms > 0 && out.n_dim > 0 && (out.n_dim % n_atoms) == 0) {
                const int n_ch = out.n_dim / n_atoms;
                const int l_plus_1 = static_cast<int>(std::llround(std::sqrt(static_cast<double>(n_ch))));
                if (l_plus_1 >= 1 && l_plus_1 * l_plus_1 == n_ch) {
                    atom_lmax.assign(n_atoms, l_plus_1 - 1);
                    atom_offset.resize(static_cast<size_t>(n_atoms) + 1);
                    for (int a = 0; a <= n_atoms; ++a) {
                        atom_offset[a] = a * n_ch;
                    }
                } else {
                    set_last_error("Unexpected out.n_dim layout from solve_device_tmat_gpu");
                    return KORRINGA_STATUS_RUNTIME_ERROR;
                }
            } else {
                set_last_error("Unexpected out.n_dim layout from solve_device_tmat_gpu");
                return KORRINGA_STATUS_RUNTIME_ERROR;
            }
        }

        TMatrixTable tmat;
        tmat.energies_ext_eV.assign(static_cast<size_t>(v.n_energies), ke_eV);
        tmat.v0_eV = v.v0_eV;
        tmat.v_mt0_eV = 0.0;
        tmat.k_tilde.assign(static_cast<size_t>(v.n_energies),
                            compute_k_tilde(ke_eV, v.v0_eV, 0.0, v.imfp_A));
        tmat.imfp_A.assign(static_cast<size_t>(v.n_energies), v.imfp_A);
        tmat.has_radial = true;
        tmat.radial_dipole_minus.assign(static_cast<size_t>(v.n_energies), c64(1.0, 0.0));
        tmat.radial_dipole_plus.assign(static_cast<size_t>(v.n_energies), c64(1.0, 0.0));

        // Evaluate far-field projection on CPU from solved outgoing wave amplitudes.
        post_cfg.device = DeviceMode::CPU;
        const c64* cdir = out.C_direct.empty() ? nullptr : out.C_direct.data();
        PostResult pr = eval_post_forward(
            ctx->cluster, ctx->init_state, atom_lmax, atom_offset, tmat, energy_idx,
            out.C_total.data(), out.q_rhs, grid, post_cfg, cdir, nullptr);
        pr.timings.iterations = out.timings.iterations;
        pr.timings.final_rel_residual = out.timings.final_rel_residual;
        pr.timings.method_used = out.timings.method_used;
        pr.timings.device_used = out.timings.device_used.empty() ? "GPU" : out.timings.device_used;
        pr.timings.solve_ms = out.timings.solve_ms;

        st = write_scan_result(pr, solv_cfg.method, solv_cfg.device, user_out_size, out_res);
        if (st == KORRINGA_STATUS_OK) {
            ctx->dirty_mask = KORRINGA_DIRTY_NONE;
        }
        return st;
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory in korringa_context_run_device_scan");
        return KORRINGA_STATUS_RUNTIME_ERROR;
    } catch (const std::invalid_argument& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    } catch (const std::out_of_range& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return KORRINGA_STATUS_RUNTIME_ERROR;
    } catch (...) {
        set_last_error("Unknown C++ exception in korringa_context_run_device_scan");
        return KORRINGA_STATUS_RUNTIME_ERROR;
    }
}

KORRINGA_API void korringa_scan_result_free(korringa_scan_result_t* res) {
    if (res == nullptr) {
        return;
    }
    const uint32_t sz = res->struct_size;
    if (sz == 0U) {
        return;
    }
    const uint32_t capped =
        std::min<uint32_t>(sz, static_cast<uint32_t>(sizeof(korringa_scan_result_t)));
    if (capped >= offsetof(korringa_scan_result_t, intensity) + sizeof(double*)) {
        std::free(res->intensity);
    }
    std::memset(res, 0, capped);
    res->struct_size = sz;
}

KORRINGA_API size_t korringa_citations_bibtex(
    const korringa_citation_set_t* set,
    char* buf,
    size_t buf_len) {
    static const char* const kEntries[] = {
        "@article{Korringa1947,\n  author={Korringa, J.},\n  journal={Physica},\n  volume={13},\n  pages={392},\n  year={1947}\n}\n",
        "@article{KohnRostoker1954,\n  author={Kohn, W. and Rostoker, N.},\n  journal={Phys. Rev.},\n  volume={94},\n  pages={1111},\n  year={1954}\n}\n",
        "@article{Pendry1976,\n  author={Pendry, J. B.},\n  journal={Surf. Sci.},\n  volume={57},\n  pages={679},\n  year={1976}\n}\n",
        "@article{BartonShirley1985,\n  author={Barton, J. J. and Shirley, D. A.},\n  journal={Phys. Rev. B},\n  volume={32},\n  pages={1892},\n  year={1985}\n}\n",
        "@article{RehrAlbers1990,\n  author={Rehr, J. J. and Albers, R. C.},\n  journal={Phys. Rev. B},\n  volume={41},\n  pages={8139},\n  year={1990}\n}\n",
        "@article{Brouder1988,\n  author={Brouder, C.},\n  journal={J. Phys. C},\n  volume={21},\n  pages={5075},\n  year={1988}\n}\n",
        "@article{Saad1993,\n  author={Saad, Y.},\n  journal={SIAM J. Sci. Comput.},\n  volume={14},\n  pages={461},\n  year={1993}\n}\n",
        "@article{GreengardHuang2002,\n  author={Greengard, L. and Huang, J.},\n  journal={J. Comput. Phys.},\n  volume={180},\n  pages={642},\n  year={2002}\n}\n",
        "@article{SogabeZhang2007,\n  author={Sogabe, T. and Zhang, S.-L.},\n  journal={J. Comput. Appl. Math.},\n  volume={199},\n  pages={297},\n  year={2007}\n}\n",
        "@article{Osnabrugge2016,\n  author={Osnabrugge, G. and Leedumrongwatthanakun, S. and Vellekoop, I. M.},\n  journal={J. Comput. Phys.},\n  volume={322},\n  pages={113},\n  year={2016}\n}\n",
    };
    const size_t n_entries = sizeof(kEntries) / sizeof(kEntries[0]);
    std::string out;
    if (set != nullptr) {
        for (size_t i = 0; i < n_entries; ++i) {
            if ((set->bits[i / 64] & (uint64_t{1} << (i % 64))) != 0U) {
                out += kEntries[i];
            }
        }
    }
    if (buf != nullptr && buf_len > 0U) {
        const size_t copy_n = std::min(out.size(), buf_len - 1U);
        std::memcpy(buf, out.data(), copy_n);
        buf[copy_n] = '\0';
    }
    return out.size();
}

} // extern "C"
