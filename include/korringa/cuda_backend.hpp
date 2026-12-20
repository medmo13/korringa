#pragma once

/**
 * @file cuda_backend.hpp
 * @brief Zero-CUDA-dependency C++20 runtime backend registration and dispatch table.
 *
 * Design Principle:
 *   All core headers in korringa/include/korringa/ and core CPU sources in
 *   korringa/src/core/ contain ZERO includes of <cuda_runtime.h>, <cublas_v2.h>,
 *   or <cusolverDn.h>. When compiled with ENABLE_CUDA=OFF, korringa builds cleanly
 *   with a standard C++20 compiler + BLAS/LAPACK alone. When compiled with
 *   ENABLE_CUDA=ON, src/cuda/cuda_backend.cu compiles separately via nvcc and
 *   registers its GPU device kernels into CudaBackendOps at module load time.
 */

#include "korringa/types.hpp"

#include <cstddef>
#include <cstdlib>
#include <string>
#include <vector>

namespace korringa {

struct RTRPlan;
struct FmmPlan;
struct TMatrixTable;
struct PhaseShiftTable;
struct ClusterPotentialData;
struct PotentialConfig;
struct PropagatorConfig;
struct SolverConfig;
struct SolverOutput;

/// Dispatch table populated at runtime by src/cuda/cuda_backend.cu when
/// built with KORRINGA_HAS_CUDA=1. Any field left nullptr cleanly falls back
/// to the x86-64 SIMD/OpenMP CPU implementation.
struct CudaBackendOps {
    // Device query & VRAM telemetry via cudaMemGetInfo
    bool (*is_available)() = nullptr;
    double (*vram_used_mib)() = nullptr;
    double (*vram_free_mib)() = nullptr;
    double (*vram_total_mib)() = nullptr;

    // Optional GPU device RTR matrix-free matvec hooks (both forward G0 and transpose G0^T)
    bool (*apply_g0_host_f64)(const RTRPlan& plan, const c64* X, c64* Y, int q,
                              bool transpose, bool conjugate) = nullptr;
    bool (*apply_g0_host_f32)(const RTRPlan& plan, const c32* X, c32* Y, int q,
                              bool transpose, bool conjugate) = nullptr;

    // Optional GPU device FMM matrix-free matvec hooks (forward G0 and exact transpose G0^T)
    bool (*apply_fmm_gpu_f32)(const FmmPlan& plan, const ClusterSpec& cluster,
                              const c32* X, c32* Y, int q,
                              bool transpose, bool conjugate) = nullptr;
    bool (*apply_fmm_gpu_f64)(const FmmPlan& plan, const ClusterSpec& cluster,
                              const c64* X, c64* Y, int q,
                              bool transpose, bool conjugate) = nullptr;

    // Optional end-to-end GPU solver hook (DenseLU, DenseLU_FP16, FGMRES_P3_Ord2, FGMRES_P2_Core, CBS)
    bool (*solve_ms_gpu)(const ClusterSpec& cluster,
                         const InitialStateSpec& init_state,
                         const TMatrixTable& tmat,
                         int energy_idx,
                         const RTRPlan& plan,
                         const SolverConfig& cfg,
                         const std::vector<c64>* warm_guess,
                         SolverOutput& out) = nullptr;

    // Optional GPU atom-block pivoted complex-symmetric LDL^T solver hook
    bool (*solve_sym_ldl_gpu)(const ClusterSpec& cluster,
                              const InitialStateSpec& init_state,
                              const TMatrixTable& tmat,
                              int energy_idx,
                              const RTRPlan& plan,
                              const SolverConfig& cfg,
                              const std::vector<c64>* warm_guess,
                              SolverOutput& out) = nullptr;

    // Optional end-to-end device-resident GPU FMM forward solver hook
    bool (*solve_ms_fmm_gpu)(const ClusterSpec& cluster,
                             const InitialStateSpec& init_state,
                             const TMatrixTable& tmat,
                             int energy_idx,
                             const FmmPlan& fmm_plan,
                             const SolverConfig& cfg,
                             const std::vector<c64>* warm_guess,
                             SolverOutput& out) = nullptr;

    // Optional end-to-end device-resident GPU Reciprocity solver hook (RTR or FMM)
    bool (*solve_ms_reciprocity_gpu)(const ClusterSpec& cluster,
                                     const std::vector<int>& atom_lmax,
                                     const std::vector<int>& atom_offset,
                                     const RTRPlan& rtr_plan,
                                     const FmmPlan* fmm_plan,
                                     const TMatrixTable& tmat,
                                     int energy_idx,
                                     const c64* P_rhs,
                                     int m_det,
                                     int anchor_atom,
                                     const SolverConfig& cfg,
                                     const std::vector<c64>* warm_guess,
                                     SolverOutput& out) = nullptr;

    // Optional GPU far-field post-processing hook
    bool (*eval_post_forward_gpu)(const ClusterSpec& cluster,
                                  const InitialStateSpec& init_state,
                                  const TMatrixTable& tmat,
                                  int energy_idx,
                                  const c64* C_total,
                                  int q_rhs,
                                  const DetectorGrid& grid,
                                  const PostConfig& cfg,
                                  PostResult& out) = nullptr;

    // Optional GPU batched phase shifts & thermal T-matrix hooks
    bool (*compute_phase_shifts_gpu)(const ClusterSpec& cluster,
                                     const ClusterPotentialData& pot,
                                     const InitialStateSpec& init_state,
                                     const std::vector<double>& energies_ext_eV,
                                     const PotentialConfig& cfg,
                                     PhaseShiftTable& out) = nullptr;

    bool (*compute_tmatrix_gpu)(const PhaseShiftTable& phases,
                                const ClusterSpec& cluster,
                                double temperature_K,
                                bool thermal_enabled,
                                TMatrixTable& out) = nullptr;

    // Explicit cleanup for GPU device caches associated with RTRPlan and FmmPlan
    void (*release_rtr_gpu_context)(void* gpu_ctx) = nullptr;
    void (*release_fmm_gpu_context)(void* gpu_ctx) = nullptr;

    // Workspace pool trimming, active device query, and pool toggle
    void (*trim_workspace_pool)() = nullptr;
    int (*active_device_id)() = nullptr;
    bool (*memory_pool_enabled)() = nullptr;

    // Optional GPU 2D (+/-1, +/-1) reflection-sector direct-gather solver hook
    bool (*solve_reflection_sectors_gpu)(const ClusterSpec& cluster,
                                         const RTRPlan* rtr_plan,
                                         const FmmPlan* fmm_plan,
                                         const TMatrixTable& tmat,
                                         int energy_idx,
                                         const c64* B,
                                         int q_rhs,
                                         const SolverConfig& cfg,
                                         bool adjoint_transpose,
                                         SolverOutput& out,
                                         std::string* fallback_reason_out) = nullptr;

    // Zero-copy device t-matrix validation & solve (v0.2.1 Taris v2 bridge)
    // Returns 0 on success, 92 on CUDA device_id mismatch, or non-zero error code.
    int (*validate_device_tmat_ptrs)(int expected_device_id,
                                     const void* d_k_eff,
                                     const void* d_t_plus,
                                     const void* d_t_minus) = nullptr;
    int (*solve_device_tmat_gpu)(const ClusterSpec& cluster,
                                 const InitialStateSpec& init_state,
                                 int n_energies,
                                 int energy_idx,
                                 int expected_device_id,
                                 const void* d_k_eff,
                                 const void* d_t_plus,
                                 const void* d_t_minus,
                                 const int* d_lmax_used,
                                 const int* d_atom_to_proto,
                                 int n_proto,
                                 int n_lmax_stride,
                                 double imfp_A,
                                 double v0_eV,
                                 const SolverConfig& cfg,
                                 SolverOutput& out) = nullptr;
};

/// Registers GPU backend ops (invoked by static constructor in cuda_backend.cu).
void register_cuda_backend(const CudaBackendOps& ops) noexcept;

/// Returns registered backend ops pointer, or nullptr if built CPU-only.
const CudaBackendOps* get_cuda_backend() noexcept;

/// True iff compiled and linked with CUDA backend support.
inline bool cuda_compiled() noexcept {
    return get_cuda_backend() != nullptr;
}

/// True iff CUDA backend is compiled AND at least one CUDA GPU is accessible.
inline bool cuda_available() noexcept {
    const CudaBackendOps* ops = get_cuda_backend();
    return (ops != nullptr && ops->is_available != nullptr) ? ops->is_available() : false;
}

inline double gpu_vram_used_mib() noexcept {
    const CudaBackendOps* ops = get_cuda_backend();
    return (ops != nullptr && ops->vram_used_mib != nullptr) ? ops->vram_used_mib() : 0.0;
}

inline double gpu_vram_free_mib() noexcept {
    const CudaBackendOps* ops = get_cuda_backend();
    return (ops != nullptr && ops->vram_free_mib != nullptr) ? ops->vram_free_mib() : 0.0;
}

inline double gpu_vram_total_mib() noexcept {
    const CudaBackendOps* ops = get_cuda_backend();
    return (ops != nullptr && ops->vram_total_mib != nullptr) ? ops->vram_total_mib() : 0.0;
}

/// Live VRAM safety reserve in bytes, honoring KORRINGA_VRAM_RESERVE_MIB (default 256 MiB).
inline size_t vram_reserve_bytes() noexcept {
    static constexpr double kDefaultReserveMiB = 256.0;
    double reserve_mib = kDefaultReserveMiB;
    if (const char* env = std::getenv("KORRINGA_VRAM_RESERVE_MIB")) {
        char* end = nullptr;
        double val = std::strtod(env, &end);
        if (end != env && val >= 0.0 && val < 1048576.0) {
            reserve_mib = val;
        }
    }
    return static_cast<size_t>(reserve_mib * 1024.0 * 1024.0);
}

/// Safe live VRAM admission budget: B_vram = max(0, (free_b - reserve_b) / 1.15).
inline size_t vram_budget_bytes_from_free(size_t free_bytes) noexcept {
    const size_t reserve_b = vram_reserve_bytes();
    if (free_bytes <= reserve_b) return 0;
    return static_cast<size_t>(static_cast<double>(free_bytes - reserve_b) / 1.15);
}

inline double gpu_vram_budget_mib() noexcept {
    double free_mib = gpu_vram_free_mib();
    if (free_mib <= 0.0) return 0.0;
    double free_bytes = free_mib * 1024.0 * 1024.0;
    return static_cast<double>(vram_budget_bytes_from_free(static_cast<size_t>(free_bytes))) /
           (1024.0 * 1024.0);
}

/// Returns true iff persistent CUDA workspace pooling is enabled at compile-time and runtime.
/// Disabled when compiled with KORRINGA_USE_MEMORY_POOL=0 or when env KORRINGA_USE_MEMORY_POOL
/// is set to "0", "OFF", "FALSE", or "NO" (case-insensitive).
inline bool cuda_memory_pool_enabled() noexcept {
#if defined(KORRINGA_USE_MEMORY_POOL) && !KORRINGA_USE_MEMORY_POOL
    return false;
#else
    if (const char* env = std::getenv("KORRINGA_USE_MEMORY_POOL")) {
        if (env[0] != '\0') {
            auto eq_ci = [](const char* a, const char* b) noexcept {
                while (*a && *b) {
                    unsigned char ca = static_cast<unsigned char>(*a);
                    unsigned char cb = static_cast<unsigned char>(*b);
                    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
                    if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
                    if (ca != cb) return false;
                    ++a;
                    ++b;
                }
                return *a == '\0' && *b == '\0';
            };
            if (eq_ci(env, "0") || eq_ci(env, "off") || eq_ci(env, "false") || eq_ci(env, "no")) {
                return false;
            }
        }
    }
    return true;
#endif
}

/// Frees all cached GPU/pinned workspace slabs in the CUDA backend pool (no-op on CPU-only builds).
inline void trim_workspace_pool() noexcept {
    const CudaBackendOps* ops = get_cuda_backend();
    if (ops != nullptr && ops->trim_workspace_pool != nullptr) {
        ops->trim_workspace_pool();
    }
}

/// Returns the active CUDA device ordinal, or -1 if CUDA is unavailable.
inline int active_device_id() noexcept {
    const CudaBackendOps* ops = get_cuda_backend();
    return (ops != nullptr && ops->active_device_id != nullptr) ? ops->active_device_id() : -1;
}

} // namespace korringa
