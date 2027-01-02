/**
 * @file cuda_backend.cu
 * @brief Optional NVIDIA CUDA (sm_86) acceleration backend for korringa.
 *
 * Architecture & Zero-Leak Design:
 *   - Compiles independently via nvcc ONLY when ENABLE_CUDA=ON/AUTO, registering
 *     its device entry points into CudaBackendOps at DSO load time via
 *     korringa::register_cuda_backend(). Zero CUDA headers appear anywhere in
 *     korringa/include/korringa/ headers or korringa/src/core/ sources.
 *   - Persistent CudaWorkspacePool reuses device staging/arena buffers, cuBLAS/
 *     cuSOLVER handles, and precomputed Wigner-3j^2 tables across calls so
 *     repeated fixed-shape and varying-shape runs exhibit +0.00 MiB VRAM drift.
 *   - Large dense LU matrices (> 64 MiB) use scoped RAII DeviceBuf allocations
 *     released immediately on return to avoid pinning scarce GPU memory.
 *   - RtrGpuContext attaches to RTRPlan::gpu_ctx via std::shared_ptr<void> with
 *     custom deleter release_rtr_gpu_context and tracks energy/topology
 *     fingerprints to stay coherent across update_rtr_energy() calls.
 *
 * Implemented GPU Accelerators:
 *   1. Batched Numerov radial phase shifts (scalar-relativistic Darwin +
 *      mass-velocity) and Brouder thermal T-matrix renormalization.
 *   2. Variable-block Rotate-Translate-Rotate (RTR) propagator & Crystal
 *      Bond-Shell cuBLAS GEMM (Shell-GEMM) supporting all 4 (transpose,
 *      conjugate) modes: G^0, conj(G^0), algebraic (G^0)^T (Helmholtz
 *      Reciprocity), and Hermitian (G^0)^H.
 *   3. Damped-Helmholtz FMM GPU Accelerator (Rokhlin plane-wave P2M/M2M/M2L/L2L/
 *      L2P + low-frequency spherical RTR tree + chunked Legendre strip fallback)
 *      with persistent FmmPlan::gpu_ctx cleaned up via release_fmm_gpu_context.
 *   4. Multi-gear GPU linear solvers (RTR, Shell-GEMM, FMM, Forward & exact
 *      Helmholtz Reciprocity): SingleScattering, DenseLU (FP32/FP64 + iterative
 *      refinement), DenseLU_FP16 (half2 storage + FP32 panel LU + FP16 Tensor Core
 *      trailing updates + FP64 refinement), mixed-precision restarted FGMRES +
 *      batched CGS2 (P3_ord2 & variable-block P2_core), and Optical-Theorem CBS.
 *   5. Far-field photoelectron detector projection, polarization contraction,
 *      Snell refraction, and angular cone smoothing.
 *
 * References:
 *   - J. Korringa, Physica 13, 392 (1947); W. Kohn & N. Rostoker, PR 94, 1111 (1954)
 *   - M. Danos and L. C. Maximon, J. Math. Phys. 6, 766 (1965) [RTR addition theorem]
 *   - J. J. Rehr and R. C. Albers, Phys. Rev. B 41, 8139 (1990) [separable propagator]
 *   - C. Brouder et al., Phys. Rev. B 37, 2430 (1988) [thermal T-matrix]
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976); J. J. Barton & D. A. Shirley,
 *     Phys. Rev. B 32, 1892 (1985) [Helmholtz Reciprocity: P^T(I-TG0)^-1 C0 == C0^T(I-G0^T T)^-1 P]
 *   - Y. Saad, SIAM J. Sci. Comput. 14, 461 (1993) [Flexible GMRES]
 *   - L. Giraud, J. Langou, and M. Rozloznik, Comput. Math. Appl. 50, 1069 (2005) [CGS2]
 *   - G. Osnabrugge, S. Leedumrongwatthanakun, and I. M. Vellekoop,
 *     J. Comput. Phys. 322, 113 (2016) [Optical-Theorem CBS]
 *   - L. Greengard & J. Huang, J. Comput. Phys. 180, 642 (2002);
 *     V. Rokhlin, J. Comput. Phys. 86, 414 (1990);
 *     H. Cheng et al., J. Comput. Phys. 216, 300 (2006) [damped-Helmholtz FMM]
 *   - L. Hedin and B. I. Lundqvist, J. Phys. C 4, 2064 (1971) [complex self-energy]
 *   - J. C. Slater, Adv. Quantum Chem. 6, 1 (1972) [transition-state core-hole]
 *   - P. J. Jennings, R. O. Jones, and M. Weinert, Phys. Rev. B 37, 6113 (1988)
 *   - J. Cohen and U. Fano, Phys. Rev. 150, 30 (1966) [coherent LCAO interference]
 *   - P. Wynn, Math. Tables Aids Comput. 10, 91 (1956) [scalar epsilon-algorithm]
 */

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

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" {
void zgeev_(const char* jobvl, const char* jobvr,
            const int* n, korringa::c64* a, const int* lda,
            korringa::c64* w,
            korringa::c64* vl, const int* ldvl,
            korringa::c64* vr, const int* ldvr,
            korringa::c64* work, const int* lwork,
            double* rwork, int* info);
}

namespace korringa {
namespace cuda_detail {

// ============================================================================
// Device Complex Value Types (Layout-Identical to std::complex & cuComplex)
// ============================================================================
struct alignas(16) DevC64 {
    double re;
    double im;

    __host__ __device__ DevC64() = default;
    __host__ __device__ constexpr DevC64(double r, double i) : re(r), im(i) {}
    __host__ __device__ explicit constexpr DevC64(double r) : re(r), im(0.0) {}

    __host__ __device__ constexpr DevC64 operator+(const DevC64& o) const {
        return DevC64(re + o.re, im + o.im);
    }
    __host__ __device__ constexpr DevC64 operator-(const DevC64& o) const {
        return DevC64(re - o.re, im - o.im);
    }
    __host__ __device__ constexpr DevC64 operator-() const {
        return DevC64(-re, -im);
    }
    __host__ __device__ constexpr DevC64 operator*(const DevC64& o) const {
        return DevC64(re * o.re - im * o.im, re * o.im + im * o.re);
    }
    __host__ __device__ constexpr DevC64 operator*(double s) const {
        return DevC64(re * s, im * s);
    }
    __host__ __device__ DevC64 operator/(const DevC64& o) const {
        // Smith's overflow-safe complex division
        double ar = (o.re >= 0.0) ? o.re : -o.re;
        double ai = (o.im >= 0.0) ? o.im : -o.im;
        if (ar >= ai) {
            double r = o.im / o.re;
            double d = o.re + r * o.im;
            return DevC64((re + im * r) / d, (im - re * r) / d);
        } else {
            double r = o.re / o.im;
            double d = o.im + r * o.re;
            return DevC64((re * r + im) / d, (im * r - re) / d);
        }
    }
    __host__ __device__ DevC64 operator/(double s) const {
        return DevC64(re / s, im / s);
    }
    __host__ __device__ DevC64& operator+=(const DevC64& o) {
        re += o.re;
        im += o.im;
        return *this;
    }
    __host__ __device__ DevC64& operator-=(const DevC64& o) {
        re -= o.re;
        im -= o.im;
        return *this;
    }
    __host__ __device__ DevC64& operator*=(const DevC64& o) {
        *this = (*this) * o;
        return *this;
    }
    __host__ __device__ DevC64& operator*=(double s) {
        re *= s;
        im *= s;
        return *this;
    }
};

__host__ __device__ inline constexpr DevC64 operator*(double s, const DevC64& z) {
    return DevC64(s * z.re, s * z.im);
}

struct alignas(8) DevC32 {
    float re;
    float im;

    __host__ __device__ DevC32() = default;
    __host__ __device__ constexpr DevC32(float r, float i) : re(r), im(i) {}
    __host__ __device__ explicit constexpr DevC32(float r) : re(r), im(0.0f) {}
    __host__ __device__ explicit constexpr DevC32(const DevC64& z)
        : re(static_cast<float>(z.re)), im(static_cast<float>(z.im)) {}

    __host__ __device__ constexpr DevC32 operator+(const DevC32& o) const {
        return DevC32(re + o.re, im + o.im);
    }
    __host__ __device__ constexpr DevC32 operator-(const DevC32& o) const {
        return DevC32(re - o.re, im - o.im);
    }
    __host__ __device__ constexpr DevC32 operator-() const {
        return DevC32(-re, -im);
    }
    __host__ __device__ constexpr DevC32 operator*(const DevC32& o) const {
        return DevC32(re * o.re - im * o.im, re * o.im + im * o.re);
    }
    __host__ __device__ constexpr DevC32 operator*(float s) const {
        return DevC32(re * s, im * s);
    }
    __host__ __device__ DevC32& operator+=(const DevC32& o) {
        re += o.re;
        im += o.im;
        return *this;
    }
    __host__ __device__ DevC32& operator-=(const DevC32& o) {
        re -= o.re;
        im -= o.im;
        return *this;
    }
    __host__ __device__ DevC32& operator*=(float s) {
        re *= s;
        im *= s;
        return *this;
    }
};

__host__ __device__ inline constexpr DevC32 operator*(float s, const DevC32& z) {
    return DevC32(s * z.re, s * z.im);
}

static_assert(sizeof(DevC64) == sizeof(c64), "DevC64 size must match korringa::c64");
static_assert(sizeof(DevC32) == sizeof(c32), "DevC32 size must match korringa::c32");
static_assert(sizeof(DevC64) == sizeof(cuDoubleComplex), "DevC64 must match cuDoubleComplex");
static_assert(sizeof(DevC32) == sizeof(cuFloatComplex), "DevC32 must match cuFloatComplex");
static_assert(std::is_trivially_copyable_v<DevC64>, "DevC64 must be trivially copyable");
static_assert(std::is_trivially_copyable_v<DevC32>, "DevC32 must be trivially copyable");

inline DevC64 to_dev64(const c64& z) noexcept { return DevC64(z.real(), z.imag()); }
inline DevC32 to_dev32(const c64& z) noexcept {
    return DevC32(static_cast<float>(z.real()), static_cast<float>(z.imag()));
}
inline DevC32 to_dev32(const c32& z) noexcept { return DevC32(z.real(), z.imag()); }
inline c64 to_c64(const DevC64& z) noexcept { return c64(z.re, z.im); }
inline c64 to_c64(const DevC32& z) noexcept { return c64(z.re, z.im); }

__host__ __device__ inline DevC64 conj_dev(const DevC64& z) { return DevC64(z.re, -z.im); }
__host__ __device__ inline DevC32 conj_dev(const DevC32& z) { return DevC32(z.re, -z.im); }
__host__ __device__ inline double norm2_dev(const DevC64& z) { return z.re * z.re + z.im * z.im; }
__host__ __device__ inline float norm2_dev(const DevC32& z) { return z.re * z.re + z.im * z.im; }

__host__ __device__ inline double cabs_dev(const DevC64& z) {
#ifdef __CUDA_ARCH__
    return ::hypot(z.re, z.im);
#else
    return std::hypot(z.re, z.im);
#endif
}

__host__ __device__ inline DevC64 csqrt_dev(const DevC64& z) {
#ifdef __CUDA_ARCH__
    double r = ::hypot(z.re, z.im);
#else
    double r = std::hypot(z.re, z.im);
#endif
    if (r == 0.0) return DevC64(0.0, 0.0);
    if (z.re >= 0.0) {
        double u = std::sqrt(0.5 * (r + z.re));
        return DevC64(u, z.im / (2.0 * u));
    } else {
        double v = std::sqrt(0.5 * (r - z.re));
        if (z.im < 0.0) v = -v;
        return DevC64(z.im / (2.0 * v), v);
    }
}

__host__ __device__ inline DevC64 cexp_dev(const DevC64& z) {
    double ex = std::exp(z.re);
#ifdef __CUDA_ARCH__
    double s = 0.0, c = 0.0;
    ::sincos(z.im, &s, &c);
    return DevC64(ex * c, ex * s);
#else
    return DevC64(ex * std::cos(z.im), ex * std::sin(z.im));
#endif
}

__host__ __device__ inline DevC64 clog_dev(const DevC64& z) {
    return DevC64(std::log(cabs_dev(z)), std::atan2(z.im, z.re));
}

__host__ __device__ inline DevC64 csin_dev(const DevC64& z) {
    double s = std::sin(z.re), c = std::cos(z.re);
    return DevC64(s * std::cosh(z.im), c * std::sinh(z.im));
}

__host__ __device__ inline DevC64 ccos_dev(const DevC64& z) {
    double s = std::sin(z.re), c = std::cos(z.re);
    return DevC64(c * std::cosh(z.im), -s * std::sinh(z.im));
}

// ============================================================================
// CUDA / cuBLAS / cuSOLVER Error Checking
// ============================================================================
inline const char* cublas_status_str(cublasStatus_t st) noexcept {
    switch (st) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

inline const char* cusolver_status_str(cusolverStatus_t st) noexcept {
    switch (st) {
        case CUSOLVER_STATUS_SUCCESS: return "CUSOLVER_STATUS_SUCCESS";
        case CUSOLVER_STATUS_NOT_INITIALIZED: return "CUSOLVER_STATUS_NOT_INITIALIZED";
        case CUSOLVER_STATUS_ALLOC_FAILED: return "CUSOLVER_STATUS_ALLOC_FAILED";
        case CUSOLVER_STATUS_INVALID_VALUE: return "CUSOLVER_STATUS_INVALID_VALUE";
        case CUSOLVER_STATUS_ARCH_MISMATCH: return "CUSOLVER_STATUS_ARCH_MISMATCH";
        case CUSOLVER_STATUS_EXECUTION_FAILED: return "CUSOLVER_STATUS_EXECUTION_FAILED";
        case CUSOLVER_STATUS_INTERNAL_ERROR: return "CUSOLVER_STATUS_INTERNAL_ERROR";
        case CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return "CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
        default: return "CUSOLVER_STATUS_UNKNOWN";
    }
}

#define KORRINGA_CUDA_CHECK(call)                                                          \
    do {                                                                                   \
        cudaError_t err__ = (call);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +      \
                                     std::to_string(__LINE__) + ": " +                     \
                                     cudaGetErrorString(err__));                           \
        }                                                                                  \
    } while (0)

#define KORRINGA_CUDA_CHECK_LAST() KORRINGA_CUDA_CHECK(cudaGetLastError())

#define KORRINGA_CUBLAS_CHECK(call)                                                        \
    do {                                                                                   \
        cublasStatus_t st__ = (call);                                                      \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                               \
            throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" +    \
                                     std::to_string(__LINE__) + ": " +                     \
                                     cublas_status_str(st__));                             \
        }                                                                                  \
    } while (0)

#define KORRINGA_CUSOLVER_CHECK(call)                                                      \
    do {                                                                                   \
        cusolverStatus_t st__ = (call);                                                    \
        if (st__ != CUSOLVER_STATUS_SUCCESS) {                                             \
            throw std::runtime_error(std::string("cuSOLVER error at ") + __FILE__ + ":" +  \
                                     std::to_string(__LINE__) + ": " +                     \
                                     cusolver_status_str(st__));                           \
        }                                                                                  \
    } while (0)

// ============================================================================
// Device Telemetry & RAII DeviceBuf + Persistent CudaWorkspacePool
// ============================================================================
bool is_available_impl() noexcept {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        cudaGetLastError();
        return false;
    }
    return true;
}

int active_device_id_impl() noexcept {
    if (!is_available_impl()) return -1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return dev;
}

bool memory_pool_enabled_impl() noexcept {
    return korringa::cuda_memory_pool_enabled();
}

double vram_free_mib_impl() noexcept {
    if (!is_available_impl()) return 0.0;
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return static_cast<double>(free_bytes) / (1024.0 * 1024.0);
}

double vram_total_mib_impl() noexcept {
    if (!is_available_impl()) return 0.0;
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return static_cast<double>(total_bytes) / (1024.0 * 1024.0);
}

double vram_used_mib_impl() noexcept {
    if (!is_available_impl()) return 0.0;
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return static_cast<double>(total_bytes - free_bytes) / (1024.0 * 1024.0);
}

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceBuf() = default;
    explicit DeviceBuf(size_t n) { alloc(n); }
    ~DeviceBuf() { free(); }

    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;

    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            free();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        if (n <= count && ptr != nullptr) return;
        free();
        if (n > 0) {
            KORRINGA_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
            count = n;
        }
    }

    void zero() {
        if (ptr && count > 0) {
            KORRINGA_CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
        }
    }

    void zero_async(cudaStream_t stream) {
        if (ptr && count > 0) {
            KORRINGA_CUDA_CHECK(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream));
        }
    }

    void free() noexcept {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        count = 0;
    }

    void upload(const T* host, size_t n) {
        alloc(n);
        if (n > 0) {
            KORRINGA_CUDA_CHECK(cudaMemcpy(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void upload_async(const T* host, size_t n, cudaStream_t stream) {
        alloc(n);
        if (n > 0) {
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice, stream));
        }
    }

    void download(T* host, size_t n) const {
        if (n > 0) {
            KORRINGA_CUDA_CHECK(cudaMemcpy(host, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void download_async(T* host, size_t n, cudaStream_t stream) const {
        if (n > 0) {
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(host, ptr, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
        }
    }
};

struct CublasMathModeGuard {
    cublasHandle_t handle = nullptr;
    cublasMath_t prev_mode = CUBLAS_DEFAULT_MATH;
    bool active = false;

    CublasMathModeGuard(cublasHandle_t h, cublasMath_t mode) : handle(h) {
        if (handle && cublasGetMathMode(handle, &prev_mode) == CUBLAS_STATUS_SUCCESS &&
            prev_mode != mode) {
            if (cublasSetMathMode(handle, mode) == CUBLAS_STATUS_SUCCESS) {
                active = true;
            }
        }
    }
    ~CublasMathModeGuard() {
        if (active && handle) {
            cublasSetMathMode(handle, prev_mode);
        }
    }
    CublasMathModeGuard(const CublasMathModeGuard&) = delete;
    CublasMathModeGuard& operator=(const CublasMathModeGuard&) = delete;
};

/// Persistent GPU workspace pool managing cuBLAS/cuSOLVER handles, async streams,
/// cached Wigner 3j^2 tables, and reusable scratch slabs for zero-drift VRAM reuse.
struct CudaWorkspacePool {
    std::mutex mtx;
    int expected_device_id = -1;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    cudaStream_t stream = nullptr;

    // Reusable device scratch slabs (grow monotonically up to high-water mark)
    uint8_t* d_pot_buf = nullptr;
    size_t pot_cap = 0;
    std::vector<uint8_t> h_pot_stage;

    uint8_t* d_rtr_io_buf = nullptr;
    size_t rtr_io_cap = 0;

    uint8_t* h_rtr_pinned = nullptr;
    size_t rtr_pinned_cap = 0;

    uint8_t* d_shell_buf = nullptr;
    size_t shell_cap = 0;

    uint8_t* d_post_buf = nullptr;
    size_t post_cap = 0;

    uint8_t* d_solver_arena = nullptr;
    size_t solver_arena_cap = 0;
    static constexpr size_t kMaxPersistentArenaBytes = 256ULL * 1024 * 1024;

    std::unordered_map<int, std::pair<std::vector<double>, double*>> w3j_cache;

    static CudaWorkspacePool& instance() {
        static CudaWorkspacePool pool;
        return pool;
    }

    ~CudaWorkspacePool() {
        // Guard against teardown after CUDA driver/runtime unloading at process exit.
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) return;
        if (d_pot_buf) cudaFree(d_pot_buf);
        if (d_rtr_io_buf) cudaFree(d_rtr_io_buf);
        if (h_rtr_pinned) cudaFreeHost(h_rtr_pinned);
        if (d_shell_buf) cudaFree(d_shell_buf);
        if (d_post_buf) cudaFree(d_post_buf);
        if (d_solver_arena) cudaFree(d_solver_arena);
        for (auto& kv : w3j_cache) {
            if (kv.second.second) cudaFree(kv.second.second);
        }
        if (stream) cudaStreamDestroy(stream);
        if (cublas) cublasDestroy(cublas);
        if (cusolver) cusolverDnDestroy(cusolver);
    }

    void verify_device_locked() {
        int cur = -1;
        KORRINGA_CUDA_CHECK(cudaGetDevice(&cur));
        if (expected_device_id < 0) {
            expected_device_id = cur;
        } else if (cur != expected_device_id) {
            throw std::runtime_error(
                "CUDA device_id mismatch in CudaWorkspacePool: expected " +
                std::to_string(expected_device_id) + ", got " + std::to_string(cur));
        }
    }

    cudaStream_t get_stream() {
        verify_device_locked();
        if (!stream) {
            KORRINGA_CUDA_CHECK(cudaStreamCreate(&stream));
        }
        return stream;
    }

    cublasHandle_t get_cublas() {
        cudaStream_t s = get_stream();
        if (!cublas) {
            KORRINGA_CUBLAS_CHECK(cublasCreate(&cublas));
        }
        KORRINGA_CUBLAS_CHECK(cublasSetStream(cublas, s));
        return cublas;
    }

    cusolverDnHandle_t get_cusolver() {
        cudaStream_t s = get_stream();
        if (!cusolver) {
            KORRINGA_CUSOLVER_CHECK(cusolverDnCreate(&cusolver));
        }
        KORRINGA_CUSOLVER_CHECK(cusolverDnSetStream(cusolver, s));
        return cusolver;
    }

    static uint8_t* ensure_slab(uint8_t*& ptr, size_t& cap, size_t needed) {
        if (needed > cap) {
            if (ptr) {
                cudaFree(ptr);
                ptr = nullptr;
                cap = 0;
            }
            size_t alloc_sz = std::max(needed, size_t(65536));
            KORRINGA_CUDA_CHECK(cudaMalloc(&ptr, alloc_sz));
            cap = alloc_sz;
        }
        return ptr;
    }

    uint8_t* ensure_pot_bytes(size_t n) {
        verify_device_locked();
        return ensure_slab(d_pot_buf, pot_cap, n);
    }
    uint8_t* ensure_rtr_io_bytes(size_t n) {
        verify_device_locked();
        return ensure_slab(d_rtr_io_buf, rtr_io_cap, n);
    }
    uint8_t* ensure_shell_bytes(size_t n) {
        verify_device_locked();
        return ensure_slab(d_shell_buf, shell_cap, n);
    }
    uint8_t* ensure_post_bytes(size_t n) {
        verify_device_locked();
        return ensure_slab(d_post_buf, post_cap, n);
    }

    void release_large_transient_slabs(size_t threshold = 16ULL * 1024 * 1024) {
        auto drop = [&](uint8_t*& p, size_t& cap) {
            if (p && cap > threshold) {
                cudaFree(p);
                p = nullptr;
                cap = 0;
            }
        };
        drop(d_solver_arena, solver_arena_cap);
        drop(d_shell_buf, shell_cap);
        drop(d_rtr_io_buf, rtr_io_cap);
    }

    uint8_t* ensure_rtr_pinned_bytes(size_t n) {
        verify_device_locked();
        if (n > rtr_pinned_cap) {
            if (h_rtr_pinned) {
                cudaFreeHost(h_rtr_pinned);
                h_rtr_pinned = nullptr;
                rtr_pinned_cap = 0;
            }
            size_t alloc_sz = std::max(n, size_t(65536));
            if (cudaHostAlloc(&h_rtr_pinned, alloc_sz, cudaHostAllocDefault) == cudaSuccess) {
                rtr_pinned_cap = alloc_sz;
            } else {
                cudaGetLastError();
                return nullptr;
            }
        }
        return h_rtr_pinned;
    }

    const std::vector<double>& get_w3j_host(int l_max) {
        auto it = w3j_cache.find(l_max);
        if (it != w3j_cache.end()) return it->second.first;
        std::vector<double> tab;
        math::build_wigner_3j_000_sq_table(l_max, l_max, 2 * l_max, tab);
        auto ins = w3j_cache.emplace(l_max, std::make_pair(std::move(tab), static_cast<double*>(nullptr)));
        return ins.first->second.first;
    }

    const double* get_w3j_device(int l_max) {
        verify_device_locked();
        const auto& host_tab = get_w3j_host(l_max);
        auto& entry = w3j_cache.at(l_max);
        if (!entry.second && !host_tab.empty()) {
            KORRINGA_CUDA_CHECK(cudaMalloc(&entry.second, host_tab.size() * sizeof(double)));
            KORRINGA_CUDA_CHECK(cudaMemcpy(entry.second, host_tab.data(),
                                           host_tab.size() * sizeof(double), cudaMemcpyHostToDevice));
        }
        return entry.second;
    }
};

void trim_workspace_pool_impl() noexcept {
    auto& pool = CudaWorkspacePool::instance();
    std::lock_guard<std::mutex> lk(pool.mtx);
    if (pool.stream) {
        cudaStreamSynchronize(pool.stream);
    }
    if (pool.d_pot_buf) {
        cudaFree(pool.d_pot_buf);
        pool.d_pot_buf = nullptr;
    }
    pool.pot_cap = 0;
    std::vector<uint8_t>().swap(pool.h_pot_stage);

    if (pool.d_rtr_io_buf) {
        cudaFree(pool.d_rtr_io_buf);
        pool.d_rtr_io_buf = nullptr;
    }
    pool.rtr_io_cap = 0;

    if (pool.h_rtr_pinned) {
        cudaFreeHost(pool.h_rtr_pinned);
        pool.h_rtr_pinned = nullptr;
    }
    pool.rtr_pinned_cap = 0;

    if (pool.d_shell_buf) {
        cudaFree(pool.d_shell_buf);
        pool.d_shell_buf = nullptr;
    }
    pool.shell_cap = 0;

    if (pool.d_post_buf) {
        cudaFree(pool.d_post_buf);
        pool.d_post_buf = nullptr;
    }
    pool.post_cap = 0;

    if (pool.d_solver_arena) {
        cudaFree(pool.d_solver_arena);
        pool.d_solver_arena = nullptr;
    }
    pool.solver_arena_cap = 0;

    for (auto& kv : pool.w3j_cache) {
        if (kv.second.second) {
            cudaFree(kv.second.second);
            kv.second.second = nullptr;
        }
    }
    cudaGetLastError();
}

/// Scoped sub-allocator backed by CudaWorkspacePool::d_solver_arena when within
/// kMaxPersistentArenaBytes and pooling is enabled, or a temporary RAII DeviceBuf otherwise.
struct ScopedArena {
    uint8_t* base = nullptr;
    size_t offset = 0;
    size_t total = 0;
    DeviceBuf<uint8_t> overflow_buf;

    explicit ScopedArena(size_t total_bytes) : total(total_bytes) {
        if (total_bytes == 0) return;
        if (cuda_memory_pool_enabled() &&
            total_bytes <= CudaWorkspacePool::kMaxPersistentArenaBytes) {
            auto& pool = CudaWorkspacePool::instance();
            std::lock_guard<std::mutex> lk(pool.mtx);
            pool.verify_device_locked();
            base = CudaWorkspacePool::ensure_slab(pool.d_solver_arena, pool.solver_arena_cap, total_bytes);
        } else {
            if (cuda_memory_pool_enabled()) {
                auto& pool = CudaWorkspacePool::instance();
                std::lock_guard<std::mutex> lk(pool.mtx);
                pool.verify_device_locked();
                pool.release_large_transient_slabs();
            }
            overflow_buf.alloc(total_bytes);
            base = overflow_buf.ptr;
        }
    }

    static constexpr size_t align256(size_t x) noexcept { return (x + 255ULL) & ~255ULL; }

    template <typename T>
    T* slice(size_t count) {
        if (count == 0) return nullptr;
        size_t aligned = align256(offset);
        size_t bytes = count * sizeof(T);
        if (aligned + bytes > total) {
            throw std::runtime_error("ScopedArena overflow");
        }
        T* p = reinterpret_cast<T*>(base + aligned);
        offset = aligned + bytes;
        return p;
    }
};

// ============================================================================
// Device Special Functions (Bessel, Hankel, Modified Bessel, Y_lm, Indexing)
// ============================================================================
__device__ constexpr int axial_ml_offset_dev(int l_max, int m) {
    if (m == 0) return 0;
    int k = (m > 0) ? m : -m;
    int base = (2 * k - 1) * (l_max + 1) - k * (k - 1);
    return (m > 0) ? base : (base + (l_max - k + 1));
}

__device__ constexpr int gax_m_offset_dev(int l_max, int m) {
    int n = l_max + 1;
    int full = n * (n + 1) * (2 * n + 1) / 6;
    int rem = l_max - m + 1;
    return full - rem * (rem + 1) * (2 * rem + 1) / 6;
}

__device__ constexpr int wigner_d_offset_dev(int l) {
    return l * (2 * l - 1) * (2 * l + 1) / 3;
}

__device__ constexpr int wigner_d_total_size_dev(int l_max) {
    return wigner_d_offset_dev(l_max + 1);
}

__device__ constexpr int n_channels_dev(int l_max) {
    return (l_max + 1) * (l_max + 1);
}

__device__ constexpr int lm_to_L_dev(int l, int m) {
    return l * (l + 1) + m;
}

__device__ inline void fast_L_to_lm_dev(int L, int& l, int& m) {
    int l_est = static_cast<int>(::sqrtf(static_cast<float>(L) + 0.25f));
    while ((l_est + 1) * (l_est + 1) <= L) ++l_est;
    while (l_est * l_est > L) --l_est;
    l = l_est;
    m = L - l * (l + 1);
}

__device__ inline DevC64 pow_minus_i_dev(int p) {
    switch (p & 3) {
        case 0: return DevC64(1.0, 0.0);
        case 1: return DevC64(0.0, -1.0);
        case 2: return DevC64(-1.0, 0.0);
        default: return DevC64(0.0, 1.0);
    }
}

__device__ inline void sph_bessel_jy_deriv_dev(int l_max, const DevC64& z,
                                               DevC64* j_out, DevC64* y_out,
                                               DevC64* jp_out, DevC64* yp_out) {
    if (l_max < 0) return;
    double az = cabs_dev(z);
    if (az < 1e-10) {
        DevC64 z2 = z * z;
        DevC64 term(1.0, 0.0);
        for (int l = 0; l <= l_max; ++l) {
            if (l > 0) term = term * (z / static_cast<double>(2 * l + 1));
            j_out[l] = term * (DevC64(1.0, 0.0) - z2 / static_cast<double>(2 * (2 * l + 3)));
        }
        if (az == 0.0) {
            for (int l = 0; l <= l_max; ++l) y_out[l] = DevC64(-1e300, 0.0);
        } else {
            DevC64 inv_z = DevC64(1.0, 0.0) / z;
            DevC64 yterm = -inv_z;
            y_out[0] = yterm;
            for (int l = 1; l <= l_max; ++l) {
                yterm = yterm * (static_cast<double>(2 * l - 1) * inv_z);
                y_out[l] = yterm;
            }
        }
    } else {
        DevC64 inv_z = DevC64(1.0, 0.0) / z;
        DevC64 sz = csin_dev(z);
        DevC64 cz = ccos_dev(z);
        DevC64 j0_exact = sz * inv_z;
        DevC64 j1_exact = (j0_exact - cz) * inv_z;

        int m_start = ((l_max > static_cast<int>(az)) ? l_max : static_cast<int>(az)) + 50;
        DevC64 f_next(0.0, 0.0);
        DevC64 f_curr(1e-30, 0.0);
        for (int l = m_start; l >= 1; --l) {
            DevC64 f_prev = (static_cast<double>(2 * l + 1) * inv_z) * f_curr - f_next;
            if (l - 1 <= l_max) j_out[l - 1] = f_prev;
            if (l <= l_max) j_out[l] = f_curr;
            f_next = f_curr;
            f_curr = f_prev;
            if (cabs_dev(f_curr) > 1e100) {
                f_curr *= 1e-100;
                f_next *= 1e-100;
                for (int k = l - 1; k <= l_max; ++k) {
                    if (k >= 0) j_out[k] *= 1e-100;
                }
            }
        }
        if (l_max == 0) {
            j_out[0] = j0_exact;
        } else {
            DevC64 scale = (cabs_dev(j_out[0]) >= cabs_dev(j_out[1])) ? (j0_exact / j_out[0])
                                                                     : (j1_exact / j_out[1]);
            for (int l = 0; l <= l_max; ++l) j_out[l] = j_out[l] * scale;
        }

        DevC64 y0 = -cz * inv_z;
        y_out[0] = y0;
        if (l_max >= 1) {
            DevC64 y1 = (y0 - sz) * inv_z;
            y_out[1] = y1;
            for (int l = 1; l < l_max; ++l) {
                y_out[l + 1] = (static_cast<double>(2 * l + 1) * inv_z) * y_out[l] - y_out[l - 1];
            }
        }
    }

    DevC64 inv_z = DevC64(1.0, 0.0) / z;
    if (l_max == 0) {
        DevC64 sz = csin_dev(z);
        DevC64 cz = ccos_dev(z);
        jp_out[0] = -((sz * inv_z - cz) * inv_z);
        yp_out[0] = -((-cz * inv_z - sz) * inv_z);
        return;
    }
    jp_out[0] = -j_out[1];
    yp_out[0] = -y_out[1];
    for (int l = 1; l <= l_max; ++l) {
        double c = static_cast<double>(l + 1);
        jp_out[l] = j_out[l - 1] - (c * inv_z) * j_out[l];
        yp_out[l] = y_out[l - 1] - (c * inv_z) * y_out[l];
    }
}

__device__ inline void mod_sph_bessel_scaled_dev(int l_max, double x, double* out) {
    if (l_max < 0) return;
    if (x <= 0.0) {
        out[0] = 1.0;
        for (int l = 1; l <= l_max; ++l) out[l] = 0.0;
        return;
    }
    if (x < 1e-8) {
        double ex = ::exp(-x);
        double x2 = x * x;
        double term = ex;
        for (int l = 0; l <= l_max; ++l) {
            if (l > 0) term *= x / static_cast<double>(2 * l + 1);
            out[l] = term * (1.0 + x2 / static_cast<double>(2 * (2 * l + 3)));
        }
        return;
    }

    double g0_exact = -::expm1(-2.0 * x) / (2.0 * x);
    if (l_max == 0) {
        out[0] = g0_exact;
        return;
    }
    int m_start = ((l_max > static_cast<int>(x)) ? l_max : static_cast<int>(x)) + 45;
    double inv_x = 1.0 / x;
    double g_next = 0.0;
    double g_curr = 1e-30;
    for (int l = m_start; l >= 1; --l) {
        double g_prev = static_cast<double>(2 * l + 1) * inv_x * g_curr + g_next;
        if (l - 1 <= l_max) out[l - 1] = g_prev;
        if (l <= l_max) out[l] = g_curr;
        g_next = g_curr;
        g_curr = g_prev;
        if (g_curr > 1e100) {
            g_curr *= 1e-100;
            g_next *= 1e-100;
            for (int k = l - 1; k <= l_max; ++k) {
                if (k >= 0) out[k] *= 1e-100;
            }
        }
    }
    double scale = g0_exact / out[0];
    for (int l = 0; l <= l_max; ++l) out[l] *= scale;
}

// ============================================================================
// Self-Contained Physics Helpers (IMFP, Debye, Hedin-Lundqvist Self-Energy)
// ============================================================================
constexpr double kHalfAlpha2 = 0.5 * ALPHA_FS * ALPHA_FS;

struct ElementPhys {
    double mass_amu;
    double density_g_cm3;
    double n_valence;
    double debye_temp_K;
};

constexpr ElementPhys kElemPhys[92] = {
    {  1.0080,  0.0708,  1.0,  110.0}, {  4.0026,  0.1250,  2.0,   30.0},
    {  6.9400,  0.5340,  1.0,  344.0}, {  9.0122,  1.8500,  2.0, 1440.0},
    { 10.8100,  2.3400,  3.0, 1250.0}, { 12.0110,  2.2670,  4.0, 2230.0},
    { 14.0070,  1.0260,  5.0,   80.0}, { 15.9990,  1.4290,  6.0,  500.0},
    { 18.9984,  1.5050,  7.0,  100.0}, { 20.1797,  1.2070,  8.0,   75.0},
    { 22.9898,  0.9680,  1.0,  158.0}, { 24.3050,  1.7380,  2.0,  400.0},
    { 26.9815,  2.7000,  3.0,  428.0}, { 28.0850,  2.3290,  4.0,  645.0},
    { 30.9738,  1.8230,  5.0,  200.0}, { 32.0600,  2.0700,  6.0,  200.0},
    { 35.4500,  1.5600,  7.0,  115.0}, { 39.9480,  1.6560,  8.0,   92.0},
    { 39.0983,  0.8620,  1.0,   91.0}, { 40.0780,  1.5500,  2.0,  230.0},
    { 44.9559,  2.9850,  3.0,  360.0}, { 47.8670,  4.5060,  4.0,  420.0},
    { 50.9415,  6.1100,  5.0,  380.0}, { 51.9961,  7.1900,  6.0,  630.0},
    { 54.9380,  7.2100,  7.0,  410.0}, { 55.8450,  7.8740,  8.0,  470.0},
    { 58.9332,  8.9000,  9.0,  445.0}, { 58.6934,  8.9080, 10.0,  450.0},
    { 63.5460,  8.9600, 11.0,  343.0}, { 65.3800,  7.1400, 12.0,  327.0},
    { 69.7230,  5.9100,  3.0,  320.0}, { 72.6300,  5.3230,  4.0,  374.0},
    { 74.9216,  5.7270,  5.0,  282.0}, { 78.9710,  4.8100,  6.0,   90.0},
    { 79.9040,  3.1028,  7.0,  110.0}, { 83.7980,  2.4130,  8.0,   72.0},
    { 85.4678,  1.5320,  1.0,   56.0}, { 87.6200,  2.6400,  2.0,  147.0},
    { 88.9058,  4.4720,  3.0,  280.0}, { 91.2240,  6.5200,  4.0,  291.0},
    { 92.9064,  8.5700,  5.0,  275.0}, { 95.9500, 10.2800,  6.0,  450.0},
    { 98.0000, 11.5000,  7.0,  350.0}, {101.0700, 12.4500,  8.0,  600.0},
    {102.9055, 12.4100,  9.0,  480.0}, {106.4200, 12.0230, 10.0,  274.0},
    {107.8682, 10.4900, 11.0,  225.0}, {112.4140,  8.6500, 12.0,  209.0},
    {114.8180,  7.3100,  3.0,  108.0}, {118.7100,  7.3100,  4.0,  200.0},
    {121.7600,  6.6970,  5.0,  211.0}, {127.6000,  6.2400,  6.0,  153.0},
    {126.9045,  4.9330,  7.0,  106.0}, {131.2930,  2.9420,  8.0,   64.0},
    {132.9055,  1.9300,  1.0,   38.0}, {137.3270,  3.5100,  2.0,  110.0},
    {138.9055,  6.1620,  3.0,  142.0}, {140.1160,  6.7700,  4.0,  140.0},
    {140.9077,  6.7700,  3.0,  145.0}, {144.2420,  7.0100,  3.0,  150.0},
    {145.0000,  7.2600,  3.0,  150.0}, {150.3600,  7.5200,  3.0,  150.0},
    {151.9640,  5.2640,  2.0,  120.0}, {157.2500,  7.9000,  3.0,  200.0},
    {158.9254,  8.2300,  3.0,  160.0}, {162.5000,  8.5400,  3.0,  210.0},
    {164.9303,  8.7900,  3.0,  180.0}, {167.2590,  9.0660,  3.0,  190.0},
    {168.9342,  9.3200,  3.0,  200.0}, {173.0450,  6.9000,  2.0,  120.0},
    {174.9668,  9.8410,  3.0,  210.0}, {178.4900, 13.3100,  4.0,  252.0},
    {180.9479, 16.6900,  5.0,  240.0}, {183.8400, 19.2500,  6.0,  400.0},
    {186.2070, 21.0200,  7.0,  430.0}, {190.2300, 22.5900,  8.0,  500.0},
    {192.2170, 22.5600,  9.0,  420.0}, {195.0840, 21.4500, 10.0,  240.0},
    {196.9666, 19.3000, 11.0,  165.0}, {200.5920, 13.5340, 12.0,   71.9},
    {204.3800, 11.8500,  3.0,   78.5}, {207.2000, 11.3400,  4.0,  105.0},
    {208.9804,  9.7800,  5.0,  119.0}, {209.0000,  9.1960,  6.0,  100.0},
    {210.0000,  7.0000,  7.0,   90.0}, {222.0000,  4.4000,  8.0,   60.0},
    {223.0000,  1.8700,  1.0,   35.0}, {226.0000,  5.5000,  2.0,  100.0},
    {227.0000, 10.0700,  3.0,  124.0}, {232.0377, 11.7200,  4.0,  163.0},
    {231.0359, 15.3700,  5.0,  185.0}, {238.0289, 19.1000,  6.0,  207.0}
};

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

inline double xalpha_xc_ha(double rho_bohr, double alpha_val = 0.7) noexcept {
    if (rho_bohr <= 1e-24) return 0.0;
    double rs = std::cbrt(3.0 / (FOUR_PI * rho_bohr));
    constexpr double c_x = 0.6108870574913426;
    return -1.5 * alpha_val * c_x / rs;
}

inline double pz81_lda_xc_ha(double rho_bohr) noexcept {
    if (rho_bohr <= 1e-24) return 0.0;
    double rs = std::cbrt(3.0 / (FOUR_PI * rho_bohr));
    constexpr double c_x = 0.6108870574913426;
    double vx = -c_x / rs;
    double vc = 0.0;
    if (rs >= 1.0) {
        double srt = std::sqrt(rs);
        double denom = 1.0 + 1.0529 * srt + 0.3334 * rs;
        double ec = -0.1423 / denom;
        vc = ec * (1.0 + (7.0 / 6.0) * 1.0529 * srt + (4.0 / 3.0) * 0.3334 * rs) / denom;
    } else {
        double lrs = std::log(rs);
        vc = 0.0311 * lrs + (-0.0480 - 0.0311 / 3.0) +
             (2.0 / 3.0) * 0.0020 * rs * lrs + ((2.0 * (-0.0116) - 0.0020) / 3.0) * rs;
    }
    return vx + vc;
}

/// Hedin & Lundqvist (J. Phys. C 4, 2064, 1971) complex single-plasmon-pole correlation self-energy.
DevC64 compute_hl_correlation_exact(double rs, double x) {
    if (x < 1.0) x = 1.0;
    constexpr double alpha_F = 1.9191582926775128;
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
        if (v > 1e-7 && v < 40.0 && n_pts < 14) pts_buf[n_pts++] = v;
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
                    double lo = prev_u, hi = u, flo = prev_f;
                    for (int it = 0; it < 28; ++it) {
                        double mid = 0.5 * (lo + hi);
                        double fmid = 2.0 * x * mid - mid * mid - w_tilde(mid);
                        if (flo * fmid <= 0.0) hi = mid;
                        else { lo = mid; flo = fmid; }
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

    std::sort(pts_buf, pts_buf + n_pts);
    std::vector<double> clean_pts;
    clean_pts.reserve(n_pts);
    clean_pts.push_back(pts_buf[0]);
    for (int i = 1; i < n_pts; ++i) {
        if (pts_buf[i] - clean_pts.back() > 1e-6) clean_pts.push_back(pts_buf[i]);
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

    double re_sum = 0.0, im_sum = 0.0;
    for (size_t k = 0; k + 1 < clean_pts.size(); ++k) {
        double a0 = clean_pts[k], b0 = clean_pts[k + 1];
        double mid = 0.5 * (a0 + b0);
        double half_l = mid - a0, half_r = b0 - mid;
        for (int g = 0; g < kGL16; ++g) {
            double t = 0.5 * (kGL16Nodes[g] + 1.0);
            double wt = 0.5 * kGL16Weights[g];
            re_sum += wt * (2.0 * half_l * t) * integrand_re(a0 + half_l * t * t);
            re_sum += wt * (2.0 * half_r * t) * integrand_re(b0 - half_r * t * t);
            double u_lin = mid + 0.5 * (b0 - a0) * kGL16Nodes[g];
            im_sum += 0.5 * (b0 - a0) * kGL16Weights[g] * integrand_im(u_lin);
        }
    }
    for (int g = 0; g < kGL16; ++g) {
        double t = 0.5 * (kGL16Nodes[g] + 1.0);
        double wt = 0.5 * kGL16Weights[g];
        re_sum += wt * (c_tail / (t * t)) * integrand_re(c_tail / t);
    }
    double pref = kf * gamma * gamma / (FOUR_PI * x);
    return DevC64(pref * re_sum, pref * im_sum);
}

struct HLTableCache {
    static constexpr int kNRs = 56;
    static constexpr int kNX  = 72;
    static constexpr double kLnRsMin = -11.512925464970229;
    static constexpr double kLnRsMax =  2.995732273553991;
    static constexpr double kXMin    = 1.0;
    static constexpr double kXMax    = 40.0;

    std::vector<DevC64> data;
    std::vector<double> x_grid;

    static const HLTableCache& instance() {
        static HLTableCache inst;
        return inst;
    }

    DevC64 eval(double rho_bohr, double p_over_kf) const noexcept {
        if (rho_bohr <= 1e-24) return DevC64(0.0, 0.0);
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
        double u_rs = std::clamp((lrs - kLnRsMin) / (kLnRsMax - kLnRsMin) * (kNRs - 1),
                                 0.0, static_cast<double>(kNRs - 1) - 1e-9);
        int ir0 = static_cast<int>(u_rs);
        int ir1 = std::min(ir0 + 1, kNRs - 1);
        double fr = u_rs - ir0;

        if (x >= kXMax) {
            DevC64 c_end = data[ir0 * kNX + (kNX - 1)] * (1.0 - fr) + data[ir1 * kNX + (kNX - 1)] * fr;
            double ratio = kXMax / x;
            return DevC64(sig_x + Ef * c_end.re * (ratio * ratio),
                          Ef * c_end.im * (ratio * (std::log(x) / std::log(kXMax))));
        }

        double s = std::sqrt((x - kXMin) / (kXMax - kXMin));
        double u_x = std::clamp(s * (kNX - 1), 0.0, static_cast<double>(kNX - 1) - 1e-9);
        int ix0 = static_cast<int>(u_x);
        int ix1 = std::min(ix0 + 1, kNX - 1);
        double fx = u_x - ix0;

        DevC64 v00 = data[ir0 * kNX + ix0];
        DevC64 v01 = data[ir0 * kNX + ix1];
        DevC64 v10 = data[ir1 * kNX + ix0];
        DevC64 v11 = data[ir1 * kNX + ix1];
        DevC64 c_dimless = (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fr) +
                           (v10 * (1.0 - fx) + v11 * fx) * fr;
        return DevC64(sig_x + Ef * c_dimless.re, Ef * c_dimless.im);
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
            DevC64 sc = compute_hl_correlation_exact(rs, x_grid[ix]);
            data[idx] = sc / Ef;
        }, 16);
    }
};

double compute_imfp_local(ImfpModel model, double E_kin_eV, int z_avg,
                          double density_g_cm3, double molar_mass_g,
                          double n_valence, double bandgap_eV,
                          double override_imfp_A) {
    if (override_imfp_A > 0.0) return override_imfp_A;
    if (model == ImfpModel::Fixed) return 10.0;

    int z_idx = std::clamp(z_avg, 1, 92) - 1;
    const ElementPhys& el = kElemPhys[z_idx];
    double rho = (density_g_cm3 > 0.0) ? density_g_cm3 : el.density_g_cm3;
    double M = (molar_mass_g > 0.0) ? molar_mass_g : el.mass_amu;
    double Nv = (n_valence > 0.0) ? n_valence : el.n_valence;
    double E = std::max(E_kin_eV, 5.0);

    if (model == ImfpModel::SeahDench) {
        double a_A = std::cbrt(M / (0.602214076 * rho));
        double a_nm = 0.1 * a_A;
        return (bandgap_eV > 0.5)
                   ? a_A * (2170.0 / (E * E) + 0.72 * std::sqrt(a_nm * E))
                   : a_A * (538.0 / (E * E) + 0.41 * std::sqrt(a_nm * E));
    }

    if (model == ImfpModel::HedinLundqvist) {
        double n_val_A3 = (Nv * rho * 0.602214076) / M;
        double rho_bohr = std::max(1e-6, n_val_A3 * BOHR_A * BOHR_A * BOHR_A);
        double rs = std::cbrt(3.0 / (FOUR_PI * rho_bohr));
        double kf = 1.9191582926775128 / rs;
        double Ef_eV = 0.5 * kf * kf * HARTREE_EV;
        double x = std::sqrt(std::max(1.0, (Ef_eV + E) / Ef_eV));
        DevC64 sig_ha = HLTableCache::instance().eval(rho_bohr, x);
        double im_eV = -sig_ha.im * HARTREE_EV;
        double kr = std::sqrt(E / HBAR2_2ME);
        if (im_eV > 1e-4) return (kr * HBAR2_2ME) / im_eV;
    }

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
        return a_A * (538.0 / (E * E) + 0.41 * std::sqrt(0.1 * a_A * E));
    }
    double lam_low = lam50 * std::pow(50.0 / E, 0.35);
    double lam_raw = eval_tpp2m_at(E);
    return (lam_raw > 0.0) ? std::max(lam_raw, lam_low) : lam_low;
}

double compute_debye_u2_3d_local(double mass_amu, double debye_temp_K, double temperature_K) noexcept {
    if (mass_amu <= 0.0 || debye_temp_K <= 0.0) return 0.0;
    double T = std::max(0.0, temperature_K);
    constexpr double kPref3D = 436.5758405;
    double factor = 0.25;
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

// ============================================================================
// 1. GPU Batched Numerov Phase Shifts & Brouder Thermal T-Matrix
// ============================================================================
__device__ inline void numerov_solve_single_dev(int n_rad, int l, double dx,
                                                const double* __restrict__ r_grid,
                                                const DevC64* __restrict__ G0_rad,
                                                const double* __restrict__ M_x_over_M,
                                                const double* __restrict__ M_re,
                                                const DevC64& k_match,
                                                double r_mt,
                                                const DevC64& j_l, const DevC64& y_l,
                                                const DevC64& jp_l, const DevC64& yp_l,
                                                bool compute_dipole,
                                                const double* __restrict__ core_u,
                                                DevC64& delta_out,
                                                DevC64& rad_dip_out) {
    const double lp_half_sq = (static_cast<double>(l) + 0.5) * (static_cast<double>(l) + 0.5);
    const double dx2 = dx * dx;
    const double h2 = dx2 / 12.0;

    int i_start = 0;
    if (l >= 4) {
        double thresh = -25.0 * 2.302585092994046 / (static_cast<double>(l) + 0.5);
        double r_target = r_mt * ::exp(thresh);
        for (int i = 0; i < n_rad - 24; ++i) {
            if (r_grid[i] < r_target) i_start = i;
            else break;
        }
    }

    auto get_g = [&](int idx) -> DevC64 {
        DevC64 g0 = G0_rad[idx];
        return DevC64(lp_half_sq + g0.re, g0.im);
    };

    DevC64 g0 = get_g(i_start);
    DevC64 g1 = get_g(i_start + 1);
    DevC64 slope = csqrt_dev(0.5 * (g0 + g1));
    if (slope.re < 0.0) slope = -slope;

    DevC64 y_prev(1.0, 0.0);
    DevC64 y_curr = cexp_dev(slope * dx);
    DevC64 w_prev = (DevC64(1.0, 0.0) - h2 * g0) * y_prev;
    DevC64 w_curr = (DevC64(1.0, 0.0) - h2 * g1) * y_curr;

    DevC64 y_nm2(0.0, 0.0), y_nm1(0.0, 0.0), y_nm0(0.0, 0.0);
    DevC64 dip_raw(0.0, 0.0);

    auto sqrt_rM = [&](int idx) -> double {
        return ::sqrt(r_grid[idx] * M_re[idx]);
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
        DevC64 gi = get_g(i);
        DevC64 gnext = get_g(i + 1);
        DevC64 w_next = 2.0 * w_curr - w_prev + dx2 * gi * y_curr;
        double d_re = 1.0 - h2 * gnext.re;
        double d_im = -h2 * gnext.im;
        double inv_d2 = 1.0 / (d_re * d_re + d_im * d_im);
        DevC64 y_next((w_next.re * d_re + w_next.im * d_im) * inv_d2,
                      (w_next.im * d_re - w_next.re * d_im) * inv_d2);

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

        double ay = cabs_dev(y_curr);
        if (ay > 1e80) {
            constexpr double inv_s = 1e-80;
            y_prev *= inv_s; y_curr *= inv_s;
            w_prev *= inv_s; w_curr *= inv_s;
            y_nm2 *= inv_s; y_nm1 *= inv_s;
            dip_raw *= inv_s;
        } else if (ay > 0.0 && ay < 1e-80) {
            constexpr double up_s = 1e80;
            y_prev *= up_s; y_curr *= up_s;
            w_prev *= up_s; w_curr *= up_s;
            y_nm2 *= up_s; y_nm1 *= up_s;
            dip_raw *= up_s;
        }
    }
    y_nm0 = y_curr;

    DevC64 k2 = k_match * k_match;
    auto get_g_ghost = [&](int step) -> DevC64 {
        double rg = r_mt * ::exp(static_cast<double>(step) * dx);
        return DevC64(lp_half_sq, 0.0) - (rg * rg) * k2;
    };

    DevC64 g_n = get_g(n_rad - 1);
    DevC64 g_p1 = get_g_ghost(1);
    DevC64 g_p2 = get_g_ghost(2);
    DevC64 w_p1 = 2.0 * w_curr - w_prev + dx2 * g_n * y_nm0;
    DevC64 y_p1 = w_p1 / (DevC64(1.0, 0.0) - h2 * g_p1);
    DevC64 w_p2 = 2.0 * w_p1 - w_curr + dx2 * g_p1 * y_p1;
    DevC64 y_p2 = w_p2 / (DevC64(1.0, 0.0) - h2 * g_p2);

    DevC64 dy_dx = (-y_p2 + 8.0 * y_p1 - 8.0 * y_nm1 + y_nm2) / (12.0 * dx);
    double mx_m = M_x_over_M ? M_x_over_M[n_rad - 1] : 0.0;
    DevC64 y_ratio = dy_dx / y_nm0;
    DevC64 gamma_l = (DevC64(-0.5 + 0.5 * mx_m, 0.0) + y_ratio) / r_mt;

    DevC64 num = k_match * jp_l - gamma_l * j_l;
    DevC64 den = k_match * yp_l - gamma_l * y_l;
    double anum = cabs_dev(num);
    double aden = cabs_dev(den);
    DevC64 delta(0.0, 0.0);
    if (anum < 1e-4 * aden && aden > 0.0) {
        DevC64 t_d = num / den;
        DevC64 t2 = t_d * t_d;
        delta = t_d * (DevC64(1.0, 0.0) - t2 * (DevC64(1.0 / 3.0, 0.0) -
                       t2 * (DevC64(0.2, 0.0) - t2 * (1.0 / 7.0))));
    } else if (anum > 0.0 || aden > 0.0) {
        DevC64 i_num(-num.im, num.re);
        DevC64 s_val = (den + i_num) / (den - i_num);
        DevC64 lg = clog_dev(s_val);
        delta = DevC64(0.5 * lg.im, -0.5 * lg.re);
    }
    delta_out = delta;

    if (compute_dipole) {
        DevC64 cd = ccos_dev(delta);
        DevC64 sd = csin_dev(delta);
        DevC64 f_val = cd * j_l - sd * y_l;
        DevC64 f_der = k_match * (cd * jp_l - sd * yp_l);
        DevC64 u_val = (sqrt_rM(n_rad - 1) / r_mt) * y_nm0;
        DevC64 u_der = gamma_l * u_val;
        double denom_norm = norm2_dev(u_val) + norm2_dev(u_der);
        DevC64 scale = (denom_norm > 0.0)
                           ? ((conj_dev(u_val) * f_val + conj_dev(u_der) * f_der) / denom_norm)
                           : DevC64(0.0, 0.0);
        DevC64 r_dip = dip_raw * scale;
        DevC64 exp_i_delta = cexp_dev(DevC64(-delta.im, delta.re));
        rad_dip_out = r_dip * exp_i_delta;
    } else {
        rad_dip_out = DevC64(0.0, 0.0);
    }
}

__global__ void k_compute_bessel_boundary(int n_et, int l_max,
                                          const DevC64* __restrict__ k_match_arr,
                                          const double* __restrict__ r_mt_arr,
                                          const int* __restrict__ type_idx_arr,
                                          DevC64* __restrict__ j_tab,
                                          DevC64* __restrict__ y_tab,
                                          DevC64* __restrict__ jp_tab,
                                          DevC64* __restrict__ yp_tab) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_et) return;
    int itype = type_idx_arr[idx];
    DevC64 z = k_match_arr[idx] * r_mt_arr[itype];
    size_t off = static_cast<size_t>(idx) * (l_max + 1);
    sph_bessel_jy_deriv_dev(l_max, z, j_tab + off, y_tab + off, jp_tab + off, yp_tab + off);
}

__global__ void k_numerov_phase_shifts(int n_energies, int n_types, int l_max, int n_rad,
                                       int emitter_type, int l_c,
                                       const double* __restrict__ r_grids,
                                       const double* __restrict__ dx_arr,
                                       const double* __restrict__ r_mt_arr,
                                       const DevC64* __restrict__ G0_rad,
                                       const double* __restrict__ M_x_over_M,
                                       const double* __restrict__ M_re,
                                       const DevC64* __restrict__ k_match,
                                       const DevC64* __restrict__ j_tab,
                                       const DevC64* __restrict__ y_tab,
                                       const DevC64* __restrict__ jp_tab,
                                       const DevC64* __restrict__ yp_tab,
                                       const double* __restrict__ core_u,
                                       DevC64* __restrict__ delta_out,
                                       DevC64* __restrict__ dip_minus_out,
                                       DevC64* __restrict__ dip_plus_out) {
    int n_l = l_max + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_energies * n_types * n_l;
    if (tid >= total) return;

    int l = tid % n_l;
    int rem = tid / n_l;
    int itype = rem % n_types;
    int ie = rem / n_types;

    int et_idx = ie * n_types + itype;
    size_t rad_off = static_cast<size_t>(et_idx) * n_rad;
    size_t type_rad_off = static_cast<size_t>(itype) * n_rad;
    size_t bessel_idx = static_cast<size_t>(et_idx) * n_l + l;

    bool is_minus = (itype == emitter_type && l_c >= 1 && l == l_c - 1);
    bool is_plus  = (itype == emitter_type && l == l_c + 1);

    DevC64 delta(0.0, 0.0), dip(0.0, 0.0);
    numerov_solve_single_dev(
        n_rad, l, dx_arr[itype],
        r_grids + type_rad_off, G0_rad + rad_off,
        M_x_over_M ? (M_x_over_M + rad_off) : nullptr,
        M_re + rad_off, k_match[et_idx], r_mt_arr[itype],
        j_tab[bessel_idx], y_tab[bessel_idx], jp_tab[bessel_idx], yp_tab[bessel_idx],
        (is_minus || is_plus), core_u, delta, dip);

    delta_out[tid] = delta;
    if (is_minus) dip_minus_out[ie] = dip;
    if (is_plus)  dip_plus_out[ie] = dip;
}

__global__ void k_mod_bessel_for_tmat(int n_et, int lp_max,
                                      const double* __restrict__ alpha_arr,
                                      double* __restrict__ g_scaled_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_et) return;
    mod_sph_bessel_scaled_dev(lp_max, alpha_arr[idx],
                              g_scaled_out + static_cast<size_t>(idx) * (lp_max + 1));
}

__global__ void k_thermal_tmatrix(int n_energies, int n_out_types, int n_phase_types,
                                  int l_max, int lp_max,
                                  const int* __restrict__ type_to_phase,
                                  const DevC64* __restrict__ t_bare,
                                  const double* __restrict__ g_scaled,
                                  const double* __restrict__ w3j_sq_table,
                                  DevC64* __restrict__ t_thermal_out) {
    int n_l = l_max + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_energies * n_out_types * n_l;
    if (tid >= total) return;

    int l = tid % n_l;
    int rem = tid / n_l;
    int itype = rem % n_out_types;
    int ie = rem / n_out_types;

    int ptype = type_to_phase[itype];
    const DevC64* t_in = t_bare + static_cast<size_t>(ie * n_phase_types + ptype) * n_l;
    const double* g_row = g_scaled + static_cast<size_t>(ie * n_out_types + itype) * (lp_max + 1);
    const double* w_l = w3j_sq_table + static_cast<size_t>(l) * n_l * (lp_max + 1);

    DevC64 sum(0.0, 0.0);
    for (int lpp = 0; lpp <= l_max; ++lpp) {
        DevC64 tlpp = t_in[lpp] * static_cast<double>(2 * lpp + 1);
        int lp_min = (l > lpp) ? (l - lpp) : (lpp - l);
        int lp_hi = l + lpp;
        if (lp_hi > lp_max) lp_hi = lp_max;
        const double* w_row = w_l + static_cast<size_t>(lpp) * (lp_max + 1);
        double weight = 0.0;
        for (int lp = lp_min; lp <= lp_hi; lp += 2) {
            weight += static_cast<double>(2 * lp + 1) * g_row[lp] * w_row[lp];
        }
        sum += tlpp * weight;
    }
    t_thermal_out[tid] = sum;
}

bool compute_phase_shifts_gpu_impl(const ClusterSpec& cluster,
                                   const ClusterPotentialData& pot,
                                   const InitialStateSpec& init_state,
                                   const std::vector<double>& energies_ext_eV,
                                   const PotentialConfig& cfg,
                                   PhaseShiftTable& out) {
    if (!is_available_impl()) return false;
    const int n_energies = static_cast<int>(energies_ext_eV.size());
    const int n_types = static_cast<int>(pot.species_pots.size());
    if (n_types <= 0) return false;
    int l_max_raw = std::max(cfg.l_max, cluster.l_max);
    for (int a = 0; a < cluster.n_atoms(); ++a) {
        l_max_raw = std::max(l_max_raw, cluster.atom_lmax(a));
    }
    const int l_max = std::clamp(l_max_raw, 0, 40);
    const int n_l = l_max + 1;
    const int n_et = n_energies * n_types;
    const int total_tasks = n_et * n_l;
    if (cfg.device == DeviceMode::CPU) return false;
    if (cfg.device == DeviceMode::Auto && total_tasks < 1024) return false;

    const int n_rad = static_cast<int>(pot.species_pots[0].r_grid_A.size());
    if (n_rad < 5) return false;
    for (int t = 1; t < n_types; ++t) {
        if (static_cast<int>(pot.species_pots[t].r_grid_A.size()) != n_rad) return false;
    }

    int emitter_atom = !init_state.emitter_indices.empty()
                           ? init_state.emitter_indices[0]
                           : (init_state.is_coherent_multicenter()
                                  ? init_state.coherent_terms[0].atom_index
                                  : cluster.emitter_index);
    int emitter_type = 0;
    for (int t = 0; t < n_types; ++t) {
        if (pot.species_pots[t].is_emitter_type) {
            emitter_type = t;
            break;
        }
    }
    if (emitter_atom >= 0 && emitter_atom < static_cast<int>(pot.atom_to_type.size())) {
        emitter_type = pot.atom_to_type[emitter_atom];
    }

    auto matches_core = [&](const MuffinTinPotential& sp) -> bool {
        if (static_cast<int>(sp.core_wf_u.size()) != n_rad) return false;
        if (init_state.n_core >= 1 && sp.core_n > 0) {
            return sp.core_n == init_state.n_core && sp.core_l == init_state.l_core;
        }
        return true;
    };
    std::vector<double> core_u(n_rad, 0.0);
    bool have_core_u = false;
    if (matches_core(pot.species_pots[emitter_type])) {
        core_u = pot.species_pots[emitter_type].core_wf_u;
        have_core_u = true;
    } else {
        for (int t = 0; t < n_types; ++t) {
            if (matches_core(pot.species_pots[t])) {
                core_u = pot.species_pots[t].core_wf_u;
                have_core_u = true;
                break;
            }
        }
    }
    // If no precomputed core orbital matching (n_core, l_core) is attached, let CPU compute via free-atom cache
    if (init_state.n_core >= 1 && !have_core_u) {
        return false;
    }

    out.energies_ext_eV = energies_ext_eV;
    out.n_types = n_types;
    out.l_max = l_max;
    out.v_mt0_eV = cfg.use_v_mt0_override ? cfg.v_mt0_override_eV : pot.v_mt0_eV;
    out.v0_eV = (cfg.v0_override_eV >= 0.0) ? cfg.v0_override_eV : pot.v0_eV;
    out.v0_per_energy_eV.resize(n_energies);
    out.atom_to_type = pot.atom_to_type;
    out.k_tilde.resize(n_energies);
    out.imfp_A.resize(n_energies);
    out.delta_l.assign(static_cast<size_t>(total_tasks), c64(0.0, 0.0));
    out.radial_dipole_minus.assign(n_energies, c64(0.0, 0.0));
    out.radial_dipole_plus.assign(n_energies, c64(0.0, 0.0));
    if (n_energies == 0) return true;

    double avg_z = 0.0, avg_rho = 0.0, avg_M = 0.0, avg_Nv = 0.0, avg_Eg = 0.0;
    if (!pot.atom_to_type.empty()) {
        for (int tid : pot.atom_to_type) {
            const auto& sp = pot.species_pots[std::clamp(tid, 0, n_types - 1)];
            avg_z += sp.z_atomic; avg_rho += sp.density_g_cm3;
            avg_M += sp.molar_mass_g; avg_Nv += sp.n_valence; avg_Eg += sp.bandgap_eV;
        }
        double inv = 1.0 / static_cast<double>(pot.atom_to_type.size());
        avg_z *= inv; avg_rho *= inv; avg_M *= inv; avg_Nv *= inv; avg_Eg *= inv;
    } else {
        for (const auto& sp : pot.species_pots) {
            avg_z += sp.z_atomic; avg_rho += sp.density_g_cm3;
            avg_M += sp.molar_mass_g; avg_Nv += sp.n_valence; avg_Eg += sp.bandgap_eV;
        }
        double inv = 1.0 / static_cast<double>(n_types);
        avg_z *= inv; avg_rho *= inv; avg_M *= inv; avg_Nv *= inv; avg_Eg *= inv;
    }

    if (cfg.xc_model == XcModel::HedinLundqvistReal ||
        cfg.xc_model == XcModel::HedinLundqvistComplex ||
        cfg.v0_model == V0Model::HedinLundqvistDynamic) {
        (void)HLTableCache::instance();
    }

    // Dynamic Hedin-Lundqvist V0(E) or constant V0 (matching potential.cpp HedinLundqvistDynamic)
    const bool dyn_hl_v0 = (cfg.v0_model == V0Model::HedinLundqvistDynamic);
    double rho_avg_bo = 0.0, ef_avg_ha = 1.0, sig_ef_re_eV = 0.0;
    if (dyn_hl_v0) {
        double rs_avg = std::clamp((pot.r_s_avg > 0.1) ? pot.r_s_avg : 2.5, 0.5, 10.0);
        rho_avg_bo = 3.0 / (FOUR_PI * rs_avg * rs_avg * rs_avg);
        double kf_avg = 1.9191582926775128 / rs_avg;
        ef_avg_ha = 0.5 * kf_avg * kf_avg;
        sig_ef_re_eV = HLTableCache::instance().eval(rho_avg_bo, 1.0).re * HARTREE_EV;
    }

    for (int ie = 0; ie < n_energies; ++ie) {
        double v0_e = out.v0_eV;
        if (dyn_hl_v0) {
            for (int iter = 0; iter < 3; ++iter) {
                double E_eff = std::max(energies_ext_eV[ie] + v0_e - out.v_mt0_eV, 0.1);
                double e_eff_ha = E_eff / HARTREE_EV;
                double x = std::sqrt(std::max(1.0, e_eff_ha / std::max(ef_avg_ha, 1e-8)));
                double sig_re_eV = HLTableCache::instance().eval(rho_avg_bo, x).re * HARTREE_EV;
                v0_e = std::max(0.5, out.v0_eV - (sig_re_eV - sig_ef_re_eV));
            }
        }
        out.v0_per_energy_eV[ie] = v0_e;
        double E_eff = std::max(energies_ext_eV[ie] + v0_e - out.v_mt0_eV, 0.1);
        double imfp = compute_imfp_local(cfg.imfp_model, E_eff, static_cast<int>(std::llround(avg_z)),
                                         avg_rho, avg_M, avg_Nv, avg_Eg, cfg.imfp_override_A);
        out.imfp_A[ie] = imfp;
        out.k_tilde[ie] = compute_k_tilde(energies_ext_eV[ie], v0_e, out.v_mt0_eV, imfp);
    }

    std::vector<DevC64> G0_rad(static_cast<size_t>(n_et) * n_rad);
    std::vector<double> M_re(static_cast<size_t>(n_et) * n_rad, 1.0);
    std::vector<double> M_x_over_M(static_cast<size_t>(n_et) * n_rad, 0.0);
    std::vector<DevC64> k_match_arr(n_et);
    std::vector<int> et_to_type(n_et);
    std::vector<double> dx_arr(n_types);
    std::vector<double> r_mt_arr(n_types);
    std::vector<double> r_grids_flat(static_cast<size_t>(n_types) * n_rad);

    for (int t = 0; t < n_types; ++t) {
        const auto& sp = pot.species_pots[t];
        r_mt_arr[t] = sp.r_mt_A;
        dx_arr[t] = std::log(sp.r_mt_A / sp.r_grid_A.front()) / (n_rad - 1);
        std::copy(sp.r_grid_A.begin(), sp.r_grid_A.end(),
                  r_grids_flat.begin() + static_cast<size_t>(t) * n_rad);
    }

    parallel_for(0, n_et, [&](int et) {
        int ie = et / n_types;
        int t = et % n_types;
        et_to_type[et] = t;
        const auto& sp = pot.species_pots[t];
        double dx = dx_arr[t];
        double E_eff_eV = std::max(energies_ext_eV[ie] + out.v0_per_energy_eV[ie] - out.v_mt0_eV, 0.1);
        double E_eff_ha = E_eff_eV / HARTREE_EV;
        double Ef_int_ha = sp.fermi_energy_eV / HARTREE_EV;
        double m_ext = cfg.scalar_relativistic ? (1.0 + kHalfAlpha2 * E_eff_ha) : 1.0;
        k_match_arr[et] = DevC64(std::sqrt(m_ext * E_eff_ha / HBAR2_2ME * HARTREE_EV), 0.0);

        std::vector<double> V_re(n_rad), V_im(n_rad, 0.0), U_re(n_rad);
        double rho_edge_bo = std::max(1e-12, sp.rho_electron_A3.back() * BOHR_A * BOHR_A * BOHR_A);
        auto eval_xc_at = [&](double rho_bo) -> DevC64 {
            if (cfg.xc_model == XcModel::XAlpha) {
                return DevC64(xalpha_xc_ha(rho_bo, 0.7) * HARTREE_EV, 0.0);
            }
            if (cfg.xc_model == XcModel::SlaterLDA) {
                return DevC64(pz81_lda_xc_ha(rho_bo) * HARTREE_EV, 0.0);
            }
            double kf = 1.9191582926775128 / std::cbrt(3.0 / (FOUR_PI * std::max(rho_bo, 1e-24)));
            double Ef_loc = 0.5 * kf * kf;
            double x = std::sqrt(std::max(1.0, 1.0 + (E_eff_ha - Ef_int_ha) / std::max(Ef_loc, 1e-8)));
            DevC64 sig_ha = HLTableCache::instance().eval(rho_bo, x);
            if (cfg.xc_model == XcModel::HedinLundqvistReal) sig_ha.im = 0.0;
            return sig_ha * HARTREE_EV;
        };

        DevC64 xc_edge = eval_xc_at(rho_edge_bo);
        for (int i = 0; i < n_rad; ++i) {
            double rho_bo = std::max(1e-24, sp.rho_electron_A3[i] * BOHR_A * BOHR_A * BOHR_A);
            DevC64 xc = eval_xc_at(rho_bo);
            V_re[i] = sp.v_coul_eV[i] + (xc.re - xc_edge.re);
            V_im[i] = std::min(0.0, xc.im);
            U_re[i] = sp.r_grid_A[i] * V_re[i];
        }

        std::vector<double> U_x, U_xx;
        if (cfg.scalar_relativistic) deriv5_uniform(U_re, dx, U_x, U_xx);

        size_t base = static_cast<size_t>(et) * n_rad;
        for (int i = 0; i < n_rad; ++i) {
            double r = sp.r_grid_A[i];
            DevC64 V_minus_E(V_re[i] - E_eff_eV, V_im[i]);
            if (cfg.scalar_relativistic) {
                double e_minus_v_ha = (E_eff_eV - V_re[i]) / HARTREE_EV;
                double m_r = std::max(0.05, 1.0 + kHalfAlpha2 * e_minus_v_ha);
                double mx = -kHalfAlpha2 * (U_x[i] - U_re[i]) / (r * HARTREE_EV);
                double mxx = -kHalfAlpha2 * (U_xx[i] - 2.0 * U_x[i] + U_re[i]) / (r * HARTREE_EV);
                double ratio = mx / m_r;
                double rel_corr = -0.5 * (mx + mxx) / m_r + 0.75 * ratio * ratio;
                M_re[base + i] = m_r;
                M_x_over_M[base + i] = ratio;
                DevC64 M_c(m_r, -kHalfAlpha2 * (V_im[i] / HARTREE_EV));
                DevC64 prod = M_c * V_minus_E * (r * r / HBAR2_2ME);
                G0_rad[base + i] = DevC64(prod.re + rel_corr, prod.im);
            } else {
                M_re[base + i] = 1.0;
                M_x_over_M[base + i] = 0.0;
                G0_rad[base + i] = V_minus_E * (r * r / HBAR2_2ME);
            }
        }
    }, 1);

    auto align16 = [](size_t x) -> size_t { return (x + 15) & ~size_t(15); };
    size_t sz_r_grids = r_grids_flat.size() * sizeof(double);
    size_t sz_dx      = static_cast<size_t>(n_types) * sizeof(double);
    size_t sz_r_mt    = static_cast<size_t>(n_types) * sizeof(double);
    size_t sz_core_u  = static_cast<size_t>(n_rad) * sizeof(double);
    size_t sz_G0      = G0_rad.size() * sizeof(DevC64);
    size_t sz_Mx_M    = M_x_over_M.size() * sizeof(double);
    size_t sz_M_re    = M_re.size() * sizeof(double);
    size_t sz_k_match = static_cast<size_t>(n_et) * sizeof(DevC64);
    size_t sz_et_type = static_cast<size_t>(n_et) * sizeof(int);

    size_t off_r_grids = 0;
    size_t off_dx      = align16(off_r_grids + sz_r_grids);
    size_t off_r_mt    = align16(off_dx + sz_dx);
    size_t off_core_u  = align16(off_r_mt + sz_r_mt);
    size_t off_G0      = align16(off_core_u + sz_core_u);
    size_t off_Mx_M    = align16(off_G0 + sz_G0);
    size_t off_M_re    = align16(off_Mx_M + sz_Mx_M);
    size_t off_k_match = align16(off_M_re + sz_M_re);
    size_t off_et_type = align16(off_k_match + sz_k_match);
    size_t h2d_bytes   = align16(off_et_type + sz_et_type);

    size_t sz_delta    = static_cast<size_t>(total_tasks) * sizeof(DevC64);
    size_t sz_dip      = static_cast<size_t>(n_energies) * sizeof(DevC64);
    size_t off_delta   = h2d_bytes;
    size_t off_dip_m   = align16(off_delta + sz_delta);
    size_t off_dip_p   = align16(off_dip_m + sz_dip);
    size_t d2h_end     = align16(off_dip_p + sz_dip);
    size_t d2h_bytes   = d2h_end - off_delta;

    size_t sz_bessel   = static_cast<size_t>(n_et) * n_l * sizeof(DevC64);
    size_t off_j       = d2h_end;
    size_t off_y       = align16(off_j + sz_bessel);
    size_t off_jp      = align16(off_y + sz_bessel);
    size_t off_yp      = align16(off_jp + sz_bessel);
    size_t total_bytes = align16(off_yp + sz_bessel);

    auto& pool = CudaWorkspacePool::instance();
    std::lock_guard<std::mutex> lock(pool.mtx);
    cudaStream_t stream = pool.get_stream();
    const bool use_pool = cuda_memory_pool_enabled();
    DeviceBuf<uint8_t> d_pot_tmp;
    std::vector<uint8_t> h_pot_tmp;
    uint8_t* d_base = nullptr;
    uint8_t* h_ptr = nullptr;
    if (use_pool) {
        d_base = pool.ensure_pot_bytes(total_bytes);
        pool.h_pot_stage.resize(std::max(h2d_bytes, d2h_bytes));
        h_ptr = pool.h_pot_stage.data();
    } else {
        d_pot_tmp.alloc(total_bytes);
        d_base = d_pot_tmp.ptr;
        h_pot_tmp.resize(std::max(h2d_bytes, d2h_bytes));
        h_ptr = h_pot_tmp.data();
    }

    std::memcpy(h_ptr + off_r_grids, r_grids_flat.data(), sz_r_grids);
    std::memcpy(h_ptr + off_dx,      dx_arr.data(),       sz_dx);
    std::memcpy(h_ptr + off_r_mt,    r_mt_arr.data(),     sz_r_mt);
    std::memcpy(h_ptr + off_core_u,  core_u.data(),       sz_core_u);
    std::memcpy(h_ptr + off_G0,      G0_rad.data(),       sz_G0);
    std::memcpy(h_ptr + off_Mx_M,    M_x_over_M.data(),   sz_Mx_M);
    std::memcpy(h_ptr + off_M_re,    M_re.data(),         sz_M_re);
    std::memcpy(h_ptr + off_k_match, k_match_arr.data(),  sz_k_match);
    std::memcpy(h_ptr + off_et_type, et_to_type.data(),   sz_et_type);

    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base, h_ptr, h2d_bytes, cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_base + off_dip_m, 0, sz_dip, stream));
    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_base + off_dip_p, 0, sz_dip, stream));

    int blk_et = (n_et < 64) ? 32 : 128;
    int grid_et = (n_et + blk_et - 1) / blk_et;
    k_compute_bessel_boundary<<<grid_et, blk_et, 0, stream>>>(
        n_et, l_max,
        reinterpret_cast<const DevC64*>(d_base + off_k_match),
        reinterpret_cast<const double*>(d_base + off_r_mt),
        reinterpret_cast<const int*>(d_base + off_et_type),
        reinterpret_cast<DevC64*>(d_base + off_j),
        reinterpret_cast<DevC64*>(d_base + off_y),
        reinterpret_cast<DevC64*>(d_base + off_jp),
        reinterpret_cast<DevC64*>(d_base + off_yp));
    KORRINGA_CUDA_CHECK_LAST();

    int blk_all = (total_tasks < 64) ? 32 : 128;
    int grid_all = (total_tasks + blk_all - 1) / blk_all;
    k_numerov_phase_shifts<<<grid_all, blk_all, 0, stream>>>(
        n_energies, n_types, l_max, n_rad, emitter_type, init_state.l_core,
        reinterpret_cast<const double*>(d_base + off_r_grids),
        reinterpret_cast<const double*>(d_base + off_dx),
        reinterpret_cast<const double*>(d_base + off_r_mt),
        reinterpret_cast<const DevC64*>(d_base + off_G0),
        reinterpret_cast<const double*>(d_base + off_Mx_M),
        reinterpret_cast<const double*>(d_base + off_M_re),
        reinterpret_cast<const DevC64*>(d_base + off_k_match),
        reinterpret_cast<const DevC64*>(d_base + off_j),
        reinterpret_cast<const DevC64*>(d_base + off_y),
        reinterpret_cast<const DevC64*>(d_base + off_jp),
        reinterpret_cast<const DevC64*>(d_base + off_yp),
        reinterpret_cast<const double*>(d_base + off_core_u),
        reinterpret_cast<DevC64*>(d_base + off_delta),
        reinterpret_cast<DevC64*>(d_base + off_dip_m),
        reinterpret_cast<DevC64*>(d_base + off_dip_p));
    KORRINGA_CUDA_CHECK_LAST();

    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_ptr, d_base + off_delta, d2h_bytes,
                                        cudaMemcpyDeviceToHost, stream));
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::memcpy(out.delta_l.data(), h_ptr, sz_delta);
    std::memcpy(out.radial_dipole_minus.data(), h_ptr + (off_dip_m - off_delta), sz_dip);
    std::memcpy(out.radial_dipole_plus.data(), h_ptr + (off_dip_p - off_delta), sz_dip);
    return true;
}

bool compute_tmatrix_gpu_impl(const PhaseShiftTable& phases,
                              const ClusterSpec& cluster,
                              double temperature_K,
                              bool thermal_enabled,
                              TMatrixTable& out) {
    validate_tmatrix_norm_mode(phases.norm_mode);
    if (!is_available_impl()) return false;
    const int n_energies = phases.n_energies();
    const int n_phase_types = phases.n_types;
    const int l_max = phases.l_max;
    const int n_l = l_max + 1;
    if (n_energies <= 0 || n_phase_types <= 0) return false;

    out.energies_ext_eV = phases.energies_ext_eV;
    out.temperature_K = temperature_K;
    out.l_max = l_max;
    out.v_mt0_eV = phases.v_mt0_eV;
    out.v0_eV = phases.v0_eV;
    out.v0_per_energy_eV = phases.v0_per_energy_eV;
    out.k_tilde = phases.k_tilde;
    out.imfp_A = phases.imfp_A;
    out.radial_dipole_minus = phases.radial_dipole_minus;
    out.radial_dipole_plus = phases.radial_dipole_plus;
    out.has_radial = phases.has_radial;
    out.t_basis = phases.t_basis;
    out.norm_mode = phases.norm_mode;
    out.tmatrix_symmetry = phases.tmatrix_symmetry;

    const int n_atoms = cluster.n_atoms();
    auto resolve_u2 = [&](int a, int ptype) -> double {
        if (!thermal_enabled) return 0.0;
        if (a >= 0 && a < n_atoms && cluster.atoms[a].u2_3d_A2 >= 0.0) {
            return cluster.atoms[a].u2_3d_A2;
        }
        int sid = (a >= 0 && a < n_atoms) ? cluster.atoms[a].species_id : ptype;
        if (sid >= 0 && sid < static_cast<int>(cluster.species.size())) {
            const auto& sp = cluster.species[sid];
            if (sp.u2_3d_A2 >= 0.0) return sp.u2_3d_A2;
            const ElementPhys& el = kElemPhys[std::clamp(sp.z_atomic, 1, 92) - 1];
            double mass = (sp.mass_amu > 0.0) ? sp.mass_amu : el.mass_amu;
            return compute_debye_u2_3d_local(mass, sp.debye_temp_K, temperature_K);
        }
        if (a >= 0 && a < n_atoms) {
            const ElementPhys& el = kElemPhys[std::clamp(cluster.atoms[a].z_atomic, 1, 92) - 1];
            return compute_debye_u2_3d_local(el.mass_amu, el.debye_temp_K, temperature_K);
        }
        return 0.0;
    };

    std::vector<int> type_to_phase;
    const bool has_pre_resolved =
        (out.n_types > 0) &&
        (static_cast<int>(out.u2_3d_A2.size()) == out.n_types) &&
        (n_atoms == 0 ? (out.n_types == n_phase_types)
                      : (static_cast<int>(out.atom_to_type.size()) == n_atoms));
    if (has_pre_resolved) {
        type_to_phase.assign(out.n_types, 0);
        if (n_atoms == 0) {
            for (int t = 0; t < out.n_types; ++t) type_to_phase[t] = t;
        } else {
            for (int a = 0; a < n_atoms; ++a) {
                int pt = (a < static_cast<int>(phases.atom_to_type.size()))
                             ? std::clamp(phases.atom_to_type[a], 0, n_phase_types - 1)
                             : std::clamp(cluster.atoms[a].species_id, 0, n_phase_types - 1);
                int t = std::clamp(out.atom_to_type[a], 0, out.n_types - 1);
                type_to_phase[t] = pt;
            }
        }
    } else {
        out.u2_3d_A2.clear();
        if (n_atoms == 0) {
            out.n_types = n_phase_types;
            out.u2_3d_A2.resize(n_phase_types);
            type_to_phase.resize(n_phase_types);
            for (int t = 0; t < n_phase_types; ++t) {
                type_to_phase[t] = t;
                out.u2_3d_A2[t] = resolve_u2(-1, t);
            }
        } else {
            out.atom_to_type.resize(n_atoms);
            for (int a = 0; a < n_atoms; ++a) {
                int pt = (a < static_cast<int>(phases.atom_to_type.size()))
                             ? std::clamp(phases.atom_to_type[a], 0, n_phase_types - 1)
                             : std::clamp(cluster.atoms[a].species_id, 0, n_phase_types - 1);
                double u2 = resolve_u2(a, pt);
                int matched = -1;
                for (int t = 0; t < static_cast<int>(type_to_phase.size()); ++t) {
                    if (type_to_phase[t] == pt && std::abs(out.u2_3d_A2[t] - u2) <= 1e-12) {
                        matched = t;
                        break;
                    }
                }
                if (matched < 0) {
                    matched = static_cast<int>(type_to_phase.size());
                    type_to_phase.push_back(pt);
                    out.u2_3d_A2.push_back(u2);
                }
                out.atom_to_type[a] = matched;
            }
            out.n_types = static_cast<int>(type_to_phase.size());
        }
    }

    const int n_out_types = out.n_types;
    const size_t n_bare_total = static_cast<size_t>(n_energies) * n_phase_types * n_l;
    const size_t n_out_total  = static_cast<size_t>(n_energies) * n_out_types * n_l;
    out.t_bare.resize(n_out_total);
    out.t_thermal.resize(n_out_total);

    std::vector<c64> t_bare_phase(n_bare_total);
    for (size_t i = 0; i < n_bare_total; ++i) {
        t_bare_phase[i] = delta_to_t(phases.delta_l[i]);
    }
    for (int ie = 0; ie < n_energies; ++ie) {
        for (int t = 0; t < n_out_types; ++t) {
            int pt = type_to_phase[t];
            const c64* src = t_bare_phase.data() + static_cast<size_t>(ie * n_phase_types + pt) * n_l;
            c64* dst = out.t_bare.data() + static_cast<size_t>(ie * n_out_types + t) * n_l;
            std::copy(src, src + n_l, dst);
        }
    }

    bool any_nonzero_u2 = false;
    if (thermal_enabled) {
        for (double u2 : out.u2_3d_A2) {
            if (u2 > 0.0) { any_nonzero_u2 = true; break; }
        }
    }
    if (!thermal_enabled || !any_nonzero_u2) {
        out.t_thermal = out.t_bare;
        return true;
    }

    const int lp_max = 2 * l_max;
    const int n_et = n_energies * n_out_types;
    std::vector<double> alpha_arr(n_et);
    for (int ie = 0; ie < n_energies; ++ie) {
        double kr = phases.k_tilde[ie].real();
        double kr2 = kr * kr;
        for (int t = 0; t < n_out_types; ++t) {
            alpha_arr[ie * n_out_types + t] = (1.0 / 3.0) * kr2 * out.u2_3d_A2[t];
        }
    }

    auto align16 = [](size_t x) -> size_t { return (x + 15) & ~size_t(15); };
    size_t sz_alpha   = static_cast<size_t>(n_et) * sizeof(double);
    size_t sz_t2p     = static_cast<size_t>(n_out_types) * sizeof(int);
    size_t sz_tbare   = n_bare_total * sizeof(DevC64);
    size_t sz_gscaled = static_cast<size_t>(n_et) * (lp_max + 1) * sizeof(double);
    size_t sz_tout    = n_out_total * sizeof(DevC64);

    size_t off_alpha   = 0;
    size_t off_t2p     = align16(off_alpha + sz_alpha);
    size_t off_tbare   = align16(off_t2p + sz_t2p);
    size_t h2d_bytes   = align16(off_tbare + sz_tbare);
    size_t off_gscaled = h2d_bytes;
    size_t off_tout    = align16(off_gscaled + sz_gscaled);
    size_t total_bytes = align16(off_tout + sz_tout);

    auto& pool = CudaWorkspacePool::instance();
    std::lock_guard<std::mutex> lock(pool.mtx);
    cudaStream_t stream = pool.get_stream();
    const bool use_pool = cuda_memory_pool_enabled();
    DeviceBuf<double> d_w3j_tmp;
    DeviceBuf<uint8_t> d_pot_tmp;
    std::vector<uint8_t> h_pot_tmp;
    const double* d_w3j_sq_ptr = nullptr;
    uint8_t* d_base = nullptr;
    uint8_t* h_ptr = nullptr;
    if (use_pool) {
        d_w3j_sq_ptr = pool.get_w3j_device(l_max);
        d_base = pool.ensure_pot_bytes(total_bytes);
        pool.h_pot_stage.resize(h2d_bytes);
        h_ptr = pool.h_pot_stage.data();
    } else {
        const auto& host_tab = pool.get_w3j_host(l_max);
        if (!host_tab.empty()) {
            d_w3j_tmp.upload_async(host_tab.data(), host_tab.size(), stream);
            d_w3j_sq_ptr = d_w3j_tmp.ptr;
        }
        d_pot_tmp.alloc(total_bytes);
        d_base = d_pot_tmp.ptr;
        h_pot_tmp.resize(h2d_bytes);
        h_ptr = h_pot_tmp.data();
    }

    std::memcpy(h_ptr + off_alpha, alpha_arr.data(),     sz_alpha);
    std::memcpy(h_ptr + off_t2p,   type_to_phase.data(), sz_t2p);
    std::memcpy(h_ptr + off_tbare, t_bare_phase.data(),  sz_tbare);

    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base, h_ptr, h2d_bytes, cudaMemcpyHostToDevice, stream));

    int blk_et = (n_et < 64) ? 32 : 128;
    int grid_et = (n_et + blk_et - 1) / blk_et;
    k_mod_bessel_for_tmat<<<grid_et, blk_et, 0, stream>>>(
        n_et, lp_max,
        reinterpret_cast<const double*>(d_base + off_alpha),
        reinterpret_cast<double*>(d_base + off_gscaled));
    KORRINGA_CUDA_CHECK_LAST();

    int blk_all = (static_cast<int>(n_out_total) < 64) ? 32 : 128;
    int grid_all = (static_cast<int>(n_out_total) + blk_all - 1) / blk_all;
    k_thermal_tmatrix<<<grid_all, blk_all, 0, stream>>>(
        n_energies, n_out_types, n_phase_types, l_max, lp_max,
        reinterpret_cast<const int*>(d_base + off_t2p),
        reinterpret_cast<const DevC64*>(d_base + off_tbare),
        reinterpret_cast<const double*>(d_base + off_gscaled),
        d_w3j_sq_ptr,
        reinterpret_cast<DevC64*>(d_base + off_tout));
    KORRINGA_CUDA_CHECK_LAST();

    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(out.t_thermal.data(), d_base + off_tout, sz_tout,
                                        cudaMemcpyDeviceToHost, stream));
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

// ============================================================================
// 2. GPU Variable-Block RTR & Shell-GEMM Propagator Context and Kernels
// ============================================================================
struct ShellGpuEntry {
    int max_la = 0;
    int max_lb = 0;
    int n_ch_a = 0;
    int n_ch_b = 0;
    int m_s = 0;
    float taper_weight = 1.0f;
    DeviceBuf<DevC64> d_G_f64;
    DeviceBuf<DevC32> d_G_f32;
    DeviceBuf<int> d_tgt_atoms;
    DeviceBuf<int> d_src_atoms;
};

struct RtrGpuContext {
    std::mutex mtx;
    int expected_device_id = -1;
    c64 cached_k_tilde = {0.0, 0.0};
    int cached_n_atoms = -1;
    int cached_n_dim = -1;
    int cached_n_edges = -1;
    int cached_nn_edges = -1;
    int cached_max_lmax = -1;
    int cached_n_unique_r = -1;
    int cached_n_unique_theta = -1;
    size_t cached_n_shells = 0;
    uint64_t cached_gax_sig = 0;
    bool is_uniform = true;

    std::vector<int> atom_off;
    std::vector<int> atom_lmax;
    std::vector<int> mv_order_h;
    std::vector<int> inv_mv_order_h;

    // Topology CSR & Reverse CSR
    DeviceBuf<int> d_atom_off;
    DeviceBuf<int> d_atom_lmax;
    DeviceBuf<int> d_row_ptr;
    DeviceBuf<int> d_col_idx;
    DeviceBuf<int> d_r_idx;
    DeviceBuf<int> d_theta_idx;
    DeviceBuf<float> d_phi_f32;
    DeviceBuf<double> d_phi_f64;
    DeviceBuf<int> d_edge_l_eff;
    DeviceBuf<float> d_taper_weights;

    DeviceBuf<int> d_mv_edge_order;
    DeviceBuf<int> d_rev_col_ptr;
    DeviceBuf<int> d_rev_target_a;
    DeviceBuf<int> d_rev_edge_idx;

    DeviceBuf<int> d_nn_row_ptr;
    DeviceBuf<int> d_nn_edge_idx;
    DeviceBuf<int> d_nn_t_row_ptr;
    DeviceBuf<int> d_nn_t_col_idx;
    DeviceBuf<int> d_nn_t_edge_idx;

    DeviceBuf<float> d_tables_f32;
    DeviceBuf<double> d_tables_f64;
    DeviceBuf<DevC32> d_gax_f32;
    DeviceBuf<DevC64> d_gax_f64;

    bool has_shell_gemm_f32 = false;
    bool has_shell_gemm_f64 = false;
    bool has_grouped_f32 = false;
    bool has_grouped_f64 = false;
    bool has_rev = false;
    bool has_nn = false;
    bool has_f64 = false;
    bool shell_attempted_f32 = false;
    bool shell_attempted_f64 = false;
    bool grouped_attempted_f32 = false;
    bool grouped_attempted_f64 = false;
    std::vector<ShellGpuEntry> shells;
    DeviceBuf<int> d_leftover_edges;
    DeviceBuf<int> d_leftover_src;
    DeviceBuf<int> d_leftover_tgt;

    // Reciprocal displacement-block GPU table ({+d, -d} deduplicated with ~index parity flip)
    int grouped_width = 0;
    int grouped_n_blocks = 0;
    int grouped_n_shells_full = 0;
    size_t grouped_full_bytes_f32 = 0;
    size_t grouped_recip_bytes_f32 = 0;
    size_t grouped_full_bytes_f64 = 0;
    size_t grouped_recip_bytes_f64 = 0;
    DeviceBuf<int> d_disp_map;              // [n_atoms * n_atoms]: INT_MIN=self/absent, >=0=+d, <0=~b (-d)
    DeviceBuf<uint8_t> d_odd_parity;        // [width]: (l & 1) per channel L
    DeviceBuf<DevC32> d_recip_blocks_f32;   // [grouped_n_blocks * width * width]
    DeviceBuf<DevC64> d_recip_blocks_f64;   // [grouped_n_blocks * width * width]

    static uint64_t gax_signature(const RTRPlan& plan) noexcept {
        uint64_t h = static_cast<uint64_t>(plan.gax_tables_f64.size()) * 1315423911ULL;
        if (!plan.gax_tables_f64.empty()) {
            const auto& v0 = plan.gax_tables_f64.front();
            const auto& v1 = plan.gax_tables_f64.back();
            uint64_t b0 = 0, b1 = 0;
            double r0 = v0.real(), r1 = v1.real();
            std::memcpy(&b0, &r0, sizeof(double));
            std::memcpy(&b1, &r1, sizeof(double));
            h ^= b0 + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= b1 + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }

    void sync_with_plan(const RTRPlan& plan) {
        std::lock_guard<std::mutex> lk(mtx);
        int cur_dev = -1;
        KORRINGA_CUDA_CHECK(cudaGetDevice(&cur_dev));
        if (expected_device_id < 0) {
            expected_device_id = cur_dev;
        } else if (cur_dev != expected_device_id) {
            throw std::runtime_error(
                "CUDA device_id mismatch in RtrGpuContext: expected " +
                std::to_string(expected_device_id) + ", got " + std::to_string(cur_dev));
        }
        uint64_t sig = gax_signature(plan);
        bool topo_same = (cached_n_atoms == plan.n_atoms &&
                          cached_n_dim == plan.n_dim &&
                          cached_n_edges == plan.n_edges &&
                          cached_nn_edges == plan.n_nn_edges &&
                          cached_max_lmax == plan.max_lmax &&
                          cached_n_unique_r == plan.n_unique_r &&
                          cached_n_unique_theta == plan.n_unique_theta);
        bool energy_same = (topo_same &&
                            cached_k_tilde == plan.k_tilde &&
                            cached_gax_sig == sig &&
                            cached_n_shells == plan.bond_shells.size());
        if (energy_same) return;

        if (!topo_same) {
            if (static_cast<int>(plan.atom_offset.size()) == plan.n_atoms + 1 &&
                static_cast<int>(plan.atom_lmax.size()) == plan.n_atoms) {
                atom_off = plan.atom_offset;
                atom_lmax = plan.atom_lmax;
            } else {
                atom_lmax.assign(plan.n_atoms, plan.max_lmax);
                atom_off.assign(plan.n_atoms + 1, 0);
                for (int a = 0; a < plan.n_atoms; ++a) {
                    atom_off[a + 1] = atom_off[a] + n_channels(atom_lmax[a]);
                }
            }
            is_uniform = true;
            for (int a = 0; a < plan.n_atoms; ++a) {
                if (atom_lmax[a] != plan.max_lmax) { is_uniform = false; break; }
            }

            d_atom_off.upload(atom_off.data(), atom_off.size());
            d_atom_lmax.upload(atom_lmax.data(), atom_lmax.size());
            d_row_ptr.upload(plan.row_ptr.data(), plan.row_ptr.size());

            // Pre-sort per-row edges by (theta_idx, r_idx) on host so forward CSR needs no
            // separate d_mv_edge_order indirection (~445 MiB saved at N=10.5k edges).
            mv_order_h.resize(plan.n_edges);
            inv_mv_order_h.resize(plan.n_edges);
            parallel_for(0, plan.n_atoms, [&](int a) {
                int s = plan.row_ptr[a], e = plan.row_ptr[a + 1];
                for (int k = s; k < e; ++k) mv_order_h[k] = k;
                std::sort(mv_order_h.begin() + s, mv_order_h.begin() + e, [&](int e1, int e2) {
                    if (plan.theta_idx[e1] != plan.theta_idx[e2]) {
                        return plan.theta_idx[e1] < plan.theta_idx[e2];
                    }
                    return plan.r_idx[e1] < plan.r_idx[e2];
                });
                for (int k = s; k < e; ++k) inv_mv_order_h[mv_order_h[k]] = k;
            }, 4);

            std::vector<int> tmp_i(plan.n_edges);
            auto upload_reordered_int = [&](DeviceBuf<int>& dst, const std::vector<int>& src) {
                parallel_for(0, plan.n_atoms, [&](int a) {
                    int s = plan.row_ptr[a], e = plan.row_ptr[a + 1];
                    for (int k = s; k < e; ++k) tmp_i[k] = src[mv_order_h[k]];
                }, 4);
                dst.upload(tmp_i.data(), tmp_i.size());
            };
            upload_reordered_int(d_col_idx, plan.col_idx);
            upload_reordered_int(d_r_idx, plan.r_idx);
            upload_reordered_int(d_theta_idx, plan.theta_idx);
            {
                std::vector<float> tmp_f(plan.n_edges);
                parallel_for(0, plan.n_atoms, [&](int a) {
                    int s = plan.row_ptr[a], e = plan.row_ptr[a + 1];
                    for (int k = s; k < e; ++k) tmp_f[k] = plan.phi_f32[mv_order_h[k]];
                }, 4);
                d_phi_f32.upload(tmp_f.data(), tmp_f.size());
            }
            d_phi_f64.free();
            d_mv_edge_order.free();

            d_rev_col_ptr.free();
            d_rev_target_a.free();
            d_rev_edge_idx.free();
            d_nn_row_ptr.free();
            d_nn_edge_idx.free();
            d_nn_t_row_ptr.free();
            d_nn_t_col_idx.free();
            d_nn_t_edge_idx.free();
            has_rev = false;
            has_nn = false;

            d_tables_f32.upload(plan.d_tables_f32.data(), plan.d_tables_f32.size());
            d_tables_f64.free();
        }

        // Elide uniform edge_l_eff (all == max_lmax) and taper_weights (all == 1.0f) (~890 MiB saved at 10.5k)
        bool all_lmax = (static_cast<int>(plan.edge_l_eff.size()) != plan.n_edges);
        if (!all_lmax) {
            all_lmax = true;
            for (int v : plan.edge_l_eff) {
                if (v != plan.max_lmax) { all_lmax = false; break; }
            }
        }
        if (all_lmax) {
            d_edge_l_eff.free();
        } else {
            std::vector<int> tmp_l(plan.n_edges);
            parallel_for(0, plan.n_atoms, [&](int a) {
                int s = plan.row_ptr[a], e = plan.row_ptr[a + 1];
                for (int k = s; k < e; ++k) tmp_l[k] = plan.edge_l_eff[mv_order_h[k]];
            }, 4);
            d_edge_l_eff.upload(tmp_l.data(), tmp_l.size());
        }

        bool all_taper_one = (static_cast<int>(plan.taper_weights.size()) != plan.n_edges);
        if (!all_taper_one) {
            all_taper_one = true;
            for (float w : plan.taper_weights) {
                if (w != 1.0f) { all_taper_one = false; break; }
            }
        }
        if (all_taper_one) {
            d_taper_weights.free();
        } else {
            std::vector<float> tmp_w(plan.n_edges);
            parallel_for(0, plan.n_atoms, [&](int a) {
                int s = plan.row_ptr[a], e = plan.row_ptr[a + 1];
                for (int k = s; k < e; ++k) tmp_w[k] = plan.taper_weights[mv_order_h[k]];
            }, 4);
            d_taper_weights.upload(tmp_w.data(), tmp_w.size());
        }
        d_gax_f32.upload(reinterpret_cast<const DevC32*>(plan.gax_tables_f32.data()),
                         plan.gax_tables_f32.size());
        d_gax_f64.free();
        d_tables_f64.free();
        d_phi_f64.free();
        has_f64 = false;

        shells.clear();
        has_shell_gemm_f32 = false;
        has_shell_gemm_f64 = false;
        shell_attempted_f32 = false;
        shell_attempted_f64 = false;
        has_grouped_f32 = false;
        has_grouped_f64 = false;
        grouped_attempted_f32 = false;
        grouped_attempted_f64 = false;
        grouped_width = 0;
        grouped_n_blocks = 0;
        grouped_n_shells_full = 0;
        grouped_full_bytes_f32 = 0;
        grouped_recip_bytes_f32 = 0;
        grouped_full_bytes_f64 = 0;
        grouped_recip_bytes_f64 = 0;
        d_disp_map.free();
        d_odd_parity.free();
        d_recip_blocks_f32.free();
        d_recip_blocks_f64.free();
        d_leftover_edges.free();
        d_leftover_src.free();
        d_leftover_tgt.free();

        cached_k_tilde = plan.k_tilde;
        cached_n_atoms = plan.n_atoms;
        cached_n_dim = plan.n_dim;
        cached_n_edges = plan.n_edges;
        cached_nn_edges = plan.n_nn_edges;
        cached_max_lmax = plan.max_lmax;
        cached_n_unique_r = plan.n_unique_r;
        cached_n_unique_theta = plan.n_unique_theta;
        cached_n_shells = plan.bond_shells.size();
        cached_gax_sig = sig;
    }

    void ensure_f64(const RTRPlan& plan) {
        std::lock_guard<std::mutex> lk(mtx);
        if (has_f64) return;
        d_tables_f64.upload(plan.d_tables_f64.data(), plan.d_tables_f64.size());
        d_gax_f64.upload(reinterpret_cast<const DevC64*>(plan.gax_tables_f64.data()),
                         plan.gax_tables_f64.size());
        size_t free_b = 0, total_b = 0;
        bool has_headroom = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) &&
                            (free_b >= 1400ULL * 1024 * 1024);
        // Skip 8-byte d_phi_f64 above 15M edges (or tight VRAM), falling back to d_phi_f32 (~890 MiB saved at 10.5k)
        if (plan.n_edges < 15000000 && has_headroom &&
            static_cast<int>(plan.phi_f64.size()) == plan.n_edges) {
            std::vector<double> tmp_phi64(plan.n_edges);
            parallel_for(0, plan.n_atoms, [&](int a) {
                int s = plan.row_ptr[a], e = plan.row_ptr[a + 1];
                for (int k = s; k < e; ++k) tmp_phi64[k] = plan.phi_f64[mv_order_h[k]];
            }, 4);
            d_phi_f64.upload(tmp_phi64.data(), tmp_phi64.size());
        } else {
            d_phi_f64.free();
        }
        has_f64 = true;
    }

    void release_f64() {
        std::lock_guard<std::mutex> lk(mtx);
        d_recip_blocks_f64.free();
        has_grouped_f64 = false;
        grouped_attempted_f64 = false;
        if (!has_f64) return;
        d_phi_f64.free();
        d_tables_f64.free();
        d_gax_f64.free();
        has_f64 = false;
    }

    void ensure_rev(const RTRPlan& plan) {
        std::lock_guard<std::mutex> lk(mtx);
        if (has_rev) return;
        std::vector<int> r_ptr, r_tgt, r_eidx;
        if (static_cast<int>(plan.rev_col_ptr.size()) == plan.n_atoms + 1 &&
            static_cast<int>(plan.rev_target_a.size()) == plan.n_edges &&
            static_cast<int>(plan.rev_edge_idx.size()) == plan.n_edges) {
            r_ptr = plan.rev_col_ptr;
            r_tgt = plan.rev_target_a;
            r_eidx = plan.rev_edge_idx;
        } else {
            r_ptr.assign(plan.n_atoms + 1, 0);
            for (int e = 0; e < plan.n_edges; ++e) r_ptr[plan.col_idx[e] + 1]++;
            for (int b = 0; b < plan.n_atoms; ++b) r_ptr[b + 1] += r_ptr[b];
            r_tgt.resize(plan.n_edges);
            r_eidx.resize(plan.n_edges);
            std::vector<int> cursor = r_ptr;
            for (int a = 0; a < plan.n_atoms; ++a) {
                for (int e = plan.row_ptr[a]; e < plan.row_ptr[a + 1]; ++e) {
                    int b = plan.col_idx[e];
                    int pos = cursor[b]++;
                    r_tgt[pos] = a;
                    r_eidx[pos] = e;
                }
            }
        }
        parallel_for(0, plan.n_atoms, [&](int b) {
            int s = r_ptr[b], e = r_ptr[b + 1];
            int len = e - s;
            if (len <= 1) return;
            std::vector<int> ord(len);
            for (int i = 0; i < len; ++i) ord[i] = i;
            std::sort(ord.begin(), ord.end(), [&](int i1, int i2) {
                int e1 = r_eidx[s + i1], e2 = r_eidx[s + i2];
                if (plan.theta_idx[e1] != plan.theta_idx[e2]) {
                    return plan.theta_idx[e1] < plan.theta_idx[e2];
                }
                return plan.r_idx[e1] < plan.r_idx[e2];
            });
            std::vector<int> t_tmp(len), e_tmp(len);
            for (int i = 0; i < len; ++i) {
                t_tmp[i] = r_tgt[s + ord[i]];
                e_tmp[i] = r_eidx[s + ord[i]];
            }
            std::copy_n(t_tmp.data(), len, r_tgt.data() + s);
            for (int i = 0; i < len; ++i) r_eidx[s + i] = inv_mv_order_h[e_tmp[i]];
        }, 4);
        // Handle length<=1 rows whose r_eidx was not remapped inside the early-return sort above
        parallel_for(0, plan.n_atoms, [&](int b) {
            int s = r_ptr[b], e = r_ptr[b + 1];
            if (e - s == 1) r_eidx[s] = inv_mv_order_h[r_eidx[s]];
        }, 4);
        d_rev_col_ptr.upload(r_ptr.data(), r_ptr.size());
        d_rev_target_a.upload(r_tgt.data(), r_tgt.size());
        d_rev_edge_idx.upload(r_eidx.data(), r_eidx.size());
        has_rev = true;
    }

    void ensure_nn(const RTRPlan& plan) {
        std::lock_guard<std::mutex> lk(mtx);
        if (has_nn) return;
        if (static_cast<int>(plan.nn_row_ptr.size()) == plan.n_atoms + 1 &&
            static_cast<int>(plan.nn_edge_idx.size()) == plan.n_nn_edges &&
            plan.n_nn_edges > 0) {
            std::vector<int> nn_edge_sorted = plan.nn_edge_idx;
            parallel_for(0, plan.n_atoms, [&](int a) {
                int s = plan.nn_row_ptr[a], e = plan.nn_row_ptr[a + 1];
                std::sort(nn_edge_sorted.begin() + s, nn_edge_sorted.begin() + e, [&](int e1, int e2) {
                    if (plan.theta_idx[e1] != plan.theta_idx[e2]) {
                        return plan.theta_idx[e1] < plan.theta_idx[e2];
                    }
                    return plan.r_idx[e1] < plan.r_idx[e2];
                });
            }, 4);
            std::vector<int> nn_t_ptr(plan.n_atoms + 1, 0);
            for (int p = 0; p < plan.n_nn_edges; ++p) {
                nn_t_ptr[plan.col_idx[nn_edge_sorted[p]] + 1]++;
            }
            for (int b = 0; b < plan.n_atoms; ++b) nn_t_ptr[b + 1] += nn_t_ptr[b];
            std::vector<int> nn_t_col(plan.n_nn_edges), nn_t_e(plan.n_nn_edges);
            std::vector<int> nn_cur = nn_t_ptr;
            for (int a = 0; a < plan.n_atoms; ++a) {
                for (int p = plan.nn_row_ptr[a]; p < plan.nn_row_ptr[a + 1]; ++p) {
                    int e = nn_edge_sorted[p];
                    int b = plan.col_idx[e];
                    int pos = nn_cur[b]++;
                    nn_t_col[pos] = a;
                    nn_t_e[pos] = e;
                }
            }
            parallel_for(0, plan.n_atoms, [&](int b) {
                int s = nn_t_ptr[b], e = nn_t_ptr[b + 1];
                int len = e - s;
                if (len <= 1) return;
                std::vector<int> ord(len);
                for (int i = 0; i < len; ++i) ord[i] = i;
                std::sort(ord.begin(), ord.end(), [&](int i1, int i2) {
                    int e1 = nn_t_e[s + i1], e2 = nn_t_e[s + i2];
                    if (plan.theta_idx[e1] != plan.theta_idx[e2]) {
                        return plan.theta_idx[e1] < plan.theta_idx[e2];
                    }
                    return plan.r_idx[e1] < plan.r_idx[e2];
                });
                std::vector<int> c_tmp(len), e_tmp(len);
                for (int i = 0; i < len; ++i) {
                    c_tmp[i] = nn_t_col[s + ord[i]];
                    e_tmp[i] = nn_t_e[s + ord[i]];
                }
                std::copy_n(c_tmp.data(), len, nn_t_col.data() + s);
                std::copy_n(e_tmp.data(), len, nn_t_e.data() + s);
            }, 4);
            // Remap NN forward and transpose edge IDs to pre-sorted GPU edge order
            for (int p = 0; p < plan.n_nn_edges; ++p) {
                nn_edge_sorted[p] = inv_mv_order_h[nn_edge_sorted[p]];
                nn_t_e[p] = inv_mv_order_h[nn_t_e[p]];
            }
            d_nn_row_ptr.upload(plan.nn_row_ptr.data(), plan.nn_row_ptr.size());
            d_nn_edge_idx.upload(nn_edge_sorted.data(), nn_edge_sorted.size());
            d_nn_t_row_ptr.upload(nn_t_ptr.data(), nn_t_ptr.size());
            d_nn_t_col_idx.upload(nn_t_col.data(), nn_t_col.size());
            d_nn_t_edge_idx.upload(nn_t_e.data(), nn_t_e.size());
        } else {
            std::vector<int> zero_ptr(plan.n_atoms + 1, 0);
            d_nn_row_ptr.upload(zero_ptr.data(), zero_ptr.size());
            d_nn_edge_idx.free();
            d_nn_t_row_ptr.upload(zero_ptr.data(), zero_ptr.size());
            d_nn_t_col_idx.free();
            d_nn_t_edge_idx.free();
        }
        has_nn = true;
    }

    void ensure_leftover_edges_locked(const RTRPlan& plan) {
        if (plan.leftover_edges.empty() || d_leftover_edges.count > 0) return;
        std::vector<int> edge_tgt(plan.n_edges, 0);
        for (int a = 0; a < plan.n_atoms; ++a) {
            for (int e = plan.row_ptr[a]; e < plan.row_ptr[a + 1]; ++e) edge_tgt[e] = a;
        }
        std::vector<int> l_edges(plan.leftover_edges.size()),
                         l_src(plan.leftover_edges.size()),
                         l_tgt(plan.leftover_edges.size());
        for (size_t i = 0; i < plan.leftover_edges.size(); ++i) {
            int e = plan.leftover_edges[i];
            l_edges[i] = inv_mv_order_h[e];
            l_src[i] = plan.col_idx[e];
            l_tgt[i] = edge_tgt[e];
        }
        d_leftover_edges.upload(l_edges.data(), l_edges.size());
        d_leftover_src.upload(l_src.data(), l_src.size());
        d_leftover_tgt.upload(l_tgt.data(), l_tgt.size());
    }

    template <typename TScalar>
    bool ensure_grouped_recip(const RTRPlan& plan) {
        std::lock_guard<std::mutex> lk(mtx);
        constexpr bool want_f32 = std::is_same_v<TScalar, float>;
        if constexpr (want_f32) {
            if (grouped_attempted_f32) return has_grouped_f32;
            grouped_attempted_f32 = true;
        } else {
            if (grouped_attempted_f64) return has_grouped_f64;
            grouped_attempted_f64 = true;
        }
        if (!is_uniform || plan.bond_shells.empty() || plan.max_lmax > 16 || plan.n_atoms <= 0) {
            return false;
        }
        const int width = plan.max_n_ch;
        if (width <= 0) return false;
        const size_t blk_elems = static_cast<size_t>(width) * width;
        const int n_shells = static_cast<int>(plan.bond_shells.size());

        size_t total_shell_edges = 0;
        for (const auto& bs : plan.bond_shells) {
            total_shell_edges += bs.target_atoms.size();
            if (bs.taper_weight != 1.0f || bs.max_la != plan.max_lmax || bs.max_lb != plan.max_lmax) {
                return false;
            }
            const auto& own = (bs.is_neg_partner && bs.pair_shell_idx >= 0)
                                  ? plan.bond_shells[bs.pair_shell_idx]
                                  : bs;
            if constexpr (want_f32) {
                if (own.G_block_f32.size() != blk_elems) return false;
            } else {
                if (own.G_block_f64.size() != blk_elems) return false;
            }
        }
        if (total_shell_edges + plan.leftover_edges.size() != static_cast<size_t>(plan.n_edges)) {
            return false;
        }

        // Deduplicate opposite displacement pairs {+d, -d} using exact parity G^0(-d)_{L,L'} = (-1)^{l+l'} G^0(+d)_{L,L'}
        const bool use_lat = (plan.lattice_spacing_A > 0.0) &&
                             (static_cast<int>(plan.lattice_coords.size()) == plan.n_atoms * 3);
        struct CanonShell {
            int shell_idx = 0;
            int l_eff = 0;
            bool is_neg = false;
            double cx = 0.0;
            double cy = 0.0;
            double cz = 0.0;
            double r_val = 0.0;
            double ct_val = 0.0;
            long long ix = 0;
            long long iy = 0;
            long long iz = 0;
        };
        std::vector<CanonShell> cshells(n_shells);
        constexpr double kSignEps = 1e-11;
        for (int s = 0; s < n_shells; ++s) {
            const auto& bs = plan.bond_shells[s];
            CanonShell cs;
            cs.shell_idx = s;
            cs.l_eff = bs.l_eff;
            cs.is_neg = (bs.dx < -kSignEps) ||
                        (std::abs(bs.dx) <= kSignEps && bs.dy < -kSignEps) ||
                        (std::abs(bs.dx) <= kSignEps && std::abs(bs.dy) <= kSignEps && bs.dz < -kSignEps);
            double sgn = cs.is_neg ? -1.0 : 1.0;
            cs.cx = sgn * bs.dx;
            cs.cy = sgn * bs.dy;
            cs.cz = sgn * bs.dz;
            cs.r_val = (bs.r_id >= 0 && bs.r_id < static_cast<int>(plan.unique_r.size()))
                           ? plan.unique_r[bs.r_id]
                           : bs.r_ab;
            cs.ct_val = (bs.theta_id >= 0 && bs.theta_id < static_cast<int>(plan.unique_cos_theta.size()))
                            ? plan.unique_cos_theta[bs.theta_id]
                            : bs.cos_theta;
            if (use_lat && !bs.target_atoms.empty()) {
                int a0 = bs.target_atoms[0];
                int b0 = bs.source_atoms[0];
                cs.ix = plan.lattice_coords[static_cast<size_t>(a0) * 3 + 0] -
                        plan.lattice_coords[static_cast<size_t>(b0) * 3 + 0];
                cs.iy = plan.lattice_coords[static_cast<size_t>(a0) * 3 + 1] -
                        plan.lattice_coords[static_cast<size_t>(b0) * 3 + 1];
                cs.iz = plan.lattice_coords[static_cast<size_t>(a0) * 3 + 2] -
                        plan.lattice_coords[static_cast<size_t>(b0) * 3 + 2];
            }
            cshells[s] = cs;
        }
        std::sort(cshells.begin(), cshells.end(), [](const CanonShell& a, const CanonShell& b) {
            if (a.l_eff != b.l_eff) return a.l_eff < b.l_eff;
            if (a.cx != b.cx) return a.cx < b.cx;
            if (a.cy != b.cy) return a.cy < b.cy;
            return a.cz < b.cz;
        });

        std::vector<int> shell_to_encoded(n_shells, 0);
        std::vector<int> rep_shells;
        rep_shells.reserve(n_shells);
        std::vector<uint8_t> paired(n_shells, 0);
        constexpr double kMatchTol = 1e-10;
        constexpr double kGeomTol = 1e-11;

        for (int i = 0; i < n_shells; ++i) {
            if (paired[i]) continue;
            const auto& ci = cshells[i];
            int match_j = -1;
            for (int j = i + 1; j < n_shells; ++j) {
                if (paired[j]) continue;
                const auto& cj = cshells[j];
                if (cj.l_eff != ci.l_eff || (cj.cx - ci.cx) > kMatchTol) break;
                if (cj.is_neg == ci.is_neg) continue;
                if (std::abs(cj.cy - ci.cy) <= kMatchTol &&
                    std::abs(cj.cz - ci.cz) <= kMatchTol &&
                    std::abs(cj.r_val - ci.r_val) <= kGeomTol &&
                    std::abs(cj.ct_val + ci.ct_val) <= kGeomTol &&
                    (!use_lat || (cj.ix == -ci.ix && cj.iy == -ci.iy && cj.iz == -ci.iz))) {
                    match_j = j;
                    break;
                }
            }
            int blk_idx = static_cast<int>(rep_shells.size());
            if (match_j >= 0) {
                paired[i] = 1;
                paired[match_j] = 1;
                int pos_s = ci.is_neg ? cshells[match_j].shell_idx : ci.shell_idx;
                int neg_s = ci.is_neg ? ci.shell_idx : cshells[match_j].shell_idx;
                rep_shells.push_back(pos_s);
                shell_to_encoded[pos_s] = blk_idx;
                shell_to_encoded[neg_s] = ~blk_idx;
            } else {
                paired[i] = 1;
                rep_shells.push_back(ci.shell_idx);
                shell_to_encoded[ci.shell_idx] = blk_idx;
            }
        }

        const int n_recip = static_cast<int>(rep_shells.size());
        const size_t disp_bytes =
            (d_disp_map.count == 0) ? (static_cast<size_t>(plan.n_atoms) * plan.n_atoms * sizeof(int)) : 0ULL;
        const size_t elem_bytes = want_f32 ? sizeof(DevC32) : sizeof(DevC64);
        const size_t blocks_bytes = static_cast<size_t>(n_recip) * blk_elems * elem_bytes;
        const size_t req_bytes = disp_bytes + blocks_bytes;

        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (req_bytes > 256ULL * 1024 * 1024 || req_bytes > free_b / 4) {
                return false;
            }
        }

        if (d_disp_map.count == 0) {
            std::vector<int> h_disp(static_cast<size_t>(plan.n_atoms) * plan.n_atoms, INT_MIN);
            for (int s = 0; s < n_shells; ++s) {
                const auto& bs = plan.bond_shells[s];
                int enc = shell_to_encoded[s];
                for (size_t k = 0; k < bs.target_atoms.size(); ++k) {
                    int a = bs.target_atoms[k];
                    int b = bs.source_atoms[k];
                    h_disp[static_cast<size_t>(a) * plan.n_atoms + b] = enc;
                }
            }
            d_disp_map.upload(h_disp.data(), h_disp.size());
        }
        if (d_odd_parity.count == 0) {
            std::vector<uint8_t> h_odd(width, 0);
            for (int L = 0; L < width; ++L) {
                int l = 0, m = 0;
                L_to_lm(L, l, m);
                h_odd[L] = static_cast<uint8_t>(l & 1);
            }
            d_odd_parity.upload(h_odd.data(), h_odd.size());
        }
        ensure_leftover_edges_locked(plan);

        grouped_width = width;
        grouped_n_blocks = n_recip;
        grouped_n_shells_full = n_shells;

        if constexpr (want_f32) {
            std::vector<DevC32> h_blocks(static_cast<size_t>(n_recip) * blk_elems);
            for (int b = 0; b < n_recip; ++b) {
                const auto& bs = plan.bond_shells[rep_shells[b]];
                if (bs.is_neg_partner && bs.pair_shell_idx >= 0) {
                    // Reconstruct G(+d) from owner G(-d) via exact parity (-1)^{l+l'}
                    const auto& own = plan.bond_shells[bs.pair_shell_idx];
                    DevC32* dst = h_blocks.data() + static_cast<size_t>(b) * blk_elems;
                    for (int L = 0; L < width; ++L) {
                        int l1 = 0, m1 = 0;
                        L_to_lm(L, l1, m1);
                        for (int Lp = 0; Lp < width; ++Lp) {
                            int l2 = 0, m2 = 0;
                            L_to_lm(Lp, l2, m2);
                            float sgn = ((l1 + l2) & 1) ? -1.0f : 1.0f;
                            const c32& v = own.G_block_f32[static_cast<size_t>(L) * width + Lp];
                            dst[static_cast<size_t>(L) * width + Lp] = DevC32{sgn * v.real(), sgn * v.imag()};
                        }
                    }
                } else {
                    std::memcpy(h_blocks.data() + static_cast<size_t>(b) * blk_elems,
                                bs.G_block_f32.data(), blk_elems * sizeof(DevC32));
                }
            }
            d_recip_blocks_f32.upload(h_blocks.data(), h_blocks.size());
            grouped_full_bytes_f32 = static_cast<size_t>(n_shells) * blk_elems * sizeof(DevC32);
            grouped_recip_bytes_f32 = blocks_bytes;
            has_grouped_f32 = true;
            if (const char* env_log = std::getenv("KORRINGA_LOG_GROUPED")) {
                if (env_log[0] == '1') {
                    double pct = (grouped_full_bytes_f32 > 0)
                                     ? 100.0 * (1.0 - static_cast<double>(grouped_recip_bytes_f32) /
                                                          static_cast<double>(grouped_full_bytes_f32))
                                     : 0.0;
                    std::fprintf(stderr,
                                 "[korringa-cuda] GroupedRecipTable FP32: shells=%d->%d, block_vram=%.2f->%.2f MiB (%.1f%% saved)\n",
                                 n_shells, n_recip,
                                 static_cast<double>(grouped_full_bytes_f32) / (1024.0 * 1024.0),
                                 static_cast<double>(grouped_recip_bytes_f32) / (1024.0 * 1024.0),
                                 pct);
                }
            }
            return true;
        } else {
            std::vector<DevC64> h_blocks(static_cast<size_t>(n_recip) * blk_elems);
            for (int b = 0; b < n_recip; ++b) {
                const auto& bs = plan.bond_shells[rep_shells[b]];
                if (bs.is_neg_partner && bs.pair_shell_idx >= 0) {
                    const auto& own = plan.bond_shells[bs.pair_shell_idx];
                    DevC64* dst = h_blocks.data() + static_cast<size_t>(b) * blk_elems;
                    for (int L = 0; L < width; ++L) {
                        int l1 = 0, m1 = 0;
                        L_to_lm(L, l1, m1);
                        for (int Lp = 0; Lp < width; ++Lp) {
                            int l2 = 0, m2 = 0;
                            L_to_lm(Lp, l2, m2);
                            double sgn = ((l1 + l2) & 1) ? -1.0 : 1.0;
                            const c64& v = own.G_block_f64[static_cast<size_t>(L) * width + Lp];
                            dst[static_cast<size_t>(L) * width + Lp] = DevC64{sgn * v.real(), sgn * v.imag()};
                        }
                    }
                } else {
                    std::memcpy(h_blocks.data() + static_cast<size_t>(b) * blk_elems,
                                bs.G_block_f64.data(), blk_elems * sizeof(DevC64));
                }
            }
            d_recip_blocks_f64.upload(h_blocks.data(), h_blocks.size());
            grouped_full_bytes_f64 = static_cast<size_t>(n_shells) * blk_elems * sizeof(DevC64);
            grouped_recip_bytes_f64 = blocks_bytes;
            has_grouped_f64 = true;
            return true;
        }
    }

    template <typename TScalar>
    bool ensure_shells(const RTRPlan& plan) {
        std::lock_guard<std::mutex> lk(mtx);
        constexpr bool want_f32 = std::is_same_v<TScalar, float>;
        if constexpr (want_f32) {
            if (shell_attempted_f32) return has_shell_gemm_f32;
            shell_attempted_f32 = true;
        } else {
            if (shell_attempted_f64) return has_shell_gemm_f64;
            shell_attempted_f64 = true;
        }
        if (plan.bond_shells.empty()) return false;

        size_t total_shell_edges = 0;
        size_t req_bytes = 0;
        for (const auto& bs : plan.bond_shells) {
            total_shell_edges += bs.target_atoms.size();
            if (bs.taper_weight != 1.0f || bs.is_neg_partner) return false;
            if constexpr (want_f32) {
                if (bs.G_block_f32.empty()) return false;
                req_bytes += bs.G_block_f32.size() * sizeof(DevC32);
            } else {
                if (bs.G_block_f64.empty()) return false;
                req_bytes += bs.G_block_f64.size() * sizeof(DevC64);
            }
        }
        if (total_shell_edges + plan.leftover_edges.size() != static_cast<size_t>(plan.n_edges)) {
            return false;
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (req_bytes > 256ULL * 1024 * 1024 || req_bytes > free_b / 4) {
                return false;
            }
        }
        for (const auto& bs : plan.bond_shells) {
            for (size_t i = 0; i < bs.target_atoms.size(); ++i) {
                if (atom_lmax[bs.target_atoms[i]] != bs.max_la ||
                    atom_lmax[bs.source_atoms[i]] != bs.max_lb) {
                    return false;
                }
            }
        }
        if (shells.empty()) {
            shells.resize(plan.bond_shells.size());
            for (size_t s = 0; s < plan.bond_shells.size(); ++s) {
                const auto& bs = plan.bond_shells[s];
                auto& gs = shells[s];
                gs.max_la = bs.max_la;
                gs.max_lb = bs.max_lb;
                gs.n_ch_a = n_channels(bs.max_la);
                gs.n_ch_b = n_channels(bs.max_lb);
                gs.m_s = static_cast<int>(bs.target_atoms.size());
                gs.taper_weight = bs.taper_weight;
                gs.d_tgt_atoms.upload(bs.target_atoms.data(), bs.target_atoms.size());
                gs.d_src_atoms.upload(bs.source_atoms.data(), bs.source_atoms.size());
            }
            ensure_leftover_edges_locked(plan);
        }
        for (size_t s = 0; s < plan.bond_shells.size(); ++s) {
            const auto& bs = plan.bond_shells[s];
            auto& gs = shells[s];
            if constexpr (want_f32) {
                gs.d_G_f32.upload(reinterpret_cast<const DevC32*>(bs.G_block_f32.data()), bs.G_block_f32.size());
            } else {
                gs.d_G_f64.upload(reinterpret_cast<const DevC64*>(bs.G_block_f64.data()), bs.G_block_f64.size());
            }
        }
        if constexpr (want_f32) {
            has_shell_gemm_f32 = true;
            return true;
        } else {
            has_shell_gemm_f64 = true;
            return true;
        }
    }
};

void release_rtr_gpu_context_impl(void* gpu_ctx) {
    delete static_cast<RtrGpuContext*>(gpu_ctx);
}

RtrGpuContext& ensure_rtr_gpu(const RTRPlan& plan) {
    if (!is_available_impl()) {
        throw std::runtime_error("CUDA device unavailable for RTRPlan");
    }
    if (!plan.gpu_ctx) {
        auto* raw = new RtrGpuContext();
        plan.gpu_ctx = std::shared_ptr<void>(raw, &release_rtr_gpu_context_impl);
    }
    auto* ctx = static_cast<RtrGpuContext*>(plan.gpu_ctx.get());
    ctx->sync_with_plan(plan);
    return *ctx;
}

// Fast shared-memory variable-block RTR kernel supporting all 4 (transpose, conjugate) modes.
constexpr int kRtrBlockSize = 128;

template <typename TScalar, typename TComplex, int Q_CAP>
__global__ void k_apply_g0_gpu_fast(int n_atoms,
                                    int l_max_tab,
                                    int n_ch_max,
                                    int n_ch_stride,
                                    int q,
                                    int d_stride,
                                    int gax_stride,
                                    int split,
                                    bool transpose,
                                    bool conjugate,
                                    bool use_mv_order,
                                    bool cache_gax,
                                    bool cache_d,
                                    const int* __restrict__ d_atom_off,
                                    const int* __restrict__ d_atom_lmax,
                                    const int* __restrict__ d_row_ptr,
                                    const int* __restrict__ d_col_idx,
                                    const int* __restrict__ d_edge_map,
                                    const int* __restrict__ d_r_idx,
                                    const int* __restrict__ d_theta_idx,
                                    const TScalar* __restrict__ d_phi,
                                    const float* __restrict__ d_phi_f32,
                                    const int* __restrict__ d_edge_l_eff,
                                    const float* __restrict__ d_taper_weights,
                                    const TScalar* __restrict__ d_tables,
                                    const TComplex* __restrict__ d_gax_tables,
                                    const TComplex* __restrict__ d_X,
                                    TComplex* __restrict__ d_Y) {
    int target = blockIdx.x / split;
    int sub = blockIdx.x - target * split;
    int q_base = blockIdx.y * Q_CAP;
    if (target >= n_atoms || q_base >= q) return;

    int q_cur = (q - q_base < Q_CAP) ? (q - q_base) : Q_CAP;
    int off_t = d_atom_off[target];
    int l_max_t = d_atom_lmax[target];
    int n_ch_t = n_channels_dev(l_max_t);

    int tid = threadIdx.x;
    bool active = (tid < n_ch_max);
    int my_l = 0, my_m = 0;
    if (active) fast_L_to_lm_dev(tid, my_l, my_m);
    int my_dim = 2 * my_l + 1;
    int my_L_base = my_l * my_l;
    int my_d_off = wigner_d_offset_dev(my_l);
    int my_m_off = my_m + my_l;
    int my_abs_m = (my_m >= 0) ? my_m : -my_m;
    int my_g_m_off = active ? gax_m_offset_dev(l_max_tab, my_abs_m) : 0;
    int my_g_dim = l_max_tab - my_abs_m + 1;
    int my_l_minus_am = my_l - my_abs_m;
    int my_v_slot = active ? (axial_ml_offset_dev(l_max_tab, my_m) + my_l_minus_am) : 0;
    int my_v_base = active ? axial_ml_offset_dev(l_max_tab, my_m) : 0;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_x = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_v = s_x + static_cast<size_t>(Q_CAP) * n_ch_stride;
    TComplex* s_next = s_v + static_cast<size_t>(Q_CAP) * n_ch_stride;
    TComplex* s_gax = cache_gax ? s_next : nullptr;
    if (cache_gax) s_next += gax_stride;
    TComplex* s_exp_phi = nullptr;
    if constexpr (!std::is_same_v<TScalar, float>) {
        s_exp_phi = s_next;
        s_next += (2 * l_max_tab + 1);
    }
    TScalar* s_d = cache_d ? reinterpret_cast<TScalar*>(s_next) : nullptr;

    TComplex y_acc[Q_CAP];
#pragma unroll
    for (int k = 0; k < Q_CAP; ++k) y_acc[k] = TComplex(TScalar(0), TScalar(0));

    int p_row0 = d_row_ptr[target];
    int p_row1 = d_row_ptr[target + 1];
    int deg = p_row1 - p_row0;
    int p_start = (split == 1) ? p_row0 : (p_row0 + (deg * sub) / split);
    int p_end = (split == 1) ? p_row1 : (p_row0 + (deg * (sub + 1)) / split);

    // Twist sign: +1 for G0 / G0^H; -1 for G0^T / conj(G0)
    const TScalar twist_sign = (transpose != conjugate) ? TScalar(-1) : TScalar(1);

    int prev_r = -1, prev_th = -1, prev_th_lim = 0;
    for (int p = p_start; p < p_end; ++p) {
        int e = d_edge_map ? d_edge_map[p] : p;
        TScalar w_taper = d_taper_weights ? static_cast<TScalar>(d_taper_weights[e]) : TScalar(1);
        if (w_taper == TScalar(0)) continue;

        int source = use_mv_order ? d_col_idx[e] : d_col_idx[p];
        int l_max_s = d_atom_lmax[source];
        int l_edge = d_edge_l_eff ? d_edge_l_eff[e] : l_max_tab;
        int l_cut_s = (l_max_s < l_edge) ? l_max_s : l_edge;
        int l_cut_t = (l_max_t < l_edge) ? l_max_t : l_edge;
        int l_hi = (l_cut_s > l_cut_t) ? l_cut_s : l_cut_t;

        int r_id = d_r_idx[e];
        int th_id = d_theta_idx[e];
        const TScalar* d_tab = d_tables + static_cast<size_t>(th_id) * d_stride;
        const TComplex* g_tab = d_gax_tables + static_cast<size_t>(r_id) * gax_stride;

        if (cache_d) {
            int d_need = wigner_d_total_size_dev(l_hi);
            if (d_need > d_stride) d_need = d_stride;
            if (th_id != prev_th) {
                for (int i = tid; i < d_need; i += blockDim.x) s_d[i] = d_tab[i];
                prev_th = th_id;
                prev_th_lim = d_need;
            } else if (d_need > prev_th_lim) {
                for (int i = prev_th_lim + tid; i < d_need; i += blockDim.x) s_d[i] = d_tab[i];
                prev_th_lim = d_need;
            }
        }
        if (cache_gax && r_id != prev_r) {
            for (int i = tid; i < gax_stride; i += blockDim.x) s_gax[i] = g_tab[i];
            prev_r = r_id;
        }
        const TScalar* d_use = cache_d ? s_d : d_tab;
        const TComplex* g_use = cache_gax ? s_gax : g_tab;

        TScalar phi_val = (d_phi ? d_phi[e] : static_cast<TScalar>(d_phi_f32[e])) * twist_sign;
        TComplex my_eph(TScalar(1), TScalar(0));
        if constexpr (std::is_same_v<TScalar, float>) {
            if (active && my_l <= l_hi) {
                float sa = 0.0f, ca = 0.0f;
                __sincosf(static_cast<float>(my_m) * phi_val, &sa, &ca);
                my_eph = TComplex(ca, sa);
            }
        } else {
            for (int idx = tid; idx <= 2 * l_hi; idx += blockDim.x) {
                int m = idx - l_hi;
                double ang = static_cast<double>(m) * phi_val;
                double sa = 0.0, ca = 0.0;
                ::sincos(ang, &sa, &ca);
                s_exp_phi[idx] = TComplex(ca, sa);
            }
            __syncthreads();
            if (active && my_l <= l_hi) my_eph = s_exp_phi[my_m + l_hi];
        }

        // Step 0: Load X[source] and apply twist -> s_x
        if (active && my_l <= l_cut_s) {
            const TComplex* X_row = d_X + static_cast<size_t>(d_atom_off[source] + tid) * q + q_base;
#pragma unroll
            for (int k = 0; k < Q_CAP; ++k) {
                if (k < q_cur) s_x[k * n_ch_stride + tid] = X_row[k] * my_eph;
            }
        }
        __syncthreads();

        // Step 1: Rotate source frame via d^{l'}(beta)^T -> s_v
        if (active && my_l <= l_cut_s) {
            TComplex acc[Q_CAP];
#pragma unroll
            for (int k = 0; k < Q_CAP; ++k) acc[k] = TComplex(TScalar(0), TScalar(0));
            const TScalar* d_col = d_use + my_d_off + my_m_off;
            for (int m_off = 0; m_off < my_dim; ++m_off) {
                TScalar dval = d_col[m_off * my_dim];
                int sx_idx = my_L_base + m_off;
#pragma unroll
                for (int k = 0; k < Q_CAP; ++k) acc[k] += s_x[k * n_ch_stride + sx_idx] * dval;
            }
#pragma unroll
            for (int k = 0; k < Q_CAP; ++k) s_v[k * n_ch_stride + my_v_slot] = acc[k];
        }
        __syncthreads();

        // Step 2: Axial translation G_ax (supports forward, algebraic transpose, conj, Hermitian)
        if (active && my_l <= l_cut_t) {
            TComplex acc[Q_CAP];
#pragma unroll
            for (int k = 0; k < Q_CAP; ++k) acc[k] = TComplex(TScalar(0), TScalar(0));
            if (my_abs_m <= l_cut_s) {
                const TComplex* g_blk = g_use + my_g_m_off;
                int n_lp = l_cut_s - my_abs_m + 1;
                for (int dp = 0; dp < n_lp; ++dp) {
                    TComplex gval = transpose
                                        ? g_blk[dp * my_g_dim + my_l_minus_am]
                                        : g_blk[my_l_minus_am * my_g_dim + dp];
                    if (conjugate) gval = conj_dev(gval);
                    int sv_idx = my_v_base + dp;
#pragma unroll
                    for (int k = 0; k < Q_CAP; ++k) acc[k] += gval * s_v[k * n_ch_stride + sv_idx];
                }
            }
#pragma unroll
            for (int k = 0; k < Q_CAP; ++k) s_x[k * n_ch_stride + tid] = acc[k];
        }
        __syncthreads();

        // Step 3: Rotate back via d^l(beta) and untwist -> y_acc
        if (active && my_l <= l_cut_t && tid < n_ch_t) {
            TComplex acc[Q_CAP];
#pragma unroll
            for (int k = 0; k < Q_CAP; ++k) acc[k] = TComplex(TScalar(0), TScalar(0));
            const TScalar* d_row = d_use + my_d_off + my_m_off * my_dim;
            for (int mu_off = 0; mu_off < my_dim; ++mu_off) {
                TScalar dval = d_row[mu_off];
                int sx_idx = my_L_base + mu_off;
#pragma unroll
                for (int k = 0; k < Q_CAP; ++k) acc[k] += s_x[k * n_ch_stride + sx_idx] * dval;
            }
            TComplex untwist = conj_dev(my_eph) * w_taper;
#pragma unroll
            for (int k = 0; k < Q_CAP; ++k) y_acc[k] += acc[k] * untwist;
        }
        __syncthreads();
    }

    if (active && tid < n_ch_t) {
        TComplex* Y_row = d_Y + static_cast<size_t>(off_t + tid) * q + q_base;
        if (split == 1) {
#pragma unroll
            for (int k = 0; k < Q_CAP; ++k) {
                if (k < q_cur) Y_row[k] = y_acc[k];
            }
        } else {
#pragma unroll
            for (int k = 0; k < Q_CAP; ++k) {
                if (k < q_cur) {
                    ::atomicAdd(&Y_row[k].re, y_acc[k].re);
                    ::atomicAdd(&Y_row[k].im, y_acc[k].im);
                }
            }
        }
    }
}

template <typename TScalar, typename TComplex, int Q_TILE, int MAX_REG_Y>
__global__ void k_apply_g0_gpu(int n_atoms,
                               int l_max_tab,
                               int n_ch_max,
                               int q,
                               int d_stride,
                               int gax_stride,
                               bool transpose,
                               bool conjugate,
                               bool use_mv_order,
                               const int* __restrict__ d_atom_off,
                               const int* __restrict__ d_atom_lmax,
                               const int* __restrict__ d_row_ptr,
                               const int* __restrict__ d_col_idx,
                               const int* __restrict__ d_edge_map,
                               const int* __restrict__ d_r_idx,
                               const int* __restrict__ d_theta_idx,
                               const TScalar* __restrict__ d_phi,
                               const float* __restrict__ d_phi_f32,
                               const int* __restrict__ d_edge_l_eff,
                               const float* __restrict__ d_taper_weights,
                               const TScalar* __restrict__ d_tables,
                               const TComplex* __restrict__ d_gax_tables,
                               const TComplex* __restrict__ d_X,
                               TComplex* __restrict__ d_Y) {
    int target = blockIdx.x;
    int q_base = blockIdx.y * Q_TILE;
    if (target >= n_atoms || q_base >= q) return;

    int q_cur = (q - q_base < Q_TILE) ? (q - q_base) : Q_TILE;
    int off_t = d_atom_off[target];
    int l_max_t = d_atom_lmax[target];
    int n_ch_t = n_channels_dev(l_max_t);
    int total_t = n_ch_t * q_cur;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_x = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_v = s_x + static_cast<size_t>(n_ch_max) * Q_TILE;
    TComplex* s_exp_phi = s_v + static_cast<size_t>(n_ch_max) * Q_TILE;

    TComplex y_acc[MAX_REG_Y];
    for (int r = 0; r < MAX_REG_Y; ++r) y_acc[r] = TComplex(TScalar(0), TScalar(0));

    int tid = threadIdx.x;
    int p_start = d_row_ptr[target];
    int p_end = d_row_ptr[target + 1];
    const TScalar twist_sign = (transpose != conjugate) ? TScalar(-1) : TScalar(1);

    for (int p = p_start; p < p_end; ++p) {
        int e = d_edge_map ? d_edge_map[p] : p;
        int source = use_mv_order ? d_col_idx[e] : d_col_idx[p];
        TScalar w_taper = d_taper_weights ? static_cast<TScalar>(d_taper_weights[e]) : TScalar(1);
        if (w_taper == TScalar(0)) continue;

        int l_max_s = d_atom_lmax[source];
        int l_edge = d_edge_l_eff ? d_edge_l_eff[e] : l_max_tab;
        int l_cut_s = (l_max_s < l_edge) ? l_max_s : l_edge;
        int l_cut_t = (l_max_t < l_edge) ? l_max_t : l_edge;
        int l_hi = (l_cut_s > l_cut_t) ? l_cut_s : l_cut_t;
        int n_ch_s_cut = n_channels_dev(l_cut_s);
        int n_ch_t_cut = n_channels_dev(l_cut_t);
        int total_s = n_ch_s_cut * q_cur;
        int total_t_cut = n_ch_t_cut * q_cur;

        TScalar phi_val = (d_phi ? d_phi[e] : static_cast<TScalar>(d_phi_f32[e])) * twist_sign;
        for (int idx = tid; idx <= 2 * l_hi; idx += blockDim.x) {
            int m = idx - l_hi;
            TScalar ang = static_cast<TScalar>(m) * phi_val;
            TScalar sa = 0, ca = 0;
            if constexpr (std::is_same_v<TScalar, float>) ::sincosf(ang, &sa, &ca);
            else ::sincos(ang, &sa, &ca);
            s_exp_phi[idx] = TComplex(ca, sa);
        }
        __syncthreads();

        const TComplex* X_s = d_X + static_cast<size_t>(d_atom_off[source]) * q + q_base;
        for (int idx = tid; idx < total_s; idx += blockDim.x) {
            int L = idx / q_cur;
            int k = idx - L * q_cur;
            int l = 0, m = 0;
            fast_L_to_lm_dev(L, l, m);
            s_x[idx] = X_s[static_cast<size_t>(L) * q + k] * s_exp_phi[m + l_hi];
        }
        __syncthreads();

        const TScalar* d_tab = d_tables + static_cast<size_t>(d_theta_idx[e]) * d_stride;
        const TComplex* g_tab = d_gax_tables + static_cast<size_t>(d_r_idx[e]) * gax_stride;

        for (int idx = tid; idx < total_s; idx += blockDim.x) {
            int L = idx / q_cur;
            int k = idx - L * q_cur;
            int l = 0, mu = 0;
            fast_L_to_lm_dev(L, l, mu);
            const TScalar* d_blk = d_tab + wigner_d_offset_dev(l);
            int dim = 2 * l + 1;
            int L_base = l * l;
            int mu_col = mu + l;
            TComplex acc(TScalar(0), TScalar(0));
            for (int m_off = 0; m_off < dim; ++m_off) {
                acc += s_x[(L_base + m_off) * q_cur + k] * d_blk[m_off * dim + mu_col];
            }
            int abs_mu = (mu >= 0) ? mu : -mu;
            int v_slot = axial_ml_offset_dev(l_max_tab, mu) + (l - abs_mu);
            s_v[v_slot * q_cur + k] = acc;
        }
        __syncthreads();

        for (int idx = tid; idx < total_t_cut; idx += blockDim.x) {
            int L = idx / q_cur;
            int k = idx - L * q_cur;
            int l = 0, mu = 0;
            fast_L_to_lm_dev(L, l, mu);
            int abs_mu = (mu >= 0) ? mu : -mu;
            TComplex acc(TScalar(0), TScalar(0));
            if (abs_mu <= l_cut_s) {
                const TComplex* g_blk = g_tab + gax_m_offset_dev(l_max_tab, abs_mu);
                int g_dim = l_max_tab - abs_mu + 1;
                int v_base = axial_ml_offset_dev(l_max_tab, mu);
                for (int lp = abs_mu; lp <= l_cut_s; ++lp) {
                    TComplex gval = transpose
                                        ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                        : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                    if (conjugate) gval = conj_dev(gval);
                    acc += gval * s_v[(v_base + (lp - abs_mu)) * q_cur + k];
                }
            }
            s_x[idx] = acc;
        }
        __syncthreads();

        for (int reg_i = 0; reg_i < MAX_REG_Y; ++reg_i) {
            int idx = tid + reg_i * blockDim.x;
            if (idx >= total_t || idx >= total_t_cut) break;
            int L = idx / q_cur;
            int k = idx - L * q_cur;
            int l = 0, m = 0;
            fast_L_to_lm_dev(L, l, m);
            const TScalar* d_blk = d_tab + wigner_d_offset_dev(l);
            int dim = 2 * l + 1;
            int L_base = l * l;
            const TScalar* d_row = d_blk + (m + l) * dim;
            TComplex acc(TScalar(0), TScalar(0));
            for (int mu_off = 0; mu_off < dim; ++mu_off) {
                acc += s_x[(L_base + mu_off) * q_cur + k] * d_row[mu_off];
            }
            TComplex untwist = conj_dev(s_exp_phi[m + l_hi]) * w_taper;
            y_acc[reg_i] += acc * untwist;
        }
        __syncthreads();
    }

    TComplex* Y_t = d_Y + static_cast<size_t>(off_t) * q + q_base;
    for (int reg_i = 0; reg_i < MAX_REG_Y; ++reg_i) {
        int idx = tid + reg_i * blockDim.x;
        if (idx >= total_t) break;
        int L = idx / q_cur;
        int k = idx - L * q_cur;
        Y_t[static_cast<size_t>(L) * q + k] = y_acc[reg_i];
    }
}

// Shell-GEMM Gather / Scatter kernels for BondShell cuBLAS execution
template <typename TComplex>
__global__ void k_shell_gather_cm(int m_s, int n_ch, int q,
                                  const int* __restrict__ d_atom_off,
                                  const int* __restrict__ d_atoms,
                                  const TComplex* __restrict__ d_X_rm,
                                  TComplex* __restrict__ d_X_pack_cm) {
    size_t total = static_cast<size_t>(m_s) * n_ch * q;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int col = static_cast<int>(idx / n_ch);
    int L = static_cast<int>(idx - static_cast<size_t>(col) * n_ch);
    int i = col / q;
    int k = col - i * q;
    int atom = d_atoms[i];
    d_X_pack_cm[idx] = d_X_rm[static_cast<size_t>(d_atom_off[atom] + L) * q + k];
}

template <typename TComplex>
__global__ void k_shell_scatter_add_rm(int m_s, int n_ch, int q,
                                       const int* __restrict__ d_atom_off,
                                       const int* __restrict__ d_atoms,
                                       const TComplex* __restrict__ d_Y_pack_cm,
                                       TComplex* __restrict__ d_Y_rm) {
    size_t total = static_cast<size_t>(m_s) * n_ch * q;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int col = static_cast<int>(idx / n_ch);
    int L = static_cast<int>(idx - static_cast<size_t>(col) * n_ch);
    int i = col / q;
    int k = col - i * q;
    int atom = d_atoms[i];
    TComplex val = d_Y_pack_cm[idx];
    TComplex* dst = d_Y_rm + static_cast<size_t>(d_atom_off[atom] + L) * q + k;
    ::atomicAdd(&dst->re, val.re);
    ::atomicAdd(&dst->im, val.im);
}

template <typename TScalar, typename TComplex>
__global__ void k_apply_g0_edgelist_atomic(int n_list,
                                           int l_max_tab,
                                           int n_ch_max,
                                           int q,
                                           int d_stride,
                                           int gax_stride,
                                           bool transpose,
                                           bool conjugate,
                                           const int* __restrict__ d_edge_ids,
                                           const int* __restrict__ d_src_atoms,
                                           const int* __restrict__ d_tgt_atoms,
                                           const int* __restrict__ d_atom_off,
                                           const int* __restrict__ d_atom_lmax,
                                           const int* __restrict__ d_r_idx,
                                           const int* __restrict__ d_theta_idx,
                                           const TScalar* __restrict__ d_phi,
                                           const float* __restrict__ d_phi_f32,
                                           const int* __restrict__ d_edge_l_eff,
                                           const float* __restrict__ d_taper_weights,
                                           const TScalar* __restrict__ d_tables,
                                           const TComplex* __restrict__ d_gax_tables,
                                           const TComplex* __restrict__ d_X,
                                           TComplex* __restrict__ d_Y) {
    int idx_list = blockIdx.x;
    if (idx_list >= n_list) return;
    int e = d_edge_ids[idx_list];
    TScalar w_taper = d_taper_weights ? static_cast<TScalar>(d_taper_weights[e]) : TScalar(1);
    if (w_taper == TScalar(0)) return;

    int src = transpose ? d_tgt_atoms[idx_list] : d_src_atoms[idx_list];
    int tgt = transpose ? d_src_atoms[idx_list] : d_tgt_atoms[idx_list];
    int l_edge = d_edge_l_eff ? d_edge_l_eff[e] : l_max_tab;
    int l_cut_s = (d_atom_lmax[src] < l_edge) ? d_atom_lmax[src] : l_edge;
    int l_cut_t = (d_atom_lmax[tgt] < l_edge) ? d_atom_lmax[tgt] : l_edge;
    int l_hi = (l_cut_s > l_cut_t) ? l_cut_s : l_cut_t;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_x = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_v = s_x + n_ch_max;
    TComplex* s_exp_phi = s_v + n_ch_max;

    int tid = threadIdx.x;
    TScalar twist_sign = (transpose != conjugate) ? TScalar(-1) : TScalar(1);
    TScalar phi_val = (d_phi ? d_phi[e] : static_cast<TScalar>(d_phi_f32[e])) * twist_sign;
    for (int i = tid; i <= 2 * l_hi; i += blockDim.x) {
        int m = i - l_hi;
        TScalar ang = static_cast<TScalar>(m) * phi_val;
        TScalar sa = 0, ca = 0;
        if constexpr (std::is_same_v<TScalar, float>) ::sincosf(ang, &sa, &ca);
        else ::sincos(ang, &sa, &ca);
        s_exp_phi[i] = TComplex(ca, sa);
    }
    __syncthreads();

    const TScalar* d_tab = d_tables + static_cast<size_t>(d_theta_idx[e]) * d_stride;
    const TComplex* g_tab = d_gax_tables + static_cast<size_t>(d_r_idx[e]) * gax_stride;
    int n_ch_s = n_channels_dev(l_cut_s);
    int n_ch_t = n_channels_dev(l_cut_t);

    for (int k = 0; k < q; ++k) {
        for (int L = tid; L < n_ch_s; L += blockDim.x) {
            int l = 0, m = 0;
            fast_L_to_lm_dev(L, l, m);
            s_x[L] = d_X[static_cast<size_t>(d_atom_off[src] + L) * q + k] * s_exp_phi[m + l_hi];
        }
        __syncthreads();

        for (int L = tid; L < n_ch_s; L += blockDim.x) {
            int l = 0, mu = 0;
            fast_L_to_lm_dev(L, l, mu);
            const TScalar* d_blk = d_tab + wigner_d_offset_dev(l);
            int dim = 2 * l + 1;
            int L_base = l * l;
            int mu_col = mu + l;
            TComplex acc(TScalar(0), TScalar(0));
            for (int m_off = 0; m_off < dim; ++m_off) {
                acc += s_x[L_base + m_off] * d_blk[m_off * dim + mu_col];
            }
            int abs_mu = (mu >= 0) ? mu : -mu;
            s_v[axial_ml_offset_dev(l_max_tab, mu) + (l - abs_mu)] = acc;
        }
        __syncthreads();

        for (int L = tid; L < n_ch_t; L += blockDim.x) {
            int l = 0, mu = 0;
            fast_L_to_lm_dev(L, l, mu);
            int abs_mu = (mu >= 0) ? mu : -mu;
            TComplex acc(TScalar(0), TScalar(0));
            if (abs_mu <= l_cut_s) {
                const TComplex* g_blk = g_tab + gax_m_offset_dev(l_max_tab, abs_mu);
                int g_dim = l_max_tab - abs_mu + 1;
                int v_base = axial_ml_offset_dev(l_max_tab, mu);
                for (int lp = abs_mu; lp <= l_cut_s; ++lp) {
                    TComplex gval = transpose
                                        ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                        : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                    if (conjugate) gval = conj_dev(gval);
                    acc += gval * s_v[v_base + (lp - abs_mu)];
                }
            }
            s_x[L] = acc;
        }
        __syncthreads();

        for (int L = tid; L < n_ch_t; L += blockDim.x) {
            int l = 0, m = 0;
            fast_L_to_lm_dev(L, l, m);
            const TScalar* d_blk = d_tab + wigner_d_offset_dev(l);
            int dim = 2 * l + 1;
            int L_base = l * l;
            const TScalar* d_row = d_blk + (m + l) * dim;
            TComplex acc(TScalar(0), TScalar(0));
            for (int mu_off = 0; mu_off < dim; ++mu_off) {
                acc += s_x[L_base + mu_off] * d_row[mu_off];
            }
            TComplex val = acc * conj_dev(s_exp_phi[m + l_hi]) * w_taper;
            TComplex* dst = d_Y + static_cast<size_t>(d_atom_off[tgt] + L) * q + k;
            ::atomicAdd(&dst->re, val.re);
            ::atomicAdd(&dst->im, val.im);
        }
        __syncthreads();
    }
}

template <typename TScalar, typename TComplex, int Columns>
__global__ void k_grouped_batch(const TComplex* __restrict__ blocks,
                                const int* __restrict__ displacements,
                                const unsigned char* __restrict__ odd,
                                const TComplex* __restrict__ input,
                                TComplex* __restrict__ output,
                                int sites,
                                int width,
                                bool transpose,
                                bool conjugate) {
    const int receiver = static_cast<int>(blockIdx.x);
    const int channel = 4 * static_cast<int>(blockIdx.y) + static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);

    __shared__ unsigned char s_odd[289];
    const int tid = static_cast<int>(threadIdx.y) * 32 + lane;
    for (int i = tid; i < width; i += 128) {
        s_odd[i] = odd[i];
    }
    __syncthreads();

    if (receiver >= sites || channel >= width) return;

    const unsigned char ch_odd = s_odd[channel];
    const size_t blk_stride = static_cast<size_t>(width) * width;
    TComplex sums[Columns];
    #pragma unroll
    for (int rhs = 0; rhs < Columns; ++rhs) {
        sums[rhs] = TComplex(TScalar(0), TScalar(0));
    }

    for (int source = 0; source < sites; ++source) {
        const int encoded = displacements[transpose
                                              ? (static_cast<size_t>(source) * sites + receiver)
                                              : (static_cast<size_t>(receiver) * sites + source)];
        if (encoded == INT_MIN) continue;
        const bool is_neg = (encoded < 0);
        const int block = is_neg ? ~encoded : encoded;
        const TComplex* blk_ptr = blocks + static_cast<size_t>(block) * blk_stride;

        for (int incoming = lane; incoming < width; incoming += 32) {
            TComplex coeff = transpose
                                 ? blk_ptr[static_cast<size_t>(incoming) * width + channel]
                                 : blk_ptr[static_cast<size_t>(channel) * width + incoming];
            if (is_neg && (ch_odd != s_odd[incoming])) {
                coeff.re = -coeff.re;
                coeff.im = -coeff.im;
            }
            if (conjugate) {
                coeff.im = -coeff.im;
            }
            const size_t in_base = (static_cast<size_t>(source) * width + incoming) * Columns;
            #pragma unroll
            for (int rhs = 0; rhs < Columns; ++rhs) {
                const TComplex x = input[in_base + rhs];
                sums[rhs].re += coeff.re * x.re - coeff.im * x.im;
                sums[rhs].im += coeff.re * x.im + coeff.im * x.re;
            }
        }
    }

    #pragma unroll
    for (int rhs = 0; rhs < Columns; ++rhs) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            sums[rhs].re += __shfl_down_sync(0xffffffffU, sums[rhs].re, offset);
            sums[rhs].im += __shfl_down_sync(0xffffffffU, sums[rhs].im, offset);
        }
        if (lane == 0) {
            output[(static_cast<size_t>(receiver) * width + channel) * Columns + rhs] = sums[rhs];
        }
    }
}

template <typename TScalar, typename TComplex, int Q_TILE>
__global__ void k_grouped_batch_tiled(const TComplex* __restrict__ blocks,
                                      const int* __restrict__ displacements,
                                      const unsigned char* __restrict__ odd,
                                      const TComplex* __restrict__ input,
                                      TComplex* __restrict__ output,
                                      int sites,
                                      int width,
                                      int columns,
                                      bool transpose,
                                      bool conjugate) {
    const int receiver = static_cast<int>(blockIdx.x);
    const int channel = 4 * static_cast<int>(blockIdx.y) + static_cast<int>(threadIdx.y);
    const int rhs0 = static_cast<int>(blockIdx.z) * Q_TILE;
    const int lane = static_cast<int>(threadIdx.x);

    __shared__ unsigned char s_odd[289];
    const int tid = static_cast<int>(threadIdx.y) * 32 + lane;
    for (int i = tid; i < width; i += 128) {
        s_odd[i] = odd[i];
    }
    __syncthreads();

    if (receiver >= sites || channel >= width || rhs0 >= columns) return;

    const int q_rem = columns - rhs0;
    const int q_act = (q_rem < Q_TILE) ? q_rem : Q_TILE;
    const unsigned char ch_odd = s_odd[channel];
    const size_t blk_stride = static_cast<size_t>(width) * width;

    TComplex sums[Q_TILE];
    #pragma unroll
    for (int rhs = 0; rhs < Q_TILE; ++rhs) {
        sums[rhs] = TComplex(TScalar(0), TScalar(0));
    }

    for (int source = 0; source < sites; ++source) {
        const int encoded = displacements[transpose
                                              ? (static_cast<size_t>(source) * sites + receiver)
                                              : (static_cast<size_t>(receiver) * sites + source)];
        if (encoded == INT_MIN) continue;
        const bool is_neg = (encoded < 0);
        const int block = is_neg ? ~encoded : encoded;
        const TComplex* blk_ptr = blocks + static_cast<size_t>(block) * blk_stride;

        for (int incoming = lane; incoming < width; incoming += 32) {
            TComplex coeff = transpose
                                 ? blk_ptr[static_cast<size_t>(incoming) * width + channel]
                                 : blk_ptr[static_cast<size_t>(channel) * width + incoming];
            if (is_neg && (ch_odd != s_odd[incoming])) {
                coeff.re = -coeff.re;
                coeff.im = -coeff.im;
            }
            if (conjugate) {
                coeff.im = -coeff.im;
            }
            const size_t in_base = (static_cast<size_t>(source) * width + incoming) * columns + rhs0;
            if (q_act == Q_TILE) {
                #pragma unroll
                for (int rhs = 0; rhs < Q_TILE; ++rhs) {
                    const TComplex x = input[in_base + rhs];
                    sums[rhs].re += coeff.re * x.re - coeff.im * x.im;
                    sums[rhs].im += coeff.re * x.im + coeff.im * x.re;
                }
            } else {
                for (int rhs = 0; rhs < q_act; ++rhs) {
                    const TComplex x = input[in_base + rhs];
                    sums[rhs].re += coeff.re * x.re - coeff.im * x.im;
                    sums[rhs].im += coeff.re * x.im + coeff.im * x.re;
                }
            }
        }
    }

    for (int rhs = 0; rhs < q_act; ++rhs) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            sums[rhs].re += __shfl_down_sync(0xffffffffU, sums[rhs].re, offset);
            sums[rhs].im += __shfl_down_sync(0xffffffffU, sums[rhs].im, offset);
        }
        if (lane == 0) {
            output[(static_cast<size_t>(receiver) * width + channel) * columns + rhs0 + rhs] = sums[rhs];
        }
    }
}

template <typename TScalar, typename TComplex>
void launch_grouped_recip_device(RtrGpuContext& ctx,
                                 const RTRPlan& plan,
                                 const TComplex* d_X,
                                 TComplex* d_Y,
                                 int q,
                                 bool transpose,
                                 bool conjugate,
                                 cudaStream_t stream) {
    const TComplex* d_blocks = nullptr;
    if constexpr (std::is_same_v<TScalar, float>) {
        d_blocks = ctx.d_recip_blocks_f32.ptr;
    } else {
        d_blocks = ctx.d_recip_blocks_f64.ptr;
    }
    const int sites = plan.n_atoms;
    const int width = ctx.grouped_width;
    const dim3 threads(32, 4);
    const dim3 grid2d(static_cast<unsigned int>(sites), static_cast<unsigned int>((width + 3) / 4));

    switch (q) {
        case 1:
            k_grouped_batch<TScalar, TComplex, 1><<<grid2d, threads, 0, stream>>>(
                d_blocks, ctx.d_disp_map.ptr, ctx.d_odd_parity.ptr, d_X, d_Y, sites, width, transpose, conjugate);
            break;
        case 2:
            k_grouped_batch<TScalar, TComplex, 2><<<grid2d, threads, 0, stream>>>(
                d_blocks, ctx.d_disp_map.ptr, ctx.d_odd_parity.ptr, d_X, d_Y, sites, width, transpose, conjugate);
            break;
        case 3:
            k_grouped_batch<TScalar, TComplex, 3><<<grid2d, threads, 0, stream>>>(
                d_blocks, ctx.d_disp_map.ptr, ctx.d_odd_parity.ptr, d_X, d_Y, sites, width, transpose, conjugate);
            break;
        case 4:
            k_grouped_batch<TScalar, TComplex, 4><<<grid2d, threads, 0, stream>>>(
                d_blocks, ctx.d_disp_map.ptr, ctx.d_odd_parity.ptr, d_X, d_Y, sites, width, transpose, conjugate);
            break;
        case 5:
            k_grouped_batch<TScalar, TComplex, 5><<<grid2d, threads, 0, stream>>>(
                d_blocks, ctx.d_disp_map.ptr, ctx.d_odd_parity.ptr, d_X, d_Y, sites, width, transpose, conjugate);
            break;
        case 6:
            k_grouped_batch<TScalar, TComplex, 6><<<grid2d, threads, 0, stream>>>(
                d_blocks, ctx.d_disp_map.ptr, ctx.d_odd_parity.ptr, d_X, d_Y, sites, width, transpose, conjugate);
            break;
        default: {
            constexpr int Q_TILE = std::is_same_v<TScalar, float> ? 8 : 6;
            const dim3 grid3d(static_cast<unsigned int>(sites),
                              static_cast<unsigned int>((width + 3) / 4),
                              static_cast<unsigned int>((q + Q_TILE - 1) / Q_TILE));
            k_grouped_batch_tiled<TScalar, TComplex, Q_TILE><<<grid3d, threads, 0, stream>>>(
                d_blocks, ctx.d_disp_map.ptr, ctx.d_odd_parity.ptr, d_X, d_Y, sites, width, q, transpose, conjugate);
            break;
        }
    }
    KORRINGA_CUDA_CHECK_LAST();

    if (ctx.d_leftover_edges.count > 0) {
        int d_stride = math::wigner_d_total_size(plan.max_lmax);
        int gax_stride = gax_size_per_r(plan.max_lmax);
        const TScalar* d_phi = nullptr;
        const TScalar* d_tabs = nullptr;
        const TComplex* d_gax = nullptr;
        if constexpr (std::is_same_v<TScalar, float>) {
            d_phi = ctx.d_phi_f32.ptr;
            d_tabs = ctx.d_tables_f32.ptr;
            d_gax = ctx.d_gax_f32.ptr;
        } else {
            ctx.ensure_f64(plan);
            d_phi = ctx.d_phi_f64.ptr;
            d_tabs = ctx.d_tables_f64.ptr;
            d_gax = ctx.d_gax_f64.ptr;
        }
        size_t smem = (2ULL * plan.max_n_ch + (2 * plan.max_lmax + 1)) * sizeof(TComplex);
        int n_left = static_cast<int>(ctx.d_leftover_edges.count);
        k_apply_g0_edgelist_atomic<TScalar, TComplex><<<n_left, 128, smem, stream>>>(
            n_left, plan.max_lmax, plan.max_n_ch, q, d_stride, gax_stride,
            transpose, conjugate, ctx.d_leftover_edges.ptr,
            ctx.d_leftover_src.ptr, ctx.d_leftover_tgt.ptr,
            ctx.d_atom_off.ptr, ctx.d_atom_lmax.ptr,
            ctx.d_r_idx.ptr, ctx.d_theta_idx.ptr, d_phi, ctx.d_phi_f32.ptr,
            ctx.d_edge_l_eff.ptr, ctx.d_taper_weights.ptr,
            d_tabs, d_gax, d_X, d_Y);
        KORRINGA_CUDA_CHECK_LAST();
    }
}

template <typename TScalar, typename TComplex>
void launch_apply_g0_device(const RTRPlan& plan,
                            const TComplex* d_X,
                            TComplex* d_Y,
                            int q,
                            bool transpose,
                            bool conjugate,
                            bool near_only,
                            cudaStream_t stream = nullptr) {
    if (q <= 0) throw std::invalid_argument("apply_g0_gpu: q must be > 0");
    if (plan.n_atoms == 0 || plan.n_dim == 0) return;

    if (stream == nullptr) {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
    }

    int active_edges = near_only ? plan.n_nn_edges : plan.n_edges;
    if (active_edges == 0) {
        KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_Y, 0, static_cast<size_t>(plan.n_dim) * q * sizeof(TComplex), stream));
        return;
    }

    RtrGpuContext& ctx = ensure_rtr_gpu(plan);

    // Reciprocal displacement-block GPU table ({+d, -d} deduplicated + register-fused warp kernels)
    bool can_grouped = (!near_only && ctx.is_uniform && !plan.bond_shells.empty() && plan.max_lmax <= 16);
    if (can_grouped) {
        can_grouped = ctx.ensure_grouped_recip<TScalar>(plan);
    }
    if (can_grouped) {
        launch_grouped_recip_device<TScalar, TComplex>(ctx, plan, d_X, d_Y, q, transpose, conjugate, stream);
        return;
    }

    // Optional GPU Shell-GEMM path via cuBLAS when BondShell blocks are prebuilt and q is batched
    bool can_shell = (!near_only && !(transpose && conjugate) && q >= 8);
    if (can_shell) {
        can_shell = ctx.ensure_shells<TScalar>(plan);
    }
    if (can_shell && !ctx.shells.empty()) {
        size_t max_shell_work = 0;
        for (const auto& s : ctx.shells) {
            size_t in_sz = static_cast<size_t>(transpose ? s.n_ch_a : s.n_ch_b) * s.m_s * q;
            size_t out_sz = static_cast<size_t>(transpose ? s.n_ch_b : s.n_ch_a) * s.m_s * q;
            max_shell_work = std::max(max_shell_work, in_sz + out_sz);
        }
        if (max_shell_work > 0) {
            KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_Y, 0, static_cast<size_t>(plan.n_dim) * q * sizeof(TComplex), stream));
            TComplex* d_pack_ptr = nullptr;
            DeviceBuf<TComplex> d_pack_tmp;
            cublasHandle_t cublas = nullptr;
            const bool use_pool = cuda_memory_pool_enabled();
            {
                auto& pool = CudaWorkspacePool::instance();
                std::lock_guard<std::mutex> lk(pool.mtx);
                cublas = pool.get_cublas();
                if (use_pool) {
                    d_pack_ptr = reinterpret_cast<TComplex*>(pool.ensure_shell_bytes(max_shell_work * sizeof(TComplex)));
                }
            }
            if (!use_pool) {
                d_pack_tmp.alloc(max_shell_work);
                d_pack_ptr = d_pack_tmp.ptr;
            }

            for (const auto& s : ctx.shells) {
                int m_out = transpose ? s.n_ch_b : s.n_ch_a;
                int k_in = transpose ? s.n_ch_a : s.n_ch_b;
                int n_cols = s.m_s * q;
                size_t in_cnt = static_cast<size_t>(k_in) * n_cols;
                TComplex* d_X_pack = d_pack_ptr;
                TComplex* d_Y_pack = d_pack_ptr + in_cnt;

                const int* src_ptr = transpose ? s.d_tgt_atoms.ptr : s.d_src_atoms.ptr;
                const int* tgt_ptr = transpose ? s.d_src_atoms.ptr : s.d_tgt_atoms.ptr;

                int g_in = static_cast<int>((in_cnt + 255) / 256);
                k_shell_gather_cm<TComplex><<<g_in, 256, 0, stream>>>(
                    s.m_s, k_in, q, ctx.d_atom_off.ptr, src_ptr, d_X, d_X_pack);
                KORRINGA_CUDA_CHECK_LAST();

                cublasOperation_t op_g = transpose ? CUBLAS_OP_N : (conjugate ? CUBLAS_OP_C : CUBLAS_OP_T);
                if constexpr (std::is_same_v<TScalar, float>) {
                    cuComplex one = make_cuComplex(1.0f, 0.0f);
                    cuComplex zero = make_cuComplex(0.0f, 0.0f);
                    KORRINGA_CUBLAS_CHECK(cublasCgemm(
                        cublas, op_g, CUBLAS_OP_N, m_out, n_cols, k_in, &one,
                        reinterpret_cast<const cuComplex*>(s.d_G_f32.ptr), s.n_ch_b,
                        reinterpret_cast<const cuComplex*>(d_X_pack), k_in, &zero,
                        reinterpret_cast<cuComplex*>(d_Y_pack), m_out));
                } else {
                    cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
                    cuDoubleComplex zero = make_cuDoubleComplex(0.0, 0.0);
                    KORRINGA_CUBLAS_CHECK(cublasZgemm(
                        cublas, op_g, CUBLAS_OP_N, m_out, n_cols, k_in, &one,
                        reinterpret_cast<const cuDoubleComplex*>(s.d_G_f64.ptr), s.n_ch_b,
                        reinterpret_cast<const cuDoubleComplex*>(d_X_pack), k_in, &zero,
                        reinterpret_cast<cuDoubleComplex*>(d_Y_pack), m_out));
                }

                size_t out_cnt = static_cast<size_t>(m_out) * n_cols;
                int g_out = static_cast<int>((out_cnt + 255) / 256);
                k_shell_scatter_add_rm<TComplex><<<g_out, 256, 0, stream>>>(
                    s.m_s, m_out, q, ctx.d_atom_off.ptr, tgt_ptr, d_Y_pack, d_Y);
                KORRINGA_CUDA_CHECK_LAST();
            }

            if (ctx.d_leftover_edges.count > 0) {
                int d_stride = math::wigner_d_total_size(plan.max_lmax);
                int gax_stride = gax_size_per_r(plan.max_lmax);
                const TScalar* d_phi = nullptr;
                const TScalar* d_tabs = nullptr;
                const TComplex* d_gax = nullptr;
                if constexpr (std::is_same_v<TScalar, float>) {
                    d_phi = ctx.d_phi_f32.ptr;
                    d_tabs = ctx.d_tables_f32.ptr;
                    d_gax = ctx.d_gax_f32.ptr;
                } else {
                    ctx.ensure_f64(plan);
                    d_phi = ctx.d_phi_f64.ptr;
                    d_tabs = ctx.d_tables_f64.ptr;
                    d_gax = ctx.d_gax_f64.ptr;
                }
                size_t smem = (2ULL * plan.max_n_ch + (2 * plan.max_lmax + 1)) * sizeof(TComplex);
                int n_left = static_cast<int>(ctx.d_leftover_edges.count);
                k_apply_g0_edgelist_atomic<TScalar, TComplex><<<n_left, 128, smem, stream>>>(
                    n_left, plan.max_lmax, plan.max_n_ch, q, d_stride, gax_stride,
                    transpose, conjugate, ctx.d_leftover_edges.ptr,
                    ctx.d_leftover_src.ptr, ctx.d_leftover_tgt.ptr,
                    ctx.d_atom_off.ptr, ctx.d_atom_lmax.ptr,
                    ctx.d_r_idx.ptr, ctx.d_theta_idx.ptr, d_phi, ctx.d_phi_f32.ptr,
                    ctx.d_edge_l_eff.ptr, ctx.d_taper_weights.ptr,
                    d_tabs, d_gax, d_X, d_Y);
                KORRINGA_CUDA_CHECK_LAST();
            }
            if (!use_pool) {
                KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            return;
        }
    }

    const int* row_ptr = nullptr;
    const int* col_idx = nullptr;
    const int* edge_map = nullptr;
    bool use_mv_order = false;
    if (!near_only) {
        if (!transpose) {
            row_ptr = ctx.d_row_ptr.ptr;
            col_idx = ctx.d_col_idx.ptr;
            edge_map = ctx.d_mv_edge_order.ptr;
            use_mv_order = (edge_map != nullptr);
        } else {
            ctx.ensure_rev(plan);
            row_ptr = ctx.d_rev_col_ptr.ptr;
            col_idx = ctx.d_rev_target_a.ptr;
            edge_map = ctx.d_rev_edge_idx.ptr;
        }
    } else {
        ctx.ensure_nn(plan);
        if (!transpose) {
            row_ptr = ctx.d_nn_row_ptr.ptr;
            col_idx = ctx.d_col_idx.ptr;
            edge_map = ctx.d_nn_edge_idx.ptr;
            // d_nn_edge_idx stores edge IDs e indexing d_col_idx[e] (unlike transpose nn_t_col[p])
            use_mv_order = true;
        } else {
            row_ptr = ctx.d_nn_t_row_ptr.ptr;
            col_idx = ctx.d_nn_t_col_idx.ptr;
            edge_map = ctx.d_nn_t_edge_idx.ptr;
        }
    }

    const TScalar* d_phi = nullptr;
    const TScalar* d_tabs = nullptr;
    const TComplex* d_gax = nullptr;
    if constexpr (std::is_same_v<TScalar, float>) {
        d_phi = ctx.d_phi_f32.ptr;
        d_tabs = ctx.d_tables_f32.ptr;
        d_gax = ctx.d_gax_f32.ptr;
    } else {
        ctx.ensure_f64(plan);
        d_phi = ctx.d_phi_f64.ptr;
        d_tabs = ctx.d_tables_f64.ptr;
        d_gax = ctx.d_gax_f64.ptr;
    }

    int d_stride = math::wigner_d_total_size(plan.max_lmax);
    int gax_stride = gax_size_per_r(plan.max_lmax);

    if (plan.max_n_ch <= 256) {
        int bdim = (plan.max_n_ch <= 32) ? 32
                 : ((plan.max_n_ch <= 64) ? 64
                 : ((plan.max_n_ch <= 128) ? 128 : 256));
        int n_ch_stride = (plan.max_n_ch & 1) ? plan.max_n_ch : (plan.max_n_ch + 1);

        auto launch_fast = [&]<int Q_CAP>() {
            int n_qtiles = (q + Q_CAP - 1) / Q_CAP;
            int split = 1;
            if (!near_only && plan.n_atoms * n_qtiles < 256 && active_edges >= plan.n_atoms * 16) {
                int want = 256 / std::max(1, plan.n_atoms * n_qtiles);
                split = std::max(1, std::min(8, want));
                if (split > 1) {
                    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_Y, 0, static_cast<size_t>(plan.n_dim) * q * sizeof(TComplex), stream));
                }
            }
            size_t base_smem = 2ULL * Q_CAP * n_ch_stride * sizeof(TComplex);
            if constexpr (!std::is_same_v<TScalar, float>) {
                base_smem += static_cast<size_t>(2 * plan.max_lmax + 1) * sizeof(TComplex);
            }
            size_t gax_bytes = static_cast<size_t>(gax_stride) * sizeof(TComplex);
            size_t d_bytes = static_cast<size_t>(d_stride) * sizeof(TScalar);
            constexpr size_t kMaxFastSmem = 65536ULL;
            bool cache_gax = (base_smem + gax_bytes <= kMaxFastSmem);
            bool cache_d = cache_gax && (base_smem + gax_bytes + d_bytes <= kMaxFastSmem);
            size_t smem = base_smem + (cache_gax ? gax_bytes : 0ULL) + (cache_d ? d_bytes : 0ULL);

            dim3 grid(plan.n_atoms * split, n_qtiles);
            auto kernel = k_apply_g0_gpu_fast<TScalar, TComplex, Q_CAP>;
            static std::atomic<int> configured_smem{0};
            int need_attr = (smem > 48000) ? static_cast<int>(kMaxFastSmem) : ((smem > 24576) ? 1 : 0);
            if (need_attr > configured_smem.load(std::memory_order_relaxed)) {
                if (need_attr >= 1) {
                    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
                }
                if (need_attr > 1) {
                    KORRINGA_CUDA_CHECK(cudaFuncSetAttribute(
                        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kMaxFastSmem)));
                }
                configured_smem.store(need_attr, std::memory_order_relaxed);
            }
            kernel<<<grid, bdim, smem, stream>>>(
                plan.n_atoms, plan.max_lmax, plan.max_n_ch, n_ch_stride, q, d_stride, gax_stride, split,
                transpose, conjugate, use_mv_order, cache_gax, cache_d,
                ctx.d_atom_off.ptr, ctx.d_atom_lmax.ptr,
                row_ptr, col_idx, edge_map,
                ctx.d_r_idx.ptr, ctx.d_theta_idx.ptr, d_phi, ctx.d_phi_f32.ptr,
                ctx.d_edge_l_eff.ptr, ctx.d_taper_weights.ptr,
                d_tabs, d_gax, d_X, d_Y);
            KORRINGA_CUDA_CHECK_LAST();
        };

        if constexpr (std::is_same_v<TScalar, float>) {
            if (q == 1) launch_fast.template operator()<1>();
            else if (q == 2) launch_fast.template operator()<2>();
            else if (q <= 3) launch_fast.template operator()<3>();
            else if (q == 4) launch_fast.template operator()<4>();
            else if (q == 5) launch_fast.template operator()<5>();
            else if (q <= 6) launch_fast.template operator()<6>();
            else if (q == 7) launch_fast.template operator()<7>();
            else if (q == 10) launch_fast.template operator()<5>();
            else if (q == 14) launch_fast.template operator()<7>();
            else launch_fast.template operator()<8>();
        } else {
            if (q == 1) launch_fast.template operator()<1>();
            else if (q <= 2) launch_fast.template operator()<2>();
            else if (q == 3) launch_fast.template operator()<3>();
            else if (q == 6) launch_fast.template operator()<6>();
            else launch_fast.template operator()<4>();
        }
        return;
    }

    auto launch_tile = [&]<int Q_TILE, int MAX_REG_Y>() {
        size_t smem = (2ULL * plan.max_n_ch * Q_TILE + (2 * plan.max_lmax + 1)) * sizeof(TComplex);
        dim3 grid(plan.n_atoms, (q + Q_TILE - 1) / Q_TILE);
        auto kernel = k_apply_g0_gpu<TScalar, TComplex, Q_TILE, MAX_REG_Y>;
        if (smem > 48000) {
            KORRINGA_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     static_cast<int>(smem)));
        }
        kernel<<<grid, kRtrBlockSize, smem, stream>>>(
            plan.n_atoms, plan.max_lmax, plan.max_n_ch, q, d_stride, gax_stride,
            transpose, conjugate, use_mv_order,
            ctx.d_atom_off.ptr, ctx.d_atom_lmax.ptr,
            row_ptr, col_idx, edge_map,
            ctx.d_r_idx.ptr, ctx.d_theta_idx.ptr, d_phi, ctx.d_phi_f32.ptr,
            ctx.d_edge_l_eff.ptr, ctx.d_taper_weights.ptr,
            d_tabs, d_gax, d_X, d_Y);
        KORRINGA_CUDA_CHECK_LAST();
    };

    if constexpr (std::is_same_v<TScalar, float>) {
        if (plan.max_n_ch <= 784) launch_tile.template operator()<2, 13>();
        else launch_tile.template operator()<1, 16>();
    } else {
        if (plan.max_n_ch <= 361) launch_tile.template operator()<2, 6>();
        else launch_tile.template operator()<1, 16>();
    }
}

template <typename TScalar, typename TComplex>
bool apply_g0_host_typed(const RTRPlan& plan, const TComplex* X, TComplex* Y, int q,
                         bool transpose, bool conjugate) {
    if (!is_available_impl() || q <= 0) return false;
    if (plan.n_atoms == 0 || plan.n_dim == 0) return true;
    size_t sz = static_cast<size_t>(plan.n_dim) * q;
    if (plan.n_edges == 0) {
        std::memset(Y, 0, sz * sizeof(TComplex));
        return true;
    }

    auto& pool = CudaWorkspacePool::instance();
    const bool use_pool = cuda_memory_pool_enabled();
    uint8_t* d_buf = nullptr;
    uint8_t* h_pin = nullptr;
    cudaStream_t stream = nullptr;
    size_t io_bytes = sz * sizeof(TComplex);
    DeviceBuf<uint8_t> d_io_tmp;
    {
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
        if (use_pool) {
            d_buf = pool.ensure_rtr_io_bytes(2 * io_bytes);
            h_pin = (io_bytes <= 64ULL * 1024 * 1024) ? pool.ensure_rtr_pinned_bytes(io_bytes) : nullptr;
        }
    }
    if (!use_pool) {
        d_io_tmp.alloc(2 * io_bytes);
        d_buf = d_io_tmp.ptr;
    }
    TComplex* d_X = reinterpret_cast<TComplex*>(d_buf);
    TComplex* d_Y = d_X + sz;

    if (h_pin) {
        std::memcpy(h_pin, X, io_bytes);
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_X, h_pin, io_bytes, cudaMemcpyHostToDevice, stream));
    } else {
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_X, X, io_bytes, cudaMemcpyHostToDevice, stream));
    }
    launch_apply_g0_device<TScalar, TComplex>(plan, d_X, d_Y, q, transpose, conjugate, false, stream);
    if (h_pin) {
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_pin, d_Y, io_bytes, cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(Y, h_pin, io_bytes);
    } else {
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(Y, d_Y, io_bytes, cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return true;
}

bool apply_g0_host_f64_impl(const RTRPlan& plan, const c64* X, c64* Y, int q,
                            bool transpose, bool conjugate) {
    return apply_g0_host_typed<double, DevC64>(
        plan, reinterpret_cast<const DevC64*>(X), reinterpret_cast<DevC64*>(Y), q, transpose, conjugate);
}

bool apply_g0_host_f32_impl(const RTRPlan& plan, const c32* X, c32* Y, int q,
                            bool transpose, bool conjugate) {
    return apply_g0_host_typed<float, DevC32>(
        plan, reinterpret_cast<const DevC32*>(X), reinterpret_cast<DevC32*>(Y), q, transpose, conjugate);
}

// ============================================================================
// 2B. Damped-Helmholtz FMM GPU Accelerator (Rokhlin PW + Low-Frequency Sph)
//     Greengard & Huang (2002); Rokhlin (1990); Cheng et al. (2006)
// ============================================================================
__host__ __device__ inline constexpr int fmm_axial_ml_offset_dev(int l_max, int m) noexcept {
    if (m == 0) return 0;
    int k = (m > 0) ? m : -m;
    int base = (2 * k - 1) * (l_max + 1) - k * (k - 1);
    return (m > 0) ? base : (base + (l_max - k + 1));
}

template <typename TComplex>
__device__ __forceinline__ TComplex c32_to_tc(const DevC32& z) noexcept {
    if constexpr (std::is_same_v<TComplex, DevC32>) {
        return z;
    } else {
        return DevC64(static_cast<double>(z.re), static_cast<double>(z.im));
    }
}

__device__ __forceinline__ DevC32 pow_i_c32_dev(int p) noexcept {
    switch (p & 3) {
        case 0:  return DevC32(1.0f, 0.0f);
        case 1:  return DevC32(0.0f, 1.0f);
        case 2:  return DevC32(-1.0f, 0.0f);
        default: return DevC32(0.0f, -1.0f);
    }
}

template <typename TComplex>
__device__ __forceinline__ TComplex eval_pw_point_shift(float sx, float sy, float sz,
                                                        float dx, float dy, float dz,
                                                        double k_r, double k_i,
                                                        int sgn, double post_scale) noexcept {
    if constexpr (std::is_same_v<TComplex, DevC64>) {
        double sr = static_cast<double>(sx) * dx + static_cast<double>(sy) * dy +
                    static_cast<double>(sz) * dz;
        double sgn_d = static_cast<double>(sgn);
        double ang = sgn_d * k_r * sr;
        double amp = (k_i != 0.0) ? (post_scale * ::exp(-sgn_d * k_i * sr)) : post_scale;
        double sn = 0.0, cs = 0.0;
        ::sincos(ang, &sn, &cs);
        return DevC64(amp * cs, amp * sn);
    } else {
        float sr = sx * dx + sy * dy + sz * dz;
        float sgn_f = static_cast<float>(sgn);
        float ang = sgn_f * static_cast<float>(k_r) * sr;
        float ps = static_cast<float>(post_scale);
        float amp = (k_i != 0.0) ? (ps * ::expf(-sgn_f * static_cast<float>(k_i) * sr)) : ps;
        float sn = 0.0f, cs = 0.0f;
        ::sincosf(ang, &sn, &cs);
        return DevC32(amp * cs, amp * sn);
    }
}

__global__ void k_conj_copy_f32(size_t n, const DevC32* __restrict__ src, DevC32* __restrict__ dst) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = DevC32(src[i].re, -src[i].im);
}

__global__ void k_conj_copy_f64(size_t n, const DevC64* __restrict__ src, DevC64* __restrict__ dst) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = DevC64(src[i].re, -src[i].im);
}

__global__ void k_conj_accum_f32(size_t n, const DevC32* __restrict__ src, DevC32* __restrict__ dst) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i].re += src[i].re;
        dst[i].im -= src[i].im;
    }
}

__global__ void k_conj_accum_f64(size_t n, const DevC64* __restrict__ src, DevC64* __restrict__ dst) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i].re += src[i].re;
        dst[i].im -= src[i].im;
    }
}

/// Fused GPU P2M_pw / L2P^T kernel (theta-parity y_phi0 -> e^{\pm i m \phi} -> exponential shift).
/// One threadblock owns (leaf box il, symmetric theta pair (it, n_th-1-it), q-column tile).
template <typename TComplex, int QT>
__global__ void k_pw_boxes_from_atoms(int n_leaves,
                                      int n_th,
                                      int n_ph,
                                      int max_lmax,
                                      int y0_stride,
                                      int em_stride,
                                      int q,
                                      double k_r,
                                      double k_i,
                                      int phase_mult,
                                      int shift_sgn,
                                      double post_scale,
                                      const int* __restrict__ d_leaf_bids,
                                      const int* __restrict__ d_atom_begin,
                                      const int* __restrict__ d_atom_end,
                                      const int* __restrict__ d_perm_atoms,
                                      const int* __restrict__ d_atom_lmax,
                                      const int* __restrict__ d_atom_offset,
                                      const float* __restrict__ d_rel_x,
                                      const float* __restrict__ d_rel_y,
                                      const float* __restrict__ d_rel_z,
                                      const float* __restrict__ d_sx,
                                      const float* __restrict__ d_sy,
                                      const float* __restrict__ d_sz,
                                      const float* __restrict__ d_y_phi0,
                                      const DevC32* __restrict__ d_em_tab,
                                      const size_t* __restrict__ d_dst_qoff,
                                      const TComplex* __restrict__ d_X,
                                      TComplex* __restrict__ d_dst_slab) {
    int il = blockIdx.x;
    int it = blockIdx.y;
    int c0 = blockIdx.z * QT;
    int h_th = n_th >> 1;
    if (il >= n_leaves || it >= h_th || c0 >= q) return;

    int q_eff = q - c0;
    if (q_eff > QT) q_eff = QT;

    int bid = d_leaf_bids[il];
    int a0 = d_atom_begin[bid];
    int a1 = d_atom_end[bid];
    if (a0 >= a1) return;

    int it2 = n_th - 1 - it;
    int n_m_max = 2 * max_lmax + 1;
    int tid = threadIdx.x;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_F0 = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_F1 = s_F0 + static_cast<size_t>(n_m_max) * QT;

    TComplex* d_dst_box = d_dst_slab + d_dst_qoff[bid] * q;
    const float* y0_row = d_y_phi0 + static_cast<size_t>(it) * y0_stride;
    const bool use_reg = (n_ph * q_eff <= blockDim.x);
    TComplex acc0(0, 0), acc1(0, 0);

    for (int ia = a0; ia < a1; ++ia) {
        int b = d_perm_atoms[ia];
        int lb = d_atom_lmax[b];
        int n_m = 2 * lb + 1;
        const TComplex* Xb = d_X + static_cast<size_t>(d_atom_offset[b]) * q + c0;

        __syncthreads();
        for (int idx = tid; idx < n_m * q_eff; idx += blockDim.x) {
            int mi = idx / q_eff;
            int ct = idx - mi * q_eff;
            int m = mi - lb;
            int am = (m >= 0) ? m : -m;
            TComplex ev(0, 0), od(0, 0);
            for (int l = am; l <= lb; ++l) {
                int L = l * (l + 1) + m;
                DevC32 ph = pow_i_c32_dev(phase_mult * (l & 3));
                using TS = decltype(ev.re);
                TComplex coef = c32_to_tc<TComplex>(ph) * static_cast<TS>(y0_row[L]);
                TComplex xv = Xb[static_cast<size_t>(L) * q + ct];
                if (((l - am) & 1) == 0) ev += coef * xv;
                else od += coef * xv;
            }
            s_F0[idx] = ev + od;
            s_F1[idx] = ev - od;
        }
        __syncthreads();

        float dx = d_rel_x[b];
        float dy = d_rel_y[b];
        float dz = d_rel_z[b];
        int em_col0 = max_lmax - lb;
        for (int p_idx = tid; p_idx < n_ph * q_eff; p_idx += blockDim.x) {
            int ip = p_idx / q_eff;
            int ct = p_idx - ip * q_eff;
            const DevC32* erow = d_em_tab + static_cast<size_t>(ip) * em_stride + em_col0;
            TComplex s0(0, 0), s1(0, 0);
            for (int mi = 0; mi < n_m; ++mi) {
                TComplex ev = c32_to_tc<TComplex>(erow[mi]);
                size_t fidx = static_cast<size_t>(mi) * q_eff + ct;
                s0 += ev * s_F0[fidx];
                s1 += ev * s_F1[fidx];
            }
            size_t pt0 = static_cast<size_t>(it) * n_ph + ip;
            size_t pt1 = static_cast<size_t>(it2) * n_ph + ip;
            TComplex w0 = eval_pw_point_shift<TComplex>(
                d_sx[pt0], d_sy[pt0], d_sz[pt0], dx, dy, dz, k_r, k_i, shift_sgn, post_scale);
            TComplex w1 = eval_pw_point_shift<TComplex>(
                d_sx[pt1], d_sy[pt1], d_sz[pt1], dx, dy, dz, k_r, k_i, shift_sgn, post_scale);
            if (use_reg) {
                acc0 += w0 * s0;
                acc1 += w1 * s1;
            } else {
                d_dst_box[pt0 * q + c0 + ct] += w0 * s0;
                d_dst_box[pt1 * q + c0 + ct] += w1 * s1;
            }
        }
    }

    if (use_reg && tid < n_ph * q_eff) {
        int ip = tid / q_eff;
        int ct = tid - ip * q_eff;
        size_t pt0 = static_cast<size_t>(it) * n_ph + ip;
        size_t pt1 = static_cast<size_t>(it2) * n_ph + ip;
        d_dst_box[pt0 * q + c0 + ct] += acc0;
        d_dst_box[pt1 * q + c0 + ct] += acc1;
    }
}

/// Fused GPU L2P_pw / P2M^T kernel (shift -> e^{\mp i m \phi}^T -> theta-parity y_phi0 -> atom Y).
/// One threadblock owns (atom a on grid, q-column tile) for deterministic atomic-free reduction.
template <typename TComplex, int QT>
__global__ void k_pw_atoms_from_boxes(int n_atoms_g,
                                      int n_th,
                                      int n_ph,
                                      int max_lmax,
                                      int y0_stride,
                                      int em_stride,
                                      int q,
                                      double k_r,
                                      double k_i,
                                      int phase_mult,
                                      int shift_sgn,
                                      double post_scale,
                                      const int* __restrict__ d_atoms,
                                      const int* __restrict__ d_atom_box,
                                      const int* __restrict__ d_atom_lmax,
                                      const int* __restrict__ d_atom_offset,
                                      const float* __restrict__ d_rel_x,
                                      const float* __restrict__ d_rel_y,
                                      const float* __restrict__ d_rel_z,
                                      const float* __restrict__ d_sx,
                                      const float* __restrict__ d_sy,
                                      const float* __restrict__ d_sz,
                                      const float* __restrict__ d_y_phi0,
                                      const DevC32* __restrict__ d_em_tab,
                                      const size_t* __restrict__ d_src_qoff,
                                      const TComplex* __restrict__ d_src_slab,
                                      TComplex* __restrict__ d_Y) {
    constexpr int IP_TILE = 64;
    int ia = blockIdx.x;
    int c0 = blockIdx.y * QT;
    if (ia >= n_atoms_g || c0 >= q) return;

    int q_eff = q - c0;
    if (q_eff > QT) q_eff = QT;

    int a = d_atoms[ia];
    int aid = d_atom_box[a];
    int la = d_atom_lmax[a];
    int n_ch_a = (la + 1) * (la + 1);
    int n_m = 2 * la + 1;
    int h_th = n_th >> 1;
    int tid = threadIdx.x;

    const TComplex* src_box = d_src_slab + d_src_qoff[aid] * q;
    float dx = d_rel_x[a], dy = d_rel_y[a], dz = d_rel_z[a];
    int em_col0 = max_lmax - la;

    int n_ch_max = (max_lmax + 1) * (max_lmax + 1);
    int n_m_max = 2 * max_lmax + 1;
    extern __shared__ unsigned char smem_raw[];
    TComplex* s_Y = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_G0 = s_Y + static_cast<size_t>(n_ch_max) * QT;
    TComplex* s_G1 = s_G0 + static_cast<size_t>(n_m_max) * QT;
    TComplex* s_S0 = s_G1 + static_cast<size_t>(n_m_max) * QT;
    TComplex* s_S1 = s_S0 + static_cast<size_t>(IP_TILE) * QT;

    for (int idx = tid; idx < n_ch_a * q_eff; idx += blockDim.x) s_Y[idx] = TComplex(0, 0);
    __syncthreads();

    for (int it = 0; it < h_th; ++it) {
        int it2 = n_th - 1 - it;
        TComplex g0_acc(0, 0), g1_acc(0, 0);
        // Handle n_m * q_eff <= blockDim.x directly in registers, loop only when huge
        for (int ip0 = 0; ip0 < n_ph; ip0 += IP_TILE) {
            int n_ip_t = n_ph - ip0;
            if (n_ip_t > IP_TILE) n_ip_t = IP_TILE;
            for (int p_idx = tid; p_idx < n_ip_t * q_eff; p_idx += blockDim.x) {
                int ip_loc = p_idx / q_eff;
                int ct = p_idx - ip_loc * q_eff;
                int ip = ip0 + ip_loc;
                size_t pt0 = static_cast<size_t>(it) * n_ph + ip;
                size_t pt1 = static_cast<size_t>(it2) * n_ph + ip;
                TComplex w0 = eval_pw_point_shift<TComplex>(
                    d_sx[pt0], d_sy[pt0], d_sz[pt0], dx, dy, dz, k_r, k_i, shift_sgn, post_scale);
                TComplex w1 = eval_pw_point_shift<TComplex>(
                    d_sx[pt1], d_sy[pt1], d_sz[pt1], dx, dy, dz, k_r, k_i, shift_sgn, post_scale);
                s_S0[p_idx] = w0 * src_box[pt0 * q + c0 + ct];
                s_S1[p_idx] = w1 * src_box[pt1 * q + c0 + ct];
            }
            __syncthreads();
            if (tid < n_m * q_eff) {
                int mi = tid / q_eff;
                int ct = tid - mi * q_eff;
                for (int k = 0; k < n_ip_t; ++k) {
                    TComplex e = c32_to_tc<TComplex>(
                        d_em_tab[static_cast<size_t>(ip0 + k) * em_stride + em_col0 + mi]);
                    size_t sidx = static_cast<size_t>(k) * q_eff + ct;
                    g0_acc += e * s_S0[sidx];
                    g1_acc += e * s_S1[sidx];
                }
            }
            __syncthreads();
        }
        if (tid < n_m * q_eff) {
            s_G0[tid] = g0_acc + g1_acc;
            s_G1[tid] = g0_acc - g1_acc;
        }
        __syncthreads();

        const float* y0_row = d_y_phi0 + static_cast<size_t>(it) * y0_stride;
        for (int idx = tid; idx < n_ch_a * q_eff; idx += blockDim.x) {
            int L = idx / q_eff;
            int ct = idx - L * q_eff;
            int l = 0, m = 0;
            fast_L_to_lm_dev(L, l, m);
            int am = (m >= 0) ? m : -m;
            TComplex val = (((l - am) & 1) == 0) ? s_G0[(m + la) * q_eff + ct]
                                                 : s_G1[(m + la) * q_eff + ct];
            DevC32 ph = pow_i_c32_dev(phase_mult * (l & 3));
            using TS = decltype(val.re);
            s_Y[idx] += c32_to_tc<TComplex>(ph) * static_cast<TS>(y0_row[L]) * val;
        }
        __syncthreads();
    }

    TComplex* Ya = d_Y + static_cast<size_t>(d_atom_offset[a]) * q + c0;
    for (int idx = tid; idx < n_ch_a * q_eff; idx += blockDim.x) {
        int L = idx / q_eff;
        int ct = idx - L * q_eff;
        Ya[static_cast<size_t>(L) * q + ct] += s_Y[idx];
    }
}

/// Separable PwInterp Forward Stages 1/2/3 & Transpose Stages T1/T2/T3
template <typename TComplex, int QT>
__global__ void k_pw_interp_fwd_s1(int B, int n_th_c, int n_ph_c, int h_ph_c,
                                   int n_m_even, int n_m_odd, int q,
                                   const DevC32* __restrict__ d_E_fwd_even,
                                   const DevC32* __restrict__ d_E_fwd_odd,
                                   const TComplex* __restrict__ d_src_slab,
                                   const size_t* __restrict__ d_src_qoff,
                                   TComplex* __restrict__ d_F_buf) {
    constexpr int J_TILE = 64;
    int b = blockIdx.x;
    int itc = blockIdx.y;
    int c0 = blockIdx.z * QT;
    if (b >= B || itc >= n_th_c || c0 >= q) return;
    int q_eff = q - c0;
    if (q_eff > QT) q_eff = QT;

    int n_m_tot = n_m_even + n_m_odd;
    int tid = threadIdx.x;
    const TComplex* in_row = d_src_slab + d_src_qoff[b] * q + static_cast<size_t>(itc) * n_ph_c * q + c0;
    size_t b_stride = static_cast<size_t>(n_m_tot) * n_th_c * q;
    TComplex* dst_b = d_F_buf + static_cast<size_t>(b) * b_stride;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_xp = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_xm = s_xp + static_cast<size_t>(J_TILE) * QT;

    for (int m_base = 0; m_base < n_m_tot * q_eff; m_base += blockDim.x) {
        int idx = m_base + tid;
        TComplex acc(0, 0);
        int mi_g = (idx < n_m_tot * q_eff) ? (idx / q_eff) : -1;
        int ct = (idx < n_m_tot * q_eff) ? (idx - mi_g * q_eff) : 0;
        for (int j0 = 0; j0 < h_ph_c; j0 += J_TILE) {
            int n_jt = h_ph_c - j0;
            if (n_jt > J_TILE) n_jt = J_TILE;
            for (int p = tid; p < n_jt * q_eff; p += blockDim.x) {
                int jl = p / q_eff;
                int lc = p - jl * q_eff;
                int j = j0 + jl;
                TComplex s0 = in_row[static_cast<size_t>(j) * q + lc];
                TComplex s1 = in_row[static_cast<size_t>(j + h_ph_c) * q + lc];
                s_xp[p] = s0 + s1;
                s_xm[p] = s0 - s1;
            }
            __syncthreads();
            if (mi_g >= 0) {
                bool is_odd = (mi_g >= n_m_even);
                int mi = is_odd ? (mi_g - n_m_even) : mi_g;
                const DevC32* Erow = (is_odd ? d_E_fwd_odd : d_E_fwd_even) +
                                     static_cast<size_t>(mi) * h_ph_c + j0;
                const TComplex* src_smem = is_odd ? s_xm : s_xp;
                for (int jl = 0; jl < n_jt; ++jl) {
                    acc += c32_to_tc<TComplex>(Erow[jl]) * src_smem[static_cast<size_t>(jl) * q_eff + ct];
                }
            }
            __syncthreads();
        }
        if (mi_g >= 0) {
            dst_b[(static_cast<size_t>(mi_g) * n_th_c + itc) * q + c0 + ct] = acc;
        }
    }
}

template <typename TComplex, int QT>
__global__ void k_pw_interp_fwd_s2(int B, int n_th_c, int n_th_f, int h_th_c, int h_th_f,
                                   int n_m_even, int n_m_odd, int q,
                                   const int* __restrict__ d_even_abs_m,
                                   const int* __restrict__ d_odd_abs_m,
                                   const float* __restrict__ d_I_even,
                                   const float* __restrict__ d_I_odd,
                                   const TComplex* __restrict__ d_F_buf,
                                   TComplex* __restrict__ d_G_buf) {
    constexpr int T_TILE = 32;
    int b = blockIdx.x;
    int mi_g = blockIdx.y;
    int c0 = blockIdx.z * QT;
    int n_m_tot = n_m_even + n_m_odd;
    if (b >= B || mi_g >= n_m_tot || c0 >= q) return;
    int q_eff = q - c0;
    if (q_eff > QT) q_eff = QT;

    int tid = threadIdx.x;
    bool is_odd = (mi_g >= n_m_even);
    int am = is_odd ? d_odd_abs_m[mi_g - n_m_even] : d_even_abs_m[mi_g];
    size_t i_stride = static_cast<size_t>(h_th_f) * h_th_c;
    const float* Ie = d_I_even + static_cast<size_t>(am) * i_stride;
    const float* Io = d_I_odd  + static_cast<size_t>(am) * i_stride;

    const TComplex* Fr = d_F_buf +
        (static_cast<size_t>(b) * n_m_tot + mi_g) * n_th_c * q + c0;
    TComplex* Gr = d_G_buf +
        (static_cast<size_t>(b) * n_m_tot + mi_g) * n_th_f * q + c0;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_fp = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_fm = s_fp + static_cast<size_t>(T_TILE) * QT;

    using TS = decltype(s_fp[0].re);
    for (int f_base = 0; f_base < h_th_f * q_eff; f_base += blockDim.x) {
        int idx = f_base + tid;
        TComplex gp(0, 0), gm(0, 0);
        int itf = (idx < h_th_f * q_eff) ? (idx / q_eff) : -1;
        int ct = (idx < h_th_f * q_eff) ? (idx - itf * q_eff) : 0;
        for (int it0 = 0; it0 < h_th_c; it0 += T_TILE) {
            int n_tt = h_th_c - it0;
            if (n_tt > T_TILE) n_tt = T_TILE;
            for (int p = tid; p < n_tt * q_eff; p += blockDim.x) {
                int kl = p / q_eff;
                int lc = p - kl * q_eff;
                int itc = it0 + kl;
                TComplex fa = Fr[static_cast<size_t>(itc) * q + lc];
                TComplex fb = Fr[static_cast<size_t>(n_th_c - 1 - itc) * q + lc];
                s_fp[p] = fa + fb;
                s_fm[p] = fa - fb;
            }
            __syncthreads();
            if (itf >= 0) {
                const float* ie_row = Ie + static_cast<size_t>(itf) * h_th_c + it0;
                const float* io_row = Io + static_cast<size_t>(itf) * h_th_c + it0;
                for (int kl = 0; kl < n_tt; ++kl) {
                    size_t sidx = static_cast<size_t>(kl) * q_eff + ct;
                    gp += s_fp[sidx] * static_cast<TS>(ie_row[kl]);
                    gm += s_fm[sidx] * static_cast<TS>(io_row[kl]);
                }
            }
            __syncthreads();
        }
        if (itf >= 0) {
            Gr[static_cast<size_t>(itf) * q + ct] = gp + gm;
            Gr[static_cast<size_t>(n_th_f - 1 - itf) * q + ct] = gp - gm;
        }
    }
}

template <typename TComplex, int QT>
__global__ void k_pw_interp_fwd_s3(int B, int n_th_f, int n_ph_f, int h_ph_f,
                                   int n_m_even, int n_m_odd, int q, bool accumulate,
                                   const DevC32* __restrict__ d_E_bwd_even,
                                   const DevC32* __restrict__ d_E_bwd_odd,
                                   const TComplex* __restrict__ d_G_buf,
                                   const size_t* __restrict__ d_dst_qoff,
                                   TComplex* __restrict__ d_dst_slab) {
    constexpr int M_TILE = 64;
    int b = blockIdx.x;
    int itf = blockIdx.y;
    int c0 = blockIdx.z * QT;
    if (b >= B || itf >= n_th_f || c0 >= q) return;
    int q_eff = q - c0;
    if (q_eff > QT) q_eff = QT;

    int n_m_tot = n_m_even + n_m_odd;
    int n_m_max = (n_m_even > n_m_odd) ? n_m_even : n_m_odd;
    int tid = threadIdx.x;

    const TComplex* Gb = d_G_buf + static_cast<size_t>(b) * n_m_tot * n_th_f * q + c0;
    TComplex* out_row = d_dst_slab + d_dst_qoff[b] * q + static_cast<size_t>(itf) * n_ph_f * q + c0;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_ge = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_go = s_ge + static_cast<size_t>(M_TILE) * QT;

    for (int j_base = 0; j_base < h_ph_f * q_eff; j_base += blockDim.x) {
        int idx = j_base + tid;
        TComplex yp(0, 0), ym(0, 0);
        int jf = (idx < h_ph_f * q_eff) ? (idx / q_eff) : -1;
        int ct = (idx < h_ph_f * q_eff) ? (idx - jf * q_eff) : 0;
        for (int m0 = 0; m0 < n_m_max; m0 += M_TILE) {
            int n_mt = n_m_max - m0;
            if (n_mt > M_TILE) n_mt = M_TILE;
            for (int p = tid; p < n_mt * q_eff; p += blockDim.x) {
                int ml = p / q_eff;
                int lc = p - ml * q_eff;
                int m = m0 + ml;
                s_ge[p] = (m < n_m_even)
                              ? Gb[(static_cast<size_t>(m) * n_th_f + itf) * q + lc]
                              : TComplex(0, 0);
                s_go[p] = (m < n_m_odd)
                              ? Gb[(static_cast<size_t>(n_m_even + m) * n_th_f + itf) * q + lc]
                              : TComplex(0, 0);
            }
            __syncthreads();
            if (jf >= 0) {
                const DevC32* erow = d_E_bwd_even + static_cast<size_t>(jf) * n_m_even + m0;
                const DevC32* orow = d_E_bwd_odd  + static_cast<size_t>(jf) * n_m_odd  + m0;
                int lim_e = n_m_even - m0;
                if (lim_e > n_mt) lim_e = n_mt;
                int lim_o = n_m_odd - m0;
                if (lim_o > n_mt) lim_o = n_mt;
                for (int ml = 0; ml < lim_e; ++ml) {
                    yp += c32_to_tc<TComplex>(erow[ml]) * s_ge[static_cast<size_t>(ml) * q_eff + ct];
                }
                for (int ml = 0; ml < lim_o; ++ml) {
                    ym += c32_to_tc<TComplex>(orow[ml]) * s_go[static_cast<size_t>(ml) * q_eff + ct];
                }
            }
            __syncthreads();
        }
        if (jf >= 0) {
            size_t d0 = static_cast<size_t>(jf) * q + ct;
            size_t d1 = static_cast<size_t>(jf + h_ph_f) * q + ct;
            if (accumulate) {
                out_row[d0] += yp + ym;
                out_row[d1] += yp - ym;
            } else {
                out_row[d0] = yp + ym;
                out_row[d1] = yp - ym;
            }
        }
    }
}

template <typename TComplex, int QT>
__global__ void k_pw_interp_bwd_s1(int B, int n_th_f, int n_ph_f, int h_ph_f,
                                   int n_m_even, int n_m_odd, int q,
                                   const DevC32* __restrict__ d_E_bwd_even,
                                   const DevC32* __restrict__ d_E_bwd_odd,
                                   const TComplex* __restrict__ d_src_slab,
                                   const size_t* __restrict__ d_src_qoff,
                                   TComplex* __restrict__ d_H_buf) {
    constexpr int J_TILE = 64;
    int b = blockIdx.x;
    int itf = blockIdx.y;
    int c0 = blockIdx.z * QT;
    if (b >= B || itf >= n_th_f || c0 >= q) return;
    int q_eff = q - c0;
    if (q_eff > QT) q_eff = QT;

    int n_m_tot = n_m_even + n_m_odd;
    int tid = threadIdx.x;
    const TComplex* in_row = d_src_slab + d_src_qoff[b] * q + static_cast<size_t>(itf) * n_ph_f * q + c0;
    TComplex* dst_b = d_H_buf + static_cast<size_t>(b) * n_m_tot * n_th_f * q;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_xp = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_xm = s_xp + static_cast<size_t>(J_TILE) * QT;

    for (int m_base = 0; m_base < n_m_tot * q_eff; m_base += blockDim.x) {
        int idx = m_base + tid;
        TComplex acc(0, 0);
        int mi_g = (idx < n_m_tot * q_eff) ? (idx / q_eff) : -1;
        int ct = (idx < n_m_tot * q_eff) ? (idx - mi_g * q_eff) : 0;
        for (int j0 = 0; j0 < h_ph_f; j0 += J_TILE) {
            int n_jt = h_ph_f - j0;
            if (n_jt > J_TILE) n_jt = J_TILE;
            for (int p = tid; p < n_jt * q_eff; p += blockDim.x) {
                int jl = p / q_eff;
                int lc = p - jl * q_eff;
                int jf = j0 + jl;
                TComplex s0 = in_row[static_cast<size_t>(jf) * q + lc];
                TComplex s1 = in_row[static_cast<size_t>(jf + h_ph_f) * q + lc];
                s_xp[p] = s0 + s1;
                s_xm[p] = s0 - s1;
            }
            __syncthreads();
            if (mi_g >= 0) {
                bool is_odd = (mi_g >= n_m_even);
                int mi = is_odd ? (mi_g - n_m_even) : mi_g;
                const DevC32* E_mat = is_odd ? d_E_bwd_odd : d_E_bwd_even;
                int E_stride = is_odd ? n_m_odd : n_m_even;
                const TComplex* src_smem = is_odd ? s_xm : s_xp;
                for (int jl = 0; jl < n_jt; ++jl) {
                    DevC32 ev = E_mat[static_cast<size_t>(j0 + jl) * E_stride + mi];
                    acc += c32_to_tc<TComplex>(ev) * src_smem[static_cast<size_t>(jl) * q_eff + ct];
                }
            }
            __syncthreads();
        }
        if (mi_g >= 0) {
            dst_b[(static_cast<size_t>(mi_g) * n_th_f + itf) * q + c0 + ct] = acc;
        }
    }
}

template <typename TComplex, int QT>
__global__ void k_pw_interp_bwd_s2(int B, int n_th_c, int n_th_f, int h_th_c, int h_th_f,
                                   int n_m_even, int n_m_odd, int q,
                                   const int* __restrict__ d_even_abs_m,
                                   const int* __restrict__ d_odd_abs_m,
                                   const float* __restrict__ d_I_even,
                                   const float* __restrict__ d_I_odd,
                                   const TComplex* __restrict__ d_H_buf,
                                   TComplex* __restrict__ d_K_buf) {
    constexpr int T_TILE = 32;
    int b = blockIdx.x;
    int mi_g = blockIdx.y;
    int c0 = blockIdx.z * QT;
    int n_m_tot = n_m_even + n_m_odd;
    if (b >= B || mi_g >= n_m_tot || c0 >= q) return;
    int q_eff = q - c0;
    if (q_eff > QT) q_eff = QT;

    int tid = threadIdx.x;
    bool is_odd = (mi_g >= n_m_even);
    int am = is_odd ? d_odd_abs_m[mi_g - n_m_even] : d_even_abs_m[mi_g];
    size_t i_stride = static_cast<size_t>(h_th_f) * h_th_c;
    const float* Ie = d_I_even + static_cast<size_t>(am) * i_stride;
    const float* Io = d_I_odd  + static_cast<size_t>(am) * i_stride;

    const TComplex* Hr = d_H_buf +
        (static_cast<size_t>(b) * n_m_tot + mi_g) * n_th_f * q + c0;
    TComplex* Kr = d_K_buf +
        (static_cast<size_t>(b) * n_m_tot + mi_g) * n_th_c * q + c0;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_hp = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_hm = s_hp + static_cast<size_t>(T_TILE) * QT;

    using TS = decltype(s_hp[0].re);
    for (int c_base = 0; c_base < h_th_c * q_eff; c_base += blockDim.x) {
        int idx = c_base + tid;
        TComplex kp(0, 0), km(0, 0);
        int itc = (idx < h_th_c * q_eff) ? (idx / q_eff) : -1;
        int ct = (idx < h_th_c * q_eff) ? (idx - itc * q_eff) : 0;
        for (int it0 = 0; it0 < h_th_f; it0 += T_TILE) {
            int n_tt = h_th_f - it0;
            if (n_tt > T_TILE) n_tt = T_TILE;
            for (int p = tid; p < n_tt * q_eff; p += blockDim.x) {
                int kl = p / q_eff;
                int lc = p - kl * q_eff;
                int itf = it0 + kl;
                TComplex ha = Hr[static_cast<size_t>(itf) * q + lc];
                TComplex hb = Hr[static_cast<size_t>(n_th_f - 1 - itf) * q + lc];
                s_hp[p] = ha + hb;
                s_hm[p] = ha - hb;
            }
            __syncthreads();
            if (itc >= 0) {
                for (int kl = 0; kl < n_tt; ++kl) {
                    size_t i_off = static_cast<size_t>(it0 + kl) * h_th_c + itc;
                    size_t sidx = static_cast<size_t>(kl) * q_eff + ct;
                    kp += s_hp[sidx] * static_cast<TS>(Ie[i_off]);
                    km += s_hm[sidx] * static_cast<TS>(Io[i_off]);
                }
            }
            __syncthreads();
        }
        if (itc >= 0) {
            Kr[static_cast<size_t>(itc) * q + ct] = kp + km;
            Kr[static_cast<size_t>(n_th_c - 1 - itc) * q + ct] = kp - km;
        }
    }
}

template <typename TComplex, int QT>
__global__ void k_pw_interp_bwd_s3(int B, int n_th_c, int n_ph_c, int h_ph_c,
                                   int n_m_even, int n_m_odd, int q, bool accumulate,
                                   const DevC32* __restrict__ d_E_fwd_even,
                                   const DevC32* __restrict__ d_E_fwd_odd,
                                   const TComplex* __restrict__ d_K_buf,
                                   const size_t* __restrict__ d_dst_qoff,
                                   TComplex* __restrict__ d_dst_slab) {
    constexpr int M_TILE = 64;
    int b = blockIdx.x;
    int itc = blockIdx.y;
    int c0 = blockIdx.z * QT;
    if (b >= B || itc >= n_th_c || c0 >= q) return;
    int q_eff = q - c0;
    if (q_eff > QT) q_eff = QT;

    int n_m_tot = n_m_even + n_m_odd;
    int n_m_max = (n_m_even > n_m_odd) ? n_m_even : n_m_odd;
    int tid = threadIdx.x;

    const TComplex* Kb = d_K_buf + static_cast<size_t>(b) * n_m_tot * n_th_c * q + c0;
    TComplex* out_row = d_dst_slab + d_dst_qoff[b] * q + static_cast<size_t>(itc) * n_ph_c * q + c0;

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_ke = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_ko = s_ke + static_cast<size_t>(M_TILE) * QT;

    for (int j_base = 0; j_base < h_ph_c * q_eff; j_base += blockDim.x) {
        int idx = j_base + tid;
        TComplex yp(0, 0), ym(0, 0);
        int jc = (idx < h_ph_c * q_eff) ? (idx / q_eff) : -1;
        int ct = (idx < h_ph_c * q_eff) ? (idx - jc * q_eff) : 0;
        for (int m0 = 0; m0 < n_m_max; m0 += M_TILE) {
            int n_mt = n_m_max - m0;
            if (n_mt > M_TILE) n_mt = M_TILE;
            for (int p = tid; p < n_mt * q_eff; p += blockDim.x) {
                int ml = p / q_eff;
                int lc = p - ml * q_eff;
                int m = m0 + ml;
                s_ke[p] = (m < n_m_even)
                              ? Kb[(static_cast<size_t>(m) * n_th_c + itc) * q + lc]
                              : TComplex(0, 0);
                s_ko[p] = (m < n_m_odd)
                              ? Kb[(static_cast<size_t>(n_m_even + m) * n_th_c + itc) * q + lc]
                              : TComplex(0, 0);
            }
            __syncthreads();
            if (jc >= 0) {
                int lim_e = n_m_even - m0;
                if (lim_e > n_mt) lim_e = n_mt;
                int lim_o = n_m_odd - m0;
                if (lim_o > n_mt) lim_o = n_mt;
                for (int ml = 0; ml < lim_e; ++ml) {
                    DevC32 ev = d_E_fwd_even[static_cast<size_t>(m0 + ml) * h_ph_c + jc];
                    yp += c32_to_tc<TComplex>(ev) * s_ke[static_cast<size_t>(ml) * q_eff + ct];
                }
                for (int ml = 0; ml < lim_o; ++ml) {
                    DevC32 ev = d_E_fwd_odd[static_cast<size_t>(m0 + ml) * h_ph_c + jc];
                    ym += c32_to_tc<TComplex>(ev) * s_ko[static_cast<size_t>(ml) * q_eff + ct];
                }
            }
            __syncthreads();
        }
        if (jc >= 0) {
            size_t d0 = static_cast<size_t>(jc) * q + ct;
            size_t d1 = static_cast<size_t>(jc + h_ph_c) * q + ct;
            if (accumulate) {
                out_row[d0] += yp + ym;
                out_row[d1] += yp - ym;
            } else {
                out_row[d0] = yp + ym;
                out_row[d1] = yp - ym;
            }
        }
    }
}

struct GpuShiftOpItem {
    int parent_box = 0;
    int child_box = 0;
    int interp_idx = -1;
    int shift_table_idx = 0;
    size_t cup_qoff = 0;
};

/// Parent-grouped upward M2M_pw / L2L^T diagonal shift reduction kernel
template <typename TComplex>
__global__ void k_pw_shift_up_parents(int n_parents,
                                      int Q_p,
                                      int q,
                                      const int* __restrict__ d_par_boxes,
                                      const int* __restrict__ d_par_ptr,
                                      const GpuShiftOpItem* __restrict__ d_par_items,
                                      const size_t* __restrict__ d_shift_offsets,
                                      const DevC32* __restrict__ d_shift_tables,
                                      const size_t* __restrict__ d_box_qoff,
                                      const TComplex* __restrict__ d_cup_slab,
                                      TComplex* __restrict__ d_slab) {
    int ip = blockIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(Q_p) * q;
    if (ip >= n_parents || idx >= total) return;

    int pid = d_par_boxes[ip];
    int s0 = d_par_ptr[ip];
    int s1 = d_par_ptr[ip + 1];
    int iq = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(iq) * q);

    TComplex acc(0, 0);
    for (int k = s0; k < s1; ++k) {
        const GpuShiftOpItem sh = d_par_items[k];
        const DevC32* W = d_shift_tables + d_shift_offsets[sh.shift_table_idx];
        const TComplex* src = (sh.interp_idx >= 0)
                                  ? (d_cup_slab + sh.cup_qoff * q)
                                  : (d_slab + d_box_qoff[sh.child_box] * q);
        acc += c32_to_tc<TComplex>(W[iq]) * src[idx];
    }
    d_slab[d_box_qoff[pid] * q + idx] += acc;
    (void)c;
}

/// Top-down L2L_pw / M2M^T diagonal shift kernel (direct += child or into tmp_p)
template <typename TComplex>
__global__ void k_pw_shift_down_mul(int n_shifts,
                                    int Q_p,
                                    int q,
                                    bool to_tmp_overwrite,
                                    const GpuShiftOpItem* __restrict__ d_items,
                                    const size_t* __restrict__ d_shift_offsets,
                                    const DevC32* __restrict__ d_shift_tables,
                                    const size_t* __restrict__ d_box_qoff,
                                    const size_t* __restrict__ d_tmp_qoff,
                                    const TComplex* d_src_slab,
                                    TComplex* d_dst_slab) {
    int is = blockIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(Q_p) * q;
    if (is >= n_shifts || idx >= total) return;

    const GpuShiftOpItem sh = d_items[is];
    int iq = static_cast<int>(idx / q);
    TComplex val = c32_to_tc<TComplex>(d_shift_tables[d_shift_offsets[sh.shift_table_idx] + iq]) *
                   d_src_slab[d_box_qoff[sh.parent_box] * q + idx];
    if (to_tmp_overwrite) {
        d_dst_slab[d_tmp_qoff[is] * q + idx] = val;
    } else {
        d_dst_slab[d_box_qoff[sh.child_box] * q + idx] += val;
    }
}

struct GpuM2LTransGroup {
    int r_id = 0;
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
    int L_pos = -1, L_neg = -1;
};

struct GpuM2LPair {
    int target_box = 0;
    int source_box = 0;
    int tg_id = 0;
    int8_t sign = 1;
};

/// Exact double-precision Legendre strip translation evaluator for !has_T_pw M2L fallback
template <typename TComplex>
__global__ void k_eval_pw_T_strip(int n_act,
                                  int q0,
                                  int cnt,
                                  const int* __restrict__ d_act_tgs,
                                  const GpuM2LTransGroup* __restrict__ d_tgroups,
                                  const float* __restrict__ d_sx,
                                  const float* __restrict__ d_sy,
                                  const float* __restrict__ d_sz,
                                  const float* __restrict__ d_w_unit,
                                  const int* __restrict__ d_coeff_ptr,
                                  const DevC32* __restrict__ d_coeff_vals,
                                  TComplex* __restrict__ d_T_strip) {
    int itg = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (itg >= n_act) return;

    int tg = d_act_tgs[itg];
    const GpuM2LTransGroup g = d_tgroups[tg];
    bool has_p = (g.L_pos >= 0);
    bool has_n = (g.L_neg >= 0);
    if (!has_p && !has_n) return;

    int c0 = d_coeff_ptr[g.r_id];
    int max_nu = d_coeff_ptr[g.r_id + 1] - c0 - 1;
    int L_pos = (g.L_pos > max_nu) ? max_nu : g.L_pos;
    int L_neg = (g.L_neg > max_nu) ? max_nu : g.L_neg;
    int L_min = (has_p && has_n) ? ((L_pos < L_neg) ? L_pos : L_neg) : (has_p ? L_pos : L_neg);
    int L_max = (L_pos > L_neg) ? L_pos : L_neg;

    using TReal = std::conditional_t<std::is_same_v<TComplex, DevC32>, float, double>;
    const DevC32* coeffs = d_coeff_vals + c0;
    constexpr int kCoeffSmemCap = 128;
    __shared__ DevC32 s_c[kCoeffSmemCap];
    __shared__ TReal s_inv[kCoeffSmemCap];
    int tid = threadIdx.x;
    int n_smem = (L_max + 1 < kCoeffSmemCap) ? (L_max + 1) : kCoeffSmemCap;
    if (tid < n_smem) {
        s_c[tid] = coeffs[tid];
        s_inv[tid] = (tid > 0) ? (TReal(1.0) / static_cast<TReal>(tid)) : TReal(0.0);
    }
    __syncthreads();
    if (k >= cnt) return;

    TReal dx = static_cast<TReal>(g.dx);
    TReal dy = static_cast<TReal>(g.dy);
    TReal dz = static_cast<TReal>(g.dz);
    if (!has_p) {
        dx = -dx;
        dy = -dy;
        dz = -dz;
    }

    int iq = q0 + k;
    TReal m = static_cast<TReal>(d_sx[iq]) * dx +
              static_cast<TReal>(d_sy[iq]) * dy +
              static_cast<TReal>(d_sz[iq]) * dz;
    if (m > TReal(1.0)) m = TReal(1.0);
    if (m < TReal(-1.0)) m = TReal(-1.0);

    TReal p0 = TReal(1.0), p1 = m;
    TReal er = static_cast<TReal>(s_c[0].re);
    TReal ei = static_cast<TReal>(s_c[0].im);
    TReal or_ = (L_min >= 1) ? static_cast<TReal>(s_c[1].re) * m : TReal(0.0);
    TReal oi_ = (L_min >= 1) ? static_cast<TReal>(s_c[1].im) * m : TReal(0.0);
    for (int nu = 2; nu <= L_min; ++nu) {
        TReal inv_nu = (nu < kCoeffSmemCap) ? s_inv[nu] : (TReal(1.0) / static_cast<TReal>(nu));
        TReal a = TReal(2.0) - inv_nu;
        TReal b = inv_nu - TReal(1.0);
        TReal p2 = a * m * p1 + b * p0;
        p0 = p1;
        p1 = p2;
        DevC32 c_nu = (nu < kCoeffSmemCap) ? s_c[nu] : coeffs[nu];
        if ((nu & 1) == 0) {
            er += static_cast<TReal>(c_nu.re) * p2;
            ei += static_cast<TReal>(c_nu.im) * p2;
        } else {
            or_ += static_cast<TReal>(c_nu.re) * p2;
            oi_ += static_cast<TReal>(c_nu.im) * p2;
        }
    }
    TReal pr = er + or_, pi = ei + oi_;
    TReal nr = er - or_, ni = ei - oi_;
    for (int nu = L_min + 1; nu <= L_max; ++nu) {
        TReal p2 = m;
        if (nu >= 2) {
            TReal inv_nu = (nu < kCoeffSmemCap) ? s_inv[nu] : (TReal(1.0) / static_cast<TReal>(nu));
            TReal a = TReal(2.0) - inv_nu;
            TReal b = inv_nu - TReal(1.0);
            p2 = a * m * p1 + b * p0;
            p0 = p1;
            p1 = p2;
        }
        DevC32 c_nu = (nu < kCoeffSmemCap) ? s_c[nu] : coeffs[nu];
        if (nu <= L_pos) {
            pr += static_cast<TReal>(c_nu.re) * p2;
            pi += static_cast<TReal>(c_nu.im) * p2;
        } else {
            TReal sgn = (nu & 1) ? TReal(-1.0) : TReal(1.0);
            nr += sgn * static_cast<TReal>(c_nu.re) * p2;
            ni += sgn * static_cast<TReal>(c_nu.im) * p2;
        }
    }

    TReal w = static_cast<TReal>(d_w_unit[iq]);
    using TS = decltype(d_T_strip[0].re);
    TComplex* Tp = d_T_strip + static_cast<size_t>(2 * tg) * cnt;
    TComplex* Tn = d_T_strip + static_cast<size_t>(2 * tg + 1) * cnt;
    if (has_p && has_n) {
        Tp[k] = TComplex(static_cast<TS>(w * pr), static_cast<TS>(w * pi));
        Tn[k] = TComplex(static_cast<TS>(w * nr), static_cast<TS>(w * ni));
    } else if (has_p) {
        Tp[k] = TComplex(static_cast<TS>(w * pr), static_cast<TS>(w * pi));
    } else {
        Tn[k] = TComplex(static_cast<TS>(w * pr), static_cast<TS>(w * pi));
    }
}

/// Coalesced SMEM-batched M2L diagonal accumulation across (iq, c) for both T_pw and strip T_pw
template <typename TComplex, typename TTab>
__global__ void k_pw_m2l_accum(int n_chunk_ias,
                               bool transpose,
                               int Q_f,
                               int q,
                               int q0,
                               int cnt,
                               bool use_precomp_T,
                               const int* __restrict__ d_chunk_ias,
                               const int* __restrict__ d_dst_boxes,
                               const int* __restrict__ d_dst_ptr,
                               const int* __restrict__ d_dst_idx,
                               const GpuM2LPair* __restrict__ d_pairs,
                               const int* __restrict__ d_fine_slot,
                               const int* __restrict__ d_src_slot_by_box,
                               const size_t* __restrict__ d_src_qoff,
                               const size_t* __restrict__ d_dst_qoff,
                               const TTab* __restrict__ d_T_ptr,
                               const TComplex* __restrict__ d_src_slab,
                               const TComplex* __restrict__ d_up_gf,
                               TComplex* __restrict__ d_fine_slab,
                               TComplex* __restrict__ d_dst_slab) {
    constexpr int P_BATCH = 32;
    int ci = blockIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    size_t cnt_q = static_cast<size_t>(cnt) * q;
    if (ci >= n_chunk_ias) return;

    int ia = d_chunk_ias[ci];
    int p0 = d_dst_ptr[ia];
    int p1 = d_dst_ptr[ia + 1];
    if (p0 >= p1) return;

    bool active = (idx < cnt_q);
    int iq_rel = active ? static_cast<int>(idx / q) : 0;
    int c = active ? static_cast<int>(idx - static_cast<size_t>(iq_rel) * q) : 0;
    int iq = q0 + iq_rel;
    size_t src_stride_q = static_cast<size_t>(Q_f) * q;
    size_t elem_off = static_cast<size_t>(iq) * q + c;

    __shared__ const TComplex* s_src_ptrs[P_BATCH];
    __shared__ const TTab* s_t_ptrs[P_BATCH];
    __shared__ int s_n_valid;

    TComplex acc(0, 0);
    bool any_hit = false;
    int tid = threadIdx.x;
    for (int ip_base = p0; ip_base < p1; ip_base += P_BATCH) {
        int n_p = p1 - ip_base;
        if (n_p > P_BATCH) n_p = P_BATCH;
        if (tid < 32) {
            bool ok = false;
            const TComplex* sp = nullptr;
            const TTab* tp = nullptr;
            if (tid < n_p) {
                const GpuM2LPair pr = d_pairs[d_dst_idx[ip_base + tid]];
                int opp = transpose ? pr.target_box : pr.source_box;
                int sslot = d_src_slot_by_box[opp];
                if (sslot != -2) {
                    ok = true;
                    sp = (sslot == -1)
                             ? (d_src_slab + d_src_qoff[opp] * q)
                             : (d_up_gf + static_cast<size_t>(sslot) * src_stride_q);
                    size_t t_slot = static_cast<size_t>(2) * pr.tg_id + (pr.sign < 0 ? 1 : 0);
                    tp = use_precomp_T
                             ? (d_T_ptr + t_slot * Q_f + q0)
                             : (d_T_ptr + t_slot * cnt);
                }
            }
            unsigned mask = __ballot_sync(0xffffffffu, ok);
            if (ok) {
                int slot = __popc(mask & ((1u << tid) - 1u));
                s_src_ptrs[slot] = sp;
                s_t_ptrs[slot] = tp;
            }
            if (tid == 0) s_n_valid = __popc(mask);
        }
        __syncthreads();
        int n_val = s_n_valid;
        if (n_val > 0 && active) {
            any_hit = true;
            for (int k = 0; k < n_val; ++k) {
                TTab t_raw = s_t_ptrs[k][iq_rel];
                TComplex tv;
                if constexpr (std::is_same_v<TTab, TComplex>) {
                    tv = t_raw;
                } else {
                    tv = c32_to_tc<TComplex>(t_raw);
                }
                acc += tv * s_src_ptrs[k][elem_off];
            }
        }
        __syncthreads();
    }

    if (active && any_hit) {
        int fslot = d_fine_slot[ia];
        TComplex* dst_box = (fslot < 0)
                                ? (d_dst_slab + d_dst_qoff[d_dst_boxes[ia]] * q)
                                : (d_fine_slab + static_cast<size_t>(fslot) * src_stride_q);
        dst_box[elem_off] += acc;
    }
}

/// Low-frequency spherical FMM CSR task structs & unified kernel (handles P2M, M2M, M2L, L2L, L2P & Transpose)
struct GpuSphTask {
    int src_idx = 0;
    int16_t out_lmax = 0;
    int16_t in_lmax = 0;
    int r_idx = 0;
    int th_idx = 0;
    float phi = 0.0f;
};

struct GpuSphGroup {
    int dst_idx = 0;
    int task_begin = 0;
    int task_end = 0;
};

template <typename TComplex, int QT>
__global__ void k_sph_apply_csr_tasks(int n_groups,
                                      int q,
                                      int max_out_ch,
                                      int max_in_ch,
                                      int max_rot_l,
                                      int table_lmax,
                                      int d_stride,
                                      int gax_stride,
                                      int box_ch,
                                      bool dst_is_box,
                                      bool src_is_box,
                                      bool transpose,
                                      bool conjugate,
                                      const GpuSphGroup* __restrict__ d_groups,
                                      const GpuSphTask* __restrict__ d_tasks,
                                      const float* __restrict__ d_d_tab,
                                      const DevC32* __restrict__ d_gax_tab,
                                      const int* __restrict__ d_atom_offset,
                                      const TComplex* __restrict__ d_src_base,
                                      TComplex* __restrict__ d_dst_base) {
    int ig = blockIdx.x;
    int c0 = blockIdx.y * QT;
    if (ig >= n_groups || c0 >= q) return;

    int q_eff = q - c0;
    if (q_eff > QT) q_eff = QT;

    const GpuSphGroup grp = d_groups[ig];
    if (grp.task_begin >= grp.task_end) return;

    int tid = threadIdx.x;
    int out_lmax_max = d_tasks[grp.task_begin].out_lmax;
    int out_ch_max = (out_lmax_max + 1) * (out_lmax_max + 1);

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_y = reinterpret_cast<TComplex*>(smem_raw);
    TComplex* s_vbuf = s_y + static_cast<size_t>(max_out_ch) * QT;
    TComplex* s_wbuf = s_vbuf + static_cast<size_t>(max_in_ch) * QT;
    DevC32* s_exp_in = reinterpret_cast<DevC32*>(s_wbuf + static_cast<size_t>(max_out_ch) * QT);
    DevC32* s_exp_out = s_exp_in + (2 * max_rot_l + 1);

    for (int idx = tid; idx < out_ch_max * q_eff; idx += blockDim.x) s_y[idx] = TComplex(0, 0);
    __syncthreads();

    using TS = decltype(s_y[0].re);
    float s_in = (transpose != conjugate) ? -1.0f : 1.0f;
    float s_out = -s_in;

    for (int t = grp.task_begin; t < grp.task_end; ++t) {
        const GpuSphTask tk = d_tasks[t];
        int out_lmax = tk.out_lmax;
        int in_lmax = tk.in_lmax;
        int mu_lim = (out_lmax < in_lmax) ? out_lmax : in_lmax;
        int l_rot = (out_lmax > in_lmax) ? out_lmax : in_lmax;
        int n_ch_in = (in_lmax + 1) * (in_lmax + 1);
        int n_ch_out = (out_lmax + 1) * (out_lmax + 1);

        const float* d_tab = d_d_tab + static_cast<size_t>(tk.th_idx) * d_stride;
        const DevC32* ax_tab = d_gax_tab + static_cast<size_t>(tk.r_idx) * gax_stride;
        const TComplex* X_in = d_src_base +
            static_cast<size_t>(src_is_box ? (tk.src_idx * box_ch) : d_atom_offset[tk.src_idx]) * q + c0;

        for (int idx = tid; idx <= 2 * l_rot; idx += blockDim.x) {
            int m = idx - l_rot;
            float sn = 0.0f, cs = 0.0f;
            ::sincosf(static_cast<float>(m) * tk.phi, &sn, &cs);
            s_exp_in[idx] = DevC32(cs, s_in * sn);
            s_exp_out[idx] = DevC32(cs, s_out * sn);
        }
        __syncthreads();

        // Step 1: Rotate X_in -> s_vbuf[mu_axial_offset, c]
        for (int idx = tid; idx < n_ch_in * q_eff; idx += blockDim.x) {
            int Lin = idx / q_eff;
            int ct = idx - Lin * q_eff;
            int l = 0, mu = 0;
            fast_L_to_lm_dev(Lin, l, mu);
            int am = (mu >= 0) ? mu : -mu;
            if (am <= mu_lim) {
                const float* d_blk = d_tab + wigner_d_offset_dev(l);
                int dim = 2 * l + 1;
                int L0 = l * l;
                int mu_col = mu + l;
                int v_idx = fmm_axial_ml_offset_dev(in_lmax, mu) + (l - am);
                TComplex acc(0, 0);
                for (int m_off = 0; m_off < dim; ++m_off) {
                    int m = m_off - l;
                    TComplex ep = c32_to_tc<TComplex>(s_exp_in[m + l_rot]);
                    TS dv = static_cast<TS>(d_blk[m_off * dim + mu_col]);
                    acc += (X_in[static_cast<size_t>(L0 + m_off) * q + ct] * ep) * dv;
                }
                s_vbuf[static_cast<size_t>(v_idx) * q_eff + ct] = acc;
            }
        }
        __syncthreads();

        // Step 2: Axial G_ax translation -> s_wbuf[L_out, c]
        for (int idx = tid; idx < n_ch_out * q_eff; idx += blockDim.x) {
            int Lout = idx / q_eff;
            int ct = idx - Lout * q_eff;
            int l_dst = 0, mu = 0;
            fast_L_to_lm_dev(Lout, l_dst, mu);
            int am = (mu >= 0) ? mu : -mu;
            TComplex acc(0, 0);
            if (am <= mu_lim) {
                const DevC32* ax_blk = ax_tab + gax_m_offset_dev(table_lmax, am);
                int g_dim = table_lmax - am + 1;
                int v_base = fmm_axial_ml_offset_dev(in_lmax, mu);
                for (int l_src = am; l_src <= in_lmax; ++l_src) {
                    DevC32 aval = transpose
                                      ? ax_blk[(l_src - am) * g_dim + (l_dst - am)]
                                      : ax_blk[(l_dst - am) * g_dim + (l_src - am)];
                    if (conjugate) aval = conj_dev(aval);
                    acc += c32_to_tc<TComplex>(aval) *
                           s_vbuf[static_cast<size_t>(v_base + (l_src - am)) * q_eff + ct];
                }
            }
            s_wbuf[idx] = acc;
        }
        __syncthreads();

        // Step 3: Inverse Wigner-d + exp_out -> s_y
        for (int idx = tid; idx < n_ch_out * q_eff; idx += blockDim.x) {
            int Lout = idx / q_eff;
            int ct = idx - Lout * q_eff;
            int l = 0, m = 0;
            fast_L_to_lm_dev(Lout, l, m);
            const float* d_row = d_tab + wigner_d_offset_dev(l) + (m + l) * (2 * l + 1);
            int L0 = l * l;
            int m_l = (l < mu_lim) ? l : mu_lim;
            TComplex ep = c32_to_tc<TComplex>(s_exp_out[m + l_rot]);
            TComplex acc(0, 0);
            for (int mu = -m_l; mu <= m_l; ++mu) {
                acc += static_cast<TS>(d_row[mu + l]) *
                       s_wbuf[static_cast<size_t>(L0 + mu + l) * q_eff + ct];
            }
            s_y[idx] += ep * acc;
        }
        __syncthreads();
    }

    TComplex* Y_out = d_dst_base +
        static_cast<size_t>(dst_is_box ? (grp.dst_idx * box_ch) : d_atom_offset[grp.dst_idx]) * q + c0;
    for (int idx = tid; idx < out_ch_max * q_eff; idx += blockDim.x) {
        int Lout = idx / q_eff;
        int ct = idx - Lout * q_eff;
        Y_out[static_cast<size_t>(Lout) * q + ct] += s_y[idx];
    }
}

/// Persistent GPU FMM Context attached to FmmPlan::gpu_ctx (freed by release_fmm_gpu_context).
struct CudaFmmContext {
    std::mutex exec_mtx;
    int expected_device_id = 0;
    int n_atoms = 0, n_boxes = 0, n_levels = 0, n_dim = 0;
    int max_lmax = 0, max_p = 0, table_lmax = 0;
    c64 k_tilde{0.0, 0.0};
    bool has_pw = false, has_sph = false;
    size_t pw_M_tot = 0, pw_L_tot = 0;
    int max_grid_Q = 0;

    std::vector<int> box_pw_grid;
    std::vector<int> interp_lookup;
    std::vector<uint8_t> pw_src_box, pw_tgt_box;
    std::vector<size_t> pw_M_off, pw_L_off;

    DeviceBuf<int> d_atom_begin, d_atom_end, d_perm_atoms;
    DeviceBuf<int> d_atom_lmax, d_atom_offset, d_atom_pw_leaf;
    DeviceBuf<float> d_rel_x, d_rel_y, d_rel_z;
    DeviceBuf<size_t> d_pw_M_off, d_pw_L_off;
    DeviceBuf<int> d_pw_t_coeff_ptr;
    DeviceBuf<DevC32> d_pw_t_coeff_vals;

    struct GridDev {
        int level = 0, L = 0, n_th = 0, n_ph = 0, Q = 0;
        int y0_stride = 0, em_stride = 0;
        DeviceBuf<float> d_sx, d_sy, d_sz, d_w_unit, d_y_phi0;
        DeviceBuf<DevC32> d_e_pos, d_e_neg;
        int n_fwd_leaves = 0, n_rev_leaves = 0;
        int n_l2p_atoms = 0, n_p2mt_atoms = 0;
        DeviceBuf<int> d_fwd_leaf_bids, d_rev_leaf_bids;
        DeviceBuf<int> d_l2p_atoms, d_p2mt_atoms;
    };
    std::vector<GridDev> pw_grids;

    struct InterpDev {
        int coarse_grid = -1, fine_grid = -1, L_c = 0;
        int n_th_c = 0, n_ph_c = 0, n_th_f = 0, n_ph_f = 0;
        int h_th_c = 0, h_th_f = 0, h_ph_c = 0, h_ph_f = 0;
        int n_m_even = 0, n_m_odd = 0;
        DeviceBuf<int> d_even_abs_m, d_odd_abs_m;
        DeviceBuf<DevC32> d_E_fwd_even, d_E_fwd_odd, d_E_bwd_even, d_E_bwd_odd;
        DeviceBuf<float> d_I_even, d_I_odd;
    };
    std::vector<InterpDev> pw_interps;

    struct ShiftLevelPlan {
        // Parent chunks (usually 1) for Up (M2M / L2L^T)
        struct UpInterpGrp {
            int interp_idx = -1;
            int n_items = 0;
            DeviceBuf<size_t> d_src_qoff, d_dst_qoff;
        };
        struct UpChunk {
            int Q_p = 0;
            size_t cup_q_tot = 0;
            int n_parents = 0;
            std::vector<UpInterpGrp> interps;
            DeviceBuf<int> d_par_boxes, d_par_ptr;
            DeviceBuf<GpuShiftOpItem> d_par_items;
        };
        std::vector<UpChunk> up_chunks;

        // Direct shifts (same grid) for Down (L2L / M2M^T)
        struct DirectGrp {
            int Q_p = 0;
            int n_items = 0;
            DeviceBuf<GpuShiftOpItem> d_items;
        };
        std::vector<DirectGrp> down_direct;

        // Upsampled shifts for Down (L2L / M2M^T) grouped by interp_idx
        struct DownInterpGrp {
            int interp_idx = -1;
            int Q_p = 0;
            int n_items = 0;
            DeviceBuf<GpuShiftOpItem> d_items;
            DeviceBuf<size_t> d_tmp_qoff, d_dst_qoff;
        };
        std::vector<DownInterpGrp> down_interp;
    };

    struct ShiftSchedDev {
        DeviceBuf<DevC32> d_tables;
        DeviceBuf<size_t> d_offsets;
        std::vector<ShiftLevelPlan> levels; // size max(0, n_levels - 1)
    };
    ShiftSchedDev m2m_sched, l2l_sched;

    struct M2LDirDev {
        int n_act = 0;
        DeviceBuf<int> d_dst_boxes, d_dst_ptr, d_dst_idx;
        std::vector<int> same_ias, fine_ias, up_srcs;
        std::vector<int> src_up_idx; // [n_boxes]

        // Static reusable M2L dispatch tables built once per direction
        DeviceBuf<int> d_same_ias, d_all_neg1_slot, d_native_src_slot;
        struct InterpOffGrp {
            int interp_idx = -1;
            int n_items = 0;
            DeviceBuf<size_t> d_src_qoff, d_dst_qoff;
        };
        struct SameSrcChunk {
            int up_count = 0;
            bool include_native = false;
            bool has_hits = false;
            int n_act_tgs = 0;
            DeviceBuf<int> d_src_slot_by_box;
            DeviceBuf<int> d_act_tgs;
            std::vector<InterpOffGrp> up_interps;
        };
        struct FineTgtChunk {
            int n_fine_c = 0;
            bool has_hits = false;
            int n_act_tgs = 0;
            DeviceBuf<int> d_chunk_ias;
            DeviceBuf<int> d_fine_slot;
            DeviceBuf<int> d_act_tgs;
            std::vector<InterpOffGrp> down_interps;
        };
        size_t prepared_chunk_boxes = 0;
        std::vector<SameSrcChunk> prepared_same_sc;
        std::vector<FineTgtChunk> prepared_fine_tc;
    };

    struct M2LGridDev {
        int g_id = 0, n_tg = 0, Q = 0;
        bool has_T_pw = false;
        std::vector<PwGridM2LHostData::TransGroup> h_tgroups;
        std::vector<PwGridM2LHostData::Pair> h_pairs;
        DeviceBuf<GpuM2LTransGroup> d_tgroups;
        DeviceBuf<GpuM2LPair> d_pairs;
        DeviceBuf<DevC32> d_T_pw;
        M2LDirDev fwd, rev;
        std::vector<int> fwd_boxes_h, fwd_ptr_h, fwd_idx_h;
        std::vector<int> rev_boxes_h, rev_ptr_h, rev_idx_h;
    };
    std::vector<M2LGridDev> pw_m2l;

    // Spherical FMM data
    struct SphStageDev {
        int n_groups = 0;
        int max_out_ch = 0, max_in_ch = 0, max_rot_l = 0;
        DeviceBuf<GpuSphGroup> d_groups;
        DeviceBuf<GpuSphTask> d_tasks;
    };
    struct SphDev {
        int box_ch = 0, max_p = 0, table_lmax = 0;
        int shift_d_stride = 0, shift_j_stride = 0, m2l_d_stride = 0, m2l_g_stride = 0;
        int n_src_slots = 0, n_tgt_slots = 0;
        DeviceBuf<float> d_shift_d, d_m2l_d;
        DeviceBuf<DevC32> d_shift_jax, d_m2l_gax;
        SphStageDev p2m, m2l_fwd, l2p;
        SphStageDev l2p_t, m2l_rev, p2m_t;
        std::vector<SphStageDev> m2m_lev, l2l_lev;
        std::vector<SphStageDev> l2lt_lev, m2mt_lev;
    };
    SphDev sph;

    // Reusable bounded scratch (freed automatically when ~CudaFmmContext runs)
    DeviceBuf<uint8_t> d_M_buf, d_L_buf, d_up_buf;
    DeviceBuf<uint8_t> d_fg0_buf, d_fg1_buf, d_tstrip_buf, d_conj_in_buf, d_conj_out_buf;
    DeviceBuf<size_t> d_tmp_off0, d_tmp_off1;
    DeviceBuf<int> d_act_tgs_buf;

    template <typename T>
    T* ensure_bytes(DeviceBuf<uint8_t>& buf, size_t elems) {
        size_t bytes = elems * sizeof(T);
        if (bytes == 0) return nullptr;
        if (buf.count < bytes) buf.alloc(bytes);
        return reinterpret_cast<T*>(buf.ptr);
    }

    static void build_shift_sched(int n_levels,
                                  const std::vector<PwGridHostData>& grids,
                                  const std::vector<PwChildParentShift>& shifts_in,
                                  const std::vector<size_t>& offsets_in,
                                  const std::vector<c32>& tables_in,
                                  ShiftSchedDev& out) {
        out.d_offsets.upload(offsets_in.data(), offsets_in.size());
        out.d_tables.upload(reinterpret_cast<const DevC32*>(tables_in.data()), tables_in.size());
        if (n_levels < 2) return;
        out.levels.resize(n_levels - 1);

        std::vector<std::vector<PwChildParentShift>> by_lev(n_levels - 1);
        for (const auto& s : shifts_in) {
            if (s.level >= 0 && s.level < n_levels - 1) by_lev[s.level].push_back(s);
        }
        for (int lev = 0; lev < n_levels - 1; ++lev) {
            auto& sl = out.levels[lev];
            const auto& vec = by_lev[lev];
            if (vec.empty()) continue;

            // Group parent-first per parent_grid so each UpChunk shares exact Q_p without host sync
            std::unordered_map<int, int> par_map;
            std::vector<int> par_boxes;
            std::vector<int> par_Q;
            std::vector<std::vector<PwChildParentShift>> par_children;
            for (const auto& s : vec) {
                auto it = par_map.find(s.parent_box);
                int pidx = 0;
                if (it == par_map.end()) {
                    pidx = static_cast<int>(par_boxes.size());
                    par_map[s.parent_box] = pidx;
                    par_boxes.push_back(s.parent_box);
                    par_Q.push_back(grids[s.parent_grid].Q);
                    par_children.emplace_back();
                } else {
                    pidx = it->second;
                }
                par_children[pidx].push_back(s);
            }

            std::vector<size_t> order(par_boxes.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return par_Q[a] < par_Q[b]; });

            const size_t max_cup_q = 2ULL * 1024 * 1024;
            size_t oi0 = 0;
            while (oi0 < order.size()) {
                ShiftLevelPlan::UpChunk chk;
                chk.Q_p = par_Q[order[oi0]];
                size_t cup_q = 0;
                std::vector<int> chk_par_boxes;
                std::vector<int> ptr(1, 0);
                std::vector<GpuShiftOpItem> items;
                std::unordered_map<int, std::pair<std::vector<size_t>, std::vector<size_t>>> by_interp;

                size_t oi1 = oi0;
                while (oi1 < order.size() && par_Q[order[oi1]] == chk.Q_p) {
                    size_t pidx = order[oi1];
                    size_t add_q = 0;
                    for (const auto& s : par_children[pidx]) {
                        if (s.interp_idx >= 0) add_q += static_cast<size_t>(grids[s.parent_grid].Q);
                    }
                    if (oi1 > oi0 && cup_q + add_q > max_cup_q) break;
                    chk.n_parents++;
                    chk_par_boxes.push_back(par_boxes[pidx]);
                    for (const auto& s : par_children[pidx]) {
                        GpuShiftOpItem item{s.parent_box, s.child_box, s.interp_idx, s.shift_table_idx, 0};
                        if (s.interp_idx >= 0) {
                            item.cup_qoff = cup_q;
                            cup_q += static_cast<size_t>(grids[s.parent_grid].Q);
                            by_interp[s.interp_idx].first.push_back(s.child_box);
                            by_interp[s.interp_idx].second.push_back(item.cup_qoff);
                        }
                        items.push_back(item);
                    }
                    ptr.push_back(static_cast<int>(items.size()));
                    ++oi1;
                }
                chk.cup_q_tot = cup_q;
                chk.d_par_boxes.upload(chk_par_boxes.data(), chk.n_parents);
                chk.d_par_ptr.upload(ptr.data(), ptr.size());
                chk.d_par_items.upload(items.data(), items.size());
                for (auto& kv : by_interp) {
                    ShiftLevelPlan::UpInterpGrp g;
                    g.interp_idx = kv.first;
                    g.n_items = static_cast<int>(kv.second.first.size());
                    g.d_src_qoff.upload(kv.second.first.data(), g.n_items);
                    g.d_dst_qoff.upload(kv.second.second.data(), g.n_items);
                    chk.interps.push_back(std::move(g));
                }
                sl.up_chunks.push_back(std::move(chk));
                oi0 = oi1;
            }

            // Build Down direct + upsampled groups
            std::unordered_map<int, std::vector<GpuShiftOpItem>> dir_by_pg;
            std::unordered_map<int, std::vector<GpuShiftOpItem>> int_by_idx;
            for (const auto& s : vec) {
                GpuShiftOpItem item{s.parent_box, s.child_box, s.interp_idx, s.shift_table_idx, 0};
                if (s.interp_idx < 0) dir_by_pg[grids[s.parent_grid].Q].push_back(item);
                else int_by_idx[s.interp_idx].push_back(item);
            }
            for (auto& kv : dir_by_pg) {
                ShiftLevelPlan::DirectGrp g;
                g.Q_p = kv.first;
                g.n_items = static_cast<int>(kv.second.size());
                g.d_items.upload(kv.second.data(), g.n_items);
                sl.down_direct.push_back(std::move(g));
            }
            for (auto& kv : int_by_idx) {
                ShiftLevelPlan::DownInterpGrp g;
                g.interp_idx = kv.first;
                g.Q_p = grids[vec.front().parent_grid].Q;
                for (const auto& s : vec) {
                    if (s.interp_idx == kv.first) { g.Q_p = grids[s.parent_grid].Q; break; }
                }
                g.n_items = static_cast<int>(kv.second.size());
                std::vector<size_t> t_qoff(g.n_items), d_qoff(g.n_items);
                for (int i = 0; i < g.n_items; ++i) {
                    t_qoff[i] = static_cast<size_t>(i) * g.Q_p;
                    d_qoff[i] = kv.second[i].child_box;
                }
                g.d_items.upload(kv.second.data(), g.n_items);
                g.d_tmp_qoff.upload(t_qoff.data(), g.n_items);
                g.d_dst_qoff.upload(d_qoff.data(), g.n_items);
                sl.down_interp.push_back(std::move(g));
            }
        }
    }

    static void resolve_sched_qoffs(const std::vector<size_t>& box_qoff, ShiftSchedDev& sched) {
        for (auto& sl : sched.levels) {
            for (auto& chk : sl.up_chunks) {
                for (auto& g : chk.interps) {
                    std::vector<size_t> box_ids(g.n_items);
                    g.d_src_qoff.download(box_ids.data(), g.n_items);
                    for (int i = 0; i < g.n_items; ++i) box_ids[i] = box_qoff[box_ids[i]];
                    g.d_src_qoff.upload(box_ids.data(), g.n_items);
                }
            }
            for (auto& g : sl.down_interp) {
                std::vector<size_t> box_ids(g.n_items);
                g.d_dst_qoff.download(box_ids.data(), g.n_items);
                for (int i = 0; i < g.n_items; ++i) box_ids[i] = box_qoff[box_ids[i]];
                g.d_dst_qoff.upload(box_ids.data(), g.n_items);
            }
        }
    }

    static void upload_sph_stage(const std::vector<GpuSphGroup>& groups,
                                 const std::vector<GpuSphTask>& tasks,
                                 SphStageDev& out) {
        out.n_groups = static_cast<int>(groups.size());
        out.max_out_ch = 0;
        out.max_in_ch = 0;
        out.max_rot_l = 0;
        if (groups.empty() || tasks.empty()) return;
        for (const auto& t : tasks) {
            int oc = n_channels(t.out_lmax);
            int ic = n_channels(t.in_lmax);
            int rl = std::max<int>(t.out_lmax, t.in_lmax);
            out.max_out_ch = std::max(out.max_out_ch, oc);
            out.max_in_ch = std::max(out.max_in_ch, ic);
            out.max_rot_l = std::max(out.max_rot_l, rl);
        }
        out.d_groups.upload(groups.data(), groups.size());
        out.d_tasks.upload(tasks.data(), tasks.size());
    }

    void init_from_host(const FmmHostTables& tbl) {
        expected_device_id = active_device_id_impl();
        n_atoms = tbl.n_atoms;
        n_boxes = tbl.n_boxes;
        n_levels = tbl.n_levels;
        n_dim = tbl.n_dim;
        max_lmax = tbl.max_lmax;
        max_p = tbl.max_p;
        table_lmax = tbl.table_lmax;
        k_tilde = tbl.k_tilde;
        has_pw = tbl.has_pw;
        has_sph = tbl.has_sph;
        pw_M_tot = tbl.pw_M_tot;
        pw_L_tot = tbl.pw_L_tot;

        box_pw_grid = tbl.box_pw_grid;
        interp_lookup = tbl.interp_lookup;
        pw_src_box = tbl.pw_src_box;
        pw_tgt_box = tbl.pw_tgt_box;
        pw_M_off = tbl.pw_M_off;
        pw_L_off = tbl.pw_L_off;

        d_atom_begin.upload(tbl.atom_begin.data(), tbl.atom_begin.size());
        d_atom_end.upload(tbl.atom_end.data(), tbl.atom_end.size());
        d_perm_atoms.upload(tbl.perm_atoms.data(), tbl.perm_atoms.size());
        d_atom_lmax.upload(tbl.atom_lmax.data(), tbl.atom_lmax.size());
        d_atom_offset.upload(tbl.atom_offset.data(), tbl.atom_offset.size());
        d_atom_pw_leaf.upload(tbl.atom_pw_leaf.data(), tbl.atom_pw_leaf.size());
        d_rel_x.upload(tbl.rel_x.data(), tbl.rel_x.size());
        d_rel_y.upload(tbl.rel_y.data(), tbl.rel_y.size());
        d_rel_z.upload(tbl.rel_z.data(), tbl.rel_z.size());

        if (has_pw) {
            d_pw_M_off.upload(tbl.pw_M_off.data(), tbl.pw_M_off.size());
            d_pw_L_off.upload(tbl.pw_L_off.data(), tbl.pw_L_off.size());
            if (!tbl.pw_t_coeff_ptr.empty()) {
                d_pw_t_coeff_ptr.upload(tbl.pw_t_coeff_ptr.data(), tbl.pw_t_coeff_ptr.size());
            }
            if (!tbl.pw_t_coeff_vals.empty()) {
                d_pw_t_coeff_vals.upload(
                    reinterpret_cast<const DevC32*>(tbl.pw_t_coeff_vals.data()),
                    tbl.pw_t_coeff_vals.size());
            }

            int n_grids = static_cast<int>(tbl.pw_grids.size());
            pw_grids.resize(n_grids);
            std::vector<std::vector<int>> fwd_leaves(n_grids), rev_leaves(n_grids);
            for (int bid : tbl.leaf_boxes) {
                int g = tbl.box_pw_grid[bid];
                if (g < 0 || g >= n_grids) continue;
                if (tbl.pw_src_box[bid]) fwd_leaves[g].push_back(bid);
                if (tbl.pw_tgt_box[bid]) rev_leaves[g].push_back(bid);
            }
            std::vector<std::vector<int>> l2p_atoms(n_grids), p2mt_atoms(n_grids);
            for (int a = 0; a < n_atoms; ++a) {
                int bid = tbl.atom_pw_leaf[a];
                if (bid < 0) continue;
                int g = tbl.box_pw_grid[bid];
                if (g < 0 || g >= n_grids) continue;
                if (tbl.pw_tgt_box[bid]) l2p_atoms[g].push_back(a);
                if (tbl.pw_src_box[bid]) p2mt_atoms[g].push_back(a);
            }

            max_grid_Q = 0;
            for (int gi = 0; gi < n_grids; ++gi) {
                const auto& sg = tbl.pw_grids[gi];
                auto& dg = pw_grids[gi];
                dg.level = sg.level;
                dg.L = sg.L;
                dg.n_th = sg.n_theta;
                dg.n_ph = sg.n_phi;
                dg.Q = sg.Q;
                max_grid_Q = std::max(max_grid_Q, dg.Q);
                dg.y0_stride = sg.y_phi0_stride;
                dg.em_stride = sg.e_m_phi_stride;
                dg.d_sx.upload(sg.sx.data(), sg.sx.size());
                dg.d_sy.upload(sg.sy.data(), sg.sy.size());
                dg.d_sz.upload(sg.sz.data(), sg.sz.size());
                dg.d_w_unit.upload(sg.w_unit.data(), sg.w_unit.size());
                dg.d_y_phi0.upload(sg.y_phi0_f32.data(), sg.y_phi0_f32.size());
                dg.d_e_pos.upload(reinterpret_cast<const DevC32*>(sg.e_pos_m_phi_f32.data()),
                                  sg.e_pos_m_phi_f32.size());
                dg.d_e_neg.upload(reinterpret_cast<const DevC32*>(sg.e_neg_m_phi_f32.data()),
                                  sg.e_neg_m_phi_f32.size());

                dg.n_fwd_leaves = static_cast<int>(fwd_leaves[gi].size());
                dg.n_rev_leaves = static_cast<int>(rev_leaves[gi].size());
                dg.n_l2p_atoms = static_cast<int>(l2p_atoms[gi].size());
                dg.n_p2mt_atoms = static_cast<int>(p2mt_atoms[gi].size());
                dg.d_fwd_leaf_bids.upload(fwd_leaves[gi].data(), dg.n_fwd_leaves);
                dg.d_rev_leaf_bids.upload(rev_leaves[gi].data(), dg.n_rev_leaves);
                dg.d_l2p_atoms.upload(l2p_atoms[gi].data(), dg.n_l2p_atoms);
                dg.d_p2mt_atoms.upload(p2mt_atoms[gi].data(), dg.n_p2mt_atoms);
            }

            pw_interps.resize(tbl.pw_interps.size());
            for (size_t ii = 0; ii < tbl.pw_interps.size(); ++ii) {
                const auto& si = tbl.pw_interps[ii];
                auto& di = pw_interps[ii];
                di.coarse_grid = si.coarse_grid;
                di.fine_grid = si.fine_grid;
                di.L_c = si.L_c;
                di.n_th_c = si.n_th_c;
                di.n_ph_c = si.n_ph_c;
                di.n_th_f = si.n_th_f;
                di.n_ph_f = si.n_ph_f;
                di.h_th_c = si.h_th_c;
                di.h_th_f = si.h_th_f;
                di.h_ph_c = si.h_ph_c;
                di.h_ph_f = si.h_ph_f;
                di.n_m_even = si.n_m_even;
                di.n_m_odd = si.n_m_odd;
                di.d_even_abs_m.upload(si.even_abs_m.data(), si.even_abs_m.size());
                di.d_odd_abs_m.upload(si.odd_abs_m.data(), si.odd_abs_m.size());
                di.d_E_fwd_even.upload(reinterpret_cast<const DevC32*>(si.E_fwd_even_f32.data()),
                                       si.E_fwd_even_f32.size());
                di.d_E_fwd_odd.upload(reinterpret_cast<const DevC32*>(si.E_fwd_odd_f32.data()),
                                      si.E_fwd_odd_f32.size());
                di.d_E_bwd_even.upload(reinterpret_cast<const DevC32*>(si.E_bwd_even_f32.data()),
                                       si.E_bwd_even_f32.size());
                di.d_E_bwd_odd.upload(reinterpret_cast<const DevC32*>(si.E_bwd_odd_f32.data()),
                                      si.E_bwd_odd_f32.size());
                di.d_I_even.upload(si.I_even_f32.data(), si.I_even_f32.size());
                di.d_I_odd.upload(si.I_odd_f32.data(), si.I_odd_f32.size());
            }

            build_shift_sched(n_levels, tbl.pw_grids, tbl.pw_m2m_shifts,
                              tbl.pw_m2m_shift_offsets, tbl.pw_m2m_shift_tables, m2m_sched);
            resolve_sched_qoffs(tbl.pw_M_off, m2m_sched);
            build_shift_sched(n_levels, tbl.pw_grids, tbl.pw_l2l_shifts,
                              tbl.pw_l2l_shift_offsets, tbl.pw_l2l_shift_tables, l2l_sched);
            resolve_sched_qoffs(tbl.pw_L_off, l2l_sched);

            pw_m2l.resize(n_grids);
            for (int gf = 0; gf < n_grids; ++gf) {
                const auto& sm = tbl.pw_grid_m2l[gf];
                auto& dm = pw_m2l[gf];
                dm.g_id = sm.g_id;
                dm.n_tg = sm.n_tg;
                dm.Q = sm.Q;
                dm.has_T_pw = sm.has_T_pw;
                dm.h_tgroups = sm.tgroups;
                dm.h_pairs = sm.pairs;
                if (sm.pairs.empty()) continue;

                std::vector<GpuM2LTransGroup> gt(sm.tgroups.size());
                for (size_t i = 0; i < sm.tgroups.size(); ++i) {
                    gt[i] = {sm.tgroups[i].r_id, sm.tgroups[i].dx, sm.tgroups[i].dy,
                             sm.tgroups[i].dz, sm.tgroups[i].L_pos, sm.tgroups[i].L_neg};
                }
                dm.d_tgroups.upload(gt.data(), gt.size());

                std::vector<GpuM2LPair> gp(sm.pairs.size());
                for (size_t i = 0; i < sm.pairs.size(); ++i) {
                    gp[i] = {sm.pairs[i].target_box, sm.pairs[i].source_box,
                             sm.pairs[i].tg_id, sm.pairs[i].sign};
                }
                dm.d_pairs.upload(gp.data(), gp.size());
                if (sm.has_T_pw && !sm.T_pw.empty()) {
                    dm.d_T_pw.upload(reinterpret_cast<const DevC32*>(sm.T_pw.data()), sm.T_pw.size());
                }

                dm.fwd_boxes_h = sm.fwd_boxes;
                dm.fwd_ptr_h = sm.fwd_ptr;
                dm.fwd_idx_h = sm.fwd_idx;
                dm.rev_boxes_h = sm.rev_boxes;
                dm.rev_ptr_h = sm.rev_ptr;
                dm.rev_idx_h = sm.rev_idx;

                auto init_dir = [&](M2LDirDev& dir, const std::vector<int>& dst_boxes,
                                    const std::vector<int>& dst_ptr, const std::vector<int>& dst_idx,
                                    const std::vector<int>& opp_boxes, const std::vector<int>& opp_ptr) {
                    dir.n_act = static_cast<int>(dst_boxes.size());
                    dir.d_dst_boxes.upload(dst_boxes.data(), dst_boxes.size());
                    dir.d_dst_ptr.upload(dst_ptr.data(), dst_ptr.size());
                    dir.d_dst_idx.upload(dst_idx.data(), dst_idx.size());
                    for (int ia = 0; ia < dir.n_act; ++ia) {
                        if (tbl.box_pw_grid[dst_boxes[ia]] == gf) dir.same_ias.push_back(ia);
                        else dir.fine_ias.push_back(ia);
                    }
                    dir.src_up_idx.assign(n_boxes, -1);
                    for (int ib = 0; ib < static_cast<int>(opp_boxes.size()); ++ib) {
                        int bid = opp_boxes[ib];
                        if (tbl.box_pw_grid[bid] != gf && opp_ptr[ib] < opp_ptr[ib + 1]) {
                            dir.src_up_idx[bid] = static_cast<int>(dir.up_srcs.size());
                            dir.up_srcs.push_back(bid);
                        }
                    }
                    if (!dir.same_ias.empty()) {
                        dir.d_same_ias.upload(dir.same_ias.data(), dir.same_ias.size());
                        std::vector<int> all_neg1(dir.n_act, -1);
                        dir.d_all_neg1_slot.upload(all_neg1.data(), all_neg1.size());
                    }
                    if (!dir.fine_ias.empty()) {
                        std::vector<int> nat_src(n_boxes, -2);
                        for (int bid = 0; bid < n_boxes; ++bid) {
                            if (tbl.box_pw_grid[bid] == gf) nat_src[bid] = -1;
                        }
                        dir.d_native_src_slot.upload(nat_src.data(), nat_src.size());
                    }
                };
                init_dir(dm.fwd, sm.fwd_boxes, sm.fwd_ptr, sm.fwd_idx, sm.rev_boxes, sm.rev_ptr);
                init_dir(dm.rev, sm.rev_boxes, sm.rev_ptr, sm.rev_idx, sm.fwd_boxes, sm.fwd_ptr);
            }
        }

        if (has_sph) {
            sph.max_p = tbl.max_p;
            sph.box_ch = n_channels(tbl.max_p);
            sph.table_lmax = tbl.table_lmax;
            sph.shift_d_stride = math::wigner_d_total_size(tbl.table_lmax);
            sph.shift_j_stride = gax_size_per_r(tbl.table_lmax);
            sph.m2l_d_stride = math::wigner_d_total_size(tbl.max_p);
            sph.m2l_g_stride = gax_size_per_r(tbl.max_p);

            sph.d_shift_d.upload(tbl.shift_d_f32.data(), tbl.shift_d_f32.size());
            sph.d_shift_jax.upload(reinterpret_cast<const DevC32*>(tbl.shift_jax_f32.data()),
                                   tbl.shift_jax_f32.size());
            sph.d_m2l_d.upload(tbl.m2l_d_f32.data(), tbl.m2l_d_f32.size());
            sph.d_m2l_gax.upload(reinterpret_cast<const DevC32*>(tbl.m2l_gax_f32.data()),
                                 tbl.m2l_gax_f32.size());

            std::vector<int> src_slot(n_boxes, -1), tgt_slot(n_boxes, -1);
            for (int b = 0; b < n_boxes; ++b) {
                if (tbl.sph_src_box[b]) src_slot[b] = sph.n_src_slots++;
                if (tbl.sph_tgt_box[b]) tgt_slot[b] = sph.n_tgt_slots++;
            }

            // P2M & L2P^T (leaves -> src/tgt slots)
            {
                std::vector<GpuSphGroup> g_fwd, g_rev;
                std::vector<GpuSphTask> t_fwd, t_rev;
                for (int bid : tbl.leaf_boxes) {
                    if (tbl.sph_src_box[bid]) {
                        int tb = static_cast<int>(t_fwd.size());
                        for (int idx = tbl.atom_begin[bid]; idx < tbl.atom_end[bid]; ++idx) {
                            int b = tbl.perm_atoms[idx];
                            const auto& sh = tbl.p2m_shift[b];
                            t_fwd.push_back({b, static_cast<int16_t>(tbl.box_multipole_p[bid]),
                                             static_cast<int16_t>(tbl.atom_lmax[b]), sh.r_idx,
                                             sh.th_idx, sh.phi});
                        }
                        if (static_cast<int>(t_fwd.size()) > tb) {
                            g_fwd.push_back({src_slot[bid], tb, static_cast<int>(t_fwd.size())});
                        }
                    }
                    if (tbl.sph_tgt_box[bid]) {
                        int tb = static_cast<int>(t_rev.size());
                        for (int idx = tbl.atom_begin[bid]; idx < tbl.atom_end[bid]; ++idx) {
                            int a = tbl.perm_atoms[idx];
                            const auto& sh = tbl.l2p_shift[a];
                            t_rev.push_back({a, static_cast<int16_t>(tbl.box_multipole_p[bid]),
                                             static_cast<int16_t>(tbl.atom_lmax[a]), sh.r_idx,
                                             sh.th_idx, sh.phi});
                        }
                        if (static_cast<int>(t_rev.size()) > tb) {
                            g_rev.push_back({tgt_slot[bid], tb, static_cast<int>(t_rev.size())});
                        }
                    }
                }
                upload_sph_stage(g_fwd, t_fwd, sph.p2m);
                upload_sph_stage(g_rev, t_rev, sph.l2p_t);
            }

            // M2M (lev n_levels-2..0) & L2L^T
            if (n_levels >= 2) {
                sph.m2m_lev.resize(n_levels - 1);
                sph.l2lt_lev.resize(n_levels - 1);
                sph.l2l_lev.resize(n_levels - 1);
                sph.m2mt_lev.resize(n_levels - 1);
                for (int lev = 0; lev < n_levels - 1; ++lev) {
                    int b0 = tbl.level_box_begin[lev];
                    int b1 = tbl.level_box_begin[lev + 1];
                    std::vector<GpuSphGroup> gm2m, gl2lt;
                    std::vector<GpuSphTask> tm2m, tl2lt;
                    for (int pid = b0; pid < b1; ++pid) {
                        if (tbl.sph_src_box[pid]) {
                            int tb = static_cast<int>(tm2m.size());
                            for (int oct = 0; oct < 8; ++oct) {
                                int cid = tbl.box_children[pid * 8 + oct];
                                if (cid < 0 || !tbl.sph_src_box[cid]) continue;
                                const auto& sh = tbl.m2m_shift[cid];
                                tm2m.push_back({src_slot[cid],
                                                static_cast<int16_t>(tbl.box_multipole_p[pid]),
                                                static_cast<int16_t>(tbl.box_multipole_p[cid]),
                                                sh.r_idx, sh.th_idx, sh.phi});
                            }
                            if (static_cast<int>(tm2m.size()) > tb) {
                                gm2m.push_back({src_slot[pid], tb, static_cast<int>(tm2m.size())});
                            }
                        }
                        if (tbl.sph_tgt_box[pid]) {
                            int tb = static_cast<int>(tl2lt.size());
                            for (int oct = 0; oct < 8; ++oct) {
                                int cid = tbl.box_children[pid * 8 + oct];
                                if (cid < 0 || !tbl.sph_tgt_box[cid]) continue;
                                const auto& sh = tbl.l2l_shift[cid];
                                tl2lt.push_back({tgt_slot[cid],
                                                 static_cast<int16_t>(tbl.box_multipole_p[pid]),
                                                 static_cast<int16_t>(tbl.box_multipole_p[cid]),
                                                 sh.r_idx, sh.th_idx, sh.phi});
                            }
                            if (static_cast<int>(tl2lt.size()) > tb) {
                                gl2lt.push_back({tgt_slot[pid], tb, static_cast<int>(tl2lt.size())});
                            }
                        }
                    }
                    upload_sph_stage(gm2m, tm2m, sph.m2m_lev[lev]);
                    upload_sph_stage(gl2lt, tl2lt, sph.l2lt_lev[lev]);
                }

                for (int lev = 1; lev < n_levels; ++lev) {
                    int b0 = tbl.level_box_begin[lev];
                    int b1 = tbl.level_box_begin[lev + 1];
                    std::vector<GpuSphGroup> gl2l, gm2mt;
                    std::vector<GpuSphTask> tl2l, tm2mt;
                    for (int cid = b0; cid < b1; ++cid) {
                        int pid = tbl.box_parent[cid];
                        if (pid < 0) continue;
                        if (tbl.sph_tgt_box[cid] && tbl.sph_tgt_box[pid]) {
                            int tb = static_cast<int>(tl2l.size());
                            const auto& sh = tbl.l2l_shift[cid];
                            tl2l.push_back({tgt_slot[pid],
                                            static_cast<int16_t>(tbl.box_multipole_p[cid]),
                                            static_cast<int16_t>(tbl.box_multipole_p[pid]),
                                            sh.r_idx, sh.th_idx, sh.phi});
                            gl2l.push_back({tgt_slot[cid], tb, static_cast<int>(tl2l.size())});
                        }
                        if (tbl.sph_src_box[cid] && tbl.sph_src_box[pid]) {
                            int tb = static_cast<int>(tm2mt.size());
                            const auto& sh = tbl.m2m_shift[cid];
                            tm2mt.push_back({src_slot[pid],
                                             static_cast<int16_t>(tbl.box_multipole_p[cid]),
                                             static_cast<int16_t>(tbl.box_multipole_p[pid]),
                                             sh.r_idx, sh.th_idx, sh.phi});
                            gm2mt.push_back({src_slot[cid], tb, static_cast<int>(tm2mt.size())});
                        }
                    }
                    upload_sph_stage(gl2l, tl2l, sph.l2l_lev[lev - 1]);
                    upload_sph_stage(gm2mt, tm2mt, sph.m2mt_lev[lev - 1]);
                }
            }

            // Sph M2L forward & reverse
            if (!tbl.sph_m2l_pairs.empty()) {
                std::vector<GpuSphGroup> gf, gr;
                std::vector<GpuSphTask> tf, tr;
                for (int aid = 0; aid < n_boxes; ++aid) {
                    int p0 = tbl.sph_m2l_fwd_ptr[aid];
                    int p1 = tbl.sph_m2l_fwd_ptr[aid + 1];
                    if (p0 >= p1 || tgt_slot[aid] < 0) continue;
                    int tb = static_cast<int>(tf.size());
                    for (int ip = p0; ip < p1; ++ip) {
                        const auto& mp = tbl.sph_m2l_pairs[tbl.sph_m2l_fwd_pair_idx[ip]];
                        tf.push_back({src_slot[mp.source_box],
                                      static_cast<int16_t>(tbl.box_multipole_p[aid]),
                                      static_cast<int16_t>(tbl.box_multipole_p[mp.source_box]),
                                      mp.r_id, mp.theta_id, mp.phi});
                    }
                    gf.push_back({tgt_slot[aid], tb, static_cast<int>(tf.size())});
                }
                for (int bid = 0; bid < n_boxes; ++bid) {
                    int p0 = tbl.sph_m2l_rev_ptr[bid];
                    int p1 = tbl.sph_m2l_rev_ptr[bid + 1];
                    if (p0 >= p1 || src_slot[bid] < 0) continue;
                    int tb = static_cast<int>(tr.size());
                    for (int ip = p0; ip < p1; ++ip) {
                        const auto& mp = tbl.sph_m2l_pairs[tbl.sph_m2l_rev_pair_idx[ip]];
                        tr.push_back({tgt_slot[mp.target_box],
                                      static_cast<int16_t>(tbl.box_multipole_p[bid]),
                                      static_cast<int16_t>(tbl.box_multipole_p[mp.target_box]),
                                      mp.r_id, mp.theta_id, mp.phi});
                    }
                    gr.push_back({src_slot[bid], tb, static_cast<int>(tr.size())});
                }
                upload_sph_stage(gf, tf, sph.m2l_fwd);
                upload_sph_stage(gr, tr, sph.m2l_rev);
            }

            // L2P & P2M^T (box slots -> atoms)
            {
                std::vector<GpuSphGroup> gl2p, gp2mt;
                std::vector<GpuSphTask> tl2p, tp2mt;
                for (int aid : tbl.leaf_boxes) {
                    if (tbl.sph_tgt_box[aid]) {
                        for (int idx = tbl.atom_begin[aid]; idx < tbl.atom_end[aid]; ++idx) {
                            int a = tbl.perm_atoms[idx];
                            const auto& sh = tbl.l2p_shift[a];
                            int tb = static_cast<int>(tl2p.size());
                            tl2p.push_back({tgt_slot[aid],
                                            static_cast<int16_t>(tbl.atom_lmax[a]),
                                            static_cast<int16_t>(tbl.box_multipole_p[aid]),
                                            sh.r_idx, sh.th_idx, sh.phi});
                            gl2p.push_back({a, tb, static_cast<int>(tl2p.size())});
                        }
                    }
                    if (tbl.sph_src_box[aid]) {
                        for (int idx = tbl.atom_begin[aid]; idx < tbl.atom_end[aid]; ++idx) {
                            int b = tbl.perm_atoms[idx];
                            const auto& sh = tbl.p2m_shift[b];
                            int tb = static_cast<int>(tp2mt.size());
                            tp2mt.push_back({src_slot[aid],
                                             static_cast<int16_t>(tbl.atom_lmax[b]),
                                             static_cast<int16_t>(tbl.box_multipole_p[aid]),
                                             sh.r_idx, sh.th_idx, sh.phi});
                            gp2mt.push_back({b, tb, static_cast<int>(tp2mt.size())});
                        }
                    }
                }
                upload_sph_stage(gl2p, tl2p, sph.l2p);
                upload_sph_stage(gp2mt, tp2mt, sph.p2m_t);
            }
        }
    }
};

std::mutex g_fmm_ctx_init_mtx;

void release_fmm_gpu_context_impl(void* gpu_ctx) {
    delete static_cast<CudaFmmContext*>(gpu_ctx);
}

CudaFmmContext& ensure_fmm_gpu(const FmmPlan& plan, const ClusterSpec& cluster) {
    std::lock_guard<std::mutex> lk(g_fmm_ctx_init_mtx);
    auto* ctx = static_cast<CudaFmmContext*>(plan.gpu_ctx);
    const int cur_dev = active_device_id_impl();
    if (ctx != nullptr &&
        ctx->expected_device_id == cur_dev &&
        ctx->n_atoms == plan.n_atoms &&
        ctx->n_dim == plan.n_dim &&
        std::abs(ctx->k_tilde.real() - plan.k_tilde.real()) <= 1e-13 &&
        std::abs(ctx->k_tilde.imag() - plan.k_tilde.imag()) <= 1e-13) {
        return *ctx;
    }
    if (ctx != nullptr) {
        delete ctx;
        plan.gpu_ctx = nullptr;
    }
    FmmHostTables tbl;
    if (!export_fmm_host_tables(plan, cluster, tbl)) {
        throw std::runtime_error("export_fmm_host_tables failed for FmmPlan");
    }
    auto fresh = std::make_unique<CudaFmmContext>();
    fresh->init_from_host(tbl);
    plan.gpu_ctx = fresh.release();
    return *static_cast<CudaFmmContext*>(plan.gpu_ctx);
}

template <typename TComplex>
void launch_pw_interp_batch(CudaFmmContext& ctx,
                            const CudaFmmContext::InterpDev& ip,
                            int B_total,
                            int q,
                            bool transpose_interp,
                            bool accumulate,
                            const TComplex* d_src,
                            const size_t* d_src_qoff,
                            TComplex* d_dst,
                            const size_t* d_dst_qoff,
                            cudaStream_t stream) {
    if (B_total <= 0) return;
    int n_m_tot = ip.n_m_even + ip.n_m_odd;
    size_t max_th = static_cast<size_t>(std::max(ip.n_th_c, ip.n_th_f));
    size_t fg_per_item = static_cast<size_t>(n_m_tot) * max_th * q;
    size_t item_bytes = 2 * fg_per_item * sizeof(TComplex);
    size_t max_buf_bytes = 16ULL * 1024 * 1024;
    int b_cap = std::max(1, static_cast<int>(max_buf_bytes / std::max<size_t>(1, item_bytes)));
    int b_chunk = std::min(B_total, b_cap);

    TComplex* d_fg0 = ctx.ensure_bytes<TComplex>(ctx.d_fg0_buf, static_cast<size_t>(b_chunk) * fg_per_item);
    TComplex* d_fg1 = ctx.ensure_bytes<TComplex>(ctx.d_fg1_buf, static_cast<size_t>(b_chunk) * fg_per_item);

    auto run_qt = [&]<int QT>() {
        int c_tiles = (q + QT - 1) / QT;
        size_t s1_smem = 2ULL * 64 * QT * sizeof(TComplex);
        size_t s2_smem = 2ULL * 32 * QT * sizeof(TComplex);
        size_t s3_smem = 2ULL * 64 * QT * sizeof(TComplex);
        for (int b0 = 0; b0 < B_total; b0 += b_chunk) {
            int bn = std::min(b_chunk, B_total - b0);
            const size_t* so = d_src_qoff + b0;
            const size_t* doff = d_dst_qoff + b0;
            if (!transpose_interp) {
                k_pw_interp_fwd_s1<TComplex, QT><<<dim3(bn, ip.n_th_c, c_tiles), 256, s1_smem, stream>>>(
                    bn, ip.n_th_c, ip.n_ph_c, ip.h_ph_c, ip.n_m_even, ip.n_m_odd, q,
                    ip.d_E_fwd_even.ptr, ip.d_E_fwd_odd.ptr, d_src, so, d_fg0);
                KORRINGA_CUDA_CHECK_LAST();
                k_pw_interp_fwd_s2<TComplex, QT><<<dim3(bn, n_m_tot, c_tiles), 256, s2_smem, stream>>>(
                    bn, ip.n_th_c, ip.n_th_f, ip.h_th_c, ip.h_th_f, ip.n_m_even, ip.n_m_odd, q,
                    ip.d_even_abs_m.ptr, ip.d_odd_abs_m.ptr, ip.d_I_even.ptr, ip.d_I_odd.ptr, d_fg0, d_fg1);
                KORRINGA_CUDA_CHECK_LAST();
                k_pw_interp_fwd_s3<TComplex, QT><<<dim3(bn, ip.n_th_f, c_tiles), 256, s3_smem, stream>>>(
                    bn, ip.n_th_f, ip.n_ph_f, ip.h_ph_f, ip.n_m_even, ip.n_m_odd, q, accumulate,
                    ip.d_E_bwd_even.ptr, ip.d_E_bwd_odd.ptr, d_fg1, doff, d_dst);
                KORRINGA_CUDA_CHECK_LAST();
            } else {
                k_pw_interp_bwd_s1<TComplex, QT><<<dim3(bn, ip.n_th_f, c_tiles), 256, s1_smem, stream>>>(
                    bn, ip.n_th_f, ip.n_ph_f, ip.h_ph_f, ip.n_m_even, ip.n_m_odd, q,
                    ip.d_E_bwd_even.ptr, ip.d_E_bwd_odd.ptr, d_src, so, d_fg0);
                KORRINGA_CUDA_CHECK_LAST();
                k_pw_interp_bwd_s2<TComplex, QT><<<dim3(bn, n_m_tot, c_tiles), 256, s2_smem, stream>>>(
                    bn, ip.n_th_c, ip.n_th_f, ip.h_th_c, ip.h_th_f, ip.n_m_even, ip.n_m_odd, q,
                    ip.d_even_abs_m.ptr, ip.d_odd_abs_m.ptr, ip.d_I_even.ptr, ip.d_I_odd.ptr, d_fg0, d_fg1);
                KORRINGA_CUDA_CHECK_LAST();
                k_pw_interp_bwd_s3<TComplex, QT><<<dim3(bn, ip.n_th_c, c_tiles), 256, s3_smem, stream>>>(
                    bn, ip.n_th_c, ip.n_ph_c, ip.h_ph_c, ip.n_m_even, ip.n_m_odd, q, accumulate,
                    ip.d_E_fwd_even.ptr, ip.d_E_fwd_odd.ptr, d_fg1, doff, d_dst);
                KORRINGA_CUDA_CHECK_LAST();
            }
        }
    };

    if (q >= 4 && sizeof(TComplex) == 8) run_qt.template operator()<4>();
    else if (q >= 2) run_qt.template operator()<2>();
    else run_qt.template operator()<1>();
}

template <typename TComplex>
void run_pw_shift_up_gpu(CudaFmmContext& ctx,
                         const CudaFmmContext::ShiftSchedDev& sched,
                         int q,
                         const size_t* d_box_qoff,
                         TComplex* d_slab,
                         cudaStream_t stream) {
    if (ctx.n_levels < 2 || sched.levels.empty()) return;
    for (int lev = ctx.n_levels - 2; lev >= 0; --lev) {
        const auto& sl = sched.levels[lev];
        for (const auto& chk : sl.up_chunks) {
            if (chk.n_parents <= 0) continue;
            TComplex* d_cup = (chk.cup_q_tot > 0)
                                  ? ctx.ensure_bytes<TComplex>(ctx.d_up_buf, chk.cup_q_tot * q)
                                  : nullptr;
            for (const auto& g : chk.interps) {
                launch_pw_interp_batch<TComplex>(
                    ctx, ctx.pw_interps[g.interp_idx], g.n_items, q, false, false,
                    d_slab, g.d_src_qoff.ptr, d_cup, g.d_dst_qoff.ptr, stream);
            }
            int Q_p = chk.Q_p;
            size_t tot = static_cast<size_t>(Q_p) * q;
            int ny = static_cast<int>((tot + 255) / 256);
            k_pw_shift_up_parents<TComplex><<<dim3(chk.n_parents, ny), 256, 0, stream>>>(
                chk.n_parents, Q_p, q, chk.d_par_boxes.ptr, chk.d_par_ptr.ptr,
                chk.d_par_items.ptr, sched.d_offsets.ptr, sched.d_tables.ptr,
                d_box_qoff, d_cup, d_slab);
            KORRINGA_CUDA_CHECK_LAST();
        }
    }
}

template <typename TComplex>
void run_pw_shift_down_gpu(CudaFmmContext& ctx,
                           const CudaFmmContext::ShiftSchedDev& sched,
                           int q,
                           const size_t* d_box_qoff,
                           TComplex* d_slab,
                           cudaStream_t stream) {
    if (ctx.n_levels < 2 || sched.levels.empty()) return;
    for (int lev = 0; lev + 1 < ctx.n_levels; ++lev) {
        const auto& sl = sched.levels[lev];
        for (const auto& g : sl.down_direct) {
            if (g.n_items <= 0) continue;
            size_t tot = static_cast<size_t>(g.Q_p) * q;
            int ny = static_cast<int>((tot + 255) / 256);
            k_pw_shift_down_mul<TComplex><<<dim3(g.n_items, ny), 256, 0, stream>>>(
                g.n_items, g.Q_p, q, false, g.d_items.ptr, sched.d_offsets.ptr,
                sched.d_tables.ptr, d_box_qoff, nullptr, d_slab, d_slab);
            KORRINGA_CUDA_CHECK_LAST();
        }
        for (const auto& g : sl.down_interp) {
            if (g.n_items <= 0) continue;
            size_t item_q = static_cast<size_t>(g.Q_p) * q;
            size_t max_bytes = 48ULL * 1024 * 1024;
            int cap = std::max(1, static_cast<int>(max_bytes / std::max<size_t>(1, item_q * sizeof(TComplex))));
            int chunk = std::min(g.n_items, cap);
            TComplex* d_tmp = ctx.ensure_bytes<TComplex>(ctx.d_up_buf, static_cast<size_t>(chunk) * item_q);
            size_t tot = item_q;
            int ny = static_cast<int>((tot + 255) / 256);
            for (int i0 = 0; i0 < g.n_items; i0 += chunk) {
                int in_c = std::min(chunk, g.n_items - i0);
                k_pw_shift_down_mul<TComplex><<<dim3(in_c, ny), 256, 0, stream>>>(
                    in_c, g.Q_p, q, true, g.d_items.ptr + i0, sched.d_offsets.ptr,
                    sched.d_tables.ptr, d_box_qoff, g.d_tmp_qoff.ptr, d_slab, d_tmp);
                KORRINGA_CUDA_CHECK_LAST();
                launch_pw_interp_batch<TComplex>(
                    ctx, ctx.pw_interps[g.interp_idx], in_c, q, true, true,
                    d_tmp, g.d_tmp_qoff.ptr, d_slab, g.d_dst_qoff.ptr + i0, stream);
            }
        }
    }
}

template <typename TComplex>
__global__ void k_gather_cols_rm(int N, int q_src, int col0, int qb,
                                 const TComplex* __restrict__ d_src,
                                 TComplex* __restrict__ d_dst) {
    size_t tot = static_cast<size_t>(N) * qb;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int r = static_cast<int>(idx / qb);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * qb);
    d_dst[idx] = d_src[static_cast<size_t>(r) * q_src + col0 + c];
}

template <typename TComplex>
__global__ void k_scatter_add_cols_rm(int N, int q_dst, int col0, int qb,
                                      const TComplex* __restrict__ d_src,
                                      TComplex* __restrict__ d_dst) {
    size_t tot = static_cast<size_t>(N) * qb;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int r = static_cast<int>(idx / qb);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * qb);
    d_dst[static_cast<size_t>(r) * q_dst + col0 + c] += d_src[idx];
}

inline void ensure_pw_m2l_schedule(CudaFmmContext& ctx,
                                   int gf,
                                   CudaFmmContext::M2LGridDev& dm,
                                   CudaFmmContext::M2LDirDev& dir,
                                   bool transpose,
                                   size_t max_chunk_boxes,
                                   const std::vector<size_t>& h_src_qoff,
                                   const std::vector<size_t>& h_dst_qoff) {
    if (dir.prepared_chunk_boxes == max_chunk_boxes) return;
    const auto& Gf = ctx.pw_grids[gf];
    const auto& dst_boxes = transpose ? dm.rev_boxes_h : dm.fwd_boxes_h;
    const auto& dst_ptr   = transpose ? dm.rev_ptr_h   : dm.fwd_ptr_h;
    const auto& dst_idx   = transpose ? dm.rev_idx_h   : dm.fwd_idx_h;
    int n_grids = static_cast<int>(ctx.pw_grids.size());

    dir.prepared_same_sc.clear();
    dir.prepared_fine_tc.clear();

    auto build_tg_list = [&](const std::vector<int>& ias,
                             const std::vector<int>& src_slot_by_box,
                             bool& has_hits_out,
                             std::vector<int>& act_tgs_out) {
        std::vector<uint8_t> tg_used(dm.n_tg, 0);
        has_hits_out = false;
        for (int ia : ias) {
            for (int ip = dst_ptr[ia]; ip < dst_ptr[ia + 1]; ++ip) {
                const auto& pr = dm.h_pairs[dst_idx[ip]];
                int opp = transpose ? pr.target_box : pr.source_box;
                if (src_slot_by_box[opp] != -2) {
                    tg_used[pr.tg_id] = 1;
                    has_hits_out = true;
                }
            }
        }
        act_tgs_out.clear();
        for (int tg = 0; tg < dm.n_tg; ++tg) {
            if (tg_used[tg]) act_tgs_out.push_back(tg);
        }
    };

    // Phase A: native grid target boxes (same_ias) receive from native + upsampled source chunks
    if (!dir.same_ias.empty()) {
        bool has_nat_to_same = false;
        for (int ia : dir.same_ias) {
            for (int ip = dst_ptr[ia]; ip < dst_ptr[ia + 1]; ++ip) {
                const auto& pr = dm.h_pairs[dst_idx[ip]];
                int opp = transpose ? pr.target_box : pr.source_box;
                if (dir.src_up_idx[opp] < 0) { has_nat_to_same = true; break; }
            }
            if (has_nat_to_same) break;
        }
        size_t n_schunks = dir.up_srcs.empty()
                               ? 1
                               : ((dir.up_srcs.size() + max_chunk_boxes - 1) / max_chunk_boxes);
        for (size_t sc = 0; sc < n_schunks; ++sc) {
            size_t s0 = dir.up_srcs.empty() ? 0 : (sc * max_chunk_boxes);
            size_t s1 = dir.up_srcs.empty() ? 0 : std::min(dir.up_srcs.size(), s0 + max_chunk_boxes);
            bool inc_nat = (sc == 0 && has_nat_to_same);

            std::vector<int> src_slot(ctx.n_boxes, -2);
            for (int bid = 0; bid < ctx.n_boxes; ++bid) {
                int su = dir.src_up_idx[bid];
                if (su < 0) {
                    if (inc_nat && ctx.box_pw_grid[bid] == gf) src_slot[bid] = -1;
                } else if (static_cast<size_t>(su) >= s0 && static_cast<size_t>(su) < s1) {
                    src_slot[bid] = su - static_cast<int>(s0);
                }
            }
            bool hits = false;
            std::vector<int> act_tgs;
            build_tg_list(dir.same_ias, src_slot, hits, act_tgs);
            if (!hits) continue;

            CudaFmmContext::M2LDirDev::SameSrcChunk chk;
            chk.up_count = static_cast<int>(s1 - s0);
            chk.include_native = inc_nat;
            chk.has_hits = true;
            chk.d_src_slot_by_box.upload(src_slot.data(), src_slot.size());
            chk.n_act_tgs = static_cast<int>(act_tgs.size());
            if (!act_tgs.empty()) chk.d_act_tgs.upload(act_tgs.data(), act_tgs.size());

            if (chk.up_count > 0) {
                std::unordered_map<int, std::pair<std::vector<size_t>, std::vector<size_t>>> by_ip;
                for (int iu = 0; iu < chk.up_count; ++iu) {
                    int bid = dir.up_srcs[s0 + iu];
                    int gb = ctx.box_pw_grid[bid];
                    int iidx = ctx.interp_lookup[static_cast<size_t>(gb) * n_grids + gf];
                    by_ip[iidx].first.push_back(h_src_qoff[bid]);
                    by_ip[iidx].second.push_back(static_cast<size_t>(iu) * Gf.Q);
                }
                for (const auto& kv : by_ip) {
                    CudaFmmContext::M2LDirDev::InterpOffGrp og;
                    og.interp_idx = kv.first;
                    og.n_items = static_cast<int>(kv.second.first.size());
                    og.d_src_qoff.upload(kv.second.first.data(), og.n_items);
                    og.d_dst_qoff.upload(kv.second.second.data(), og.n_items);
                    chk.up_interps.push_back(std::move(og));
                }
            }
            dir.prepared_same_sc.push_back(std::move(chk));
        }
    }

    // Phase B: coarse targets upsampled on gf (fine_ias) ONLY receive from native gf sources
    if (!dir.fine_ias.empty()) {
        std::vector<int> nat_src(ctx.n_boxes, -2);
        for (int bid = 0; bid < ctx.n_boxes; ++bid) {
            if (ctx.box_pw_grid[bid] == gf) nat_src[bid] = -1;
        }
        size_t n_tchunks = (dir.fine_ias.size() + max_chunk_boxes - 1) / max_chunk_boxes;
        for (size_t tc = 0; tc < n_tchunks; ++tc) {
            size_t t0 = tc * max_chunk_boxes;
            size_t t1 = std::min(dir.fine_ias.size(), t0 + max_chunk_boxes);
            int n_fine_c = static_cast<int>(t1 - t0);

            std::vector<int> chunk_ias(n_fine_c);
            std::vector<int> fine_slot(dir.n_act, -1);
            for (int k = 0; k < n_fine_c; ++k) {
                int ia = dir.fine_ias[t0 + k];
                chunk_ias[k] = ia;
                fine_slot[ia] = k;
            }
            bool hits = false;
            std::vector<int> act_tgs;
            build_tg_list(chunk_ias, nat_src, hits, act_tgs);
            if (!hits) continue;

            CudaFmmContext::M2LDirDev::FineTgtChunk chk;
            chk.n_fine_c = n_fine_c;
            chk.has_hits = true;
            chk.d_chunk_ias.upload(chunk_ias.data(), chunk_ias.size());
            chk.d_fine_slot.upload(fine_slot.data(), fine_slot.size());
            chk.n_act_tgs = static_cast<int>(act_tgs.size());
            if (!act_tgs.empty()) chk.d_act_tgs.upload(act_tgs.data(), act_tgs.size());

            std::unordered_map<int, std::pair<std::vector<size_t>, std::vector<size_t>>> down_by_ip;
            for (int k = 0; k < n_fine_c; ++k) {
                int dst_box = dst_boxes[chunk_ias[k]];
                int gd = ctx.box_pw_grid[dst_box];
                int iidx = ctx.interp_lookup[static_cast<size_t>(gd) * n_grids + gf];
                down_by_ip[iidx].first.push_back(static_cast<size_t>(k) * Gf.Q);
                down_by_ip[iidx].second.push_back(h_dst_qoff[dst_box]);
            }
            for (const auto& kv : down_by_ip) {
                CudaFmmContext::M2LDirDev::InterpOffGrp og;
                og.interp_idx = kv.first;
                og.n_items = static_cast<int>(kv.second.first.size());
                og.d_src_qoff.upload(kv.second.first.data(), og.n_items);
                og.d_dst_qoff.upload(kv.second.second.data(), og.n_items);
                chk.down_interps.push_back(std::move(og));
            }
            dir.prepared_fine_tc.push_back(std::move(chk));
        }
    }

    dir.prepared_chunk_boxes = max_chunk_boxes;
}

template <typename TComplex>
void run_pw_m2l_gpu(CudaFmmContext& ctx,
                    int q,
                    bool transpose,
                    const size_t* d_src_qoff,
                    const std::vector<size_t>& h_src_qoff,
                    const TComplex* d_src_slab,
                    const size_t* d_dst_qoff,
                    const std::vector<size_t>& h_dst_qoff,
                    TComplex* d_dst_slab,
                    cudaStream_t stream) {
    int n_grids = static_cast<int>(ctx.pw_grids.size());
    size_t chunk_budget = (q == 1) ? (128ULL * 1024 * 1024) : (64ULL * 1024 * 1024);

    for (int gf = 0; gf < n_grids; ++gf) {
        auto& dm = ctx.pw_m2l[gf];
        if (dm.h_pairs.empty()) continue;
        const auto& Gf = ctx.pw_grids[gf];
        auto& dir = transpose ? dm.rev : dm.fwd;

        size_t box_q = static_cast<size_t>(Gf.Q) * q;
        size_t box_bytes = box_q * sizeof(TComplex);
        size_t max_chunk_boxes = std::max<size_t>(8, chunk_budget / std::max<size_t>(1, box_bytes));

        ensure_pw_m2l_schedule(ctx, gf, dm, dir, transpose, max_chunk_boxes, h_src_qoff, h_dst_qoff);

        bool use_precomp_T = dm.has_T_pw && (dm.d_T_pw.ptr != nullptr);
        int B_q = use_precomp_T
                      ? Gf.Q
                      : std::clamp(static_cast<int>((32ULL * 1024 * 1024) /
                                                    (std::max(1, dm.n_tg) * 2ULL * sizeof(TComplex))),
                                   64, 4096);
        TComplex* d_T_strip = (!use_precomp_T)
                                  ? ctx.ensure_bytes<TComplex>(ctx.d_tstrip_buf,
                                                               static_cast<size_t>(2) * dm.n_tg * B_q)
                                  : nullptr;

        auto launch_m2l_q0_loop = [&](int n_ias, const int* d_ias, const int* d_fslot,
                                      const int* d_sslot, int n_act_tgs, const int* d_act_tgs,
                                      TComplex* d_up_gf, TComplex* d_fine) {
            for (int q0 = 0; q0 < Gf.Q; q0 += B_q) {
                int cnt = std::min(B_q, Gf.Q - q0);
                if (!use_precomp_T && n_act_tgs > 0) {
                    k_eval_pw_T_strip<TComplex><<<dim3((cnt + 127) / 128, n_act_tgs), 128, 0, stream>>>(
                        n_act_tgs, q0, cnt, d_act_tgs, dm.d_tgroups.ptr, Gf.d_sx.ptr,
                        Gf.d_sy.ptr, Gf.d_sz.ptr, Gf.d_w_unit.ptr, ctx.d_pw_t_coeff_ptr.ptr,
                        ctx.d_pw_t_coeff_vals.ptr, d_T_strip);
                    KORRINGA_CUDA_CHECK_LAST();
                }
                int ny = static_cast<int>((static_cast<size_t>(cnt) * q + 255) / 256);
                if (use_precomp_T) {
                    k_pw_m2l_accum<TComplex, DevC32><<<dim3(n_ias, ny), 256, 0, stream>>>(
                        n_ias, transpose, Gf.Q, q, q0, cnt, true,
                        d_ias, dir.d_dst_boxes.ptr, dir.d_dst_ptr.ptr, dir.d_dst_idx.ptr,
                        dm.d_pairs.ptr, d_fslot, d_sslot,
                        d_src_qoff, d_dst_qoff, dm.d_T_pw.ptr, d_src_slab, d_up_gf, d_fine, d_dst_slab);
                } else {
                    k_pw_m2l_accum<TComplex, TComplex><<<dim3(n_ias, ny), 256, 0, stream>>>(
                        n_ias, transpose, Gf.Q, q, q0, cnt, false,
                        d_ias, dir.d_dst_boxes.ptr, dir.d_dst_ptr.ptr, dir.d_dst_idx.ptr,
                        dm.d_pairs.ptr, d_fslot, d_sslot,
                        d_src_qoff, d_dst_qoff, d_T_strip, d_src_slab, d_up_gf, d_fine, d_dst_slab);
                }
                KORRINGA_CUDA_CHECK_LAST();
            }
        };

        // Phase A: same-grid target boxes
        for (const auto& chk : dir.prepared_same_sc) {
            if (!chk.has_hits) continue;
            TComplex* d_up_gf = nullptr;
            if (chk.up_count > 0) {
                d_up_gf = ctx.ensure_bytes<TComplex>(ctx.d_up_buf, static_cast<size_t>(chk.up_count) * box_q);
                for (const auto& og : chk.up_interps) {
                    launch_pw_interp_batch<TComplex>(
                        ctx, ctx.pw_interps[og.interp_idx], og.n_items, q, false, false,
                        d_src_slab, og.d_src_qoff.ptr, d_up_gf, og.d_dst_qoff.ptr, stream);
                }
            }
            launch_m2l_q0_loop(static_cast<int>(dir.same_ias.size()), dir.d_same_ias.ptr,
                               dir.d_all_neg1_slot.ptr, chk.d_src_slot_by_box.ptr,
                               chk.n_act_tgs, chk.d_act_tgs.ptr, d_up_gf, nullptr);
        }

        // Phase B: fine targets (native sources only); reuse d_up_buf since Phase A is complete
        for (const auto& chk : dir.prepared_fine_tc) {
            if (!chk.has_hits) continue;
            TComplex* d_fine = ctx.ensure_bytes<TComplex>(ctx.d_up_buf, static_cast<size_t>(chk.n_fine_c) * box_q);
            KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_fine, 0, static_cast<size_t>(chk.n_fine_c) * box_bytes, stream));
            launch_m2l_q0_loop(chk.n_fine_c, chk.d_chunk_ias.ptr,
                               chk.d_fine_slot.ptr, dir.d_native_src_slot.ptr,
                               chk.n_act_tgs, chk.d_act_tgs.ptr, nullptr, d_fine);
            for (const auto& og : chk.down_interps) {
                launch_pw_interp_batch<TComplex>(
                    ctx, ctx.pw_interps[og.interp_idx], og.n_items, q, true, true,
                    d_fine, og.d_src_qoff.ptr, d_dst_slab, og.d_dst_qoff.ptr, stream);
            }
        }
    }
}

template <typename TComplex>
void launch_pw_unconjugated_core(CudaFmmContext& ctx,
                                 const TComplex* d_X,
                                 TComplex* d_Y,
                                 int q,
                                 bool transpose,
                                 cudaStream_t stream) {
    size_t M_tot = ctx.pw_M_tot * q;
    size_t L_tot = ctx.pw_L_tot * q;
    TComplex* d_M = (M_tot > 0) ? ctx.ensure_bytes<TComplex>(ctx.d_M_buf, M_tot) : nullptr;
    TComplex* d_L = (L_tot > 0) ? ctx.ensure_bytes<TComplex>(ctx.d_L_buf, L_tot) : nullptr;
    double kr = ctx.k_tilde.real();
    double ki = ctx.k_tilde.imag();

    auto run_boxes_from_atoms = [&](int n_leaves, const int* d_bids, const auto& g,
                                    int phase_mult, int shift_sgn, double post_scale,
                                    const DevC32* d_em, const size_t* d_qoff, TComplex* d_slab) {
        if (n_leaves <= 0) return;
        int h_th = g.n_th >> 1;
        int n_m_max = 2 * ctx.max_lmax + 1;
        auto go = [&]<int QT>() {
            int c_tiles = (q + QT - 1) / QT;
            size_t smem = 2ULL * n_m_max * QT * sizeof(TComplex);
            k_pw_boxes_from_atoms<TComplex, QT><<<dim3(n_leaves, h_th, c_tiles), 256, smem, stream>>>(
                n_leaves, g.n_th, g.n_ph, ctx.max_lmax, g.y0_stride, g.em_stride, q, kr, ki,
                phase_mult, shift_sgn, post_scale, d_bids, ctx.d_atom_begin.ptr, ctx.d_atom_end.ptr,
                ctx.d_perm_atoms.ptr, ctx.d_atom_lmax.ptr, ctx.d_atom_offset.ptr, ctx.d_rel_x.ptr,
                ctx.d_rel_y.ptr, ctx.d_rel_z.ptr, g.d_sx.ptr, g.d_sy.ptr, g.d_sz.ptr,
                g.d_y_phi0.ptr, d_em, d_qoff, d_X, d_slab);
            KORRINGA_CUDA_CHECK_LAST();
        };
        if (q >= 4 && n_m_max <= 15 && sizeof(TComplex) == 8) go.template operator()<4>();
        else if (q >= 2 && n_m_max <= 31) go.template operator()<2>();
        else go.template operator()<1>();
    };

    auto run_atoms_from_boxes = [&](int n_at_g, const int* d_atoms, const auto& g,
                                    int phase_mult, int shift_sgn, double post_scale,
                                    const DevC32* d_em, const size_t* d_qoff, const TComplex* d_slab) {
        if (n_at_g <= 0) return;
        int n_ch_max = (ctx.max_lmax + 1) * (ctx.max_lmax + 1);
        int n_m_max = 2 * ctx.max_lmax + 1;
        auto go = [&]<int QT>() {
            int c_tiles = (q + QT - 1) / QT;
            size_t smem = (static_cast<size_t>(n_ch_max) + 2ULL * n_m_max + 2ULL * 64) * QT * sizeof(TComplex);
            k_pw_atoms_from_boxes<TComplex, QT><<<dim3(n_at_g, c_tiles), 256, smem, stream>>>(
                n_at_g, g.n_th, g.n_ph, ctx.max_lmax, g.y0_stride, g.em_stride, q, kr, ki,
                phase_mult, shift_sgn, post_scale, d_atoms, ctx.d_atom_pw_leaf.ptr,
                ctx.d_atom_lmax.ptr, ctx.d_atom_offset.ptr, ctx.d_rel_x.ptr, ctx.d_rel_y.ptr,
                ctx.d_rel_z.ptr, g.d_sx.ptr, g.d_sy.ptr, g.d_sz.ptr, g.d_y_phi0.ptr, d_em,
                d_qoff, d_slab, d_Y);
            KORRINGA_CUDA_CHECK_LAST();
        };
        if (q >= 4 && n_ch_max <= 36 && sizeof(TComplex) == 8) go.template operator()<4>();
        else if (q >= 2 && (n_ch_max <= 81 || (sizeof(TComplex) == 8 && n_ch_max <= 144))) go.template operator()<2>();
        else go.template operator()<1>();
    };

    if (!transpose) {
        if (M_tot > 0) KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_M, 0, M_tot * sizeof(TComplex), stream));
        if (L_tot > 0) KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_L, 0, L_tot * sizeof(TComplex), stream));
        for (const auto& g : ctx.pw_grids) {
            run_boxes_from_atoms(g.n_fwd_leaves, g.d_fwd_leaf_bids.ptr, g, 3, -1, 1.0,
                                 g.d_e_pos.ptr, ctx.d_pw_M_off.ptr, d_M);
        }
        run_pw_shift_up_gpu<TComplex>(ctx, ctx.m2m_sched, q, ctx.d_pw_M_off.ptr, d_M, stream);
        run_pw_m2l_gpu<TComplex>(ctx, q, false, ctx.d_pw_M_off.ptr, ctx.pw_M_off, d_M,
                                 ctx.d_pw_L_off.ptr, ctx.pw_L_off, d_L, stream);
        run_pw_shift_down_gpu<TComplex>(ctx, ctx.l2l_sched, q, ctx.d_pw_L_off.ptr, d_L, stream);
        for (const auto& g : ctx.pw_grids) {
            run_atoms_from_boxes(g.n_l2p_atoms, g.d_l2p_atoms.ptr, g, 1, +1, FOUR_PI,
                                 g.d_e_neg.ptr, ctx.d_pw_L_off.ptr, d_L);
        }
    } else {
        if (L_tot > 0) KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_L, 0, L_tot * sizeof(TComplex), stream));
        if (M_tot > 0) KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_M, 0, M_tot * sizeof(TComplex), stream));
        for (const auto& g : ctx.pw_grids) {
            run_boxes_from_atoms(g.n_rev_leaves, g.d_rev_leaf_bids.ptr, g, 1, +1, FOUR_PI,
                                 g.d_e_neg.ptr, ctx.d_pw_L_off.ptr, d_L);
        }
        run_pw_shift_up_gpu<TComplex>(ctx, ctx.l2l_sched, q, ctx.d_pw_L_off.ptr, d_L, stream);
        run_pw_m2l_gpu<TComplex>(ctx, q, true, ctx.d_pw_L_off.ptr, ctx.pw_L_off, d_L,
                                 ctx.d_pw_M_off.ptr, ctx.pw_M_off, d_M, stream);
        run_pw_shift_down_gpu<TComplex>(ctx, ctx.m2m_sched, q, ctx.d_pw_M_off.ptr, d_M, stream);
        for (const auto& g : ctx.pw_grids) {
            run_atoms_from_boxes(g.n_p2mt_atoms, g.d_p2mt_atoms.ptr, g, 3, -1, 1.0,
                                 g.d_e_pos.ptr, ctx.d_pw_M_off.ptr, d_M);
        }
    }
}

template <typename TComplex>
void launch_pw_unconjugated_gpu(CudaFmmContext& ctx,
                                const TComplex* d_X,
                                TComplex* d_Y,
                                int q,
                                bool transpose,
                                bool single_col_pw = false,
                                cudaStream_t stream = nullptr) {
    cudaStream_t s = stream;
    if (s == nullptr) {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        s = pool.get_stream();
    }
    size_t ml_bytes = (ctx.pw_M_tot + ctx.pw_L_tot) * sizeof(TComplex);
    size_t pw_budget_bytes = 0;
    {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t reserve_b = vram_reserve_bytes();
            const size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
            pw_budget_bytes = static_cast<size_t>(0.5 * static_cast<double>(avail_b));
        }
    }
    int q_pw = (ml_bytes == 0 || q <= 1)
                   ? q
                   : (single_col_pw ? 1
                                    : std::min(q, std::max(1, static_cast<int>(pw_budget_bytes / ml_bytes))));
    if (single_col_pw && ml_bytes > 0) {
        if (ctx.d_M_buf.count > ctx.pw_M_tot * sizeof(TComplex)) ctx.d_M_buf.free();
        if (ctx.d_L_buf.count > ctx.pw_L_tot * sizeof(TComplex)) ctx.d_L_buf.free();
    }
    if (q_pw >= q) {
        launch_pw_unconjugated_core<TComplex>(ctx, d_X, d_Y, q, transpose, s);
        return;
    }

    int N = ctx.n_dim;
    DeviceBuf<TComplex> d_X_pw(static_cast<size_t>(N) * q_pw);
    DeviceBuf<TComplex> d_Y_pw(static_cast<size_t>(N) * q_pw);
    for (int c0 = 0; c0 < q; c0 += q_pw) {
        int qb = std::min(q_pw, q - c0);
        size_t sz_b = static_cast<size_t>(N) * qb;
        int grid = static_cast<int>((sz_b + 255) / 256);
        k_gather_cols_rm<TComplex><<<grid, 256, 0, s>>>(N, q, c0, qb, d_X, d_X_pw.ptr);
        KORRINGA_CUDA_CHECK_LAST();
        KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_Y_pw.ptr, 0, sz_b * sizeof(TComplex), s));
        launch_pw_unconjugated_core<TComplex>(ctx, d_X_pw.ptr, d_Y_pw.ptr, qb, transpose, s);
        k_scatter_add_cols_rm<TComplex><<<grid, 256, 0, s>>>(N, q, c0, qb, d_Y_pw.ptr, d_Y);
        KORRINGA_CUDA_CHECK_LAST();
    }
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
}

template <typename TComplex>
void launch_sph_fmm_gpu(CudaFmmContext& ctx,
                        const TComplex* d_X,
                        TComplex* d_Y,
                        int q,
                        bool transpose,
                        bool conjugate,
                        cudaStream_t stream) {
    const auto& sp = ctx.sph;
    size_t M_elems = static_cast<size_t>(sp.n_src_slots) * sp.box_ch * q;
    size_t L_elems = static_cast<size_t>(sp.n_tgt_slots) * sp.box_ch * q;
    TComplex* d_M = (M_elems > 0) ? ctx.ensure_bytes<TComplex>(ctx.d_M_buf, M_elems) : nullptr;
    TComplex* d_L = (L_elems > 0) ? ctx.ensure_bytes<TComplex>(ctx.d_L_buf, L_elems) : nullptr;
    if (M_elems > 0) KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_M, 0, M_elems * sizeof(TComplex), stream));
    if (L_elems > 0) KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_L, 0, L_elems * sizeof(TComplex), stream));

    auto run_stage = [&](const CudaFmmContext::SphStageDev& st, bool dst_box, bool src_box,
                         int table_lmax, int d_stride, int gax_stride,
                         const float* d_d, const DevC32* d_gax,
                         const TComplex* src_base, TComplex* dst_base) {
        if (st.n_groups <= 0) return;
        auto go = [&]<int QT>() {
            int c_tiles = (q + QT - 1) / QT;
            size_t smem = (2ULL * st.max_out_ch + st.max_in_ch) * QT * sizeof(TComplex) +
                          2ULL * (2 * st.max_rot_l + 1) * sizeof(DevC32);
            if (smem > 48000) {
                cudaFuncSetAttribute(k_sph_apply_csr_tasks<TComplex, QT>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            }
            k_sph_apply_csr_tasks<TComplex, QT><<<dim3(st.n_groups, c_tiles), 256, smem, stream>>>(
                st.n_groups, q, st.max_out_ch, st.max_in_ch, st.max_rot_l, table_lmax,
                d_stride, gax_stride, sp.box_ch, dst_box, src_box, transpose, conjugate,
                st.d_groups.ptr, st.d_tasks.ptr, d_d, d_gax, ctx.d_atom_offset.ptr, src_base, dst_base);
            KORRINGA_CUDA_CHECK_LAST();
        };
        int peak_ch = std::max(st.max_out_ch, st.max_in_ch);
        if (q >= 4 && peak_ch <= 64 && sizeof(TComplex) == 8) go.template operator()<4>();
        else if (q >= 2 && peak_ch <= 169) go.template operator()<2>();
        else go.template operator()<1>();
    };

    if (!transpose) {
        run_stage(sp.p2m, true, false, sp.table_lmax, sp.shift_d_stride, sp.shift_j_stride,
                  sp.d_shift_d.ptr, sp.d_shift_jax.ptr, d_X, d_M);
        for (int lev = static_cast<int>(sp.m2m_lev.size()) - 1; lev >= 0; --lev) {
            run_stage(sp.m2m_lev[lev], true, true, sp.table_lmax, sp.shift_d_stride, sp.shift_j_stride,
                      sp.d_shift_d.ptr, sp.d_shift_jax.ptr, d_M, d_M);
        }
        run_stage(sp.m2l_fwd, true, true, sp.max_p, sp.m2l_d_stride, sp.m2l_g_stride,
                  sp.d_m2l_d.ptr, sp.d_m2l_gax.ptr, d_M, d_L);
        for (size_t lev = 0; lev < sp.l2l_lev.size(); ++lev) {
            run_stage(sp.l2l_lev[lev], true, true, sp.table_lmax, sp.shift_d_stride, sp.shift_j_stride,
                      sp.d_shift_d.ptr, sp.d_shift_jax.ptr, d_L, d_L);
        }
        run_stage(sp.l2p, false, true, sp.table_lmax, sp.shift_d_stride, sp.shift_j_stride,
                  sp.d_shift_d.ptr, sp.d_shift_jax.ptr, d_L, d_Y);
    } else {
        run_stage(sp.l2p_t, true, false, sp.table_lmax, sp.shift_d_stride, sp.shift_j_stride,
                  sp.d_shift_d.ptr, sp.d_shift_jax.ptr, d_X, d_L);
        for (int lev = static_cast<int>(sp.l2lt_lev.size()) - 1; lev >= 0; --lev) {
            run_stage(sp.l2lt_lev[lev], true, true, sp.table_lmax, sp.shift_d_stride, sp.shift_j_stride,
                      sp.d_shift_d.ptr, sp.d_shift_jax.ptr, d_L, d_L);
        }
        run_stage(sp.m2l_rev, true, true, sp.max_p, sp.m2l_d_stride, sp.m2l_g_stride,
                  sp.d_m2l_d.ptr, sp.d_m2l_gax.ptr, d_L, d_M);
        for (size_t lev = 0; lev < sp.m2mt_lev.size(); ++lev) {
            run_stage(sp.m2mt_lev[lev], true, true, sp.table_lmax, sp.shift_d_stride, sp.shift_j_stride,
                      sp.d_shift_d.ptr, sp.d_shift_jax.ptr, d_M, d_M);
        }
        run_stage(sp.p2m_t, false, true, sp.table_lmax, sp.shift_d_stride, sp.shift_j_stride,
                  sp.d_shift_d.ptr, sp.d_shift_jax.ptr, d_M, d_Y);
    }
}

/// Core device-resident FMM matrix-free application: Y = Fmm(X) (near_plan + sph + pw).
template <typename TScalar, typename TComplex>
void apply_fmm_gpu_device(const FmmPlan& plan,
                          const ClusterSpec& cluster,
                          const TComplex* d_X,
                          TComplex* d_Y,
                          int q,
                          bool transpose,
                          bool conjugate,
                          cudaStream_t stream = nullptr) {
    size_t out_elems = static_cast<size_t>(plan.n_dim) * q;
    if (out_elems == 0) return;
    cudaStream_t s = stream;
    if (s == nullptr) {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        s = pool.get_stream();
    }

    if (plan.near_plan && plan.near_plan->n_edges > 0) {
        launch_apply_g0_device<TScalar, TComplex>(
            *plan.near_plan, d_X, d_Y, q, transpose, conjugate, false, s);
    } else {
        KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_Y, 0, out_elems * sizeof(TComplex), s));
    }
    if (plan.m2l_pairs.empty()) return;

    CudaFmmContext& ctx = ensure_fmm_gpu(plan, cluster);
    std::lock_guard<std::mutex> lk(ctx.exec_mtx);

    if (ctx.has_sph) {
        launch_sph_fmm_gpu<TComplex>(ctx, d_X, d_Y, q, transpose, conjugate, s);
    }
    if (ctx.has_pw) {
        if (!conjugate) {
            launch_pw_unconjugated_gpu<TComplex>(ctx, d_X, d_Y, q, transpose, false, s);
        } else {
            TComplex* d_Xc = ctx.ensure_bytes<TComplex>(ctx.d_conj_in_buf, out_elems);
            TComplex* d_Yc = ctx.ensure_bytes<TComplex>(ctx.d_conj_out_buf, out_elems);
            int nblocks = static_cast<int>((out_elems + 255) / 256);
            if constexpr (std::is_same_v<TComplex, DevC32>) {
                k_conj_copy_f32<<<nblocks, 256, 0, s>>>(out_elems, d_X, d_Xc);
            } else {
                k_conj_copy_f64<<<nblocks, 256, 0, s>>>(out_elems, d_X, d_Xc);
            }
            KORRINGA_CUDA_CHECK_LAST();
            KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_Yc, 0, out_elems * sizeof(TComplex), s));
            launch_pw_unconjugated_gpu<TComplex>(ctx, d_Xc, d_Yc, q, transpose, false, s);
            if constexpr (std::is_same_v<TComplex, DevC32>) {
                k_conj_accum_f32<<<nblocks, 256, 0, s>>>(out_elems, d_Yc, d_Y);
            } else {
                k_conj_accum_f64<<<nblocks, 256, 0, s>>>(out_elems, d_Yc, d_Y);
            }
            KORRINGA_CUDA_CHECK_LAST();
        }
    }
}

template <typename TScalar, typename TComplex>
bool apply_fmm_gpu_host_typed(const FmmPlan& plan,
                              const ClusterSpec& cluster,
                              const TComplex* X,
                              TComplex* Y,
                              int q,
                              bool transpose,
                              bool conjugate) {
    if (!is_available_impl() || q <= 0) return false;
    int N = plan.n_dim;
    if (N == 0 || plan.n_atoms == 0) return true;

    // Slice wide RHS matrices into bounded panels so temporary FMM slabs stay within VRAM budget
    size_t free_b = 0, total_b = 0;
    KORRINGA_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    size_t col_bytes_est = static_cast<size_t>(N) * 4 * sizeof(TComplex);
    if (plan.gpu_ctx != nullptr) {
        const auto* fctx = static_cast<const CudaFmmContext*>(plan.gpu_ctx);
        col_bytes_est += (fctx->pw_M_tot + fctx->pw_L_tot +
                          static_cast<size_t>(fctx->max_grid_Q) * 16) * sizeof(TComplex);
    } else {
        col_bytes_est += static_cast<size_t>(N) * 16 * sizeof(TComplex);
    }
    const size_t reserve_b = vram_reserve_bytes();
    const size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
    size_t max_budget = std::min(size_t(128ULL * 1024 * 1024),
                                 static_cast<size_t>(0.5 * static_cast<double>(avail_b)));
    int q_cap = (max_budget == 0)
                    ? 1
                    : std::min(q, std::max(1, static_cast<int>(max_budget / std::max<size_t>(1, col_bytes_est))));
    if (q_cap > 32 && q > 32) q_cap = 32;

    cudaStream_t stream = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
    }

    if (q == q_cap) {
        size_t sz = static_cast<size_t>(N) * q;
        size_t io_bytes = sz * sizeof(TComplex);
        DeviceBuf<TComplex> d_io_tmp;
        TComplex* d_X = nullptr;
        TComplex* d_Y = nullptr;
        if (cuda_memory_pool_enabled() && 2 * io_bytes <= 128ULL * 1024 * 1024) {
            auto& pool = CudaWorkspacePool::instance();
            std::lock_guard<std::mutex> lk(pool.mtx);
            d_X = reinterpret_cast<TComplex*>(pool.ensure_rtr_io_bytes(2 * io_bytes));
            d_Y = d_X + sz;
        } else {
            d_io_tmp.alloc(2 * sz);
            d_X = d_io_tmp.ptr;
            d_Y = d_io_tmp.ptr + sz;
        }
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_X, X, io_bytes, cudaMemcpyHostToDevice, stream));
        apply_fmm_gpu_device<TScalar, TComplex>(plan, cluster, d_X, d_Y, q, transpose, conjugate, stream);
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(Y, d_Y, io_bytes, cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    // Panel-sliced IO for wide q
    std::vector<TComplex> h_X_blk, h_Y_blk;
    DeviceBuf<TComplex> d_X_blk(static_cast<size_t>(N) * q_cap);
    DeviceBuf<TComplex> d_Y_blk(static_cast<size_t>(N) * q_cap);
    for (int c0 = 0; c0 < q; c0 += q_cap) {
        int qb = std::min(q_cap, q - c0);
        h_X_blk.resize(static_cast<size_t>(N) * qb);
        h_Y_blk.resize(static_cast<size_t>(N) * qb);
        for (int r = 0; r < N; ++r) {
            std::copy_n(X + static_cast<size_t>(r) * q + c0, qb, h_X_blk.data() + static_cast<size_t>(r) * qb);
        }
        size_t bytes = static_cast<size_t>(N) * qb * sizeof(TComplex);
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_X_blk.ptr, h_X_blk.data(), bytes, cudaMemcpyHostToDevice, stream));
        apply_fmm_gpu_device<TScalar, TComplex>(plan, cluster, d_X_blk.ptr, d_Y_blk.ptr, qb, transpose, conjugate, stream);
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_Y_blk.data(), d_Y_blk.ptr, bytes, cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int r = 0; r < N; ++r) {
            std::copy_n(h_Y_blk.data() + static_cast<size_t>(r) * qb, qb, Y + static_cast<size_t>(r) * q + c0);
        }
    }
    return true;
}

bool apply_fmm_gpu_f32_impl(const FmmPlan& plan, const ClusterSpec& cluster,
                            const c32* X, c32* Y, int q, bool transpose, bool conjugate) {
    return apply_fmm_gpu_host_typed<float, DevC32>(
        plan, cluster, reinterpret_cast<const DevC32*>(X), reinterpret_cast<DevC32*>(Y),
        q, transpose, conjugate);
}

bool apply_fmm_gpu_f64_impl(const FmmPlan& plan, const ClusterSpec& cluster,
                            const c64* X, c64* Y, int q, bool transpose, bool conjugate) {
    return apply_fmm_gpu_host_typed<double, DevC64>(
        plan, cluster, reinterpret_cast<const DevC64*>(X), reinterpret_cast<DevC64*>(Y),
        q, transpose, conjugate);
}

// ============================================================================
// 3. Dense / Subblock System Matrix Assembly & Solver Kernels
// ============================================================================
constexpr int kBlock1D = 256;

template <typename TOut>
__global__ void k_set_identity(int N, TOut* d_A) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    size_t idx = static_cast<size_t>(i) * N + i;
    if constexpr (std::is_same_v<TOut, __half2>) {
        d_A[idx] = __floats2half2_rn(1.0f, 0.0f);
    } else if constexpr (std::is_same_v<TOut, DevC32>) {
        d_A[idx] = DevC32(1.0f, 0.0f);
    } else {
        d_A[idx] = DevC64(1.0, 0.0);
    }
}

template <typename TScalar, typename TComplex, typename TOut>
__global__ void k_assemble_edges_gpu(int n_atoms,
                                     int n_edges,
                                     int l_max_tab,
                                     int d_stride,
                                     int gax_stride,
                                     int ldA,
                                     bool use_smem_cache,
                                     bool transpose_system,
                                     const int* __restrict__ d_atom_off,
                                     const int* __restrict__ d_atom_lmax,
                                     const int* __restrict__ d_row_ptr,
                                     const int* __restrict__ d_col_idx,
                                     const int* __restrict__ d_r_idx,
                                     const int* __restrict__ d_theta_idx,
                                     const TScalar* __restrict__ d_phi,
                                     const float* __restrict__ d_phi_f32,
                                     const int* __restrict__ d_edge_l_eff,
                                     const float* __restrict__ d_taper_weights,
                                     const TScalar* __restrict__ d_tables,
                                     const TComplex* __restrict__ d_gax_tables,
                                     const TComplex* __restrict__ d_t_diag,
                                     TOut* __restrict__ d_A) {
    int e = blockIdx.x;
    if (e >= n_edges) return;

    int lo = 0, hi = n_atoms - 1, a = 0;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (d_row_ptr[mid] <= e) {
            if (e < d_row_ptr[mid + 1]) { a = mid; break; }
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    int b = d_col_idx[e];
    TScalar w_taper = d_taper_weights ? static_cast<TScalar>(d_taper_weights[e]) : TScalar(1);
    if (w_taper == TScalar(0)) return;

    int l_edge = d_edge_l_eff ? d_edge_l_eff[e] : l_max_tab;
    int l_cut_a = (d_atom_lmax[a] < l_edge) ? d_atom_lmax[a] : l_edge;
    int l_cut_b = (d_atom_lmax[b] < l_edge) ? d_atom_lmax[b] : l_edge;
    int l_hi = (l_cut_a > l_cut_b) ? l_cut_a : l_cut_b;

    int n_ch_a = n_channels_dev(l_cut_a);
    int n_ch_b = n_channels_dev(l_cut_b);
    int off_a = d_atom_off[a];
    int off_b = d_atom_off[b];

    extern __shared__ unsigned char smem_raw[];
    TComplex* s_exp_phi = reinterpret_cast<TComplex*>(smem_raw);
    const TScalar* d_tab_ptr = d_tables + static_cast<size_t>(d_theta_idx[e]) * d_stride;
    const TComplex* g_tab_ptr = d_gax_tables + static_cast<size_t>(d_r_idx[e]) * gax_stride;

    int tid = threadIdx.x;
    TScalar phi_val = d_phi ? d_phi[e] : static_cast<TScalar>(d_phi_f32[e]);
    for (int idx = tid; idx <= 2 * l_hi; idx += blockDim.x) {
        int m = idx - l_hi;
        TScalar ang = static_cast<TScalar>(m) * phi_val;
        TScalar sa = 0, ca = 0;
        if constexpr (std::is_same_v<TScalar, float>) ::sincosf(ang, &sa, &ca);
        else ::sincos(ang, &sa, &ca);
        s_exp_phi[idx] = TComplex(ca, sa);
    }

    const TScalar* d_tab = d_tab_ptr;
    const TComplex* g_tab = g_tab_ptr;
    if (use_smem_cache) {
        TComplex* s_gax = s_exp_phi + (2 * l_max_tab + 1);
        TScalar* s_d = reinterpret_cast<TScalar*>(s_gax + gax_stride);
        for (int i = tid; i < gax_stride; i += blockDim.x) s_gax[i] = g_tab_ptr[i];
        for (int i = tid; i < d_stride; i += blockDim.x) s_d[i] = d_tab_ptr[i];
        d_tab = s_d;
        g_tab = s_gax;
    }
    __syncthreads();

    size_t total_elems = static_cast<size_t>(n_ch_a) * n_ch_b;
    for (size_t idx = tid; idx < total_elems; idx += blockDim.x) {
        int row = static_cast<int>(idx % n_ch_a);
        int col = static_cast<int>(idx / n_ch_a);
        int l = 0, m = 0, lp = 0, mp = 0;
        fast_L_to_lm_dev(row, l, m);
        fast_L_to_lm_dev(col, lp, mp);

        const TScalar* dl = d_tab + wigner_d_offset_dev(l);
        const TScalar* dlp = d_tab + wigner_d_offset_dev(lp);
        int dim_l = 2 * l + 1;
        int dim_lp = 2 * lp + 1;
        int m_off = m + l;
        int mp_off = mp + lp;
        int mmax = (l < lp) ? l : lp;

        TComplex s(TScalar(0), TScalar(0));
        for (int mu = -mmax; mu <= mmax; ++mu) {
            int abs_mu = (mu >= 0) ? mu : -mu;
            int g_dim = l_max_tab - abs_mu + 1;
            TComplex gval = g_tab[gax_m_offset_dev(l_max_tab, abs_mu) + (l - abs_mu) * g_dim + (lp - abs_mu)];
            TScalar d1 = dl[m_off * dim_l + (mu + l)];
            TScalar d2 = dlp[mp_off * dim_lp + (mu + lp)];
            s += gval * (d1 * d2);
        }
        TComplex phase = conj_dev(s_exp_phi[m + l_hi]) * s_exp_phi[mp + l_hi];
        TComplex val = (-w_taper) * phase * s;
        val = d_t_diag[off_a + row] * val;
        size_t out_idx = (!transpose_system)
                             ? (static_cast<size_t>(off_b + col) * ldA + (off_a + row))
                             : (static_cast<size_t>(off_a + row) * ldA + (off_b + col));

        if constexpr (std::is_same_v<TOut, __half2>) {
            d_A[out_idx] = __floats2half2_rn(static_cast<float>(val.re), static_cast<float>(val.im));
        } else {
            d_A[out_idx] = val;
        }
    }
}

template <typename TScalar, typename TComplex, typename TOut>
void launch_assemble_system_gpu(const RTRPlan& plan,
                                const TComplex* d_t_diag,
                                TOut* d_A_colmajor,
                                bool transpose_system,
                                cudaStream_t stream = nullptr) {
    int N = plan.n_dim;
    if (N == 0) return;
    cudaStream_t s = stream;
    if (s == nullptr) {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        s = pool.get_stream();
    }

    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_A_colmajor, 0, static_cast<size_t>(N) * N * sizeof(TOut), s));
    k_set_identity<TOut><<<(N + 255) / 256, 256, 0, s>>>(N, d_A_colmajor);
    KORRINGA_CUDA_CHECK_LAST();
    if (plan.n_edges == 0) return;

    RtrGpuContext& ctx = ensure_rtr_gpu(plan);
    int d_stride = math::wigner_d_total_size(plan.max_lmax);
    int gax_stride = gax_size_per_r(plan.max_lmax);
    size_t cache_bytes = (2 * plan.max_lmax + 1 + gax_stride) * sizeof(TComplex) + d_stride * sizeof(TScalar);
    bool use_smem = (cache_bytes <= 44000);
    size_t smem = use_smem ? cache_bytes : ((2 * plan.max_lmax + 1) * sizeof(TComplex));

    const TScalar* d_phi = nullptr;
    const TScalar* d_tabs = nullptr;
    const TComplex* d_gax = nullptr;
    if constexpr (std::is_same_v<TScalar, float>) {
        d_phi = ctx.d_phi_f32.ptr; d_tabs = ctx.d_tables_f32.ptr; d_gax = ctx.d_gax_f32.ptr;
    } else {
        ctx.ensure_f64(plan);
        d_phi = ctx.d_phi_f64.ptr; d_tabs = ctx.d_tables_f64.ptr; d_gax = ctx.d_gax_f64.ptr;
    }

    k_assemble_edges_gpu<TScalar, TComplex, TOut><<<plan.n_edges, 256, smem, s>>>(
        plan.n_atoms, plan.n_edges, plan.max_lmax, d_stride, gax_stride, N,
        use_smem, transpose_system,
        ctx.d_atom_off.ptr, ctx.d_atom_lmax.ptr,
        ctx.d_row_ptr.ptr, ctx.d_col_idx.ptr,
        ctx.d_r_idx.ptr, ctx.d_theta_idx.ptr, d_phi, ctx.d_phi_f32.ptr,
        ctx.d_edge_l_eff.ptr, ctx.d_taper_weights.ptr,
        d_tabs, d_gax, d_t_diag, d_A_colmajor);
    KORRINGA_CUDA_CHECK_LAST();
}

__global__ void k_assemble_subblock_gpu_f32(int n_sub,
                                            bool is_uniform,
                                            bool transpose_system,
                                            int uniform_n_ch,
                                            int l_max_tab,
                                            int d_stride,
                                            int gax_stride,
                                            bool use_smem_cache,
                                            const int* __restrict__ d_atom_indices,
                                            const int* __restrict__ d_atom_off,
                                            const int* __restrict__ d_atom_lmax,
                                            const int* __restrict__ d_row_ptr,
                                            const int* __restrict__ d_col_idx,
                                            const int* __restrict__ d_r_idx,
                                            const int* __restrict__ d_theta_idx,
                                            const float* __restrict__ d_phi,
                                            const int* __restrict__ d_edge_l_eff,
                                            const float* __restrict__ d_taper_weights,
                                            const float* __restrict__ d_tables,
                                            const DevC32* __restrict__ d_gax_tables,
                                            const DevC32* __restrict__ d_t_diag,
                                            DevC32* __restrict__ d_A_sub) {
    int i = blockIdx.y;
    int j = blockIdx.x;
    if (i >= n_sub || j >= n_sub) return;

    __shared__ int s_sub_off_i, s_sub_off_j, s_N_sub;
    if (is_uniform) {
        if (threadIdx.x == 0) {
            s_sub_off_i = i * uniform_n_ch;
            s_sub_off_j = j * uniform_n_ch;
            s_N_sub = n_sub * uniform_n_ch;
        }
    } else if (threadIdx.x == 0) {
        int off_tot = 0, off_i = 0, off_j = 0;
        for (int k = 0; k < n_sub; ++k) {
            if (k == i) off_i = off_tot;
            if (k == j) off_j = off_tot;
            off_tot += n_channels_dev(d_atom_lmax[d_atom_indices[k]]);
        }
        s_sub_off_i = off_i;
        s_sub_off_j = off_j;
        s_N_sub = off_tot;
    }
    __syncthreads();

    int sub_off_i = s_sub_off_i, sub_off_j = s_sub_off_j, N_sub = s_N_sub;
    int a = d_atom_indices[i];
    int b = d_atom_indices[j];
    int n_ch_a = n_channels_dev(d_atom_lmax[a]);
    int n_ch_b = n_channels_dev(d_atom_lmax[b]);
    int tid = threadIdx.x;

    if (i == j) {
        size_t total = static_cast<size_t>(n_ch_a) * n_ch_a;
        for (size_t idx = tid; idx < total; idx += blockDim.x) {
            int r = static_cast<int>(idx % n_ch_a);
            int c = static_cast<int>(idx / n_ch_a);
            d_A_sub[static_cast<size_t>(sub_off_j + c) * N_sub + (sub_off_i + r)] =
                (r == c) ? DevC32(1.0f, 0.0f) : DevC32(0.0f, 0.0f);
        }
        return;
    }

    int row_lo = d_row_ptr[a], row_hi = d_row_ptr[a + 1];
    __shared__ int s_found_e;
    if (tid == 0) s_found_e = -1;
    __syncthreads();
    for (int pos = row_lo + tid; pos < row_hi; pos += blockDim.x) {
        if (d_col_idx[pos] == b) s_found_e = pos;
    }
    __syncthreads();
    int e = s_found_e;

    float w_taper = (e >= 0) ? (d_taper_weights ? d_taper_weights[e] : 1.0f) : 0.0f;
    if (e < 0 || w_taper == 0.0f) {
        size_t total = static_cast<size_t>(n_ch_a) * n_ch_b;
        for (size_t idx = tid; idx < total; idx += blockDim.x) {
            int r = static_cast<int>(idx % n_ch_a);
            int c = static_cast<int>(idx / n_ch_a);
            size_t out_idx = (!transpose_system)
                                 ? (static_cast<size_t>(sub_off_j + c) * N_sub + (sub_off_i + r))
                                 : (static_cast<size_t>(sub_off_i + r) * N_sub + (sub_off_j + c));
            d_A_sub[out_idx] = DevC32(0.0f, 0.0f);
        }
        return;
    }

    int l_edge = d_edge_l_eff ? d_edge_l_eff[e] : l_max_tab;
    int l_cut_a = (d_atom_lmax[a] < l_edge) ? d_atom_lmax[a] : l_edge;
    int l_cut_b = (d_atom_lmax[b] < l_edge) ? d_atom_lmax[b] : l_edge;
    int l_hi = (l_cut_a > l_cut_b) ? l_cut_a : l_cut_b;
    int off_a = d_atom_off[a];

    extern __shared__ unsigned char smem_raw[];
    DevC32* s_exp_phi = reinterpret_cast<DevC32*>(smem_raw);
    const float* d_tab_ptr = d_tables + static_cast<size_t>(d_theta_idx[e]) * d_stride;
    const DevC32* g_tab_ptr = d_gax_tables + static_cast<size_t>(d_r_idx[e]) * gax_stride;

    float phi_val = d_phi[e];
    for (int idx = tid; idx <= 2 * l_hi; idx += blockDim.x) {
        int m = idx - l_hi;
        float sa = 0.0f, ca = 0.0f;
        ::sincosf(static_cast<float>(m) * phi_val, &sa, &ca);
        s_exp_phi[idx] = DevC32(ca, sa);
    }

    const float* d_tab = d_tab_ptr;
    const DevC32* g_tab = g_tab_ptr;
    if (use_smem_cache) {
        DevC32* s_gax = s_exp_phi + (2 * l_max_tab + 1);
        float* s_d = reinterpret_cast<float*>(s_gax + gax_stride);
        for (int k = tid; k < gax_stride; k += blockDim.x) s_gax[k] = g_tab_ptr[k];
        for (int k = tid; k < d_stride; k += blockDim.x) s_d[k] = d_tab_ptr[k];
        d_tab = s_d;
        g_tab = s_gax;
    }
    __syncthreads();

    size_t total = static_cast<size_t>(n_ch_a) * n_ch_b;
    for (size_t idx = tid; idx < total; idx += blockDim.x) {
        int row = static_cast<int>(idx % n_ch_a);
        int col = static_cast<int>(idx / n_ch_a);
        int l = 0, m = 0, lp = 0, mp = 0;
        fast_L_to_lm_dev(row, l, m);
        fast_L_to_lm_dev(col, lp, mp);

        DevC32 val(0.0f, 0.0f);
        if (l <= l_cut_a && lp <= l_cut_b) {
            const float* dl = d_tab + wigner_d_offset_dev(l);
            const float* dlp = d_tab + wigner_d_offset_dev(lp);
            int dim_l = 2 * l + 1;
            int dim_lp = 2 * lp + 1;
            int m_off = m + l;
            int mp_off = mp + lp;
            int mmax = (l < lp) ? l : lp;

            DevC32 s(0.0f, 0.0f);
            for (int mu = -mmax; mu <= mmax; ++mu) {
                int abs_mu = (mu >= 0) ? mu : -mu;
                int g_dim = l_max_tab - abs_mu + 1;
                DevC32 gval = g_tab[gax_m_offset_dev(l_max_tab, abs_mu) + (l - abs_mu) * g_dim + (lp - abs_mu)];
                s += gval * (dl[m_off * dim_l + (mu + l)] * dlp[mp_off * dim_lp + (mu + lp)]);
            }
            DevC32 phase = conj_dev(s_exp_phi[m + l_hi]) * s_exp_phi[mp + l_hi];
            val = (-w_taper) * d_t_diag[off_a + row] * phase * s;
        }
        size_t out_idx = (!transpose_system)
                             ? (static_cast<size_t>(sub_off_j + col) * N_sub + (sub_off_i + row))
                             : (static_cast<size_t>(sub_off_i + row) * N_sub + (sub_off_j + col));
        d_A_sub[out_idx] = val;
    }
}

// Elementwise Solver Helper Kernels
__global__ void k_scale_rows_add_f64(int N, int q,
                                     const DevC64* __restrict__ t_diag,
                                     const DevC64* __restrict__ X,
                                     const DevC64* __restrict__ B_add,
                                     DevC64* __restrict__ Y,
                                     bool add_B) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int row = static_cast<int>(idx / q);
    DevC64 val = t_diag[row] * X[idx];
    if (add_B) val += B_add[idx];
    Y[idx] = val;
}

__global__ void k_scale_rows_add_f32(int N, int q,
                                     const DevC32* __restrict__ t_diag,
                                     const DevC32* __restrict__ X,
                                     const DevC32* __restrict__ B_add,
                                     DevC32* __restrict__ Y,
                                     bool add_B) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int row = static_cast<int>(idx / q);
    DevC32 val = t_diag[row] * X[idx];
    if (add_B) val += B_add[idx];
    Y[idx] = val;
}

__global__ void k_residual_TG0_f64(int N, int q,
                                   const DevC64* __restrict__ t_diag,
                                   const DevC64* __restrict__ B_row,
                                   const DevC64* __restrict__ X_row,
                                   const DevC64* __restrict__ G0X_row,
                                   DevC64* __restrict__ R_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int row = static_cast<int>(idx / q);
    R_row[idx] = B_row[idx] - (X_row[idx] - t_diag[row] * G0X_row[idx]);
}

__global__ void k_apply_op_TG0_f32(int N, int q,
                                   const DevC32* __restrict__ t_diag,
                                   const DevC32* __restrict__ X_row,
                                   const DevC32* __restrict__ G0X_row,
                                   DevC32* __restrict__ Y_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int row = static_cast<int>(idx / q);
    Y_row[idx] = X_row[idx] - t_diag[row] * G0X_row[idx];
}

__global__ void k_apply_op_TG0_f64(int N, int q,
                                   const DevC64* __restrict__ t_diag,
                                   const DevC64* __restrict__ X_row,
                                   const DevC64* __restrict__ G0X_row,
                                   DevC64* __restrict__ Y_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int row = static_cast<int>(idx / q);
    Y_row[idx] = X_row[idx] - t_diag[row] * G0X_row[idx];
}

__global__ void k_residual_TG0_f32_to_f64(int N, int q,
                                          const DevC32* __restrict__ t_diag,
                                          const DevC64* __restrict__ B_row,
                                          const DevC32* __restrict__ X_row,
                                          const DevC32* __restrict__ G0X_row,
                                          DevC64* __restrict__ R_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int row = static_cast<int>(idx / q);
    DevC32 w = X_row[idx] - t_diag[row] * G0X_row[idx];
    R_row[idx] = B_row[idx] - DevC64(w.re, w.im);
}

__global__ void k_residual_G0T_f64(size_t total,
                                   const DevC64* __restrict__ B_row,
                                   const DevC64* __restrict__ X_row,
                                   const DevC64* __restrict__ G0TX_row,
                                   DevC64* __restrict__ R_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    R_row[idx] = B_row[idx] - (X_row[idx] - G0TX_row[idx]);
}

__global__ void k_residual_G0T_f32_to_f64(size_t total,
                                          const DevC64* __restrict__ B_row,
                                          const DevC32* __restrict__ X_row,
                                          const DevC32* __restrict__ G0TX_row,
                                          DevC64* __restrict__ R_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    DevC32 w = X_row[idx] - G0TX_row[idx];
    R_row[idx] = B_row[idx] - DevC64(w.re, w.im);
}

template <typename TComplex>
__global__ void k_sub_vec(size_t total,
                          const TComplex* A,
                          const TComplex* B,
                          TComplex* C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    C[idx] = A[idx] - B[idx];
}

template <typename TComplex>
__global__ void k_add_vec(size_t total,
                          const TComplex* A,
                          const TComplex* B,
                          TComplex* C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    C[idx] = A[idx] + B[idx];
}

template <typename TComplex>
__global__ void k_col_norms_colmajor(int N, int q,
                                     const TComplex* __restrict__ W_col,
                                     double* __restrict__ norm_out) {
    int c = blockIdx.x;
    if (c >= q) return;
    const TComplex* col = W_col + static_cast<size_t>(c) * N;
    double local_max = 0.0;
    for (int r = threadIdx.x; r < N; r += blockDim.x) {
        double ar = ::fabs(static_cast<double>(col[r].re));
        double ai = ::fabs(static_cast<double>(col[r].im));
        double m = (ar >= ai) ? ar : ai;
        if (m > local_max) local_max = m;
    }
    for (int off = 16; off > 0; off >>= 1) {
        double other = __shfl_down_sync(0xffffffffU, local_max, off);
        if (other > local_max) local_max = other;
    }
    __shared__ double s_warp[32];
    __shared__ double s_max;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        double mx = (lane < nw) ? s_warp[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            double other = __shfl_down_sync(0xffffffffU, mx, off);
            if (other > mx) mx = other;
        }
        if (lane == 0) s_max = mx;
    }
    __syncthreads();

    double col_max = s_max;
    if (col_max == 0.0) {
        if (threadIdx.x == 0) norm_out[c] = 0.0;
        return;
    }
    double sum = 0.0;
    for (int r = threadIdx.x; r < N; r += blockDim.x) {
        double sr = static_cast<double>(col[r].re) / col_max;
        double si = static_cast<double>(col[r].im) / col_max;
        sum += sr * sr + si * si;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffU, sum, off);
    if (lane == 0) s_warp[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        double total = (lane < nw) ? s_warp[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffU, total, off);
        if (lane == 0) norm_out[c] = col_max * ::sqrt(total);
    }
}

inline void normalize_rhs_columns_host(int N,
                                       int q,
                                       const c64* B_row,
                                       const std::vector<c64>* warm_guess,
                                       std::vector<double>& col_scales,
                                       double& max_col_scale,
                                       std::vector<c64>& B_scaled,
                                       std::vector<c64>& warm_scaled) {
    col_scales.assign(q, 0.0);
    for (int r = 0; r < N; ++r) {
        const c64* row = B_row + static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            double ar = std::abs(row[c].real());
            double ai = std::abs(row[c].imag());
            if (!std::isfinite(ar) || !std::isfinite(ai)) {
                throw std::invalid_argument("GPU solver: non-finite RHS entry");
            }
            double m = (ar >= ai) ? ar : ai;
            if (m > col_scales[c]) col_scales[c] = m;
        }
    }
    max_col_scale = 0.0;
    for (int c = 0; c < q; ++c) {
        if (col_scales[c] > max_col_scale) max_col_scale = col_scales[c];
    }
    size_t sz = static_cast<size_t>(N) * q;
    B_scaled.resize(sz);
    if (max_col_scale == 0.0) {
        std::fill(B_scaled.begin(), B_scaled.end(), c64(0.0, 0.0));
        if (warm_guess != nullptr && warm_guess->size() == sz) {
            warm_scaled.assign(sz, c64(0.0, 0.0));
        } else {
            warm_scaled.clear();
        }
        return;
    }
    for (int r = 0; r < N; ++r) {
        const c64* src = B_row + static_cast<size_t>(r) * q;
        c64* dst = B_scaled.data() + static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            double s = col_scales[c];
            if (s > 0.0) {
                dst[c] = c64(src[c].real() / s, src[c].imag() / s);
            } else {
                dst[c] = c64(0.0, 0.0);
            }
        }
    }
    if (warm_guess != nullptr && warm_guess->size() == sz) {
        warm_scaled.resize(sz);
        for (int r = 0; r < N; ++r) {
            const c64* src = warm_guess->data() + static_cast<size_t>(r) * q;
            c64* dst = warm_scaled.data() + static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) {
                double s = col_scales[c];
                if (s > 0.0) {
                    dst[c] = c64(src[c].real() / s, src[c].imag() / s);
                } else {
                    dst[c] = c64(0.0, 0.0);
                }
            }
        }
    } else {
        warm_scaled.clear();
    }
}

inline void restore_solution_column_scales_host(int N,
                                                int q,
                                                const std::vector<double>& col_scales,
                                                std::vector<c64>& X_row) {
    for (int r = 0; r < N; ++r) {
        c64* dst = X_row.data() + static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            double s = col_scales[c];
            dst[c] = (s > 0.0) ? c64(dst[c].real() * s, dst[c].imag() * s) : c64(0.0, 0.0);
        }
    }
}

__global__ void k_row_sub_to_col_f64(int N, int q,
                                     const DevC64* __restrict__ B_row,
                                     const DevC64* __restrict__ R_row,
                                     DevC64* __restrict__ W_col) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    W_col[static_cast<size_t>(c) * N + r] = B_row[idx] - R_row[idx];
}

__global__ void k_apply_galerkin_f64(int N, int q,
                                     const DevC64* __restrict__ d_gamma,
                                     const DevC64* __restrict__ B_row,
                                     DevC64* __restrict__ X_row,
                                     DevC64* __restrict__ R_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int c = static_cast<int>(idx % q);
    DevC64 g = d_gamma[c];
    DevC64 w = B_row[idx] - R_row[idx];
    X_row[idx] = g * X_row[idx];
    R_row[idx] = B_row[idx] - g * w;
}

__global__ void k_row_f64_to_col_f64(int N, int q, const DevC64* __restrict__ src_row,
                                     DevC64* __restrict__ dst_col) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    dst_col[static_cast<size_t>(c) * N + r] = src_row[idx];
}

__global__ void k_col_f64_to_row_f64(int N, int q, const DevC64* __restrict__ src_col,
                                     DevC64* __restrict__ dst_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    dst_row[idx] = src_col[static_cast<size_t>(c) * N + r];
}

__global__ void k_row_f64_to_col_f32_scaled(int N, int q, const DevC64* __restrict__ src_row,
                                            DevC32* __restrict__ dst_col, double scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    DevC64 v = src_row[idx];
    dst_col[static_cast<size_t>(c) * N + r] =
        DevC32(static_cast<float>(v.re * scale), static_cast<float>(v.im * scale));
}

__global__ void k_col_f32_to_row_f64_accum(int N, int q, const DevC32* __restrict__ src_col,
                                           DevC64* __restrict__ dst_row, double scale, bool accum) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    DevC32 v = src_col[static_cast<size_t>(c) * N + r];
    DevC64 add(static_cast<double>(v.re) * scale, static_cast<double>(v.im) * scale);
    if (accum) dst_row[idx] += add;
    else dst_row[idx] = add;
}

__global__ void k_row_f64_to_row_f32(size_t total, const DevC64* __restrict__ src,
                                     DevC32* __restrict__ dst) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    DevC64 v = src[idx];
    dst[idx] = DevC32(static_cast<float>(v.re), static_cast<float>(v.im));
}

__global__ void k_row_f32_to_row_f64(size_t total, const DevC32* __restrict__ src,
                                     DevC64* __restrict__ dst) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    DevC32 v = src[idx];
    dst[idx] = DevC64(static_cast<double>(v.re), static_cast<double>(v.im));
}

__global__ void k_accum_row_f32_to_row_f64(size_t total, const DevC32* __restrict__ src,
                                           DevC64* __restrict__ dst) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    DevC32 v = src[idx];
    dst[idx].re += static_cast<double>(v.re);
    dst[idx].im += static_cast<double>(v.im);
}

__global__ void k_strided_basis_to_row_f32(int N, int q, int m_plus_1, int col_slot,
                                           const DevC64* __restrict__ V_basis,
                                           DevC32* __restrict__ V_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    DevC64 v = V_basis[(static_cast<size_t>(c) * m_plus_1 + col_slot) * N + r];
    V_row[idx] = DevC32(static_cast<float>(v.re), static_cast<float>(v.im));
}

__global__ void k_strided_basis_to_row_f64(int N, int q, int m_plus_1, int col_slot,
                                           const DevC64* __restrict__ V_basis,
                                           DevC64* __restrict__ V_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    V_row[idx] = V_basis[(static_cast<size_t>(c) * m_plus_1 + col_slot) * N + r];
}

__global__ void k_row_f64_to_strided_basis_f64(int N, int q, int m_stride, int col_slot,
                                               const DevC64* __restrict__ src_row,
                                               DevC64* __restrict__ basis) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    basis[(static_cast<size_t>(c) * m_stride + col_slot) * N + r] = src_row[idx];
}

template <typename TDst, typename TSrc>
__global__ void k_col_to_strided_basis(int N, int q, int m_plus_1, int col_slot,
                                       const TSrc* __restrict__ W_col,
                                       TDst* __restrict__ V_basis,
                                       const double* __restrict__ inv_scales) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    double inv = inv_scales[c];
    TSrc w = W_col[static_cast<size_t>(c) * N + r];
    size_t dst_idx = (static_cast<size_t>(c) * m_plus_1 + col_slot) * N + r;
    if constexpr (std::is_same_v<TDst, DevC32>) {
        V_basis[dst_idx] = DevC32(static_cast<float>(static_cast<double>(w.re) * inv),
                                  static_cast<float>(static_cast<double>(w.im) * inv));
    } else {
        V_basis[dst_idx] = DevC64(static_cast<double>(w.re) * inv,
                                  static_cast<double>(w.im) * inv);
    }
}

__global__ void k_strided_basis_f32_to_row_f32(int N, int q, int m_plus_1, int col_slot,
                                               const DevC32* __restrict__ V_basis,
                                               DevC32* __restrict__ V_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    V_row[idx] = V_basis[(static_cast<size_t>(c) * m_plus_1 + col_slot) * N + r];
}

__global__ void k_row_f32_to_strided_basis_f32(int N, int q, int m_stride, int col_slot,
                                               const DevC32* __restrict__ src_row,
                                               DevC32* __restrict__ basis) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    basis[(static_cast<size_t>(c) * m_stride + col_slot) * N + r] = src_row[idx];
}

__global__ void k_row_f32_to_col_f32(int N, int q, const DevC32* __restrict__ src_row,
                                     DevC32* __restrict__ dst_col) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    dst_col[static_cast<size_t>(c) * N + r] = src_row[idx];
}

__global__ void k_accum_col_f32_to_row_f64(int N, int q, const DevC32* __restrict__ src_col,
                                           DevC64* __restrict__ dst_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    DevC32 v = src_col[static_cast<size_t>(c) * N + r];
    dst_row[idx] += DevC64(static_cast<double>(v.re), static_cast<double>(v.im));
}

// FP16 Panel LU Kernels
__global__ void k_extract_submatrix_half2_to_f32(int rows, int cols, int row0, int col0, int ld_A,
                                                 const __half2* __restrict__ A_h2,
                                                 DevC32* __restrict__ B_f32, int ld_B) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= cols) return;
    float2 f2 = __half22float2(A_h2[static_cast<size_t>(col0 + c) * ld_A + (row0 + r)]);
    B_f32[static_cast<size_t>(c) * ld_B + r] = DevC32(f2.x, f2.y);
}

__global__ void k_store_submatrix_f32_to_half2(int rows, int cols, int row0, int col0, int ld_A,
                                               const DevC32* __restrict__ B_f32, int ld_B,
                                               __half2* __restrict__ A_h2) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= cols) return;
    DevC32 v = B_f32[static_cast<size_t>(c) * ld_B + r];
    float re = fminf(65504.0f, fmaxf(-65504.0f, v.re));
    float im = fminf(65504.0f, fmaxf(-65504.0f, v.im));
    A_h2[static_cast<size_t>(col0 + c) * ld_A + (row0 + r)] = __floats2half2_rn(re, im);
}

__global__ void k_laswp_cols_half2(int N, int k0, int jb, int col0, int col1,
                                   __half2* __restrict__ d_A_h2,
                                   const int* __restrict__ d_ipiv_local) {
    int col = col0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= col1) return;
    __half2* col_ptr = d_A_h2 + static_cast<size_t>(col) * N;
    for (int j = 0; j < jb; ++j) {
        int piv = k0 + (d_ipiv_local[j] - 1);
        int row = k0 + j;
        if (piv != row) {
            __half2 tmp = col_ptr[row];
            col_ptr[row] = col_ptr[piv];
            col_ptr[piv] = tmp;
        }
    }
}

__global__ void k_record_global_ipiv(int k0, int jb,
                                     const int* __restrict__ d_ipiv_local,
                                     int* __restrict__ d_ipiv_global) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < jb) d_ipiv_global[k0 + j] = k0 + d_ipiv_local[j];
}

__global__ void k_laswp_rhs_f32(int N, int q, DevC32* __restrict__ X_col,
                                const int* __restrict__ d_ipiv_global) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= q) return;
    DevC32* col_ptr = X_col + static_cast<size_t>(c) * N;
    for (int i = 0; i < N; ++i) {
        int piv = d_ipiv_global[i] - 1;
        if (piv != i) {
            DevC32 tmp = col_ptr[i];
            col_ptr[i] = col_ptr[piv];
            col_ptr[piv] = tmp;
        }
    }
}

// ============================================================================
// Planar FP16 Tensor-Core GEMM & Complex-Symmetric Block-LDL^T Kernels
// ============================================================================

inline float compute_pow2_fp16_scale(float max_abs) noexcept {
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) return 1.0f;
    if (max_abs >= 1e-2f && max_abs <= 4096.0f) return 1.0f;
    int exp2 = 0;
    (void)::frexpf(max_abs, &exp2);
    return ::ldexpf(1.0f, exp2 - 8); // scales peak into [128, 256)
}

__device__ __forceinline__ float clamp_fp16_val(float x) {
    return fminf(65504.0f, fmaxf(-65504.0f, x));
}

__global__ void k_max_abs_c32(size_t n,
                              const DevC32* __restrict__ data,
                              unsigned int* __restrict__ d_max_bits) {
    float local_max = 0.0f;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        DevC32 v = data[i];
        float a = fmaxf(fabsf(v.re), fabsf(v.im));
        if (isfinite(a) && a > local_max) local_max = a;
    }
    __shared__ float s_max[256];
    int tid = threadIdx.x;
    s_max[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        __syncthreads();
    }
    if (tid == 0) atomicMax(d_max_bits, __float_as_uint(s_max[0]));
}

inline float compute_max_abs_c32_gpu(const DevC32* d_data,
                                     size_t n,
                                     unsigned int* d_max_bits,
                                     cudaStream_t stream = nullptr) {
    if (n == 0) return 0.0f;
    cudaStream_t s = stream;
    if (s == nullptr) {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        s = pool.get_stream();
    }
    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_max_bits, 0, sizeof(unsigned int), s));
    int blocks = static_cast<int>(std::min<size_t>(1024, (n + 255) / 256));
    k_max_abs_c32<<<blocks, 256, 0, s>>>(n, d_data, d_max_bits);
    KORRINGA_CUDA_CHECK_LAST();
    unsigned int bits = 0;
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(&bits, d_max_bits, sizeof(unsigned int), cudaMemcpyDeviceToHost, s));
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
    float val = 0.0f;
    std::memcpy(&val, &bits, sizeof(float));
    return val;
}

/// Packs column-major complex FP32 L [m x k] into planar FP16 [L_r | L_i] [m x 2k].
__global__ void k_pack_L_aug_f16(int m, int k,
                                 const DevC32* __restrict__ L_f32, int ld_in,
                                 __half* __restrict__ L_aug, int ld_out,
                                 float inv_scale) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= m || j >= k) return;
    DevC32 v = L_f32[static_cast<size_t>(j) * ld_in + r];
    L_aug[static_cast<size_t>(j) * ld_out + r]     = __float2half_rn(clamp_fp16_val(v.re * inv_scale));
    L_aug[static_cast<size_t>(k + j) * ld_out + r] = __float2half_rn(clamp_fp16_val(v.im * inv_scale));
}

/// Packs column-major complex FP32 U [k x n] into interleaved planar FP16
/// [[U_r, U_i], [-U_i, U_r]] [2k x 2n] for single-GEMM complex Schur updates:
///   [C_r, C_i] -= [L_r, L_i] * [[U_r, U_i], [-U_i, U_r]].
__global__ void k_pack_U_aug_f16(int k, int n,
                                 const DevC32* __restrict__ U_f32, int ld_in,
                                 __half* __restrict__ U_aug, int ld_out,
                                 float inv_scale) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= k || c >= n) return;
    DevC32 v = U_f32[static_cast<size_t>(c) * ld_in + j];
    float re = clamp_fp16_val(v.re * inv_scale);
    float im = clamp_fp16_val(v.im * inv_scale);
    __half h_re  = __float2half_rn(re);
    __half h_im  = __float2half_rn(im);
    __half h_nim = __float2half_rn(-im);
    U_aug[static_cast<size_t>(c) * ld_out + j]           = h_re;
    U_aug[static_cast<size_t>(c) * ld_out + (k + j)]     = h_nim;
    U_aug[static_cast<size_t>(n + c) * ld_out + j]       = h_im;
    U_aug[static_cast<size_t>(n + c) * ld_out + (k + j)] = h_re;
}

/// Extracts __half2 column-major slab [rows x cols] into planar FP32 [C_r | C_i].
__global__ void k_extract_half2_to_planar_f32(int rows, int cols, int row0, int col0, int ld_A,
                                              const __half2* __restrict__ A_h2,
                                              float* __restrict__ C_aug, int ld_C) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= cols) return;
    float2 f2 = __half22float2(A_h2[static_cast<size_t>(col0 + c) * ld_A + (row0 + r)]);
    C_aug[static_cast<size_t>(c) * ld_C + r]        = f2.x;
    C_aug[static_cast<size_t>(cols + c) * ld_C + r] = f2.y;
}

/// Clamps and stores planar FP32 [C_r | C_i] [rows x 2*cols] into __half2 slab.
__global__ void k_store_planar_f32_to_half2(int rows, int cols, int row0, int col0, int ld_A,
                                            const float* __restrict__ C_aug, int ld_C,
                                            __half2* __restrict__ A_h2) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= cols) return;
    float re = clamp_fp16_val(C_aug[static_cast<size_t>(c) * ld_C + r]);
    float im = clamp_fp16_val(C_aug[static_cast<size_t>(cols + c) * ld_C + r]);
    A_h2[static_cast<size_t>(col0 + c) * ld_A + (row0 + r)] = __floats2half2_rn(re, im);
}

/// Unconjugated complex matrix transpose dst[k x m] = src[m x k]^T.
__global__ void k_transpose_c32(int m, int k,
                                const DevC32* __restrict__ src, int ld_src,
                                DevC32* __restrict__ dst, int ld_dst) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= m || c >= k) return;
    dst[static_cast<size_t>(r) * ld_dst + c] = src[static_cast<size_t>(c) * ld_src + r];
}

__global__ void k_transpose_store_f32_to_f32(int m, int k,
                                             const DevC32* __restrict__ W_T, int ld_W,
                                             DevC32* __restrict__ dst, int ld_dst) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= m || c >= k) return;
    dst[static_cast<size_t>(c) * ld_dst + r] = W_T[static_cast<size_t>(r) * ld_W + c];
}

__global__ void k_transpose_store_f32_to_half2(int m, int k,
                                               const DevC32* __restrict__ W_T, int ld_W,
                                               __half2* __restrict__ dst, int ld_dst,
                                               float inv_scale) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= m || c >= k) return;
    DevC32 v = W_T[static_cast<size_t>(r) * ld_W + c];
    float re = clamp_fp16_val(v.re * inv_scale);
    float im = clamp_fp16_val(v.im * inv_scale);
    dst[static_cast<size_t>(c) * ld_dst + r] = __floats2half2_rn(re, im);
}

/// Extracts lower triangle of a packed panel's diagonal block [bj x bj] into
/// full symmetric column-major FP32 D_out [bj x bj] (mirroring lower -> upper).
template <typename TPacked>
__global__ void k_sym_extract_diag_f32(int bj,
                                       const TPacked* __restrict__ S_pan, int ld_pan,
                                       DevC32* __restrict__ D_out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= bj || c >= bj || r < c) return;
    DevC32 v;
    if constexpr (std::is_same_v<TPacked, __half2>) {
        float2 f2 = __half22float2(S_pan[static_cast<size_t>(c) * ld_pan + r]);
        v = DevC32(f2.x, f2.y);
    } else {
        v = S_pan[static_cast<size_t>(c) * ld_pan + r];
    }
    D_out[static_cast<size_t>(c) * bj + r] = v;
    if (r != c) {
        D_out[static_cast<size_t>(r) * bj + c] = v;
    }
}

/// Writes parity diagonal P_tilde entries into block-column packed lower triangle.
template <typename TPacked>
__global__ void k_set_sym_diag_packed(int N,
                                      const int* __restrict__ d_partner,
                                      const float* __restrict__ d_parity,
                                      const int* __restrict__ d_col_to_panel,
                                      const int* __restrict__ d_panel_start,
                                      const size_t* __restrict__ d_panel_off,
                                      TPacked* __restrict__ d_S_packed) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    int c = d_partner[r];
    if (r < c) return; // lower triangle only
    int jp = d_col_to_panel[c];
    int k0 = d_panel_start[jp];
    int ld = N - k0;
    size_t idx = d_panel_off[jp] + static_cast<size_t>(c - k0) * ld + (r - k0);
    float s = d_parity[r];
    if constexpr (std::is_same_v<TPacked, __half2>) {
        d_S_packed[idx] = __floats2half2_rn(s, 0.0f);
    } else {
        d_S_packed[idx] = DevC32(s, 0.0f);
    }
}

/// Assembles lower-triangle (a > b) blocks of S_0 = P_tilde * (I - Lambda * G^0 * Lambda)
/// directly into block-column packed lower storage. Matches k_assemble_edges_gpu exactly.
template <typename TPacked>
__global__ void k_assemble_sym_edges_packed(int N,
                                            int n_atoms,
                                            int n_edges,
                                            int l_max_tab,
                                            int d_stride,
                                            int gax_stride,
                                            bool use_smem_cache,
                                            const int* __restrict__ d_atom_off,
                                            const int* __restrict__ d_atom_lmax,
                                            const int* __restrict__ d_row_ptr,
                                            const int* __restrict__ d_col_idx,
                                            const int* __restrict__ d_r_idx,
                                            const int* __restrict__ d_theta_idx,
                                            const float* __restrict__ d_phi_f32,
                                            const int* __restrict__ d_edge_l_eff,
                                            const float* __restrict__ d_taper_weights,
                                            const float* __restrict__ d_tables,
                                            const DevC32* __restrict__ d_gax_tables,
                                            const DevC32* __restrict__ d_lam,
                                            const int* __restrict__ d_partner,
                                            const float* __restrict__ d_parity,
                                            const int* __restrict__ d_col_to_panel,
                                            const int* __restrict__ d_panel_start,
                                            const size_t* __restrict__ d_panel_off,
                                            TPacked* __restrict__ d_S_packed,
                                            int* __restrict__ d_lower_cnt,
                                            int* __restrict__ d_upper_cnt,
                                            int* __restrict__ d_overflow_flag) {
    int e = blockIdx.x;
    if (e >= n_edges) return;

    int lo = 0, hi = n_atoms - 1, a = 0;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (d_row_ptr[mid] <= e) {
            if (e < d_row_ptr[mid + 1]) { a = mid; break; }
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    int b = d_col_idx[e];
    if (a < b) {
        if (threadIdx.x == 0) atomicAdd(d_upper_cnt, 1);
        return;
    }
    if (a == b) return;
    if (threadIdx.x == 0) atomicAdd(d_lower_cnt, 1);

    float w_taper = d_taper_weights ? d_taper_weights[e] : 1.0f;
    if (w_taper == 0.0f) return;

    int l_edge = d_edge_l_eff ? d_edge_l_eff[e] : l_max_tab;
    int l_cut_a = (d_atom_lmax[a] < l_edge) ? d_atom_lmax[a] : l_edge;
    int l_cut_b = (d_atom_lmax[b] < l_edge) ? d_atom_lmax[b] : l_edge;
    int l_hi = (l_cut_a > l_cut_b) ? l_cut_a : l_cut_b;

    int n_ch_a = n_channels_dev(l_cut_a);
    int n_ch_b = n_channels_dev(l_cut_b);
    int off_a = d_atom_off[a];
    int off_b = d_atom_off[b];

    extern __shared__ unsigned char smem_raw[];
    DevC32* s_exp_phi = reinterpret_cast<DevC32*>(smem_raw);
    const float* d_tab_ptr = d_tables + static_cast<size_t>(d_theta_idx[e]) * d_stride;
    const DevC32* g_tab_ptr = d_gax_tables + static_cast<size_t>(d_r_idx[e]) * gax_stride;

    int tid = threadIdx.x;
    float phi_val = d_phi_f32[e];
    for (int idx = tid; idx <= 2 * l_hi; idx += blockDim.x) {
        int m = idx - l_hi;
        float sa = 0.0f, ca = 0.0f;
        ::sincosf(static_cast<float>(m) * phi_val, &sa, &ca);
        s_exp_phi[idx] = DevC32(ca, sa);
    }

    const float* d_tab = d_tab_ptr;
    const DevC32* g_tab = g_tab_ptr;
    if (use_smem_cache) {
        DevC32* s_gax = s_exp_phi + (2 * l_max_tab + 1);
        float* s_d = reinterpret_cast<float*>(s_gax + gax_stride);
        for (int i = tid; i < gax_stride; i += blockDim.x) s_gax[i] = g_tab_ptr[i];
        for (int i = tid; i < d_stride; i += blockDim.x) s_d[i] = d_tab_ptr[i];
        d_tab = s_d;
        g_tab = s_gax;
    }
    __syncthreads();

    size_t total_elems = static_cast<size_t>(n_ch_a) * n_ch_b;
    int jp = d_col_to_panel[off_b];
    int k0 = d_panel_start[jp];
    int ld = N - k0;
    size_t pan_base = d_panel_off[jp];

    for (size_t idx = tid; idx < total_elems; idx += blockDim.x) {
        int row = static_cast<int>(idx % n_ch_a);
        int col = static_cast<int>(idx / n_ch_a);
        int l = 0, m = 0, lp = 0, mp = 0;
        fast_L_to_lm_dev(row, l, m);
        fast_L_to_lm_dev(col, lp, mp);

        const float* dl = d_tab + wigner_d_offset_dev(l);
        const float* dlp = d_tab + wigner_d_offset_dev(lp);
        int dim_l = 2 * l + 1;
        int dim_lp = 2 * lp + 1;
        int m_off = m + l;
        int mp_off = mp + lp;
        int mmax = (l < lp) ? l : lp;

        DevC32 s(0.0f, 0.0f);
        for (int mu = -mmax; mu <= mmax; ++mu) {
            int abs_mu = (mu >= 0) ? mu : -mu;
            int g_dim = l_max_tab - abs_mu + 1;
            DevC32 gval = g_tab[gax_m_offset_dev(l_max_tab, abs_mu) + (l - abs_mu) * g_dim + (lp - abs_mu)];
            float d1 = dl[m_off * dim_l + (mu + l)];
            float d2 = dlp[mp_off * dim_lp + (mu + lp)];
            s += gval * (d1 * d2);
        }
        DevC32 phase = conj_dev(s_exp_phi[m + l_hi]) * s_exp_phi[mp + l_hi];
        DevC32 val = (-w_taper) * phase * s;
        int row_abs = off_a + row;
        int col_abs = off_b + col;
        int row_p = d_partner[row_abs];
        val = (d_lam[row_abs] * d_parity[row_abs]) * val * d_lam[col_abs];
        size_t out_idx = pan_base + static_cast<size_t>(col_abs - k0) * ld + (row_p - k0);
        if constexpr (std::is_same_v<TPacked, __half2>) {
            if (!isfinite(val.re) || !isfinite(val.im) ||
                fabsf(val.re) > 32768.0f || fabsf(val.im) > 32768.0f) {
                atomicExch(d_overflow_flag, 1);
            }
            d_S_packed[out_idx] = __floats2half2_rn(clamp_fp16_val(val.re), clamp_fp16_val(val.im));
        } else {
            if (!isfinite(val.re) || !isfinite(val.im)) atomicExch(d_overflow_flag, 1);
            d_S_packed[out_idx] = val;
        }
    }
}

/// Checks complex symmetry S_0 == S_0^T on all upper-triangle (a < b) edges
/// against the already-assembled packed lower triangle with zero extra VRAM.
template <typename TPacked>
__global__ void k_check_sym_edges_packed(int N,
                                         int n_atoms,
                                         int n_edges,
                                         int l_max_tab,
                                         int d_stride,
                                         int gax_stride,
                                         bool use_smem_cache,
                                         const int* __restrict__ d_atom_off,
                                         const int* __restrict__ d_atom_lmax,
                                         const int* __restrict__ d_row_ptr,
                                         const int* __restrict__ d_col_idx,
                                         const int* __restrict__ d_r_idx,
                                         const int* __restrict__ d_theta_idx,
                                         const float* __restrict__ d_phi_f32,
                                         const int* __restrict__ d_edge_l_eff,
                                         const float* __restrict__ d_taper_weights,
                                         const float* __restrict__ d_tables,
                                         const DevC32* __restrict__ d_gax_tables,
                                         const DevC32* __restrict__ d_lam,
                                         const int* __restrict__ d_partner,
                                         const float* __restrict__ d_parity,
                                         const int* __restrict__ d_col_to_panel,
                                         const int* __restrict__ d_panel_start,
                                         const size_t* __restrict__ d_panel_off,
                                         const TPacked* __restrict__ d_S_packed,
                                         unsigned int* __restrict__ d_max_err_bits,
                                         unsigned int* __restrict__ d_max_ref_bits) {
    int e = blockIdx.x;
    if (e >= n_edges) return;

    int lo = 0, hi = n_atoms - 1, a = 0;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (d_row_ptr[mid] <= e) {
            if (e < d_row_ptr[mid + 1]) { a = mid; break; }
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    int b = d_col_idx[e];
    if (a >= b) return;

    float w_taper = d_taper_weights ? d_taper_weights[e] : 1.0f;
    if (w_taper == 0.0f) return;

    int l_edge = d_edge_l_eff ? d_edge_l_eff[e] : l_max_tab;
    int l_cut_a = (d_atom_lmax[a] < l_edge) ? d_atom_lmax[a] : l_edge;
    int l_cut_b = (d_atom_lmax[b] < l_edge) ? d_atom_lmax[b] : l_edge;
    int l_hi = (l_cut_a > l_cut_b) ? l_cut_a : l_cut_b;

    int n_ch_a = n_channels_dev(l_cut_a);
    int n_ch_b = n_channels_dev(l_cut_b);
    int off_a = d_atom_off[a];
    int off_b = d_atom_off[b];

    extern __shared__ unsigned char smem_raw[];
    DevC32* s_exp_phi = reinterpret_cast<DevC32*>(smem_raw);
    const float* d_tab_ptr = d_tables + static_cast<size_t>(d_theta_idx[e]) * d_stride;
    const DevC32* g_tab_ptr = d_gax_tables + static_cast<size_t>(d_r_idx[e]) * gax_stride;

    int tid = threadIdx.x;
    float phi_val = d_phi_f32[e];
    for (int idx = tid; idx <= 2 * l_hi; idx += blockDim.x) {
        int m = idx - l_hi;
        float sa = 0.0f, ca = 0.0f;
        ::sincosf(static_cast<float>(m) * phi_val, &sa, &ca);
        s_exp_phi[idx] = DevC32(ca, sa);
    }

    const float* d_tab = d_tab_ptr;
    const DevC32* g_tab = g_tab_ptr;
    if (use_smem_cache) {
        DevC32* s_gax = s_exp_phi + (2 * l_max_tab + 1);
        float* s_d = reinterpret_cast<float*>(s_gax + gax_stride);
        for (int i = tid; i < gax_stride; i += blockDim.x) s_gax[i] = g_tab_ptr[i];
        for (int i = tid; i < d_stride; i += blockDim.x) s_d[i] = d_tab_ptr[i];
        d_tab = s_d;
        g_tab = s_gax;
    }
    __syncthreads();

    float local_err = 0.0f;
    float local_ref = 0.0f;
    size_t total_elems = static_cast<size_t>(n_ch_a) * n_ch_b;
    int jp = d_col_to_panel[off_a];
    int k0 = d_panel_start[jp];
    int ld = N - k0;
    size_t pan_base = d_panel_off[jp];

    for (size_t idx = tid; idx < total_elems; idx += blockDim.x) {
        int row = static_cast<int>(idx % n_ch_a);
        int col = static_cast<int>(idx / n_ch_a);
        int l = 0, m = 0, lp = 0, mp = 0;
        fast_L_to_lm_dev(row, l, m);
        fast_L_to_lm_dev(col, lp, mp);

        const float* dl = d_tab + wigner_d_offset_dev(l);
        const float* dlp = d_tab + wigner_d_offset_dev(lp);
        int dim_l = 2 * l + 1;
        int dim_lp = 2 * lp + 1;
        int m_off = m + l;
        int mp_off = mp + lp;
        int mmax = (l < lp) ? l : lp;

        DevC32 s(0.0f, 0.0f);
        for (int mu = -mmax; mu <= mmax; ++mu) {
            int abs_mu = (mu >= 0) ? mu : -mu;
            int g_dim = l_max_tab - abs_mu + 1;
            DevC32 gval = g_tab[gax_m_offset_dev(l_max_tab, abs_mu) + (l - abs_mu) * g_dim + (lp - abs_mu)];
            float d1 = dl[m_off * dim_l + (mu + l)];
            float d2 = dlp[mp_off * dim_lp + (mu + lp)];
            s += gval * (d1 * d2);
        }
        DevC32 phase = conj_dev(s_exp_phi[m + l_hi]) * s_exp_phi[mp + l_hi];
        DevC32 val_up = (-w_taper) * phase * s;
        int row_abs = off_a + row;
        int col_abs = off_b + col;
        int row_p = d_partner[row_abs];
        val_up = (d_lam[row_abs] * d_parity[row_abs]) * val_up * d_lam[col_abs];

        // Compare upper S_0(row_p, col_abs) with stored lower S_0(col_abs, row_p)
        size_t lo_idx = pan_base + static_cast<size_t>(row_p - k0) * ld + (col_abs - k0);
        DevC32 val_lo;
        if constexpr (std::is_same_v<TPacked, __half2>) {
            float2 f2 = __half22float2(d_S_packed[lo_idx]);
            val_lo = DevC32(f2.x, f2.y);
        } else {
            val_lo = d_S_packed[lo_idx];
        }
        float dre = fabsf(val_up.re - val_lo.re);
        float dim_e = fabsf(val_up.im - val_lo.im);
        float err = fmaxf(dre, dim_e);
        float ref = fmaxf(fmaxf(fabsf(val_up.re), fabsf(val_up.im)),
                          fmaxf(fabsf(val_lo.re), fabsf(val_lo.im)));
        if (err > local_err) local_err = err;
        if (ref > local_ref) local_ref = ref;
    }

    __shared__ float s_err[256];
    __shared__ float s_ref[256];
    s_err[tid] = local_err;
    s_ref[tid] = local_ref;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_err[tid] = fmaxf(s_err[tid], s_err[tid + s]);
            s_ref[tid] = fmaxf(s_ref[tid], s_ref[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (s_err[0] > 0.0f) atomicMax(d_max_err_bits, __float_as_uint(s_err[0]));
        if (s_ref[0] > 0.0f) atomicMax(d_max_ref_bits, __float_as_uint(s_ref[0]));
    }
}

template <typename TPacked>
__global__ void k_row_absmax_packed(int N, int k0, int bj,
                                    const TPacked* __restrict__ S_pan,
                                    unsigned int* __restrict__ d_row_max_bits) {
    int ld = N - k0;
    size_t total = static_cast<size_t>(ld) * bj;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        int c_loc = static_cast<int>(i / ld);
        int r_loc = static_cast<int>(i - static_cast<size_t>(c_loc) * ld);
        if (r_loc < c_loc) continue;
        float a = 0.0f;
        if constexpr (std::is_same_v<TPacked, __half2>) {
            float2 f2 = __half22float2(S_pan[i]);
            a = fmaxf(fabsf(f2.x), fabsf(f2.y));
        } else {
            DevC32 v = S_pan[i];
            a = fmaxf(fabsf(v.re), fabsf(v.im));
        }
        if (isfinite(a) && a > 0.0f) {
            unsigned int bits = __float_as_uint(a);
            atomicMax(&d_row_max_bits[k0 + r_loc], bits);
            if (r_loc != c_loc) atomicMax(&d_row_max_bits[k0 + c_loc], bits);
        }
    }
}

template <typename TPacked>
__global__ void k_apply_diag_scale_packed(int N, int k0, int bj,
                                          const float* __restrict__ d_diag,
                                          TPacked* __restrict__ S_pan) {
    int ld = N - k0;
    size_t total = static_cast<size_t>(ld) * bj;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        int c_loc = static_cast<int>(i / ld);
        int r_loc = static_cast<int>(i - static_cast<size_t>(c_loc) * ld);
        if (r_loc < c_loc) continue;
        float s = d_diag[k0 + r_loc] * d_diag[k0 + c_loc];
        if constexpr (std::is_same_v<TPacked, __half2>) {
            float2 f2 = __half22float2(S_pan[i]);
            S_pan[i] = __floats2half2_rn(clamp_fp16_val(f2.x * s), clamp_fp16_val(f2.y * s));
        } else {
            DevC32 v = S_pan[i];
            S_pan[i] = DevC32(v.re * s, v.im * s);
        }
    }
}

/// Computes col-major FP32 RHS for S_b Y = D * P_tilde * (Lambda * G^0 * R).
__global__ void k_sym_build_rhs_col32(int N, int q,
                                      const DevC64* __restrict__ G0R_row,
                                      const DevC64* __restrict__ d_lam64,
                                      const double* __restrict__ d_diag64,
                                      const int* __restrict__ d_partner,
                                      const float* __restrict__ d_parity,
                                      double inv_scale,
                                      DevC32* __restrict__ Y_col32) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    int rp = d_partner[r];
    DevC64 val = G0R_row[static_cast<size_t>(rp) * q + c] * d_lam64[rp];
    double s = inv_scale * d_diag64[r] * static_cast<double>(d_parity[r]);
    Y_col32[static_cast<size_t>(c) * N + r] =
        DevC32(static_cast<float>(val.re * s), static_cast<float>(val.im * s));
}

/// Accumulates X += sign * (R + scale * Lambda * D * Y) for SymLDL solve/IR.
__global__ void k_sym_accum_solution_row64(int N, int q,
                                           const DevC64* __restrict__ R_row,
                                           const DevC32* __restrict__ Y_col32,
                                           const DevC64* __restrict__ d_lam64,
                                           const double* __restrict__ d_diag64,
                                           double scale,
                                           double sign,
                                           DevC64* __restrict__ X_row) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int r = static_cast<int>(idx / q);
    int c = static_cast<int>(idx - static_cast<size_t>(r) * q);
    DevC32 yv = Y_col32[static_cast<size_t>(c) * N + r];
    double sc = scale * d_diag64[r];
    DevC64 z(static_cast<double>(yv.re) * sc, static_cast<double>(yv.im) * sc);
    DevC64 dx = R_row[idx] + d_lam64[r] * z;
    X_row[idx] = X_row[idx] + dx * sign;
}

// Variable-block P2_core gather/scatter kernels (uniform AND non-uniform support)
template <typename TSrc>
__global__ void k_gather_p2_uniform_f32(int n_blocks, int n_sub_fixed, int n_ch, int q, int N,
                                        const int* __restrict__ d_block_atoms,
                                        const TSrc* __restrict__ d_V_row,
                                        DevC32* __restrict__ d_B_blocks) {
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N_sub = n_sub_fixed * n_ch;
    int total = N_sub * q;
    if (b >= n_blocks || idx >= total) return;

    int local_r = idx % N_sub;
    int c = idx / N_sub;
    int a_loc = local_r / n_ch;
    int L = local_r - a_loc * n_ch;
    int global_a = d_block_atoms[b * n_sub_fixed + a_loc];
    int global_r = global_a * n_ch + L;
    (void)N;
    TSrc val = d_V_row[static_cast<size_t>(global_r) * q + c];
    d_B_blocks[(static_cast<size_t>(b) * q + c) * N_sub + local_r] =
        DevC32(static_cast<float>(val.re), static_cast<float>(val.im));
}

template <typename TSrc>
__global__ void k_gather_p2_var_f32(int N_sub, int q,
                                    const int* __restrict__ d_row_map,
                                    const TSrc* __restrict__ d_V_row,
                                    DevC32* __restrict__ d_B_block) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N_sub * q;
    if (idx >= total) return;
    int local_r = idx % N_sub;
    int c = idx / N_sub;
    int global_r = d_row_map[local_r];
    TSrc val = d_V_row[static_cast<size_t>(global_r) * q + c];
    d_B_block[static_cast<size_t>(c) * N_sub + local_r] =
        DevC32(static_cast<float>(val.re), static_cast<float>(val.im));
}

__global__ void k_scatter_p2_uniform_f32(int n_blocks, int n_sub_fixed, int n_ch, int q,
                                         const int* __restrict__ d_block_atoms,
                                         const DevC32* __restrict__ d_B_blocks,
                                         DevC32* __restrict__ d_Z_row) {
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N_sub = n_sub_fixed * n_ch;
    int total = N_sub * q;
    if (b >= n_blocks || idx >= total) return;

    int local_r = idx % N_sub;
    int c = idx / N_sub;
    int a_loc = local_r / n_ch;
    int L = local_r - a_loc * n_ch;
    int global_a = d_block_atoms[b * n_sub_fixed + a_loc];
    int global_r = global_a * n_ch + L;
    d_Z_row[static_cast<size_t>(global_r) * q + c] =
        d_B_blocks[(static_cast<size_t>(b) * q + c) * N_sub + local_r];
}

__global__ void k_scatter_p2_var_f32(int N_sub, int q,
                                     const int* __restrict__ d_row_map,
                                     const DevC32* __restrict__ d_B_block,
                                     DevC32* __restrict__ d_Z_row) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N_sub * q;
    if (idx >= total) return;
    int local_r = idx % N_sub;
    int c = idx / N_sub;
    int global_r = d_row_map[local_r];
    d_Z_row[static_cast<size_t>(global_r) * q + c] =
        d_B_block[static_cast<size_t>(c) * N_sub + local_r];
}

// CBS Kernels
__global__ void k_cbs_apply_PW_f64(int N, int q,
                                   const int* __restrict__ is_weak,
                                   const DevC64* __restrict__ t_diag,
                                   const DevC64* __restrict__ inv_t_diag,
                                   const DevC64* __restrict__ p_diag,
                                   const DevC64* __restrict__ X,
                                   const DevC64* __restrict__ G0X,
                                   const DevC64* __restrict__ pb_cbs,
                                   DevC64* __restrict__ Y_out,
                                   bool sub_pb) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int row = static_cast<int>(idx / q);
    DevC64 val = is_weak[row]
                     ? (X[idx] - t_diag[row] * G0X[idx])
                     : (p_diag[row] * (G0X[idx] - inv_t_diag[row] * X[idx]));
    if (sub_pb) val -= pb_cbs[idx];
    Y_out[idx] = val;
}

__global__ void k_cbs_init_pb_f64(int N, int q,
                                  const DevC64* __restrict__ p_diag,
                                  const DevC64* __restrict__ G0C0,
                                  DevC64* __restrict__ pb_out) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int row = static_cast<int>(idx / q);
    pb_out[idx] = -(p_diag[row] * G0C0[idx]);
}

__global__ void k_cbs_update_step_f64(int N, int q,
                                      const DevC64* __restrict__ alpha_col,
                                      const DevC64* __restrict__ w_vec,
                                      DevC64* __restrict__ F_vec,
                                      DevC64* __restrict__ r_vec,
                                      bool update_r) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int c = static_cast<int>(idx % q);
    DevC64 a = alpha_col[c];
    F_vec[idx] -= a * r_vec[idx];
    if (update_r) r_vec[idx] -= a * w_vec[idx];
}

__global__ void k_cbs_add_C0_f64(size_t total,
                                 const DevC64* __restrict__ F,
                                 const DevC64* __restrict__ C0,
                                 DevC64* __restrict__ C_out) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    C_out[idx] = C0[idx] + F[idx];
}

__global__ void k_cbs_axpy_scalar_f64(size_t total,
                                      DevC64 alpha,
                                      const DevC64* __restrict__ X,
                                      DevC64* __restrict__ Y) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    Y[idx] += alpha * X[idx];
}

__global__ void k_cbs_init_gmres_v0_f64(int N, int q,
                                          const DevC64* __restrict__ r_vec,
                                          const double* __restrict__ r0_col,
                                          DevC64* __restrict__ v0) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * q;
    if (idx >= total) return;
    int c = static_cast<int>(idx % q);
    double r0 = r0_col[c];
    v0[idx] = (r0 > 0.0) ? ((-r_vec[idx]) / r0) : DevC64(0.0, 0.0);
}

__global__ void k_cbs_copy_col_scaled_f64(int N, int q, int c,
                                          const DevC64* __restrict__ src,
                                          double denom,
                                          DevC64* __restrict__ dst) {
    int r = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= N) return;
    size_t idx = static_cast<size_t>(r) * q + c;
    dst[idx] = (denom != 0.0) ? (src[idx] / denom) : DevC64(0.0, 0.0);
}

__global__ void k_cbs_zero_col_f64(int N, int q, int c, DevC64* __restrict__ dst) {
    int r = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= N) return;
    dst[static_cast<size_t>(r) * q + c] = DevC64(0.0, 0.0);
}

__global__ void k_scale_c64_to_c32(size_t total,
                                   const DevC64* __restrict__ src,
                                   double scale,
                                   DevC32* __restrict__ dst) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    DevC64 v = src[idx];
    dst[idx] = DevC32(static_cast<float>(v.re * scale), static_cast<float>(v.im * scale));
}

__global__ void k_accum_scaled_c32_to_c64(size_t total,
                                          const DevC32* __restrict__ src,
                                          double scale,
                                          DevC64* __restrict__ dst) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    DevC32 v = src[idx];
    dst[idx].re += static_cast<double>(v.re) * scale;
    dst[idx].im += static_cast<double>(v.im) * scale;
}

__global__ void k_set_strip_identity_f64(int cur_strip, int N,
                                         const int* __restrict__ d_strip_roots,
                                         DevC64* __restrict__ d_rows_strip) {
    int s_row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s_row >= cur_strip) return;
    int col = d_strip_roots[s_row];
    d_rows_strip[static_cast<size_t>(s_row) * N + col] = DevC64(1.0, 0.0);
}

__global__ void k_assemble_root_rows_gpu_f64(int n_strip_edges,
                                             int N,
                                             int l_max_tab,
                                             int d_stride,
                                             int gax_stride,
                                             bool use_smem_cache,
                                             bool transpose_system,
                                             const int* __restrict__ d_strip_atom,
                                             const int* __restrict__ d_strip_krel,
                                             const int* __restrict__ d_dof_to_strip,
                                             const int* __restrict__ d_atom_off,
                                             const int* __restrict__ d_atom_lmax,
                                             const int* __restrict__ d_row_ptr,
                                             const int* __restrict__ d_col_idx,
                                             const int* __restrict__ d_rev_col_ptr,
                                             const int* __restrict__ d_rev_target_a,
                                             const int* __restrict__ d_rev_edge_idx,
                                             const int* __restrict__ d_r_idx,
                                             const int* __restrict__ d_theta_idx,
                                             const double* __restrict__ d_phi,
                                             const float* __restrict__ d_phi_f32,
                                             const int* __restrict__ d_edge_l_eff,
                                             const float* __restrict__ d_taper_weights,
                                             const double* __restrict__ d_tables,
                                             const DevC64* __restrict__ d_gax_tables,
                                             const DevC64* __restrict__ d_t_diag,
                                             DevC64* __restrict__ d_rows_strip) {
    int idx_e = blockIdx.x;
    if (idx_e >= n_strip_edges) return;

    int atom_root = d_strip_atom[idx_e];
    int k_rel = d_strip_krel[idx_e];
    int e = 0, a = 0, b = 0;
    if (!transpose_system) {
        e = d_row_ptr[atom_root] + k_rel;
        a = atom_root;
        b = d_col_idx[e];
    } else {
        int rp = d_rev_col_ptr[atom_root] + k_rel;
        e = d_rev_edge_idx[rp];
        a = d_rev_target_a[rp];
        b = atom_root;
    }

    double w_taper = d_taper_weights ? static_cast<double>(d_taper_weights[e]) : 1.0;
    if (w_taper == 0.0) return;

    int l_edge = d_edge_l_eff ? d_edge_l_eff[e] : l_max_tab;
    int l_cut_a = (d_atom_lmax[a] < l_edge) ? d_atom_lmax[a] : l_edge;
    int l_cut_b = (d_atom_lmax[b] < l_edge) ? d_atom_lmax[b] : l_edge;
    int l_hi = (l_cut_a > l_cut_b) ? l_cut_a : l_cut_b;

    int n_ch_a = n_channels_dev(l_cut_a);
    int n_ch_b = n_channels_dev(l_cut_b);
    int off_a = d_atom_off[a];
    int off_b = d_atom_off[b];

    extern __shared__ unsigned char smem_raw[];
    DevC64* s_exp_phi = reinterpret_cast<DevC64*>(smem_raw);
    const double* d_tab_ptr = d_tables + static_cast<size_t>(d_theta_idx[e]) * d_stride;
    const DevC64* g_tab_ptr = d_gax_tables + static_cast<size_t>(d_r_idx[e]) * gax_stride;

    int tid = threadIdx.x;
    double phi_val = d_phi ? d_phi[e] : static_cast<double>(d_phi_f32[e]);
    for (int idx = tid; idx <= 2 * l_hi; idx += blockDim.x) {
        int m = idx - l_hi;
        double ang = static_cast<double>(m) * phi_val;
        double sa = 0.0, ca = 0.0;
        ::sincos(ang, &sa, &ca);
        s_exp_phi[idx] = DevC64(ca, sa);
    }

    const double* d_tab = d_tab_ptr;
    const DevC64* g_tab = g_tab_ptr;
    if (use_smem_cache) {
        DevC64* s_gax = s_exp_phi + (2 * l_max_tab + 1);
        double* s_d = reinterpret_cast<double*>(s_gax + gax_stride);
        for (int i = tid; i < gax_stride; i += blockDim.x) s_gax[i] = g_tab_ptr[i];
        for (int i = tid; i < d_stride; i += blockDim.x) s_d[i] = d_tab_ptr[i];
        d_tab = s_d;
        g_tab = s_gax;
    }
    __syncthreads();

    size_t total_elems = static_cast<size_t>(n_ch_a) * n_ch_b;
    for (size_t idx = tid; idx < total_elems; idx += blockDim.x) {
        int row = static_cast<int>(idx % n_ch_a);
        int col = static_cast<int>(idx / n_ch_a);
        int s_row = transpose_system ? d_dof_to_strip[off_b + col] : d_dof_to_strip[off_a + row];
        if (s_row < 0) continue;

        int l = 0, m = 0, lp = 0, mp = 0;
        fast_L_to_lm_dev(row, l, m);
        fast_L_to_lm_dev(col, lp, mp);

        const double* dl = d_tab + wigner_d_offset_dev(l);
        const double* dlp = d_tab + wigner_d_offset_dev(lp);
        int dim_l = 2 * l + 1;
        int dim_lp = 2 * lp + 1;
        int m_off = m + l;
        int mp_off = mp + lp;
        int mmax = (l < lp) ? l : lp;

        DevC64 s(0.0, 0.0);
        for (int mu = -mmax; mu <= mmax; ++mu) {
            int abs_mu = (mu >= 0) ? mu : -mu;
            int g_dim = l_max_tab - abs_mu + 1;
            DevC64 gval = g_tab[gax_m_offset_dev(l_max_tab, abs_mu) + (l - abs_mu) * g_dim + (lp - abs_mu)];
            double d1 = dl[m_off * dim_l + (mu + l)];
            double d2 = dlp[mp_off * dim_lp + (mu + lp)];
            s += gval * (d1 * d2);
        }
        DevC64 phase = conj_dev(s_exp_phi[m + l_hi]) * s_exp_phi[mp + l_hi];
        DevC64 val = (-w_taper) * phase * s;
        val = d_t_diag[off_a + row] * val;
        int col_out = transpose_system ? (off_a + row) : (off_b + col);
        d_rows_strip[static_cast<size_t>(s_row) * N + col_out] = val;
    }
}

__global__ void k_project_strip_to_sector_f64(int n_strip_s,
                                              int count_s,
                                              int N,
                                              const int* __restrict__ d_strip_ilocs,
                                              const int* __restrict__ d_strip_srows,
                                              const double* __restrict__ d_left_scale,
                                              const int* __restrict__ d_right_img,
                                              const double* __restrict__ d_right_w,
                                              const DevC64* __restrict__ d_rows_strip,
                                              DevC64* __restrict__ d_A_s) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_strip_s) * count_s;
    if (idx >= total) return;
    int ks = static_cast<int>(idx % n_strip_s);
    int j = static_cast<int>(idx / n_strip_s);
    int i_loc = d_strip_ilocs[ks];
    int s_row = d_strip_srows[ks];

    const DevC64* row_ptr = d_rows_strip + static_cast<size_t>(s_row) * N;
    const int* ri = d_right_img + static_cast<size_t>(j) * 4;
    const double* rw = d_right_w + static_cast<size_t>(j) * 4;
    DevC64 val = row_ptr[ri[0]] * rw[0] + row_ptr[ri[1]] * rw[1] +
                 row_ptr[ri[2]] * rw[2] + row_ptr[ri[3]] * rw[3];
    d_A_s[static_cast<size_t>(j) * count_s + i_loc] = val * d_left_scale[i_loc];
}

// ============================================================================
// Initial-State RHS, T-diag, and P2Core GPU Solver Helpers
// ============================================================================
int resolve_active_emitter(const ClusterSpec& cluster, const InitialStateSpec& init_state) {
    int n_at = cluster.n_atoms();
    if (n_at <= 0) return 0;
    if (!init_state.emitter_indices.empty()) {
        return std::clamp(init_state.emitter_indices[0], 0, n_at - 1);
    }
    if (!init_state.coherent_terms.empty()) {
        return std::clamp(init_state.coherent_terms[0].atom_index, 0, n_at - 1);
    }
    return std::clamp(cluster.emitter_index, 0, n_at - 1);
}

bool uses_cartesian_coherent(const InitialStateSpec& init_state) noexcept {
    if (init_state.coherent_terms.empty()) return false;
    for (const auto& t : init_state.coherent_terms) {
        if (!t.include_all_m) return true;
    }
    return false;
}

void build_rhs_for_plan(const ClusterSpec& cluster,
                        const InitialStateSpec& init_state,
                        const RTRPlan& plan,
                        const TMatrixTable& tmat,
                        int energy_idx,
                        std::vector<c64>& C0_out,
                        int& q_rhs_out) {
    const int n_at = cluster.n_atoms();
    const int N = plan.n_dim;
    const std::vector<int>& off = (static_cast<int>(plan.atom_offset.size()) == n_at + 1)
                                      ? plan.atom_offset
                                      : cluster.atom_offsets();
    const std::vector<int>& lmax_vec = (static_cast<int>(plan.atom_lmax.size()) == n_at)
                                           ? plan.atom_lmax
                                           : std::vector<int>{};
    auto get_lmax = [&](int a) -> int {
        return lmax_vec.empty() ? cluster.atom_lmax(a) : lmax_vec[a];
    };

    c64 rad_minus(0.0, 0.0), rad_plus(1.0, 0.0);
    if (energy_idx < static_cast<int>(tmat.radial_dipole_minus.size())) {
        rad_minus = tmat.radial_dipole_minus[energy_idx];
    } else if (init_state.l_core > 0) {
        rad_minus = c64(1.0, 0.0);
    }
    if (energy_idx < static_cast<int>(tmat.radial_dipole_plus.size())) {
        rad_plus = tmat.radial_dipole_plus[energy_idx];
    }

    if (!init_state.is_coherent_multicenter()) {
        int l_c = init_state.l_core;
        int e = resolve_active_emitter(cluster, init_state);
        q_rhs_out = dipole_rhs_count(l_c);
        C0_out.assign(static_cast<size_t>(N) * q_rhs_out, c64(0.0, 0.0));
        int e_lmax = get_lmax(e);
        for (int nu = 0; nu < q_rhs_out; ++nu) {
            int l_f = 0, m_f = 0;
            dipole_col_to_lm(l_c, nu, l_f, m_f);
            if (l_f > e_lmax) continue;
            c64 M_rad = (l_c > 0 && l_f == l_c - 1) ? rad_minus : rad_plus;
            int L_f = lm_to_L(l_f, m_f);
            C0_out[static_cast<size_t>(off[e] + L_f) * q_rhs_out + nu] = M_rad;
        }
        return;
    }

    if (!uses_cartesian_coherent(init_state)) {
        int l_c = init_state.l_core;
        q_rhs_out = dipole_rhs_count(l_c);
        C0_out.assign(static_cast<size_t>(N) * q_rhs_out, c64(0.0, 0.0));
        for (const auto& term : init_state.coherent_terms) {
            int a = term.atom_index;
            if (a < 0 || a >= n_at) continue;
            int a_lmax = get_lmax(a);
            int tl = term.l_core;
            int tq = dipole_rhs_count(tl);
            for (int nu = 0; nu < std::min(q_rhs_out, tq); ++nu) {
                int l_f = 0, m_f = 0;
                dipole_col_to_lm(tl, nu, l_f, m_f);
                if (l_f > a_lmax) continue;
                c64 M_rad = (tl == l_c)
                                ? ((tl > 0 && l_f == tl - 1) ? rad_minus : rad_plus)
                                : c64(1.0, 0.0);
                int L_f = lm_to_L(l_f, m_f);
                C0_out[static_cast<size_t>(off[a] + L_f) * q_rhs_out + nu] += term.coeff * M_rad;
            }
        }
        return;
    }

    // Cartesian LCAO mode: q_rhs = 3 columns [e_x, e_y, e_z]
    q_rhs_out = 3;
    C0_out.assign(static_cast<size_t>(N) * 3, c64(0.0, 0.0));
    for (int alpha = 0; alpha < 3; ++alpha) {
        c64 eps[3] = {c64(0.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0)};
        eps[alpha] = c64(1.0, 0.0);
        for (const auto& term : init_state.coherent_terms) {
            int a = term.atom_index;
            if (a < 0 || a >= n_at) continue;
            int tl = term.l_core;
            int n_mi = 2 * tl + 1;
            int tq = dipole_rhs_count(tl);
            std::vector<c64> A_dip(static_cast<size_t>(n_mi) * tq, c64(0.0, 0.0));
            compute_angular_dipole_matrix(tl, eps, A_dip.data());
            int a_lmax = get_lmax(a);
            int m_lo = term.include_all_m ? -tl : term.m_core;
            int m_hi = term.include_all_m ? tl : term.m_core;
            for (int m_i = m_lo; m_i <= m_hi; ++m_i) {
                if (m_i < -tl || m_i > tl) continue;
                int im = m_i + tl;
                for (int nu = 0; nu < tq; ++nu) {
                    int l_f = 0, m_f = 0;
                    dipole_col_to_lm(tl, nu, l_f, m_f);
                    if (l_f > a_lmax) continue;
                    c64 M_rad = (tl > 0 && l_f == tl - 1) ? rad_minus : rad_plus;
                    int L_f = lm_to_L(l_f, m_f);
                    c64 w = term.coeff * M_rad * A_dip[static_cast<size_t>(im) * tq + nu];
                    C0_out[static_cast<size_t>(off[a] + L_f) * 3 + alpha] += w;
                }
            }
        }
    }
}

std::vector<DevC64> build_t_diag(const ClusterSpec& cluster,
                                 const RTRPlan& plan,
                                 const TMatrixTable& tmat,
                                 int energy_idx,
                                 bool thermal) {
    validate_tmatrix_norm_mode(tmat.norm_mode);
    int n_at = cluster.n_atoms();
    int N = plan.n_dim;
    std::vector<DevC64> t_diag(N, DevC64(0.0, 0.0));
    const std::vector<int>& off = (static_cast<int>(plan.atom_offset.size()) == n_at + 1)
                                      ? plan.atom_offset
                                      : cluster.atom_offsets();
    for (int a = 0; a < n_at; ++a) {
        int lmax_a = (a < static_cast<int>(plan.atom_lmax.size())) ? plan.atom_lmax[a]
                                                                   : cluster.atom_lmax(a);
        int l_lim = std::min(lmax_a, tmat.l_max);
        int base = off[a];
        for (int l = 0; l <= l_lim; ++l) {
            c64 tl = tmat.t_for_atom(energy_idx, a, l, thermal);
            if (!std::isfinite(tl.real()) || !std::isfinite(tl.imag())) {
                throw std::invalid_argument("Non-finite T-matrix entry in build_t_diag");
            }
            DevC64 dtl = to_dev64(tl);
            for (int m = -l; m <= l; ++m) {
                t_diag[base + lm_to_L(l, m)] = dtl;
            }
        }
    }
    return t_diag;
}

void givens_apply_step(int j, std::vector<c64>& H_col,
                       std::vector<double>& cs, std::vector<c64>& sn,
                       std::vector<c64>& g) {
    for (int i = 0; i < j; ++i) {
        c64 t = cs[i] * H_col[i] + sn[i] * H_col[i + 1];
        H_col[i + 1] = -std::conj(sn[i]) * H_col[i] + cs[i] * H_col[i + 1];
        H_col[i] = t;
    }
    c64 a = H_col[j], b = H_col[j + 1];
    double aa = std::abs(a), ab = std::abs(b);
    double r = std::hypot(aa, ab);
    if (r == 0.0) {
        cs[j] = 1.0; sn[j] = c64(0.0, 0.0);
    } else if (aa == 0.0) {
        cs[j] = 0.0; sn[j] = c64(1.0, 0.0);
        H_col[j] = b; H_col[j + 1] = c64(0.0, 0.0);
    } else {
        double c_val = aa / r;
        c64 phase_a = a / aa;
        c64 s_val = phase_a * std::conj(b) / r;
        cs[j] = c_val; sn[j] = s_val;
        H_col[j] = phase_a * r; H_col[j + 1] = c64(0.0, 0.0);
    }
    c64 gj = g[j];
    g[j] = cs[j] * gj;
    g[j + 1] = -std::conj(sn[j]) * gj;
}

void back_substitute_hessenberg(int k_eff, int stride_rows,
                                const std::vector<c64>& R_mat,
                                const std::vector<c64>& g,
                                std::vector<c64>& y) {
    y.assign(k_eff, c64(0.0, 0.0));
    for (int i = k_eff - 1; i >= 0; --i) {
        c64 sum = g[i];
        for (int j = i + 1; j < k_eff; ++j) {
            sum -= R_mat[static_cast<size_t>(j) * stride_rows + i] * y[j];
        }
        c64 diag = R_mat[static_cast<size_t>(i) * stride_rows + i];
        if (std::abs(diag) > 1e-30) y[i] = sum / diag;
    }
}

struct GpuPropTarget {
    const RTRPlan& near_plan;
    const FmmPlan* fmm_plan = nullptr;
    const ClusterSpec* cluster = nullptr;
    bool is_reciprocity = false;
};

template <typename TScalar, typename TComplex>
void prop_apply_device(const GpuPropTarget& target,
                       const TComplex* d_X,
                       TComplex* d_Y,
                       int q,
                       bool near_only_precond,
                       cudaStream_t stream = nullptr) {
    if (near_only_precond || target.fmm_plan == nullptr) {
        launch_apply_g0_device<TScalar, TComplex>(
            target.near_plan, d_X, d_Y, q, target.is_reciprocity, false, near_only_precond, stream);
    } else {
        apply_fmm_gpu_device<TScalar, TComplex>(
            *target.fmm_plan, *target.cluster, d_X, d_Y, q, target.is_reciprocity, false, stream);
    }
}

void eval_outer_residual_gpu_f64(const GpuPropTarget& target,
                                 const DevC64* d_t_diag,
                                 int N, int q,
                                 const DevC64* d_B_row,
                                 const DevC64* d_X_row,
                                 DevC64* d_R_row,
                                 DevC64* d_tmp1,
                                 DevC64* d_tmp2 = nullptr,
                                 bool allow_f32_far = false,
                                 DevC32* d_in32_scr = nullptr,
                                 DevC32* d_out32_scr = nullptr,
                                 cudaStream_t stream = nullptr) {
    cudaStream_t s = stream;
    if (s == nullptr) {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        s = pool.get_stream();
    }
    size_t sz = static_cast<size_t>(N) * q;
    int grid = static_cast<int>((sz + kBlock1D - 1) / kBlock1D);
    auto apply_mixed_or_full = [&](const DevC64* d_in, DevC64* d_out) {
        if (allow_f32_far && target.fmm_plan != nullptr && !target.fmm_plan->m2l_pairs.empty()) {
            CudaFmmContext& fctx = ensure_fmm_gpu(*target.fmm_plan, *target.cluster);
            if (fctx.pw_M_tot + fctx.pw_L_tot > 8000000ULL) {
                KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
                {
                    std::lock_guard<std::mutex> lk(fctx.exec_mtx);
                    fctx.d_M_buf.free();
                    fctx.d_L_buf.free();
                    fctx.d_up_buf.free();
                }
                if (target.fmm_plan->near_plan && target.fmm_plan->near_plan->n_edges > 0) {
                    launch_apply_g0_device<double, DevC64>(
                        *target.fmm_plan->near_plan, d_in, d_out, q, target.is_reciprocity, false, false, s);
                    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
                    ensure_rtr_gpu(*target.fmm_plan->near_plan).release_f64();
                } else {
                    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_out, 0, sz * sizeof(DevC64), s));
                }
                DeviceBuf<DevC32> d_in32_own, d_out32_own;
                DevC32* d_in32 = d_in32_scr;
                DevC32* d_out32 = d_out32_scr;
                if (d_in32 == nullptr || d_out32 == nullptr) {
                    d_in32_own.alloc(sz);
                    d_out32_own.alloc(sz);
                    d_in32 = d_in32_own.ptr;
                    d_out32 = d_out32_own.ptr;
                }
                k_row_f64_to_row_f32<<<grid, kBlock1D, 0, s>>>(sz, d_in, d_in32);
                KORRINGA_CUDA_CHECK_LAST();
                KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_out32, 0, sz * sizeof(DevC32), s));
                {
                    std::lock_guard<std::mutex> lk(fctx.exec_mtx);
                    if (fctx.has_sph) {
                        launch_sph_fmm_gpu<DevC32>(fctx, d_in32, d_out32, q, target.is_reciprocity, false, s);
                    }
                    if (fctx.has_pw) {
                        launch_pw_unconjugated_gpu<DevC32>(fctx, d_in32, d_out32, q, target.is_reciprocity, true, s);
                    }
                }
                k_accum_row_f32_to_row_f64<<<grid, kBlock1D, 0, s>>>(sz, d_out32, d_out);
                KORRINGA_CUDA_CHECK_LAST();
                if (d_in32_own.ptr != nullptr || d_out32_own.ptr != nullptr) {
                    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
                }
                return;
            }
        }
        prop_apply_device<double, DevC64>(target, d_in, d_out, q, false, s);
        if (allow_f32_far && target.fmm_plan == nullptr && target.near_plan.n_edges >= 10000000) {
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
            ensure_rtr_gpu(target.near_plan).release_f64();
        }
    };

    if (!target.is_reciprocity) {
        apply_mixed_or_full(d_X_row, d_tmp1);
        k_residual_TG0_f64<<<grid, kBlock1D, 0, s>>>(N, q, d_t_diag, d_B_row, d_X_row, d_tmp1, d_R_row);
        KORRINGA_CUDA_CHECK_LAST();
    } else {
        DevC64* d_tx = (d_tmp2 != nullptr) ? d_tmp2 : d_R_row;
        k_scale_rows_add_f64<<<grid, kBlock1D, 0, s>>>(N, q, d_t_diag, d_X_row, nullptr, d_tx, false);
        KORRINGA_CUDA_CHECK_LAST();
        apply_mixed_or_full(d_tx, d_tmp1);
        k_residual_G0T_f64<<<grid, kBlock1D, 0, s>>>(sz, d_B_row, d_X_row, d_tmp1, d_R_row);
        KORRINGA_CUDA_CHECK_LAST();
    }
}

void populate_certificate_and_timings(const ClusterSpec& cluster,
                                      const std::vector<int>& atom_lmax_in,
                                      const GpuPropTarget& target,
                                      const TMatrixTable& tmat,
                                      int energy_idx,
                                      double rel_res,
                                      double est_rho,
                                      const std::string& method_name,
                                      int iters,
                                      int cycles,
                                      double precond_ms,
                                      double solve_ms,
                                      SolverOutput& out) {
    int n_at = cluster.n_atoms();
    int lmin = (n_at > 0) ? 1000 : 0;
    int lmax = 0;
    double tail_sq = 0.0;
    for (int a = 0; a < n_at; ++a) {
        int la = (a < static_cast<int>(atom_lmax_in.size())) ? atom_lmax_in[a]
                                                             : cluster.atom_lmax(a);
        lmin = std::min(lmin, la);
        lmax = std::max(lmax, la);
        if (!tmat.tail_t_norm.empty()) {
            size_t idx = (tmat.tail_t_norm.size() == static_cast<size_t>(n_at))
                             ? static_cast<size_t>(a)
                             : (static_cast<size_t>(energy_idx) * n_at + a);
            if (idx < tmat.tail_t_norm.size()) {
                double tn = tmat.tail_t_norm[idx];
                tail_sq += tn * tn;
            }
        }
    }
    if (n_at == 0) lmin = 0;
    double l_bound = std::sqrt(tail_sq);

    out.certificate.krylov_rel_residual = rel_res;
    out.certificate.lmax_truncation_bound = l_bound;
    out.certificate.fmm_multipole_bound =
        (target.fmm_plan != nullptr) ? target.fmm_plan->multipole_error_bound : 0.0;
    const double rho_clamped = std::clamp(std::isfinite(est_rho) ? est_rho : 0.0, 0.0, 0.95);
    const double resolvent_gain = 1.0 / std::max(0.05, 1.0 - rho_clamped);
    out.certificate.total_estimated_bound =
        2.0 * resolvent_gain * (rel_res + l_bound + out.certificate.fmm_multipole_bound);
    out.certificate.dof_compression_ratio = target.near_plan.dof_compression_ratio;
    out.certificate.lmax_min_used = lmin;
    out.certificate.lmax_max_used = lmax;

    out.timings.preconditioner_ms = precond_ms;
    out.timings.solve_ms = solve_ms;
    out.timings.total_ms = solve_ms;
    out.timings.iterations = iters;
    out.timings.restart_cycles = cycles;
    out.timings.final_rel_residual = rel_res;
    out.timings.estimated_spectral_radius = est_rho;
    out.timings.method_used = method_name;
    out.timings.device_used = "GPU";
    out.timings.formulation_used = target.is_reciprocity ? "Reciprocity" : "Forward";
    std::string prop_str = "GPU-RTR";
    if (target.fmm_plan != nullptr) {
        prop_str = "FmmOctree";
    } else if (!target.near_plan.bond_shells.empty()) {
        const auto* rctx = static_cast<const RtrGpuContext*>(target.near_plan.gpu_ctx.get());
        prop_str = (rctx != nullptr && (rctx->has_grouped_f32 || rctx->has_grouped_f64))
                       ? "GPU-GroupedRecip"
                       : "GPU-ShellGEMM";
    }
    out.timings.propagator_used = prop_str;
    out.timings.simd_isa_used = "CUDA-sm86";
    out.timings.host_rss_mib = std::max(peak_host_rss_mib(), current_host_rss_mib());
    out.timings.gpu_vram_mib = vram_used_mib_impl();
}

// ============================================================================
// Variable-Block GPU P2_core Spatial Partitioning & Factorization
// ============================================================================
struct P2CoreGPU {
    bool uniform_mode = true;
    bool identity_only = false;
    bool is_transpose = false;
    int n_full = 0;
    int k_core = 8;
    int n_ch = 0;
    int N_full = 0;
    int n_tail = 0;
    int N_tail = 0;
    int N = 0;
    int q = 0;

    // Uniform fast path buffers
    DeviceBuf<int> d_full_atoms;
    DeviceBuf<DevC32> d_full_mats;
    DeviceBuf<DevC32*> d_A_ptrs;
    DeviceBuf<int> d_full_ipiv;
    DeviceBuf<int> d_full_info;
    DeviceBuf<DevC32> d_full_rhs;
    DeviceBuf<DevC32*> d_B_ptrs;
    DeviceBuf<DevC32> d_full_work;

    DeviceBuf<int> d_tail_atoms;
    DeviceBuf<DevC32> d_tail_mat;
    DeviceBuf<int> d_tail_ipiv;
    DeviceBuf<int> d_tail_info;
    DeviceBuf<DevC32> d_tail_rhs;
    DeviceBuf<DevC32> d_tail_work;

    // Variable-block general path buffers (when adaptive_lmax is active)
    struct VarBlock {
        int n_sub = 0;
        int N_sub = 0;
        DeviceBuf<int> d_atoms;
        DeviceBuf<int> d_row_map;
        DeviceBuf<DevC32> d_mat;
        DeviceBuf<int> d_ipiv;
        DeviceBuf<int> d_info;
        DeviceBuf<DevC32> d_rhs;
        DeviceBuf<DevC32> d_work;
    };
    std::vector<VarBlock> var_blocks;

    void ensure_rhs_cols(int q_rhs, cudaStream_t stream = nullptr) {
        if (q_rhs == q) return;
        q = q_rhs;
        if (identity_only) return;
        if (!uniform_mode) {
            for (auto& vb : var_blocks) {
                vb.d_rhs.alloc(static_cast<size_t>(vb.N_sub) * q);
            }
            return;
        }
        if (n_full > 0) {
            cudaStream_t s = stream;
            if (s == nullptr) {
                auto& pool = CudaWorkspacePool::instance();
                std::lock_guard<std::mutex> lk(pool.mtx);
                s = pool.get_stream();
            }
            size_t rhs_stride = static_cast<size_t>(N_full) * q;
            d_full_rhs.alloc(static_cast<size_t>(n_full) * rhs_stride);
            std::vector<DevC32*> h_B(n_full);
            for (int b = 0; b < n_full; ++b) h_B[b] = d_full_rhs.ptr + static_cast<size_t>(b) * rhs_stride;
            d_B_ptrs.upload_async(h_B.data(), n_full, s);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
        }
        if (n_tail > 0) d_tail_rhs.alloc(static_cast<size_t>(N_tail) * q);
    }

    void init(const ClusterSpec& cluster, int seed_atom, const RTRPlan& plan,
              const DevC32* d_t32, int q_rhs, int p2_k_req, bool transpose_system = false,
              cudaStream_t stream = nullptr) {
        int n_at = cluster.n_atoms();
        N = plan.n_dim;
        q = q_rhs;
        is_transpose = transpose_system;
        if (plan.n_edges == 0) {
            identity_only = true;
            n_full = 0;
            n_tail = 0;
            var_blocks.clear();
            return;
        }
        identity_only = false;
        const RtrGpuContext& rctx = ensure_rtr_gpu(plan);
        uniform_mode = rctx.is_uniform;

        auto dist2 = [&](int a, int b) -> double {
            double dx = cluster.atoms[a].x - cluster.atoms[b].x;
            double dy = cluster.atoms[a].y - cluster.atoms[b].y;
            double dz = cluster.atoms[a].z - cluster.atoms[b].z;
            return dx * dx + dy * dy + dz * dz;
        };

        int k_req = std::max(1, std::min(p2_k_req, n_at));
        int em = std::clamp(seed_atom, 0, std::max(0, n_at - 1));
        std::vector<int> order(n_at);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return dist2(a, em) < dist2(b, em); });

        size_t free_bytes = 0, total_bytes = 0;
        KORRINGA_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        size_t budget = std::min(static_cast<size_t>(512ULL * 1024 * 1024),
                                 static_cast<size_t>(0.35 * static_cast<double>(free_bytes)));

        std::vector<std::vector<int>> blocks;
        std::vector<bool> assigned(n_at, false);
        size_t bytes_used = 0;
        for (int seed : order) {
            if (assigned[seed]) continue;
            std::vector<int> avail;
            for (int a = 0; a < n_at; ++a) if (!assigned[a]) avail.push_back(a);
            int take = std::min(k_req, static_cast<int>(avail.size()));
            auto by_d = [&](int a, int b) { return dist2(a, seed) < dist2(b, seed); };
            if (take < static_cast<int>(avail.size())) {
                std::nth_element(avail.begin(), avail.begin() + take, avail.end(), by_d);
            }
            std::sort(avail.begin(), avail.begin() + take, by_d);
            std::vector<int> blk(avail.begin(), avail.begin() + take);
            size_t blk_dim = 0;
            for (int a : blk) blk_dim += n_channels(rctx.atom_lmax[a]);
            size_t blk_bytes = blk_dim * blk_dim * sizeof(DevC32);
            if (!blocks.empty() && bytes_used + blk_bytes > budget) break;
            for (int a : blk) assigned[a] = true;
            blocks.push_back(std::move(blk));
            bytes_used += blk_bytes;
        }

        cudaStream_t s = stream;
        cublasHandle_t cublas = nullptr;
        cusolverDnHandle_t cusolver = nullptr;
        {
            auto& pool = CudaWorkspacePool::instance();
            std::lock_guard<std::mutex> lk(pool.mtx);
            if (s == nullptr) s = pool.get_stream();
            cublas = pool.get_cublas();
            cusolver = pool.get_cusolver();
        }

        int d_stride = math::wigner_d_total_size(plan.max_lmax);
        int gax_stride = gax_size_per_r(plan.max_lmax);
        size_t cache_bytes = (2 * plan.max_lmax + 1 + gax_stride) * sizeof(DevC32) + d_stride * sizeof(float);
        bool use_smem = (cache_bytes <= 44000);
        size_t smem = use_smem ? cache_bytes : ((2 * plan.max_lmax + 1) * sizeof(DevC32));

        if (!uniform_mode) {
            n_full = 0; n_tail = 0;
            var_blocks.resize(blocks.size());
            for (size_t b = 0; b < blocks.size(); ++b) {
                auto& vb = var_blocks[b];
                vb.n_sub = static_cast<int>(blocks[b].size());
                std::vector<int> rmap;
                for (int a : blocks[b]) {
                    int off_a = rctx.atom_off[a];
                    int nch_a = n_channels(rctx.atom_lmax[a]);
                    for (int L = 0; L < nch_a; ++L) rmap.push_back(off_a + L);
                }
                vb.N_sub = static_cast<int>(rmap.size());
                vb.d_atoms.upload_async(blocks[b].data(), vb.n_sub, s);
                vb.d_row_map.upload_async(rmap.data(), vb.N_sub, s);
                vb.d_mat.alloc(static_cast<size_t>(vb.N_sub) * vb.N_sub);
                vb.d_ipiv.alloc(vb.N_sub);
                vb.d_info.alloc(1);
                vb.d_rhs.alloc(static_cast<size_t>(vb.N_sub) * q);

                dim3 grid(vb.n_sub, vb.n_sub);
                k_assemble_subblock_gpu_f32<<<grid, 256, smem, s>>>(
                    vb.n_sub, false, is_transpose, plan.max_n_ch, plan.max_lmax, d_stride, gax_stride, use_smem,
                    vb.d_atoms.ptr, rctx.d_atom_off.ptr, rctx.d_atom_lmax.ptr,
                    rctx.d_row_ptr.ptr, rctx.d_col_idx.ptr,
                    rctx.d_r_idx.ptr, rctx.d_theta_idx.ptr, rctx.d_phi_f32.ptr,
                    rctx.d_edge_l_eff.ptr, rctx.d_taper_weights.ptr,
                    rctx.d_tables_f32.ptr, rctx.d_gax_f32.ptr, d_t32, vb.d_mat.ptr);
                KORRINGA_CUDA_CHECK_LAST();

                int lwork = 0;
                KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf_bufferSize(
                    cusolver, vb.N_sub, vb.N_sub, reinterpret_cast<cuComplex*>(vb.d_mat.ptr),
                    vb.N_sub, &lwork));
                vb.d_work.alloc(std::max(1, lwork));
                KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf(
                    cusolver, vb.N_sub, vb.N_sub, reinterpret_cast<cuComplex*>(vb.d_mat.ptr),
                    vb.N_sub, reinterpret_cast<cuComplex*>(vb.d_work.ptr),
                    vb.d_ipiv.ptr, vb.d_info.ptr));
                KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
            }
            return;
        }

        var_blocks.clear();
        k_core = k_req;
        n_ch = plan.max_n_ch;
        N_full = k_core * n_ch;
        n_full = 0; n_tail = 0; N_tail = 0;
        std::vector<int> full_atoms, tail_atoms;
        for (const auto& blk : blocks) {
            if (static_cast<int>(blk.size()) == k_core) {
                full_atoms.insert(full_atoms.end(), blk.begin(), blk.end());
                ++n_full;
            } else {
                tail_atoms = blk;
                n_tail = static_cast<int>(blk.size());
                N_tail = n_tail * n_ch;
            }
        }

        if (n_full > 0) {
            d_full_atoms.upload_async(full_atoms.data(), full_atoms.size(), s);
            size_t mat_stride = static_cast<size_t>(N_full) * N_full;
            size_t rhs_stride = static_cast<size_t>(N_full) * q;
            d_full_mats.alloc(static_cast<size_t>(n_full) * mat_stride);
            d_full_ipiv.alloc(static_cast<size_t>(n_full) * N_full);
            d_full_info.alloc(n_full);
            d_full_rhs.alloc(static_cast<size_t>(n_full) * rhs_stride);

            std::vector<DevC32*> h_A(n_full), h_B(n_full);
            for (int b = 0; b < n_full; ++b) {
                h_A[b] = d_full_mats.ptr + static_cast<size_t>(b) * mat_stride;
                h_B[b] = d_full_rhs.ptr + static_cast<size_t>(b) * rhs_stride;
            }
            d_A_ptrs.upload_async(h_A.data(), n_full, s);
            d_B_ptrs.upload_async(h_B.data(), n_full, s);

            for (int b = 0; b < n_full; ++b) {
                dim3 grid(k_core, k_core);
                k_assemble_subblock_gpu_f32<<<grid, 256, smem, s>>>(
                    k_core, true, is_transpose, n_ch, plan.max_lmax, d_stride, gax_stride, use_smem,
                    d_full_atoms.ptr + b * k_core,
                    rctx.d_atom_off.ptr, rctx.d_atom_lmax.ptr,
                    rctx.d_row_ptr.ptr, rctx.d_col_idx.ptr,
                    rctx.d_r_idx.ptr, rctx.d_theta_idx.ptr, rctx.d_phi_f32.ptr,
                    rctx.d_edge_l_eff.ptr, rctx.d_taper_weights.ptr,
                    rctx.d_tables_f32.ptr, rctx.d_gax_f32.ptr, d_t32, h_A[b]);
                KORRINGA_CUDA_CHECK_LAST();
            }

            if (N_full > 128) {
                int lwork = 0;
                KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf_bufferSize(
                    cusolver, N_full, N_full, reinterpret_cast<cuComplex*>(d_full_mats.ptr),
                    N_full, &lwork));
                d_full_work.alloc(std::max(1, lwork));
                for (int b = 0; b < n_full; ++b) {
                    KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf(
                        cusolver, N_full, N_full, reinterpret_cast<cuComplex*>(h_A[b]), N_full,
                        reinterpret_cast<cuComplex*>(d_full_work.ptr),
                        d_full_ipiv.ptr + static_cast<size_t>(b) * N_full,
                        d_full_info.ptr + b));
                }
            } else {
                KORRINGA_CUBLAS_CHECK(cublasCgetrfBatched(
                    cublas, N_full, reinterpret_cast<cuComplex* const*>(d_A_ptrs.ptr), N_full,
                    d_full_ipiv.ptr, d_full_info.ptr, n_full));
            }
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
        }

        if (n_tail > 0) {
            d_tail_atoms.upload_async(tail_atoms.data(), n_tail, s);
            d_tail_mat.alloc(static_cast<size_t>(N_tail) * N_tail);
            d_tail_ipiv.alloc(N_tail);
            d_tail_info.alloc(1);
            d_tail_rhs.alloc(static_cast<size_t>(N_tail) * q);

            dim3 grid(n_tail, n_tail);
            k_assemble_subblock_gpu_f32<<<grid, 256, smem, s>>>(
                n_tail, true, is_transpose, n_ch, plan.max_lmax, d_stride, gax_stride, use_smem,
                d_tail_atoms.ptr,
                rctx.d_atom_off.ptr, rctx.d_atom_lmax.ptr,
                rctx.d_row_ptr.ptr, rctx.d_col_idx.ptr,
                rctx.d_r_idx.ptr, rctx.d_theta_idx.ptr, rctx.d_phi_f32.ptr,
                rctx.d_edge_l_eff.ptr, rctx.d_taper_weights.ptr,
                rctx.d_tables_f32.ptr, rctx.d_gax_f32.ptr, d_t32, d_tail_mat.ptr);
            KORRINGA_CUDA_CHECK_LAST();

            int lwork = 0;
            KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf_bufferSize(
                cusolver, N_tail, N_tail, reinterpret_cast<cuComplex*>(d_tail_mat.ptr),
                N_tail, &lwork));
            d_tail_work.alloc(std::max(1, lwork));
            KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf(
                cusolver, N_tail, N_tail, reinterpret_cast<cuComplex*>(d_tail_mat.ptr), N_tail,
                reinterpret_cast<cuComplex*>(d_tail_work.ptr), d_tail_ipiv.ptr, d_tail_info.ptr));
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(s));
        }
    }

    template <typename TSrc>
    void apply(const TSrc* d_V_row, DevC32* d_Z_row_f32, cudaStream_t stream = nullptr) {
        cudaStream_t s = stream;
        cublasHandle_t cublas = nullptr;
        cusolverDnHandle_t cusolver = nullptr;
        {
            auto& pool = CudaWorkspacePool::instance();
            std::lock_guard<std::mutex> lk(pool.mtx);
            if (s == nullptr) s = pool.get_stream();
            cublas = pool.get_cublas();
            cusolver = pool.get_cusolver();
        }
        size_t sz = static_cast<size_t>(N) * q;
        if constexpr (std::is_same_v<TSrc, DevC32>) {
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_Z_row_f32, d_V_row, sz * sizeof(DevC32),
                                                cudaMemcpyDeviceToDevice, s));
        } else {
            k_row_f64_to_row_f32<<<static_cast<int>((sz + kBlock1D - 1) / kBlock1D), kBlock1D, 0, s>>>(
                sz, d_V_row, d_Z_row_f32);
            KORRINGA_CUDA_CHECK_LAST();
        }
        if (identity_only) return;

        if (!uniform_mode) {
            for (auto& vb : var_blocks) {
                int g = (vb.N_sub * q + 255) / 256;
                k_gather_p2_var_f32<TSrc><<<g, 256, 0, s>>>(vb.N_sub, q, vb.d_row_map.ptr, d_V_row, vb.d_rhs.ptr);
                KORRINGA_CUDA_CHECK_LAST();
                KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrs(
                    cusolver, CUBLAS_OP_N, vb.N_sub, q,
                    reinterpret_cast<const cuComplex*>(vb.d_mat.ptr), vb.N_sub,
                    vb.d_ipiv.ptr, reinterpret_cast<cuComplex*>(vb.d_rhs.ptr), vb.N_sub,
                    vb.d_info.ptr));
                k_scatter_p2_var_f32<<<g, 256, 0, s>>>(vb.N_sub, q, vb.d_row_map.ptr, vb.d_rhs.ptr, d_Z_row_f32);
                KORRINGA_CUDA_CHECK_LAST();
            }
            return;
        }

        if (n_full > 0) {
            dim3 g_blk((N_full * q + 255) / 256, n_full);
            k_gather_p2_uniform_f32<TSrc><<<g_blk, 256, 0, s>>>(
                n_full, k_core, n_ch, q, N, d_full_atoms.ptr, d_V_row, d_full_rhs.ptr);
            KORRINGA_CUDA_CHECK_LAST();

            if (n_full == 1 && N_full > 128) {
                KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrs(
                    cusolver, CUBLAS_OP_N, N_full, q,
                    reinterpret_cast<const cuComplex*>(d_full_mats.ptr), N_full,
                    d_full_ipiv.ptr, reinterpret_cast<cuComplex*>(d_full_rhs.ptr), N_full,
                    d_full_info.ptr));
            } else {
                int h_info = 0;
                KORRINGA_CUBLAS_CHECK(cublasCgetrsBatched(
                    cublas, CUBLAS_OP_N, N_full, q,
                    reinterpret_cast<const cuComplex* const*>(d_A_ptrs.ptr), N_full,
                    d_full_ipiv.ptr, reinterpret_cast<cuComplex* const*>(d_B_ptrs.ptr), N_full,
                    &h_info, n_full));
            }
            k_scatter_p2_uniform_f32<<<g_blk, 256, 0, s>>>(
                n_full, k_core, n_ch, q, d_full_atoms.ptr, d_full_rhs.ptr, d_Z_row_f32);
            KORRINGA_CUDA_CHECK_LAST();
        }
        if (n_tail > 0) {
            dim3 g_blk((N_tail * q + 255) / 256, 1);
            k_gather_p2_uniform_f32<TSrc><<<g_blk, 256, 0, s>>>(
                1, n_tail, n_ch, q, N, d_tail_atoms.ptr, d_V_row, d_tail_rhs.ptr);
            KORRINGA_CUDA_CHECK_LAST();
            KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrs(
                cusolver, CUBLAS_OP_N, N_tail, q,
                reinterpret_cast<const cuComplex*>(d_tail_mat.ptr), N_tail,
                d_tail_ipiv.ptr, reinterpret_cast<cuComplex*>(d_tail_rhs.ptr), N_tail,
                d_tail_info.ptr));
            k_scatter_p2_uniform_f32<<<g_blk, 256, 0, s>>>(
                1, n_tail, n_ch, q, d_tail_atoms.ptr, d_tail_rhs.ptr, d_Z_row_f32);
            KORRINGA_CUDA_CHECK_LAST();
        }
    }
};

// ============================================================================
// GPU Solver Implementations (SS, DenseLU, DenseLU_FP16, FGMRES, CBS)
// ============================================================================
double estimate_spectral_radius_gpu(const GpuPropTarget& target,
                                    const std::vector<DevC64>& t_diag,
                                    int n_steps = 3) {
    int N = target.near_plan.n_dim;
    if (N <= 0 || (target.fmm_plan == nullptr && target.near_plan.n_edges <= 0)) return 0.0;
    std::vector<DevC32> h_t32(N), h_v(N);
    double nrm2 = 0.0;
    for (int i = 0; i < N; ++i) {
        h_t32[i] = DevC32(t_diag[i]);
        float re = std::sin(1.2345f * static_cast<float>(i + 1));
        float im = std::cos(0.7891f * static_cast<float>(i + 1));
        h_v[i] = DevC32(re, im);
        nrm2 += static_cast<double>(re) * re + static_cast<double>(im) * im;
    }
    float inv_n = static_cast<float>(1.0 / std::sqrt(nrm2));
    for (int i = 0; i < N; ++i) h_v[i] *= inv_n;

    ScopedArena arena(4 * ScopedArena::align256(static_cast<size_t>(N) * sizeof(DevC32)));
    DevC32* d_t32 = arena.slice<DevC32>(N);
    DevC32* d_v = arena.slice<DevC32>(N);
    DevC32* d_w = arena.slice<DevC32>(N);
    DevC32* d_tmp = arena.slice<DevC32>(N);
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
        cublas = pool.get_cublas();
    }
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_t32, h_t32.data(), N * sizeof(DevC32), cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_v, h_v.data(), N * sizeof(DevC32), cudaMemcpyHostToDevice, stream));

    int grid = (N + kBlock1D - 1) / kBlock1D;
    double rho = 0.0;
    for (int s = 0; s < std::max(1, n_steps); ++s) {
        if (!target.is_reciprocity) {
            prop_apply_device<float, DevC32>(target, d_v, d_w, 1, false, stream);
            k_scale_rows_add_f32<<<grid, kBlock1D, 0, stream>>>(N, 1, d_t32, d_w, nullptr, d_v, false);
            KORRINGA_CUDA_CHECK_LAST();
        } else {
            k_scale_rows_add_f32<<<grid, kBlock1D, 0, stream>>>(N, 1, d_t32, d_v, nullptr, d_tmp, false);
            KORRINGA_CUDA_CHECK_LAST();
            prop_apply_device<float, DevC32>(target, d_tmp, d_v, 1, false, stream);
        }
        float nrm = 0.0f;
        KORRINGA_CUBLAS_CHECK(cublasScnrm2(cublas, N, reinterpret_cast<const cuComplex*>(d_v), 1, &nrm));
        rho = static_cast<double>(nrm);
        if (nrm <= 1e-20f) {
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            return 0.0;
        }
        float inv = 1.0f / nrm;
        KORRINGA_CUBLAS_CHECK(cublasCsscal(cublas, N, &inv, reinterpret_cast<cuComplex*>(d_v), 1));
    }
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    return rho;
}

inline int compute_lu_rhs_panel_cap(int N, int q) noexcept {
    int cap = std::max(1, static_cast<int>((64ULL * 1024 * 1024) /
                                           std::max<size_t>(1, static_cast<size_t>(N) * 6 * sizeof(DevC64))));
    return std::min(q, cap);
}

inline int compute_iter_panel_cap(const GpuPropTarget& target, int N, int q,
                                  int m, bool use_inner_f64, bool is_cbs) noexcept {
    int batch_cap = std::min(q, 32);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        size_t basis_bytes = use_inner_f64 ? sizeof(DevC64) : sizeof(DevC32);
        size_t per_col = 0;
        if (is_cbs) {
            per_col = static_cast<size_t>(N) * 8 * sizeof(DevC64);
        } else if (use_inner_f64) {
            per_col = static_cast<size_t>(2 * (m + 2)) * N * basis_bytes +
                      static_cast<size_t>(N) * 8 * sizeof(DevC64);
        } else {
            // Reflects ScopedArena aliasing when !use_inner_f64 (d_tmp1/d_tmp2/d_W_row32/d_tmp_col32, plus d_W_col64/d_R_row into Z_ptr & d_P1_32 into d_G0_row32)
            size_t fixed64_cols = (m >= 4) ? 2ULL : ((m >= 2) ? 3ULL : 4ULL);
            size_t f32_cols = static_cast<size_t>(2 * m) + (target.is_reciprocity ? 6ULL : 5ULL);
            per_col = f32_cols * N * sizeof(DevC32) +
                      fixed64_cols * static_cast<size_t>(N) * sizeof(DevC64);
        }
        size_t q_pw_est = 1;
        size_t fixed_reserve = 0;
        if (target.fmm_plan != nullptr) {
            if (target.fmm_plan->gpu_ctx != nullptr) {
                const auto* fctx = static_cast<const CudaFmmContext*>(target.fmm_plan->gpu_ctx);
                size_t pw_col = (fctx->pw_M_tot + fctx->pw_L_tot) *
                                (use_inner_f64 || is_cbs ? sizeof(DevC64) : sizeof(DevC32));
                size_t pw_ml_res = pw_col;
                const size_t reserve_b_pw = vram_reserve_bytes();
                const size_t avail_b_pw = (free_b > reserve_b_pw) ? (free_b - reserve_b_pw) : 0;
                const size_t pw_cap_bytes = static_cast<size_t>(0.5 * static_cast<double>(avail_b_pw));
                if (!use_inner_f64 && !is_cbs && pw_col > 0) {
                    q_pw_est = std::max<size_t>(1, pw_cap_bytes / pw_col);
                    pw_ml_res = pw_col * q_pw_est;
                } else {
                    pw_ml_res = std::min<size_t>(pw_col, pw_cap_bytes);
                }
                size_t f64_near_res = (!use_inner_f64 && !is_cbs && target.near_plan.n_edges > 0)
                                          ? std::min<size_t>(180ULL * 1024 * 1024, static_cast<size_t>(target.near_plan.n_edges) * 24ULL)
                                          : 0ULL;
                fixed_reserve = pw_ml_res + 160ULL * 1024 * 1024 + f64_near_res;
            } else {
                fixed_reserve = 400ULL * 1024 * 1024;
            }
        } else if (!use_inner_f64 && !is_cbs && target.near_plan.n_edges >= 10000000) {
            size_t f64_tab_bytes = target.near_plan.d_tables_f64.size() * sizeof(double) +
                                   target.near_plan.gax_tables_f64.size() * sizeof(DevC64);
            fixed_reserve = std::min<size_t>(360ULL * 1024 * 1024, f64_tab_bytes + 64ULL * 1024 * 1024);
        }
        const size_t reserve_b = vram_reserve_bytes();
        const size_t avail_net = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        size_t avail = (avail_net > fixed_reserve) ? (avail_net - fixed_reserve) : 0;
        size_t budget = static_cast<size_t>(0.25 * static_cast<double>(avail));
        int vram_cap = std::max(1, static_cast<int>(budget / std::max<size_t>(1, per_col)));
        if (q_pw_est >= 2 && vram_cap > static_cast<int>(q_pw_est) &&
            vram_cap < static_cast<int>(2 * q_pw_est)) {
            vram_cap = static_cast<int>(q_pw_est);
        }
        batch_cap = std::min(batch_cap, vram_cap);
    }
    return std::max(1, batch_cap);
}

SolverOutput solve_ss_gpu(const ClusterSpec& cluster,
                          const std::vector<int>& atom_lmax_in,
                          const GpuPropTarget& target,
                          const TMatrixTable& tmat,
                          int energy_idx,
                          const std::vector<DevC64>& t_diag,
                          const c64* B_row_full,
                          int q) {
    auto t0 = std::chrono::steady_clock::now();
    int N = target.near_plan.n_dim;
    size_t sz_full = static_cast<size_t>(N) * q;

    cudaStream_t stream = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
    }
    int q_cap = compute_iter_panel_cap(target, N, q, 1, true, true);
    DeviceBuf<DevC64> d_t64(N);
    d_t64.upload_async(t_diag.data(), N, stream);

    size_t max_blk = static_cast<size_t>(N) * q_cap;
    DeviceBuf<DevC64> d_B(max_blk), d_tmp(max_blk), d_C(max_blk);
    SolverOutput out;
    out.n_atoms = cluster.n_atoms();
    out.n_dim = N;
    out.q_rhs = q;
    out.formulation_used = target.is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row_full, B_row_full + sz_full);
    out.C_total.resize(sz_full);

    std::vector<c64> h_B_blk, h_C_blk;
    for (int col0 = 0; col0 < q; col0 += q_cap) {
        int qb = std::min(q_cap, q - col0);
        size_t sz = static_cast<size_t>(N) * qb;
        if (qb == q) {
            d_B.upload_async(reinterpret_cast<const DevC64*>(B_row_full), sz, stream);
        } else {
            h_B_blk.resize(sz);
            for (int r = 0; r < N; ++r) {
                std::copy_n(B_row_full + static_cast<size_t>(r) * q + col0, qb, h_B_blk.data() + static_cast<size_t>(r) * qb);
            }
            d_B.upload_async(reinterpret_cast<const DevC64*>(h_B_blk.data()), sz, stream);
        }
        int grid = static_cast<int>((sz + kBlock1D - 1) / kBlock1D);
        if (!target.is_reciprocity) {
            prop_apply_device<double, DevC64>(target, d_B.ptr, d_tmp.ptr, qb, false, stream);
            k_scale_rows_add_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_t64.ptr, d_tmp.ptr, d_B.ptr, d_C.ptr, true);
            KORRINGA_CUDA_CHECK_LAST();
        } else {
            // Single-scattering Reciprocity: W = P + (G^0)^T (T * P)
            k_scale_rows_add_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_t64.ptr, d_B.ptr, nullptr, d_tmp.ptr, false);
            KORRINGA_CUDA_CHECK_LAST();
            prop_apply_device<double, DevC64>(target, d_tmp.ptr, d_C.ptr, qb, false, stream);
            k_add_vec<DevC64><<<grid, kBlock1D, 0, stream>>>(sz, d_B.ptr, d_C.ptr, d_C.ptr);
            KORRINGA_CUDA_CHECK_LAST();
        }
        if (qb == q) {
            d_C.download_async(reinterpret_cast<DevC64*>(out.C_total.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            h_C_blk.resize(sz);
            d_C.download_async(reinterpret_cast<DevC64*>(h_C_blk.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int r = 0; r < N; ++r) {
                std::copy_n(h_C_blk.data() + static_cast<size_t>(r) * qb, qb,
                            out.C_total.data() + static_cast<size_t>(r) * q + col0);
            }
        }
    }

    populate_certificate_and_timings(cluster, atom_lmax_in, target, tmat, energy_idx, 0.0, 0.0,
                                     "SingleScattering", 0, 0, 0.0, elapsed_ms(t0), out);
    return out;
}

inline size_t live_vram_budget_bytes() noexcept {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return vram_budget_bytes_from_free(free_b);
}

inline size_t estimate_dense_lu_bytes(int N, int q, bool is_fp64, bool is_fp16) noexcept {
    const size_t n_sz = static_cast<size_t>(std::max(0, N));
    const size_t q_p = static_cast<size_t>(std::min(std::max(1, q), 32));
    if (is_fp64) {
        return 16ULL * n_sz * n_sz + 96ULL * n_sz * q_p + 128ULL * 1024 * 1024;
    }
    if (is_fp16) {
        const size_t nb = (N >= 2048) ? 256ULL : std::min<size_t>(128ULL, std::max<size_t>(1ULL, n_sz));
        const size_t n_pad = (n_sz + 7ULL) & ~7ULL;
        const size_t nb_pad = (nb + 7ULL) & ~7ULL;
        return 4ULL * n_sz * n_sz + 8ULL * n_sz * nb +
               8ULL * nb_pad * nb + 8ULL * (nb + 64ULL) * nb +
               4ULL * n_pad * nb + 104ULL * n_sz * q_p + 64ULL * 1024 * 1024;
    }
    return 8ULL * n_sz * n_sz + 104ULL * n_sz * q_p + 96ULL * 1024 * 1024;
}

inline size_t estimate_fgmres_bytes(int N, int q_pan, int m, bool use_inner_f64) noexcept {
    const size_t n_sz = static_cast<size_t>(std::max(0, N));
    const size_t qp = static_cast<size_t>(std::max(1, q_pan));
    const size_t m_sz = static_cast<size_t>(std::max(1, m));
    const size_t per_col = use_inner_f64
                               ? (16ULL * (2ULL * m_sz + 5ULL) + 32ULL) * n_sz
                               : (8ULL * (2ULL * m_sz + 5ULL) + 32ULL) * n_sz;
    return per_col * qp + 64ULL * 1024 * 1024;
}

bool solve_dense_lu_gpu_fp32(const ClusterSpec& cluster,
                             const std::vector<int>& atom_lmax_in,
                             const GpuPropTarget& target,
                             const TMatrixTable& tmat,
                             int energy_idx,
                             const std::vector<DevC64>& t_diag,
                             const c64* B_row_full,
                             int q,
                             const SolverConfig& cfg,
                             double est_rho,
                             SolverOutput& out_res) {
    auto t0 = std::chrono::steady_clock::now();
    const RTRPlan& plan = target.near_plan;
    int N = plan.n_dim;
    size_t sz_full = static_cast<size_t>(N) * q;

    const size_t b_vram = live_vram_budget_bytes();
    const size_t est_bytes = estimate_dense_lu_bytes(N, q, false, false);
    if (b_vram > 0 && est_bytes > b_vram) {
        out_res.timings.fallback_reason = "gpu_vram_insufficient";
        return false;
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
        cublas = pool.get_cublas();
        cusolver = pool.get_cusolver();
    }

    DeviceBuf<DevC32> d_A32(static_cast<size_t>(N) * N), d_t32(N);
    DeviceBuf<DevC64> d_t64(N);
    DeviceBuf<int> d_ipiv(N), d_info(1);
    d_t64.upload_async(t_diag.data(), N, stream);
    std::vector<DevC32> h_t32(N);
    for (int i = 0; i < N; ++i) h_t32[i] = DevC32(t_diag[i]);
    d_t32.upload_async(h_t32.data(), N, stream);

    launch_assemble_system_gpu<float, DevC32, DevC32>(plan, d_t32.ptr, d_A32.ptr, target.is_reciprocity, stream);

    int lwork = 0;
    KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf_bufferSize(
        cusolver, N, N, reinterpret_cast<cuComplex*>(d_A32.ptr), N, &lwork));
    DeviceBuf<DevC32> d_work(std::max(1, lwork));
    KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf(
        cusolver, N, N, reinterpret_cast<cuComplex*>(d_A32.ptr), N,
        reinterpret_cast<cuComplex*>(d_work.ptr), d_ipiv.ptr, d_info.ptr));
    int h_info = 0;
    d_info.download_async(&h_info, 1, stream);
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (h_info != 0) throw std::runtime_error("cusolverDnCgetrf failed info=" + std::to_string(h_info));
    d_work.free();

    int qb_cap = compute_lu_rhs_panel_cap(N, q);
    size_t sz_max = static_cast<size_t>(N) * qb_cap;
    DeviceBuf<DevC64> d_B_row(sz_max), d_X_row(sz_max), d_R_row(sz_max), d_tmp1(sz_max), d_tmp2(sz_max);
    DeviceBuf<DevC32> d_X_col32(sz_max);

    SolverOutput out;
    out.n_atoms = cluster.n_atoms();
    out.n_dim = N;
    out.q_rhs = q;
    out.formulation_used = target.is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row_full, B_row_full + sz_full);
    out.C_total.resize(sz_full);

    double sum_b2 = 0.0, sum_r2 = 0.0;
    int max_ref_steps = 0;
    std::vector<c64> h_B_blk, h_X_blk;

    for (int col0 = 0; col0 < q; col0 += qb_cap) {
        int qb = std::min(qb_cap, q - col0);
        size_t sz = static_cast<size_t>(N) * qb;
        if (qb == q) {
            d_B_row.upload_async(reinterpret_cast<const DevC64*>(B_row_full), sz, stream);
        } else {
            h_B_blk.resize(sz);
            for (int r = 0; r < N; ++r) {
                std::copy_n(B_row_full + static_cast<size_t>(r) * q + col0, qb,
                            h_B_blk.data() + static_cast<size_t>(r) * qb);
            }
            d_B_row.upload_async(reinterpret_cast<const DevC64*>(h_B_blk.data()), sz, stream);
        }

        int grid = static_cast<int>((sz + kBlock1D - 1) / kBlock1D);
        k_row_f64_to_col_f32_scaled<<<grid, kBlock1D, 0, stream>>>(N, qb, d_B_row.ptr, d_X_col32.ptr, 1.0);
        KORRINGA_CUDA_CHECK_LAST();
        KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrs(
            cusolver, CUBLAS_OP_N, N, qb, reinterpret_cast<const cuComplex*>(d_A32.ptr), N,
            d_ipiv.ptr, reinterpret_cast<cuComplex*>(d_X_col32.ptr), N, d_info.ptr));
        k_col_f32_to_row_f64_accum<<<grid, kBlock1D, 0, stream>>>(N, qb, d_X_col32.ptr, d_X_row.ptr, 1.0, false);
        KORRINGA_CUDA_CHECK_LAST();

        double b_norm = 0.0;
        KORRINGA_CUBLAS_CHECK(cublasDznrm2(
            cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_B_row.ptr), 1, &b_norm));
        eval_outer_residual_gpu_f64(target, d_t64.ptr, N, qb, d_B_row.ptr, d_X_row.ptr,
                                    d_R_row.ptr, d_tmp1.ptr, d_tmp2.ptr, false, nullptr, nullptr, stream);
        double r_norm = 0.0;
        KORRINGA_CUBLAS_CHECK(cublasDznrm2(
            cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_R_row.ptr), 1, &r_norm));
        double rel_blk = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;

        int ref_steps = 0;
        if (cfg.precision != PrecisionMode::FP32 && cfg.max_refinement_steps > 0) {
            for (int it = 0; it < cfg.max_refinement_steps; ++it) {
                if (rel_blk <= cfg.refinement_tol || r_norm == 0.0) break;
                k_row_f64_to_col_f32_scaled<<<grid, kBlock1D, 0, stream>>>(N, qb, d_R_row.ptr, d_X_col32.ptr, 1.0 / r_norm);
                KORRINGA_CUDA_CHECK_LAST();
                KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrs(
                    cusolver, CUBLAS_OP_N, N, qb, reinterpret_cast<const cuComplex*>(d_A32.ptr), N,
                    d_ipiv.ptr, reinterpret_cast<cuComplex*>(d_X_col32.ptr), N, d_info.ptr));
                k_col_f32_to_row_f64_accum<<<grid, kBlock1D, 0, stream>>>(N, qb, d_X_col32.ptr, d_X_row.ptr, r_norm, true);
                KORRINGA_CUDA_CHECK_LAST();
                ++ref_steps;

                eval_outer_residual_gpu_f64(target, d_t64.ptr, N, qb, d_B_row.ptr, d_X_row.ptr,
                                            d_R_row.ptr, d_tmp1.ptr, d_tmp2.ptr, false, nullptr, nullptr, stream);
                double next_norm = 0.0;
                KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                    cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_R_row.ptr), 1, &next_norm));
                double next_rel = (b_norm > 0.0) ? (next_norm / b_norm) : 0.0;
                if (next_rel > rel_blk) {
                    k_col_f32_to_row_f64_accum<<<grid, kBlock1D, 0, stream>>>(N, qb, d_X_col32.ptr, d_X_row.ptr, -r_norm, true);
                    KORRINGA_CUDA_CHECK_LAST();
                    --ref_steps;
                    break;
                }
                double prev_rel = rel_blk;
                rel_blk = next_rel;
                r_norm = next_norm;
                if (next_rel > prev_rel * 0.99 && prev_rel < 1e-6) break;
            }
        }
        sum_b2 += b_norm * b_norm;
        sum_r2 += r_norm * r_norm;
        max_ref_steps = std::max(max_ref_steps, ref_steps);

        if (qb == q) {
            d_X_row.download_async(reinterpret_cast<DevC64*>(out.C_total.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            h_X_blk.resize(sz);
            d_X_row.download_async(reinterpret_cast<DevC64*>(h_X_blk.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int r = 0; r < N; ++r) {
                std::copy_n(h_X_blk.data() + static_cast<size_t>(r) * qb, qb,
                            out.C_total.data() + static_cast<size_t>(r) * q + col0);
            }
        }
    }

    double rel_res = (sum_b2 > 0.0) ? std::sqrt(sum_r2 / sum_b2) : 0.0;
    const double accept_tol_32 = (cfg.precision == PrecisionMode::FP32)
                                     ? 1e-4
                                     : std::min(1e-5, std::max(1e-10, std::max(cfg.tol, cfg.refinement_tol * 10.0)));
    if (!std::isfinite(rel_res) || rel_res > accept_tol_32) {
        out_res.timings.fallback_reason = "fp32_lu_residual_exceeded";
        return false;
    }
    populate_certificate_and_timings(cluster, atom_lmax_in, target, tmat, energy_idx, rel_res, est_rho,
                                     "DenseLU", 1 + max_ref_steps, 0, 0.0, elapsed_ms(t0), out);
    out.timings.precision_used = (cfg.precision == PrecisionMode::FP32) ? "FP32" : "FP32_IR";
    out_res = std::move(out);
    return true;
}

bool solve_dense_lu_gpu_f64(const ClusterSpec& cluster,
                            const std::vector<int>& atom_lmax_in,
                            const GpuPropTarget& target,
                            const TMatrixTable& tmat,
                            int energy_idx,
                            const std::vector<DevC64>& t_diag,
                            const c64* B_row_full,
                            int q,
                            double est_rho,
                            SolverOutput& out_res) {
    auto t0 = std::chrono::steady_clock::now();
    const RTRPlan& plan = target.near_plan;
    int N = plan.n_dim;
    size_t sz_full = static_cast<size_t>(N) * q;

    const size_t b_vram = live_vram_budget_bytes();
    const size_t est_bytes = estimate_dense_lu_bytes(N, q, true, false);
    if (b_vram > 0 && est_bytes > b_vram) {
        out_res.timings.fallback_reason = "gpu_vram_insufficient";
        return false;
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
        cublas = pool.get_cublas();
        cusolver = pool.get_cusolver();
    }

    DeviceBuf<DevC64> d_A64(static_cast<size_t>(N) * N), d_t64(N);
    DeviceBuf<int> d_ipiv(N), d_info(1);
    d_t64.upload_async(t_diag.data(), N, stream);
    launch_assemble_system_gpu<double, DevC64, DevC64>(plan, d_t64.ptr, d_A64.ptr, target.is_reciprocity, stream);

    int lwork = 0;
    KORRINGA_CUSOLVER_CHECK(cusolverDnZgetrf_bufferSize(
        cusolver, N, N, reinterpret_cast<cuDoubleComplex*>(d_A64.ptr), N, &lwork));
    DeviceBuf<DevC64> d_work(std::max(1, lwork));
    KORRINGA_CUSOLVER_CHECK(cusolverDnZgetrf(
        cusolver, N, N, reinterpret_cast<cuDoubleComplex*>(d_A64.ptr), N,
        reinterpret_cast<cuDoubleComplex*>(d_work.ptr), d_ipiv.ptr, d_info.ptr));
    int h_info = 0;
    d_info.download_async(&h_info, 1, stream);
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (h_info != 0) throw std::runtime_error("cusolverDnZgetrf failed info=" + std::to_string(h_info));
    d_work.free();

    int qb_cap = compute_lu_rhs_panel_cap(N, q);
    size_t sz_max = static_cast<size_t>(N) * qb_cap;
    DeviceBuf<DevC64> d_B_row(sz_max), d_X_col64(sz_max), d_X_row(sz_max);
    DeviceBuf<DevC64> d_R_row(sz_max), d_tmp1(sz_max), d_tmp2(sz_max);

    SolverOutput out;
    out.n_atoms = cluster.n_atoms();
    out.n_dim = N;
    out.q_rhs = q;
    out.formulation_used = target.is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row_full, B_row_full + sz_full);
    out.C_total.resize(sz_full);

    double sum_b2 = 0.0, sum_r2 = 0.0;
    std::vector<c64> h_B_blk, h_X_blk;
    for (int col0 = 0; col0 < q; col0 += qb_cap) {
        int qb = std::min(qb_cap, q - col0);
        size_t sz = static_cast<size_t>(N) * qb;
        if (qb == q) {
            d_B_row.upload_async(reinterpret_cast<const DevC64*>(B_row_full), sz, stream);
        } else {
            h_B_blk.resize(sz);
            for (int r = 0; r < N; ++r) {
                std::copy_n(B_row_full + static_cast<size_t>(r) * q + col0, qb,
                            h_B_blk.data() + static_cast<size_t>(r) * qb);
            }
            d_B_row.upload_async(reinterpret_cast<const DevC64*>(h_B_blk.data()), sz, stream);
        }

        int grid = static_cast<int>((sz + kBlock1D - 1) / kBlock1D);
        k_row_f64_to_col_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_B_row.ptr, d_X_col64.ptr);
        KORRINGA_CUDA_CHECK_LAST();
        KORRINGA_CUSOLVER_CHECK(cusolverDnZgetrs(
            cusolver, CUBLAS_OP_N, N, qb, reinterpret_cast<const cuDoubleComplex*>(d_A64.ptr), N,
            d_ipiv.ptr, reinterpret_cast<cuDoubleComplex*>(d_X_col64.ptr), N, d_info.ptr));
        k_col_f64_to_row_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_X_col64.ptr, d_X_row.ptr);
        KORRINGA_CUDA_CHECK_LAST();

        double b_norm = 0.0, r_norm = 0.0;
        KORRINGA_CUBLAS_CHECK(cublasDznrm2(
            cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_B_row.ptr), 1, &b_norm));
        eval_outer_residual_gpu_f64(target, d_t64.ptr, N, qb, d_B_row.ptr, d_X_row.ptr,
                                    d_R_row.ptr, d_tmp1.ptr, d_tmp2.ptr, false, nullptr, nullptr, stream);
        KORRINGA_CUBLAS_CHECK(cublasDznrm2(
            cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_R_row.ptr), 1, &r_norm));
        sum_b2 += b_norm * b_norm;
        sum_r2 += r_norm * r_norm;

        if (qb == q) {
            d_X_row.download_async(reinterpret_cast<DevC64*>(out.C_total.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            h_X_blk.resize(sz);
            d_X_row.download_async(reinterpret_cast<DevC64*>(h_X_blk.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int r = 0; r < N; ++r) {
                std::copy_n(h_X_blk.data() + static_cast<size_t>(r) * qb, qb,
                            out.C_total.data() + static_cast<size_t>(r) * q + col0);
            }
        }
    }

    double rel_res = (sum_b2 > 0.0) ? std::sqrt(sum_r2 / sum_b2) : 0.0;
    populate_certificate_and_timings(cluster, atom_lmax_in, target, tmat, energy_idx, rel_res, est_rho,
                                     "DenseLU", 1, 0, 0.0, elapsed_ms(t0), out);
    out.timings.precision_used = "FP64";
    out_res = std::move(out);
    return true;
}

void fp16_lu_solve_from_factors(cublasHandle_t cublas, cudaStream_t stream, int N, int q, int nb,
                                const __half2* d_A_h2, const int* d_ipiv_global,
                                DevC32* d_panel_f32, DevC32* d_X_col32) {
    k_laswp_rhs_f32<<<(q + 63) / 64, 64, 0, stream>>>(N, q, d_X_col32, d_ipiv_global);
    KORRINGA_CUDA_CHECK_LAST();

    cuComplex one = make_cuComplex(1.0f, 0.0f);
    cuComplex minus_one = make_cuComplex(-1.0f, 0.0f);
    dim3 block2d(16, 16);

    for (int k0 = 0; k0 < N; k0 += nb) {
        int jb = std::min(nb, N - k0);
        int m_rem = N - k0;
        dim3 g_ext((m_rem + 15) / 16, (jb + 15) / 16);
        k_extract_submatrix_half2_to_f32<<<g_ext, block2d, 0, stream>>>(
            m_rem, jb, k0, k0, N, d_A_h2, d_panel_f32, m_rem);
        KORRINGA_CUDA_CHECK_LAST();
        KORRINGA_CUBLAS_CHECK(cublasCtrsm(
            cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
            jb, q, &one, reinterpret_cast<const cuComplex*>(d_panel_f32), m_rem,
            reinterpret_cast<cuComplex*>(d_X_col32 + k0), N));
        if (m_rem > jb) {
            KORRINGA_CUBLAS_CHECK(cublasCgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, m_rem - jb, q, jb, &minus_one,
                reinterpret_cast<const cuComplex*>(d_panel_f32 + jb), m_rem,
                reinterpret_cast<const cuComplex*>(d_X_col32 + k0), N, &one,
                reinterpret_cast<cuComplex*>(d_X_col32 + k0 + jb), N));
        }
    }

    int last_k0 = ((N - 1) / nb) * nb;
    for (int k0 = last_k0; k0 >= 0; k0 -= nb) {
        int jb = std::min(nb, N - k0);
        int rows_up = k0 + jb;
        dim3 g_ext((rows_up + 15) / 16, (jb + 15) / 16);
        k_extract_submatrix_half2_to_f32<<<g_ext, block2d, 0, stream>>>(
            rows_up, jb, 0, k0, N, d_A_h2, d_panel_f32, rows_up);
        KORRINGA_CUDA_CHECK_LAST();
        KORRINGA_CUBLAS_CHECK(cublasCtrsm(
            cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
            jb, q, &one, reinterpret_cast<const cuComplex*>(d_panel_f32 + k0), rows_up,
            reinterpret_cast<cuComplex*>(d_X_col32 + k0), N));
        if (k0 > 0) {
            KORRINGA_CUBLAS_CHECK(cublasCgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, k0, q, jb, &minus_one,
                reinterpret_cast<const cuComplex*>(d_panel_f32), rows_up,
                reinterpret_cast<const cuComplex*>(d_X_col32 + k0), N, &one,
                reinterpret_cast<cuComplex*>(d_X_col32), N));
        }
    }
}

bool solve_dense_lu_gpu_fp16(const ClusterSpec& cluster,
                             const std::vector<int>& atom_lmax_in,
                             const GpuPropTarget& target,
                             const TMatrixTable& tmat,
                             int energy_idx,
                             const std::vector<DevC64>& t_diag,
                             const c64* B_row_full,
                             int q,
                             const SolverConfig& cfg,
                             double est_rho,
                             SolverOutput& out_res) {
    auto t0 = std::chrono::steady_clock::now();
    const RTRPlan& plan = target.near_plan;
    int N = plan.n_dim;
    size_t sz_full = static_cast<size_t>(N) * q;

    const size_t b_vram = live_vram_budget_bytes();
    const size_t est_bytes = estimate_dense_lu_bytes(N, q, false, true);
    if (b_vram > 0 && est_bytes > b_vram) {
        out_res.timings.fallback_reason = "gpu_vram_insufficient";
        return false;
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
        cublas = pool.get_cublas();
        cusolver = pool.get_cusolver();
    }
    // Keep panel LU/TRSM strictly FP32; trailing Schur GEMM explicitly invokes FP16 Tensor Cores.
    CublasMathModeGuard default_guard(cublas, CUBLAS_DEFAULT_MATH);

    size_t matrix_bytes = static_cast<size_t>(N) * N * sizeof(__half2);
    size_t free_bytes = 0, total_bytes = 0;
    KORRINGA_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    int nb = (N >= 2048) ? 256 : std::min(128, std::max(1, N));
    if (N >= 4096 &&
        free_bytes > matrix_bytes + static_cast<size_t>(N) * 512 * sizeof(DevC32) + 640ULL * 1024 * 1024) {
        nb = 512;
    }
    int n_pad = (N + 7) & ~7;
    int nb_pad = (nb + 7) & ~7;
    if (matrix_bytes + static_cast<size_t>(N) * nb * sizeof(DevC32) +
        static_cast<size_t>(n_pad) * (2 * nb) * sizeof(__half) > vram_budget_bytes_from_free(free_bytes)) {
        out_res.timings.fallback_reason = "gpu_vram_insufficient";
        return false;
    }

    DeviceBuf<__half2> d_A_h2(static_cast<size_t>(N) * N);
    DeviceBuf<DevC32> d_t32(N), d_panel_f32(static_cast<size_t>(N) * nb);
    DeviceBuf<int> d_ipiv_local(nb), d_ipiv_global(N), d_info(1);
    DeviceBuf<unsigned int> d_max_bits(1);

    std::vector<DevC32> h_t32(N);
    for (int i = 0; i < N; ++i) h_t32[i] = DevC32(t_diag[i]);
    d_t32.upload_async(h_t32.data(), N, stream);

    launch_assemble_system_gpu<float, DevC32, __half2>(plan, d_t32.ptr, d_A_h2.ptr, target.is_reciprocity, stream);

    int lwork = 0;
    KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf_bufferSize(
        cusolver, N, nb, reinterpret_cast<cuComplex*>(d_panel_f32.ptr), N, &lwork));
    DeviceBuf<DevC32> d_work(std::max(1, lwork));

    int qb_cap = compute_lu_rhs_panel_cap(N, q);
    size_t sz_pan = static_cast<size_t>(N) * qb_cap;
    KORRINGA_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    size_t reserve_bytes = sz_pan * (6 * sizeof(DevC64) + sizeof(DevC32)) +
                           static_cast<size_t>(n_pad) * (2 * nb) * sizeof(__half) +
                           32ULL * 1024 * 1024;
    size_t avail_slab = (free_bytes > reserve_bytes) ? (free_bytes - reserve_bytes) : (16ULL * 1024 * 1024);
    size_t bytes_per_col = static_cast<size_t>(std::max(n_pad, nb_pad)) * 2 * sizeof(float) +
                           static_cast<size_t>(2 * nb_pad) * 2 * sizeof(__half);
    int max_c_blk = static_cast<int>(avail_slab / std::max<size_t>(1, bytes_per_col));
    int c_blk = std::min(2048, std::max(64, (max_c_blk / 64) * 64));
    if (max_c_blk < 64) c_blk = std::max(1, max_c_blk);

    // Planar FP16 Tensor-Core Schur update buffers (interleaved [L_r | L_i] * [[U_r, U_i], [-U_i, U_r]])
    // d_C_aug_f32 doubles as U_slab scratch (jb x wc complex) before trail extraction (never live together).
    DeviceBuf<__half> d_L_aug_f16(static_cast<size_t>(n_pad) * (2 * nb));
    DeviceBuf<__half> d_U_aug_f16(static_cast<size_t>(2 * nb_pad) * (2 * c_blk));
    DeviceBuf<float> d_C_aug_f32(static_cast<size_t>(std::max(n_pad, nb_pad)) * (2 * c_blk));

    cuComplex one = make_cuComplex(1.0f, 0.0f);
    const float one_f = 1.0f;
    dim3 block2d(16, 16);

    for (int k0 = 0; k0 < N; k0 += nb) {
        int jb = std::min(nb, N - k0);
        int m_rem = N - k0;
        dim3 g_pan((m_rem + 15) / 16, (jb + 15) / 16);
        k_extract_submatrix_half2_to_f32<<<g_pan, block2d, 0, stream>>>(
            m_rem, jb, k0, k0, N, d_A_h2.ptr, d_panel_f32.ptr, m_rem);
        KORRINGA_CUDA_CHECK_LAST();

        KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf(
            cusolver, m_rem, jb, reinterpret_cast<cuComplex*>(d_panel_f32.ptr), m_rem,
            reinterpret_cast<cuComplex*>(d_work.ptr), d_ipiv_local.ptr, d_info.ptr));
        int h_info = 0;
        d_info.download_async(&h_info, 1, stream);
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (h_info != 0) throw std::runtime_error("DenseLU_FP16 panel getrf failed");

        k_record_global_ipiv<<<(jb + 255) / 256, 256, 0, stream>>>(k0, jb, d_ipiv_local.ptr, d_ipiv_global.ptr);
        KORRINGA_CUDA_CHECK_LAST();

        if (k0 > 0) {
            k_laswp_cols_half2<<<(k0 + 255) / 256, 256, 0, stream>>>(
                N, k0, jb, 0, k0, d_A_h2.ptr, d_ipiv_local.ptr);
            KORRINGA_CUDA_CHECK_LAST();
        }
        int k1 = k0 + jb;
        if (k1 < N) {
            k_laswp_cols_half2<<<(N - k1 + 255) / 256, 256, 0, stream>>>(
                N, k0, jb, k1, N, d_A_h2.ptr, d_ipiv_local.ptr);
            KORRINGA_CUDA_CHECK_LAST();
        }

        k_store_submatrix_f32_to_half2<<<g_pan, block2d, 0, stream>>>(
            m_rem, jb, k0, k0, N, d_panel_f32.ptr, m_rem, d_A_h2.ptr);
        KORRINGA_CUDA_CHECK_LAST();

        if (k1 < N) {
            int m_trail = N - k1;
            int ld_L = (m_trail + 7) & ~7;
            int ld_C = (m_trail + 7) & ~7;
            int ld_U = (2 * jb + 7) & ~7;

            // Pack L panel [m_trail x jb] once into planar FP16 [L_r | L_i] (partial pivoting => |L| <= 1)
            dim3 g_l((m_trail + 15) / 16, (jb + 15) / 16);
            k_pack_L_aug_f16<<<g_l, block2d, 0, stream>>>(
                m_trail, jb, d_panel_f32.ptr + jb, m_rem, d_L_aug_f16.ptr, ld_L, 1.0f);
            KORRINGA_CUDA_CHECK_LAST();

            DevC32* d_U_slab_f32 = reinterpret_cast<DevC32*>(d_C_aug_f32.ptr);
            for (int c0 = k1; c0 < N; c0 += c_blk) {
                int wc = std::min(c_blk, N - c0);
                dim3 g_u((jb + 15) / 16, (wc + 15) / 16);
                k_extract_submatrix_half2_to_f32<<<g_u, block2d, 0, stream>>>(
                    jb, wc, k0, c0, N, d_A_h2.ptr, d_U_slab_f32, jb);
                KORRINGA_CUDA_CHECK_LAST();

                KORRINGA_CUBLAS_CHECK(cublasCtrsm(
                    cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                    jb, wc, &one, reinterpret_cast<const cuComplex*>(d_panel_f32.ptr), m_rem,
                    reinterpret_cast<cuComplex*>(d_U_slab_f32), jb));
                k_store_submatrix_f32_to_half2<<<g_u, block2d, 0, stream>>>(
                    jb, wc, k0, c0, N, d_U_slab_f32, jb, d_A_h2.ptr);
                KORRINGA_CUDA_CHECK_LAST();

                float max_u = compute_max_abs_c32_gpu(
                    d_U_slab_f32, static_cast<size_t>(jb) * wc, d_max_bits.ptr, stream);
                if (max_u == 0.0f || !std::isfinite(max_u)) continue;
                float scale_u = compute_pow2_fp16_scale(max_u);
                float inv_scale_u = 1.0f / scale_u;
                k_pack_U_aug_f16<<<g_u, block2d, 0, stream>>>(
                    jb, wc, d_U_slab_f32, jb, d_U_aug_f16.ptr, ld_U, inv_scale_u);
                KORRINGA_CUDA_CHECK_LAST();

                dim3 g_tr((m_trail + 15) / 16, (wc + 15) / 16);
                k_extract_half2_to_planar_f32<<<g_tr, block2d, 0, stream>>>(
                    m_trail, wc, k1, c0, N, d_A_h2.ptr, d_C_aug_f32.ptr, ld_C);
                KORRINGA_CUDA_CHECK_LAST();

                const float alpha_f = -scale_u;
                KORRINGA_CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    m_trail, 2 * wc, 2 * jb,
                    &alpha_f,
                    d_L_aug_f16.ptr, CUDA_R_16F, ld_L,
                    d_U_aug_f16.ptr, CUDA_R_16F, ld_U,
                    &one_f,
                    d_C_aug_f32.ptr, CUDA_R_32F, ld_C,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                k_store_planar_f32_to_half2<<<g_tr, block2d, 0, stream>>>(
                    m_trail, wc, k1, c0, N, d_C_aug_f32.ptr, ld_C, d_A_h2.ptr);
                KORRINGA_CUDA_CHECK_LAST();
            }
        }
    }

    d_L_aug_f16.free();
    d_U_aug_f16.free();
    d_C_aug_f32.free();
    d_work.free();

    DeviceBuf<DevC64> d_t64(N), d_B_row(sz_pan), d_X_row(sz_pan), d_R_row(sz_pan),
                      d_tmp1(sz_pan), d_tmp2(sz_pan);
    DeviceBuf<DevC32> d_X_col32(sz_pan);
    d_t64.upload_async(t_diag.data(), N, stream);

    SolverOutput out;
    out.n_atoms = cluster.n_atoms();
    out.n_dim = N;
    out.q_rhs = q;
    out.formulation_used = target.is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row_full, B_row_full + sz_full);
    out.C_total.resize(sz_full);

    double sum_b2 = 0.0, sum_r2 = 0.0;
    int max_ref_steps = 0;
    std::vector<c64> h_B_blk, h_X_blk;

    for (int col0 = 0; col0 < q; col0 += qb_cap) {
        int qb = std::min(qb_cap, q - col0);
        size_t sz = static_cast<size_t>(N) * qb;
        if (qb == q) {
            d_B_row.upload_async(reinterpret_cast<const DevC64*>(B_row_full), sz, stream);
        } else {
            h_B_blk.resize(sz);
            for (int r = 0; r < N; ++r) {
                std::copy_n(B_row_full + static_cast<size_t>(r) * q + col0, qb,
                            h_B_blk.data() + static_cast<size_t>(r) * qb);
            }
            d_B_row.upload_async(reinterpret_cast<const DevC64*>(h_B_blk.data()), sz, stream);
        }

        int grid = static_cast<int>((sz + kBlock1D - 1) / kBlock1D);
        k_row_f64_to_col_f32_scaled<<<grid, kBlock1D, 0, stream>>>(N, qb, d_B_row.ptr, d_X_col32.ptr, 1.0);
        KORRINGA_CUDA_CHECK_LAST();
        fp16_lu_solve_from_factors(cublas, stream, N, qb, nb, d_A_h2.ptr, d_ipiv_global.ptr,
                                   d_panel_f32.ptr, d_X_col32.ptr);
        k_col_f32_to_row_f64_accum<<<grid, kBlock1D, 0, stream>>>(N, qb, d_X_col32.ptr, d_X_row.ptr, 1.0, false);
        KORRINGA_CUDA_CHECK_LAST();

        double b_norm = 0.0;
        KORRINGA_CUBLAS_CHECK(cublasDznrm2(
            cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_B_row.ptr), 1, &b_norm));
        eval_outer_residual_gpu_f64(target, d_t64.ptr, N, qb, d_B_row.ptr, d_X_row.ptr,
                                    d_R_row.ptr, d_tmp1.ptr, d_tmp2.ptr, false, nullptr, nullptr, stream);
        double r_norm = 0.0;
        KORRINGA_CUBLAS_CHECK(cublasDznrm2(
            cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_R_row.ptr), 1, &r_norm));
        double rel_blk = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;

        int ref_steps = 0;
        if (cfg.fp16_refine && cfg.max_refinement_steps > 0) {
            for (int it = 0; it < cfg.max_refinement_steps; ++it) {
                if (rel_blk <= cfg.refinement_tol || r_norm == 0.0) break;
                k_row_f64_to_col_f32_scaled<<<grid, kBlock1D, 0, stream>>>(N, qb, d_R_row.ptr, d_X_col32.ptr, 1.0 / r_norm);
                KORRINGA_CUDA_CHECK_LAST();
                fp16_lu_solve_from_factors(cublas, stream, N, qb, nb, d_A_h2.ptr, d_ipiv_global.ptr,
                                           d_panel_f32.ptr, d_X_col32.ptr);
                k_col_f32_to_row_f64_accum<<<grid, kBlock1D, 0, stream>>>(N, qb, d_X_col32.ptr, d_X_row.ptr, r_norm, true);
                KORRINGA_CUDA_CHECK_LAST();
                ++ref_steps;

                eval_outer_residual_gpu_f64(target, d_t64.ptr, N, qb, d_B_row.ptr, d_X_row.ptr,
                                            d_R_row.ptr, d_tmp1.ptr, d_tmp2.ptr, false, nullptr, nullptr, stream);
                double next_norm = 0.0;
                KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                    cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_R_row.ptr), 1, &next_norm));
                double next_rel = (b_norm > 0.0) ? (next_norm / b_norm) : 0.0;
                if (next_rel > rel_blk) {
                    k_col_f32_to_row_f64_accum<<<grid, kBlock1D, 0, stream>>>(N, qb, d_X_col32.ptr, d_X_row.ptr, -r_norm, true);
                    KORRINGA_CUDA_CHECK_LAST();
                    --ref_steps;
                    break;
                }
                double prev_rel = rel_blk;
                rel_blk = next_rel;
                r_norm = next_norm;
                if (next_rel > prev_rel * 0.99 && prev_rel < 1e-6) break;
            }
        }
        sum_b2 += b_norm * b_norm;
        sum_r2 += r_norm * r_norm;
        max_ref_steps = std::max(max_ref_steps, ref_steps);

        if (qb == q) {
            d_X_row.download_async(reinterpret_cast<DevC64*>(out.C_total.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            h_X_blk.resize(sz);
            d_X_row.download_async(reinterpret_cast<DevC64*>(h_X_blk.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int r = 0; r < N; ++r) {
                std::copy_n(h_X_blk.data() + static_cast<size_t>(r) * qb, qb,
                            out.C_total.data() + static_cast<size_t>(r) * q + col0);
            }
        }
    }

    double rel_res = (sum_b2 > 0.0) ? std::sqrt(sum_r2 / sum_b2) : 0.0;
    const double accept_tol_16 = cfg.fp16_refine
                                     ? std::min(1e-5, std::max(1e-10, std::max(cfg.tol, cfg.refinement_tol * 10.0)))
                                     : 1e-3;
    if (!std::isfinite(rel_res) || rel_res > accept_tol_16) {
        out_res.timings.fallback_reason = "fp16_residual_exceeded";
        return false;
    }
    populate_certificate_and_timings(cluster, atom_lmax_in, target, tmat, energy_idx, rel_res, est_rho,
                                     "DenseLU_FP16", 1 + max_ref_steps, 0, 0.0, elapsed_ms(t0), out);
    out.timings.precision_used = "FP16_FP64";
    out_res = std::move(out);
    return true;
}

template <typename TBasis>
void solve_fgmres_gpu_panel(const GpuPropTarget& target,
                            int N, int q,
                            const DevC64* d_t64, const DevC32* d_t32,
                            const c64* B_blk_host,
                            const double* col_weights,
                            P2CoreGPU* p2_gpu,
                            SolverMethod method, const SolverConfig& cfg,
                            const c64* warm_blk_host,
                            int& total_iters_out, int& cycles_out,
                            double& b_norm2_out, double& r_norm2_out,
                            std::vector<c64>& X_blk_out) {
    constexpr bool use_inner_f64 = std::is_same_v<TBasis, DevC64>;
    size_t sz = static_cast<size_t>(N) * q;
    int m = std::max(1, cfg.gmres_restart);
    int max_iters = std::max(1, cfg.max_iters);

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
        cublas = pool.get_cublas();
    }

    size_t sz_basis_v = static_cast<size_t>(q) * (m + 1) * N;
    size_t sz_basis_z = static_cast<size_t>(q) * m * N;
    bool alias_w64_into_z = (!use_inner_f64 && m >= 2);
    bool alias_r64_into_z = (!use_inner_f64 && m >= 4);
    bool alias_p1_into_g0 = (!use_inner_f64 && !target.is_reciprocity);
    size_t n_64_vecs = use_inner_f64 ? 6ULL : (alias_r64_into_z ? 2ULL : (alias_w64_into_z ? 3ULL : 4ULL));
    size_t n_32_vecs = use_inner_f64 ? 4ULL : (alias_p1_into_g0 ? 4ULL : 5ULL);
    size_t arena_bytes =
        n_64_vecs * ScopedArena::align256(sz * sizeof(DevC64)) +
        ScopedArena::align256(q * sizeof(double)) * 2 +
        ScopedArena::align256(q * sizeof(DevC64)) +
        n_32_vecs * ScopedArena::align256(sz * sizeof(DevC32)) +
        (use_inner_f64
             ? (ScopedArena::align256(sz * sizeof(DevC64)) +
                ScopedArena::align256(sz_basis_v * sizeof(DevC64)) +
                ScopedArena::align256(sz_basis_z * sizeof(DevC64)) +
                ScopedArena::align256(static_cast<size_t>(q) * (m + 1) * sizeof(DevC64)) +
                ScopedArena::align256(static_cast<size_t>(q) * m * sizeof(DevC64)))
             : (ScopedArena::align256(sz_basis_v * sizeof(DevC32)) +
                ScopedArena::align256(sz_basis_z * sizeof(DevC32)) +
                ScopedArena::align256(static_cast<size_t>(q) * (m + 1) * sizeof(DevC32)) +
                ScopedArena::align256(static_cast<size_t>(q) * m * sizeof(DevC32))));

    ScopedArena arena(arena_bytes);
    DevC64* d_B_row = arena.slice<DevC64>(sz);
    DevC64* d_X_row = arena.slice<DevC64>(sz);
    DevC64* d_R_row = (use_inner_f64 || !alias_r64_into_z) ? arena.slice<DevC64>(sz) : nullptr;
    DevC64* d_tmp1_64 = use_inner_f64 ? arena.slice<DevC64>(sz) : nullptr;
    DevC64* d_tmp2_64 = use_inner_f64 ? arena.slice<DevC64>(sz) : nullptr;
    DevC64* d_W_col64 = (use_inner_f64 || !alias_w64_into_z) ? arena.slice<DevC64>(sz) : nullptr;
    double* d_inv_scales = arena.slice<double>(q);
    double* d_col_norm = arena.slice<double>(q);
    DevC64* d_gamma = arena.slice<DevC64>(q);
    DevC32* d_V_row32 = arena.slice<DevC32>(sz);
    DevC32* d_Z_row32 = arena.slice<DevC32>(sz);
    DevC32* d_G0_row32 = arena.slice<DevC32>(sz);
    DevC32* d_P1_32 = (use_inner_f64 || !alias_p1_into_g0) ? arena.slice<DevC32>(sz) : d_G0_row32;

    DevC64* d_X_col64 = use_inner_f64 ? arena.slice<DevC64>(sz) : nullptr;
    DevC32* d_W_row32 = use_inner_f64 ? nullptr : d_V_row32;
    DevC32* d_W_col32 = use_inner_f64 ? nullptr : arena.slice<DevC32>(sz);
    DevC32* d_tmp_col32 = use_inner_f64 ? nullptr : d_W_col32;

    TBasis* V_ptr = arena.slice<TBasis>(sz_basis_v);
    TBasis* Z_ptr = arena.slice<TBasis>(sz_basis_z);
    if constexpr (!use_inner_f64) {
        if (alias_w64_into_z) d_W_col64 = reinterpret_cast<DevC64*>(Z_ptr);
        if (alias_r64_into_z) d_R_row = reinterpret_cast<DevC64*>(Z_ptr) + sz;
        d_tmp1_64 = d_W_col64;
        d_tmp2_64 = reinterpret_cast<DevC64*>(V_ptr);
    }
    TBasis* h_ptr = arena.slice<TBasis>(static_cast<size_t>(q) * (m + 1));
    TBasis* y_ptr = arena.slice<TBasis>(static_cast<size_t>(q) * m);
    TBasis* W_ptr = nullptr;
    if constexpr (use_inner_f64) W_ptr = d_W_col64;
    else W_ptr = d_W_col32;

    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_B_row, B_blk_host, sz * sizeof(DevC64), cudaMemcpyHostToDevice, stream));

    int grid = static_cast<int>((sz + kBlock1D - 1) / kBlock1D);
    k_row_f64_to_col_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_B_row, d_W_col64);
    KORRINGA_CUDA_CHECK_LAST();
    k_col_norms_colmajor<DevC64><<<q, 256, 0, stream>>>(N, q, d_W_col64, d_col_norm);
    KORRINGA_CUDA_CHECK_LAST();

    std::vector<double> h_norm(q, 0.0), norm_B_col(q, 0.0);
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_norm.data(), d_col_norm, q * sizeof(double), cudaMemcpyDeviceToHost, stream));
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    double b_norm2 = 0.0, b_norm2_w = 0.0;
    for (int c = 0; c < q; ++c) {
        norm_B_col[c] = h_norm[c];
        double wc = (col_weights != nullptr) ? col_weights[c] : 1.0;
        b_norm2 += h_norm[c] * h_norm[c];
        b_norm2_w += (wc * h_norm[c]) * (wc * h_norm[c]);
    }
    double b_norm = std::sqrt(std::max(0.0, b_norm2));
    double r_norm2 = b_norm2;
    double r_norm2_w = b_norm2_w;
    double r_norm = b_norm;
    double rel_res = (b_norm > 0.0) ? 1.0 : 0.0;

    if (warm_blk_host != nullptr) {
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_X_row, warm_blk_host, sz * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
        eval_outer_residual_gpu_f64(target, d_t64, N, q, d_B_row, d_X_row, d_R_row,
                                    d_tmp1_64, d_tmp2_64, cfg.precision != PrecisionMode::FP64,
                                    d_Z_row32, d_G0_row32, stream);
        k_row_f64_to_col_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_B_row, d_tmp2_64);
        k_row_sub_to_col_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_B_row, d_R_row, d_W_col64);
        KORRINGA_CUDA_CHECK_LAST();
        k_col_norms_colmajor<DevC64><<<q, 256, 0, stream>>>(N, q, d_W_col64, d_col_norm);
        KORRINGA_CUDA_CHECK_LAST();
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_norm.data(), d_col_norm, q * sizeof(double), cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<DevC64> h_gamma(q, DevC64(0.0, 0.0));
        for (int c = 0; c < q; ++c) {
            double n2 = h_norm[c] * h_norm[c];
            if (n2 > 1e-30) {
                cuDoubleComplex dot = make_cuDoubleComplex(0.0, 0.0);
                KORRINGA_CUBLAS_CHECK(cublasZdotc(
                    cublas, N,
                    reinterpret_cast<const cuDoubleComplex*>(d_W_col64 + static_cast<size_t>(c) * N), 1,
                    reinterpret_cast<const cuDoubleComplex*>(d_tmp2_64 + static_cast<size_t>(c) * N), 1,
                    &dot));
                h_gamma[c] = DevC64(cuCreal(dot) / n2, cuCimag(dot) / n2);
            }
        }
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_gamma, h_gamma.data(), q * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
        k_apply_galerkin_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_gamma, d_B_row, d_X_row, d_R_row);
        KORRINGA_CUDA_CHECK_LAST();
        if constexpr (use_inner_f64) {
            k_row_f64_to_col_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_X_row, d_X_col64);
            KORRINGA_CUDA_CHECK_LAST();
        }
        k_row_f64_to_col_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_R_row, d_W_col64);
        KORRINGA_CUDA_CHECK_LAST();
        k_col_norms_colmajor<DevC64><<<q, 256, 0, stream>>>(N, q, d_W_col64, d_col_norm);
        KORRINGA_CUDA_CHECK_LAST();
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_norm.data(), d_col_norm, q * sizeof(double), cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        r_norm2 = 0.0;
        r_norm2_w = 0.0;
        for (int c = 0; c < q; ++c) {
            double wc = (col_weights != nullptr) ? col_weights[c] : 1.0;
            r_norm2 += h_norm[c] * h_norm[c];
            r_norm2_w += (wc * h_norm[c]) * (wc * h_norm[c]);
        }
        r_norm = std::sqrt(std::max(0.0, r_norm2));
        rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;
    } else {
        KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_X_row, 0, sz * sizeof(DevC64), stream));
        if constexpr (use_inner_f64) KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_X_col64, 0, sz * sizeof(DevC64), stream));
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_R_row, d_B_row, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
    }

    auto eval_fp32_residual_into_R = [&]() {
        k_row_f64_to_row_f32<<<grid, kBlock1D, 0, stream>>>(sz, d_X_row, d_Z_row32);
        KORRINGA_CUDA_CHECK_LAST();
        if (!target.is_reciprocity) {
            prop_apply_device<float, DevC32>(target, d_Z_row32, d_G0_row32, q, false, stream);
            k_residual_TG0_f32_to_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_t32, d_B_row, d_Z_row32, d_G0_row32, d_R_row);
            KORRINGA_CUDA_CHECK_LAST();
        } else {
            k_scale_rows_add_f32<<<grid, kBlock1D, 0, stream>>>(N, q, d_t32, d_Z_row32, nullptr, d_P1_32, false);
            KORRINGA_CUDA_CHECK_LAST();
            prop_apply_device<float, DevC32>(target, d_P1_32, d_G0_row32, q, false, stream);
            k_residual_G0T_f32_to_f64<<<grid, kBlock1D, 0, stream>>>(sz, d_B_row, d_Z_row32, d_G0_row32, d_R_row);
            KORRINGA_CUDA_CHECK_LAST();
        }
    };

    auto apply_precond_gpu = [&](int slot, bool& p1_has_tZ) {
        p1_has_tZ = false;
        if (method == SolverMethod::FGMRES_P3_Ord2) {
            if constexpr (use_inner_f64) {
                k_strided_basis_to_row_f32<<<grid, kBlock1D, 0, stream>>>(N, q, m + 1, slot, V_ptr, d_V_row32);
            } else {
                k_strided_basis_f32_to_row_f32<<<grid, kBlock1D, 0, stream>>>(N, q, m + 1, slot, V_ptr, d_V_row32);
            }
            KORRINGA_CUDA_CHECK_LAST();
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_Z_row32, d_V_row32, sz * sizeof(DevC32), cudaMemcpyDeviceToDevice, stream));
            const bool skip_f32_pre =
                target.near_plan.gax_f32_overflow ||
                (target.fmm_plan != nullptr &&
                 (target.fmm_plan->m2l_f32_overflow ||
                  (target.fmm_plan->near_plan != nullptr && target.fmm_plan->near_plan->gax_f32_overflow)));
            int p_ord = skip_f32_pre ? 0 : std::max(0, cfg.p3_order);
            if (!target.is_reciprocity) {
                for (int s = 0; s < p_ord; ++s) {
                    prop_apply_device<float, DevC32>(target, d_Z_row32, d_P1_32, q, true, stream);
                    k_scale_rows_add_f32<<<grid, kBlock1D, 0, stream>>>(N, q, d_t32, d_P1_32, d_V_row32, d_Z_row32, true);
                    KORRINGA_CUDA_CHECK_LAST();
                }
            } else {
                k_scale_rows_add_f32<<<grid, kBlock1D, 0, stream>>>(N, q, d_t32, d_Z_row32, nullptr, d_P1_32, false);
                KORRINGA_CUDA_CHECK_LAST();
                for (int s = 0; s < p_ord; ++s) {
                    prop_apply_device<float, DevC32>(target, d_P1_32, d_G0_row32, q, true, stream);
                    k_add_vec<DevC32><<<grid, kBlock1D, 0, stream>>>(sz, d_V_row32, d_G0_row32, d_Z_row32);
                    KORRINGA_CUDA_CHECK_LAST();
                    k_scale_rows_add_f32<<<grid, kBlock1D, 0, stream>>>(N, q, d_t32, d_Z_row32, nullptr, d_P1_32, false);
                    KORRINGA_CUDA_CHECK_LAST();
                }
                p1_has_tZ = true;
            }
            if constexpr (use_inner_f64) {
                k_row_f32_to_row_f64<<<grid, kBlock1D, 0, stream>>>(sz, d_Z_row32, d_tmp1_64);
                KORRINGA_CUDA_CHECK_LAST();
            }
            return;
        }
        if constexpr (use_inner_f64) {
            k_strided_basis_to_row_f64<<<grid, kBlock1D, 0, stream>>>(N, q, m + 1, slot, V_ptr, d_tmp2_64);
            KORRINGA_CUDA_CHECK_LAST();
            p2_gpu->apply(d_tmp2_64, d_Z_row32, stream);
            k_row_f32_to_row_f64<<<grid, kBlock1D, 0, stream>>>(sz, d_Z_row32, d_tmp1_64);
            KORRINGA_CUDA_CHECK_LAST();
        } else {
            k_strided_basis_f32_to_row_f32<<<grid, kBlock1D, 0, stream>>>(N, q, m + 1, slot, V_ptr, d_V_row32);
            KORRINGA_CUDA_CHECK_LAST();
            p2_gpu->apply(d_V_row32, d_Z_row32, stream);
        }
    };

    std::vector<TBasis> h_tmp_host(static_cast<size_t>(q) * (m + 1));
    std::vector<TBasis> h_y_host(static_cast<size_t>(q) * m);
    std::vector<double> inv_scales(q, 1.0);
    std::vector<std::vector<c64>> H_col(q, std::vector<c64>(static_cast<size_t>(m + 1) * m, c64(0.0, 0.0)));
    std::vector<std::vector<double>> cs(q, std::vector<double>(m, 1.0));
    std::vector<std::vector<c64>> sn(q, std::vector<c64>(m, c64(0.0, 0.0)));
    std::vector<std::vector<c64>> g_rhs(q, std::vector<c64>(m + 1, c64(0.0, 0.0)));
    std::vector<c64> h_vec, y_c;
    std::vector<bool> col_active(q, true);

    int total_iters = 0, cycles = 0, cycles_since_f64 = 0;
    cuDoubleComplex one_z = make_cuDoubleComplex(1.0, 0.0), zero_z = make_cuDoubleComplex(0.0, 0.0),
                    minus_one_z = make_cuDoubleComplex(-1.0, 0.0);
    cuComplex one_c = make_cuComplex(1.0f, 0.0f), zero_c = make_cuComplex(0.0f, 0.0f),
              minus_one_c = make_cuComplex(-1.0f, 0.0f);

    const double eff_tol = (!use_inner_f64 && cfg.precision == PrecisionMode::FP32)
                               ? std::max(cfg.tol, 1e-6)
                               : cfg.tol;
    while (true) {
        double max_col_rel = 0.0;
        for (int c = 0; c < q; ++c) {
            double bn = h_norm[c];
            if (norm_B_col[c] > 0.0) {
                max_col_rel = std::max(max_col_rel, bn / norm_B_col[c]);
                col_active[c] = (bn > 1e-30 * norm_B_col[c]);
            } else {
                col_active[c] = false;
            }
            inv_scales[c] = (col_active[c] && bn > 0.0) ? (1.0 / bn) : 0.0;
            std::fill(H_col[c].begin(), H_col[c].end(), c64(0.0, 0.0));
            std::fill(g_rhs[c].begin(), g_rhs[c].end(), c64(0.0, 0.0));
            g_rhs[c][0] = c64(bn, 0.0);
        }
        if ((rel_res <= eff_tol && max_col_rel <= eff_tol * 2.0) || total_iters >= max_iters) break;

        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_inv_scales, inv_scales.data(), q * sizeof(double), cudaMemcpyHostToDevice, stream));
        k_col_to_strided_basis<TBasis, DevC64><<<grid, kBlock1D, 0, stream>>>(
            N, q, m + 1, 0, d_W_col64, V_ptr, d_inv_scales);
        KORRINGA_CUDA_CHECK_LAST();

        int k_eff = 0;
        bool any_active = true;
        for (int j = 0; j < m && total_iters < max_iters; ++j) {
            bool p1_has_tZ = false;
            apply_precond_gpu(j, p1_has_tZ);
            if constexpr (use_inner_f64) {
                k_row_f64_to_strided_basis_f64<<<grid, kBlock1D, 0, stream>>>(N, q, m, j, d_tmp1_64, Z_ptr);
                KORRINGA_CUDA_CHECK_LAST();
                if (!target.is_reciprocity) {
                    prop_apply_device<double, DevC64>(target, d_tmp1_64, d_tmp2_64, q, false, stream);
                    k_apply_op_TG0_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_t64, d_tmp1_64, d_tmp2_64, d_R_row);
                } else {
                    k_scale_rows_add_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_t64, d_tmp1_64, nullptr, d_R_row, false);
                    KORRINGA_CUDA_CHECK_LAST();
                    prop_apply_device<double, DevC64>(target, d_R_row, d_tmp2_64, q, false, stream);
                    k_sub_vec<DevC64><<<grid, kBlock1D, 0, stream>>>(sz, d_tmp1_64, d_tmp2_64, d_R_row);
                }
                KORRINGA_CUDA_CHECK_LAST();
                k_row_f64_to_col_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_R_row, W_ptr);
                KORRINGA_CUDA_CHECK_LAST();
            } else {
                k_row_f32_to_strided_basis_f32<<<grid, kBlock1D, 0, stream>>>(N, q, m, j, d_Z_row32, Z_ptr);
                KORRINGA_CUDA_CHECK_LAST();
                if (!target.is_reciprocity) {
                    prop_apply_device<float, DevC32>(target, d_Z_row32, d_G0_row32, q, false, stream);
                    k_apply_op_TG0_f32<<<grid, kBlock1D, 0, stream>>>(N, q, d_t32, d_Z_row32, d_G0_row32, d_W_row32);
                } else {
                    if (!p1_has_tZ) {
                        k_scale_rows_add_f32<<<grid, kBlock1D, 0, stream>>>(N, q, d_t32, d_Z_row32, nullptr, d_P1_32, false);
                        KORRINGA_CUDA_CHECK_LAST();
                    }
                    prop_apply_device<float, DevC32>(target, d_P1_32, d_G0_row32, q, false, stream);
                    k_sub_vec<DevC32><<<grid, kBlock1D, 0, stream>>>(sz, d_Z_row32, d_G0_row32, d_W_row32);
                }
                KORRINGA_CUDA_CHECK_LAST();
                k_row_f32_to_col_f32<<<grid, kBlock1D, 0, stream>>>(N, q, d_W_row32, W_ptr);
                KORRINGA_CUDA_CHECK_LAST();
            }

            // Batched CGS2 orthogonalization (Giraud et al. 2005)
            for (int pass = 0; pass < 2; ++pass) {
                if constexpr (use_inner_f64) {
                    KORRINGA_CUBLAS_CHECK(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, j + 1, 1, N, &one_z,
                        reinterpret_cast<const cuDoubleComplex*>(V_ptr), N, static_cast<long long>(m + 1) * N,
                        reinterpret_cast<const cuDoubleComplex*>(W_ptr), N, static_cast<long long>(N), &zero_z,
                        reinterpret_cast<cuDoubleComplex*>(h_ptr), j + 1, static_cast<long long>(m + 1), q));
                } else {
                    KORRINGA_CUBLAS_CHECK(cublasCgemmStridedBatched(
                        cublas, CUBLAS_OP_C, CUBLAS_OP_N, j + 1, 1, N, &one_c,
                        reinterpret_cast<const cuComplex*>(V_ptr), N, static_cast<long long>(m + 1) * N,
                        reinterpret_cast<const cuComplex*>(W_ptr), N, static_cast<long long>(N), &zero_c,
                        reinterpret_cast<cuComplex*>(h_ptr), j + 1, static_cast<long long>(m + 1), q));
                }
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_tmp_host.data(), h_ptr,
                                                    static_cast<size_t>(q) * (m + 1) * sizeof(TBasis),
                                                    cudaMemcpyDeviceToHost, stream));
                KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int c = 0; c < q; ++c) {
                    if (!col_active[c]) continue;
                    for (int i = 0; i <= j; ++i) {
                        H_col[c][static_cast<size_t>(j) * (m + 1) + i] +=
                            to_c64(h_tmp_host[static_cast<size_t>(c) * (m + 1) + i]);
                    }
                }
                if constexpr (use_inner_f64) {
                    KORRINGA_CUBLAS_CHECK(cublasZgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, 1, j + 1, &minus_one_z,
                        reinterpret_cast<const cuDoubleComplex*>(V_ptr), N, static_cast<long long>(m + 1) * N,
                        reinterpret_cast<const cuDoubleComplex*>(h_ptr), j + 1, static_cast<long long>(m + 1), &one_z,
                        reinterpret_cast<cuDoubleComplex*>(W_ptr), N, static_cast<long long>(N), q));
                } else {
                    KORRINGA_CUBLAS_CHECK(cublasCgemmStridedBatched(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, 1, j + 1, &minus_one_c,
                        reinterpret_cast<const cuComplex*>(V_ptr), N, static_cast<long long>(m + 1) * N,
                        reinterpret_cast<const cuComplex*>(h_ptr), j + 1, static_cast<long long>(m + 1), &one_c,
                        reinterpret_cast<cuComplex*>(W_ptr), N, static_cast<long long>(N), q));
                }
            }

            k_col_norms_colmajor<TBasis><<<q, 256, 0, stream>>>(N, q, W_ptr, d_col_norm);
            KORRINGA_CUDA_CHECK_LAST();
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_norm.data(), d_col_norm, q * sizeof(double), cudaMemcpyDeviceToHost, stream));
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));

            any_active = false;
            h_vec.resize(j + 2);
            for (int c = 0; c < q; ++c) {
                if (!col_active[c]) { inv_scales[c] = 0.0; continue; }
                double h_next = h_norm[c];
                H_col[c][static_cast<size_t>(j) * (m + 1) + (j + 1)] = c64(h_next, 0.0);
                for (int i = 0; i <= j + 1; ++i) h_vec[i] = H_col[c][static_cast<size_t>(j) * (m + 1) + i];
                givens_apply_step(j, h_vec, cs[c], sn[c], g_rhs[c]);
                for (int i = 0; i <= j + 1; ++i) H_col[c][static_cast<size_t>(j) * (m + 1) + i] = h_vec[i];

                if (h_next > 1e-14 * std::max(1.0, std::abs(g_rhs[c][0]))) inv_scales[c] = 1.0 / h_next;
                else { inv_scales[c] = 0.0; col_active[c] = false; }
                if (norm_B_col[c] > 0.0 && std::abs(g_rhs[c][j + 1]) <= 0.5 * eff_tol * norm_B_col[c]) {
                    col_active[c] = false;
                }
                if (col_active[c]) any_active = true;
            }
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_inv_scales, inv_scales.data(), q * sizeof(double), cudaMemcpyHostToDevice, stream));
            k_col_to_strided_basis<TBasis, TBasis><<<grid, kBlock1D, 0, stream>>>(
                N, q, m + 1, j + 1, W_ptr, V_ptr, d_inv_scales);
            KORRINGA_CUDA_CHECK_LAST();
            k_eff = j + 1;
            ++total_iters;
            if (!any_active) break;
        }

        std::fill(h_y_host.begin(), h_y_host.end(), TBasis(0));
        double est_max_col_rel = 0.0;
        for (int c = 0; c < q; ++c) {
            if (norm_B_col[c] == 0.0) continue;
            est_max_col_rel = std::max(est_max_col_rel, std::abs(g_rhs[c][k_eff]) / norm_B_col[c]);
            back_substitute_hessenberg(k_eff, m + 1, H_col[c], g_rhs[c], y_c);
            for (int i = 0; i < k_eff; ++i) {
                if constexpr (use_inner_f64) {
                    h_y_host[static_cast<size_t>(c) * m + i] = to_dev64(y_c[i]);
                } else {
                    h_y_host[static_cast<size_t>(c) * m + i] = to_dev32(y_c[i]);
                }
            }
        }
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(y_ptr, h_y_host.data(), static_cast<size_t>(q) * m * sizeof(TBasis),
                                            cudaMemcpyHostToDevice, stream));

        if constexpr (use_inner_f64) {
            KORRINGA_CUBLAS_CHECK(cublasZgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, 1, k_eff, &one_z,
                reinterpret_cast<const cuDoubleComplex*>(Z_ptr), N, static_cast<long long>(m) * N,
                reinterpret_cast<const cuDoubleComplex*>(y_ptr), m, static_cast<long long>(m), &one_z,
                reinterpret_cast<cuDoubleComplex*>(d_X_col64), N, static_cast<long long>(N), q));
            k_col_f64_to_row_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_X_col64, d_X_row);
            KORRINGA_CUDA_CHECK_LAST();
        } else {
            KORRINGA_CUBLAS_CHECK(cublasCgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, 1, k_eff, &one_c,
                reinterpret_cast<const cuComplex*>(Z_ptr), N, static_cast<long long>(m) * N,
                reinterpret_cast<const cuComplex*>(y_ptr), m, static_cast<long long>(m), &zero_c,
                reinterpret_cast<cuComplex*>(d_tmp_col32), N, static_cast<long long>(N), q));
            k_accum_col_f32_to_row_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_tmp_col32, d_X_row);
            KORRINGA_CUDA_CHECK_LAST();
        }
        ++cycles;

        bool check_f64 = use_inner_f64 ||
                         (cfg.precision != PrecisionMode::FP32 &&
                          (!any_active || total_iters >= max_iters ||
                           est_max_col_rel <= std::max(1.05 * cfg.tol, 1e-6) || cycles_since_f64 >= 6));
        if (check_f64) {
            eval_outer_residual_gpu_f64(target, d_t64, N, q, d_B_row, d_X_row, d_R_row,
                                        d_tmp1_64, use_inner_f64 ? d_tmp2_64 : nullptr,
                                        cfg.precision != PrecisionMode::FP64, d_Z_row32, d_G0_row32, stream);
            cycles_since_f64 = 0;
        } else {
            eval_fp32_residual_into_R();
            ++cycles_since_f64;
        }
        k_row_f64_to_col_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_R_row, d_W_col64);
        KORRINGA_CUDA_CHECK_LAST();
        k_col_norms_colmajor<DevC64><<<q, 256, 0, stream>>>(N, q, d_W_col64, d_col_norm);
        KORRINGA_CUDA_CHECK_LAST();
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_norm.data(), d_col_norm, q * sizeof(double), cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        r_norm2 = 0.0;
        r_norm2_w = 0.0;
        double post_max_col = 0.0;
        for (int c = 0; c < q; ++c) {
            double wc = (col_weights != nullptr) ? col_weights[c] : 1.0;
            r_norm2 += h_norm[c] * h_norm[c];
            r_norm2_w += (wc * h_norm[c]) * (wc * h_norm[c]);
            if (norm_B_col[c] > 0.0) {
                post_max_col = std::max(post_max_col, h_norm[c] / norm_B_col[c]);
            }
        }
        r_norm = std::sqrt(std::max(0.0, r_norm2));
        rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;

        if (!check_f64 && cfg.precision != PrecisionMode::FP32 &&
            ((rel_res <= cfg.tol && post_max_col <= cfg.tol * 2.0) || total_iters >= max_iters)) {
            eval_outer_residual_gpu_f64(target, d_t64, N, q, d_B_row, d_X_row, d_R_row,
                                        d_tmp1_64, nullptr, cfg.precision != PrecisionMode::FP64,
                                        d_Z_row32, d_G0_row32, stream);
            cycles_since_f64 = 0;
            k_row_f64_to_col_f64<<<grid, kBlock1D, 0, stream>>>(N, q, d_R_row, d_W_col64);
            KORRINGA_CUDA_CHECK_LAST();
            k_col_norms_colmajor<DevC64><<<q, 256, 0, stream>>>(N, q, d_W_col64, d_col_norm);
            KORRINGA_CUDA_CHECK_LAST();
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_norm.data(), d_col_norm, q * sizeof(double), cudaMemcpyDeviceToHost, stream));
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            r_norm2 = 0.0;
            r_norm2_w = 0.0;
            for (int c = 0; c < q; ++c) {
                double wc = (col_weights != nullptr) ? col_weights[c] : 1.0;
                r_norm2 += h_norm[c] * h_norm[c];
                r_norm2_w += (wc * h_norm[c]) * (wc * h_norm[c]);
            }
            r_norm = std::sqrt(std::max(0.0, r_norm2));
            rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;
        }
    }

    X_blk_out.resize(sz);
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(X_blk_out.data(), d_X_row, sz * sizeof(DevC64), cudaMemcpyDeviceToHost, stream));
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    total_iters_out = total_iters;
    cycles_out = cycles;
    b_norm2_out = b_norm2_w;
    r_norm2_out = r_norm2_w;
}

template <typename TBasis>
SolverOutput solve_fgmres_gpu_driver(const ClusterSpec& cluster,
                                     const std::vector<int>& atom_lmax_in,
                                     const GpuPropTarget& target,
                                     const TMatrixTable& tmat,
                                     int energy_idx,
                                     const std::vector<DevC64>& t_diag,
                                     const c64* B_row_full,
                                     int q_total,
                                     int anchor_atom,
                                     SolverMethod method,
                                     const SolverConfig& cfg,
                                     const std::vector<c64>* warm_guess,
                                     double est_rho,
                                     const std::vector<double>* col_weights = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    constexpr bool use_inner_f64 = std::is_same_v<TBasis, DevC64>;
    int N = target.near_plan.n_dim;
    size_t sz_full = static_cast<size_t>(N) * q_total;

    // Warm RTR + FMM GPU contexts before VRAM budgeting so batch cap reflects exact context size
    if (target.near_plan.n_edges > 0) {
        (void)ensure_rtr_gpu(target.near_plan);
    }
    if (target.fmm_plan != nullptr && !target.fmm_plan->m2l_pairs.empty()) {
        (void)ensure_fmm_gpu(*target.fmm_plan, *target.cluster);
    }
    if (N > 500000) {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        pool.release_large_transient_slabs();
    }
    int batch_cap = compute_iter_panel_cap(target, N, q_total, std::max(1, cfg.gmres_restart),
                                           use_inner_f64, false);

    cudaStream_t stream = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
    }
    DeviceBuf<DevC64> d_t64(N);
    DeviceBuf<DevC32> d_t32(N);
    d_t64.upload_async(t_diag.data(), N, stream);
    std::vector<DevC32> h_t32(N);
    for (int i = 0; i < N; ++i) h_t32[i] = DevC32(t_diag[i]);
    d_t32.upload_async(h_t32.data(), N, stream);

    auto t_pre0 = std::chrono::steady_clock::now();
    P2CoreGPU p2_gpu;
    const bool p2_skip_ovf =
        target.near_plan.gax_f32_overflow ||
        (target.fmm_plan != nullptr &&
         (target.fmm_plan->m2l_f32_overflow ||
          (target.fmm_plan->near_plan != nullptr && target.fmm_plan->near_plan->gax_f32_overflow)));
    if (method == SolverMethod::FGMRES_P2_Core && !p2_skip_ovf) {
        p2_gpu.init(cluster, anchor_atom, target.near_plan, d_t32.ptr,
                    std::min(q_total, batch_cap), cfg.p2_core_atoms, target.is_reciprocity, stream);
    }
    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    double precond_ms = elapsed_ms(t_pre0);

    SolverOutput out;
    out.n_atoms = cluster.n_atoms();
    out.n_dim = N;
    out.q_rhs = q_total;
    out.formulation_used = target.is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row_full, B_row_full + sz_full);
    out.C_total.resize(sz_full);

    int max_iters_used = 0, max_cycles_used = 0;
    double sum_b2 = 0.0, sum_r2 = 0.0;
    std::vector<c64> h_B_blk, h_W_blk, h_X_blk;

    for (int col0 = 0; col0 < q_total; col0 += batch_cap) {
        int qb = std::min(batch_cap, q_total - col0);
        if (method == SolverMethod::FGMRES_P2_Core) p2_gpu.ensure_rhs_cols(qb, stream);

        const c64* B_ptr = B_row_full;
        const c64* W_ptr_in = (warm_guess != nullptr && warm_guess->size() == sz_full) ? warm_guess->data() : nullptr;
        if (qb < q_total) {
            size_t sz_b = static_cast<size_t>(N) * qb;
            h_B_blk.resize(sz_b);
            for (int r = 0; r < N; ++r) {
                std::copy_n(B_row_full + static_cast<size_t>(r) * q_total + col0, qb,
                            h_B_blk.data() + static_cast<size_t>(r) * qb);
            }
            B_ptr = h_B_blk.data();
            if (W_ptr_in != nullptr) {
                h_W_blk.resize(sz_b);
                for (int r = 0; r < N; ++r) {
                    std::copy_n(warm_guess->data() + static_cast<size_t>(r) * q_total + col0, qb,
                                h_W_blk.data() + static_cast<size_t>(r) * qb);
                }
                W_ptr_in = h_W_blk.data();
            }
        }

        int iters_b = 0, cyc_b = 0;
        double b2 = 0.0, r2 = 0.0;
        const double* w_ptr = (col_weights != nullptr && static_cast<int>(col_weights->size()) == q_total)
                                  ? (col_weights->data() + col0)
                                  : nullptr;
        solve_fgmres_gpu_panel<TBasis>(
            target, N, qb, d_t64.ptr, d_t32.ptr, B_ptr, w_ptr,
            (method == SolverMethod::FGMRES_P2_Core && !p2_skip_ovf) ? &p2_gpu : nullptr,
            (method == SolverMethod::FGMRES_P2_Core && p2_skip_ovf) ? SolverMethod::FGMRES_P3_Ord2 : method,
            cfg, W_ptr_in, iters_b, cyc_b, b2, r2, h_X_blk);

        max_iters_used = std::max(max_iters_used, iters_b);
        max_cycles_used = std::max(max_cycles_used, cyc_b);
        sum_b2 += b2;
        sum_r2 += r2;

        if (qb == q_total) {
            out.C_total = std::move(h_X_blk);
        } else {
            for (int r = 0; r < N; ++r) {
                std::copy_n(h_X_blk.data() + static_cast<size_t>(r) * qb, qb,
                            out.C_total.data() + static_cast<size_t>(r) * q_total + col0);
            }
        }
    }

    double rel_res = (sum_b2 > 0.0) ? std::sqrt(sum_r2 / sum_b2) : 0.0;
    std::string mname = (method == SolverMethod::FGMRES_P2_Core) ? "FGMRES_P2_Core" : "FGMRES_P3_Ord2";
    populate_certificate_and_timings(cluster, atom_lmax_in, target, tmat, energy_idx, rel_res, est_rho,
                                     mname, max_iters_used, max_cycles_used, precond_ms, elapsed_ms(t0), out);
    out.timings.precision_used = use_inner_f64
                                     ? "FP64"
                                     : ((cfg.precision == PrecisionMode::FP32) ? "FP32" : "MixedFP32_FP64");
    return out;
}

SolverOutput solve_cbs_gpu(const ClusterSpec& cluster,
                           const std::vector<int>& atom_lmax_in,
                           const GpuPropTarget& target,
                           const TMatrixTable& tmat,
                           int energy_idx,
                           const std::vector<DevC64>& t_diag,
                           const c64* B_row_full,
                           int q_total,
                           const SolverConfig& cfg,
                           const std::vector<c64>* warm_guess,
                           double est_rho,
                           const std::vector<double>* col_weights = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    int N = target.near_plan.n_dim;
    size_t sz_full = static_cast<size_t>(N) * q_total;
    const double weak_thresh = std::max(0.08, cfg.cbs_t_cutoff);
    std::vector<int> is_weak(N, 0);
    std::vector<DevC64> p_diag(N, DevC64(0.0, 0.0)), inv_t_diag(N, DevC64(0.0, 0.0));
    for (int i = 0; i < N; ++i) {
        double t_abs = cabs_dev(t_diag[i]);
        if (t_abs < weak_thresh) {
            is_weak[i] = 1;
            p_diag[i] = -t_diag[i];
        } else {
            is_weak[i] = 0;
            DevC64 inv_t = DevC64(1.0, 0.0) / t_diag[i];
            inv_t_diag[i] = inv_t;
            double neg_re = -inv_t.re;
            double p_val = (neg_re > 1e-12) ? (1.0 / neg_re) : (1.0 / cabs_dev(inv_t));
            p_diag[i] = DevC64(p_val, 0.0);
        }
    }

    if (target.fmm_plan != nullptr && !target.fmm_plan->m2l_pairs.empty()) {
        (void)ensure_fmm_gpu(*target.fmm_plan, *target.cluster);
    }
    int batch_cap = compute_iter_panel_cap(target, N, q_total, 1, true, true);

    bool fixed_alpha = (cfg.cbs_alpha_re != 0.0 || cfg.cbs_alpha_im != 0.0);
    DevC64 user_alpha(cfg.cbs_alpha_re, cfg.cbs_alpha_im);
    int max_iters = std::max(1, cfg.max_iters);

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
        cublas = pool.get_cublas();
    }

    size_t sz_pan = static_cast<size_t>(N) * batch_cap;
    ScopedArena arena(ScopedArena::align256(N * sizeof(int)) +
                      3 * ScopedArena::align256(N * sizeof(DevC64)) +
                      8 * ScopedArena::align256(sz_pan * sizeof(DevC64)) +
                      ScopedArena::align256(batch_cap * sizeof(DevC64)));
    int* d_weak = arena.slice<int>(N);
    DevC64* d_t64 = arena.slice<DevC64>(N);
    DevC64* d_inv_t = arena.slice<DevC64>(N);
    DevC64* d_p64 = arena.slice<DevC64>(N);
    DevC64* d_B_row = arena.slice<DevC64>(sz_pan);
    DevC64* d_C_eff0 = arena.slice<DevC64>(sz_pan);
    DevC64* d_pb = arena.slice<DevC64>(sz_pan);
    DevC64* d_F = arena.slice<DevC64>(sz_pan);
    DevC64* d_r = arena.slice<DevC64>(sz_pan);
    DevC64* d_w = arena.slice<DevC64>(sz_pan);
    DevC64* d_tmp1 = arena.slice<DevC64>(sz_pan);
    DevC64* d_tmp2 = arena.slice<DevC64>(sz_pan);
    DevC64* d_alpha = arena.slice<DevC64>(batch_cap);

    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_weak, is_weak.data(), N * sizeof(int), cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_t64, t_diag.data(), N * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_inv_t, inv_t_diag.data(), N * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_p64, p_diag.data(), N * sizeof(DevC64), cudaMemcpyHostToDevice, stream));

    SolverOutput out;
    out.n_atoms = cluster.n_atoms();
    out.n_dim = N;
    out.q_rhs = q_total;
    out.formulation_used = target.is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row_full, B_row_full + sz_full);
    out.C_total.resize(sz_full);

    int max_iters_used = 0;
    double sum_b2 = 0.0, sum_r2 = 0.0;
    std::vector<c64> h_B_blk, h_W_blk, h_X_blk;

    for (int col0 = 0; col0 < q_total; col0 += batch_cap) {
        int qb = std::min(batch_cap, q_total - col0);
        size_t sz = static_cast<size_t>(N) * qb;
        int grid = static_cast<int>((sz + kBlock1D - 1) / kBlock1D);
        int grid1 = static_cast<int>((N + kBlock1D - 1) / kBlock1D);

        if (qb == q_total) {
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_B_row, B_row_full, sz * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
        } else {
            h_B_blk.resize(sz);
            for (int r = 0; r < N; ++r) {
                std::copy_n(B_row_full + static_cast<size_t>(r) * q_total + col0, qb,
                            h_B_blk.data() + static_cast<size_t>(r) * qb);
            }
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_B_row, h_B_blk.data(), sz * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
        }

        if (!target.is_reciprocity) {
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_C_eff0, d_B_row, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
        } else {
            k_scale_rows_add_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_t64, d_B_row, nullptr, d_C_eff0, false);
            KORRINGA_CUDA_CHECK_LAST();
        }
        prop_apply_device<double, DevC64>(target, d_C_eff0, d_tmp1, qb, false, stream);
        k_cbs_init_pb_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_p64, d_tmp1, d_pb);
        KORRINGA_CUDA_CHECK_LAST();

        double eff0_norm = 0.0;
        KORRINGA_CUBLAS_CHECK(cublasDznrm2(
            cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_C_eff0), 1, &eff0_norm));

        if (warm_guess != nullptr && warm_guess->size() == sz_full) {
            if (qb == q_total) {
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_tmp1, warm_guess->data(), sz * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
            } else {
                h_W_blk.resize(sz);
                for (int r = 0; r < N; ++r) {
                    std::copy_n(warm_guess->data() + static_cast<size_t>(r) * q_total + col0, qb,
                                h_W_blk.data() + static_cast<size_t>(r) * qb);
                }
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_tmp1, h_W_blk.data(), sz * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
            }
            if (!target.is_reciprocity) {
                k_sub_vec<DevC64><<<grid, kBlock1D, 0, stream>>>(sz, d_tmp1, d_C_eff0, d_F);
            } else {
                k_scale_rows_add_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_t64, d_tmp1, nullptr, d_tmp2, false);
                KORRINGA_CUDA_CHECK_LAST();
                k_sub_vec<DevC64><<<grid, kBlock1D, 0, stream>>>(sz, d_tmp2, d_C_eff0, d_F);
            }
            KORRINGA_CUDA_CHECK_LAST();
        } else {
            KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_F, 0, sz * sizeof(DevC64), stream));
        }

        auto eval_cbs_res = [&]() {
            prop_apply_device<double, DevC64>(target, d_F, d_tmp1, qb, false, stream);
            k_cbs_apply_PW_f64<<<grid, kBlock1D, 0, stream>>>(
                N, qb, d_weak, d_t64, d_inv_t, d_p64, d_F, d_tmp1, d_pb, d_r, true);
            KORRINGA_CUDA_CHECK_LAST();
        };
        auto eval_cbs_outer_rel = [&]() -> double {
            k_cbs_add_C0_f64<<<grid, kBlock1D, 0, stream>>>(sz, d_F, d_C_eff0, d_tmp1);
            KORRINGA_CUDA_CHECK_LAST();
            prop_apply_device<double, DevC64>(target, d_tmp1, d_tmp2, qb, false, stream);
            k_residual_TG0_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_t64, d_C_eff0, d_tmp1, d_tmp2, d_w);
            KORRINGA_CUDA_CHECK_LAST();
            double r_eff = 0.0;
            KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_w), 1, &r_eff));
            return (eff0_norm > 0.0) ? (r_eff / eff0_norm) : 0.0;
        };

        eval_cbs_res();

        std::vector<DevC64> h_alpha(qb, user_alpha);
        int iters = 0;
        double rel_eff = 1.0;
        double prev_check_rel = std::numeric_limits<double>::infinity();
        double best_rel = std::numeric_limits<double>::infinity();
        DeviceBuf<DevC64> d_best_F(sz);
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_best_F.ptr, d_F, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
        bool trigger_rescue = false;

        for (int it = 0; it < max_iters; ++it) {
            if (it % 10 == 0) {
                rel_eff = eval_cbs_outer_rel();
                if (std::isfinite(rel_eff) && rel_eff < best_rel) {
                    best_rel = rel_eff;
                    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_best_F.ptr, d_F, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
                }
                if (rel_eff <= cfg.tol) break;
                if (cfg.cbs_use_osnabrugge_shift && it >= 10) {
                    if (!std::isfinite(rel_eff) || rel_eff > 0.85 * prev_check_rel ||
                        rel_eff > 1.05 * best_rel) {
                        if (std::isfinite(best_rel) && best_rel < rel_eff) {
                            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_F, d_best_F.ptr, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
                            eval_cbs_res();
                            rel_eff = best_rel;
                        }
                        trigger_rescue = true;
                        break;
                    }
                }
                prev_check_rel = rel_eff;
            }
            if (fixed_alpha) {
                if (it > 0) eval_cbs_res();
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_alpha, h_alpha.data(), qb * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
                k_cbs_update_step_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_alpha, nullptr, d_F, d_r, false);
                KORRINGA_CUDA_CHECK_LAST();
            } else {
                if (it > 0 && (it % 25 == 0)) eval_cbs_res();
                prop_apply_device<double, DevC64>(target, d_r, d_tmp1, qb, false, stream);
                k_cbs_apply_PW_f64<<<grid, kBlock1D, 0, stream>>>(
                    N, qb, d_weak, d_t64, d_inv_t, d_p64, d_r, d_tmp1, nullptr, d_w, false);
                KORRINGA_CUDA_CHECK_LAST();
                for (int c = 0; c < qb; ++c) {
                    cuDoubleComplex num = make_cuDoubleComplex(0.0, 0.0);
                    double nrm_w = 0.0;
                    KORRINGA_CUBLAS_CHECK(cublasZdotc(
                        cublas, N,
                        reinterpret_cast<const cuDoubleComplex*>(d_w + c), qb,
                        reinterpret_cast<const cuDoubleComplex*>(d_r + c), qb, &num));
                    KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                        cublas, N, reinterpret_cast<const cuDoubleComplex*>(d_w + c), qb, &nrm_w));
                    double den = nrm_w * nrm_w;
                    h_alpha[c] = (den > 1e-35) ? DevC64(cuCreal(num) / den, cuCimag(num) / den)
                                               : DevC64(0.0, 0.0);
                }
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_alpha, h_alpha.data(), qb * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
                k_cbs_update_step_f64<<<grid, kBlock1D, 0, stream>>>(N, qb, d_alpha, d_w, d_F, d_r, true);
                KORRINGA_CUDA_CHECK_LAST();
            }
            ++iters;
        }

        // Osnabrugge / g1opt complex-shift rescue on PW when 1-step GPU CBS stalls
        if (trigger_rescue && rel_eff > cfg.tol && iters < max_iters && N > 0) {
            eval_cbs_res();

            // 1) Compact m=10 Arnoldi Ritz-hull omega_opt search on PW on GPU
            const int m_arn = std::max(2, std::min(std::max(4, cfg.omega_arnoldi_m), N));
            DeviceBuf<DevC64> d_V_arn(static_cast<size_t>(m_arn + 1) * N);
            std::vector<c64> H_arn(static_cast<size_t>(m_arn) * m_arn, c64(0.0, 0.0));

            double seed_nrm = 0.0;
            for (int c = 0; c < qb && seed_nrm == 0.0; ++c) {
                double cn = 0.0;
                KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                    cublas, N, reinterpret_cast<const cuDoubleComplex*>(d_r + c), qb, &cn));
                if (cn > 0.0 && std::isfinite(cn)) {
                    seed_nrm = cn;
                    KORRINGA_CUBLAS_CHECK(cublasZcopy(
                        cublas, N,
                        reinterpret_cast<const cuDoubleComplex*>(d_r + c), qb,
                        reinterpret_cast<cuDoubleComplex*>(d_tmp1), 1));
                    k_cbs_copy_col_scaled_f64<<<grid1, kBlock1D, 0, stream>>>(
                        N, 1, 0, d_tmp1, -cn, d_V_arn.ptr);
                    KORRINGA_CUDA_CHECK_LAST();
                }
            }
            if (seed_nrm == 0.0) {
                std::vector<c64> h_seed(N);
                double sn2 = 0.0;
                for (int r = 0; r < N; ++r) {
                    h_seed[r] = c64(std::cos(0.37 * r + 0.11), std::sin(0.53 * r - 0.17));
                    sn2 += std::norm(h_seed[r]);
                }
                double inv_sn = 1.0 / std::sqrt(sn2);
                for (int r = 0; r < N; ++r) h_seed[r] *= inv_sn;
                d_V_arn.upload_async(reinterpret_cast<const DevC64*>(h_seed.data()), N, stream);
            }

            int m_actual = 0;
            for (int j = 0; j < m_arn; ++j) {
                m_actual = j + 1;
                const DevC64* d_vj = d_V_arn.ptr + static_cast<size_t>(j) * N;
                DevC64* d_w_arn = d_V_arn.ptr + static_cast<size_t>(j + 1) * N;
                prop_apply_device<double, DevC64>(target, d_vj, d_tmp1, 1, false, stream);
                k_cbs_apply_PW_f64<<<grid1, kBlock1D, 0, stream>>>(
                    N, 1, d_weak, d_t64, d_inv_t, d_p64, d_vj, d_tmp1, nullptr, d_w_arn, false);
                KORRINGA_CUDA_CHECK_LAST();

                for (int pass = 0; pass < 2; ++pass) {
                    for (int i = 0; i <= j; ++i) {
                        const DevC64* d_vi = d_V_arn.ptr + static_cast<size_t>(i) * N;
                        cuDoubleComplex hij_cu = make_cuDoubleComplex(0.0, 0.0);
                        KORRINGA_CUBLAS_CHECK(cublasZdotc(
                            cublas, N,
                            reinterpret_cast<const cuDoubleComplex*>(d_vi), 1,
                            reinterpret_cast<const cuDoubleComplex*>(d_w_arn), 1, &hij_cu));
                        c64 hij(cuCreal(hij_cu), cuCimag(hij_cu));
                        H_arn[static_cast<size_t>(j) * m_arn + i] += hij;
                        cuDoubleComplex neg_hij = make_cuDoubleComplex(-hij.real(), -hij.imag());
                        KORRINGA_CUBLAS_CHECK(cublasZaxpy(
                            cublas, N, &neg_hij,
                            reinterpret_cast<const cuDoubleComplex*>(d_vi), 1,
                            reinterpret_cast<cuDoubleComplex*>(d_w_arn), 1));
                    }
                }
                double hn = 0.0;
                KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                    cublas, N, reinterpret_cast<const cuDoubleComplex*>(d_w_arn), 1, &hn));
                if (hn < 1e-13 || !std::isfinite(hn)) break;
                if (j + 1 < m_arn) {
                    H_arn[static_cast<size_t>(j) * m_arn + (j + 1)] = c64(hn, 0.0);
                }
                double inv_h = 1.0 / hn;
                KORRINGA_CUBLAS_CHECK(cublasZdscal(
                    cublas, N, &inv_h, reinterpret_cast<cuDoubleComplex*>(d_w_arn), 1));
            }
            d_V_arn.free();

            std::vector<c64> ritz;
            if (m_actual > 0) {
                std::vector<c64> H_sub(static_cast<size_t>(m_actual) * m_actual);
                for (int j = 0; j < m_actual; ++j) {
                    for (int i = 0; i < m_actual; ++i) {
                        H_sub[static_cast<size_t>(j) * m_actual + i] =
                            H_arn[static_cast<size_t>(j) * m_arn + i];
                    }
                }
                ritz.assign(m_actual, c64(0.0, 0.0));
                const char jobn = 'N';
                int ld = 1, lwork = -1, info = 0;
                c64 wq(0.0, 0.0);
                std::vector<double> rwork(2 * m_actual, 0.0);
                zgeev_(&jobn, &jobn, &m_actual, H_sub.data(), &m_actual, ritz.data(),
                       nullptr, &ld, nullptr, &ld, &wq, &lwork, rwork.data(), &info);
                lwork = std::max(1, static_cast<int>(wq.real()) + 1);
                std::vector<c64> work(lwork);
                zgeev_(&jobn, &jobn, &m_actual, H_sub.data(), &m_actual, ritz.data(),
                       nullptr, &ld, nullptr, &ld, work.data(), &lwork, rwork.data(), &info);
                if (info != 0) ritz.clear();
            }

            c64 omega_opt(1.0, 0.0);
            double rho_opt = 1.0;
            if (!ritz.empty()) {
                auto eval_c = [&](c64 om) -> double {
                    double mx = 0.0;
                    for (const c64& lam : ritz) {
                        double v = std::abs(c64(1.0, 0.0) - om * lam);
                        if (v > mx) mx = v;
                    }
                    return mx;
                };
                rho_opt = eval_c(omega_opt);
                for (int ir = 1; ir <= 19; ++ir) {
                    double re = 0.1 * ir - 0.05;
                    for (int ii = -9; ii <= 9; ++ii) {
                        c64 cand(re, 0.1 * ii);
                        double f = eval_c(cand);
                        if (f < rho_opt) {
                            rho_opt = f;
                            omega_opt = cand;
                        }
                    }
                }
                double step = 0.1;
                for (int ref = 0; ref < 6; ++ref) {
                    step *= 0.5;
                    bool imp = true;
                    while (imp) {
                        imp = false;
                        const c64 dirs[4] = {
                            c64(step, 0.0), c64(-step, 0.0), c64(0.0, step), c64(0.0, -step)};
                        for (const c64& d : dirs) {
                            c64 cand = omega_opt + d;
                            if (std::abs(cand) < 1e-3 || std::abs(cand) > 3.0) continue;
                            double f = eval_c(cand);
                            if (f < rho_opt) {
                                rho_opt = f;
                                omega_opt = cand;
                                imp = true;
                            }
                        }
                    }
                }
            }

            // 2) If g1opt contraction is strong (rho_opt < 0.88), run complex-shifted g1opt series
            if (rho_opt < 0.88) {
                double g1_prev = rel_eff;
                int g1_lim = std::min(max_iters, iters + 50);
                DevC64 neg_omega(-omega_opt.real(), -omega_opt.imag());
                for (int k = 0; iters < g1_lim; ++k) {
                    if (k > 0 && k % 10 == 0) {
                        rel_eff = eval_cbs_outer_rel();
                        if (std::isfinite(rel_eff) && rel_eff < best_rel) {
                            best_rel = rel_eff;
                            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_best_F.ptr, d_F, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
                        }
                        if (rel_eff <= cfg.tol) break;
                        if (!std::isfinite(rel_eff) || rel_eff > 0.90 * g1_prev) {
                            if (std::isfinite(best_rel) && best_rel < rel_eff) {
                                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_F, d_best_F.ptr, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
                                rel_eff = best_rel;
                            }
                            break;
                        }
                        g1_prev = rel_eff;
                    }
                    eval_cbs_res();
                    k_cbs_axpy_scalar_f64<<<grid, kBlock1D, 0, stream>>>(sz, neg_omega, d_r, d_F);
                    KORRINGA_CUDA_CHECK_LAST();
                    ++iters;
                }
                if (rel_eff > cfg.tol) {
                    rel_eff = eval_cbs_outer_rel();
                    if (std::isfinite(rel_eff) && rel_eff < best_rel) {
                        best_rel = rel_eff;
                        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_best_F.ptr, d_F, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }

            // 3) Minimal-residual restarted GMRES(32) directly on PW on GPU
            if (rel_eff > cfg.tol && iters < max_iters) {
                int m_res = std::max(2, std::min(32, N));
                const size_t b_vram_now = live_vram_budget_bytes();
                if (b_vram_now > 0) {
                    while (m_res > 2 &&
                           static_cast<size_t>(m_res + 1) * sz * sizeof(DevC64) > b_vram_now) {
                        m_res = std::max(2, m_res / 2);
                    }
                }
                DeviceBuf<DevC64> d_V_g(static_cast<size_t>(m_res + 1) * sz);
                DeviceBuf<double> d_r0_col(qb);

                std::vector<std::vector<c64>> H_g(qb, std::vector<c64>(static_cast<size_t>(m_res + 1) * m_res));
                std::vector<std::vector<double>> cs_g(qb, std::vector<double>(m_res, 1.0));
                std::vector<std::vector<c64>> sn_g(qb, std::vector<c64>(m_res, c64(0.0, 0.0)));
                std::vector<std::vector<c64>> g_g(qb, std::vector<c64>(m_res + 1, c64(0.0, 0.0)));
                std::vector<double> r0_col(qb, 0.0);
                std::vector<int> col_act(qb, 1);

                while (iters < max_iters && rel_eff > cfg.tol) {
                    eval_cbs_res();
                    bool any_act = false;
                    for (int c = 0; c < qb; ++c) {
                        double r0c = 0.0;
                        KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                            cublas, N, reinterpret_cast<const cuDoubleComplex*>(d_r + c), qb, &r0c));
                        r0_col[c] = r0c;
                        col_act[c] = (r0c > 0.0 && std::isfinite(r0c)) ? 1 : 0;
                        if (col_act[c]) any_act = true;
                        std::fill(H_g[c].begin(), H_g[c].end(), c64(0.0, 0.0));
                        std::fill(g_g[c].begin(), g_g[c].end(), c64(0.0, 0.0));
                        g_g[c][0] = c64(r0c, 0.0);
                    }
                    if (!any_act) break;

                    d_r0_col.upload_async(r0_col.data(), qb, stream);
                    k_cbs_init_gmres_v0_f64<<<grid, kBlock1D, 0, stream>>>(
                        N, qb, d_r, d_r0_col.ptr, d_V_g.ptr);
                    KORRINGA_CUDA_CHECK_LAST();

                    int k_eff = 0;
                    for (int j = 0; j < m_res && iters < max_iters; ++j) {
                        DevC64* d_Vj = d_V_g.ptr + static_cast<size_t>(j) * sz;
                        DevC64* d_Vj1 = d_V_g.ptr + static_cast<size_t>(j + 1) * sz;
                        prop_apply_device<double, DevC64>(target, d_Vj, d_tmp1, qb, false, stream);
                        k_cbs_apply_PW_f64<<<grid, kBlock1D, 0, stream>>>(
                            N, qb, d_weak, d_t64, d_inv_t, d_p64, d_Vj, d_tmp1, nullptr, d_w, false);
                        KORRINGA_CUDA_CHECK_LAST();
                        ++iters;
                        k_eff = j + 1;

                        bool still_active = false;
                        for (int c = 0; c < qb; ++c) {
                            if (!col_act[c]) {
                                k_cbs_zero_col_f64<<<grid1, kBlock1D, 0, stream>>>(N, qb, c, d_Vj1);
                                KORRINGA_CUDA_CHECK_LAST();
                                continue;
                            }
                            c64* hcol = H_g[c].data() + static_cast<size_t>(j) * (m_res + 1);
                            std::vector<c64> h_col_vec(hcol, hcol + (m_res + 1));
                            for (int pass = 0; pass < 2; ++pass) {
                                for (int i = 0; i <= j; ++i) {
                                    const DevC64* d_Vi = d_V_g.ptr + static_cast<size_t>(i) * sz;
                                    cuDoubleComplex hij_cu = make_cuDoubleComplex(0.0, 0.0);
                                    KORRINGA_CUBLAS_CHECK(cublasZdotc(
                                        cublas, N,
                                        reinterpret_cast<const cuDoubleComplex*>(d_Vi + c), qb,
                                        reinterpret_cast<const cuDoubleComplex*>(d_w + c), qb, &hij_cu));
                                    c64 hij(cuCreal(hij_cu), cuCimag(hij_cu));
                                    h_col_vec[i] += hij;
                                    cuDoubleComplex neg_hij = make_cuDoubleComplex(-hij.real(), -hij.imag());
                                    KORRINGA_CUBLAS_CHECK(cublasZaxpy(
                                        cublas, N, &neg_hij,
                                        reinterpret_cast<const cuDoubleComplex*>(d_Vi + c), qb,
                                        reinterpret_cast<cuDoubleComplex*>(d_w + c), qb));
                                }
                            }
                            double hn = 0.0;
                            KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                                cublas, N, reinterpret_cast<const cuDoubleComplex*>(d_w + c), qb, &hn));
                            h_col_vec[j + 1] = c64(hn, 0.0);
                            givens_apply_step(j, h_col_vec, cs_g[c], sn_g[c], g_g[c]);
                            std::copy_n(h_col_vec.data(), m_res + 1, hcol);

                            if (hn > 1e-14 * r0_col[c] && std::isfinite(hn)) {
                                k_cbs_copy_col_scaled_f64<<<grid1, kBlock1D, 0, stream>>>(
                                    N, qb, c, d_w, hn, d_Vj1);
                                KORRINGA_CUDA_CHECK_LAST();
                            } else {
                                k_cbs_zero_col_f64<<<grid1, kBlock1D, 0, stream>>>(N, qb, c, d_Vj1);
                                KORRINGA_CUDA_CHECK_LAST();
                                col_act[c] = 0;
                            }
                            if (r0_col[c] > 0.0 && std::abs(g_g[c][j + 1]) <= 0.25 * cfg.tol * r0_col[c]) {
                                col_act[c] = 0;
                            }
                            if (col_act[c]) still_active = true;
                        }
                        if (!still_active) break;
                    }

                    std::vector<c64> y_c;
                    for (int c = 0; c < qb; ++c) {
                        if (r0_col[c] == 0.0) continue;
                        back_substitute_hessenberg(k_eff, m_res + 1, H_g[c], g_g[c], y_c);
                        for (int i = 0; i < k_eff; ++i) {
                            const DevC64* d_Vi = d_V_g.ptr + static_cast<size_t>(i) * sz;
                            cuDoubleComplex yi = make_cuDoubleComplex(y_c[i].real(), y_c[i].imag());
                            KORRINGA_CUBLAS_CHECK(cublasZaxpy(
                                cublas, N, &yi,
                                reinterpret_cast<const cuDoubleComplex*>(d_Vi + c), qb,
                                reinterpret_cast<cuDoubleComplex*>(d_F + c), qb));
                        }
                    }

                    rel_eff = eval_cbs_outer_rel();
                    if (std::isfinite(rel_eff) && rel_eff < best_rel) {
                        best_rel = rel_eff;
                        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_best_F.ptr, d_F, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
                    }
                    if (!std::isfinite(rel_eff)) break;
                }
            }
        }

        if (std::isfinite(best_rel) && best_rel < rel_eff) {
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_F, d_best_F.ptr, sz * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
        }

        k_cbs_add_C0_f64<<<grid, kBlock1D, 0, stream>>>(sz, d_F, d_C_eff0, d_tmp1);
        KORRINGA_CUDA_CHECK_LAST();
        if (target.is_reciprocity) {
            prop_apply_device<double, DevC64>(target, d_tmp1, d_tmp2, qb, false, stream);
            k_add_vec<DevC64><<<grid, kBlock1D, 0, stream>>>(sz, d_B_row, d_tmp2, d_tmp1);
            KORRINGA_CUDA_CHECK_LAST();
        }
        eval_outer_residual_gpu_f64(target, d_t64, N, qb, d_B_row, d_tmp1, d_r, d_tmp2, d_w,
                                    false, nullptr, nullptr, stream);
        for (int c = 0; c < qb; ++c) {
            double bn_c = 0.0, rn_c = 0.0;
            KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                cublas, N, reinterpret_cast<const cuDoubleComplex*>(d_B_row + c), qb, &bn_c));
            KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                cublas, N, reinterpret_cast<const cuDoubleComplex*>(d_r + c), qb, &rn_c));
            double wc = (col_weights != nullptr && col0 + c < static_cast<int>(col_weights->size()))
                            ? (*col_weights)[col0 + c]
                            : 1.0;
            sum_b2 += (wc * bn_c) * (wc * bn_c);
            sum_r2 += (wc * rn_c) * (wc * rn_c);
        }
        max_iters_used = std::max(max_iters_used, iters);

        if (qb == q_total) {
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(out.C_total.data(), d_tmp1, sz * sizeof(DevC64), cudaMemcpyDeviceToHost, stream));
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            h_X_blk.resize(sz);
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_X_blk.data(), d_tmp1, sz * sizeof(DevC64), cudaMemcpyDeviceToHost, stream));
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int r = 0; r < N; ++r) {
                std::copy_n(h_X_blk.data() + static_cast<size_t>(r) * qb, qb,
                            out.C_total.data() + static_cast<size_t>(r) * q_total + col0);
            }
        }
    }

    double rel_res = (sum_b2 > 0.0) ? std::sqrt(sum_r2 / sum_b2) : 0.0;
    populate_certificate_and_timings(cluster, atom_lmax_in, target, tmat, energy_idx, rel_res, est_rho,
                                     "CBS", max_iters_used, 0, 0.0, elapsed_ms(t0), out);
    return out;
}

inline void validate_gpu_solver_output_finite(const SolverOutput& out) {
    for (const c64& v : out.C_total) {
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
            throw std::runtime_error("Non-finite C_total entry produced by GPU solver");
        }
    }
    for (const c64& v : out.C_direct) {
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
            throw std::runtime_error("Non-finite C_direct entry produced by GPU solver");
        }
    }
}

bool solve_reflection_sectors_gpu_impl(const ClusterSpec& cluster,
                                       const RTRPlan* rtr_plan,
                                       const FmmPlan* fmm_plan,
                                       const TMatrixTable& tmat,
                                       int energy_idx,
                                       const c64* B,
                                       int q_rhs,
                                       const SolverConfig& cfg,
                                       bool adjoint_transpose,
                                       SolverOutput& out,
                                       std::string* fallback_reason_out) {
    auto fail_sym = [&](const char* reason) -> bool {
        if (fallback_reason_out) *fallback_reason_out = reason;
        return false;
    };

    if (!is_available_impl() || cfg.device == DeviceMode::CPU) {
        return fail_sym("cuda_unavailable");
    }
    if (fmm_plan != nullptr || rtr_plan == nullptr) {
        return fail_sym("no_2d_reflection_symmetry");
    }
    if (rtr_plan->gax_f32_overflow) {
        return fail_sym("fp32_hankel_overflow_promoted_fp64");
    }
    if (cfg.method == SolverMethod::DenseLU_FP16 && cfg.precision == PrecisionMode::FP16_FP64) {
        return fail_sym("explicit_fp16_lu_requested");
    }
    const int n_atoms = cluster.n_atoms();
    const int N = rtr_plan->n_dim;
    if (n_atoms <= 0 || N <= 0 || q_rhs <= 0 || B == nullptr) {
        return fail_sym("no_2d_reflection_symmetry");
    }
    if (rtr_plan->n_atoms != n_atoms ||
        static_cast<int>(rtr_plan->atom_lmax.size()) != n_atoms ||
        static_cast<int>(rtr_plan->atom_offset.size()) != n_atoms + 1 ||
        rtr_plan->atom_offset[n_atoms] != N) {
        return fail_sym("no_2d_reflection_symmetry");
    }

    const auto sym_mode = static_cast<TMatrixSymmetry>(tmat.tmatrix_symmetry);
    if ((sym_mode != TMatrixSymmetry::Auto && sym_mode != TMatrixSymmetry::ReciprocalOrbital) ||
        !tmatrix_is_reciprocal(tmat, energy_idx, cfg.thermal_tmatrix)) {
        return fail_sym("no_2d_reflection_symmetry");
    }

    validate_tmatrix_norm_mode(tmat.norm_mode);
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("solve_reflection_sectors_gpu: energy_idx out of range");
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<DevC64> t_diag(N, DevC64(0.0, 0.0));
    for (int a = 0; a < n_atoms; ++a) {
        int l_lim = std::min(rtr_plan->atom_lmax[a], tmat.l_max);
        int base = rtr_plan->atom_offset[a];
        for (int l = 0; l <= l_lim; ++l) {
            c64 tl = tmat.t_for_atom(energy_idx, a, l, cfg.thermal_tmatrix);
            if (!std::isfinite(tl.real()) || !std::isfinite(tl.imag())) {
                throw std::invalid_argument(
                    "solve_reflection_sectors_gpu: non-finite T-matrix entry at energy_idx=" +
                    std::to_string(energy_idx) + ", atom=" + std::to_string(a) +
                    ", l=" + std::to_string(l));
            }
            DevC64 dtl = to_dev64(tl);
            for (int m = -l; m <= l; ++m) {
                t_diag[base + lm_to_L(l, m)] = dtl;
            }
        }
    }

    const size_t sz = static_cast<size_t>(N) * q_rhs;
    double max_global_scale = 0.0;
    for (size_t i = 0; i < sz; ++i) {
        double re = B[i].real();
        double im = B[i].imag();
        if (!std::isfinite(re) || !std::isfinite(im)) {
            throw std::invalid_argument("solve_reflection_sectors_gpu: non-finite RHS entry");
        }
        max_global_scale = std::max(max_global_scale, std::max(std::abs(re), std::abs(im)));
    }

    // 1. Verify exact x->-x and y->-y mirror symmetry across positions, atom_lmax, and t_diag
    constexpr double kPosTol = 1e-8;
    constexpr double kTMatTol = 1e-10;
    std::vector<int> z_order(n_atoms);
    std::iota(z_order.begin(), z_order.end(), 0);
    std::sort(z_order.begin(), z_order.end(), [&](int a, int b) {
        if (cluster.atoms[a].z != cluster.atoms[b].z) return cluster.atoms[a].z < cluster.atoms[b].z;
        if (cluster.atoms[a].x != cluster.atoms[b].x) return cluster.atoms[a].x < cluster.atoms[b].x;
        return cluster.atoms[a].y < cluster.atoms[b].y;
    });

    constexpr int flips[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    std::vector<int> site_maps[4];
    for (int g = 0; g < 4; ++g) site_maps[g].resize(n_atoms, -1);
    for (int a = 0; a < n_atoms; ++a) site_maps[0][a] = a;

    for (int g = 1; g < 4; ++g) {
        const double sx = flips[g][0] ? -1.0 : 1.0;
        const double sy = flips[g][1] ? -1.0 : 1.0;
        std::vector<uint8_t> seen(n_atoms, 0);
        for (int a = 0; a < n_atoms; ++a) {
            double tx = sx * cluster.atoms[a].x;
            double ty = sy * cluster.atoms[a].y;
            double tz = cluster.atoms[a].z;
            auto it = std::lower_bound(
                z_order.begin(), z_order.end(), tz - kPosTol,
                [&](int idx, double val) { return cluster.atoms[idx].z < val; });
            int matched = -1;
            double best_d2 = kPosTol * kPosTol * 3.0 + 1.0;
            for (; it != z_order.end(); ++it) {
                int b = *it;
                if (cluster.atoms[b].z > tz + kPosTol) break;
                double dx = std::abs(cluster.atoms[b].x - tx);
                double dy = std::abs(cluster.atoms[b].y - ty);
                double dz = std::abs(cluster.atoms[b].z - tz);
                if (dx <= kPosTol && dy <= kPosTol && dz <= kPosTol) {
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        matched = b;
                    }
                }
            }
            if (matched < 0 || seen[matched]) {
                return fail_sym("no_2d_reflection_symmetry");
            }
            if (rtr_plan->atom_lmax[matched] != rtr_plan->atom_lmax[a]) {
                return fail_sym("no_2d_reflection_symmetry");
            }
            int la = rtr_plan->atom_lmax[a];
            for (int l = 0; l <= la; ++l) {
                DevC64 ta = t_diag[rtr_plan->atom_offset[a] + lm_to_L(l, 0)];
                DevC64 tb = t_diag[rtr_plan->atom_offset[matched] + lm_to_L(l, 0)];
                if (cabs_dev(tb - ta) > kTMatTol) {
                    return fail_sym("no_2d_reflection_symmetry");
                }
            }
            seen[matched] = 1;
            site_maps[g][a] = matched;
        }
        for (int a = 0; a < n_atoms; ++a) {
            if (site_maps[g][site_maps[g][a]] != a) {
                return fail_sym("no_2d_reflection_symmetry");
            }
        }
    }

    // 2. Build Condon-Shortley Y_lm DOF images & signs under (flip_x, flip_y)
    std::vector<int> images[4];
    std::vector<double> signs[4];
    for (int g = 0; g < 4; ++g) {
        images[g].resize(N);
        signs[g].resize(N);
        const bool rev_m = (flips[g][0] != flips[g][1]);
        const bool fy = (flips[g][1] != 0);
        for (int a = 0; a < n_atoms; ++a) {
            int b = site_maps[g][a];
            int la = rtr_plan->atom_lmax[a];
            int off_a = rtr_plan->atom_offset[a];
            int off_b = rtr_plan->atom_offset[b];
            for (int l = 0; l <= la; ++l) {
                for (int m = -l; m <= l; ++m) {
                    int i = off_a + lm_to_L(l, m);
                    int m_img = rev_m ? -m : m;
                    images[g][i] = off_b + lm_to_L(l, m_img);
                    signs[g][i] = (fy && (std::abs(m) & 1)) ? -1.0 : 1.0;
                }
            }
        }
    }

    // 3. Identify orbit representative rows (`roots`) and orbit sizes
    std::vector<int> roots;
    std::vector<int> root_atom_of;
    std::vector<int> orbit_sizes;
    roots.reserve(N / 2 + 16);
    root_atom_of.reserve(N / 2 + 16);
    orbit_sizes.reserve(N / 2 + 16);

    std::vector<int> dof_to_atom(N, 0);
    for (int a = 0; a < n_atoms; ++a) {
        std::fill(dof_to_atom.begin() + rtr_plan->atom_offset[a],
                  dof_to_atom.begin() + rtr_plan->atom_offset[a + 1], a);
    }

    for (int i = 0; i < N; ++i) {
        int m0 = std::min({images[0][i], images[1][i], images[2][i], images[3][i]});
        if (m0 == i) {
            roots.push_back(i);
            root_atom_of.push_back(dof_to_atom[i]);
            int vals[4] = {images[0][i], images[1][i], images[2][i], images[3][i]};
            std::sort(vals, vals + 4);
            int uniq = 1;
            for (int k = 1; k < 4; ++k) {
                if (vals[k] != vals[k - 1]) ++uniq;
            }
            orbit_sizes.push_back(uniq);
        }
    }
    const int n_roots = static_cast<int>(roots.size());
    if (n_roots == 0) {
        return fail_sym("no_2d_reflection_symmetry");
    }

    // 4. Precompute the 4 parity sectors ((1,1), (1,-1), (-1,1), (-1,-1)) metadata
    constexpr int sector_chars[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    struct SectorData {
        bool active = false;
        int count = 0;
        int q_act = 0;
        std::vector<int> active_r;
        std::vector<int> act_cols;
        std::vector<double> col_scales;
        std::vector<int> right_img;
        std::vector<double> right_w;
        std::vector<double> left_scale;
        std::vector<c64> rhs_col_f64;
    };
    SectorData sectors[4];

    size_t max_count = 0, sum_count2 = 0, max_q_act = 0;
    for (int s = 0; s < 4; ++s) {
        SectorData& sec = sectors[s];
        const double sx = static_cast<double>(sector_chars[s][0]);
        const double sy = static_cast<double>(sector_chars[s][1]);
        const double chi[4] = {1.0, sx, sy, sx * sy};

        std::vector<double> signed_s(static_cast<size_t>(n_roots) * 4);
        sec.active_r.reserve(n_roots);
        for (int r_idx = 0; r_idx < n_roots; ++r_idx) {
            int r = roots[r_idx];
            bool ok_active = true;
            for (int g = 0; g < 4; ++g) {
                double sv = signs[g][r] * chi[g];
                signed_s[static_cast<size_t>(r_idx) * 4 + g] = sv;
                if (images[g][r] == r && sv < 0.0) {
                    ok_active = false;
                }
            }
            if (ok_active) sec.active_r.push_back(r_idx);
        }
        sec.count = static_cast<int>(sec.active_r.size());
        if (sec.count == 0) continue;

        std::vector<c64> rhs_full(static_cast<size_t>(sec.count) * q_rhs, c64(0.0, 0.0));
        sec.col_scales.assign(q_rhs, 0.0);
        for (int j = 0; j < sec.count; ++j) {
            int r_idx = sec.active_r[j];
            int r = roots[r_idx];
            double w_base = std::sqrt(static_cast<double>(orbit_sizes[r_idx])) * 0.25;
            for (int g = 0; g < 4; ++g) {
                double wg = w_base * signed_s[static_cast<size_t>(r_idx) * 4 + g];
                const c64* b_row = B + static_cast<size_t>(images[g][r]) * q_rhs;
                c64* r_dst = rhs_full.data() + static_cast<size_t>(j) * q_rhs;
                for (int c = 0; c < q_rhs; ++c) {
                    r_dst[c] += wg * b_row[c];
                }
            }
        }
        for (int j = 0; j < sec.count; ++j) {
            const c64* r_row = rhs_full.data() + static_cast<size_t>(j) * q_rhs;
            for (int c = 0; c < q_rhs; ++c) {
                sec.col_scales[c] = std::max(sec.col_scales[c],
                                             std::max(std::abs(r_row[c].real()), std::abs(r_row[c].imag())));
            }
        }
        for (int c = 0; c < q_rhs; ++c) {
            if (sec.col_scales[c] > 0.0) sec.act_cols.push_back(c);
        }
        if (sec.act_cols.empty()) continue;

        sec.active = true;
        sec.q_act = static_cast<int>(sec.act_cols.size());
        sec.right_img.resize(static_cast<size_t>(sec.count) * 4);
        sec.right_w.resize(static_cast<size_t>(sec.count) * 4);
        sec.left_scale.resize(sec.count);
        for (int j = 0; j < sec.count; ++j) {
            int r_idx = sec.active_r[j];
            int r = roots[r_idx];
            double sc = std::sqrt(static_cast<double>(orbit_sizes[r_idx]));
            sec.left_scale[j] = sc;
            for (int g = 0; g < 4; ++g) {
                sec.right_img[static_cast<size_t>(j) * 4 + g] = images[g][r];
                sec.right_w[static_cast<size_t>(j) * 4 + g] =
                    signed_s[static_cast<size_t>(r_idx) * 4 + g] * sc * 0.25;
            }
        }
        sec.rhs_col_f64.resize(static_cast<size_t>(sec.count) * sec.q_act);
        for (int ca = 0; ca < sec.q_act; ++ca) {
            int c = sec.act_cols[ca];
            double sc = sec.col_scales[c];
            c64* dst = sec.rhs_col_f64.data() + static_cast<size_t>(ca) * sec.count;
            for (int j = 0; j < sec.count; ++j) {
                c64 v = rhs_full[static_cast<size_t>(j) * q_rhs + c];
                dst[j] = c64(v.real() / sc, v.imag() / sc);
            }
        }

        max_count = std::max(max_count, static_cast<size_t>(sec.count));
        sum_count2 += static_cast<size_t>(sec.count) * sec.count;
        max_q_act = std::max(max_q_act, static_cast<size_t>(sec.q_act));
    }

    // 5. Check live B_vram budget before GPU allocations
    const int strip_rows = std::min(
        n_roots,
        std::max(1, static_cast<int>((16ULL << 20) / (static_cast<size_t>(N) * sizeof(DevC64)))));
    const size_t strip_bytes = static_cast<size_t>(strip_rows) * N * sizeof(DevC64);
    const bool use_f32_lu = (cfg.precision == PrecisionMode::FP32 ||
                             cfg.precision == PrecisionMode::MixedFP32_FP64 ||
                             cfg.precision == PrecisionMode::FP16_FP64);
    const size_t one_sector_bytes =
        strip_bytes +
        max_count * max_count * (use_f32_lu ? 24ULL : 16ULL) +
        max_count * max_q_act * 64ULL +
        32ULL * 1024 * 1024;
    const size_t all_sectors_bytes =
        strip_bytes +
        sum_count2 * 16ULL +
        max_count * max_count * (use_f32_lu ? 8ULL : 0ULL) +
        max_count * max_q_act * 64ULL +
        32ULL * 1024 * 1024;

    size_t free_b = 0, total_b = 0;
    const bool mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
    const size_t b_vram = mem_ok ? vram_budget_bytes_from_free(free_b) : 0;
    if (mem_ok && b_vram == 0) {
        return fail_sym("gpu_vram_insufficient");
    }
    if (b_vram > 0 && one_sector_bytes > b_vram) {
        return fail_sym("gpu_vram_insufficient");
    }
    const bool batch_all_sectors = (b_vram == 0 || all_sectors_bytes <= b_vram);

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
        cublas = pool.get_cublas();
        cusolver = pool.get_cusolver();
    }

    std::vector<int> rev_counts;
    if (adjoint_transpose && rtr_plan->n_edges > 0) {
        rev_counts.assign(n_atoms, 0);
        if (static_cast<int>(rtr_plan->rev_col_ptr.size()) == n_atoms + 1) {
            for (int b = 0; b < n_atoms; ++b) {
                rev_counts[b] = rtr_plan->rev_col_ptr[b + 1] - rtr_plan->rev_col_ptr[b];
            }
        } else {
            for (int e = 0; e < rtr_plan->n_edges; ++e) {
                rev_counts[rtr_plan->col_idx[e]]++;
            }
        }
    }

    const RtrGpuContext* rctx = nullptr;
    int d_stride = 0, gax_stride = 0;
    size_t smem = 0;
    bool use_smem = false;
    if (rtr_plan->n_edges > 0) {
        RtrGpuContext& ctx = ensure_rtr_gpu(*rtr_plan);
        ctx.ensure_f64(*rtr_plan);
        if (adjoint_transpose) ctx.ensure_rev(*rtr_plan);
        rctx = &ctx;
        d_stride = math::wigner_d_total_size(rtr_plan->max_lmax);
        gax_stride = gax_size_per_r(rtr_plan->max_lmax);
        size_t cache_bytes = (2 * rtr_plan->max_lmax + 1 + gax_stride) * sizeof(DevC64) +
                             d_stride * sizeof(double);
        use_smem = (cache_bytes <= 44000);
        smem = use_smem ? cache_bytes : ((2 * rtr_plan->max_lmax + 1) * sizeof(DevC64));
    }

    DeviceBuf<DevC64> d_t64(N);
    d_t64.upload_async(t_diag.data(), N, stream);

    std::vector<c64> X_out(sz, c64(0.0, 0.0));
    int max_sector_iters = 1;
    std::string precision_label = "FP64";

    if (max_count > 0) {
        DeviceBuf<DevC64> d_rows_strip(static_cast<size_t>(strip_rows) * N);
        DeviceBuf<int> d_dof_to_strip(N);
        DeviceBuf<int> d_strip_roots(strip_rows);
        DeviceBuf<int> d_strip_atom, d_strip_krel, d_strip_ilocs, d_strip_srows;

        struct SectorGpuMeta {
            DeviceBuf<double> d_left_scale;
            DeviceBuf<int> d_right_img;
            DeviceBuf<double> d_right_w;
            DeviceBuf<DevC64> d_A_s;
        };
        SectorGpuMeta sec_gpu[4];

        auto upload_sector_meta = [&](int s) {
            const SectorData& sec = sectors[s];
            sec_gpu[s].d_left_scale.alloc(sec.count);
            sec_gpu[s].d_right_img.alloc(static_cast<size_t>(sec.count) * 4);
            sec_gpu[s].d_right_w.alloc(static_cast<size_t>(sec.count) * 4);
            sec_gpu[s].d_A_s.alloc(static_cast<size_t>(sec.count) * sec.count);
            sec_gpu[s].d_left_scale.upload_async(sec.left_scale.data(), sec.count, stream);
            sec_gpu[s].d_right_img.upload_async(sec.right_img.data(), sec.right_img.size(), stream);
            sec_gpu[s].d_right_w.upload_async(sec.right_w.data(), sec.right_w.size(), stream);
        };

        auto assemble_strips_for_pass = [&](int s_lo, int s_hi) {
            std::vector<int> h_dof_to_strip(N, -1);
            std::vector<int> h_strip_roots, h_strip_atom, h_strip_krel;
            std::vector<int> h_strip_ilocs, h_strip_srows;
            std::vector<uint8_t> atom_seen(n_atoms, 0);

            for (int r_start = 0; r_start < n_roots; r_start += strip_rows) {
                int r_end = std::min(r_start + strip_rows, n_roots);
                int cur_strip = r_end - r_start;

                KORRINGA_CUDA_CHECK(cudaMemsetAsync(
                    d_rows_strip.ptr, 0, static_cast<size_t>(cur_strip) * N * sizeof(DevC64), stream));

                std::fill(h_dof_to_strip.begin(), h_dof_to_strip.end(), -1);
                h_strip_roots.resize(cur_strip);
                for (int k = 0; k < cur_strip; ++k) {
                    int r_dof = roots[r_start + k];
                    h_dof_to_strip[r_dof] = k;
                    h_strip_roots[k] = r_dof;
                }
                d_dof_to_strip.upload_async(h_dof_to_strip.data(), N, stream);
                d_strip_roots.upload_async(h_strip_roots.data(), cur_strip, stream);
                k_set_strip_identity_f64<<<(cur_strip + 255) / 256, 256, 0, stream>>>(
                    cur_strip, N, d_strip_roots.ptr, d_rows_strip.ptr);
                KORRINGA_CUDA_CHECK_LAST();

                if (rctx != nullptr && rtr_plan->n_edges > 0) {
                    h_strip_atom.clear();
                    h_strip_krel.clear();
                    std::fill(atom_seen.begin(), atom_seen.end(), 0);
                    for (int k = 0; k < cur_strip; ++k) {
                        int a_root = root_atom_of[r_start + k];
                        if (atom_seen[a_root]) continue;
                        atom_seen[a_root] = 1;
                        int cnt = adjoint_transpose
                                      ? rev_counts[a_root]
                                      : (rtr_plan->row_ptr[a_root + 1] - rtr_plan->row_ptr[a_root]);
                        for (int kr = 0; kr < cnt; ++kr) {
                            h_strip_atom.push_back(a_root);
                            h_strip_krel.push_back(kr);
                        }
                    }
                    int n_se = static_cast<int>(h_strip_atom.size());
                    if (n_se > 0) {
                        if (d_strip_atom.count < static_cast<size_t>(n_se)) {
                            d_strip_atom.alloc(n_se);
                            d_strip_krel.alloc(n_se);
                        }
                        d_strip_atom.upload_async(h_strip_atom.data(), n_se, stream);
                        d_strip_krel.upload_async(h_strip_krel.data(), n_se, stream);
                        k_assemble_root_rows_gpu_f64<<<n_se, 256, smem, stream>>>(
                            n_se, N, rtr_plan->max_lmax, d_stride, gax_stride,
                            use_smem, adjoint_transpose,
                            d_strip_atom.ptr, d_strip_krel.ptr, d_dof_to_strip.ptr,
                            rctx->d_atom_off.ptr, rctx->d_atom_lmax.ptr,
                            rctx->d_row_ptr.ptr, rctx->d_col_idx.ptr,
                            rctx->d_rev_col_ptr.ptr, rctx->d_rev_target_a.ptr, rctx->d_rev_edge_idx.ptr,
                            rctx->d_r_idx.ptr, rctx->d_theta_idx.ptr,
                            rctx->d_phi_f64.ptr, rctx->d_phi_f32.ptr,
                            rctx->d_edge_l_eff.ptr, rctx->d_taper_weights.ptr,
                            rctx->d_tables_f64.ptr, rctx->d_gax_f64.ptr,
                            d_t64.ptr, d_rows_strip.ptr);
                        KORRINGA_CUDA_CHECK_LAST();
                    }
                }

                for (int s = s_lo; s < s_hi; ++s) {
                    const SectorData& sec = sectors[s];
                    if (!sec.active) continue;
                    h_strip_ilocs.clear();
                    h_strip_srows.clear();
                    for (int i_loc = 0; i_loc < sec.count; ++i_loc) {
                        int r_idx = sec.active_r[i_loc];
                        if (r_idx >= r_start && r_idx < r_end) {
                            h_strip_ilocs.push_back(i_loc);
                            h_strip_srows.push_back(r_idx - r_start);
                        }
                    }
                    int n_ss = static_cast<int>(h_strip_ilocs.size());
                    if (n_ss > 0) {
                        if (d_strip_ilocs.count < static_cast<size_t>(n_ss)) {
                            d_strip_ilocs.alloc(n_ss);
                            d_strip_srows.alloc(n_ss);
                        }
                        d_strip_ilocs.upload_async(h_strip_ilocs.data(), n_ss, stream);
                        d_strip_srows.upload_async(h_strip_srows.data(), n_ss, stream);
                        size_t tot_p = static_cast<size_t>(n_ss) * sec.count;
                        int gp = static_cast<int>((tot_p + kBlock1D - 1) / kBlock1D);
                        k_project_strip_to_sector_f64<<<gp, kBlock1D, 0, stream>>>(
                            n_ss, sec.count, N,
                            d_strip_ilocs.ptr, d_strip_srows.ptr,
                            sec_gpu[s].d_left_scale.ptr,
                            sec_gpu[s].d_right_img.ptr, sec_gpu[s].d_right_w.ptr,
                            d_rows_strip.ptr, sec_gpu[s].d_A_s.ptr);
                        KORRINGA_CUDA_CHECK_LAST();
                    }
                }
                KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        };

        auto factor_and_solve_sector = [&](int s, std::string& fail_msg) -> bool {
            const SectorData& sec = sectors[s];
            const int cnt = sec.count;
            const int qa = sec.q_act;
            const size_t n2 = static_cast<size_t>(cnt) * cnt;
            const size_t nrhs = static_cast<size_t>(cnt) * qa;

            DeviceBuf<DevC64> d_rhs64(nrhs), d_sol64(nrhs);
            DeviceBuf<int> d_ipiv(cnt), d_info(1);
            d_rhs64.upload_async(reinterpret_cast<const DevC64*>(sec.rhs_col_f64.data()), nrhs, stream);

            bool solved_f32 = false;
            if (use_f32_lu && cnt > 32) {
                DeviceBuf<DevC32> d_A32(n2), d_x32(nrhs);
                int g_n2 = static_cast<int>((n2 + kBlock1D - 1) / kBlock1D);
                int g_rhs = static_cast<int>((nrhs + kBlock1D - 1) / kBlock1D);
                k_row_f64_to_row_f32<<<g_n2, kBlock1D, 0, stream>>>(n2, sec_gpu[s].d_A_s.ptr, d_A32.ptr);
                KORRINGA_CUDA_CHECK_LAST();

                int lwork32 = 0;
                KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf_bufferSize(
                    cusolver, cnt, cnt, reinterpret_cast<cuComplex*>(d_A32.ptr), cnt, &lwork32));
                DeviceBuf<DevC32> d_work32(std::max(1, lwork32));
                KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf(
                    cusolver, cnt, cnt, reinterpret_cast<cuComplex*>(d_A32.ptr), cnt,
                    reinterpret_cast<cuComplex*>(d_work32.ptr), d_ipiv.ptr, d_info.ptr));
                int h_info = 0;
                d_info.download_async(&h_info, 1, stream);
                KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
                d_work32.free();

                if (h_info == 0) {
                    k_row_f64_to_row_f32<<<g_rhs, kBlock1D, 0, stream>>>(nrhs, d_rhs64.ptr, d_x32.ptr);
                    KORRINGA_CUDA_CHECK_LAST();
                    KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrs(
                        cusolver, CUBLAS_OP_N, cnt, qa,
                        reinterpret_cast<const cuComplex*>(d_A32.ptr), cnt,
                        d_ipiv.ptr, reinterpret_cast<cuComplex*>(d_x32.ptr), cnt, d_info.ptr));
                    d_info.download_async(&h_info, 1, stream);
                    KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));

                    if (h_info == 0) {
                        k_row_f32_to_row_f64<<<g_rhs, kBlock1D, 0, stream>>>(nrhs, d_x32.ptr, d_sol64.ptr);
                        KORRINGA_CUDA_CHECK_LAST();
                        solved_f32 = true;
                        precision_label = (cfg.precision == PrecisionMode::FP32) ? "FP32" : "FP32_IR";

                        if (cfg.precision != PrecisionMode::FP32 && cfg.max_refinement_steps > 0) {
                            DeviceBuf<DevC64> d_res64(nrhs);
                            const cuDoubleComplex one_z = make_cuDoubleComplex(1.0, 0.0);
                            const cuDoubleComplex neg_one_z = make_cuDoubleComplex(-1.0, 0.0);
                            double bn = 0.0;
                            KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                                cublas, static_cast<int>(nrhs),
                                reinterpret_cast<const cuDoubleComplex*>(d_rhs64.ptr), 1, &bn));

                            for (int it = 0; it < cfg.max_refinement_steps; ++it) {
                                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                                    d_res64.ptr, d_rhs64.ptr, nrhs * sizeof(DevC64),
                                    cudaMemcpyDeviceToDevice, stream));
                                KORRINGA_CUBLAS_CHECK(cublasZgemm(
                                    cublas, CUBLAS_OP_N, CUBLAS_OP_N, cnt, qa, cnt,
                                    &neg_one_z,
                                    reinterpret_cast<const cuDoubleComplex*>(sec_gpu[s].d_A_s.ptr), cnt,
                                    reinterpret_cast<const cuDoubleComplex*>(d_sol64.ptr), cnt,
                                    &one_z,
                                    reinterpret_cast<cuDoubleComplex*>(d_res64.ptr), cnt));
                                double rn = 0.0;
                                KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                                    cublas, static_cast<int>(nrhs),
                                    reinterpret_cast<const cuDoubleComplex*>(d_res64.ptr), 1, &rn));
                                double rel_s = (bn > 0.0) ? (rn / bn) : 0.0;
                                if (rel_s <= cfg.refinement_tol || rn == 0.0 || !std::isfinite(rn)) break;

                                k_scale_c64_to_c32<<<g_rhs, kBlock1D, 0, stream>>>(
                                    nrhs, d_res64.ptr, 1.0 / rn, d_x32.ptr);
                                KORRINGA_CUDA_CHECK_LAST();
                                KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrs(
                                    cusolver, CUBLAS_OP_N, cnt, qa,
                                    reinterpret_cast<const cuComplex*>(d_A32.ptr), cnt,
                                    d_ipiv.ptr, reinterpret_cast<cuComplex*>(d_x32.ptr), cnt, d_info.ptr));
                                d_info.download_async(&h_info, 1, stream);
                                KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
                                if (h_info != 0) break;

                                k_accum_scaled_c32_to_c64<<<g_rhs, kBlock1D, 0, stream>>>(
                                    nrhs, d_x32.ptr, rn, d_sol64.ptr);
                                KORRINGA_CUDA_CHECK_LAST();
                                max_sector_iters = std::max(max_sector_iters, 1 + it + 1);
                            }

                            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                                d_res64.ptr, d_rhs64.ptr, nrhs * sizeof(DevC64),
                                cudaMemcpyDeviceToDevice, stream));
                            KORRINGA_CUBLAS_CHECK(cublasZgemm(
                                cublas, CUBLAS_OP_N, CUBLAS_OP_N, cnt, qa, cnt,
                                &neg_one_z,
                                reinterpret_cast<const cuDoubleComplex*>(sec_gpu[s].d_A_s.ptr), cnt,
                                reinterpret_cast<const cuDoubleComplex*>(d_sol64.ptr), cnt,
                                &one_z,
                                reinterpret_cast<cuDoubleComplex*>(d_res64.ptr), cnt));
                            double rn_fin = 0.0;
                            KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                                cublas, static_cast<int>(nrhs),
                                reinterpret_cast<const cuDoubleComplex*>(d_res64.ptr), 1, &rn_fin));
                            double rel_fin = (bn > 0.0) ? (rn_fin / bn) : 0.0;
                            if (!std::isfinite(rel_fin) || rel_fin > 1e-9) {
                                solved_f32 = false;
                            }
                        }
                    }
                }
            }

            if (!solved_f32) {
                int lwork64 = 0;
                KORRINGA_CUSOLVER_CHECK(cusolverDnZgetrf_bufferSize(
                    cusolver, cnt, cnt, reinterpret_cast<cuDoubleComplex*>(sec_gpu[s].d_A_s.ptr),
                    cnt, &lwork64));
                DeviceBuf<DevC64> d_work64(std::max(1, lwork64));
                KORRINGA_CUSOLVER_CHECK(cusolverDnZgetrf(
                    cusolver, cnt, cnt, reinterpret_cast<cuDoubleComplex*>(sec_gpu[s].d_A_s.ptr),
                    cnt, reinterpret_cast<cuDoubleComplex*>(d_work64.ptr), d_ipiv.ptr, d_info.ptr));
                int h_info = 0;
                d_info.download_async(&h_info, 1, stream);
                KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
                d_work64.free();
                if (h_info != 0) {
                    fail_msg = "reflection_sector_singular";
                    return false;
                }

                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                    d_sol64.ptr, d_rhs64.ptr, nrhs * sizeof(DevC64),
                    cudaMemcpyDeviceToDevice, stream));
                KORRINGA_CUSOLVER_CHECK(cusolverDnZgetrs(
                    cusolver, CUBLAS_OP_N, cnt, qa,
                    reinterpret_cast<const cuDoubleComplex*>(sec_gpu[s].d_A_s.ptr), cnt,
                    d_ipiv.ptr, reinterpret_cast<cuDoubleComplex*>(d_sol64.ptr), cnt, d_info.ptr));
                d_info.download_async(&h_info, 1, stream);
                KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (h_info != 0) {
                    fail_msg = "reflection_sector_solve_failed";
                    return false;
                }
                precision_label = "FP64";
            }

            std::vector<c64> sol_col_f64(nrhs);
            d_sol64.download_async(reinterpret_cast<DevC64*>(sol_col_f64.data()), nrhs, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));

            sec_gpu[s].d_A_s.free();
            sec_gpu[s].d_left_scale.free();
            sec_gpu[s].d_right_img.free();
            sec_gpu[s].d_right_w.free();

            // Accumulate X += Q_s * (sol_col_f64 * col_scales)
            for (int ca = 0; ca < qa; ++ca) {
                int c = sec.act_cols[ca];
                double csc = sec.col_scales[c];
                const c64* scol = sol_col_f64.data() + static_cast<size_t>(ca) * cnt;
                for (int j = 0; j < cnt; ++j) {
                    c64 xv = scol[j] * csc;
                    const int* ri = sec.right_img.data() + static_cast<size_t>(j) * 4;
                    const double* rw = sec.right_w.data() + static_cast<size_t>(j) * 4;
                    for (int g = 0; g < 4; ++g) {
                        X_out[static_cast<size_t>(ri[g]) * q_rhs + c] += rw[g] * xv;
                    }
                }
            }
            return true;
        };

        std::string fail_msg;
        if (batch_all_sectors) {
            for (int s = 0; s < 4; ++s) {
                if (sectors[s].active) upload_sector_meta(s);
            }
            assemble_strips_for_pass(0, 4);
            for (int s = 0; s < 4; ++s) {
                if (!sectors[s].active) continue;
                if (!factor_and_solve_sector(s, fail_msg)) {
                    return fail_sym(fail_msg.c_str());
                }
            }
        } else {
            for (int s = 0; s < 4; ++s) {
                if (!sectors[s].active) continue;
                upload_sector_meta(s);
                assemble_strips_for_pass(s, s + 1);
                if (!factor_and_solve_sector(s, fail_msg)) {
                    return fail_sym(fail_msg.c_str());
                }
            }
        }
    }

    // 6. Verify true unreduced FP64 residual ||B - A X||_F / ||B||_F on GPU (subnormal-safe)
    double rel_res = 0.0;
    if (max_global_scale > 0.0) {
        int exp_g = 0;
        (void)std::frexp(max_global_scale, &exp_g);
        int qb_cap = compute_lu_rhs_panel_cap(N, q_rhs);
        size_t sz_max = static_cast<size_t>(N) * qb_cap;
        DeviceBuf<DevC64> d_B_sc(sz_max), d_X_sc(sz_max), d_R_sc(sz_max), d_tmp1(sz_max), d_tmp2(sz_max);
        std::vector<c64> h_B_blk(sz_max), h_X_blk(sz_max);
        GpuPropTarget target{*rtr_plan, nullptr, &cluster, adjoint_transpose};

        double sum_b2 = 0.0, sum_r2 = 0.0;
        for (int col0 = 0; col0 < q_rhs; col0 += qb_cap) {
            int qb = std::min(qb_cap, q_rhs - col0);
            size_t sz_b = static_cast<size_t>(N) * qb;
            for (int r = 0; r < N; ++r) {
                const c64* br = B + static_cast<size_t>(r) * q_rhs + col0;
                const c64* xr = X_out.data() + static_cast<size_t>(r) * q_rhs + col0;
                for (int c = 0; c < qb; ++c) {
                    size_t id = static_cast<size_t>(r) * qb + c;
                    h_B_blk[id] = c64(std::ldexp(br[c].real(), -exp_g),
                                      std::ldexp(br[c].imag(), -exp_g));
                    h_X_blk[id] = c64(std::ldexp(xr[c].real(), -exp_g),
                                      std::ldexp(xr[c].imag(), -exp_g));
                }
            }
            d_B_sc.upload_async(reinterpret_cast<const DevC64*>(h_B_blk.data()), sz_b, stream);
            d_X_sc.upload_async(reinterpret_cast<const DevC64*>(h_X_blk.data()), sz_b, stream);
            eval_outer_residual_gpu_f64(target, d_t64.ptr, N, qb, d_B_sc.ptr, d_X_sc.ptr,
                                        d_R_sc.ptr, d_tmp1.ptr, d_tmp2.ptr, false, nullptr, nullptr, stream);
            double b_nrm = 0.0, r_nrm = 0.0;
            KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                cublas, static_cast<int>(sz_b), reinterpret_cast<const cuDoubleComplex*>(d_B_sc.ptr), 1, &b_nrm));
            KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                cublas, static_cast<int>(sz_b), reinterpret_cast<const cuDoubleComplex*>(d_R_sc.ptr), 1, &r_nrm));
            sum_b2 += b_nrm * b_nrm;
            sum_r2 += r_nrm * r_nrm;
        }
        rel_res = (sum_b2 > 0.0) ? std::sqrt(sum_r2 / sum_b2) : 0.0;
    }
    if (!std::isfinite(rel_res) || rel_res > std::max(1e-7, cfg.tol * 10.0)) {
        return fail_sym("reflection_residual_fallback");
    }

    out = SolverOutput{};
    out.n_atoms = n_atoms;
    out.n_dim = N;
    out.q_rhs = q_rhs;
    out.formulation_used = adjoint_transpose ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B, B + sz);
    out.C_total = std::move(X_out);

    GpuPropTarget target{*rtr_plan, nullptr, &cluster, adjoint_transpose};
    populate_certificate_and_timings(
        cluster, rtr_plan->atom_lmax, target, tmat, energy_idx, rel_res, 0.0,
        "Reflection2D", max_sector_iters, 0, 0.0, elapsed_ms(t0), out);
    out.timings.device_used = "GPU";
    out.timings.precision_used = precision_label;
    validate_gpu_solver_output_finite(out);
    if (fallback_reason_out) fallback_reason_out->clear();
    return true;
}

// ============================================================================
// GPU P_tilde-Native Complex-Symmetric Block PCOCR (pair2/pair4, O(1) VRAM)
//   - Outer recurrence & exact symmetry check in FP64 (zero restarts)
//   - Heavy G^0 * u matvec evaluated on GPU via prop_apply_device (FP64 or FP32)
//   - Ref: Sogabe & Zhang, J. Comput. Appl. Math. 199, 297 (2007)
// ============================================================================
namespace {
bool solve_small_c64_lu_pcocr(int b, int m, const c64* A_in, const c64* B_in, c64* X_out) {
    std::vector<c64> A(A_in, A_in + static_cast<size_t>(b) * b);
    std::vector<c64> B(B_in, B_in + static_cast<size_t>(b) * m);
    for (int k = 0; k < b; ++k) {
        int piv = k;
        double mx = std::abs(A[static_cast<size_t>(k) * b + k]);
        for (int i = k + 1; i < b; ++i) {
            double v = std::abs(A[static_cast<size_t>(i) * b + k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (mx < 1e-30 || !std::isfinite(mx)) return false;
        if (piv != k) {
            for (int j = k; j < b; ++j) std::swap(A[static_cast<size_t>(k) * b + j], A[static_cast<size_t>(piv) * b + j]);
            for (int c = 0; c < m; ++c) std::swap(B[static_cast<size_t>(k) * m + c], B[static_cast<size_t>(piv) * m + c]);
        }
        c64 inv_d = c64(1.0, 0.0) / A[static_cast<size_t>(k) * b + k];
        for (int i = k + 1; i < b; ++i) {
            c64 f = A[static_cast<size_t>(i) * b + k] * inv_d;
            A[static_cast<size_t>(i) * b + k] = c64(0.0, 0.0);
            for (int j = k + 1; j < b; ++j) A[static_cast<size_t>(i) * b + j] -= f * A[static_cast<size_t>(k) * b + j];
            for (int c = 0; c < m; ++c) B[static_cast<size_t>(i) * m + c] -= f * B[static_cast<size_t>(k) * m + c];
        }
    }
    std::fill_n(X_out, static_cast<size_t>(b) * m, c64(0.0, 0.0));
    for (int i = b - 1; i >= 0; --i) {
        c64 inv_d = c64(1.0, 0.0) / A[static_cast<size_t>(i) * b + i];
        for (int c = 0; c < m; ++c) {
            c64 s = B[static_cast<size_t>(i) * m + c];
            for (int j = i + 1; j < b; ++j) s -= A[static_cast<size_t>(i) * b + j] * X_out[static_cast<size_t>(j) * m + c];
            X_out[static_cast<size_t>(i) * m + c] = s * inv_d;
        }
    }
    return true;
}

bool solve_block_pcocr_gpu(const ClusterSpec& cluster,
                           const std::vector<int>& atom_lmax_in,
                           const GpuPropTarget& target,
                           const TMatrixTable& tmat,
                           int energy_idx,
                           const std::vector<DevC64>& t_diag_dev,
                           const c64* B_row_full,
                           int q_total,
                           const SolverConfig& cfg,
                           double est_rho,
                           SolverOutput& out) {
    // Only valid for reciprocal orbital T-matrices (non-magnetic, m-independent)
    (void)energy_idx;
    const auto sym_mode = static_cast<TMatrixSymmetry>(tmat.tmatrix_symmetry);
    if (sym_mode == TMatrixSymmetry::None ||
        sym_mode == TMatrixSymmetry::ReciprocalKramers) {
        out.timings.fallback_reason = "gpu_pcocr_nonreciprocal_tmat";
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();
    const int n_atoms = cluster.n_atoms();
    const int N = target.near_plan.n_dim;
    const size_t sz = static_cast<size_t>(N) * q_total;

    std::vector<int> atom_off(n_atoms + 1, 0);
    std::vector<int> perm(N);
    std::vector<double> sgn(N, 1.0);
    std::vector<c64> t_diag(N), sqrt_t(N, c64(0.0, 0.0));
    int off = 0;
    for (int a = 0; a < n_atoms; ++a) {
        atom_off[a] = off;
        int lmax_a = atom_lmax_in[a];
        for (int l = 0; l <= lmax_a; ++l) {
            for (int m = -l; m <= l; ++m) {
                int r = off + l * (l + 1) + m;
                int pr = off + l * (l + 1) - m;
                perm[r] = pr;
                sgn[r] = (std::abs(m) & 1) ? -1.0 : 1.0;
                t_diag[r] = c64(t_diag_dev[r].re, t_diag_dev[r].im);
                sqrt_t[r] = std::sqrt(t_diag[r]);
            }
        }
        off += (lmax_a + 1) * (lmax_a + 1);
    }
    atom_off[n_atoms] = off;
    // Division-free scattered-wave formulation: S0 = P_tilde - L P_tilde G L (L = T^{1/2}); every
    // row participates, so Ramsauer-Townsend zeros need neither a cutoff nor T^{-1}.
    (void)cfg.ramsauer_t_cutoff;

    if (target.fmm_plan != nullptr && !target.fmm_plan->m2l_pairs.empty()) {
        (void)ensure_fmm_gpu(*target.fmm_plan, *target.cluster);
    }

    const bool force_f64 =
        target.near_plan.gax_f32_overflow ||
        (target.fmm_plan != nullptr &&
         (target.fmm_plan->m2l_f32_overflow ||
          (target.fmm_plan->near_plan != nullptr && target.fmm_plan->near_plan->gax_f32_overflow)));
    const bool use_inner_f64 = (cfg.precision == PrecisionMode::FP64) || force_f64;
    const double eff_tol = (!use_inner_f64 && cfg.precision == PrecisionMode::FP32)
                               ? std::max(cfg.tol, 1e-6)
                               : std::max(1e-13, cfg.tol);
    const int blk_sz = std::clamp(cfg.pcocr_block_size, 1, 4);
    const int max_it = std::max(20, cfg.max_iters);

    cudaStream_t stream = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
    }

    const size_t max_blk_sz = static_cast<size_t>(N) * blk_sz;
    ScopedArena arena(use_inner_f64
                          ? (2 * ScopedArena::align256(max_blk_sz * sizeof(DevC64)))
                          : (2 * ScopedArena::align256(max_blk_sz * sizeof(DevC32))));
    DevC64* d_in64 = use_inner_f64 ? arena.slice<DevC64>(max_blk_sz) : nullptr;
    DevC64* d_out64 = use_inner_f64 ? arena.slice<DevC64>(max_blk_sz) : nullptr;
    DevC32* d_in32 = !use_inner_f64 ? arena.slice<DevC32>(max_blk_sz) : nullptr;
    DevC32* d_out32 = !use_inner_f64 ? arena.slice<DevC32>(max_blk_sz) : nullptr;

    std::vector<DevC64> h_in64, h_out64;
    std::vector<DevC32> h_in32, h_out32;

    // Raw propagator application g = G u (row-major [N x b], b <= blk_sz) on the device.
    auto apply_g_gpu = [&](const c64* u_in, c64* g_out, int b, bool transpose) {
        size_t s = static_cast<size_t>(N) * b;
        if (use_inner_f64) {
            h_in64.resize(s);
            h_out64.resize(s);
            for (size_t i = 0; i < s; ++i) h_in64[i] = DevC64(u_in[i].real(), u_in[i].imag());
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_in64, h_in64.data(), s * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
            prop_apply_device<double, DevC64>(target, d_in64, d_out64, b, transpose, stream);
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_out64.data(), d_out64, s * sizeof(DevC64), cudaMemcpyDeviceToHost, stream));
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (size_t i = 0; i < s; ++i) g_out[i] = c64(h_out64[i].re, h_out64[i].im);
        } else {
            h_in32.resize(s);
            h_out32.resize(s);
            for (size_t i = 0; i < s; ++i) h_in32[i] = DevC32(static_cast<float>(u_in[i].real()), static_cast<float>(u_in[i].imag()));
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_in32, h_in32.data(), s * sizeof(DevC32), cudaMemcpyHostToDevice, stream));
            prop_apply_device<float, DevC32>(target, d_in32, d_out32, b, transpose, stream);
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(h_out32.data(), d_out32, s * sizeof(DevC32), cudaMemcpyDeviceToHost, stream));
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (size_t i = 0; i < s; ++i) g_out[i] = c64(static_cast<double>(h_out32[i].re), static_cast<double>(h_out32[i].im));
        }
    };

    // Applies G (or G^T) to a full [N x q_total] row-major array in column chunks of <= blk_sz.
    auto apply_g_all = [&](const c64* in_row, c64* out_row, bool transpose) {
        std::vector<c64> cin, cout_;
        for (int c0 = 0; c0 < q_total; c0 += blk_sz) {
            int b = std::min(blk_sz, q_total - c0);
            cin.resize(static_cast<size_t>(N) * b);
            cout_.resize(static_cast<size_t>(N) * b);
            for (int r = 0; r < N; ++r) {
                std::copy_n(in_row + static_cast<size_t>(r) * q_total + c0, b,
                            cin.data() + static_cast<size_t>(r) * b);
            }
            apply_g_gpu(cin.data(), cout_.data(), b, transpose);
            for (int r = 0; r < N; ++r) {
                std::copy_n(cout_.data() + static_cast<size_t>(r) * b, b,
                            out_row + static_cast<size_t>(r) * q_total + c0);
            }
        }
    };

    // Exact complex-symmetric operator S0 u = P_tilde (u - L G L u) = S0^T (t_l = 0 rows are P_tilde u)
    std::vector<c64> g_tmp, lu_tmp;
    auto apply_anat_gpu = [&](const c64* u_in, c64* y_out, int b) {
        size_t s = static_cast<size_t>(N) * b;
        g_tmp.resize(s);
        lu_tmp.resize(s);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < b; ++c) lu_tmp[static_cast<size_t>(r) * b + c] = sqrt_t[r] * u_in[static_cast<size_t>(r) * b + c];
        }
        apply_g_gpu(lu_tmp.data(), g_tmp.data(), b, false);
        for (int r = 0; r < N; ++r) {
            int pr = perm[r];
            double sr = sgn[r];
            c64* dst = y_out + static_cast<size_t>(r) * b;
            const c64* us = u_in + static_cast<size_t>(pr) * b;
            const c64* gs = g_tmp.data() + static_cast<size_t>(pr) * b;
            for (int c = 0; c < b; ++c) dst[c] = sr * (us[c] - sqrt_t[r] * gs[c]);
        }
    };

    // Jacobi symmetric preconditioner: atom-diagonal block of S0 is exactly P_tilde (= its own inverse).
    auto apply_precond = [&](const c64* r_in, c64* z_out, int b) {
        for (int r = 0; r < N; ++r) {
            int pr = perm[r];
            double sr = sgn[r];
            const c64* src = r_in + static_cast<size_t>(pr) * b;
            c64* dst = z_out + static_cast<size_t>(r) * b;
            for (int c = 0; c < b; ++c) dst[c] = sr * src[c];
        }
    };

    // Scattered-wave source:  Forward S0 Y = P_tilde L G B ,  Reciprocity S0 Y = L B
    std::vector<c64> B_nat(sz, c64(0.0, 0.0));
    if (!target.is_reciprocity) {
        std::vector<c64> GB(sz);
        apply_g_all(B_row_full, GB.data(), false);
        for (int r = 0; r < N; ++r) {
            int pr = perm[r];
            c64 fac = sqrt_t[r] * sgn[r];
            const c64* src = GB.data() + static_cast<size_t>(pr) * q_total;
            c64* dst = B_nat.data() + static_cast<size_t>(r) * q_total;
            for (int c = 0; c < q_total; ++c) dst[c] = fac * src[c];
        }
    } else {
        for (int r = 0; r < N; ++r) {
            const c64* src = B_row_full + static_cast<size_t>(r) * q_total;
            c64* dst = B_nat.data() + static_cast<size_t>(r) * q_total;
            for (int c = 0; c < q_total; ++c) dst[c] = sqrt_t[r] * src[c];
        }
    }

    std::vector<int> active_cols;
    for (int c = 0; c < q_total; ++c) {
        double n2 = 0.0;
        for (int r = 0; r < N; ++r) n2 += std::norm(B_nat[static_cast<size_t>(r) * q_total + c]);
        if (std::sqrt(n2) > 1e-30) active_cols.push_back(c);
    }

    std::vector<c64> Z_out(sz, c64(0.0, 0.0));
    int max_iters_used = 0;
    bool all_ok = true;

    auto run_block = [&](const std::vector<c64>& rhs_blk, int b, std::vector<c64>& sol_blk) {
        size_t s_blk = static_cast<size_t>(N) * b;
        sol_blk.assign(s_blk, c64(0.0, 0.0));
        std::vector<c64> R(s_blk), X(s_blk, c64(0.0, 0.0));
        std::vector<double> csc(b, 1.0), rhs_n(b, 0.0);
        for (int c = 0; c < b; ++c) {
            double mx = 0.0;
            for (int r = 0; r < N; ++r) mx = std::max(mx, std::abs(rhs_blk[static_cast<size_t>(r) * b + c]));
            csc[c] = (mx > 0.0) ? mx : 1.0;
            double s2 = 0.0;
            for (int r = 0; r < N; ++r) {
                c64 v = rhs_blk[static_cast<size_t>(r) * b + c] / csc[c];
                R[static_cast<size_t>(r) * b + c] = v;
                s2 += std::norm(v);
            }
            rhs_n[c] = std::sqrt(s2);
        }

        std::vector<c64> Z(s_blk), W(s_blk), U(s_blk), P(s_blk), Q(s_blk), Y(s_blk);
        std::vector<c64> Phi(b * b), Psi(b * b), Phi_new(b * b), Alpha(b * b), Beta(b * b);
        auto sym_dot = [&](const c64* A_v, const c64* B_v, c64* out_bb) {
            for (int i = 0; i < b; ++i) {
                for (int j = 0; j < b; ++j) {
                    c64 s(0.0, 0.0);
                    for (int r = 0; r < N; ++r) s += A_v[static_cast<size_t>(r) * b + i] * B_v[static_cast<size_t>(r) * b + j];
                    out_bb[i * b + j] = s;
                }
            }
        };

        apply_precond(R.data(), Z.data(), b);
        apply_anat_gpu(Z.data(), W.data(), b);
        apply_precond(W.data(), U.data(), b);
        P = Z; Q = W; Y = U;
        sym_dot(Z.data(), W.data(), Phi.data());

        int it_blk = 0;
        for (int it = 0; it < max_it; ++it) {
            double max_rel = 0.0;
            for (int c = 0; c < b; ++c) {
                double s2 = 0.0;
                for (int r = 0; r < N; ++r) s2 += std::norm(R[static_cast<size_t>(r) * b + c]);
                max_rel = std::max(max_rel, std::sqrt(s2) / std::max(1e-30, rhs_n[c]));
            }
            if (max_rel <= eff_tol) break;
            if (!std::isfinite(max_rel)) { all_ok = false; break; }
            sym_dot(Q.data(), Y.data(), Psi.data());
            if (!solve_small_c64_lu_pcocr(b, b, Psi.data(), Phi.data(), Alpha.data())) { all_ok = false; break; }
            for (int r = 0; r < N; ++r) {
                size_t ro = static_cast<size_t>(r) * b;
                for (int j = 0; j < b; ++j) {
                    c64 dx(0.0, 0.0), dr(0.0, 0.0), dz(0.0, 0.0);
                    for (int k = 0; k < b; ++k) {
                        c64 akj = Alpha[k * b + j];
                        dx += P[ro + k] * akj;
                        dr += Q[ro + k] * akj;
                        dz += Y[ro + k] * akj;
                    }
                    X[ro + j] += dx;
                    R[ro + j] -= dr;
                    Z[ro + j] -= dz;
                }
            }
            ++it_blk;
            apply_anat_gpu(Z.data(), W.data(), b);
            apply_precond(W.data(), U.data(), b);
            sym_dot(Z.data(), W.data(), Phi_new.data());
            max_rel = 0.0;
            for (int c = 0; c < b; ++c) {
                double s2 = 0.0;
                for (int r = 0; r < N; ++r) s2 += std::norm(R[static_cast<size_t>(r) * b + c]);
                max_rel = std::max(max_rel, std::sqrt(s2) / std::max(1e-30, rhs_n[c]));
            }
            if (max_rel <= eff_tol) break;
            if (!solve_small_c64_lu_pcocr(b, b, Phi.data(), Phi_new.data(), Beta.data())) { all_ok = false; break; }
            for (int r = 0; r < N; ++r) {
                size_t ro = static_cast<size_t>(r) * b;
                c64 np[4], nq[4], ny[4];
                for (int j = 0; j < b; ++j) {
                    c64 sp = Z[ro + j], sq = W[ro + j], sy = U[ro + j];
                    for (int k = 0; k < b; ++k) {
                        c64 bkj = Beta[k * b + j];
                        sp += P[ro + k] * bkj;
                        sq += Q[ro + k] * bkj;
                        sy += Y[ro + k] * bkj;
                    }
                    np[j] = sp; nq[j] = sq; ny[j] = sy;
                }
                for (int j = 0; j < b; ++j) { P[ro + j] = np[j]; Q[ro + j] = nq[j]; Y[ro + j] = ny[j]; }
            }
            Phi.swap(Phi_new);
        }
        max_iters_used = std::max(max_iters_used, it_blk);
        for (int c = 0; c < b; ++c) {
            for (int r = 0; r < N; ++r) sol_blk[static_cast<size_t>(r) * b + c] = X[static_cast<size_t>(r) * b + c] * csc[c];
        }
    };

    // Smart (+m, -m) mirror pairing (Lean 4 Theorem 12)
    std::vector<uint8_t> col_done(q_total, 0);
    for (size_t idx_c = 0; idx_c < active_cols.size() && all_ok; ++idx_c) {
        int c0 = active_cols[idx_c];
        if (col_done[c0]) continue;
        c64 b_pb(0.0, 0.0);
        double n2 = 0.0;
        for (int r = 0; r < N; ++r) {
            c64 v = B_nat[static_cast<size_t>(r) * q_total + c0];
            b_pb += v * sgn[r] * B_nat[static_cast<size_t>(perm[r]) * q_total + c0];
            n2 += std::norm(v);
        }
        if (n2 > 0.0 && std::abs(b_pb) <= 1e-6 * n2) {
            int partner = -1;
            for (size_t j = idx_c + 1; j < active_cols.size(); ++j) {
                int c1 = active_cols[j];
                if (col_done[c1]) continue;
                c64 dot01(0.0, 0.0);
                double n1_2 = 0.0;
                for (int r = 0; r < N; ++r) {
                    dot01 += B_nat[static_cast<size_t>(r) * q_total + c0] * sgn[r] * B_nat[static_cast<size_t>(perm[r]) * q_total + c1];
                    n1_2 += std::norm(B_nat[static_cast<size_t>(r) * q_total + c1]);
                }
                if (n1_2 > 0.0 && std::abs(dot01) > 1e-3 * std::sqrt(n2 * n1_2)) { partner = c1; break; }
            }
            std::vector<c64> rhs_pair(static_cast<size_t>(N) * 2), sol_pair;
            for (int r = 0; r < N; ++r) {
                rhs_pair[static_cast<size_t>(r) * 2 + 0] = B_nat[static_cast<size_t>(r) * q_total + c0];
                rhs_pair[static_cast<size_t>(r) * 2 + 1] = (partner >= 0)
                    ? B_nat[static_cast<size_t>(r) * q_total + partner]
                    : (sgn[r] * std::conj(B_nat[static_cast<size_t>(perm[r]) * q_total + c0]));
            }
            col_done[c0] = 1;
            if (partner >= 0) col_done[partner] = 1;
            run_block(rhs_pair, 2, sol_pair);
            for (int r = 0; r < N; ++r) {
                Z_out[static_cast<size_t>(r) * q_total + c0] = sol_pair[static_cast<size_t>(r) * 2 + 0];
                if (partner >= 0) Z_out[static_cast<size_t>(r) * q_total + partner] = sol_pair[static_cast<size_t>(r) * 2 + 1];
            }
        }
    }
    std::vector<int> rem_cols;
    for (int c : active_cols) if (!col_done[c]) rem_cols.push_back(c);
    for (size_t pos = 0; pos < rem_cols.size() && all_ok; pos += static_cast<size_t>(blk_sz)) {
        int b = static_cast<int>(std::min<size_t>(blk_sz, rem_cols.size() - pos));
        std::vector<c64> rhs_blk(static_cast<size_t>(N) * b), sol_blk;
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < b; ++c) rhs_blk[static_cast<size_t>(r) * b + c] = B_nat[static_cast<size_t>(r) * q_total + rem_cols[pos + c]];
        }
        run_block(rhs_blk, b, sol_blk);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < b; ++c) Z_out[static_cast<size_t>(r) * q_total + rem_cols[pos + c]] = sol_blk[static_cast<size_t>(r) * b + c];
        }
    }

    if (!all_ok) {
        out.timings.fallback_reason = "gpu_pcocr_breakdown";
        return false;
    }

    out.n_atoms = n_atoms;
    out.n_dim = N;
    out.q_rhs = q_total;
    out.formulation_used = target.is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row_full, B_row_full + sz);
    out.C_total.assign(sz, c64(0.0, 0.0));
    {
        // Scattered-wave recovery:  Forward X = B + L Y ,  Reciprocity W = B + P_tilde G (L Y)
        std::vector<c64> ly(sz);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < q_total; ++c) {
                ly[static_cast<size_t>(r) * q_total + c] = sqrt_t[r] * Z_out[static_cast<size_t>(r) * q_total + c];
            }
        }
        if (!target.is_reciprocity) {
            for (size_t i = 0; i < sz; ++i) out.C_total[i] = B_row_full[i] + ly[i];
        } else {
            std::vector<c64> gy(sz);
            apply_g_all(ly.data(), gy.data(), false);
            for (int r = 0; r < N; ++r) {
                int pr = perm[r];
                for (int c = 0; c < q_total; ++c) {
                    out.C_total[static_cast<size_t>(r) * q_total + c] =
                        B_row_full[static_cast<size_t>(r) * q_total + c] +
                        sgn[r] * gy[static_cast<size_t>(pr) * q_total + c];
                }
            }
        }
    }

    // True physical residual of (I - T G) X = B (or (I - G^T T) W = P) using the same propagator
    {
        std::vector<c64> tx(sz), gtx(sz);
        if (!target.is_reciprocity) {
            apply_g_all(out.C_total.data(), gtx.data(), false);
            double b2 = 0.0, r2 = 0.0;
            for (int r = 0; r < N; ++r) {
                for (int c = 0; c < q_total; ++c) {
                    size_t i = static_cast<size_t>(r) * q_total + c;
                    c64 res = B_row_full[i] - (out.C_total[i] - t_diag[r] * gtx[i]);
                    b2 += std::norm(B_row_full[i]);
                    r2 += std::norm(res);
                }
            }
            out.timings.final_rel_residual = (b2 > 0.0) ? std::sqrt(r2 / b2) : 0.0;
        } else {
            for (int r = 0; r < N; ++r) {
                for (int c = 0; c < q_total; ++c) {
                    size_t i = static_cast<size_t>(r) * q_total + c;
                    tx[i] = t_diag[r] * out.C_total[i];
                }
            }
            apply_g_all(tx.data(), gtx.data(), true);
            double b2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < sz; ++i) {
                c64 res = B_row_full[i] - (out.C_total[i] - gtx[i]);
                b2 += std::norm(B_row_full[i]);
                r2 += std::norm(res);
            }
            out.timings.final_rel_residual = (b2 > 0.0) ? std::sqrt(r2 / b2) : 0.0;
        }
        const double res_thr = use_inner_f64 ? std::max(10.0 * cfg.tol, 1e-9)
                                             : std::max(10.0 * eff_tol, 1e-4);
        if (!std::isfinite(out.timings.final_rel_residual) || out.timings.final_rel_residual > res_thr) {
            out.timings.fallback_reason = "gpu_pcocr_residual_exceeded";
            return false;
        }
    }
    double solve_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out.timings.solve_ms = solve_ms;
    out.timings.total_ms = solve_ms;
    out.timings.iterations = max_iters_used;
    out.timings.estimated_spectral_radius = est_rho;
    out.timings.method_used = "Block_PCOCR";
    out.timings.device_used = "CUDA";
    out.timings.precision_used = use_inner_f64 ? "FP64" : (cfg.precision == PrecisionMode::FP32 ? "FP32" : "MixedFP32_FP64");
    out.timings.propagator_used = (target.fmm_plan != nullptr) ? "FmmOctree" : "PairRTR";
    out.timings.fallback_reason = (force_f64 && cfg.precision != PrecisionMode::FP64)
                                      ? "fp32_hankel_overflow_promoted_fp64"
                                      : "";
    return true;
}
} // namespace

bool solve_ms_target_gpu_impl(const ClusterSpec& cluster,
                              const std::vector<int>& atom_lmax_in,
                              const GpuPropTarget& target,
                              const TMatrixTable& tmat,
                              int energy_idx,
                              const std::vector<DevC64>& t_diag,
                              const c64* B_row_full,
                              int q_total,
                              int anchor_atom,
                              const SolverConfig& cfg,
                              const std::vector<c64>* warm_guess,
                              SolverOutput& out) {
    if (!is_available_impl()) return false;
    if (cfg.device == DeviceMode::CPU) return false;
    if (cfg.method == SolverMethod::EdgeDP || cfg.method == SolverMethod::EdgeDP_DAG) return false;

    int N = target.near_plan.n_dim;
    if (N <= 0 || q_total <= 0 || cluster.n_atoms() <= 0) return false;
    if (cfg.device == DeviceMode::Auto && N < 128) return false;

    std::string refl_fb;
    if (cfg.enable_reflection_symmetry &&
        cfg.method != SolverMethod::SingleScattering &&
        cfg.method != SolverMethod::EdgeDP &&
        cfg.method != SolverMethod::EdgeDP_DAG &&
        target.fmm_plan == nullptr) {
        if (solve_reflection_sectors_gpu_impl(
                cluster, &target.near_plan, target.fmm_plan, tmat, energy_idx,
                B_row_full, q_total, cfg, target.is_reciprocity, out, &refl_fb)) {
            return true;
        }
    }

    const bool has_m2l = (target.fmm_plan != nullptr && !target.fmm_plan->m2l_pairs.empty());
    SolverMethod chosen = cfg.method;
    if (has_m2l && (chosen == SolverMethod::DenseLU || chosen == SolverMethod::DenseLU_FP16)) {
        return false;
    }

    double est_rho = 0.0;
    const size_t b_vram = live_vram_budget_bytes();
    if (chosen == SolverMethod::Auto) {
        if (!has_m2l && target.fmm_plan == nullptr && N < 256 && q_total >= 8) {
            if (!refl_fb.empty() && out.timings.fallback_reason.empty()) {
                out.timings.fallback_reason = refl_fb;
            }
            return false; // Prefer CPU DenseLU FP32 on small multi-RHS problems (avoids launch overhead)
        }
        if (!has_m2l && target.fmm_plan == nullptr && q_total > std::max(64, N / 20)) {
            if (N >= 2000 && b_vram > 0 && estimate_dense_lu_bytes(N, q_total, false, true) <= b_vram) {
                chosen = SolverMethod::DenseLU_FP16;
            } else if (b_vram > 0 && estimate_dense_lu_bytes(N, q_total, false, false) <= b_vram) {
                chosen = SolverMethod::DenseLU;
            }
        }
        if (chosen == SolverMethod::Auto) {
            // CBS is banned from GPU Auto (FP64 vectors cost more VRAM than FGMRES(m=2) and stall without shift).
            est_rho = estimate_spectral_radius_gpu(target, t_diag, 3);
            chosen = (est_rho < 0.92) ? SolverMethod::FGMRES_P3_Ord2 : SolverMethod::FGMRES_P2_Core;
        }
    }

    std::vector<double> col_scales, col_weights(q_total, 1.0);
    double max_col_scale = 0.0;
    std::vector<c64> B_scaled, warm_scaled;
    normalize_rhs_columns_host(N, q_total, B_row_full, warm_guess,
                               col_scales, max_col_scale, B_scaled, warm_scaled);
    if (max_col_scale > 0.0) {
        for (int c = 0; c < q_total; ++c) {
            col_weights[c] = col_scales[c] / max_col_scale;
        }
    }
    const c64* B_solve = B_scaled.data();
    const std::vector<c64>* warm_solve = warm_scaled.empty() ? nullptr : &warm_scaled;

    const bool force_f64 =
        target.near_plan.gax_f32_overflow ||
        (target.fmm_plan != nullptr &&
         (target.fmm_plan->m2l_f32_overflow ||
          (target.fmm_plan->near_plan != nullptr && target.fmm_plan->near_plan->gax_f32_overflow)));

    bool solved = false;
    switch (chosen) {
        case SolverMethod::SingleScattering:
            out = solve_ss_gpu(cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve, q_total);
            out.timings.precision_used = "FP64";
            solved = true;
            break;
        case SolverMethod::DenseLU:
            if (cfg.precision == PrecisionMode::FP64 || force_f64) {
                solved = solve_dense_lu_gpu_f64(
                    cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve, q_total, est_rho, out);
                if (solved && force_f64 && cfg.precision != PrecisionMode::FP64) {
                    out.timings.fallback_reason = "fp32_hankel_overflow_promoted_fp64";
                }
            } else {
                solved = solve_dense_lu_gpu_fp32(
                    cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve, q_total, cfg, est_rho, out);
                if (!solved) {
                    solved = solve_dense_lu_gpu_f64(
                        cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve, q_total, est_rho, out);
                    if (solved) {
                        out.timings.fallback_reason = "fp32_lu_residual_exceeded_fallback_fp64";
                    }
                }
            }
            break;
        case SolverMethod::DenseLU_FP16:
            if (!force_f64) {
                solved = solve_dense_lu_gpu_fp16(
                    cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve, q_total, cfg, est_rho, out);
            }
            if (!solved && !force_f64) {
                solved = solve_dense_lu_gpu_fp32(
                    cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve, q_total, cfg, est_rho, out);
                if (solved) {
                    out.timings.fallback_reason = "fp16_residual_exceeded_fallback_fp32";
                }
            }
            if (!solved) {
                solved = solve_dense_lu_gpu_f64(
                    cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve, q_total, est_rho, out);
                if (solved) {
                    out.timings.fallback_reason = force_f64
                                                      ? "fp32_hankel_overflow_promoted_fp64"
                                                      : "fp16_residual_exceeded_fallback_fp64";
                }
            }
            break;
        case SolverMethod::FGMRES_P3_Ord2:
        case SolverMethod::FGMRES_P2_Core: {
            const bool inner_f64 = (cfg.precision == PrecisionMode::FP64) || force_f64;
            SolverConfig eff_cfg = cfg;
            if (force_f64) {
                eff_cfg.precision = PrecisionMode::FP64;
                eff_cfg.p3_order = 0;
            }
            std::string shrink_reason;
            if (b_vram > 0 && estimate_fgmres_bytes(N, 1, std::max(1, eff_cfg.gmres_restart), inner_f64) > b_vram) {
                const int m_ladder[] = {6, 4, 2};
                bool fits = false;
                for (int m_try : m_ladder) {
                    if (m_try > eff_cfg.gmres_restart) continue;
                    if (estimate_fgmres_bytes(N, 1, m_try, inner_f64) <= b_vram) {
                        if (m_try < eff_cfg.gmres_restart) {
                            eff_cfg.gmres_restart = m_try;
                            shrink_reason = "gpu_fgmres_restart_shrunk";
                        }
                        fits = true;
                        break;
                    }
                }
                if (!fits) {
                    out.timings.fallback_reason = "gpu_vram_insufficient";
                    return false;
                }
            }
            if (inner_f64) {
                out = solve_fgmres_gpu_driver<DevC64>(
                    cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve, q_total,
                    anchor_atom, chosen, eff_cfg, warm_solve, est_rho, &col_weights);
            } else {
                out = solve_fgmres_gpu_driver<DevC32>(
                    cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve, q_total,
                    anchor_atom, chosen, eff_cfg, warm_solve, est_rho, &col_weights);
            }
            if (force_f64 && cfg.precision != PrecisionMode::FP64) {
                out.timings.fallback_reason =
                    shrink_reason.empty()
                        ? "fp32_hankel_overflow_promoted_fp64"
                        : ("fp32_hankel_overflow_promoted_fp64;" + shrink_reason);
            } else if (!shrink_reason.empty() && out.timings.fallback_reason.empty()) {
                out.timings.fallback_reason = shrink_reason;
            }
            solved = true;
            break;
        }
        case SolverMethod::CBS:
            out = solve_cbs_gpu(cluster, atom_lmax_in, target, tmat, energy_idx, t_diag, B_solve,
                                q_total, cfg, warm_solve, est_rho, &col_weights);
            out.timings.precision_used = "FP64";
            solved = true;
            break;
        case SolverMethod::Block_PCOCR:
            solved = solve_block_pcocr_gpu(cluster, atom_lmax_in, target, tmat, energy_idx, t_diag,
                                           B_solve, q_total, cfg, est_rho, out);
            break;
        default:
            return false;
    }
    if (solved) {
        if (!refl_fb.empty() && out.timings.fallback_reason.empty()) {
            out.timings.fallback_reason = refl_fb;
        }
        restore_solution_column_scales_host(N, q_total, col_scales, out.C_total);
        out.C_direct.assign(B_row_full, B_row_full + static_cast<size_t>(N) * q_total);
        validate_gpu_solver_output_finite(out);
    }
    return solved;
}

// ============================================================================
// Reciprocity-Gauged Complex-Symmetric Atom-Block LDL^T GPU Solver
// ============================================================================
//
// Exploits korringa's exact algebraic symmetry:
//   (P_tilde * G^0)^T = P_tilde * G^0,  P_tilde_{(a,l,m),(a,l,-m)} = (-1)^m.
// Setting Lambda = diag(sqrt(t_{a,l})) (m-independent so Lambda*P_tilde = P_tilde*Lambda):
//   S_0 = P_tilde * (I - Lambda * G^0 * Lambda) = S_0^T  (no division by t_l!).
// Optional symmetric diagonal balancing D (with d_{a,l,m} = d_{a,l,-m}):
//   S_b = D * S_0 * D = S_b^T.
// Equivalent linear system for (I - T G^0) X = B:
//   S_b Y = D * P_tilde * (Lambda * G^0 * B),   X = B + Lambda * D * Y.
//
// Static whole-atom panels keep every (l,m)/(l,-m) pair inside a single
// diagonal block D_K (pivot growth ~1.0). Block-column packed lower storage
// uses ~0.5 * N^2 elements (4*N^2 B in FP32, 2*N^2 B in FP16 with planar FP16
// Tensor-Core cublasGemmEx Schur updates), plus exact FP64 iterative refinement.
enum class SymLdlStatus : int { Ok = 0, OutOfVram = 1, Fallback = 2 };

template <typename TPacked>
SymLdlStatus solve_sym_ldl_gpu_typed(const ClusterSpec& cluster,
                             const RTRPlan& plan,
                             const TMatrixTable& tmat,
                             int energy_idx,
                             const std::vector<DevC64>& t_diag,
                             const std::vector<DevC64>& h_lam64,
                             const std::vector<int>& h_partner,
                             const std::vector<float>& h_parity,
                             const std::vector<int>& pan_start,
                             const std::vector<int>& pan_size,
                             const std::vector<size_t>& pan_off,
                             const std::vector<int>& col_to_pan,
                             const std::vector<size_t>& d_block_off,
                             size_t packed_elems,
                             size_t d_blocks_elems,
                             int max_pb,
                             const c64* B_row_full,
                             int q,
                             const SolverConfig& cfg,
                             SolverOutput& out) {
    constexpr bool use_fp16 = std::is_same_v<TPacked, __half2>;
    auto t0 = std::chrono::steady_clock::now();
    int n_atoms = cluster.n_atoms();
    int N = plan.n_dim;
    int P = static_cast<int>(pan_start.size());
    size_t sz_full = static_cast<size_t>(N) * q;

    if (pan_start.empty() || pan_start.size() != pan_size.size() ||
        static_cast<int>(col_to_pan.size()) != N || static_cast<int>(h_partner.size()) != N) {
        throw std::logic_error("solve_sym_ldl_gpu_typed: invalid panel metadata sizes");
    }
    int expect_k = 0;
    for (int K = 0; K < P; ++K) {
        if (pan_start[K] != expect_k || pan_size[K] <= 0 || expect_k + pan_size[K] > N) {
            throw std::logic_error("solve_sym_ldl_gpu_typed: non-contiguous panel partition");
        }
        expect_k += pan_size[K];
    }
    if (expect_k != N) {
        throw std::logic_error("solve_sym_ldl_gpu_typed: panel partition does not cover N");
    }
    for (size_t a = 0; a + 1 < plan.atom_offset.size(); ++a) {
        int b0 = plan.atom_offset[a];
        int b1 = plan.atom_offset[a + 1];
        if (b0 < b1) {
            int p_atom = col_to_pan[b0];
            for (int c = b0 + 1; c < b1; ++c) {
                if (col_to_pan[c] != p_atom) {
                    throw std::logic_error("solve_sym_ldl_gpu_typed: atom splits across panel boundary");
                }
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        if (col_to_pan[i] != col_to_pan[h_partner[i]]) {
            throw std::logic_error("solve_sym_ldl_gpu_typed: (l,m)/(l,-m) pair crosses panel boundary");
        }
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    {
        auto& pool = CudaWorkspacePool::instance();
        std::lock_guard<std::mutex> lk(pool.mtx);
        stream = pool.get_stream();
        cublas = pool.get_cublas();
        cusolver = pool.get_cusolver();
    }
    CublasMathModeGuard default_guard(cublas, CUBLAS_DEFAULT_MATH);

    // Pre-flight VRAM admission check (returns false cleanly instead of throwing OOM)
    int n_pad = (N + 7) & ~7;
    int pb_pad = (max_pb + 7) & ~7;
    int qb_cap = compute_lu_rhs_panel_cap(N, q);
    size_t sz_pan = static_cast<size_t>(N) * qb_cap;
    size_t need_bytes =
        packed_elems * sizeof(TPacked) +
        d_blocks_elems * sizeof(DevC32) +
        static_cast<size_t>(N) * max_pb * sizeof(DevC32) * (use_fp16 ? 2ULL : 1ULL) +
        (use_fp16 ? (static_cast<size_t>(n_pad) * (2 * max_pb) * sizeof(__half) +
                     static_cast<size_t>(2 * pb_pad) * (2 * max_pb) * sizeof(__half) +
                     static_cast<size_t>(n_pad) * (2 * max_pb) * sizeof(float))
                  : 0ULL) +
        sz_pan * (5 * sizeof(DevC64) + sizeof(DevC32)) +
        64ULL * 1024 * 1024;
    size_t free_bytes = 0, total_bytes = 0;
    KORRINGA_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (need_bytes > vram_budget_bytes_from_free(free_bytes)) return SymLdlStatus::OutOfVram;

    std::vector<DevC32> h_lam32(N);
    for (int i = 0; i < N; ++i) h_lam32[i] = DevC32(h_lam64[i]);

    DeviceBuf<TPacked> d_S_packed(packed_elems);
    DeviceBuf<DevC32> d_D_blocks(d_blocks_elems);
    DeviceBuf<int> d_ipiv_blocks(N), d_info(1);
    DeviceBuf<int> d_partner(N), d_col_to_pan(N), d_pan_start(P);
    DeviceBuf<size_t> d_pan_off(P);
    DeviceBuf<float> d_parity(N);
    DeviceBuf<DevC32> d_lam32(N);
    DeviceBuf<int> d_lower_cnt(1), d_upper_cnt(1), d_overflow(1);
    DeviceBuf<unsigned int> d_err_bits(1), d_ref_bits(1);

    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_S_packed.ptr, 0, packed_elems * sizeof(TPacked), stream));
    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_lower_cnt.ptr, 0, sizeof(int), stream));
    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_upper_cnt.ptr, 0, sizeof(int), stream));
    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_overflow.ptr, 0, sizeof(int), stream));
    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_err_bits.ptr, 0, sizeof(unsigned int), stream));
    KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_ref_bits.ptr, 0, sizeof(unsigned int), stream));

    d_partner.upload_async(h_partner.data(), N, stream);
    d_parity.upload_async(h_parity.data(), N, stream);
    d_col_to_pan.upload_async(col_to_pan.data(), N, stream);
    d_pan_start.upload_async(pan_start.data(), P, stream);
    d_pan_off.upload_async(pan_off.data(), P, stream);
    d_lam32.upload_async(h_lam32.data(), N, stream);

    // 1. Assemble lower triangle of S_0 = P_tilde * (I - Lambda * G^0 * Lambda)
    k_set_sym_diag_packed<TPacked><<<(N + 255) / 256, 256, 0, stream>>>(
        N, d_partner.ptr, d_parity.ptr, d_col_to_pan.ptr, d_pan_start.ptr, d_pan_off.ptr,
        d_S_packed.ptr);
    KORRINGA_CUDA_CHECK_LAST();

    if (plan.n_edges > 0) {
        RtrGpuContext& ctx = ensure_rtr_gpu(plan);
        int d_stride = math::wigner_d_total_size(plan.max_lmax);
        int gax_stride = gax_size_per_r(plan.max_lmax);
        size_t cache_bytes = (2 * plan.max_lmax + 1 + gax_stride) * sizeof(DevC32) +
                             d_stride * sizeof(float);
        bool use_smem = (cache_bytes <= 44000);
        size_t smem = use_smem ? cache_bytes : ((2 * plan.max_lmax + 1) * sizeof(DevC32));

        k_assemble_sym_edges_packed<TPacked><<<plan.n_edges, 256, smem, stream>>>(
            N, n_atoms, plan.n_edges, plan.max_lmax, d_stride, gax_stride, use_smem,
            ctx.d_atom_off.ptr, ctx.d_atom_lmax.ptr,
            ctx.d_row_ptr.ptr, ctx.d_col_idx.ptr,
            ctx.d_r_idx.ptr, ctx.d_theta_idx.ptr, ctx.d_phi_f32.ptr,
            ctx.d_edge_l_eff.ptr, ctx.d_taper_weights.ptr,
            ctx.d_tables_f32.ptr, ctx.d_gax_f32.ptr,
            d_lam32.ptr, d_partner.ptr, d_parity.ptr,
            d_col_to_pan.ptr, d_pan_start.ptr, d_pan_off.ptr,
            d_S_packed.ptr, d_lower_cnt.ptr, d_upper_cnt.ptr, d_overflow.ptr);
        KORRINGA_CUDA_CHECK_LAST();

        int h_lower_cnt = 0, h_upper_cnt = 0, h_overflow = 0;
        d_lower_cnt.download_async(&h_lower_cnt, 1, stream);
        d_upper_cnt.download_async(&h_upper_cnt, 1, stream);
        d_overflow.download_async(&h_overflow, 1, stream);
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (h_overflow != 0 || h_lower_cnt != h_upper_cnt) return SymLdlStatus::Fallback;

        // 2. Verify S_0 == S_0^T on all upper-triangle (a < b) edges (zero extra VRAM)
        k_check_sym_edges_packed<TPacked><<<plan.n_edges, 256, smem, stream>>>(
            N, n_atoms, plan.n_edges, plan.max_lmax, d_stride, gax_stride, use_smem,
            ctx.d_atom_off.ptr, ctx.d_atom_lmax.ptr,
            ctx.d_row_ptr.ptr, ctx.d_col_idx.ptr,
            ctx.d_r_idx.ptr, ctx.d_theta_idx.ptr, ctx.d_phi_f32.ptr,
            ctx.d_edge_l_eff.ptr, ctx.d_taper_weights.ptr,
            ctx.d_tables_f32.ptr, ctx.d_gax_f32.ptr,
            d_lam32.ptr, d_partner.ptr, d_parity.ptr,
            d_col_to_pan.ptr, d_pan_start.ptr, d_pan_off.ptr,
            d_S_packed.ptr, d_err_bits.ptr, d_ref_bits.ptr);
        KORRINGA_CUDA_CHECK_LAST();

        unsigned int err_bits = 0, ref_bits = 0;
        d_err_bits.download_async(&err_bits, 1, stream);
        d_ref_bits.download_async(&ref_bits, 1, stream);
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        float max_err = 0.0f, max_ref = 0.0f;
        std::memcpy(&max_err, &err_bits, sizeof(float));
        std::memcpy(&max_ref, &ref_bits, sizeof(float));
        float sym_tol = use_fp16 ? 1.5e-2f : 2.0e-3f;
        if (!std::isfinite(max_err) || !std::isfinite(max_ref) ||
            max_err > sym_tol * std::max(1.0f, max_ref)) {
            return SymLdlStatus::Fallback;
        }
    }

    // 3. Optional symmetric diagonal balancing S_b = D * S_0 * D (d_{a,l,m} == d_{a,l,-m})
    std::vector<double> h_diag64(N, 1.0);
    if (cfg.use_diagonal_balancing) {
        DeviceBuf<unsigned int> d_row_max_bits(N);
        KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_row_max_bits.ptr, 0, static_cast<size_t>(N) * sizeof(unsigned int), stream));
        for (int K = 0; K < P; ++K) {
            int k0 = pan_start[K];
            int bj = pan_size[K];
            size_t elems = static_cast<size_t>(N - k0) * bj;
            int blocks = static_cast<int>(std::min<size_t>(1024, (elems + 255) / 256));
            k_row_absmax_packed<TPacked><<<blocks, 256, 0, stream>>>(
                N, k0, bj, d_S_packed.ptr + pan_off[K], d_row_max_bits.ptr);
            KORRINGA_CUDA_CHECK_LAST();
        }
        std::vector<unsigned int> h_rm_bits(N);
        d_row_max_bits.download_async(h_rm_bits.data(), N, stream);
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_rm(N, 0.0f);
        for (int i = 0; i < N; ++i) std::memcpy(&h_rm[i], &h_rm_bits[i], sizeof(float));
        std::vector<float> h_diag32(N, 1.0f);
        for (int i = 0; i < N; ++i) {
            double rm = std::max(static_cast<double>(h_rm[i]),
                                 static_cast<double>(h_rm[h_partner[i]]));
            double d = (rm > 0.0 && std::isfinite(rm))
                           ? (1.0 / std::sqrt(std::max(rm, 1e-12)))
                           : 1.0;
            d = std::min(1e6, std::max(1e-6, d));
            h_diag64[i] = d;
            h_diag32[i] = static_cast<float>(d);
        }
        DeviceBuf<float> d_diag32(N);
        d_diag32.upload_async(h_diag32.data(), N, stream);
        for (int K = 0; K < P; ++K) {
            int k0 = pan_start[K];
            int bj = pan_size[K];
            size_t elems = static_cast<size_t>(N - k0) * bj;
            int blocks = static_cast<int>(std::min<size_t>(1024, (elems + 255) / 256));
            k_apply_diag_scale_packed<TPacked><<<blocks, 256, 0, stream>>>(
                N, k0, bj, d_diag32.ptr, d_S_packed.ptr + pan_off[K]);
            KORRINGA_CUDA_CHECK_LAST();
        }
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // 4. Static whole-atom panel block-LDL^T factorization
    int lwork = 0;
    KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf_bufferSize(
        cusolver, max_pb, max_pb, reinterpret_cast<cuComplex*>(d_D_blocks.ptr), max_pb, &lwork));
    DeviceBuf<DevC32> d_work(std::max(1, lwork));
    DeviceBuf<DevC32> d_W_T_f32(static_cast<size_t>(max_pb) * N);
    DeviceBuf<DevC32> d_S21_f32(use_fp16 ? static_cast<size_t>(N) * max_pb : 1ULL);
    DeviceBuf<__half> d_S21_aug_f16(use_fp16 ? static_cast<size_t>(n_pad) * (2 * max_pb) : 1ULL);
    DeviceBuf<__half> d_W_aug_f16(use_fp16 ? static_cast<size_t>(2 * pb_pad) * (2 * max_pb) : 1ULL);
    DeviceBuf<float> d_C_aug_f32(use_fp16 ? static_cast<size_t>(n_pad) * (2 * max_pb) : 1ULL);

    std::vector<float> h_panel_scale_W(P, 1.0f);
    cuComplex minus_one_c = make_cuComplex(-1.0f, 0.0f);
    cuComplex one_c = make_cuComplex(1.0f, 0.0f);
    const float one_f = 1.0f;
    dim3 block2d(16, 16);

    for (int K = 0; K < P; ++K) {
        int k0 = pan_start[K];
        int jb = pan_size[K];
        int k1 = k0 + jb;
        int m_rem = N - k1;
        int ld_K = N - k0;
        TPacked* d_pan_K = d_S_packed.ptr + pan_off[K];
        DevC32* d_D_K = d_D_blocks.ptr + d_block_off[K];
        int* d_ipiv_K = d_ipiv_blocks.ptr + k0;

        dim3 g_d((jb + 15) / 16, (jb + 15) / 16);
        k_sym_extract_diag_f32<TPacked><<<g_d, block2d, 0, stream>>>(jb, d_pan_K, ld_K, d_D_K);
        KORRINGA_CUDA_CHECK_LAST();

        KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrf(
            cusolver, jb, jb, reinterpret_cast<cuComplex*>(d_D_K), jb,
            reinterpret_cast<cuComplex*>(d_work.ptr), d_ipiv_K, d_info.ptr));
        int h_info = 0;
        d_info.download_async(&h_info, 1, stream);
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (h_info != 0) return SymLdlStatus::Fallback;

        if (m_rem <= 0) continue;

        // Extract S_21 [m_rem x jb] (FP32 reads straight from packed panel, zero copy)
        const DevC32* d_S21_ptr = nullptr;
        int ld_S21 = ld_K;
        if constexpr (use_fp16) {
            dim3 g_s((m_rem + 15) / 16, (jb + 15) / 16);
            k_extract_submatrix_half2_to_f32<<<g_s, block2d, 0, stream>>>(
                m_rem, jb, jb, 0, ld_K, d_pan_K, d_S21_f32.ptr, m_rem);
            KORRINGA_CUDA_CHECK_LAST();
            d_S21_ptr = d_S21_f32.ptr;
            ld_S21 = m_rem;
        } else {
            d_S21_ptr = d_pan_K + jb;
            ld_S21 = ld_K;
        }

        // Compute W_21^T = D_K^{-1} * S_21^T [jb x m_rem]
        dim3 g_tr((m_rem + 15) / 16, (jb + 15) / 16);
        k_transpose_c32<<<g_tr, block2d, 0, stream>>>(m_rem, jb, d_S21_ptr, ld_S21, d_W_T_f32.ptr, jb);
        KORRINGA_CUDA_CHECK_LAST();

        KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrs(
            cusolver, CUBLAS_OP_N, jb, m_rem,
            reinterpret_cast<const cuComplex*>(d_D_K), jb, d_ipiv_K,
            reinterpret_cast<cuComplex*>(d_W_T_f32.ptr), jb, d_info.ptr));

        // Update trailing packed-lower panels J = K+1 .. P-1: S_J -= S_21[r0:] * (W_21^T[:, r0:r0+bj])
        if constexpr (use_fp16) {
            float max_S = compute_max_abs_c32_gpu(
                d_S21_f32.ptr, static_cast<size_t>(m_rem) * jb, d_err_bits.ptr, stream);
            float max_W = compute_max_abs_c32_gpu(
                d_W_T_f32.ptr, static_cast<size_t>(jb) * m_rem, d_err_bits.ptr, stream);
            if (!std::isfinite(max_S) || !std::isfinite(max_W)) return SymLdlStatus::Fallback;
            float s_S = compute_pow2_fp16_scale(max_S);
            float s_W = compute_pow2_fp16_scale(max_W);
            h_panel_scale_W[K] = s_W;
            if (max_S > 0.0f && max_W > 0.0f) {
                int ld_W_aug = (2 * jb + 7) & ~7;
                float alpha_f = -(s_S * s_W);
                float inv_sS = 1.0f / s_S;
                float inv_sW = 1.0f / s_W;
                for (int J = K + 1; J < P; ++J) {
                    int j0 = pan_start[J];
                    int bj = pan_size[J];
                    int m_J = N - j0;
                    int r0 = j0 - k1;
                    int ld_S_aug = (m_J + 7) & ~7;
                    int ld_C = (m_J + 7) & ~7;
                    TPacked* d_pan_J = d_S_packed.ptr + pan_off[J];

                    // Pack aligned S_21 slice [r0 : r0 + m_J, :] for guaranteed 256B TC alignment
                    dim3 g_s((m_J + 15) / 16, (jb + 15) / 16);
                    k_pack_L_aug_f16<<<g_s, block2d, 0, stream>>>(
                        m_J, jb, d_S21_f32.ptr + r0, m_rem, d_S21_aug_f16.ptr, ld_S_aug, inv_sS);
                    KORRINGA_CUDA_CHECK_LAST();

                    dim3 g_w((jb + 15) / 16, (bj + 15) / 16);
                    k_pack_U_aug_f16<<<g_w, block2d, 0, stream>>>(
                        jb, bj, d_W_T_f32.ptr + static_cast<size_t>(r0) * jb, jb,
                        d_W_aug_f16.ptr, ld_W_aug, inv_sW);
                    KORRINGA_CUDA_CHECK_LAST();

                    dim3 g_c((m_J + 15) / 16, (bj + 15) / 16);
                    k_extract_half2_to_planar_f32<<<g_c, block2d, 0, stream>>>(
                        m_J, bj, 0, 0, m_J, d_pan_J, d_C_aug_f32.ptr, ld_C);
                    KORRINGA_CUDA_CHECK_LAST();

                    KORRINGA_CUBLAS_CHECK(cublasGemmEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        m_J, 2 * bj, 2 * jb,
                        &alpha_f,
                        d_S21_aug_f16.ptr, CUDA_R_16F, ld_S_aug,
                        d_W_aug_f16.ptr, CUDA_R_16F, ld_W_aug,
                        &one_f,
                        d_C_aug_f32.ptr, CUDA_R_32F, ld_C,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                    k_store_planar_f32_to_half2<<<g_c, block2d, 0, stream>>>(
                        m_J, bj, 0, 0, m_J, d_C_aug_f32.ptr, ld_C, d_pan_J);
                    KORRINGA_CUDA_CHECK_LAST();
                }
            }
            // Store W_21 = (W_21^T)^T scaled into S_pan[K] + jb
            k_transpose_store_f32_to_half2<<<g_tr, block2d, 0, stream>>>(
                m_rem, jb, d_W_T_f32.ptr, jb, d_pan_K + jb, ld_K, 1.0f / s_W);
            KORRINGA_CUDA_CHECK_LAST();
        } else {
            for (int J = K + 1; J < P; ++J) {
                int j0 = pan_start[J];
                int bj = pan_size[J];
                int m_J = N - j0;
                int r0 = j0 - k1;
                TPacked* d_pan_J = d_S_packed.ptr + pan_off[J];
                KORRINGA_CUBLAS_CHECK(cublasCgemm(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N, m_J, bj, jb, &minus_one_c,
                    reinterpret_cast<const cuComplex*>(d_S21_ptr + r0), ld_S21,
                    reinterpret_cast<const cuComplex*>(d_W_T_f32.ptr + static_cast<size_t>(r0) * jb), jb,
                    &one_c, reinterpret_cast<cuComplex*>(d_pan_J), m_J));
            }
            // Overwrite S_pan[K] + jb with W_21 = (W_21^T)^T for triangular sweeps
            k_transpose_store_f32_to_f32<<<g_tr, block2d, 0, stream>>>(
                m_rem, jb, d_W_T_f32.ptr, jb, d_pan_K + jb, ld_K);
            KORRINGA_CUDA_CHECK_LAST();
        }
    }

    d_work.free();
    d_W_T_f32.free();
    d_S21_aug_f16.free();
    d_W_aug_f16.free();
    d_C_aug_f32.free();

    // Helper: 3-step block-LDL^T solve L * D * L^T * Y = rhs in FP32
    auto ldl_solve_col32 = [&](int qb, DevC32* d_Y_col32) {
        dim3 b2d(16, 16);
        // Forward sweep: Y_2 -= W_21 * Y_1
        for (int K = 0; K < P - 1; ++K) {
            int k0 = pan_start[K];
            int jb = pan_size[K];
            int k1 = k0 + jb;
            int m_rem = N - k1;
            int ld_K = N - k0;
            const DevC32* W_ptr = nullptr;
            int ld_W = ld_K;
            cuComplex alpha = minus_one_c;
            if constexpr (use_fp16) {
                dim3 g((m_rem + 15) / 16, (jb + 15) / 16);
                k_extract_submatrix_half2_to_f32<<<g, b2d, 0, stream>>>(
                    m_rem, jb, jb, 0, ld_K, d_S_packed.ptr + pan_off[K], d_S21_f32.ptr, m_rem);
                KORRINGA_CUDA_CHECK_LAST();
                W_ptr = d_S21_f32.ptr;
                ld_W = m_rem;
                alpha = make_cuComplex(-h_panel_scale_W[K], 0.0f);
            } else {
                W_ptr = d_S_packed.ptr + pan_off[K] + jb;
            }
            KORRINGA_CUBLAS_CHECK(cublasCgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, m_rem, qb, jb, &alpha,
                reinterpret_cast<const cuComplex*>(W_ptr), ld_W,
                reinterpret_cast<const cuComplex*>(d_Y_col32 + k0), N, &one_c,
                reinterpret_cast<cuComplex*>(d_Y_col32 + k1), N));
        }
        // Block-diagonal solve: Y_K <- D_K^{-1} * Y_K
        for (int K = 0; K < P; ++K) {
            int k0 = pan_start[K];
            int jb = pan_size[K];
            KORRINGA_CUSOLVER_CHECK(cusolverDnCgetrs(
                cusolver, CUBLAS_OP_N, jb, qb,
                reinterpret_cast<const cuComplex*>(d_D_blocks.ptr + d_block_off[K]), jb,
                d_ipiv_blocks.ptr + k0,
                reinterpret_cast<cuComplex*>(d_Y_col32 + k0), N, d_info.ptr));
        }
        // Backward sweep (unconjugated transpose): Y_1 -= W_21^T * Y_2
        for (int K = P - 2; K >= 0; --K) {
            int k0 = pan_start[K];
            int jb = pan_size[K];
            int k1 = k0 + jb;
            int m_rem = N - k1;
            int ld_K = N - k0;
            const DevC32* W_ptr = nullptr;
            int ld_W = ld_K;
            cuComplex alpha = minus_one_c;
            if constexpr (use_fp16) {
                dim3 g((m_rem + 15) / 16, (jb + 15) / 16);
                k_extract_submatrix_half2_to_f32<<<g, b2d, 0, stream>>>(
                    m_rem, jb, jb, 0, ld_K, d_S_packed.ptr + pan_off[K], d_S21_f32.ptr, m_rem);
                KORRINGA_CUDA_CHECK_LAST();
                W_ptr = d_S21_f32.ptr;
                ld_W = m_rem;
                alpha = make_cuComplex(-h_panel_scale_W[K], 0.0f);
            } else {
                W_ptr = d_S_packed.ptr + pan_off[K] + jb;
            }
            KORRINGA_CUBLAS_CHECK(cublasCgemm(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N, jb, qb, m_rem, &alpha,
                reinterpret_cast<const cuComplex*>(W_ptr), ld_W,
                reinterpret_cast<const cuComplex*>(d_Y_col32 + k1), N, &one_c,
                reinterpret_cast<cuComplex*>(d_Y_col32 + k0), N));
        }
    };

    // 5. Solve + exact FP64 iterative refinement
    DeviceBuf<DevC64> d_t64(N), d_lam64(N);
    DeviceBuf<double> d_diag64(N);
    DeviceBuf<DevC64> d_B_row(sz_pan), d_X_row(sz_pan), d_R_row(sz_pan),
                      d_tmp1(sz_pan), d_tmp2(sz_pan);
    DeviceBuf<DevC32> d_Y_col32(sz_pan);
    d_t64.upload_async(t_diag.data(), N, stream);
    d_lam64.upload_async(h_lam64.data(), N, stream);
    d_diag64.upload_async(h_diag64.data(), N, stream);

    GpuPropTarget target{plan, nullptr, &cluster, false};
    SolverOutput res_out;
    res_out.n_atoms = n_atoms;
    res_out.n_dim = N;
    res_out.q_rhs = q;
    res_out.formulation_used = Formulation::Forward;
    res_out.C_direct.assign(B_row_full, B_row_full + sz_full);
    res_out.C_total.resize(sz_full);

    double sum_b2 = 0.0, sum_r2 = 0.0;
    int max_ref_steps = 0;
    std::vector<c64> h_B_blk, h_X_blk;

    for (int col0 = 0; col0 < q; col0 += qb_cap) {
        int qb = std::min(qb_cap, q - col0);
        size_t sz = static_cast<size_t>(N) * qb;
        if (qb == q) {
            d_B_row.upload_async(reinterpret_cast<const DevC64*>(B_row_full), sz, stream);
        } else {
            h_B_blk.resize(sz);
            for (int r = 0; r < N; ++r) {
                std::copy_n(B_row_full + static_cast<size_t>(r) * q + col0, qb,
                            h_B_blk.data() + static_cast<size_t>(r) * qb);
            }
            d_B_row.upload_async(reinterpret_cast<const DevC64*>(h_B_blk.data()), sz, stream);
        }
        int grid = static_cast<int>((sz + kBlock1D - 1) / kBlock1D);

        double b_norm = 0.0;
        KORRINGA_CUBLAS_CHECK(cublasDznrm2(
            cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_B_row.ptr), 1, &b_norm));

        // Initial solve from X = 0, R = B
        KORRINGA_CUDA_CHECK(cudaMemsetAsync(d_X_row.ptr, 0, sz * sizeof(DevC64), stream));
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_R_row.ptr, d_B_row.ptr, sz * sizeof(DevC64),
                                            cudaMemcpyDeviceToDevice, stream));
        double r_norm = b_norm;
        double rel_blk = (b_norm > 0.0) ? 1.0 : 0.0;
        int ref_steps = 0;

        if (b_norm > 0.0) {
            prop_apply_device<double, DevC64>(target, d_R_row.ptr, d_tmp1.ptr, qb, false, stream);
            k_sym_build_rhs_col32<<<grid, kBlock1D, 0, stream>>>(
                N, qb, d_tmp1.ptr, d_lam64.ptr, d_diag64.ptr,
                d_partner.ptr, d_parity.ptr, 1.0 / b_norm, d_Y_col32.ptr);
            KORRINGA_CUDA_CHECK_LAST();
            ldl_solve_col32(qb, d_Y_col32.ptr);
            k_sym_accum_solution_row64<<<grid, kBlock1D, 0, stream>>>(
                N, qb, d_R_row.ptr, d_Y_col32.ptr, d_lam64.ptr, d_diag64.ptr,
                b_norm, 1.0, d_X_row.ptr);
            KORRINGA_CUDA_CHECK_LAST();

            eval_outer_residual_gpu_f64(target, d_t64.ptr, N, qb, d_B_row.ptr, d_X_row.ptr,
                                        d_R_row.ptr, d_tmp1.ptr, d_tmp2.ptr, false, nullptr, nullptr, stream);
            KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_R_row.ptr), 1, &r_norm));
            rel_blk = r_norm / b_norm;
            if (!std::isfinite(rel_blk)) return SymLdlStatus::Fallback;

            int max_it = std::max(0, cfg.max_refinement_steps);
            for (int it = 0; it < max_it; ++it) {
                if (rel_blk <= cfg.refinement_tol || r_norm == 0.0) break;
                double sc = r_norm;
                prop_apply_device<double, DevC64>(target, d_R_row.ptr, d_tmp1.ptr, qb, false, stream);
                k_sym_build_rhs_col32<<<grid, kBlock1D, 0, stream>>>(
                    N, qb, d_tmp1.ptr, d_lam64.ptr, d_diag64.ptr,
                    d_partner.ptr, d_parity.ptr, 1.0 / sc, d_Y_col32.ptr);
                KORRINGA_CUDA_CHECK_LAST();
                ldl_solve_col32(qb, d_Y_col32.ptr);
                // Save previous X into d_tmp2 (unused by forward eval_outer_residual_gpu_f64)
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_tmp2.ptr, d_X_row.ptr, sz * sizeof(DevC64),
                                                    cudaMemcpyDeviceToDevice, stream));
                k_sym_accum_solution_row64<<<grid, kBlock1D, 0, stream>>>(
                    N, qb, d_R_row.ptr, d_Y_col32.ptr, d_lam64.ptr, d_diag64.ptr,
                    sc, 1.0, d_X_row.ptr);
                KORRINGA_CUDA_CHECK_LAST();
                ++ref_steps;

                eval_outer_residual_gpu_f64(target, d_t64.ptr, N, qb, d_B_row.ptr, d_X_row.ptr,
                                            d_R_row.ptr, d_tmp1.ptr, nullptr, false, nullptr, nullptr, stream);
                double next_norm = 0.0;
                KORRINGA_CUBLAS_CHECK(cublasDznrm2(
                    cublas, static_cast<int>(sz), reinterpret_cast<const cuDoubleComplex*>(d_R_row.ptr), 1, &next_norm));
                double next_rel = next_norm / b_norm;
                if (!std::isfinite(next_rel) || next_rel > rel_blk) {
                    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_X_row.ptr, d_tmp2.ptr, sz * sizeof(DevC64),
                                                        cudaMemcpyDeviceToDevice, stream));
                    --ref_steps;
                    break;
                }
                double prev_rel = rel_blk;
                rel_blk = next_rel;
                r_norm = next_norm;
                if (next_rel > prev_rel * 0.99 && prev_rel < 1e-6) break;
            }
        }
        sum_b2 += b_norm * b_norm;
        sum_r2 += r_norm * r_norm;
        max_ref_steps = std::max(max_ref_steps, ref_steps);

        if (qb == q) {
            d_X_row.download_async(reinterpret_cast<DevC64*>(res_out.C_total.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            h_X_blk.resize(sz);
            d_X_row.download_async(reinterpret_cast<DevC64*>(h_X_blk.data()), sz, stream);
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int r = 0; r < N; ++r) {
                std::copy_n(h_X_blk.data() + static_cast<size_t>(r) * qb, qb,
                            res_out.C_total.data() + static_cast<size_t>(r) * q + col0);
            }
        }
    }

    double rel_res = (sum_b2 > 0.0) ? std::sqrt(sum_r2 / sum_b2) : 0.0;
    const double accept_tol_sym = (cfg.precision == PrecisionMode::FP32)
                                      ? 1e-4
                                      : std::min(1e-5, std::max(1e-10, std::max(cfg.tol, cfg.refinement_tol * 10.0)));
    if (!std::isfinite(rel_res) || rel_res > accept_tol_sym) return SymLdlStatus::Fallback;

    const char* label = use_fp16 ? "SymLDL_FP16" : "SymLDL";
    populate_certificate_and_timings(cluster, plan.atom_lmax, target, tmat, energy_idx,
                                     rel_res, 0.0, label, 1 + max_ref_steps, 0,
                                     0.0, elapsed_ms(t0), res_out);
    res_out.timings.precision_used = use_fp16 ? "FP16_FP64" : "FP32_IR";
    out = std::move(res_out);
    return SymLdlStatus::Ok;
}

bool solve_sym_ldl_gpu_impl(const ClusterSpec& cluster,
                            const InitialStateSpec& init_state,
                            const TMatrixTable& tmat,
                            int energy_idx,
                            const RTRPlan& plan,
                            const SolverConfig& cfg,
                            const std::vector<c64>* warm_guess,
                            SolverOutput& out) {
    (void)warm_guess;
    if (!is_available_impl()) return false;
    if (cfg.device == DeviceMode::CPU) return false;
    if (cfg.formulation == Formulation::Reciprocity) return false;
    const auto sym_mode = static_cast<TMatrixSymmetry>(tmat.tmatrix_symmetry);
    if (sym_mode == TMatrixSymmetry::None) {
        out.timings.fallback_reason = "tmatrix_symmetry_none";
        return false;
    }
    if (sym_mode == TMatrixSymmetry::ReciprocalKramers) {
        out.timings.fallback_reason = "tmatrix_symmetry_kramers";
        return false;
    }
    if (sym_mode != TMatrixSymmetry::Auto && sym_mode != TMatrixSymmetry::ReciprocalOrbital) {
        out.timings.fallback_reason = "tmatrix_symmetry_unsupported";
        return false;
    }
    if (!tmatrix_is_reciprocal(tmat, energy_idx, cfg.thermal_tmatrix)) return false;

    int n_atoms = cluster.n_atoms();
    int N = plan.n_dim;
    if (n_atoms <= 0 || N <= 0) return false;
    if (static_cast<int>(plan.atom_offset.size()) != n_atoms + 1 ||
        static_cast<int>(plan.atom_lmax.size()) != n_atoms) {
        return false;
    }
    if (plan.atom_offset[n_atoms] != N) return false;
    if (plan.gax_f32_overflow) {
        out.timings.fallback_reason = "fp32_hankel_overflow_fallback_cpu_fp64";
        return false;
    }
    if (cfg.device == DeviceMode::Auto && N < 128) return false;

    int q = 0;
    std::vector<c64> C0;
    build_rhs_for_plan(cluster, init_state, plan, tmat, energy_idx, C0, q);
    if (q <= 0 || static_cast<int>(C0.size()) != N * q) return false;

    if (cfg.enable_reflection_symmetry) {
        std::string refl_fb;
        if (solve_reflection_sectors_gpu_impl(
                cluster, &plan, nullptr, tmat, energy_idx, C0.data(), q, cfg, false, out, &refl_fb)) {
            return true;
        }
        if (!refl_fb.empty() && out.timings.fallback_reason.empty()) {
            out.timings.fallback_reason = refl_fb;
        }
    }

    std::vector<DevC64> t_diag = build_t_diag(cluster, plan, tmat, energy_idx, cfg.thermal_tmatrix);
    if (static_cast<int>(t_diag.size()) != N) return false;

    // Build m-independent Lambda = sqrt(t_{a,l}) and parity involution P_tilde_{(a,l,m),(a,l,-m)} = (-1)^m
    std::vector<DevC64> h_lam64(N);
    std::vector<int> h_partner(N);
    std::vector<float> h_parity(N);
    for (int a = 0; a < n_atoms; ++a) {
        int off_a = plan.atom_offset[a];
        int la = plan.atom_lmax[a];
        if (la < 0) return false;
        int n_ch = n_channels(la);
        if (off_a + n_ch > N) return false;
        for (int L = 0; L < n_ch; ++L) {
            int l = 0, m = 0;
            L_to_lm(L, l, m);
            c64 tval(t_diag[off_a + L].re, t_diag[off_a + L].im);
            c64 s = std::sqrt(tval);
            h_lam64[off_a + L] = DevC64(s.real(), s.imag());
            h_partner[off_a + L] = off_a + lm_to_L(l, -m);
            h_parity[off_a + L] = (m & 1) ? -1.0f : 1.0f;
        }
    }

    // Partition atoms into static whole-atom panels (never splitting an atom or (l,m)/(l,-m) pair)
    int target_nb = (N >= 2048) ? 256 : 128;
    std::vector<int> pan_start, pan_size, col_to_pan(N, 0);
    std::vector<size_t> pan_off, d_block_off;
    size_t packed_elems = 0, d_blocks_elems = 0;
    int max_pb = 0;
    for (int a = 0; a < n_atoms; ) {
        int start = plan.atom_offset[a];
        int sz = n_channels(plan.atom_lmax[a]);
        ++a;
        while (a < n_atoms) {
            int s_next = n_channels(plan.atom_lmax[a]);
            if (sz + s_next > target_nb) break;
            sz += s_next;
            ++a;
        }
        int pan_id = static_cast<int>(pan_start.size());
        pan_start.push_back(start);
        pan_size.push_back(sz);
        pan_off.push_back(packed_elems);
        d_block_off.push_back(d_blocks_elems);
        packed_elems += static_cast<size_t>(N - start) * sz;
        d_blocks_elems += static_cast<size_t>(sz) * sz;
        max_pb = std::max(max_pb, sz);
        for (int c = start; c < start + sz; ++c) col_to_pan[c] = pan_id;
    }

    std::vector<double> col_scales;
    double max_col_scale = 0.0;
    std::vector<c64> C0_scaled, warm_unused;
    normalize_rhs_columns_host(N, q, C0.data(), nullptr, col_scales, max_col_scale, C0_scaled, warm_unused);

    if (cfg.precision == PrecisionMode::FP16_FP64) {
        bool ok = solve_sym_ldl_gpu_typed<__half2>(
                      cluster, plan, tmat, energy_idx, t_diag, h_lam64, h_partner, h_parity,
                      pan_start, pan_size, pan_off, col_to_pan, d_block_off,
                      packed_elems, d_blocks_elems, max_pb, C0_scaled.data(), q, cfg, out) == SymLdlStatus::Ok;
        if (ok) {
            restore_solution_column_scales_host(N, q, col_scales, out.C_total);
            out.C_direct.assign(C0.begin(), C0.end());
            validate_gpu_solver_output_finite(out);
            out.timings.device_used = "GPU";
            out.timings.precision_used = "FP16_FP64";
        } else {
            out.timings.fallback_reason = "symldl_gpu_failed";
        }
        return ok;
    }
    SymLdlStatus st = solve_sym_ldl_gpu_typed<DevC32>(
        cluster, plan, tmat, energy_idx, t_diag, h_lam64, h_partner, h_parity,
        pan_start, pan_size, pan_off, col_to_pan, d_block_off,
        packed_elems, d_blocks_elems, max_pb, C0_scaled.data(), q, cfg, out);
    if (st == SymLdlStatus::Ok) {
        restore_solution_column_scales_host(N, q, col_scales, out.C_total);
        out.C_direct.assign(C0.begin(), C0.end());
        validate_gpu_solver_output_finite(out);
        out.timings.device_used = "GPU";
        out.timings.precision_used = "FP32_IR";
        if (cfg.precision == PrecisionMode::FP64) {
            out.timings.fallback_reason = "no_gpu_fp64_symldl";
        }
        return true;
    }
    if (st != SymLdlStatus::OutOfVram) {
        out.timings.fallback_reason = "symldl_gpu_failed";
        return false;
    }
    bool ok = solve_sym_ldl_gpu_typed<__half2>(
                  cluster, plan, tmat, energy_idx, t_diag, h_lam64, h_partner, h_parity,
                  pan_start, pan_size, pan_off, col_to_pan, d_block_off,
                  packed_elems, d_blocks_elems, max_pb, C0_scaled.data(), q, cfg, out) == SymLdlStatus::Ok;
    if (ok) {
        restore_solution_column_scales_host(N, q, col_scales, out.C_total);
        out.C_direct.assign(C0.begin(), C0.end());
        validate_gpu_solver_output_finite(out);
        out.timings.device_used = "GPU";
        out.timings.precision_used = "FP16_FP64";
        out.timings.fallback_reason = (cfg.precision == PrecisionMode::FP64)
                                          ? "no_gpu_fp64_symldl;symldl_fp32_oom"
                                          : "symldl_fp32_oom";
    } else {
        out.timings.fallback_reason = "gpu_vram_insufficient";
    }
    return ok;
}

bool solve_ms_gpu_impl(const ClusterSpec& cluster,
                       const InitialStateSpec& init_state,
                       const TMatrixTable& tmat,
                       int energy_idx,
                       const RTRPlan& plan,
                       const SolverConfig& cfg,
                       const std::vector<c64>* warm_guess,
                       SolverOutput& out) {
    if (cfg.formulation == Formulation::Reciprocity) return false;
    int q = 0;
    std::vector<c64> C0;
    build_rhs_for_plan(cluster, init_state, plan, tmat, energy_idx, C0, q);
    std::vector<DevC64> t_diag = build_t_diag(cluster, plan, tmat, energy_idx, cfg.thermal_tmatrix);
    GpuPropTarget target{plan, nullptr, &cluster, false};
    int em = resolve_active_emitter(cluster, init_state);
    return solve_ms_target_gpu_impl(
        cluster, plan.atom_lmax, target, tmat, energy_idx, t_diag, C0.data(), q, em, cfg, warm_guess, out);
}

bool solve_ms_fmm_gpu_impl(const ClusterSpec& cluster,
                           const InitialStateSpec& init_state,
                           const TMatrixTable& tmat,
                           int energy_idx,
                           const FmmPlan& fmm_plan,
                           const SolverConfig& cfg,
                           const std::vector<c64>* warm_guess,
                           SolverOutput& out) {
    if (cfg.formulation == Formulation::Reciprocity) return false;
    RTRPlan empty_near;
    const RTRPlan* near_ptr = fmm_plan.near_plan.get();
    if (near_ptr == nullptr) {
        empty_near.n_atoms = fmm_plan.n_atoms;
        empty_near.n_dim = fmm_plan.n_dim;
        empty_near.atom_lmax = fmm_plan.atom_lmax;
        empty_near.atom_offset = fmm_plan.atom_offset;
        empty_near.max_lmax = fmm_plan.max_lmax;
        empty_near.max_n_ch = n_channels(fmm_plan.max_lmax);
        near_ptr = &empty_near;
    }

    int q = 0;
    std::vector<c64> C0;
    build_rhs_for_plan(cluster, init_state, *near_ptr, tmat, energy_idx, C0, q);
    std::vector<DevC64> t_diag = build_t_diag(cluster, *near_ptr, tmat, energy_idx, cfg.thermal_tmatrix);
    GpuPropTarget target{*near_ptr, &fmm_plan, &cluster, false};
    int em = resolve_active_emitter(cluster, init_state);
    return solve_ms_target_gpu_impl(
        cluster, fmm_plan.atom_lmax, target, tmat, energy_idx, t_diag, C0.data(), q, em, cfg, warm_guess, out);
}

bool solve_ms_reciprocity_gpu_impl(const ClusterSpec& cluster,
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
                                   SolverOutput& out) {
    if (P_rhs == nullptr || m_det <= 0) return false;
    int n_at = cluster.n_atoms();
    if (n_at <= 0) return false;
    int N = (static_cast<int>(atom_offset.size()) == n_at + 1) ? atom_offset[n_at] : rtr_plan.n_dim;
    if (N <= 0) return false;

    RTRPlan empty_near;
    const RTRPlan* near_ptr = nullptr;
    if (fmm_plan != nullptr) {
        if (fmm_plan->near_plan != nullptr) {
            near_ptr = fmm_plan->near_plan.get();
        } else {
            empty_near.n_atoms = n_at;
            empty_near.n_dim = N;
            empty_near.atom_lmax = atom_lmax;
            empty_near.atom_offset = atom_offset;
            empty_near.max_lmax = fmm_plan->max_lmax;
            empty_near.max_n_ch = n_channels(fmm_plan->max_lmax);
            near_ptr = &empty_near;
        }
    } else {
        near_ptr = &rtr_plan;
    }

    std::vector<DevC64> t_diag(N, DevC64(0.0, 0.0));
    for (int a = 0; a < n_at; ++a) {
        int lmax_a = (a < static_cast<int>(atom_lmax.size())) ? atom_lmax[a] : cluster.atom_lmax(a);
        int l_lim = std::min(lmax_a, tmat.l_max);
        int base = (a < static_cast<int>(atom_offset.size())) ? atom_offset[a] : near_ptr->atom_offset[a];
        for (int l = 0; l <= l_lim; ++l) {
            DevC64 dtl = to_dev64(tmat.t_for_atom(energy_idx, a, l, cfg.thermal_tmatrix));
            for (int m = -l; m <= l; ++m) {
                t_diag[base + lm_to_L(l, m)] = dtl;
            }
        }
    }

    GpuPropTarget target{*near_ptr, fmm_plan, &cluster, true};
    return solve_ms_target_gpu_impl(
        cluster, atom_lmax, target, tmat, energy_idx, t_diag, P_rhs, m_det,
        std::clamp(anchor_atom, 0, n_at - 1), cfg, warm_guess, out);
}

// ============================================================================
// 3b. Zero-Copy Device T-Matrix Bridge (v0.2.1 Taris v2)
// ============================================================================
int check_device_ptr_on_active_gpu(const void* ptr,
                                   int cur_dev,
                                   int expected_device_id) noexcept {
    if (ptr == nullptr) return 0;
    cudaPointerAttributes attr{};
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return 3;
    }
    if (attr.type == cudaMemoryTypeDevice) {
        if (attr.device != cur_dev || (expected_device_id >= 0 && attr.device != expected_device_id)) {
            return 92;
        }
        return 0;
    }
    if (attr.type == cudaMemoryTypeManaged) {
        return 0;
    }
    return 3;
}

int validate_device_tmat_ptrs_impl(int expected_device_id,
                                   const void* d_k_eff,
                                   const void* d_t_plus,
                                   const void* d_t_minus) noexcept {
    if (!is_available_impl()) return 90;
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        cudaGetLastError();
        return 90;
    }
    if (expected_device_id != cur_dev) {
        return 92;
    }
    int rc = check_device_ptr_on_active_gpu(d_k_eff, cur_dev, expected_device_id);
    if (rc != 0) return rc;
    rc = check_device_ptr_on_active_gpu(d_t_plus, cur_dev, expected_device_id);
    if (rc != 0) return rc;
    rc = check_device_ptr_on_active_gpu(d_t_minus, cur_dev, expected_device_id);
    if (rc != 0) return rc;
    return 0;
}

__global__ void k_convert_edac_tmat_to_korringa(int n_elems,
                                                const DevC64* __restrict__ d_in,
                                                DevC64* __restrict__ d_out) {
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < n_elems) {
        DevC64 z = d_in[idx];
        // Taris stores EDAC t = exp(i*delta)*sin(delta); korringa uses t = i * t_edac.
        d_out[idx] = DevC64(-z.im, z.re);
    }
}

int solve_device_tmat_gpu_impl(const ClusterSpec& cluster,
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
                               SolverOutput& out) {
    const int n_atoms = cluster.n_atoms();
    if (n_atoms <= 0 || n_energies <= 0 || energy_idx < 0 || energy_idx >= n_energies ||
        n_proto <= 0 || n_lmax_stride <= 0) {
        return 1;
    }
    if (d_k_eff == nullptr || d_t_plus == nullptr) {
        return 2;
    }
    int vrc = validate_device_tmat_ptrs_impl(expected_device_id, d_k_eff, d_t_plus, d_t_minus);
    if (vrc != 0) return vrc;

    vrc = check_device_ptr_on_active_gpu(d_lmax_used, expected_device_id, expected_device_id);
    if (vrc != 0) return vrc;
    vrc = check_device_ptr_on_active_gpu(d_atom_to_proto, expected_device_id, expected_device_id);
    if (vrc != 0) return vrc;

    if (cfg.device == DeviceMode::CPU) {
        return 4;
    }

    try {
        const size_t n_t_elems = static_cast<size_t>(n_proto) * static_cast<size_t>(n_lmax_stride);
        auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
        const size_t off_k = 0;
        const size_t off_t_edac = align256(off_k + sizeof(DevC64));
        const size_t off_t_korr = align256(off_t_edac + n_t_elems * sizeof(DevC64));
        const size_t off_lmax = align256(off_t_korr + n_t_elems * sizeof(DevC64));
        const size_t off_a2p = align256(off_lmax + (d_lmax_used ? static_cast<size_t>(n_proto) * sizeof(int) : 0ULL));
        const size_t total_stage_bytes =
            align256(off_a2p + (d_atom_to_proto ? static_cast<size_t>(n_atoms) * sizeof(int) : 0ULL));

        DevC64 h_k_bohr(0.0, 0.0);
        std::vector<DevC64> h_t_korr(n_t_elems);
        std::vector<int> h_lmax_used(d_lmax_used ? n_proto : 0, 0);
        std::vector<int> h_a2p(n_atoms, 0);

        {
            DeviceBuf<uint8_t> d_stage_own;
            auto& pool = CudaWorkspacePool::instance();
            std::unique_lock<std::mutex> lk(pool.mtx);
            cudaStream_t stream = pool.get_stream();
            uint8_t* d_base = nullptr;
            if (cuda_memory_pool_enabled()) {
                d_base = pool.ensure_pot_bytes(total_stage_bytes);
            } else {
                lk.unlock();
                d_stage_own.alloc(total_stage_bytes);
                d_base = d_stage_own.ptr;
            }

            const DevC64* src_k = static_cast<const DevC64*>(d_k_eff) + energy_idx;
            const DevC64* src_t = static_cast<const DevC64*>(d_t_plus) +
                                  static_cast<size_t>(energy_idx) * n_t_elems;

            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                d_base + off_k, src_k, sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                d_base + off_t_edac, src_t, n_t_elems * sizeof(DevC64), cudaMemcpyDeviceToDevice, stream));
            if (d_lmax_used != nullptr) {
                const int* src_lmax = d_lmax_used + static_cast<size_t>(energy_idx) * n_proto;
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                    d_base + off_lmax, src_lmax, static_cast<size_t>(n_proto) * sizeof(int),
                    cudaMemcpyDeviceToDevice, stream));
            }
            if (d_atom_to_proto != nullptr) {
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                    d_base + off_a2p, d_atom_to_proto, static_cast<size_t>(n_atoms) * sizeof(int),
                    cudaMemcpyDeviceToDevice, stream));
            }

            const int n_elems_i = static_cast<int>(n_t_elems);
            const int blocks = (n_elems_i + kBlock1D - 1) / kBlock1D;
            k_convert_edac_tmat_to_korringa<<<blocks, kBlock1D, 0, stream>>>(
                n_elems_i,
                reinterpret_cast<const DevC64*>(d_base + off_t_edac),
                reinterpret_cast<DevC64*>(d_base + off_t_korr));
            KORRINGA_CUDA_CHECK_LAST();

            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                &h_k_bohr, d_base + off_k, sizeof(DevC64), cudaMemcpyDeviceToHost, stream));
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                h_t_korr.data(), d_base + off_t_korr, n_t_elems * sizeof(DevC64),
                cudaMemcpyDeviceToHost, stream));
            if (d_lmax_used != nullptr) {
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                    h_lmax_used.data(), d_base + off_lmax, static_cast<size_t>(n_proto) * sizeof(int),
                    cudaMemcpyDeviceToHost, stream));
            }
            if (d_atom_to_proto != nullptr) {
                KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                    h_a2p.data(), d_base + off_a2p, static_cast<size_t>(n_atoms) * sizeof(int),
                    cudaMemcpyDeviceToHost, stream));
            }
            KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // Convert Taris k_eff (Bohr^-1, exp(+i*k*r)) -> korringa k_tilde (Angstrom^-1)
        const c64 k_tilde(h_k_bohr.re / korringa::BOHR_A, h_k_bohr.im / korringa::BOHR_A);
        if (!std::isfinite(k_tilde.real()) || !std::isfinite(k_tilde.imag()) || std::abs(k_tilde) < 1e-12) {
            return 1;
        }
        for (size_t i = 0; i < n_t_elems; ++i) {
            if (!std::isfinite(h_t_korr[i].re) || !std::isfinite(h_t_korr[i].im)) {
                return 1;
            }
        }

        if (d_atom_to_proto != nullptr) {
            for (int a = 0; a < n_atoms; ++a) {
                if (h_a2p[a] < 0 || h_a2p[a] >= n_proto) return 1;
            }
        } else {
            for (int a = 0; a < n_atoms; ++a) {
                if (n_proto == n_atoms) {
                    h_a2p[a] = a;
                } else if (n_proto == 1) {
                    h_a2p[a] = 0;
                } else {
                    int p = cluster.atoms[a].species_id;
                    if (p < 0 || p >= n_proto) return 1;
                    h_a2p[a] = p;
                }
            }
        }

        TMatrixTable tmat;
        tmat.n_types = n_proto;
        tmat.l_max = n_lmax_stride - 1;
        tmat.v_mt0_eV = 0.0;
        tmat.v0_eV = v0_eV;
        tmat.v0_per_energy_eV = {v0_eV};
        const double E_eff_eV = HBAR2_2ME * (k_tilde.real() * k_tilde.real());
        tmat.energies_ext_eV = {std::max(0.1, E_eff_eV - v0_eV)};
        tmat.k_tilde = {k_tilde};
        const double imfp_eff = (imfp_A > 0.0 && imfp_A < 1e29)
                                    ? imfp_A
                                    : ((k_tilde.imag() > 1e-15) ? (0.5 / k_tilde.imag()) : 1e30);
        tmat.imfp_A = {imfp_eff};
        tmat.atom_to_type = std::move(h_a2p);
        tmat.has_radial = false;
        tmat.t_bare.resize(n_t_elems);
        for (size_t i = 0; i < n_t_elems; ++i) {
            tmat.t_bare[i] = c64(h_t_korr[i].re, h_t_korr[i].im);
        }
        tmat.t_thermal = tmat.t_bare;

        if (d_lmax_used != nullptr) {
            tmat.per_atom_lmax.resize(n_atoms);
            for (int a = 0; a < n_atoms; ++a) {
                const int p = tmat.atom_to_type[a];
                const int lu = std::clamp(h_lmax_used[p], 0, tmat.l_max);
                tmat.per_atom_lmax[a] = std::min(cluster.atom_lmax(a), lu);
            }
        }

        PropagatorConfig prop_cfg;
        prop_cfg.device = DeviceMode::GPU;
        auto plan = build_rtr_plan(cluster, k_tilde, prop_cfg, &tmat, 0, nullptr);

        SolverConfig eff_cfg = cfg;
        eff_cfg.device = DeviceMode::GPU;
        eff_cfg.formulation = Formulation::Forward;

        bool solved = false;
        if (eff_cfg.method == SolverMethod::SymLDL) {
            solved = solve_sym_ldl_gpu_impl(cluster, init_state, tmat, 0, *plan, eff_cfg, nullptr, out);
            if (!solved) {
                eff_cfg.method = SolverMethod::DenseLU;
            }
        }
        if (!solved) {
            int q = 0;
            std::vector<c64> C0;
            build_rhs_for_plan(cluster, init_state, *plan, tmat, 0, C0, q);
            if (eff_cfg.method == SolverMethod::Auto && plan->n_dim < 256 && q >= 8) {
                eff_cfg.method = SolverMethod::DenseLU;
            }
            std::vector<DevC64> t_diag = build_t_diag(cluster, *plan, tmat, 0, eff_cfg.thermal_tmatrix);
            GpuPropTarget target{*plan, nullptr, &cluster, false};
            int em = resolve_active_emitter(cluster, init_state);
            solved = solve_ms_target_gpu_impl(
                cluster, plan->atom_lmax, target, tmat, 0, t_diag, C0.data(), q, em, eff_cfg, nullptr, out);
            if (!solved && cfg.device == DeviceMode::Auto) {
                out = solve_ms_forward(cluster, init_state, em, tmat, 0, *plan, cfg, nullptr, nullptr);
                solved = true;
            }
        }
        return solved ? 0 : 5;
    } catch (...) {
        cudaGetLastError();
        return 5;
    }
}

// ============================================================================
// 4. GPU Far-Field Post-Processing (Forward + Coherent LCAO + Snell)
// ============================================================================
constexpr int kPostBlockSize = 128;

struct DipoleGauntCache {
    int8_t p_val[7 * 42];
    double g_pref[7 * 42];
};

DipoleGauntCache build_dipole_gaunt_cache(int l_c) {
    DipoleGauntCache tab{};
    int n_mi = 2 * l_c + 1;
    int q_rhs = dipole_rhs_count(l_c);
    double pref = std::sqrt(FOUR_PI / 3.0);
    for (int im = 0; im < n_mi; ++im) {
        int m_i = im - l_c;
        for (int nu = 0; nu < q_rhs; ++nu) {
            int l_f = 0, m_f = 0;
            dipole_col_to_lm(l_c, nu, l_f, m_f);
            int p = m_f - m_i;
            int slot = im * q_rhs + nu;
            if (p >= -1 && p <= 1) {
                tab.p_val[slot] = static_cast<int8_t>(p);
                tab.g_pref[slot] = pref * math::gaunt_coeff(l_f, m_f, l_c, m_i, 1, p);
            } else {
                tab.p_val[slot] = 99;
                tab.g_pref[slot] = 0.0;
            }
        }
    }
    return tab;
}

__device__ inline void compute_pol_vectors_dev(const PostConfig& cfg, DevC64 pv0, DevC64 pv1,
                                               DevC64 pv2, double theta_ext_rad,
                                               double phi_ext_rad, DevC64 eps1[3],
                                               DevC64 eps2[3], int& n_pol) {
    if (cfg.pol_mode == PolarizationMode::FixedLinear) {
        n_pol = 1;
        if (cfg.use_pol_vec) {
            eps1[0] = pv0;
            eps1[1] = pv1;
            eps1[2] = pv2;
        } else {
            double tp = cfg.pol_theta_deg * DEG2RAD;
            double pp = cfg.pol_phi_deg * DEG2RAD;
            eps1[0] = DevC64(::sin(tp) * ::cos(pp), 0.0);
            eps1[1] = DevC64(::sin(tp) * ::sin(pp), 0.0);
            eps1[2] = DevC64(::cos(tp), 0.0);
        }
        return;
    }

    double tL = cfg.light_theta_deg * DEG2RAD;
    double pL = cfg.light_phi_deg * DEG2RAD;
    double stL = ::sin(tL), ctL = ::cos(tL);
    double spL = ::sin(pL), cpL = ::cos(pL);
    double ep_lab[3] = {ctL * cpL, ctL * spL, -stL};
    double es_lab[3] = {-spL, cpL, 0.0};

    double st = ::sin(theta_ext_rad), ct = ::cos(theta_ext_rad);
    double sp = ::sin(phi_ext_rad), cp = ::cos(phi_ext_rad);
    auto rot = [&](const double v[3], double o[3]) {
        double vx = ct * v[0] + st * v[2];
        double vy = v[1];
        double vz = -st * v[0] + ct * v[2];
        o[0] = cp * vx - sp * vy;
        o[1] = sp * vx + cp * vy;
        o[2] = vz;
    };
    double ep_cr[3], es_cr[3];
    if (cfg.fixed_crystal) {
        // Fixed-crystal / moving-analyzer frame (EDAC `fixed cluster` convention)
        for (int i = 0; i < 3; ++i) {
            ep_cr[i] = ep_lab[i];
            es_cr[i] = es_lab[i];
        }
    } else {
        rot(ep_lab, ep_cr);
        rot(es_lab, es_cr);
    }

    if (cfg.pol_mode == PolarizationMode::GoniometerLinear) {
        n_pol = 1;
        double a = cfg.light_pol_alpha_deg * DEG2RAD;
        double ca = ::cos(a), sa = ::sin(a);
        for (int i = 0; i < 3; ++i) eps1[i] = DevC64(ca * ep_cr[i] + sa * es_cr[i], 0.0);
    } else if (cfg.pol_mode == PolarizationMode::Unpolarized) {
        n_pol = 2;
        for (int i = 0; i < 3; ++i) {
            eps1[i] = DevC64(ep_cr[i], 0.0);
            eps2[i] = DevC64(es_cr[i], 0.0);
        }
    } else if (cfg.pol_mode == PolarizationMode::CircularPlus) {
        n_pol = 1;
        constexpr double inv_rt2 = 0.70710678118654752440;
        for (int i = 0; i < 3; ++i) eps1[i] = DevC64(inv_rt2 * ep_cr[i], inv_rt2 * es_cr[i]);
    } else {
        n_pol = 1;
        constexpr double inv_rt2 = 0.70710678118654752440;
        for (int i = 0; i < 3; ++i) eps1[i] = DevC64(inv_rt2 * ep_cr[i], -inv_rt2 * es_cr[i]);
    }
}

__device__ inline bool compute_snell_dev(double theta_ext_rad, double E_ext_eV,
                                         double V0_eV, double& sin_int, double& cos_int) {
    if (E_ext_eV <= 0.0 || (E_ext_eV + V0_eV) <= 0.0) {
        sin_int = 0.0; cos_int = 0.0; return false;
    }
    if (::cos(theta_ext_rad) <= 0.0) {
        sin_int = 0.0; cos_int = 0.0; return false;
    }
    double ratio = ::sqrt(E_ext_eV / (E_ext_eV + V0_eV));
    double s_int = ratio * ::sin(theta_ext_rad);
    if (::fabs(s_int) >= 1.0 - 1e-12) {
        sin_int = (s_int >= 0.0) ? 1.0 : -1.0; cos_int = 0.0; return false;
    }
    sin_int = s_int;
    cos_int = ::sqrt(1.0 - s_int * s_int);
    return true;
}

__device__ inline DevC64 warp_reduce_c64(DevC64 val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val.re += __shfl_down_sync(0xffffffffU, val.re, offset);
        val.im += __shfl_down_sync(0xffffffffU, val.im, offset);
    }
    return val;
}

__global__ void k_gpu_post_forward(int n_angles,
                                   int n_atoms,
                                   int max_lmax,
                                   int max_n_ch,
                                   int q_rhs,
                                   int l_c,
                                   int emitter_idx,
                                   bool cartesian_mode,
                                   double E_ext_eV,
                                   double V0_eV,
                                   double k_r,
                                   double inv_2imfp,
                                   double z_surf,
                                   bool farfield_dw,
                                   bool store_amps,
                                   DevC64 rad_minus,
                                   DevC64 rad_plus,
                                   DevC64 pv0,
                                   DevC64 pv1,
                                   DevC64 pv2,
                                   PostConfig cfg,
                                   DipoleGauntCache dip_cache,
                                   const double* __restrict__ d_theta_ext_deg,
                                   const double* __restrict__ d_phi_ext_deg,
                                   const double* __restrict__ d_ax,
                                   const double* __restrict__ d_ay,
                                   const double* __restrict__ d_az,
                                   const int* __restrict__ d_atom_off,
                                   const int* __restrict__ d_atom_lmax,
                                   const double* __restrict__ d_atom_u2,
                                   const DevC64* __restrict__ d_C_total,
                                   const DevC64* __restrict__ d_C_direct,
                                   double* __restrict__ d_I,
                                   double* __restrict__ d_I0,
                                   double* __restrict__ d_chi,
                                   uint8_t* __restrict__ d_valid,
                                   DevC64* __restrict__ d_amps) {
    int p = blockIdx.x;
    if (p >= n_angles) return;

    constexpr int kAtomTile = 256;
    constexpr int kNumWarps = kPostBlockSize / 32;

    extern __shared__ unsigned char smem_raw[];
    DevC64* s_Y = reinterpret_cast<DevC64*>(smem_raw);
    DevC64* s_w = s_Y + max_n_ch;
    DevC64* s_red_tot = s_w + kAtomTile;
    DevC64* s_red_dir = s_red_tot + kNumWarps;
    DevC64* s_psi_tot = s_red_dir + kNumWarps;
    DevC64* s_psi_dir = s_psi_tot + q_rhs;

    __shared__ int s_valid;
    __shared__ double s_th_rad, s_ph_rad, s_ct_int, s_st_abs;
    __shared__ double s_kx_u, s_ky_u, s_kz_u, s_kx, s_ky, s_kz, s_ex, s_ey, s_ez;

    if (threadIdx.x == 0) {
        double th_rad = d_theta_ext_deg[p] * DEG2RAD;
        double ph_rad = d_phi_ext_deg[p] * DEG2RAD;
        double st_int = 0.0, ct_int = 0.0;
        bool ok = compute_snell_dev(th_rad, E_ext_eV, V0_eV, st_int, ct_int);
        s_valid = ok ? 1 : 0;
        s_th_rad = th_rad;
        s_ph_rad = ph_rad;
        s_ct_int = ct_int;
        s_st_abs = ::fabs(st_int);
        if (ok) {
            double sp = 0.0, cp = 0.0;
            ::sincos(ph_rad, &sp, &cp);
            s_kx_u = st_int * cp; s_ky_u = st_int * sp; s_kz_u = ct_int;
            s_kx = k_r * s_kx_u; s_ky = k_r * s_ky_u; s_kz = k_r * s_kz_u;
            s_ex = d_ax[emitter_idx]; s_ey = d_ay[emitter_idx]; s_ez = d_az[emitter_idx];
        }
    }
    __syncthreads();

    if (!s_valid) {
        if (threadIdx.x == 0) {
            d_valid[p] = 0;
            d_I[p] = 0.0; d_I0[p] = 0.0; d_chi[p] = 0.0;
            if (store_amps) {
                for (int nu = 0; nu < q_rhs; ++nu) {
                    d_amps[static_cast<size_t>(p) * q_rhs + nu] = DevC64(0.0, 0.0);
                }
            }
        }
        return;
    }

    double ct_int = s_ct_int, st_abs = s_st_abs, ph_rad = s_ph_rad;
    for (int m = threadIdx.x; m <= max_lmax; m += blockDim.x) {
        double pmm = 1.0 / ::sqrt(FOUR_PI);
        for (int i = 1; i <= m; ++i) {
            pmm *= ::sqrt(static_cast<double>(2 * i + 1) / static_cast<double>(2 * i)) * st_abs;
        }
        double sm = 0.0, cm = 0.0;
        ::sincos(static_cast<double>(m) * ph_rad, &sm, &cm);
        double cs_sign = (m & 1) ? -1.0 : 1.0;

        {
            DevC64 pm = pow_minus_i_dev(m + 1);
            s_Y[lm_to_L_dev(m, m)] = DevC64(cs_sign * pmm * cm, cs_sign * pmm * sm) * pm;
            if (m > 0) s_Y[lm_to_L_dev(m, -m)] = DevC64(pmm * cm, -pmm * sm) * pm;
        }
        if (m < max_lmax) {
            double pmp1 = ct_int * ::sqrt(static_cast<double>(2 * m + 3)) * pmm;
            DevC64 pm = pow_minus_i_dev(m + 2);
            s_Y[lm_to_L_dev(m + 1, m)] = DevC64(cs_sign * pmp1 * cm, cs_sign * pmp1 * sm) * pm;
            if (m > 0) s_Y[lm_to_L_dev(m + 1, -m)] = DevC64(pmp1 * cm, -pmp1 * sm) * pm;

            double prev2 = pmm, prev1 = pmp1;
            double m2 = static_cast<double>(m) * static_cast<double>(m);
            for (int l = m + 2; l <= max_lmax; ++l) {
                double l2 = static_cast<double>(l * l);
                double lm1_2 = static_cast<double>((l - 1) * (l - 1));
                double a_lm = ::sqrt((4.0 * l2 - 1.0) / (l2 - m2));
                double b_lm = ::sqrt((lm1_2 - m2) / (4.0 * lm1_2 - 1.0));
                double plm = a_lm * (ct_int * prev1 - b_lm * prev2);
                prev2 = prev1; prev1 = plm;
                DevC64 pml = pow_minus_i_dev(l + 1);
                s_Y[lm_to_L_dev(l, m)] = DevC64(cs_sign * plm * cm, cs_sign * plm * sm) * pml;
                if (m > 0) s_Y[lm_to_L_dev(l, -m)] = DevC64(plm * cm, -plm * sm) * pml;
            }
        }
    }
    for (int nu = threadIdx.x; nu < q_rhs; nu += blockDim.x) {
        s_psi_tot[nu] = DevC64(0.0, 0.0);
        s_psi_dir[nu] = DevC64(0.0, 0.0);
    }
    __syncthreads();

    double kx = s_kx, ky = s_ky, kz = s_kz;
    double kx_u = s_kx_u, ky_u = s_ky_u, kz_u = s_kz_u;
    double ex = s_ex, ey = s_ey, ez = s_ez;
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    bool has_C_direct = (d_C_direct != nullptr);

    constexpr int MAX_LOCAL_Q = 8;
    for (int a_base = 0; a_base < n_atoms; a_base += kAtomTile) {
        int tile_cnt = (n_atoms - a_base < kAtomTile) ? (n_atoms - a_base) : kAtomTile;
        for (int a_loc = threadIdx.x; a_loc < tile_cnt; a_loc += blockDim.x) {
            int a = a_base + a_loc;
            double xa = d_ax[a], ya = d_ay[a], za = d_az[a];
            double depth = (z_surf > za) ? (z_surf - za) : 0.0;
            double att = (inv_2imfp > 0.0) ? ::exp(-depth * inv_2imfp / ct_int) : 1.0;
            double dw = 1.0;
            if (farfield_dw && !has_C_direct && a != emitter_idx) {
                double u2 = d_atom_u2[a];
                if (u2 > 0.0) {
                    double dx = xa - ex, dy = ya - ey, dz = za - ez;
                    double r = ::sqrt(dx * dx + dy * dy + dz * dz);
                    if (r > 1e-12) {
                        double cos_je = (kx_u * dx + ky_u * dy + kz_u * dz) / r;
                        double arg = (1.0 / 3.0) * k_r * k_r * u2 * (1.0 - cos_je);
                        if (arg > 0.0) dw = ::exp(-arg);
                    }
                }
            }
            double sp_a = 0.0, cp_a = 0.0;
            ::sincos(-(kx * xa + ky * ya + kz * za), &sp_a, &cp_a);
            s_w[a_loc] = DevC64(cp_a * att * dw, sp_a * att * dw);
        }
        __syncthreads();

        for (int nu_base = 0; nu_base < q_rhs; nu_base += MAX_LOCAL_Q) {
            int nu_cnt = (q_rhs - nu_base < MAX_LOCAL_Q) ? (q_rhs - nu_base) : MAX_LOCAL_Q;
            DevC64 local_tot[MAX_LOCAL_Q], local_dir[MAX_LOCAL_Q];
            for (int k = 0; k < nu_cnt; ++k) {
                local_tot[k] = DevC64(0.0, 0.0);
                local_dir[k] = DevC64(0.0, 0.0);
            }

            for (int a_loc = warp_id; a_loc < tile_cnt; a_loc += kNumWarps) {
                int a = a_base + a_loc;
                DevC64 wa = s_w[a_loc];
                int off_a = d_atom_off[a];
                int n_ch_a = n_channels_dev(d_atom_lmax[a]);
                const DevC64* Ca = d_C_total + static_cast<size_t>(off_a) * q_rhs;

                for (int L = lane; L < n_ch_a; L += 32) {
                    DevC64 yw = wa * s_Y[L];
                    const DevC64* row = Ca + static_cast<size_t>(L) * q_rhs + nu_base;
                    for (int k = 0; k < nu_cnt; ++k) local_tot[k] += yw * row[k];
                }

                if (has_C_direct) {
                    const DevC64* Ca0 = d_C_direct + static_cast<size_t>(off_a) * q_rhs;
                    for (int L = lane; L < n_ch_a; L += 32) {
                        DevC64 yw = wa * s_Y[L];
                        const DevC64* row0 = Ca0 + static_cast<size_t>(L) * q_rhs + nu_base;
                        for (int k = 0; k < nu_cnt; ++k) local_dir[k] += yw * row0[k];
                    }
                } else if (a == emitter_idx && lane == 0 && !cartesian_mode) {
                    for (int k = 0; k < nu_cnt; ++k) {
                        int nu = nu_base + k;
                        int l_f = 0, m_f = 0;
                        if (l_c == 0) { l_f = 1; m_f = nu - 1; }
                        else {
                            int n_minus = 2 * l_c - 1;
                            if (nu < n_minus) { l_f = l_c - 1; m_f = -(l_c - 1) + nu; }
                            else { l_f = l_c + 1; m_f = -(l_c + 1) + (nu - n_minus); }
                        }
                        if (l_f <= d_atom_lmax[a]) {
                            DevC64 M_rad = (l_c >= 1 && l_f == l_c - 1) ? rad_minus : rad_plus;
                            local_dir[k] += wa * s_Y[lm_to_L_dev(l_f, m_f)] * M_rad;
                        }
                    }
                }
            }

            for (int k = 0; k < nu_cnt; ++k) {
                DevC64 wt = warp_reduce_c64(local_tot[k]);
                DevC64 wd = warp_reduce_c64(local_dir[k]);
                if (lane == 0) { s_red_tot[warp_id] = wt; s_red_dir[warp_id] = wd; }
                __syncthreads();
                if (threadIdx.x == 0) {
                    DevC64 sum_t = s_psi_tot[nu_base + k];
                    DevC64 sum_d = s_psi_dir[nu_base + k];
                    for (int w = 0; w < kNumWarps; ++w) {
                        sum_t += s_red_tot[w];
                        sum_d += s_red_dir[w];
                    }
                    s_psi_tot[nu_base + k] = sum_t;
                    s_psi_dir[nu_base + k] = sum_d;
                }
                __syncthreads();
            }
        }
    }

    if (threadIdx.x == 0) {
        DevC64 eps1[3], eps2[3];
        int n_pol = 1;
        compute_pol_vectors_dev(cfg, pv0, pv1, pv2, s_th_rad, s_ph_rad, eps1, eps2, n_pol);

        double sum_I = 0.0, sum_I0 = 0.0;
        if (cartesian_mode) {
            for (int ip = 0; ip < n_pol; ++ip) {
                const DevC64* eps = (ip == 0) ? eps1 : eps2;
                DevC64 amp = eps[0] * s_psi_tot[0] + eps[1] * s_psi_tot[1] + eps[2] * s_psi_tot[2];
                DevC64 amp0 = eps[0] * s_psi_dir[0] + eps[1] * s_psi_dir[1] + eps[2] * s_psi_dir[2];
                sum_I += norm2_dev(amp);
                sum_I0 += norm2_dev(amp0);
            }
        } else {
            constexpr double inv_rt2 = 0.70710678118654752440;
            int n_mi = 2 * l_c + 1;
            for (int ip = 0; ip < n_pol; ++ip) {
                const DevC64* eps = (ip == 0) ? eps1 : eps2;
                DevC64 e_sph[3];
                e_sph[0] = DevC64(eps[0].re - eps[1].im, eps[0].im + eps[1].re) * inv_rt2;
                e_sph[1] = eps[2];
                e_sph[2] = DevC64(-eps[0].re - eps[1].im, -eps[0].im + eps[1].re) * inv_rt2;

                for (int im = 0; im < n_mi; ++im) {
                    DevC64 amp(0.0, 0.0), amp0(0.0, 0.0);
                    int base = im * q_rhs;
                    for (int nu = 0; nu < q_rhs; ++nu) {
                        int pv = dip_cache.p_val[base + nu];
                        double gp = dip_cache.g_pref[base + nu];
                        if (pv >= -1 && pv <= 1 && gp != 0.0) {
                            DevC64 w = e_sph[pv + 1] * gp;
                            amp += w * s_psi_tot[nu];
                            amp0 += w * s_psi_dir[nu];
                        }
                    }
                    sum_I += norm2_dev(amp);
                    sum_I0 += norm2_dev(amp0);
                }
            }
        }
        double inv_npol = 1.0 / static_cast<double>(n_pol);
        double I_val = sum_I * inv_npol;
        double I0_val = sum_I0 * inv_npol;
        if (cfg.apply_snell_jacobian) {
            double cos_ext = ::cos(s_th_rad);
            double jac = (E_ext_eV > 0.0 && (E_ext_eV + V0_eV) > 0.0 && s_ct_int > 1e-15 && cos_ext > 0.0)
                             ? ((cos_ext / s_ct_int) * (E_ext_eV / (E_ext_eV + V0_eV)))
                             : 0.0;
            I_val *= jac;
            I0_val *= jac;
        }
        d_valid[p] = 1;
        d_I[p] = I_val;
        d_I0[p] = I0_val;
        d_chi[p] = (I0_val > 1e-300) ? ((I_val - I0_val) / I0_val) : 0.0;
        if (store_amps) {
            for (int nu = 0; nu < q_rhs; ++nu) {
                d_amps[static_cast<size_t>(p) * q_rhs + nu] = s_psi_tot[nu];
            }
        }
    }
}

void apply_cone_smoothing_host(const DetectorGrid& grid,
                               double cone_sigma_deg,
                               const std::vector<uint8_t>& valid,
                               std::vector<double>& intensity,
                               std::vector<double>& intensity_direct,
                               std::vector<double>& chi) {
    int n_angles = grid.size();
    if (cone_sigma_deg <= 0.0 || n_angles <= 1) return;
    double sigma_rad = cone_sigma_deg * DEG2RAD;
    double inv_2sig2 = 0.5 / (sigma_rad * sigma_rad);
    double max_gamma = std::min(PI, 5.0 * sigma_rad);
    double cos_cut = std::cos(max_gamma);
    double chord_cut = 2.0 * std::sin(0.5 * max_gamma);

    std::vector<double> ux(n_angles), uy(n_angles), uz(n_angles);
    parallel_for(0, n_angles, [&](int i) {
        double th = grid.theta_ext_deg[i] * DEG2RAD;
        double ph = grid.phi_ext_deg[i] * DEG2RAD;
        double st = std::sin(th);
        ux[i] = st * std::cos(ph);
        uy[i] = st * std::sin(ph);
        uz[i] = std::cos(th);
    }, 64);

    std::vector<double> I_sm(n_angles, 0.0), I0_sm(n_angles, 0.0);
    parallel_for(0, n_angles, [&](int i) {
        if (!valid[i]) return;
        double uxi = ux[i], uyi = uy[i], uzi = uz[i];
        double w_sum = 0.0, i_sum = 0.0, i0_sum = 0.0;
        for (int j = 0; j < n_angles; ++j) {
            if (!valid[j]) continue;
            if (std::abs(uzi - uz[j]) > chord_cut) continue;
            double dot = uxi * ux[j] + uyi * uy[j] + uzi * uz[j];
            if (dot < cos_cut) continue;
            double gamma = std::acos(std::min(1.0, dot));
            double w = std::exp(-gamma * gamma * inv_2sig2);
            w_sum += w;
            i_sum += w * intensity[j];
            i0_sum += w * intensity_direct[j];
        }
        if (w_sum > 0.0) {
            I_sm[i] = i_sum / w_sum;
            I0_sm[i] = i0_sum / w_sum;
        }
    }, 8);

    intensity.swap(I_sm);
    intensity_direct.swap(I0_sm);
    for (int i = 0; i < n_angles; ++i) {
        chi[i] = (valid[i] && intensity_direct[i] > 1e-300)
                     ? ((intensity[i] - intensity_direct[i]) / intensity_direct[i])
                     : 0.0;
    }
}

bool eval_post_forward_gpu_impl(const ClusterSpec& cluster,
                                const InitialStateSpec& init_state,
                                const TMatrixTable& tmat,
                                int energy_idx,
                                const c64* C_total,
                                int q_rhs,
                                const DetectorGrid& grid,
                                const PostConfig& cfg,
                                PostResult& out) {
    if (!tmat.has_radial) {
        throw std::invalid_argument(
            "eval_post_forward_gpu: TMatrixTable has has_radial=false (no radial dipole integrals)");
    }
    if (!is_available_impl()) return false;
    if (cfg.device == DeviceMode::CPU) return false;
    // SmoothDFT & JenningsImage 1D barrier ODEs run cleanly in CPU post.cpp
    if (cfg.barrier_model != BarrierModel::SharpSnell) return false;

    int n_atoms = cluster.n_atoms();
    int n_angles = grid.size();
    if (n_atoms <= 0 || n_angles <= 0 || C_total == nullptr) return false;
    if (cfg.device == DeviceMode::Auto && static_cast<long long>(n_angles) * n_atoms < 4096LL) {
        return false;
    }
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) return false;

    bool cartesian_mode = uses_cartesian_coherent(init_state);
    int l_c = init_state.l_core;
    int expected_q = cartesian_mode ? 3 : dipole_rhs_count(l_c);
    if (q_rhs != expected_q || q_rhs > 42) return false;

    auto t0 = std::chrono::steady_clock::now();
    out.energy_ext_eV = tmat.energies_ext_eV[energy_idx];
    out.intensity.assign(n_angles, 0.0);
    out.intensity_direct.assign(n_angles, 0.0);
    out.chi.assign(n_angles, 0.0);
    if (cfg.store_detector_amps) {
        out.detector_amps.assign(static_cast<size_t>(n_angles) * q_rhs, c64(0.0, 0.0));
    }

    double E_ext_eV = tmat.energies_ext_eV[energy_idx];
    double V0_eV = tmat.effective_v0(energy_idx) - tmat.v_mt0_eV;
    c64 k_tilde = tmat.k_tilde[energy_idx];
    double k_r = k_tilde.real();
    double imfp_A = (energy_idx < static_cast<int>(tmat.imfp_A.size())) ? tmat.imfp_A[energy_idx] : -1.0;
    double inv_2imfp = (imfp_A > 0.0 && imfp_A < 1e29) ? (1.0 / (2.0 * imfp_A))
                                                       : std::max(0.0, k_tilde.imag());

    std::vector<int> atom_lmax(n_atoms), atom_off(n_atoms + 1, 0);
    int max_lmax = 0;
    std::vector<double> ax(n_atoms), ay(n_atoms), az(n_atoms), atom_u2(n_atoms, 0.0);
    for (int a = 0; a < n_atoms; ++a) {
        int la = !tmat.per_atom_lmax.empty()
                     ? std::min(cluster.atom_lmax(a), tmat.atom_effective_lmax(energy_idx, a, n_atoms))
                     : cluster.atom_lmax(a);
        atom_lmax[a] = la;
        atom_off[a + 1] = atom_off[a] + n_channels(la);
        max_lmax = std::max(max_lmax, la);
        ax[a] = cluster.atoms[a].x;
        ay[a] = cluster.atoms[a].y;
        az[a] = cluster.atoms[a].z;
        if (cfg.farfield_dw) {
            if (cluster.atoms[a].u2_3d_A2 >= 0.0) {
                atom_u2[a] = cluster.atoms[a].u2_3d_A2;
            } else if (a < static_cast<int>(tmat.atom_to_type.size())) {
                int tp = tmat.atom_to_type[a];
                if (tp >= 0 && tp < static_cast<int>(tmat.u2_3d_A2.size())) atom_u2[a] = tmat.u2_3d_A2[tp];
            }
        }
    }
    int total_N = atom_off.back();
    int max_n_ch = n_channels(max_lmax);

    // For coherent multi-center initial states, construct C_direct explicitly so direct wave I_0 matches exactly
    std::vector<c64> h_C_direct;
    const c64* C_direct_ptr = nullptr;
    if (init_state.is_coherent_multicenter()) {
        RTRPlan dummy_plan;
        dummy_plan.n_atoms = n_atoms;
        dummy_plan.n_dim = total_N;
        dummy_plan.atom_lmax = atom_lmax;
        dummy_plan.atom_offset = atom_off;
        int q_chk = 0;
        build_rhs_for_plan(cluster, init_state, dummy_plan, tmat, energy_idx, h_C_direct, q_chk);
        C_direct_ptr = h_C_direct.data();
    }

    int emitter_idx = resolve_active_emitter(cluster, init_state);
    DevC64 rad_minus(0.0, 0.0), rad_plus(1.0, 0.0);
    if (energy_idx < static_cast<int>(tmat.radial_dipole_minus.size())) {
        rad_minus = to_dev64(tmat.radial_dipole_minus[energy_idx]);
    } else if (l_c > 0) {
        rad_minus = DevC64(1.0, 0.0);
    }
    if (energy_idx < static_cast<int>(tmat.radial_dipole_plus.size())) {
        rad_plus = to_dev64(tmat.radial_dipole_plus[energy_idx]);
    }

    auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
    size_t sz_C = static_cast<size_t>(total_N) * q_rhs;
    size_t sz_at_d = static_cast<size_t>(n_atoms) * sizeof(double);

    // Atom-static device layout (uploaded once prior to tiled angle loop)
    size_t off_ax = 0;
    size_t off_ay = align256(off_ax + sz_at_d);
    size_t off_az = align256(off_ay + sz_at_d);
    size_t off_u2 = align256(off_az + sz_at_d);
    size_t off_aoff = align256(off_u2 + sz_at_d);
    size_t off_almax = align256(off_aoff + static_cast<size_t>(n_atoms + 1) * sizeof(int));
    size_t off_C = align256(off_almax + static_cast<size_t>(n_atoms) * sizeof(int));
    size_t off_Cdir = align256(off_C + sz_C * sizeof(DevC64));
    size_t static_bytes = align256(off_Cdir + (C_direct_ptr ? sz_C * sizeof(DevC64) : 0));

    // Adaptive 8 MiB angle-tile staging budget
    constexpr size_t kAngleTileBudgetBytes = 8ULL * 1024ULL * 1024ULL;
    const size_t per_angle_bytes =
        5ULL * sizeof(double) + sizeof(uint8_t) +
        (cfg.store_detector_amps ? static_cast<size_t>(q_rhs) * sizeof(DevC64) : 0ULL);
    constexpr size_t kTileAlignPad = 7ULL * 256ULL;
    const size_t usable_tile_bytes =
        (kAngleTileBudgetBytes > kTileAlignPad) ? (kAngleTileBudgetBytes - kTileAlignPad) : kAngleTileBudgetBytes;
    const int chunk_angles = std::max(
        1, std::min(n_angles, static_cast<int>(usable_tile_bytes / std::max<size_t>(1, per_angle_bytes))));

    size_t sz_ang_tile = static_cast<size_t>(chunk_angles) * sizeof(double);
    size_t off_th = static_bytes;
    size_t off_ph = align256(off_th + sz_ang_tile);
    size_t off_I = align256(off_ph + sz_ang_tile);
    size_t off_I0 = align256(off_I + sz_ang_tile);
    size_t off_chi = align256(off_I0 + sz_ang_tile);
    size_t off_val = align256(off_chi + sz_ang_tile);
    size_t off_amps = align256(off_val + static_cast<size_t>(chunk_angles) * sizeof(uint8_t));
    size_t total_bytes = align256(
        off_amps + (cfg.store_detector_amps
                        ? static_cast<size_t>(chunk_angles) * q_rhs * sizeof(DevC64)
                        : 0));

    DeviceBuf<uint8_t> d_post_own;
    auto& pool = CudaWorkspacePool::instance();
    std::unique_lock<std::mutex> lk(pool.mtx);
    cudaStream_t stream = pool.get_stream();
    uint8_t* d_base = nullptr;
    if (cuda_memory_pool_enabled()) {
        d_base = pool.ensure_post_bytes(total_bytes);
    } else {
        lk.unlock();
        d_post_own.alloc(total_bytes);
        d_base = d_post_own.ptr;
    }

    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_ax, ax.data(), sz_at_d, cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_ay, ay.data(), sz_at_d, cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_az, az.data(), sz_at_d, cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_u2, atom_u2.data(), sz_at_d, cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_aoff, atom_off.data(), (n_atoms + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_almax, atom_lmax.data(), n_atoms * sizeof(int), cudaMemcpyHostToDevice, stream));
    KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_C, C_total, sz_C * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
    if (C_direct_ptr) {
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_Cdir, C_direct_ptr, sz_C * sizeof(DevC64), cudaMemcpyHostToDevice, stream));
    }

    constexpr int kAtomTile = 256;
    constexpr int kNumWarps = kPostBlockSize / 32;
    size_t smem_bytes =
        (static_cast<size_t>(max_n_ch) + kAtomTile + 2 * kNumWarps + 2 * q_rhs) * sizeof(DevC64);
    DipoleGauntCache dip_cache = cartesian_mode ? DipoleGauntCache{} : build_dipole_gaunt_cache(l_c);
    auto kernel = k_gpu_post_forward;
    if (smem_bytes > 48000) {
        KORRINGA_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(smem_bytes)));
    }

    std::vector<uint8_t> valid(n_angles, 0);
    for (int a0 = 0; a0 < n_angles; a0 += chunk_angles) {
        int na = std::min(chunk_angles, n_angles - a0);
        size_t sz_ang = static_cast<size_t>(na) * sizeof(double);

        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_th, grid.theta_ext_deg.data() + a0, sz_ang, cudaMemcpyHostToDevice, stream));
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(d_base + off_ph, grid.phi_ext_deg.data() + a0, sz_ang, cudaMemcpyHostToDevice, stream));

        kernel<<<na, kPostBlockSize, smem_bytes, stream>>>(
            na, n_atoms, max_lmax, max_n_ch, q_rhs, l_c, emitter_idx,
            cartesian_mode,
            E_ext_eV, V0_eV, k_r, inv_2imfp, cluster.z_surf, cfg.farfield_dw, cfg.store_detector_amps,
            rad_minus, rad_plus,
            to_dev64(cfg.pol_vec[0]), to_dev64(cfg.pol_vec[1]), to_dev64(cfg.pol_vec[2]),
            cfg, dip_cache,
            reinterpret_cast<const double*>(d_base + off_th),
            reinterpret_cast<const double*>(d_base + off_ph),
            reinterpret_cast<const double*>(d_base + off_ax),
            reinterpret_cast<const double*>(d_base + off_ay),
            reinterpret_cast<const double*>(d_base + off_az),
            reinterpret_cast<const int*>(d_base + off_aoff),
            reinterpret_cast<const int*>(d_base + off_almax),
            reinterpret_cast<const double*>(d_base + off_u2),
            reinterpret_cast<const DevC64*>(d_base + off_C),
            C_direct_ptr ? reinterpret_cast<const DevC64*>(d_base + off_Cdir) : nullptr,
            reinterpret_cast<double*>(d_base + off_I),
            reinterpret_cast<double*>(d_base + off_I0),
            reinterpret_cast<double*>(d_base + off_chi),
            reinterpret_cast<uint8_t*>(d_base + off_val),
            cfg.store_detector_amps ? reinterpret_cast<DevC64*>(d_base + off_amps) : nullptr);
        KORRINGA_CUDA_CHECK_LAST();

        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(out.intensity.data() + a0, d_base + off_I, sz_ang, cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(out.intensity_direct.data() + a0, d_base + off_I0, sz_ang, cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(out.chi.data() + a0, d_base + off_chi, sz_ang, cudaMemcpyDeviceToHost, stream));
        KORRINGA_CUDA_CHECK(cudaMemcpyAsync(valid.data() + a0, d_base + off_val, static_cast<size_t>(na) * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
        if (cfg.store_detector_amps) {
            KORRINGA_CUDA_CHECK(cudaMemcpyAsync(
                out.detector_amps.data() + static_cast<size_t>(a0) * q_rhs,
                d_base + off_amps,
                static_cast<size_t>(na) * q_rhs * sizeof(DevC64),
                cudaMemcpyDeviceToHost, stream));
        }
        KORRINGA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    if (cfg.cone_sigma_deg > 0.0) {
        apply_cone_smoothing_host(grid, cfg.cone_sigma_deg, valid,
                                  out.intensity, out.intensity_direct, out.chi);
    }
    if (cfg.store_per_emitter && init_state.coherent_terms.empty()) {
        out.per_emitter_intensity = out.intensity;
    }

    double ms = elapsed_ms(t0);
    out.timings.post_ms = ms;
    out.timings.total_ms = ms;
    out.timings.formulation_used = "Forward";
    out.timings.simd_isa_used = "CUDA-sm86";
    out.timings.host_rss_mib = std::max(peak_host_rss_mib(), current_host_rss_mib());
    out.timings.gpu_vram_mib = vram_used_mib_impl();
    return true;
}

} // namespace cuda_detail
} // namespace korringa

// ============================================================================
// Automatic Module-Load Registration into CudaBackendOps
// ============================================================================
namespace {

struct KorringaCudaAutoRegistrar {
    KorringaCudaAutoRegistrar() noexcept {
        korringa::CudaBackendOps ops{};
        ops.is_available             = &korringa::cuda_detail::is_available_impl;
        ops.vram_used_mib            = &korringa::cuda_detail::vram_used_mib_impl;
        ops.vram_free_mib            = &korringa::cuda_detail::vram_free_mib_impl;
        ops.vram_total_mib           = &korringa::cuda_detail::vram_total_mib_impl;
        ops.apply_g0_host_f64        = &korringa::cuda_detail::apply_g0_host_f64_impl;
        ops.apply_g0_host_f32        = &korringa::cuda_detail::apply_g0_host_f32_impl;
        ops.apply_fmm_gpu_f32        = &korringa::cuda_detail::apply_fmm_gpu_f32_impl;
        ops.apply_fmm_gpu_f64        = &korringa::cuda_detail::apply_fmm_gpu_f64_impl;
        ops.solve_ms_gpu             = &korringa::cuda_detail::solve_ms_gpu_impl;
        ops.solve_sym_ldl_gpu        = &korringa::cuda_detail::solve_sym_ldl_gpu_impl;
        ops.solve_ms_fmm_gpu         = &korringa::cuda_detail::solve_ms_fmm_gpu_impl;
        ops.solve_ms_reciprocity_gpu = &korringa::cuda_detail::solve_ms_reciprocity_gpu_impl;
        ops.eval_post_forward_gpu    = &korringa::cuda_detail::eval_post_forward_gpu_impl;
        ops.compute_phase_shifts_gpu = &korringa::cuda_detail::compute_phase_shifts_gpu_impl;
        ops.compute_tmatrix_gpu      = &korringa::cuda_detail::compute_tmatrix_gpu_impl;
        ops.release_rtr_gpu_context  = &korringa::cuda_detail::release_rtr_gpu_context_impl;
        ops.release_fmm_gpu_context  = &korringa::cuda_detail::release_fmm_gpu_context_impl;
        ops.trim_workspace_pool      = &korringa::cuda_detail::trim_workspace_pool_impl;
        ops.active_device_id         = &korringa::cuda_detail::active_device_id_impl;
        ops.memory_pool_enabled      = &korringa::cuda_detail::memory_pool_enabled_impl;
        ops.solve_reflection_sectors_gpu = &korringa::cuda_detail::solve_reflection_sectors_gpu_impl;
        ops.validate_device_tmat_ptrs    = &korringa::cuda_detail::validate_device_tmat_ptrs_impl;
        ops.solve_device_tmat_gpu        = &korringa::cuda_detail::solve_device_tmat_gpu_impl;
        korringa::register_cuda_backend(ops);
    }
};

KorringaCudaAutoRegistrar g_korringa_cuda_auto_registrar;

} // namespace
