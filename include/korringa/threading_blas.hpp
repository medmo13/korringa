#pragma once

/**
 * @file threading_blas.hpp
 * @brief x86-64 CPUID SIMD dispatch (AVX-512 / AVX2+FMA / SSE4.2), zero-dependency
 *        C++20 work-stealing ThreadPool, universal BLAS single-thread guard, and
 *        64-byte-aligned Planar (Re, Im) SoA matrix/vector primitives.
 *
 * Design Goals:
 *   - Portable x86-64 binary safety: compiled with -msse4.2 baseline (no -march=native),
 *     dispatching at runtime via __builtin_cpu_supports to AVX-512 or AVX2+FMA kernels.
 *   - Prevents OpenMP + BLAS thread oversubscription across OpenBLAS, Intel MKL, and BLIS
 *     via SingleThreadBlasGuard (dynamic dlsym probing with nestable RAII depth counter).
 *   - Planar (Re, Im) SoA layout eliminates interleaved shuffle overhead during SIMD complex
 *     inner products, AXPY, diagonal T-matrix scaling, and batched RTR / Shell-GEMM panels.
 */

#include "korringa/types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace korringa {

// ============================================================================
// Runtime x86-64 CPUID SIMD Capability Detection
// ============================================================================
enum class SimdIsa : int {
    ScalarSSE42 = 0,
    AVX2_FMA    = 1,
    AVX512_FMA  = 2
};

struct CpuCapabilities {
    bool has_sse42    = false;
    bool has_avx2     = false;
    bool has_fma      = false;
    bool has_avx512f  = false;
    bool has_avx512dq = false;
    SimdIsa best_isa  = SimdIsa::ScalarSSE42;
    int hw_threads    = 1;
};

/// Probes x86-64 CPUID once (thread-safe Meyer's singleton).
const CpuCapabilities& detect_cpu_capabilities() noexcept;

inline const char* simd_isa_name(SimdIsa isa) noexcept {
    switch (isa) {
        case SimdIsa::AVX512_FMA: return "AVX-512+FMA";
        case SimdIsa::AVX2_FMA:   return "AVX2+FMA";
        default:                  return "SSE4.2-Scalar";
    }
}

// ============================================================================
// Universal x86-64 BLAS Single-Thread Guard (OpenBLAS / MKL / BLIS)
// ============================================================================
struct BlasThreadStatus {
    bool has_openblas = false;
    bool has_mkl      = false;
    bool has_blis     = false;
    int openblas_threads = 0;
    int mkl_threads      = 0;
    int blis_threads     = 0;
};

/// Queries active BLAS backends via RTLD_DEFAULT dlsym probing.
BlasThreadStatus query_blas_threads() noexcept;

/// Sets thread count across all detected BLAS libraries (OpenBLAS, MKL, BLIS).
void set_blas_num_threads(int n_threads) noexcept;

/// Nestable RAII guard forcing BLAS thread count to 1 inside OpenMP/ThreadPool regions
/// to avoid NxN oversubscription, restoring original BLAS thread counts on outermost exit.
class SingleThreadBlasGuard {
public:
    SingleThreadBlasGuard() noexcept;
    ~SingleThreadBlasGuard() noexcept;

    SingleThreadBlasGuard(const SingleThreadBlasGuard&) = delete;
    SingleThreadBlasGuard& operator=(const SingleThreadBlasGuard&) = delete;

private:
    bool active_ = false;
};

namespace detail {
inline thread_local const void* t_active_pool_ptr = nullptr;
} // namespace detail

// ============================================================================
// Zero-Dependency C++20 Work-Stealing ThreadPool & parallel_for
// ============================================================================
class ThreadPool {
public:
    explicit ThreadPool(int num_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int num_threads() const noexcept { return static_cast<int>(workers_.size()); }

    /// Executes fn(i) for i in [begin, end) across worker threads using chunk stealing.
    /// Nested calls originating inside a worker of this pool serialize cleanly.
    template <typename Fn>
    void parallel_for(int begin, int end, Fn&& fn, int grain = 1) {
        if (end <= begin) return;
        int n_total = end - begin;
        if (workers_.size() <= 1 || n_total <= grain || detail::t_active_pool_ptr == this) {
            for (int i = begin; i < end; ++i) fn(i);
            return;
        }
        int eff_grain = std::max(1, grain);
        // Adaptive chunking: create ~4*W chunks for fine load balance without excess overhead
        int target_tasks = static_cast<int>(workers_.size()) * 4;
        int chunk = std::max(eff_grain, (n_total + target_tasks - 1) / target_tasks);
        std::atomic<int> next_idx{begin};
        std::atomic<int> remaining{static_cast<int>(workers_.size())};
        std::mutex done_mtx;
        std::condition_variable done_cv;
        std::exception_ptr first_exc = nullptr;
        std::mutex exc_mtx;

        auto worker_body = [&]() {
            try {
                while (true) {
                    int s = next_idx.fetch_add(chunk, std::memory_order_relaxed);
                    if (s >= end) break;
                    int e = std::min(end, s + chunk);
                    for (int i = s; i < e; ++i) {
                        fn(i);
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(exc_mtx);
                if (!first_exc) first_exc = std::current_exception();
            }
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(done_mtx);
                done_cv.notify_one();
            }
        };

        // Enqueue one task per worker slot (each worker grabs dynamic chunks + steals)
        enqueue_batch(static_cast<int>(workers_.size()), worker_body);
        {
            std::unique_lock<std::mutex> lk(done_mtx);
            done_cv.wait(lk, [&]() { return remaining.load(std::memory_order_acquire) == 0; });
        }
        if (first_exc) std::rethrow_exception(first_exc);
    }

private:
    struct WorkerQueue {
        std::mutex mtx;
        std::deque<std::function<void()>> tasks;
    };

    void worker_loop(int id);
    void enqueue_batch(int count, const std::function<void()>& fn);

    std::vector<std::thread> workers_;
    std::vector<std::unique_ptr<WorkerQueue>> queues_;
    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
    std::atomic<bool> stop_{false};
    std::atomic<int> round_robin_{0};
};

/// Global shared ThreadPool (respects OMP_NUM_THREADS / set_korringa_num_threads).
ThreadPool& global_thread_pool();

/// Returns effective CPU thread count (respecting OMP_NUM_THREADS if set).
int effective_num_threads() noexcept;

/// Unified parallel_for: uses OpenMP dynamic scheduling when _OPENMP is enabled and
/// not inside an existing parallel region; otherwise runs on global_thread_pool().
template <typename Fn>
inline void parallel_for(int begin, int end, Fn&& fn, int grain = 1) {
    if (end <= begin) return;
#ifdef _OPENMP
    if (!omp_in_parallel() && (end - begin) > grain && omp_get_max_threads() > 1) {
        const int eff_grain = std::max(1, grain);
#pragma omp parallel for schedule(dynamic, eff_grain)
        for (int i = begin; i < end; ++i) {
            fn(i);
        }
        return;
    }
    for (int i = begin; i < end; ++i) fn(i);
#else
    global_thread_pool().parallel_for(begin, end, std::forward<Fn>(fn), grain);
#endif
}

// ============================================================================
// 64-Byte Aligned Planar (Re, Im) SoA Container & SIMD Kernels
// ============================================================================
template <typename T>
struct PlanarView {
    T* re = nullptr;
    T* im = nullptr;
    int rows = 0;
    int cols = 0;
    int stride = 0; // Padded column stride (>= cols)

    T* row_re(int r) noexcept { return re + static_cast<size_t>(r) * stride; }
    T* row_im(int r) noexcept { return im + static_cast<size_t>(r) * stride; }
    const T* row_re(int r) const noexcept { return re + static_cast<size_t>(r) * stride; }
    const T* row_im(int r) const noexcept { return im + static_cast<size_t>(r) * stride; }
};

template <typename T>
struct ConstPlanarView {
    const T* re = nullptr;
    const T* im = nullptr;
    int rows = 0;
    int cols = 0;
    int stride = 0;

    ConstPlanarView() = default;
    ConstPlanarView(const PlanarView<T>& v) noexcept
        : re(v.re), im(v.im), rows(v.rows), cols(v.cols), stride(v.stride) {}

    const T* row_re(int r) const noexcept { return re + static_cast<size_t>(r) * stride; }
    const T* row_im(int r) const noexcept { return im + static_cast<size_t>(r) * stride; }
};

/// Owning 64-byte aligned planar SoA complex matrix [rows x cols].
/// Real and imaginary parts are stored in separate contiguous arrays padded to
/// a multiple of 16 elements per row for unmasked AVX-512 / AVX2 vectorization.
template <typename T>
class PlanarMatrix {
public:
    PlanarMatrix() = default;
    PlanarMatrix(int rows, int cols) { resize(rows, cols); }
    ~PlanarMatrix() { release(); }

    PlanarMatrix(const PlanarMatrix&) = delete;
    PlanarMatrix& operator=(const PlanarMatrix&) = delete;

    PlanarMatrix(PlanarMatrix&& o) noexcept
        : re_(o.re_), im_(o.im_), rows_(o.rows_), cols_(o.cols_),
          stride_(o.stride_), cap_elems_(o.cap_elems_) {
        o.re_ = nullptr;
        o.im_ = nullptr;
        o.rows_ = o.cols_ = o.stride_ = 0;
        o.cap_elems_ = 0;
    }
    PlanarMatrix& operator=(PlanarMatrix&& o) noexcept {
        if (this != &o) {
            release();
            re_ = o.re_;
            im_ = o.im_;
            rows_ = o.rows_;
            cols_ = o.cols_;
            stride_ = o.stride_;
            cap_elems_ = o.cap_elems_;
            o.re_ = nullptr;
            o.im_ = nullptr;
            o.rows_ = o.cols_ = o.stride_ = 0;
            o.cap_elems_ = 0;
        }
        return *this;
    }

    void resize(int rows, int cols) {
        int new_stride = (cols <= 0) ? 0 : ((cols + 15) & ~15);
        size_t needed = static_cast<size_t>(rows) * static_cast<size_t>(new_stride);
        if (needed > cap_elems_) {
            release();
            if (needed > 0) {
                re_ = static_cast<T*>(::operator new[](needed * sizeof(T), std::align_val_t(64)));
                im_ = static_cast<T*>(::operator new[](needed * sizeof(T), std::align_val_t(64)));
                cap_elems_ = needed;
            }
        }
        rows_ = rows;
        cols_ = cols;
        stride_ = new_stride;
        zero();
    }

    void zero() noexcept {
        size_t used = static_cast<size_t>(rows_) * static_cast<size_t>(stride_);
        if (used > 0) {
            std::fill_n(re_, used, T(0));
            std::fill_n(im_, used, T(0));
        }
    }

    int rows() const noexcept { return rows_; }
    int cols() const noexcept { return cols_; }
    int stride() const noexcept { return stride_; }
    size_t padded_size() const noexcept { return static_cast<size_t>(rows_) * stride_; }

    T* re() noexcept { return re_; }
    T* im() noexcept { return im_; }
    const T* re() const noexcept { return re_; }
    const T* im() const noexcept { return im_; }

    PlanarView<T> view() noexcept { return {re_, im_, rows_, cols_, stride_}; }
    ConstPlanarView<T> view() const noexcept { return {re_, im_, rows_, cols_, stride_}; }

private:
    void release() noexcept {
        if (re_) {
            ::operator delete[](re_, std::align_val_t(64));
            re_ = nullptr;
        }
        if (im_) {
            ::operator delete[](im_, std::align_val_t(64));
            im_ = nullptr;
        }
        cap_elems_ = 0;
    }

    T* re_ = nullptr;
    T* im_ = nullptr;
    int rows_ = 0;
    int cols_ = 0;
    int stride_ = 0;
    size_t cap_elems_ = 0;
};

// Runtime-dispatched SIMD Planar Complex Kernels (src/core/threading_blas.cpp)
void pack_interleaved_to_planar_f64(const c64* src, int rows, int cols, PlanarView<double> dst) noexcept;
void unpack_planar_to_interleaved_f64(ConstPlanarView<double> src, c64* dst) noexcept;
void pack_interleaved_to_planar_f32(const c32* src, int rows, int cols, PlanarView<float> dst) noexcept;
void unpack_planar_to_interleaved_f32(ConstPlanarView<float> src, c32* dst) noexcept;

// Y += alpha * X over n contiguous elements
void planar_axpy_f64(size_t n, c64 alpha, const double* x_re, const double* x_im,
                     double* y_re, double* y_im) noexcept;
void planar_axpy_f32(size_t n, c32 alpha, const float* x_re, const float* x_im,
                     float* y_re, float* y_im) noexcept;

// Returns sum_{i=0}^{n-1} conj(X_i) * Y_i
c64 planar_dotc_f64(size_t n, const double* x_re, const double* x_im,
                    const double* y_re, const double* y_im) noexcept;
c64 planar_dotc_f32(size_t n, const float* x_re, const float* x_im,
                    const float* y_re, const float* y_im) noexcept;

// Row-wise diagonal scaling: Y[r, c] = diag[r] * X[r, c] for r in [0, rows), c in [0, cols)
void planar_diag_scale_f64(ConstPlanarView<double> X, const c64* diag, PlanarView<double> Y) noexcept;
void planar_diag_scale_f32(ConstPlanarView<float> X, const c32* diag, PlanarView<float> Y) noexcept;

// Small-panel complex GEMM accumulate: Y[r, c] += sum_k A[r, k] * X[k, c]
// A is interleaved row-major [m x k_dim], X and Y are planar [k_dim x q] and [m x q].
void planar_small_gemm_accum_f64(int m, int k_dim, int q,
                                 const c64* A_rowmajor,
                                 ConstPlanarView<double> X,
                                 PlanarView<double> Y) noexcept;
void planar_small_gemm_accum_f32(int m, int k_dim, int q,
                                 const c32* A_rowmajor,
                                 ConstPlanarView<float> X,
                                 PlanarView<float> Y) noexcept;

// ============================================================================
// Portable Fortran LAPACK ABI Declarations (-llapack)
// ============================================================================
extern "C" {
void zgetrf_(const int* m, const int* n, c64* a, const int* lda, int* ipiv, int* info);
void zgetrs_(const char* trans, const int* n, const int* nrhs, const c64* a,
             const int* lda, const int* ipiv, c64* b, const int* ldb, int* info);
void cgetrf_(const int* m, const int* n, c32* a, const int* lda, int* ipiv, int* info);
void cgetrs_(const char* trans, const int* n, const int* nrhs, const c32* a,
             const int* lda, const int* ipiv, c32* b, const int* ldb, int* info);
}

} // namespace korringa
