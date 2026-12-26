/**
 * @file threading_blas.cpp
 * @brief x86-64 CPUID SIMD dispatch (AVX-512F+DQ+FMA, AVX2+FMA, SSE4.2),
 *        work-stealing C++20 ThreadPool, universal BLAS single-thread RAII guard,
 *        and planar (Re, Im) SoA SIMD vector/matrix kernels.
 *
 * References:
 *   - K. Goto and R. A. van de Geijn, ACM Trans. Math. Softw. 34, 12 (2008) [BLAS3 blocking]
 *   - OpenBLAS / Intel MKL / BLIS runtime thread-count guards preventing nested
 *     OpenMP x BLAS oversubscription inside parallel bond-shell kernels.
 */

#include "korringa/cuda_backend.hpp"
#include "korringa/threading_blas.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace korringa {

// ============================================================================
// Runtime x86-64 CPUID Capability Detection
// ============================================================================
const CpuCapabilities& detect_cpu_capabilities() noexcept {
    static const CpuCapabilities caps = []() {
        CpuCapabilities c {};
        unsigned int hw = std::thread::hardware_concurrency();
        c.hw_threads = (hw > 0) ? static_cast<int>(hw) : 1;

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        c.has_sse42    = (__builtin_cpu_supports("sse4.2") != 0);
        c.has_avx2     = (__builtin_cpu_supports("avx2") != 0);
        c.has_fma      = (__builtin_cpu_supports("fma") != 0);
        c.has_avx512f  = (__builtin_cpu_supports("avx512f") != 0);
        c.has_avx512dq = (__builtin_cpu_supports("avx512dq") != 0);

        if (c.has_avx512f && c.has_avx512dq && c.has_fma) {
            c.best_isa = SimdIsa::AVX512_FMA;
        } else if (c.has_avx2 && c.has_fma) {
            c.best_isa = SimdIsa::AVX2_FMA;
        } else {
            c.best_isa = SimdIsa::ScalarSSE42;
        }
#endif
        return c;
    }();
    return caps;
}

// ============================================================================
// Universal x86-64 BLAS Single-Thread Guard (OpenBLAS / MKL / BLIS)
// ============================================================================
namespace {

using BlasGetFn = int (*)();
using BlasSetFn = void (*)(int);

struct BlasHooks {
    BlasGetFn openblas_get = nullptr;
    BlasSetFn openblas_set = nullptr;
    BlasGetFn mkl_get      = nullptr;
    BlasSetFn mkl_set      = nullptr;
    BlasGetFn blis_get     = nullptr;
    BlasSetFn blis_set     = nullptr;
};

const BlasHooks& get_blas_hooks() noexcept {
    static const BlasHooks hooks = []() {
        auto probe = [](const char* sym, const char* lib1, const char* lib2) -> void* {
            if (void* p = ::dlsym(RTLD_DEFAULT, sym)) return p;
            for (const char* lib : {lib1, lib2}) {
                if (!lib) continue;
                if (void* h = ::dlopen(lib, RTLD_LAZY | RTLD_NOLOAD)) {
                    if (void* p = ::dlsym(h, sym)) return p;
                }
            }
            return nullptr;
        };
        BlasHooks h {};
        h.openblas_get = reinterpret_cast<BlasGetFn>(probe("openblas_get_num_threads", "libopenblas.so", "libopenblas.so.0"));
        h.openblas_set = reinterpret_cast<BlasSetFn>(probe("openblas_set_num_threads", "libopenblas.so", "libopenblas.so.0"));
        h.mkl_get      = reinterpret_cast<BlasGetFn>(probe("MKL_Get_Max_Threads", "libmkl_rt.so", "libmkl_rt.so.2"));
        h.mkl_set      = reinterpret_cast<BlasSetFn>(probe("MKL_Set_Num_Threads", "libmkl_rt.so", "libmkl_rt.so.2"));
        h.blis_get     = reinterpret_cast<BlasGetFn>(probe("bli_thread_get_num_threads", "libblis.so", "libblis.so.4"));
        h.blis_set     = reinterpret_cast<BlasSetFn>(probe("bli_thread_set_num_threads", "libblis.so", "libblis.so.4"));
        return h;
    }();
    return hooks;
}

std::mutex g_blas_guard_mtx;
int g_blas_guard_depth = 0;
BlasThreadStatus g_saved_blas_status {};

} // namespace

BlasThreadStatus query_blas_threads() noexcept {
    const BlasHooks& h = get_blas_hooks();
    BlasThreadStatus s {};
    if (h.openblas_get && h.openblas_set) {
        s.has_openblas = true;
        s.openblas_threads = h.openblas_get();
    }
    if (h.mkl_get && h.mkl_set) {
        s.has_mkl = true;
        s.mkl_threads = h.mkl_get();
    }
    if (h.blis_get && h.blis_set) {
        s.has_blis = true;
        s.blis_threads = h.blis_get();
    }
    return s;
}

void set_blas_num_threads(int n_threads) noexcept {
    if (n_threads < 1) n_threads = 1;
    const BlasHooks& h = get_blas_hooks();
    if (h.openblas_set) h.openblas_set(n_threads);
    if (h.mkl_set)      h.mkl_set(n_threads);
    if (h.blis_set)     h.blis_set(n_threads);
}

SingleThreadBlasGuard::SingleThreadBlasGuard() noexcept {
#ifdef _OPENMP
    if (omp_in_parallel()) {
        // Never mutate global OpenBLAS/MKL thread pools from inside an active OpenMP worker team.
        return;
    }
#endif
    std::lock_guard<std::mutex> lk(g_blas_guard_mtx);
    if (g_blas_guard_depth == 0) {
        g_saved_blas_status = query_blas_threads();
        set_blas_num_threads(1);
    }
    ++g_blas_guard_depth;
    active_ = true;
}

SingleThreadBlasGuard::~SingleThreadBlasGuard() noexcept {
    if (!active_) return;
    std::lock_guard<std::mutex> lk(g_blas_guard_mtx);
    if (g_blas_guard_depth > 0) {
        --g_blas_guard_depth;
        if (g_blas_guard_depth == 0) {
            const BlasHooks& h = get_blas_hooks();
            if (g_saved_blas_status.has_openblas && h.openblas_set &&
                g_saved_blas_status.openblas_threads > 0) {
                h.openblas_set(g_saved_blas_status.openblas_threads);
            }
            if (g_saved_blas_status.has_mkl && h.mkl_set &&
                g_saved_blas_status.mkl_threads > 0) {
                h.mkl_set(g_saved_blas_status.mkl_threads);
            }
            if (g_saved_blas_status.has_blis && h.blis_set &&
                g_saved_blas_status.blis_threads > 0) {
                h.blis_set(g_saved_blas_status.blis_threads);
            }
        }
    }
}

// ============================================================================
// Zero-Dependency C++20 Work-Stealing ThreadPool
// ============================================================================
int effective_num_threads() noexcept {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        int v = std::atoi(env);
        if (v >= 1) return v;
    }
    return std::max(1, detect_cpu_capabilities().hw_threads);
#endif
}

ThreadPool::ThreadPool(int num_threads) {
    int n = (num_threads > 0) ? num_threads : effective_num_threads();
    n = std::max(1, n);
    queues_.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        queues_.push_back(std::make_unique<WorkerQueue>());
    }
    workers_.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        workers_.emplace_back(&ThreadPool::worker_loop, this, i);
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> wlk(wake_mtx_);
        stop_.store(true, std::memory_order_release);
    }
    wake_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void ThreadPool::enqueue_batch(int count, const std::function<void()>& fn) {
    int nq = static_cast<int>(queues_.size());
    for (int i = 0; i < count; ++i) {
        int qid = round_robin_.fetch_add(1, std::memory_order_relaxed) % nq;
        {
            std::lock_guard<std::mutex> lk(queues_[qid]->mtx);
            queues_[qid]->tasks.push_back(fn);
        }
    }
    std::lock_guard<std::mutex> wlk(wake_mtx_);
    wake_cv_.notify_all();
}

void ThreadPool::worker_loop(int id) {
    struct ActivePoolReset {
        const void* prev;
        explicit ActivePoolReset(const void* cur) noexcept : prev(detail::t_active_pool_ptr) {
            detail::t_active_pool_ptr = cur;
        }
        ~ActivePoolReset() noexcept { detail::t_active_pool_ptr = prev; }
    } active_guard(this);

    int nq = static_cast<int>(queues_.size());
    while (true) {
        std::function<void()> task;
        // 1. Pop from local queue
        {
            std::lock_guard<std::mutex> lk(queues_[id]->mtx);
            if (!queues_[id]->tasks.empty()) {
                task = std::move(queues_[id]->tasks.front());
                queues_[id]->tasks.pop_front();
            }
        }
        // 2. Work-steal from peer queues if local queue empty
        if (!task && nq > 1) {
            for (int off = 1; off < nq; ++off) {
                int peer = (id + off) % nq;
                std::unique_lock<std::mutex> lk(queues_[peer]->mtx, std::try_to_lock);
                if (lk.owns_lock() && !queues_[peer]->tasks.empty()) {
                    task = std::move(queues_[peer]->tasks.back());
                    queues_[peer]->tasks.pop_back();
                    break;
                }
            }
        }
        if (task) {
            task();
            continue;
        }
        // 3. Sleep until work arrives or pool stops
        std::unique_lock<std::mutex> wlk(wake_mtx_);
        if (stop_.load(std::memory_order_acquire)) break;
        wake_cv_.wait(wlk, [&]() {
            if (stop_.load(std::memory_order_acquire)) return true;
            for (int i = 0; i < nq; ++i) {
                std::lock_guard<std::mutex> qlk(queues_[i]->mtx);
                if (!queues_[i]->tasks.empty()) return true;
            }
            return false;
        });
    }
}

ThreadPool& global_thread_pool() {
    static ThreadPool pool(effective_num_threads());
    return pool;
}

// ============================================================================
// SIMD-Dispatched Planar (Re, Im) SoA Kernels (AVX-512 / AVX2+FMA / Scalar)
// ============================================================================
namespace {

// --- Scalar Baseline Implementations ---
void planar_axpy_f64_scalar(size_t n, c64 alpha, const double* xr, const double* xi,
                            double* yr, double* yi) noexcept {
    const double ar = alpha.real(), ai = alpha.imag();
    for (size_t i = 0; i < n; ++i) {
        double r = xr[i], m = xi[i];
        yr[i] += ar * r - ai * m;
        yi[i] += ar * m + ai * r;
    }
}

void planar_axpy_f32_scalar(size_t n, c32 alpha, const float* xr, const float* xi,
                            float* yr, float* yi) noexcept {
    const float ar = alpha.real(), ai = alpha.imag();
    for (size_t i = 0; i < n; ++i) {
        float r = xr[i], m = xi[i];
        yr[i] += ar * r - ai * m;
        yi[i] += ar * m + ai * r;
    }
}

c64 planar_dotc_f64_scalar(size_t n, const double* xr, const double* xi,
                           const double* yr, const double* yi) noexcept {
    double sr = 0.0, si = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x_r = xr[i], x_i = xi[i], y_r = yr[i], y_i = yi[i];
        sr += x_r * y_r + x_i * y_i;
        si += x_r * y_i - x_i * y_r;
    }
    return c64(sr, si);
}

c64 planar_dotc_f32_scalar(size_t n, const float* xr, const float* xi,
                           const float* yr, const float* yi) noexcept {
    double sr = 0.0, si = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x_r = xr[i], x_i = xi[i], y_r = yr[i], y_i = yi[i];
        sr += x_r * y_r + x_i * y_i;
        si += x_r * y_i - x_i * y_r;
    }
    return c64(sr, si);
}

void planar_small_gemm_f64_scalar(int m, int k_dim, int q, const c64* A,
                                  ConstPlanarView<double> X, PlanarView<double> Y) noexcept {
    for (int r = 0; r < m; ++r) {
        double* yr = Y.row_re(r);
        double* yi = Y.row_im(r);
        for (int k = 0; k < k_dim; ++k) {
            const c64 a = A[static_cast<size_t>(r) * k_dim + k];
            const double ar = a.real(), ai = a.imag();
            const double* xr = X.row_re(k);
            const double* xi = X.row_im(k);
            for (int c = 0; c < q; ++c) {
                yr[c] += ar * xr[c] - ai * xi[c];
                yi[c] += ar * xi[c] + ai * xr[c];
            }
        }
    }
}

void planar_small_gemm_f32_scalar(int m, int k_dim, int q, const c32* A,
                                  ConstPlanarView<float> X, PlanarView<float> Y) noexcept {
    for (int r = 0; r < m; ++r) {
        float* yr = Y.row_re(r);
        float* yi = Y.row_im(r);
        for (int k = 0; k < k_dim; ++k) {
            const c32 a = A[static_cast<size_t>(r) * k_dim + k];
            const float ar = a.real(), ai = a.imag();
            const float* xr = X.row_re(k);
            const float* xi = X.row_im(k);
            for (int c = 0; c < q; ++c) {
                yr[c] += ar * xr[c] - ai * xi[c];
                yi[c] += ar * xi[c] + ai * xr[c];
            }
        }
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))

// --- AVX2 + FMA Target Kernels ---
[[gnu::target("avx2,fma")]]
void planar_axpy_f64_avx2(size_t n, c64 alpha, const double* xr, const double* xi,
                          double* yr, double* yi) noexcept {
    const __m256d var = _mm256_set1_pd(alpha.real());
    const __m256d vai = _mm256_set1_pd(alpha.imag());
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d vxr = _mm256_loadu_pd(xr + i);
        __m256d vxi = _mm256_loadu_pd(xi + i);
        __m256d vyr = _mm256_loadu_pd(yr + i);
        __m256d vyi = _mm256_loadu_pd(yi + i);
        vyr = _mm256_fmadd_pd(var, vxr, vyr);
        vyr = _mm256_fnmadd_pd(vai, vxi, vyr);
        vyi = _mm256_fmadd_pd(var, vxi, vyi);
        vyi = _mm256_fmadd_pd(vai, vxr, vyi);
        _mm256_storeu_pd(yr + i, vyr);
        _mm256_storeu_pd(yi + i, vyi);
    }
    if (i < n) planar_axpy_f64_scalar(n - i, alpha, xr + i, xi + i, yr + i, yi + i);
}

[[gnu::target("avx2,fma")]]
void planar_axpy_f32_avx2(size_t n, c32 alpha, const float* xr, const float* xi,
                          float* yr, float* yi) noexcept {
    const __m256 var = _mm256_set1_ps(alpha.real());
    const __m256 vai = _mm256_set1_ps(alpha.imag());
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vxr = _mm256_loadu_ps(xr + i);
        __m256 vxi = _mm256_loadu_ps(xi + i);
        __m256 vyr = _mm256_loadu_ps(yr + i);
        __m256 vyi = _mm256_loadu_ps(yi + i);
        vyr = _mm256_fmadd_ps(var, vxr, vyr);
        vyr = _mm256_fnmadd_ps(vai, vxi, vyr);
        vyi = _mm256_fmadd_ps(var, vxi, vyi);
        vyi = _mm256_fmadd_ps(vai, vxr, vyi);
        _mm256_storeu_ps(yr + i, vyr);
        _mm256_storeu_ps(yi + i, vyi);
    }
    if (i < n) planar_axpy_f32_scalar(n - i, alpha, xr + i, xi + i, yr + i, yi + i);
}

[[gnu::target("avx2,fma")]]
c64 planar_dotc_f64_avx2(size_t n, const double* xr, const double* xi,
                         const double* yr, const double* yi) noexcept {
    __m256d acc_re = _mm256_setzero_pd();
    __m256d acc_im = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d vxr = _mm256_loadu_pd(xr + i);
        __m256d vxi = _mm256_loadu_pd(xi + i);
        __m256d vyr = _mm256_loadu_pd(yr + i);
        __m256d vyi = _mm256_loadu_pd(yi + i);
        acc_re = _mm256_fmadd_pd(vxr, vyr, acc_re);
        acc_re = _mm256_fmadd_pd(vxi, vyi, acc_re);
        acc_im = _mm256_fmadd_pd(vxr, vyi, acc_im);
        acc_im = _mm256_fnmadd_pd(vxi, vyr, acc_im);
    }
    alignas(32) double tmp_re[4], tmp_im[4];
    _mm256_store_pd(tmp_re, acc_re);
    _mm256_store_pd(tmp_im, acc_im);
    double sr = tmp_re[0] + tmp_re[1] + tmp_re[2] + tmp_re[3];
    double si = tmp_im[0] + tmp_im[1] + tmp_im[2] + tmp_im[3];
    if (i < n) {
        c64 tail = planar_dotc_f64_scalar(n - i, xr + i, xi + i, yr + i, yi + i);
        sr += tail.real();
        si += tail.imag();
    }
    return c64(sr, si);
}

[[gnu::target("avx2,fma")]]
c64 planar_dotc_f32_avx2(size_t n, const float* xr, const float* xi,
                         const float* yr, const float* yi) noexcept {
    __m256 acc_re = _mm256_setzero_ps();
    __m256 acc_im = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vxr = _mm256_loadu_ps(xr + i);
        __m256 vxi = _mm256_loadu_ps(xi + i);
        __m256 vyr = _mm256_loadu_ps(yr + i);
        __m256 vyi = _mm256_loadu_ps(yi + i);
        acc_re = _mm256_fmadd_ps(vxr, vyr, acc_re);
        acc_re = _mm256_fmadd_ps(vxi, vyi, acc_re);
        acc_im = _mm256_fmadd_ps(vxr, vyi, acc_im);
        acc_im = _mm256_fnmadd_ps(vxi, vyr, acc_im);
    }
    alignas(32) float tmp_re[8], tmp_im[8];
    _mm256_store_ps(tmp_re, acc_re);
    _mm256_store_ps(tmp_im, acc_im);
    double sr = 0.0, si = 0.0;
    for (int j = 0; j < 8; ++j) {
        sr += tmp_re[j];
        si += tmp_im[j];
    }
    if (i < n) {
        c64 tail = planar_dotc_f32_scalar(n - i, xr + i, xi + i, yr + i, yi + i);
        sr += tail.real();
        si += tail.imag();
    }
    return c64(sr, si);
}

[[gnu::target("avx2,fma")]]
void planar_small_gemm_f64_avx2(int m, int k_dim, int q, const c64* A,
                                ConstPlanarView<double> X, PlanarView<double> Y) noexcept {
    for (int r = 0; r < m; ++r) {
        double* yr = Y.row_re(r);
        double* yi = Y.row_im(r);
        int c = 0;
        for (; c + 4 <= q; c += 4) {
            __m256d sum_r = _mm256_loadu_pd(yr + c);
            __m256d sum_i = _mm256_loadu_pd(yi + c);
            for (int k = 0; k < k_dim; ++k) {
                const c64 a = A[static_cast<size_t>(r) * k_dim + k];
                __m256d ar = _mm256_set1_pd(a.real());
                __m256d ai = _mm256_set1_pd(a.imag());
                __m256d xr = _mm256_loadu_pd(X.row_re(k) + c);
                __m256d xi = _mm256_loadu_pd(X.row_im(k) + c);
                sum_r = _mm256_fmadd_pd(ar, xr, sum_r);
                sum_r = _mm256_fnmadd_pd(ai, xi, sum_r);
                sum_i = _mm256_fmadd_pd(ar, xi, sum_i);
                sum_i = _mm256_fmadd_pd(ai, xr, sum_i);
            }
            _mm256_storeu_pd(yr + c, sum_r);
            _mm256_storeu_pd(yi + c, sum_i);
        }
        for (; c < q; ++c) {
            double sr = yr[c], si = yi[c];
            for (int k = 0; k < k_dim; ++k) {
                const c64 a = A[static_cast<size_t>(r) * k_dim + k];
                double xr = X.row_re(k)[c], xi = X.row_im(k)[c];
                sr += a.real() * xr - a.imag() * xi;
                si += a.real() * xi + a.imag() * xr;
            }
            yr[c] = sr;
            yi[c] = si;
        }
    }
}

[[gnu::target("avx2,fma")]]
void planar_small_gemm_f32_avx2(int m, int k_dim, int q, const c32* A,
                                ConstPlanarView<float> X, PlanarView<float> Y) noexcept {
    for (int r = 0; r < m; ++r) {
        float* yr = Y.row_re(r);
        float* yi = Y.row_im(r);
        int c = 0;
        for (; c + 8 <= q; c += 8) {
            __m256 sum_r = _mm256_loadu_ps(yr + c);
            __m256 sum_i = _mm256_loadu_ps(yi + c);
            for (int k = 0; k < k_dim; ++k) {
                const c32 a = A[static_cast<size_t>(r) * k_dim + k];
                __m256 ar = _mm256_set1_ps(a.real());
                __m256 ai = _mm256_set1_ps(a.imag());
                __m256 xr = _mm256_loadu_ps(X.row_re(k) + c);
                __m256 xi = _mm256_loadu_ps(X.row_im(k) + c);
                sum_r = _mm256_fmadd_ps(ar, xr, sum_r);
                sum_r = _mm256_fnmadd_ps(ai, xi, sum_r);
                sum_i = _mm256_fmadd_ps(ar, xi, sum_i);
                sum_i = _mm256_fmadd_ps(ai, xr, sum_i);
            }
            _mm256_storeu_ps(yr + c, sum_r);
            _mm256_storeu_ps(yi + c, sum_i);
        }
        for (; c < q; ++c) {
            float sr = yr[c], si = yi[c];
            for (int k = 0; k < k_dim; ++k) {
                const c32 a = A[static_cast<size_t>(r) * k_dim + k];
                float xr = X.row_re(k)[c], xi = X.row_im(k)[c];
                sr += a.real() * xr - a.imag() * xi;
                si += a.real() * xi + a.imag() * xr;
            }
            yr[c] = sr;
            yi[c] = si;
        }
    }
}

// --- AVX-512F + AVX-512DQ + FMA Target Kernels ---
[[gnu::target("avx512f,avx512dq,fma")]]
void planar_axpy_f64_avx512(size_t n, c64 alpha, const double* xr, const double* xi,
                            double* yr, double* yi) noexcept {
    const __m512d var = _mm512_set1_pd(alpha.real());
    const __m512d vai = _mm512_set1_pd(alpha.imag());
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d vxr = _mm512_loadu_pd(xr + i);
        __m512d vxi = _mm512_loadu_pd(xi + i);
        __m512d vyr = _mm512_loadu_pd(yr + i);
        __m512d vyi = _mm512_loadu_pd(yi + i);
        vyr = _mm512_fmadd_pd(var, vxr, vyr);
        vyr = _mm512_fnmadd_pd(vai, vxi, vyr);
        vyi = _mm512_fmadd_pd(var, vxi, vyi);
        vyi = _mm512_fmadd_pd(vai, vxr, vyi);
        _mm512_storeu_pd(yr + i, vyr);
        _mm512_storeu_pd(yi + i, vyi);
    }
    if (i < n) planar_axpy_f64_avx2(n - i, alpha, xr + i, xi + i, yr + i, yi + i);
}

[[gnu::target("avx512f,avx512dq,fma")]]
void planar_axpy_f32_avx512(size_t n, c32 alpha, const float* xr, const float* xi,
                            float* yr, float* yi) noexcept {
    const __m512 var = _mm512_set1_ps(alpha.real());
    const __m512 vai = _mm512_set1_ps(alpha.imag());
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vxr = _mm512_loadu_ps(xr + i);
        __m512 vxi = _mm512_loadu_ps(xi + i);
        __m512 vyr = _mm512_loadu_ps(yr + i);
        __m512 vyi = _mm512_loadu_ps(yi + i);
        vyr = _mm512_fmadd_ps(var, vxr, vyr);
        vyr = _mm512_fnmadd_ps(vai, vxi, vyr);
        vyi = _mm512_fmadd_ps(var, vxi, vyi);
        vyi = _mm512_fmadd_ps(vai, vxr, vyi);
        _mm512_storeu_ps(yr + i, vyr);
        _mm512_storeu_ps(yi + i, vyi);
    }
    if (i < n) planar_axpy_f32_avx2(n - i, alpha, xr + i, xi + i, yr + i, yi + i);
}

[[gnu::target("avx512f,avx512dq,fma")]]
c64 planar_dotc_f64_avx512(size_t n, const double* xr, const double* xi,
                           const double* yr, const double* yi) noexcept {
    __m512d acc_re = _mm512_setzero_pd();
    __m512d acc_im = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d vxr = _mm512_loadu_pd(xr + i);
        __m512d vxi = _mm512_loadu_pd(xi + i);
        __m512d vyr = _mm512_loadu_pd(yr + i);
        __m512d vyi = _mm512_loadu_pd(yi + i);
        acc_re = _mm512_fmadd_pd(vxr, vyr, acc_re);
        acc_re = _mm512_fmadd_pd(vxi, vyi, acc_re);
        acc_im = _mm512_fmadd_pd(vxr, vyi, acc_im);
        acc_im = _mm512_fnmadd_pd(vxi, vyr, acc_im);
    }
    double sr = _mm512_reduce_add_pd(acc_re);
    double si = _mm512_reduce_add_pd(acc_im);
    if (i < n) {
        c64 tail = planar_dotc_f64_avx2(n - i, xr + i, xi + i, yr + i, yi + i);
        sr += tail.real();
        si += tail.imag();
    }
    return c64(sr, si);
}

[[gnu::target("avx512f,avx512dq,fma")]]
c64 planar_dotc_f32_avx512(size_t n, const float* xr, const float* xi,
                           const float* yr, const float* yi) noexcept {
    __m512 acc_re = _mm512_setzero_ps();
    __m512 acc_im = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vxr = _mm512_loadu_ps(xr + i);
        __m512 vxi = _mm512_loadu_ps(xi + i);
        __m512 vyr = _mm512_loadu_ps(yr + i);
        __m512 vyi = _mm512_loadu_ps(yi + i);
        acc_re = _mm512_fmadd_ps(vxr, vyr, acc_re);
        acc_re = _mm512_fmadd_ps(vxi, vyi, acc_re);
        acc_im = _mm512_fmadd_ps(vxr, vyi, acc_im);
        acc_im = _mm512_fnmadd_ps(vxi, vyr, acc_im);
    }
    double sr = static_cast<double>(_mm512_reduce_add_ps(acc_re));
    double si = static_cast<double>(_mm512_reduce_add_ps(acc_im));
    if (i < n) {
        c64 tail = planar_dotc_f32_avx2(n - i, xr + i, xi + i, yr + i, yi + i);
        sr += tail.real();
        si += tail.imag();
    }
    return c64(sr, si);
}

[[gnu::target("avx512f,avx512dq,fma")]]
void planar_small_gemm_f64_avx512(int m, int k_dim, int q, const c64* A,
                                  ConstPlanarView<double> X, PlanarView<double> Y) noexcept {
    for (int r = 0; r < m; ++r) {
        double* yr = Y.row_re(r);
        double* yi = Y.row_im(r);
        int c = 0;
        for (; c + 8 <= q; c += 8) {
            __m512d sum_r = _mm512_loadu_pd(yr + c);
            __m512d sum_i = _mm512_loadu_pd(yi + c);
            for (int k = 0; k < k_dim; ++k) {
                const c64 a = A[static_cast<size_t>(r) * k_dim + k];
                __m512d ar = _mm512_set1_pd(a.real());
                __m512d ai = _mm512_set1_pd(a.imag());
                __m512d xr = _mm512_loadu_pd(X.row_re(k) + c);
                __m512d xi = _mm512_loadu_pd(X.row_im(k) + c);
                sum_r = _mm512_fmadd_pd(ar, xr, sum_r);
                sum_r = _mm512_fnmadd_pd(ai, xi, sum_r);
                sum_i = _mm512_fmadd_pd(ar, xi, sum_i);
                sum_i = _mm512_fmadd_pd(ai, xr, sum_i);
            }
            _mm512_storeu_pd(yr + c, sum_r);
            _mm512_storeu_pd(yi + c, sum_i);
        }
        for (; c < q; ++c) {
            double sr = yr[c], si = yi[c];
            for (int k = 0; k < k_dim; ++k) {
                const c64 a = A[static_cast<size_t>(r) * k_dim + k];
                double xr = X.row_re(k)[c], xi = X.row_im(k)[c];
                sr += a.real() * xr - a.imag() * xi;
                si += a.real() * xi + a.imag() * xr;
            }
            yr[c] = sr;
            yi[c] = si;
        }
    }
}

[[gnu::target("avx512f,avx512dq,fma")]]
void planar_small_gemm_f32_avx512(int m, int k_dim, int q, const c32* A,
                                  ConstPlanarView<float> X, PlanarView<float> Y) noexcept {
    for (int r = 0; r < m; ++r) {
        float* yr = Y.row_re(r);
        float* yi = Y.row_im(r);
        int c = 0;
        for (; c + 16 <= q; c += 16) {
            __m512 sum_r = _mm512_loadu_ps(yr + c);
            __m512 sum_i = _mm512_loadu_ps(yi + c);
            for (int k = 0; k < k_dim; ++k) {
                const c32 a = A[static_cast<size_t>(r) * k_dim + k];
                __m512 ar = _mm512_set1_ps(a.real());
                __m512 ai = _mm512_set1_ps(a.imag());
                __m512 xr = _mm512_loadu_ps(X.row_re(k) + c);
                __m512 xi = _mm512_loadu_ps(X.row_im(k) + c);
                sum_r = _mm512_fmadd_ps(ar, xr, sum_r);
                sum_r = _mm512_fnmadd_ps(ai, xi, sum_r);
                sum_i = _mm512_fmadd_ps(ar, xi, sum_i);
                sum_i = _mm512_fmadd_ps(ai, xr, sum_i);
            }
            _mm512_storeu_ps(yr + c, sum_r);
            _mm512_storeu_ps(yi + c, sum_i);
        }
        for (; c < q; ++c) {
            float sr = yr[c], si = yi[c];
            for (int k = 0; k < k_dim; ++k) {
                const c32 a = A[static_cast<size_t>(r) * k_dim + k];
                float xr = X.row_re(k)[c], xi = X.row_im(k)[c];
                sr += a.real() * xr - a.imag() * xi;
                si += a.real() * xi + a.imag() * xr;
            }
            yr[c] = sr;
            yi[c] = si;
        }
    }
}

#endif // x86_64 GCC/Clang

} // namespace

// ============================================================================
// Public Planar SoA Pack/Unpack & SIMD Dispatch Entry Points
// ============================================================================
void pack_interleaved_to_planar_f64(const c64* src, int rows, int cols,
                                    PlanarView<double> dst) noexcept {
    for (int r = 0; r < rows; ++r) {
        const c64* srow = src + static_cast<size_t>(r) * cols;
        double* dre = dst.row_re(r);
        double* dim = dst.row_im(r);
        for (int c = 0; c < cols; ++c) {
            dre[c] = srow[c].real();
            dim[c] = srow[c].imag();
        }
        for (int c = cols; c < dst.stride; ++c) {
            dre[c] = 0.0;
            dim[c] = 0.0;
        }
    }
}

void unpack_planar_to_interleaved_f64(ConstPlanarView<double> src, c64* dst) noexcept {
    for (int r = 0; r < src.rows; ++r) {
        c64* drow = dst + static_cast<size_t>(r) * src.cols;
        const double* sre = src.row_re(r);
        const double* sim = src.row_im(r);
        for (int c = 0; c < src.cols; ++c) {
            drow[c] = c64(sre[c], sim[c]);
        }
    }
}

void pack_interleaved_to_planar_f32(const c32* src, int rows, int cols,
                                    PlanarView<float> dst) noexcept {
    for (int r = 0; r < rows; ++r) {
        const c32* srow = src + static_cast<size_t>(r) * cols;
        float* dre = dst.row_re(r);
        float* dim = dst.row_im(r);
        for (int c = 0; c < cols; ++c) {
            dre[c] = srow[c].real();
            dim[c] = srow[c].imag();
        }
        for (int c = cols; c < dst.stride; ++c) {
            dre[c] = 0.0f;
            dim[c] = 0.0f;
        }
    }
}

void unpack_planar_to_interleaved_f32(ConstPlanarView<float> src, c32* dst) noexcept {
    for (int r = 0; r < src.rows; ++r) {
        c32* drow = dst + static_cast<size_t>(r) * src.cols;
        const float* sre = src.row_re(r);
        const float* sim = src.row_im(r);
        for (int c = 0; c < src.cols; ++c) {
            drow[c] = c32(sre[c], sim[c]);
        }
    }
}

void planar_axpy_f64(size_t n, c64 alpha, const double* x_re, const double* x_im,
                     double* y_re, double* y_im) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    switch (detect_cpu_capabilities().best_isa) {
        case SimdIsa::AVX512_FMA:
            planar_axpy_f64_avx512(n, alpha, x_re, x_im, y_re, y_im);
            return;
        case SimdIsa::AVX2_FMA:
            planar_axpy_f64_avx2(n, alpha, x_re, x_im, y_re, y_im);
            return;
        default:
            break;
    }
#endif
    planar_axpy_f64_scalar(n, alpha, x_re, x_im, y_re, y_im);
}

void planar_axpy_f32(size_t n, c32 alpha, const float* x_re, const float* x_im,
                     float* y_re, float* y_im) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    switch (detect_cpu_capabilities().best_isa) {
        case SimdIsa::AVX512_FMA:
            planar_axpy_f32_avx512(n, alpha, x_re, x_im, y_re, y_im);
            return;
        case SimdIsa::AVX2_FMA:
            planar_axpy_f32_avx2(n, alpha, x_re, x_im, y_re, y_im);
            return;
        default:
            break;
    }
#endif
    planar_axpy_f32_scalar(n, alpha, x_re, x_im, y_re, y_im);
}

c64 planar_dotc_f64(size_t n, const double* x_re, const double* x_im,
                    const double* y_re, const double* y_im) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    switch (detect_cpu_capabilities().best_isa) {
        case SimdIsa::AVX512_FMA:
            return planar_dotc_f64_avx512(n, x_re, x_im, y_re, y_im);
        case SimdIsa::AVX2_FMA:
            return planar_dotc_f64_avx2(n, x_re, x_im, y_re, y_im);
        default:
            break;
    }
#endif
    return planar_dotc_f64_scalar(n, x_re, x_im, y_re, y_im);
}

c64 planar_dotc_f32(size_t n, const float* x_re, const float* x_im,
                    const float* y_re, const float* y_im) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    switch (detect_cpu_capabilities().best_isa) {
        case SimdIsa::AVX512_FMA:
            return planar_dotc_f32_avx512(n, x_re, x_im, y_re, y_im);
        case SimdIsa::AVX2_FMA:
            return planar_dotc_f32_avx2(n, x_re, x_im, y_re, y_im);
        default:
            break;
    }
#endif
    return planar_dotc_f32_scalar(n, x_re, x_im, y_re, y_im);
}

void planar_diag_scale_f64(ConstPlanarView<double> X, const c64* diag,
                           PlanarView<double> Y) noexcept {
    for (int r = 0; r < X.rows; ++r) {
        const double dr = diag[r].real(), di = diag[r].imag();
        const double* xr = X.row_re(r);
        const double* xi = X.row_im(r);
        double* yr = Y.row_re(r);
        double* yi = Y.row_im(r);
        for (int c = 0; c < X.cols; ++c) {
            double r_val = xr[c], i_val = xi[c];
            yr[c] = dr * r_val - di * i_val;
            yi[c] = dr * i_val + di * r_val;
        }
    }
}

void planar_diag_scale_f32(ConstPlanarView<float> X, const c32* diag,
                           PlanarView<float> Y) noexcept {
    for (int r = 0; r < X.rows; ++r) {
        const float dr = diag[r].real(), di = diag[r].imag();
        const float* xr = X.row_re(r);
        const float* xi = X.row_im(r);
        float* yr = Y.row_re(r);
        float* yi = Y.row_im(r);
        for (int c = 0; c < X.cols; ++c) {
            float r_val = xr[c], i_val = xi[c];
            yr[c] = dr * r_val - di * i_val;
            yi[c] = dr * i_val + di * r_val;
        }
    }
}

void planar_small_gemm_accum_f64(int m, int k_dim, int q, const c64* A_rowmajor,
                                 ConstPlanarView<double> X, PlanarView<double> Y) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    switch (detect_cpu_capabilities().best_isa) {
        case SimdIsa::AVX512_FMA:
            planar_small_gemm_f64_avx512(m, k_dim, q, A_rowmajor, X, Y);
            return;
        case SimdIsa::AVX2_FMA:
            planar_small_gemm_f64_avx2(m, k_dim, q, A_rowmajor, X, Y);
            return;
        default:
            break;
    }
#endif
    planar_small_gemm_f64_scalar(m, k_dim, q, A_rowmajor, X, Y);
}

void planar_small_gemm_accum_f32(int m, int k_dim, int q, const c32* A_rowmajor,
                                 ConstPlanarView<float> X, PlanarView<float> Y) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    switch (detect_cpu_capabilities().best_isa) {
        case SimdIsa::AVX512_FMA:
            planar_small_gemm_f32_avx512(m, k_dim, q, A_rowmajor, X, Y);
            return;
        case SimdIsa::AVX2_FMA:
            planar_small_gemm_f32_avx2(m, k_dim, q, A_rowmajor, X, Y);
            return;
        default:
            break;
    }
#endif
    planar_small_gemm_f32_scalar(m, k_dim, q, A_rowmajor, X, Y);
}

// ============================================================================
// Runtime CUDA Backend Registration (Zero CUDA Header Dependencies)
// ============================================================================
namespace {
CudaBackendOps g_cuda_ops {};
std::atomic<bool> g_cuda_registered {false};
} // namespace

void register_cuda_backend(const CudaBackendOps& ops) noexcept {
    g_cuda_ops = ops;
    g_cuda_registered.store(true, std::memory_order_release);
}

const CudaBackendOps* get_cuda_backend() noexcept {
    return g_cuda_registered.load(std::memory_order_acquire) ? &g_cuda_ops : nullptr;
}

} // namespace korringa
