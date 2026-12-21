#include "taris/gpu.hpp"
#include "taris/mpse.hpp"
#include "taris/taris.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace taris::detail {
int complex_bessel_jy_impl(
    double z_re,
    double z_im,
    int lmax,
    double* out_j_re,
    double* out_j_im,
    double* out_y_re,
    double* out_y_im,
    double* out_dj_re,
    double* out_dj_im,
    double* out_dy_re,
    double* out_dy_im);
}  // namespace taris::detail

namespace taris::gpu {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kFourPi = 4.0 * kPi;
constexpr int kRk4Tile = 64;

/* =========================================================================
 * Persistent Thread-Safe GPU Context: Grow-only Scratch Arena, Pinned Host
 * Staging Buffer, Persistent Non-Blocking CUDA Stream, cuBLAS Handle, Events
 * ========================================================================= */
inline size_t align_up(size_t n, size_t a = 256) {
    return (n + a - 1) & ~(a - 1);
}

struct ArenaSizer {
    size_t offset = 0;
    size_t peak = 0;
    size_t align = 256;

    explicit ArenaSizer(size_t alignment = 256) : align(alignment) {}
    void rewind(size_t m) { offset = m; }

    template <typename T>
    void add(size_t count) {
        if (count == 0) return;
        const size_t off = align_up(offset, align);
        offset = off + count * sizeof(T);
        if (offset > peak) peak = offset;
    }
};

struct DeviceArena {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t offset = 0;
    size_t peak = 0;

    void reset_call() {
        offset = 0;
        peak = 0;
    }
    size_t mark() const { return offset; }
    void rewind(size_t m) { offset = m; }

    cudaError_t reserve(size_t needed_bytes) {
        const size_t req = align_up(needed_bytes, 256);
        if (req <= cap) return cudaSuccess;
        const size_t new_cap = std::max(req, cap + cap / 2);
        uint8_t* nb = nullptr;
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&nb), new_cap);
        if (err != cudaSuccess) {
            err = cudaMalloc(reinterpret_cast<void**>(&nb), req);
            if (err != cudaSuccess) return err;
            if (base) cudaFree(base);
            base = nb;
            cap = req;
            return cudaSuccess;
        }
        if (base) cudaFree(base);
        base = nb;
        cap = new_cap;
        return cudaSuccess;
    }

    template <typename T>
    T* alloc(size_t count) {
        if (count == 0) return nullptr;
        const size_t off = align_up(offset, 256);
        const size_t bytes = count * sizeof(T);
        offset = off + bytes;
        if (offset > peak) peak = offset;
        return reinterpret_cast<T*>(base + off);
    }

    double peak_mb() const {
        return static_cast<double>(peak) / (1024.0 * 1024.0);
    }
};

struct PinnedHostArena {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t offset = 0;

    void reset_call() { offset = 0; }
    size_t mark() const { return offset; }
    void rewind(size_t m) { offset = m; }

    cudaError_t reserve(size_t needed_bytes) {
        const size_t req = align_up(needed_bytes, 64);
        if (req <= cap) return cudaSuccess;
        const size_t new_cap = std::max(req, cap + cap / 2);
        uint8_t* nb = nullptr;
        cudaError_t err = cudaMallocHost(reinterpret_cast<void**>(&nb), new_cap);
        if (err != cudaSuccess) {
            err = cudaMallocHost(reinterpret_cast<void**>(&nb), req);
            if (err != cudaSuccess) return err;
            if (base) cudaFreeHost(base);
            base = nb;
            cap = req;
            return cudaSuccess;
        }
        if (base) cudaFreeHost(base);
        base = nb;
        cap = new_cap;
        return cudaSuccess;
    }

    template <typename T>
    T* alloc(size_t count) {
        if (count == 0) return nullptr;
        const size_t off = align_up(offset, 64);
        const size_t bytes = count * sizeof(T);
        offset = off + bytes;
        return reinterpret_cast<T*>(base + off);
    }
};

/* Bounded 8-slot LRU device cache for MPSE per-energy 1D Chebyshev tables (<= 4 MiB VRAM cap) */
struct DevMpseTable {
    double e_above_ef_ry;
    double rs_cut;
    double u_min;
    double u_max;
    double dilute_re_corr_scale;
    double dilute_im_scale;
    int rel_mode;
    int real_only;
    int n_panels;
    int pad0;
    double u_edges[mpse::MpseEnergyTable::kMaxPanels + 1];
    int deg_re[mpse::MpseEnergyTable::kMaxPanels];
    int deg_im[mpse::MpseEnergyTable::kMaxPanels];
    int sqrt_left[mpse::MpseEnergyTable::kMaxPanels];
    int sqrt_right[mpse::MpseEnergyTable::kMaxPanels];
    double c_re[mpse::MpseEnergyTable::kMaxPanels][mpse::MpseEnergyTable::kMaxDeg];
    double c_im[mpse::MpseEnergyTable::kMaxPanels][mpse::MpseEnergyTable::kMaxDeg];
};
static_assert(sizeof(DevMpseTable) % sizeof(double) == 0, "DevMpseTable must be 8-byte aligned");

constexpr size_t kMaxMpseCacheEntries = 8;
constexpr size_t kMaxMpseCacheBytes = 4ULL * 1024ULL * 1024ULL;

struct MpseCacheSlot {
    uint64_t key = 0;
    uint64_t last_used = 0;
    size_t bytes = 0;
    int n_e = 0;
    DevMpseTable* d_tables = nullptr;
};

struct GpuContext {
    std::mutex mtx;
    bool initialized = false;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    DeviceArena d_arena;
    PinnedHostArena h_arena;
    std::vector<MpseCacheSlot> mpse_cache;
    size_t mpse_cache_bytes = 0;
    uint64_t mpse_lru_tick = 0;

    ~GpuContext() {
        for (auto& s : mpse_cache) {
            if (s.d_tables) cudaFree(s.d_tables);
        }
        mpse_cache.clear();
        mpse_cache_bytes = 0;
    }

    DevMpseTable* find_mpse_cache(uint64_t key, int n_e) {
        const uint64_t tick = ++mpse_lru_tick;
        for (auto& slot : mpse_cache) {
            if (slot.key == key && slot.d_tables != nullptr && slot.n_e == n_e) {
                slot.last_used = tick;
                return slot.d_tables;
            }
        }
        return nullptr;
    }

    DevMpseTable* get_or_upload_mpse(
        uint64_t key,
        const std::vector<mpse::MpseEnergyTable>& host_tbls,
        cudaStream_t s) {
        const uint64_t tick = ++mpse_lru_tick;
        for (auto& slot : mpse_cache) {
            if (slot.key == key && slot.d_tables != nullptr &&
                slot.n_e == static_cast<int>(host_tbls.size())) {
                slot.last_used = tick;
                return slot.d_tables;
            }
        }
        const size_t need = host_tbls.size() * sizeof(DevMpseTable);
        if (need == 0 || need > kMaxMpseCacheBytes) {
            return nullptr;
        }
        while (!mpse_cache.empty() &&
               (mpse_cache.size() >= kMaxMpseCacheEntries || mpse_cache_bytes + need > kMaxMpseCacheBytes)) {
            size_t victim = 0;
            for (size_t i = 1; i < mpse_cache.size(); ++i) {
                if (mpse_cache[i].last_used < mpse_cache[victim].last_used) victim = i;
            }
            if (mpse_cache[victim].d_tables) cudaFree(mpse_cache[victim].d_tables);
            mpse_cache_bytes -= mpse_cache[victim].bytes;
            mpse_cache.erase(mpse_cache.begin() + static_cast<ptrdiff_t>(victim));
        }
        DevMpseTable* d_ptr = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_ptr), need) != cudaSuccess) {
            return nullptr;
        }
        std::vector<DevMpseTable> packed(host_tbls.size());
        for (size_t ie = 0; ie < host_tbls.size(); ++ie) {
            const auto& src = host_tbls[ie];
            auto& dst = packed[ie];
            dst.e_above_ef_ry = src.e_above_ef_ry;
            dst.rs_cut = src.rs_cut;
            dst.u_min = src.u_min;
            dst.u_max = src.u_max;
            dst.dilute_re_corr_scale = src.dilute_re_corr_scale;
            dst.dilute_im_scale = src.dilute_im_scale;
            dst.rel_mode = src.rel_mode;
            dst.real_only = src.real_only ? 1 : 0;
            dst.n_panels = src.n_panels;
            dst.pad0 = 0;
            std::memcpy(dst.u_edges, src.u_edges, sizeof(dst.u_edges));
            std::memcpy(dst.deg_re, src.deg_re, sizeof(dst.deg_re));
            std::memcpy(dst.deg_im, src.deg_im, sizeof(dst.deg_im));
            for (int p = 0; p < mpse::MpseEnergyTable::kMaxPanels; ++p) {
                dst.sqrt_left[p] = src.sqrt_left[p] ? 1 : 0;
                dst.sqrt_right[p] = src.sqrt_right[p] ? 1 : 0;
            }
            std::memcpy(dst.c_re, src.c_re, sizeof(dst.c_re));
            std::memcpy(dst.c_im, src.c_im, sizeof(dst.c_im));
        }
        if (cudaMemcpyAsync(d_ptr, packed.data(), need, cudaMemcpyHostToDevice, s) != cudaSuccess) {
            cudaFree(d_ptr);
            return nullptr;
        }
        mpse_cache.push_back(MpseCacheSlot{key, tick, need, static_cast<int>(host_tbls.size()), d_ptr});
        mpse_cache_bytes += need;
        return d_ptr;
    }

    bool ensure_init() {
        if (initialized) return true;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            return false;
        }
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            cudaStreamDestroy(stream);
            stream = nullptr;
            return false;
        }
        cublasSetStream(cublas, stream);
        if (cudaEventCreate(&ev_start) != cudaSuccess ||
            cudaEventCreate(&ev_stop) != cudaSuccess) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop) cudaEventDestroy(ev_stop);
            cublasDestroy(cublas);
            cudaStreamDestroy(stream);
            ev_start = ev_stop = nullptr;
            cublas = nullptr;
            stream = nullptr;
            return false;
        }
        initialized = true;
        return true;
    }
};

GpuContext& gpu_ctx() {
    /* Intentional heap singleton: avoids static destruction order crash with libcuda.so at exit */
    static GpuContext* ctx = new GpuContext();
    return *ctx;
}

/* -------------------------------------------------------------------------
 * Complex helper struct usable in both double and float on device
 * ------------------------------------------------------------------------- */
template <typename T>
struct DevComplex {
    T re;
    T im;

    __host__ __device__ DevComplex() = default;
    __host__ __device__ DevComplex(T r, T i) : re(r), im(i) {}
    __host__ __device__ explicit DevComplex(T r) : re(r), im(T(0)) {}

    __host__ __device__ DevComplex operator+(const DevComplex& o) const {
        return DevComplex(re + o.re, im + o.im);
    }
    __host__ __device__ DevComplex operator-(const DevComplex& o) const {
        return DevComplex(re - o.re, im - o.im);
    }
    __host__ __device__ DevComplex operator-() const {
        return DevComplex(-re, -im);
    }
    __host__ __device__ DevComplex operator*(const DevComplex& o) const {
        return DevComplex(re * o.re - im * o.im, re * o.im + im * o.re);
    }
    __host__ __device__ DevComplex operator*(T s) const {
        return DevComplex(re * s, im * s);
    }
    __host__ __device__ DevComplex operator/(const DevComplex& o) const {
        const T ar = fabs(o.re);
        const T ai = fabs(o.im);
        if (ar == T(0) && ai == T(0)) return DevComplex(T(0), T(0));
        if (ar >= ai) {
            const T r = o.im / o.re;
            const T den = o.re + o.im * r;
            return DevComplex((re + im * r) / den, (im - re * r) / den);
        } else {
            const T r = o.re / o.im;
            const T den = o.im + o.re * r;
            return DevComplex((re * r + im) / den, (im * r - re) / den);
        }
    }
    __host__ __device__ DevComplex& operator+=(const DevComplex& o) {
        re += o.re;
        im += o.im;
        return *this;
    }
    __host__ __device__ T abs_val() const {
        return hypot(re, im);
    }
};

template <typename T>
__host__ __device__ inline DevComplex<T> operator*(T s, const DevComplex<T>& z) {
    return DevComplex<T>(s * z.re, s * z.im);
}

template <typename T>
__device__ inline DevComplex<T> dev_rcp(const DevComplex<T>& o) {
    const T ar = fabs(o.re);
    const T ai = fabs(o.im);
    if (ar == T(0) && ai == T(0)) return DevComplex<T>(T(0), T(0));
    if (ar >= ai) {
        const T r = o.im / o.re;
        const T inv_den = T(1) / (o.re + o.im * r);
        return DevComplex<T>(inv_den, -r * inv_den);
    } else {
        const T r = o.re / o.im;
        const T inv_den = T(1) / (o.im + o.re * r);
        return DevComplex<T>(r * inv_den, -inv_den);
    }
}

/* =========================================================================
 * Kernel 1: Pure GPU Lowdin Basis Tabulation + Stacked GEMM + Direct Fallback
 * ========================================================================= */
inline double eval_g_arr_host(const double* arr, size_t n, double r0, double inv_h, double s, double zero_val) {
    if (s <= r0) return zero_val;
    const double pos = std::log(s / r0) * inv_h;
    const size_t idx = std::min(static_cast<size_t>(pos), n - 2);
    if (n < 4) {
        const double t = pos - static_cast<double>(idx);
        return (1.0 - t) * arr[idx] + t * arr[idx + 1];
    }
    size_t i0 = (idx == 0) ? 0 : idx - 1;
    if (i0 + 3 >= n) i0 = n - 4;
    const double u = pos - static_cast<double>(i0);
    const double u0 = u;
    const double u1 = u - 1.0;
    const double u2 = u - 2.0;
    const double u3 = u - 3.0;
    const double l0 = -(u1 * u2 * u3) * (1.0 / 6.0);
    const double l1 =  (u0 * u2 * u3) * 0.5;
    const double l2 = -(u0 * u1 * u3) * 0.5;
    const double l3 =  (u0 * u1 * u2) * (1.0 / 6.0);
    return l0 * arr[i0] + l1 * arr[i0 + 1] + l2 * arr[i0 + 2] + l3 * arr[i0 + 3];
}

void build_species_tables_fast(
    const atomic::AtomSolution& at,
    std::vector<double>& out_fv,
    std::vector<double>& out_frho,
    std::vector<double>& out_gv,
    std::vector<double>& out_grho) {
    const size_t n = at.r.size();
    out_fv.assign(n, 0.0);
    out_frho.assign(n, 0.0);
    out_gv.resize(n);
    out_grho.resize(n);
    if (n < 2) return;
    const double r0 = at.r.front();
    const double inv_h = static_cast<double>(n - 1) / std::log(at.r.back() / r0);
    for (size_t i = 0; i < n; ++i) {
        out_gv[i] = at.r[i] * at.v_coul_ry[i];
        out_grho[i] = at.rho_rad[i] / at.r[i];
    }
    const double gv0 = out_gv[0];
    {
        const double x1 = at.r[0];
        out_fv[0] = (x1 / 6.0) * (6.0 * gv0);
        out_frho[0] = (x1 / 6.0) * (5.0 * out_grho[0]);
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        const double x0 = at.r[i];
        const double x1 = at.r[i + 1];
        const double xm = 0.5 * (x0 + x1);
        const double w = (x1 - x0) / 6.0;
        const double gv_m = eval_g_arr_host(out_gv.data(), n, r0, inv_h, xm, gv0);
        const double gr_m = eval_g_arr_host(out_grho.data(), n, r0, inv_h, xm, out_grho[0]);
        out_fv[i + 1] = out_fv[i] + w * (out_gv[i] + 4.0 * gv_m + out_gv[i + 1]);
        out_frho[i + 1] = out_frho[i] + w * (out_grho[i] + 4.0 * gr_m + out_grho[i + 1]);
    }
}

/* Shared-index cubic Lagrange evaluation of a pair of arrays on the same log grid */
template <typename T>
__device__ inline void dev_eval_cubic_log_pair(
    const T* arr_a,
    const T* arr_b,
    int n,
    T r0,
    T inv_h,
    T s,
    T zero_a,
    T zero_b,
    T tail_a,
    T tail_b,
    T& out_a,
    T& out_b) {
    if (s <= T(0)) {
        out_a = zero_a;
        out_b = zero_b;
        return;
    }
    if (s <= r0) {
        const T frac = s / r0;
        out_a = zero_a + frac * (arr_a[0] - zero_a);
        out_b = zero_b + frac * (arr_b[0] - zero_b);
        return;
    }
    const T pos = log(s / r0) * inv_h;
    int idx = static_cast<int>(floor(pos));
    if (idx >= n - 1) {
        out_a = tail_a;
        out_b = tail_b;
        return;
    }
    if (idx < 0) idx = 0;
    if (n < 4) {
        const T t = pos - static_cast<T>(idx);
        const T omt = T(1) - t;
        out_a = omt * arr_a[idx] + t * arr_a[idx + 1];
        out_b = omt * arr_b[idx] + t * arr_b[idx + 1];
        return;
    }
    int i0 = (idx == 0) ? 0 : (idx - 1);
    if (i0 + 3 >= n) i0 = n - 4;
    const T u = pos - static_cast<T>(i0);
    const T u0 = u;
    const T u1 = u - T(1);
    const T u2 = u - T(2);
    const T u3 = u - T(3);
    const T l0 = -(u1 * u2 * u3) * T(1.0 / 6.0);
    const T l1 =  (u0 * u2 * u3) * T(0.5);
    const T l2 = -(u0 * u1 * u3) * T(0.5);
    const T l3 =  (u0 * u1 * u2) * T(1.0 / 6.0);
    out_a = l0 * arr_a[i0] + l1 * arr_a[i0 + 1] + l2 * arr_a[i0 + 2] + l3 * arr_a[i0 + 3];
    out_b = l0 * arr_b[i0] + l1 * arr_b[i0 + 1] + l2 * arr_b[i0 + 2] + l3 * arr_b[i0 + 3];
}

template <typename T>
__device__ inline void dev_lowdin_pair(
    T d,
    T r,
    int ns,
    T r0,
    T r_tail,
    T inv_h,
    const T* fv,
    const T* frho,
    const T* gv,
    const T* grho,
    T fv_tail,
    T frho_tail,
    T& out_v,
    T& out_rho_rad) {
    const T a = fabs(d - r);
    if (a >= r_tail) {
        out_v = T(0);
        out_rho_rad = T(0);
        return;
    }
    const T b_raw = d + r;
    const T b = (b_raw < r_tail) ? b_raw : r_tail;
    if (b <= a) {
        out_v = T(0);
        out_rho_rad = T(0);
        return;
    }

    const T gx0 = T(0.33998104358485626);
    const T gx1 = T(0.86113631159405258);
    const T gw0 = T(0.65214515486254614);
    const T gw1 = T(0.34785484513745386);
    const T gv0 = gv[0];

    if (b_raw < r_tail && r < T(0.05) * d) {
        T va, ra, vb, rb;
        dev_eval_cubic_log_pair(gv, grho, ns, r0, inv_h, d - r * gx0, gv0, T(0), T(0), T(0), va, ra);
        dev_eval_cubic_log_pair(gv, grho, ns, r0, inv_h, d + r * gx0, gv0, T(0), T(0), T(0), vb, rb);
        T sum_gv = gw0 * (va + vb);
        T sum_gr = gw0 * (ra + rb);
        dev_eval_cubic_log_pair(gv, grho, ns, r0, inv_h, d - r * gx1, gv0, T(0), T(0), T(0), va, ra);
        dev_eval_cubic_log_pair(gv, grho, ns, r0, inv_h, d + r * gx1, gv0, T(0), T(0), T(0), vb, rb);
        sum_gv += gw1 * (va + vb);
        sum_gr += gw1 * (ra + rb);
        const T inv_d = T(1) / d;
        out_v = (T(0.5) * sum_gv) * inv_d;
        out_rho_rad = (r * r * inv_d) * (T(0.5) * sum_gr);
    } else if ((b - a) <= T(0.1) * fmax(T(1.0), d)) {
        const T mid = T(0.5) * (a + b);
        const T half = T(0.5) * (b - a);
        T va, ra, vb, rb;
        dev_eval_cubic_log_pair(gv, grho, ns, r0, inv_h, mid - half * gx0, gv0, T(0), T(0), T(0), va, ra);
        dev_eval_cubic_log_pair(gv, grho, ns, r0, inv_h, mid + half * gx0, gv0, T(0), T(0), T(0), vb, rb);
        T sum_gv = gw0 * (va + vb);
        T sum_gr = gw0 * (ra + rb);
        dev_eval_cubic_log_pair(gv, grho, ns, r0, inv_h, mid - half * gx1, gv0, T(0), T(0), T(0), va, ra);
        dev_eval_cubic_log_pair(gv, grho, ns, r0, inv_h, mid + half * gx1, gv0, T(0), T(0), T(0), vb, rb);
        sum_gv += gw1 * (va + vb);
        sum_gr += gw1 * (ra + rb);
        const T inv_2d = T(0.5) / d;
        out_v = (inv_2d / r) * (half * sum_gv);
        out_rho_rad = (r * inv_2d) * (half * sum_gr);
    } else {
        T fv_a, fr_a, fv_b, fr_b;
        dev_eval_cubic_log_pair(fv, frho, ns, r0, inv_h, a, T(0), T(0), fv_tail, frho_tail, fv_a, fr_a);
        if (b_raw >= r_tail) {
            fv_b = fv_tail;
            fr_b = frho_tail;
        } else {
            dev_eval_cubic_log_pair(fv, frho, ns, r0, inv_h, b, T(0), T(0), fv_tail, frho_tail, fv_b, fr_b);
        }
        const T inv_2d = T(0.5) / d;
        out_v = (inv_2d / r) * (fv_b - fv_a);
        out_rho_rad = (r * inv_2d) * (fr_b - fr_a);
    }
}

__device__ inline void atomicMaxFloatPos(float* addr, float val) {
    atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
}

/* Pure GPU stacked basis tabulation kernel:
 * Builds B_stack[2*nr_pad, M] column-major directly from species antiderivative tables.
 * Row [0 .. nr-1]         = B_V(d_m, r_k)
 * Row [nr_pad .. nr_pad+nr-1] = B_rho_vol(d_m, r_k) = B_rho_rad(d_m, r_k) / (4*pi*r_k^2)
 * Padded rows are zeroed so a single cublasGemm/cublasGemmEx computes V and rho together.
 */
template <typename T, bool TrackMax>
__global__ void build_lowdin_basis_stacked_kernel(
    int M,
    int nr,
    int nr_pad,
    T d_lo,
    T h_d,
    const T* __restrict__ r_dst,
    int ns,
    T r0,
    T r_tail,
    T inv_h,
    const T* __restrict__ fv,
    const T* __restrict__ frho,
    const T* __restrict__ gv,
    const T* __restrict__ grho,
    T* __restrict__ out_B_stack,
    float* __restrict__ out_max_VR) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M) return;

    const size_t nr2 = static_cast<size_t>(2) * nr_pad;
    const size_t col_off = static_cast<size_t>(m) * nr2;

    float lv = 0.0f;
    float lr = 0.0f;
    if (k < nr) {
        const T dm = d_lo * exp(static_cast<T>(m) * h_d);
        const T rk = r_dst[k];
        T vv = T(0);
        T rr = T(0);
        dev_lowdin_pair<T>(
            dm, rk, ns, r0, r_tail, inv_h, fv, frho, gv, grho,
            fv[ns - 1], frho[ns - 1], vv, rr);
        const T rho_vol = rr / (T(kFourPi) * rk * rk);
        out_B_stack[col_off + k] = vv;
        out_B_stack[col_off + nr_pad + k] = rho_vol;
        if constexpr (TrackMax) {
            lv = fabsf(static_cast<float>(vv));
            lr = fabsf(static_cast<float>(rho_vol));
        }
    } else if (k < nr_pad) {
        out_B_stack[col_off + k] = T(0);
        out_B_stack[col_off + nr_pad + k] = T(0);
    }

    if constexpr (TrackMax) {
        /* Warp-level reduction before global atomicMax */
        for (int off = 16; off > 0; off >>= 1) {
            lv = fmaxf(lv, __shfl_down_sync(0xffffffffu, lv, off));
            lr = fmaxf(lr, __shfl_down_sync(0xffffffffu, lr, off));
        }
        __shared__ float sm_v[16];
        __shared__ float sm_r[16];
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int n_warps = (blockDim.x + 31) >> 5;
        if (lane == 0) {
            sm_v[warp] = lv;
            sm_r[warp] = lr;
        }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < n_warps) ? sm_v[lane] : 0.0f;
            float br = (lane < n_warps) ? sm_r[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                bv = fmaxf(bv, __shfl_down_sync(0xffffffffu, bv, off));
                br = fmaxf(br, __shfl_down_sync(0xffffffffu, br, off));
            }
            if (lane == 0) {
                if (bv > 0.0f) atomicMaxFloatPos(out_max_VR + 0, bv);
                if (br > 0.0f) atomicMaxFloatPos(out_max_VR + 1, br);
            }
        }
    }
}

/* Convert stacked B[2*nr_pad, M] float -> __half with independent per-half dynamic scaling */
__global__ void scale_B_f32_to_f16_stacked_kernel(
    int nr2,
    int nr_pad,
    int M,
    const float* __restrict__ max_VR,
    const float* __restrict__ src,
    __half* __restrict__ dst) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(nr2) * M;
    if (idx >= total) return;
    const int row = static_cast<int>(idx % static_cast<size_t>(nr2));
    const float mv = (row < nr_pad) ? max_VR[0] : max_VR[1];
    const float s = (mv > 1e-30f) ? (512.0f / mv) : 1.0f;
    dst[idx] = __float2half(src[idx] * s);
}

__global__ void float_to_half_kernel(size_t n, float scale, const float* __restrict__ src, __half* __restrict__ dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half(src[i] * scale);
    }
}

/* Accumulate scaled C_stack[2*nr_pad, ng_pad] into FP64 group accumulators d_acc_v, d_acc_rho_vol */
template <typename TC, bool UseDynamicScale>
__global__ void accum_C_stack_to_group_kernel(
    int ng,
    int nr,
    int nr_pad,
    float inv_sW,
    const float* __restrict__ max_VR,
    const TC* __restrict__ C_stack,
    double* __restrict__ acc_dv,
    double* __restrict__ acc_drho_vol) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (k >= nr || g >= ng) return;

    const size_t nr2 = static_cast<size_t>(2) * nr_pad;
    const size_t c_off = static_cast<size_t>(g) * nr2;
    const size_t a_off = static_cast<size_t>(g) * nr + k;

    if constexpr (UseDynamicScale) {
        const float mv = max_VR[0];
        const float mr = max_VR[1];
        const double sv = (mv > 1e-30f) ? (static_cast<double>(inv_sW) * (static_cast<double>(mv) / 512.0)) : static_cast<double>(inv_sW);
        const double sr = (mr > 1e-30f) ? (static_cast<double>(inv_sW) * (static_cast<double>(mr) / 512.0)) : static_cast<double>(inv_sW);
        acc_dv[a_off] += static_cast<double>(C_stack[c_off + k]) * sv;
        acc_drho_vol[a_off] += static_cast<double>(C_stack[c_off + nr_pad + k]) * sr;
    } else {
        acc_dv[a_off] += static_cast<double>(C_stack[c_off + k]);
        acc_drho_vol[a_off] += static_cast<double>(C_stack[c_off + nr_pad + k]);
    }
}

/* Direct Lowdin CSR kernel (used for tiny groups ng < 4 where GEMM overhead isn't amortized) */
template <typename T>
__global__ void lowdin_direct_kernel(
    int n_proto,
    int nr_dst,
    const int* __restrict__ proto_nr_need,
    const int* __restrict__ proto_r_offset,
    const T* __restrict__ all_r_dst,
    const int* __restrict__ csr_offsets,
    const int* __restrict__ csr_nbr_sp,
    const T* __restrict__ csr_nbr_d,
    const int* __restrict__ sp_n,
    const int* __restrict__ sp_offset,
    const T* __restrict__ sp_r0,
    const T* __restrict__ sp_rtail,
    const T* __restrict__ sp_inv_h,
    const T* __restrict__ all_fv,
    const T* __restrict__ all_frho,
    const T* __restrict__ all_gv,
    const T* __restrict__ all_grho,
    T* __restrict__ out_dv_env,
    T* __restrict__ out_drho_env) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_proto * nr_dst;
    if (tid >= total) return;

    const int pid = tid / nr_dst;
    const int k = tid % nr_dst;
    if (k >= proto_nr_need[pid]) return;

    const int out_idx = proto_r_offset[pid] + k;
    const T r = all_r_dst[out_idx];
    const int e_start = csr_offsets[pid];
    const int e_end = csr_offsets[pid + 1];

    T acc_v = T(0);
    T acc_rho = T(0);

    for (int e = e_start; e < e_end; ++e) {
        const T d = csr_nbr_d[e];
        const int sp = csr_nbr_sp[e];
        const int ns = sp_n[sp];
        const int off = sp_offset[sp];
        T vv = T(0);
        T rr = T(0);
        dev_lowdin_pair<T>(
            d, r, ns, sp_r0[sp], sp_rtail[sp], sp_inv_h[sp],
            all_fv + off, all_frho + off, all_gv + off, all_grho + off,
            all_fv[off + ns - 1], all_frho[off + ns - 1], vv, rr);
        acc_v += vv;
        acc_rho += rr;
    }

    out_dv_env[out_idx] = acc_v;
    out_drho_env[out_idx] = acc_rho;
}

/* =========================================================================
 * Kernel 2A: Optical Exchange-Correlation Self-Energy on GPU
 * ========================================================================= */
template <typename T>
struct DevHlParams {
    T wp2;
    T xk;
    T eta2;
};

template <typename T>
__device__ inline T dev_hl_f1(T x, const DevHlParams<T>& p) {
    const T yi = T(1) / x;
    const T yi2 = yi * yi;
    const T wq = sqrt(p.wp2 + T(1.0 / 3.0) * yi2 + T(0.25) * yi2 * yi2);
    const T t2 = p.xk * yi * T(-1) + T(0.5) * yi2 + wq;
    const T t1 = t2 + T(2) * p.xk * yi;
    const T diff_prod = (T(2) * p.xk * yi) * (t1 + t2);
    const T den = t2 * t2 + p.eta2;
    const T u = diff_prod / den;
    return T(0.5) * log1p(fmax(u, T(-0.999999))) * yi / wq;
}

template <typename T>
__device__ inline T dev_hl_f2(T x, const DevHlParams<T>& p) {
    const T x2 = x * x;
    const T xk2 = p.xk * p.xk;
    const T wq = sqrt(p.wp2 + T(1.0 / 3.0) * x2 + T(0.25) * x2 * x2);
    const T t1 = T(0.5) * (T(1) - xk2) - wq;
    const T t2 = -p.xk * x + T(0.5) * x2 - wq;
    const T t3 = t2 + T(2) * wq;
    const T t4 = t1 + T(2) * wq;
    const T ratio =
        ((t1 * t1 + p.eta2) * (t3 * t3 + p.eta2)) /
        ((t2 * t2 + p.eta2) * (t4 * t4 + p.eta2));
    return T(0.5) * log(ratio) / (wq * x);
}

template <typename T>
__device__ inline T dev_hl_f3(T x, const DevHlParams<T>& p) {
    const T x2 = x * x;
    const T wq = sqrt(p.wp2 + T(1.0 / 3.0) * x2 + T(0.25) * x2 * x2);
    const T t2 = -p.xk * x + T(0.5) * x2 + wq;
    const T t1 = t2 + T(2) * p.xk * x;
    const T diff_prod = (T(2) * p.xk * x) * (t1 + t2);
    const T den = t2 * t2 + p.eta2;
    const T u = diff_prod / den;
    if (fabs(u) < T(1e-4)) {
        return p.xk * (t1 + t2) * (T(1) - T(0.5) * u) / (wq * den);
    }
    return T(0.5) * log1p(fmax(u, T(-0.999999))) / (wq * x);
}

template <typename T, int Kind>
__device__ inline T dev_eval_hl_integrand(T x, const DevHlParams<T>& p) {
    if constexpr (Kind == 1) return dev_hl_f1(x, p);
    else if constexpr (Kind == 2) return dev_hl_f2(x, p);
    else return dev_hl_f3(x, p);
}

template <typename T>
struct Seg {
    T lo;
    T hi;
    int depth;
};

template <typename T, int Kind>
__device__ T dev_adaptive_gauss8_16(T a, T b, const DevHlParams<T>& p, T tol, int max_depth) {
    const T kW8[4] = {
        T(0.10122853629037626), T(0.22238103445337447), T(0.31370664587788729), T(0.36268378337836198)
    };
    const T kX8[4] = {
        T(0.96028985649753623), T(0.79666647741362674), T(0.52553240991632899), T(0.18343464249564980)
    };
    const T kW16[8] = {
        T(0.02715245941175409), T(0.06225352393864789), T(0.09515851168249278), T(0.12462897125553387),
        T(0.14959598881657673), T(0.16915651939500254), T(0.18260341504492359), T(0.18945061045506850)
    };
    const T kX16[8] = {
        T(0.98940093499164993), T(0.94457502307323258), T(0.86563120238783174), T(0.75540440835500303),
        T(0.61787624440264375), T(0.45801677765722739), T(0.28160355077925891), T(0.09501250983763744)
    };

    if (fabs(b - a) <= T(1e-12) * fmax(T(1), fabs(b))) return T(0);
    const T min_sub = (sizeof(T) == 8 ? T(1e-11) : T(1e-6)) * fabs(b - a);

    Seg<T> stack[28];
    int sp = 0;
    stack[sp++] = Seg<T>{a, b, 0};
    T acc = T(0);

    while (sp > 0) {
        const Seg<T> cur = stack[--sp];
        const T mid = T(0.5) * (cur.lo + cur.hi);
        const T half = T(0.5) * (cur.hi - cur.lo);
        T s8 = T(0);
        for (int i = 0; i < 4; ++i) {
            const T dx = half * kX8[i];
            s8 += kW8[i] * (dev_eval_hl_integrand<T, Kind>(mid + dx, p) +
                            dev_eval_hl_integrand<T, Kind>(mid - dx, p));
        }
        s8 *= half;

        T s16 = T(0);
        for (int i = 0; i < 8; ++i) {
            const T dx = half * kX16[i];
            s16 += kW16[i] * (dev_eval_hl_integrand<T, Kind>(mid + dx, p) +
                              dev_eval_hl_integrand<T, Kind>(mid - dx, p));
        }
        s16 *= half;

        if (fabs(s16 - s8) <= tol * (T(1) + fabs(s16)) ||
            cur.depth >= max_depth || fabs(half) <= min_sub || sp + 2 >= 28) {
            acc += s16;
        } else {
            stack[sp++] = Seg<T>{mid, cur.hi, cur.depth + 1};
            stack[sp++] = Seg<T>{cur.lo, mid, cur.depth + 1};
        }
    }
    return acc;
}

template <typename T>
__device__ T dev_eval_dirac_hara_real(T rs, T e_above_ef_ry) {
    const T alpha_hl = cbrt(T(4.0 / (9.0 * kPi)));
    const T kf = T(1) / (alpha_hl * rs);
    const T ef = kf * kf;
    const T eps = (e_above_ef_ry <= T(0)) ? T(0) : (e_above_ef_ry / ef);
    const T eta = sqrt(T(1) + eps);

    T bracket;
    const T near_tol = (sizeof(T) >= 8) ? T(1e-7) : T(1e-4);
    if (fabs(eta - T(1)) < near_tol) {
        const T d = (eps > T(0)) ? (eps / (eta + T(1))) : T(0);
        const T d_floor = (sizeof(T) >= 8) ? T(1e-15) : T(1e-12);
        bracket = T(0.5) + T(0.5) * d * log(T(0.5) * fmax(fabs(d), d_floor));
    } else if (eta < T(1e-4)) {
        bracket = T(1) - (eta * eta) / T(3);
    } else {
        bracket = T(0.5) + ((T(1) - eta * eta) / (T(4) * eta)) * log(fabs((T(1) + eta) / (T(1) - eta)));
    }
    return -(T(4) * kf / T(kPi)) * bracket;
}

template <typename T>
__device__ void dev_eval_hl(
    T rs,
    T e_above_ef_ry,
    bool need_re,
    bool need_im,
    T* out_re,
    T* out_im) {
    const T alpha_hl = cbrt(T(4.0 / (9.0 * kPi)));
    const T sqrt3 = sqrt(T(3));
    const T ef = T(1) / ((alpha_hl * rs) * (alpha_hl * rs));
    const T eps = (e_above_ef_ry <= T(0)) ? T(0) : (e_above_ef_ry / ef);
    const T xk = sqrt(T(1) + eps);
    const T wp2 = T(4) * alpha_hl * rs / (T(3) * T(kPi));
    const T wp = sqrt(wp2);
    const T xk2 = T(1) + eps;
    const T xkm = (eps > T(0)) ? (eps / (xk + T(1))) : T(0);
    const T xkp = xk + T(1);

    if (need_re) {
        const T eta2 = (sizeof(T) == 8) ? T(1e-10) : T(1e-7);
        const T tol = (sizeof(T) == 8) ? T(1e-8) : T(1e-5);
        const int max_d = (sizeof(T) == 8) ? 20 : 12;
        const T xkpi = T(1) / xkp;
        const T flg = log((xkp + eta2) / (fmax(T(1e-14), xkm) + eta2));
        const T edxc = (-eps / xk) * T(0.5) * flg;
        const T vedx = T(1.5) * wp2 * (T(1) + edxc);

        const DevHlParams<T> hp{wp2, xk, eta2};
        T vsex = T(0);
        if (xkp > xkm) {
            vsex = T(0.75) * wp2 * wp2 / xk *
                   dev_adaptive_gauss8_16<T, 2>(fmax(xkm, T(1e-12)), xkp, hp, tol, max_d);
        }
        const T vch1 = dev_adaptive_gauss8_16<T, 3>(T(1e-12), xkp, hp, tol, max_d);
        const T vch2 = dev_adaptive_gauss8_16<T, 1>(T(1e-12), xkpi, hp, tol, max_d);
        const T vch = T(0.75) * wp2 * wp2 / xk * (vch1 + vch2);
        *out_re = -ef * (vedx + vsex + vch);
    }

    if (need_im) {
        const T ts2 = T(729);
        const T t2 = T(32);
        T xkl = T(0);
        if (wp2 < t2 / ts2) {
            const T c1 = ts2 * wp2 / T(16);
            const T c_arg = fmin(T(1), fmax(T(-1), T(1) - c1));
            const T phit = acos(c_arg) * T(1.0 / 3.0);
            xkl = T(1) + T(2.0 / 9.0) * (T(-1) + cos(phit) + sqrt3 * sin(phit));
        } else {
            const T q = (T(16) - ts2 * wp2) / T(54);
            const T del = (ts2 * wp2 - t2) * wp2 / T(4);
            const T srdel = sqrt(fmax(T(0), del));
            const T v2 = -q - srdel;
            const T v1 = -q + srdel;
            xkl = T(7.0 / 9.0) + T(1.0 / 3.0) * (
                pow(fmax(T(0), v1), T(1.0 / 3.0)) +
                copysign(pow(fabs(v2), T(1.0 / 3.0)), v2));
        }

        if (xk <= xkl) {
            *out_im = T(0);
        } else {
            const T xk2m1 = eps;
            const T rad_m2 = T(4.0 / 9.0) - T(4) * wp2 + xk2m1 * xk2m1;
            const T xm2 = T(-2.0 / 3.0) + sqrt(fmax(T(0), rad_m2));
            const T xkm13 = xk2 - T(1.0 / 3.0);
            const T denom = T(2) * xkm13 * xkm13 * xkm13;
            if (denom <= T(1e-12) || xm2 <= T(0)) {
                *out_im = T(0);
            } else {
                const T c1 = (T(27) * xk2 * wp2) / denom;
                const T c_arg = fmin(T(1), fmax(T(-1), T(1) - c1));
                const T phit = T(1.0 / 3.0) * acos(c_arg);
                const T xk1 = (T(1) - cos(phit) + sqrt3 * sin(phit)) * xkm13 / (T(3) * xk);
                const T xk12 = xk1 * xk1;
                const T an = xm2 * (xk12 * (T(1) - T(3) * wp) + T(6) * wp * (wp + xk * xk1));
                const T ad = xk12 * (xm2 + T(3) * wp * (xk2m1 + T(2) * wp));
                if (an > T(0) && ad > T(0) && an > ad) {
                    *out_im = ef * (T(3.0 * kPi / 8.0) * (wp * wp * wp) / xk * log(an / ad));
                } else {
                    *out_im = T(0);
                }
            }
        }
    }
}

template <typename T>
__device__ inline T dev_eval_cheb(const double* c, int n, T a, T b, T x) {
    T t = (T(2) * x - (a + b)) / (b - a);
    if (t < T(-1)) t = T(-1);
    if (t > T(1)) t = T(1);
    T b1 = T(0);
    T b2 = T(0);
    for (int j = n - 1; j >= 1; --j) {
        const T b0 = T(2) * t * b1 - b2 + static_cast<T>(c[j]);
        b2 = b1;
        b1 = b0;
    }
    return t * b1 - b2 + static_cast<T>(c[0]);
}

template <typename T>
__device__ inline T dev_eval_hl_real_table(
    int ie,
    T rs_safe,
    T u_rs,
    const double* hl_meta,
    const double* hl_coeffs,
    const int* hl_n) {
    const double* m = hl_meta + ie * 8;
    const double rs_min_d = m[0];
    const double rs_max_d = m[1];
    const double rs_d = static_cast<double>(rs_safe);
    if (rs_d < rs_min_d * (1.0 - 1e-6) || rs_d > rs_max_d * (1.0 + 1e-6)) {
        return T(0);
    }
    const T u_min = static_cast<T>(m[2]);
    const T u_max = static_cast<T>(m[3]);
    const T u_clamped = fmin(fmax(u_rs, u_min), u_max);
    const bool has_cusp = (m[4] > 0.5);
    const T u_cusp = static_cast<T>(m[5]);
    const T s_left_max = static_cast<T>(m[6]);
    const T s_right_max = static_cast<T>(m[7]);
    const int n_left = hl_n[ie * 2];
    const int n_right = hl_n[ie * 2 + 1];
    const int K = mt::HlEnergyTable::kMaxCoeffs;
    const double* c_left = hl_coeffs + (ie * 2) * K;
    const double* c_right = c_left + K;
    if (!has_cusp) {
        return dev_eval_cheb<T>(c_left, n_left, u_min, u_max, u_clamped);
    }
    if (u_clamped <= u_cusp) {
        return dev_eval_cheb<T>(c_left, n_left, T(0), s_left_max, sqrt(fmax(T(0), u_cusp - u_clamped)));
    }
    return dev_eval_cheb<T>(c_right, n_right, T(0), s_right_max, sqrt(fmax(T(0), u_clamped - u_cusp)));
}

/* Precompute prototype-invariant rs and u_rs = log(rs) once per prototype */
__global__ void compute_proto_rs_kernel(
    int n_proto,
    int nr,
    const int* __restrict__ proto_i_eval_max,
    const double* __restrict__ proto_r,
    const double* __restrict__ proto_rho_rad,
    double* __restrict__ proto_rs,
    double* __restrict__ proto_u_rs) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_proto * nr;
    if (tid >= total) return;
    const int ip = tid / nr;
    const int k = tid % nr;
    if (k >= proto_i_eval_max[ip]) {
        proto_rs[tid] = 1.0;
        proto_u_rs[tid] = 0.0;
        return;
    }
    const double ri = proto_r[tid];
    const double rho_i = fmax(1e-30, proto_rho_rad[tid] / (kFourPi * ri * ri));
    const double rs_i = fmax(cbrt(3.0 / (kFourPi * rho_i)), 1e-6);
    proto_rs[tid] = rs_i;
    proto_u_rs[tid] = log(rs_i);
}

/* Evaluates V_opt and writes either double, float, or both (for Mixed/FP16 with promoted channels) */
template <typename T, bool WriteDbl, bool WriteFlt>
__global__ void eval_vopt_kernel(
    int n_e,
    int n_proto,
    int nr,
    int xc_mode,
    T alpha_xalpha,
    T gamma_ry,
    const double* __restrict__ energies_ry,
    const double* __restrict__ imfp_vim_ry,
    const double* __restrict__ hl_meta,
    const double* __restrict__ hl_coeffs,
    const int* __restrict__ hl_n,
    const int* __restrict__ proto_i_eval_max,
    const double* __restrict__ proto_rs,
    const double* __restrict__ proto_u_rs,
    const double* __restrict__ proto_vcoul_ry,
    double* __restrict__ out_v_re_d,
    double* __restrict__ out_v_im_d,
    float* __restrict__ out_v_re_f,
    float* __restrict__ out_v_im_f) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_e * n_proto * nr;
    if (tid >= total) return;

    const int k = tid % nr;
    const int rem = tid / nr;
    const int ip = rem % n_proto;
    const int ie = rem / n_proto;

    if (k >= proto_i_eval_max[ip]) {
        if constexpr (WriteDbl) {
            out_v_re_d[tid] = 0.0;
            out_v_im_d[tid] = 0.0;
        }
        if constexpr (WriteFlt) {
            out_v_re_f[tid] = 0.0f;
            out_v_im_f[tid] = 0.0f;
        }
        return;
    }

    const int p_off = ip * nr + k;
    const T rs_i = static_cast<T>(proto_rs[p_off]);
    const T u_rs_i = static_cast<T>(proto_u_rs[p_off]);
    const T e_kin = static_cast<T>(energies_ry[ie]);

    T vxc_re = T(0);
    T vxc_im = T(0);
    if (xc_mode == 0 /* XAlphaReal */) {
        const T alpha_hl = cbrt(T(4.0 / (9.0 * kPi)));
        const T kf = T(1) / (alpha_hl * rs_i);
        vxc_re = -(T(3) * alpha_xalpha / T(kPi)) * kf;
    } else if (xc_mode == 1 /* DiracHaraReal */) {
        vxc_re = dev_eval_dirac_hara_real(rs_i, e_kin);
    } else if (xc_mode == 3 /* DiracHaraComplex */) {
        vxc_re = dev_eval_dirac_hara_real(rs_i, e_kin);
        T dummy_re = T(0);
        dev_eval_hl(rs_i, e_kin, false, true, &dummy_re, &vxc_im);
    } else if (xc_mode == 2 /* HedinLundqvistReal */) {
        if (hl_meta != nullptr) {
            vxc_re = dev_eval_hl_real_table<T>(ie, rs_i, u_rs_i, hl_meta, hl_coeffs, hl_n);
        } else {
            dev_eval_hl(rs_i, e_kin, true, false, &vxc_re, &vxc_im);
        }
    } else {
        if (hl_meta != nullptr) {
            vxc_re = dev_eval_hl_real_table<T>(ie, rs_i, u_rs_i, hl_meta, hl_coeffs, hl_n);
            T dummy_re = T(0);
            dev_eval_hl(rs_i, e_kin, false, true, &dummy_re, &vxc_im);
        } else {
            dev_eval_hl(rs_i, e_kin, true, true, &vxc_re, &vxc_im);
        }
    }

    const double vim_ov = imfp_vim_ry ? imfp_vim_ry[ie] : -1.0;
    const double vre_val = proto_vcoul_ry[p_off] + static_cast<double>(vxc_re);
    const double vim_val = (vim_ov >= 0.0) ? vim_ov : static_cast<double>(gamma_ry + vxc_im);
    if constexpr (WriteDbl) {
        out_v_re_d[tid] = vre_val;
        out_v_im_d[tid] = vim_val;
    }
    if constexpr (WriteFlt) {
        out_v_re_f[tid] = static_cast<float>(vre_val);
        out_v_im_f[tid] = static_cast<float>(vim_val);
    }
}

__device__ inline double dev_cheb1d(const double* c, int n, double x) {
    double b1 = 0.0, b2 = 0.0;
    const double x2 = 2.0 * x;
    for (int j = n - 1; j >= 1; --j) {
        const double b0 = x2 * b1 - b2 + c[j];
        b2 = b1;
        b1 = b0;
    }
    return x * b1 - b2 + 0.5 * c[0];
}

__device__ inline double dev_eval_dh_ex_mpse(double rs_bohr, double e_above_ef_ry, int rel_mode) {
    const double rs = fmax(rs_bohr, 1e-6);
    const double alpha_hl = cbrt(4.0 / (9.0 * kPi));
    const double k_f_inv = alpha_hl * rs;
    const double ef = 1.0 / (k_f_inv * k_f_inv);
    const double wp2 = (4.0 * alpha_hl * rs) / (3.0 * kPi);
    const double e_pos = (e_above_ef_ry <= 0.0) ? 0.0 : e_above_ef_ry;
    double eps = e_pos / ef;
    if (rel_mode != 0 && e_pos > 0.0) {
        constexpr double c2 = 137.035999084 * 137.035999084;
        eps = (e_pos * (1.0 + e_pos / (4.0 * c2))) / ef;
    }
    const double xk = (eps <= 0.0) ? 1.0 : sqrt(1.0 + eps);
    const double xkm = (eps <= 0.0) ? 0.0 : (eps / (xk + 1.0));
    if (xkm <= 1e-15) return -1.5 * ef * wp2;
    const double xkp = xk + 1.0;
    const double edxc = -(xkm * xkp / (2.0 * xk)) * log(xkp / xkm);
    return -1.5 * ef * wp2 * (1.0 + edxc);
}

/* Kernel 2A-MPSE: 2D CTA grid (proto_blocks, n_e) with __shared__ table broadcast!
 * Evaluates O(1) in N_p with exact warp-coherent linear-in-density dilute decay. */
template <bool WriteDbl, bool WriteFlt>
__global__ void eval_vopt_mpse_kernel(
    int n_proto,
    int nr,
    double gamma_ry,
    const double* __restrict__ imfp_vim_ry,
    const DevMpseTable* __restrict__ mpse_tables,
    const int* __restrict__ proto_i_eval_max,
    const double* __restrict__ proto_rs,
    const double* __restrict__ proto_u_rs,
    const double* __restrict__ proto_vcoul_ry,
    double* __restrict__ out_v_re_d,
    double* __restrict__ out_v_im_d,
    float* __restrict__ out_v_re_f,
    float* __restrict__ out_v_im_f) {
    __shared__ DevMpseTable s_tbl;
    const int ie = blockIdx.y;
    const int n_words = static_cast<int>(sizeof(DevMpseTable) / sizeof(double));
    const double* src_d = reinterpret_cast<const double*>(&mpse_tables[ie]);
    double* dst_d = reinterpret_cast<double*>(&s_tbl);
    for (int i = threadIdx.x; i < n_words; i += blockDim.x) {
        dst_d[i] = src_d[i];
    }
    __syncthreads();

    const int pk = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_pk = n_proto * nr;
    if (pk >= total_pk) return;

    const int k = pk % nr;
    const int ip = pk / nr;
    const int tid = ie * total_pk + pk;

    if (k >= proto_i_eval_max[ip]) {
        if constexpr (WriteDbl) {
            out_v_re_d[tid] = 0.0;
            out_v_im_d[tid] = 0.0;
        }
        if constexpr (WriteFlt) {
            out_v_re_f[tid] = 0.0f;
            out_v_im_f[tid] = 0.0f;
        }
        return;
    }

    const double rs_i = fmax(proto_rs[pk], 1e-6);
    double vxc_re = 0.0;
    double vxc_im = 0.0;
    if (rs_i > s_tbl.rs_cut) {
        const double ratio_r = s_tbl.rs_cut / rs_i;
        const double ratio_n = ratio_r * ratio_r * ratio_r;
        vxc_re = dev_eval_dh_ex_mpse(rs_i, s_tbl.e_above_ef_ry, s_tbl.rel_mode) +
                 s_tbl.dilute_re_corr_scale * ratio_n;
        vxc_im = s_tbl.real_only ? 0.0 : fmax(0.0, s_tbl.dilute_im_scale * ratio_n);
    } else {
        double u = proto_u_rs[pk];
        if (u < s_tbl.u_min) u = s_tbl.u_min;
        if (u > s_tbl.u_max) u = s_tbl.u_max;
        int p = s_tbl.n_panels - 1;
        for (int i = 0; i < s_tbl.n_panels; ++i) {
            if (u <= s_tbl.u_edges[i + 1]) {
                p = i;
                break;
            }
        }
        const double u0 = s_tbl.u_edges[p];
        const double u1 = s_tbl.u_edges[p + 1];
        const double inv = 1.0 / fmax(1e-30, u1 - u0);
        double t = (u - u0) * inv;
        if (s_tbl.sqrt_left[p]) {
            t = sqrt(fmin(fmax(t, 0.0), 1.0));
        } else if (s_tbl.sqrt_right[p]) {
            t = 1.0 - sqrt(fmin(fmax((u1 - u) * inv, 0.0), 1.0));
        } else {
            t = fmin(fmax(t, 0.0), 1.0);
        }
        const double x = 2.0 * t - 1.0;
        vxc_re = dev_cheb1d(s_tbl.c_re[p], s_tbl.deg_re[p], x);
        vxc_im = s_tbl.real_only ? 0.0 : fmax(0.0, dev_cheb1d(s_tbl.c_im[p], s_tbl.deg_im[p], x));
    }

    const double vim_ov = imfp_vim_ry ? imfp_vim_ry[ie] : -1.0;
    const double vre_val = proto_vcoul_ry[pk] + vxc_re;
    const double vim_val = (vim_ov >= 0.0) ? vim_ov : (gamma_ry + vxc_im);
    if constexpr (WriteDbl) {
        out_v_re_d[tid] = vre_val;
        out_v_im_d[tid] = vim_val;
    }
    if constexpr (WriteFlt) {
        out_v_re_f[tid] = static_cast<float>(vre_val);
        out_v_im_f[tid] = static_cast<float>(vim_val);
    }
}

/* =========================================================================
 * Kernel 2B: Cooperative CTA Tiled Shared-Memory Continuum RK4 Kernel
 * One block per (ie, ip) pair! All l channels cooperatively precompute the
 * l-independent potential, midpoint cubic interpolation, sqrt(ra*rb), and
 * reciprocal effective mass 1/(2*rM) into CTA shared memory ONCE per tile.
 * ========================================================================= */
template <typename T>
__device__ inline DevComplex<T> dev_interp_v_shared(
    const T* r_sh,
    const T* vre_sh,
    const T* vim_sh,
    int halo_base_idx, /* global index corresponding to sh[0] */
    int i,             /* global index of left endpoint */
    int n_valid,
    T t,
    T r_target,
    T scale_v) {
    auto f_at = [&](int gidx) -> DevComplex<T> {
        const int sidx = gidx - halo_base_idx;
        const T rv = r_sh[sidx] * scale_v;
        return DevComplex<T>(vre_sh[sidx] * rv, -vim_sh[sidx] * rv);
    };
    auto cubic4 = [&](int base, T s) -> DevComplex<T> {
        const T w0 = -(s - T(1)) * (s - T(2)) * (s - T(3)) * T(1.0 / 6.0);
        const T w1 =  s * (s - T(2)) * (s - T(3)) * T(0.5);
        const T w2 = -s * (s - T(1)) * (s - T(3)) * T(0.5);
        const T w3 =  s * (s - T(1)) * (s - T(2)) * T(1.0 / 6.0);
        return w0 * f_at(base) + w1 * f_at(base + 1) + w2 * f_at(base + 2) + w3 * f_at(base + 3);
    };
    DevComplex<T> rv;
    if (i >= 1 && i + 2 < n_valid) {
        if (t == T(0.5)) {
            const DevComplex<T> f0 = f_at(i - 1);
            const DevComplex<T> f1 = f_at(i);
            const DevComplex<T> f2 = f_at(i + 1);
            const DevComplex<T> f3 = f_at(i + 2);
            rv = T(0.5625) * (f1 + f2) - T(0.0625) * (f0 + f3);
        } else {
            rv = cubic4(i - 1, t + T(1));
        }
    } else if (i + 3 < n_valid) {
        rv = cubic4(i, t);
    } else if (i >= 2 && i + 1 < n_valid) {
        rv = cubic4(i - 2, t + T(2));
    } else if (i + 1 < n_valid) {
        rv = (T(1) - t) * f_at(i) + t * f_at(i + 1);
    } else {
        rv = f_at(i);
    }
    return rv * (T(1) / r_target);
}

template <typename T, typename PotT, int RelMode>
__global__ void continuum_rk4_coop_kernel(
    int n_e,
    int n_p,
    int nr,
    int l_start,
    int l_end,
    const int* __restrict__ entry_lcap,
    const int* __restrict__ entry_task_offset,
    const int* __restrict__ entry_wf_base,  /* per entry base offset into task_wf_slot */
    const int* __restrict__ task_wf_slot,
    const int* __restrict__ proto_z,
    const int* __restrict__ proto_i_mt,
    const int* __restrict__ proto_i_eval_max,
    const double* __restrict__ proto_r_mt,
    const double* __restrict__ proto_h,
    const double* __restrict__ proto_r,
    const double* __restrict__ energies_ry,
    const double* __restrict__ v0_ha_re,
    const double* __restrict__ v0_ha_im,
    double ef_tr_ry,
    const PotT* __restrict__ v_re_ry,
    const PotT* __restrict__ v_im_mag_ry,
    double* __restrict__ out_logd_re,
    double* __restrict__ out_logd_im,
    double* __restrict__ out_pmt_re,
    double* __restrict__ out_pmt_im,
    double* __restrict__ wf_p_re,
    double* __restrict__ wf_p_im,
    double* __restrict__ wf_q_re,
    double* __restrict__ wf_q_im) {
    const int eidx = blockIdx.x;
    const int n_entries = n_e * n_p;
    if (eidx >= n_entries) return;

    const int ie = eidx / n_p;
    const int ip = eidx % n_p;
    const int l_cap = entry_lcap[eidx];
    const int l_hi = (l_end < l_cap) ? l_end : l_cap;
    if (l_start > l_hi) return;

    const int ch_lo = (RelMode == 2) ? ((l_start == 0) ? 0 : (2 * l_start - 1)) : l_start;
    const int ch_hi = (RelMode == 2) ? (2 * l_hi) : l_hi;
    const int n_ch_slice = ch_hi - ch_lo + 1;
    if (n_ch_slice <= 0) return;

    const int tx = threadIdx.x;
    const int base_tid = entry_task_offset[eidx];
    const int wf_base = entry_wf_base[eidx];

    const size_t pot_off = (static_cast<size_t>(ie) * n_p + ip) * nr;
    const double* r_ptr = proto_r + static_cast<size_t>(ip) * nr;
    const PotT* vre_ptr = v_re_ry + pot_off;
    const PotT* vim_ptr = v_im_mag_ry + pot_off;

    const int i_mt = proto_i_mt[ip];
    const int n_valid = proto_i_eval_max[ip];
    const int z_cusp = proto_z[ip];
    const T r_mt = static_cast<T>(proto_r_mt[ip]);
    const T h = static_cast<T>(proto_h[ip]);
    const T h_half = T(0.5) * h;
    const T h_sixth = h * T(1.0 / 6.0);
    const T r0 = static_cast<T>(r_ptr[0]);

    const T c_au = T(TARIS_SPEED_OF_LIGHT_AU);
    const T inv_c = T(1) / c_au;
    const T two_c = T(2) * c_au;
    const T inv_2c2 = T(0.5) * inv_c * inv_c;
    const T rescale_thresh = (sizeof(T) == 8) ? T(1e80) : T(1e10);
    const T e_tot_ry_val = static_cast<T>(energies_ry[ie] + ef_tr_ry);
    const DevComplex<T> e_tot_ry(e_tot_ry_val, T(0));
    const DevComplex<T> e_tot_ha(T(0.5) * e_tot_ry_val, T(0));
    const DevComplex<T> v0_ha(static_cast<T>(v0_ha_re[ie]), static_cast<T>(v0_ha_im[ie]));
    const T scale_v = (RelMode == 0) ? T(1) : T(0.5);

    /* CTA shared memory for cooperative potential halo + l-independent RK4 terms */
    constexpr int kHalo = kRk4Tile + 6;
    __shared__ T r_sh[kHalo];
    __shared__ T vre_sh[kHalo];
    __shared__ T vim_sh[kHalo];
    /* Up to 3 complex arrays for nodes (kRk4Tile+1) and 3 for midpoints (kRk4Tile).
     * Allocate exactly what RelMode needs for maximum sm_86 occupancy! */
    constexpr int kTerms = (RelMode == 0) ? 1 : ((RelMode == 1) ? 3 : 2);
    __shared__ DevComplex<T> sh_n[kTerms][kRk4Tile + 1];
    __shared__ DevComplex<T> sh_m[kTerms][kRk4Tile];

    /* Per-thread channel state */
    const bool active = (tx < n_ch_slice);
    int ch_idx = ch_lo + tx;
    int l = 0;
    int branch = 0;
    if (active) {
        if constexpr (RelMode == 2) {
            if (ch_idx == 0) {
                l = 0;
                branch = 0;
            } else {
                l = (ch_idx + 1) >> 1;
                branch = (ch_idx + 1) & 1;
            }
        } else {
            l = ch_idx;
            branch = 0;
        }
    }

    const int tid = base_tid + ch_idx;
    const int wf_slot = active ? task_wf_slot[wf_base + ch_idx] : -1;
    const bool store_wf = (wf_slot >= 0);
    double* wp_re = store_wf ? (wf_p_re + static_cast<size_t>(wf_slot) * nr) : nullptr;
    double* wp_im = store_wf ? (wf_p_im + static_cast<size_t>(wf_slot) * nr) : nullptr;
    double* wq_re = store_wf ? (wf_q_re + static_cast<size_t>(wf_slot) * nr) : nullptr;
    double* wq_im = store_wf ? (wf_q_im + static_cast<size_t>(wf_slot) * nr) : nullptr;

    const T ll1 = static_cast<T>(l) * static_cast<T>(l + 1);
    const T kap = (branch == 0) ? -static_cast<T>(l + 1) : static_cast<T>(l);

    /* Initial conditions at r0 */
    DevComplex<T> y1(T(1), T(0));
    DevComplex<T> y2(T(0), T(0));
    if (active) {
        if constexpr (RelMode == 0) {
            y1 = DevComplex<T>(T(1), T(0));
            y2 = DevComplex<T>(static_cast<T>(l + 1) - static_cast<T>(z_cusp) * r0 / static_cast<T>(l + 1), T(0));
            if (store_wf) {
                wp_re[0] = static_cast<double>(y1.re);
                wp_im[0] = static_cast<double>(y1.im);
                wq_re[0] = 0.0;
                wq_im[0] = 0.0;
            }
        } else if constexpr (RelMode == 1) {
            const T zeta = static_cast<T>(z_cusp) * inv_c;
            y1 = DevComplex<T>(T(1), T(0));
            if (z_cusp > 0) {
                const T gamma = sqrt(fmax(T(1e-12), ll1 + T(1) - zeta * zeta));
                const T c2_over_z = (c_au * c_au) / static_cast<T>(z_cusp);
                y2 = DevComplex<T>(c2_over_z * (gamma - T(1)), T(0));
            } else {
                const DevComplex<T> v0h(static_cast<T>(vre_ptr[0]) * T(0.5), -static_cast<T>(vim_ptr[0]) * T(0.5));
                const DevComplex<T> m0 = DevComplex<T>(T(1), T(0)) + (e_tot_ha - v0h) * inv_2c2;
                if (l == 0) y2 = (r0 * T(1.0 / 3.0)) * (v0h - e_tot_ha);
                else y2 = DevComplex<T>(static_cast<T>(l), T(0)) / (T(2) * r0 * m0);
            }
            if (store_wf) {
                wp_re[0] = static_cast<double>(y1.re);
                wp_im[0] = static_cast<double>(y1.im);
                wq_re[0] = static_cast<double>(y2.re * inv_c);
                wq_im[0] = static_cast<double>(y2.im * inv_c);
            }
        } else {
            const T zeta = static_cast<T>(z_cusp) * inv_c;
            const T gamma = sqrt(fmax(T(1e-12), kap * kap - zeta * zeta));
            if (z_cusp == 0) {
                const DevComplex<T> v0h(static_cast<T>(vre_ptr[0]) * T(0.5), -static_cast<T>(vim_ptr[0]) * T(0.5));
                const DevComplex<T> emv0 = e_tot_ha - v0h;
                if (kap < T(0)) {
                    y1 = DevComplex<T>(T(1), T(0));
                    y2 = -r0 * (emv0 * inv_c) * (T(1) / (T(2) * fabs(kap) + T(1)));
                } else {
                    y2 = DevComplex<T>(T(1), T(0));
                    y1 = r0 * (DevComplex<T>(two_c, T(0)) + emv0 * inv_c) * (T(1) / (T(2) * kap + T(1)));
                }
            } else if (kap < T(0)) {
                y1 = DevComplex<T>(T(1), T(0));
                y2 = -(DevComplex<T>(zeta, T(0)) + r0 * e_tot_ha * inv_c) * (T(1) / (gamma - kap));
            } else {
                y2 = DevComplex<T>(T(1), T(0));
                y1 = (DevComplex<T>(zeta, T(0)) + r0 * (DevComplex<T>(two_c, T(0)) + e_tot_ha * inv_c)) *
                     (T(1) / (gamma + kap));
            }
            if (store_wf) {
                wp_re[0] = static_cast<double>(y1.re);
                wp_im[0] = static_cast<double>(y1.im);
                wq_re[0] = static_cast<double>(y2.re);
                wq_im[0] = static_cast<double>(y2.im);
            }
        }
    }

    /* Tiled main loop over i = 0 .. i_mt - 1 */
    for (int t0 = 0; t0 < i_mt; t0 += kRk4Tile) {
        const int tile_len = (t0 + kRk4Tile <= i_mt) ? kRk4Tile : (i_mt - t0);
        const int halo_base = t0 - 2;
        const int halo_cnt = tile_len + 6;

        /* 1. Cooperatively load global r, vre, vim halo into shared memory */
        for (int s = tx; s < halo_cnt; s += blockDim.x) {
            int gidx = halo_base + s;
            if (gidx < 0) gidx = 0;
            if (gidx >= n_valid) gidx = n_valid - 1;
            r_sh[s] = static_cast<T>(r_ptr[gidx]);
            vre_sh[s] = static_cast<T>(vre_ptr[gidx]);
            vim_sh[s] = static_cast<T>(vim_ptr[gidx]);
        }
        __syncthreads();

        /* 2. Cooperatively compute l-independent node terms for s = 0 .. tile_len */
        for (int s = tx; s <= tile_len; s += blockDim.x) {
            const int gidx = t0 + s;
            const int sidx = gidx - halo_base;
            const T rr = r_sh[sidx];
            const DevComplex<T> vv(vre_sh[sidx] * scale_v, -vim_sh[sidx] * scale_v);
            if constexpr (RelMode == 0) {
                sh_n[0][s] = (rr * rr) * (vv - e_tot_ry);
            } else if constexpr (RelMode == 1) {
                const DevComplex<T> r2M = (T(2) * rr) * (DevComplex<T>(T(1), T(0)) + (e_tot_ha - vv) * inv_2c2);
                sh_n[0][s] = r2M;
                sh_n[1][s] = dev_rcp(r2M);
                sh_n[2][s] = rr * (vv - e_tot_ha);
            } else {
                const DevComplex<T> emv_c = (e_tot_ha - vv) * inv_c;
                sh_n[0][s] = rr * (DevComplex<T>(two_c, T(0)) + emv_c);
                sh_n[1][s] = rr * emv_c;
            }
        }

        /* 3. Cooperatively compute l-independent midpoint terms for s = 0 .. tile_len - 1 */
        for (int s = tx; s < tile_len; s += blockDim.x) {
            const int gidx = t0 + s;
            const int sidx = gidx - halo_base;
            const T rm = sqrt(r_sh[sidx] * r_sh[sidx + 1]);
            const DevComplex<T> vm = dev_interp_v_shared<T>(
                r_sh, vre_sh, vim_sh, halo_base, gidx, n_valid, T(0.5), rm, scale_v);
            if constexpr (RelMode == 0) {
                sh_m[0][s] = (rm * rm) * (vm - e_tot_ry);
            } else if constexpr (RelMode == 1) {
                const DevComplex<T> r2M = (T(2) * rm) * (DevComplex<T>(T(1), T(0)) + (e_tot_ha - vm) * inv_2c2);
                sh_m[0][s] = r2M;
                sh_m[1][s] = dev_rcp(r2M);
                sh_m[2][s] = rm * (vm - e_tot_ha);
            } else {
                const DevComplex<T> emv_c = (e_tot_ha - vm) * inv_c;
                sh_m[0][s] = rm * (DevComplex<T>(two_c, T(0)) + emv_c);
                sh_m[1][s] = rm * emv_c;
            }
        }
        __syncthreads();

        /* 4. Step every active (l, branch) channel across the tile from shared memory (zero global reads!) */
        if (active) {
            for (int s = 0; s < tile_len; ++s) {
                const int i = t0 + s;
                if constexpr (RelMode == 0) {
                    const DevComplex<T> ca = sh_n[0][s] + DevComplex<T>(ll1, T(0));
                    const DevComplex<T> cm = sh_m[0][s] + DevComplex<T>(ll1, T(0));
                    const DevComplex<T> cb = sh_n[0][s + 1] + DevComplex<T>(ll1, T(0));

                    const DevComplex<T> k1a = y2;
                    const DevComplex<T> k1b = y2 + ca * y1;
                    const DevComplex<T> k2a = y2 + h_half * k1b;
                    const DevComplex<T> k2b = k2a + cm * (y1 + h_half * k1a);
                    const DevComplex<T> k3a = y2 + h_half * k2b;
                    const DevComplex<T> k3b = k3a + cm * (y1 + h_half * k2a);
                    const DevComplex<T> k4a = y2 + h * k3b;
                    const DevComplex<T> k4b = k4a + cb * (y1 + h * k3a);

                    y1 += h_sixth * (k1a + T(2) * (k2a + k3a) + k4a);
                    y2 += h_sixth * (k1b + T(2) * (k2b + k3b) + k4b);
                } else if constexpr (RelMode == 1) {
                    const DevComplex<T> a0 = sh_n[0][s];
                    const DevComplex<T> c0 = sh_n[1][s] * ll1 + sh_n[2][s];
                    const DevComplex<T> am = sh_m[0][s];
                    const DevComplex<T> cm = sh_m[1][s] * ll1 + sh_m[2][s];
                    const DevComplex<T> ab = sh_n[0][s + 1];
                    const DevComplex<T> cb = sh_n[1][s + 1] * ll1 + sh_n[2][s + 1];

                    const DevComplex<T> k1p = y1 + a0 * y2;
                    const DevComplex<T> k1q = c0 * y1 - y2;
                    const DevComplex<T> u2p = y1 + h_half * k1p;
                    const DevComplex<T> u2q = y2 + h_half * k1q;
                    const DevComplex<T> k2p = u2p + am * u2q;
                    const DevComplex<T> k2q = cm * u2p - u2q;
                    const DevComplex<T> u3p = y1 + h_half * k2p;
                    const DevComplex<T> u3q = y2 + h_half * k2q;
                    const DevComplex<T> k3p = u3p + am * u3q;
                    const DevComplex<T> k3q = cm * u3p - u3q;
                    const DevComplex<T> u4p = y1 + h * k3p;
                    const DevComplex<T> u4q = y2 + h * k3q;
                    const DevComplex<T> k4p = u4p + ab * u4q;
                    const DevComplex<T> k4q = cb * u4p - u4q;

                    y1 += h_sixth * (k1p + T(2) * (k2p + k3p) + k4p);
                    y2 += h_sixth * (k1q + T(2) * (k2q + k3q) + k4q);
                } else {
                    const DevComplex<T> a0 = sh_n[0][s];
                    const DevComplex<T> b0 = sh_n[1][s];
                    const DevComplex<T> am = sh_m[0][s];
                    const DevComplex<T> bm = sh_m[1][s];
                    const DevComplex<T> ab = sh_n[0][s + 1];
                    const DevComplex<T> bb = sh_n[1][s + 1];

                    const DevComplex<T> k1p = -kap * y1 + a0 * y2;
                    const DevComplex<T> k1q =  kap * y2 - b0 * y1;
                    const DevComplex<T> u2p = y1 + h_half * k1p;
                    const DevComplex<T> u2q = y2 + h_half * k1q;
                    const DevComplex<T> k2p = -kap * u2p + am * u2q;
                    const DevComplex<T> k2q =  kap * u2q - bm * u2p;
                    const DevComplex<T> u3p = y1 + h_half * k2p;
                    const DevComplex<T> u3q = y2 + h_half * k2q;
                    const DevComplex<T> k3p = -kap * u3p + am * u3q;
                    const DevComplex<T> k3q =  kap * u3q - bm * u3p;
                    const DevComplex<T> u4p = y1 + h * k3p;
                    const DevComplex<T> u4q = y2 + h * k3q;
                    const DevComplex<T> k4p = -kap * u4p + ab * u4q;
                    const DevComplex<T> k4q =  kap * u4q - bb * u4p;

                    y1 += h_sixth * (k1p + T(2) * (k2p + k3p) + k4p);
                    y2 += h_sixth * (k1q + T(2) * (k2q + k3q) + k4q);
                }

                /* Fast branch-predicted magnitude check (avoids slow hypot on 99.9% of steps!) */
                const T m_inf = fmax(fmax(fabs(y1.re), fabs(y1.im)), fmax(fabs(y2.re), fabs(y2.im)));
                if (m_inf > rescale_thresh) {
                    const T mag = fmax(y1.abs_val(), y2.abs_val());
                    const T inv = T(1) / mag;
                    y1 = y1 * inv;
                    y2 = y2 * inv;
                    if (store_wf) {
                        const double dinv = static_cast<double>(inv);
                        for (int k = 0; k <= i; ++k) {
                            wp_re[k] *= dinv;
                            wp_im[k] *= dinv;
                            if constexpr (RelMode != 0) {
                                wq_re[k] *= dinv;
                                wq_im[k] *= dinv;
                            }
                        }
                    }
                }
                if (store_wf) {
                    wp_re[i + 1] = static_cast<double>(y1.re);
                    wp_im[i + 1] = static_cast<double>(y1.im);
                    if constexpr (RelMode == 0) {
                        wq_re[i + 1] = 0.0;
                        wq_im[i + 1] = 0.0;
                    } else if constexpr (RelMode == 1) {
                        wq_re[i + 1] = static_cast<double>(y2.re * inv_c);
                        wq_im[i + 1] = static_cast<double>(y2.im * inv_c);
                    } else {
                        wq_re[i + 1] = static_cast<double>(y2.re);
                        wq_im[i + 1] = static_cast<double>(y2.im);
                    }
                }
            }
        }
        __syncthreads();
    }

    /* Cooperative partial final RK4 step from r[i_mt] to exact r_mt */
    __shared__ T s_dx_rem;
    __shared__ DevComplex<T> s_m_mt;
    if (tx == 0) {
        const T r_imt = static_cast<T>(r_ptr[i_mt]);
        const T dx_rem = log(r_mt / r_imt);
        s_dx_rem = dx_rem;
        const int halo_base = (i_mt - 2 >= 0) ? (i_mt - 2) : 0;
        const int halo_end = (i_mt + 4 < n_valid) ? (i_mt + 4) : n_valid;
        for (int g = halo_base; g < halo_end; ++g) {
            r_sh[g - halo_base] = static_cast<T>(r_ptr[g]);
            vre_sh[g - halo_base] = static_cast<T>(vre_ptr[g]);
            vim_sh[g - halo_base] = static_cast<T>(vim_ptr[g]);
        }
        DevComplex<T> v_mt(vre_sh[i_mt - halo_base] * scale_v, -vim_sh[i_mt - halo_base] * scale_v);
        if (dx_rem > T(1e-12) && i_mt + 1 < nr) {
            const T ra = r_imt;
            const T rb = r_mt;
            const T rm = sqrt(ra * rb);
            const T frac = dx_rem / h;
            const DevComplex<T> va = v_mt;
            const DevComplex<T> vm = dev_interp_v_shared<T>(
                r_sh, vre_sh, vim_sh, halo_base, i_mt, n_valid, T(0.5) * frac, rm, scale_v);
            v_mt = dev_interp_v_shared<T>(
                r_sh, vre_sh, vim_sh, halo_base, i_mt, n_valid, frac, rb, scale_v);
            auto pack = [&](T rr, const DevComplex<T>& vv, int is_mid, int idx) {
                if constexpr (RelMode == 0) {
                    const DevComplex<T> val = (rr * rr) * (vv - e_tot_ry);
                    if (is_mid) sh_m[0][0] = val; else sh_n[0][idx] = val;
                } else if constexpr (RelMode == 1) {
                    const DevComplex<T> r2M = (T(2) * rr) * (DevComplex<T>(T(1), T(0)) + (e_tot_ha - vv) * inv_2c2);
                    const DevComplex<T> ir2M = dev_rcp(r2M);
                    const DevComplex<T> rvv = rr * (vv - e_tot_ha);
                    if (is_mid) { sh_m[0][0] = r2M; sh_m[1][0] = ir2M; sh_m[2][0] = rvv; }
                    else        { sh_n[0][idx] = r2M; sh_n[1][idx] = ir2M; sh_n[2][idx] = rvv; }
                } else {
                    const DevComplex<T> emv_c = (e_tot_ha - vv) * inv_c;
                    const DevComplex<T> aa = rr * (DevComplex<T>(two_c, T(0)) + emv_c);
                    const DevComplex<T> bb = rr * emv_c;
                    if (is_mid) { sh_m[0][0] = aa; sh_m[1][0] = bb; }
                    else        { sh_n[0][idx] = aa; sh_n[1][idx] = bb; }
                }
            };
            pack(ra, va, 0, 0);
            pack(rm, vm, 1, 0);
            pack(rb, v_mt, 0, 1);
        }
        if constexpr (RelMode == 1) {
            s_m_mt = DevComplex<T>(T(1), T(0)) + (e_tot_ha - v_mt) * inv_2c2;
        }
    }
    __syncthreads();

    if (!active) return;

    const T dx_rem = s_dx_rem;
    if (dx_rem > T(1e-12) && i_mt + 1 < nr) {
        const T d_half = T(0.5) * dx_rem;
        const T d_sixth = dx_rem * T(1.0 / 6.0);
        if constexpr (RelMode == 0) {
            const DevComplex<T> ca = sh_n[0][0] + DevComplex<T>(ll1, T(0));
            const DevComplex<T> cm = sh_m[0][0] + DevComplex<T>(ll1, T(0));
            const DevComplex<T> cb = sh_n[0][1] + DevComplex<T>(ll1, T(0));

            const DevComplex<T> k1a = y2;
            const DevComplex<T> k1b = y2 + ca * y1;
            const DevComplex<T> k2a = y2 + d_half * k1b;
            const DevComplex<T> k2b = k2a + cm * (y1 + d_half * k1a);
            const DevComplex<T> k3a = y2 + d_half * k2b;
            const DevComplex<T> k3b = k3a + cm * (y1 + d_half * k2a);
            const DevComplex<T> k4a = y2 + dx_rem * k3b;
            const DevComplex<T> k4b = k4a + cb * (y1 + dx_rem * k3a);

            y1 += d_sixth * (k1a + T(2) * (k2a + k3a) + k4a);
            y2 += d_sixth * (k1b + T(2) * (k2b + k3b) + k4b);
        } else if constexpr (RelMode == 1) {
            const DevComplex<T> a0 = sh_n[0][0];
            const DevComplex<T> c0 = sh_n[1][0] * ll1 + sh_n[2][0];
            const DevComplex<T> am = sh_m[0][0];
            const DevComplex<T> cm = sh_m[1][0] * ll1 + sh_m[2][0];
            const DevComplex<T> ab = sh_n[0][1];
            const DevComplex<T> cb = sh_n[1][1] * ll1 + sh_n[2][1];

            const DevComplex<T> k1p = y1 + a0 * y2;
            const DevComplex<T> k1q = c0 * y1 - y2;
            const DevComplex<T> u2p = y1 + d_half * k1p;
            const DevComplex<T> u2q = y2 + d_half * k1q;
            const DevComplex<T> k2p = u2p + am * u2q;
            const DevComplex<T> k2q = cm * u2p - u2q;
            const DevComplex<T> u3p = y1 + d_half * k2p;
            const DevComplex<T> u3q = y2 + d_half * k2q;
            const DevComplex<T> k3p = u3p + am * u3q;
            const DevComplex<T> k3q = cm * u3p - u3q;
            const DevComplex<T> u4p = y1 + dx_rem * k3p;
            const DevComplex<T> u4q = y2 + dx_rem * k3q;
            const DevComplex<T> k4p = u4p + ab * u4q;
            const DevComplex<T> k4q = cb * u4p - u4q;

            y1 += d_sixth * (k1p + T(2) * (k2p + k3p) + k4p);
            y2 += d_sixth * (k1q + T(2) * (k2q + k3q) + k4q);
        } else {
            const DevComplex<T> a0 = sh_n[0][0];
            const DevComplex<T> b0 = sh_n[1][0];
            const DevComplex<T> am = sh_m[0][0];
            const DevComplex<T> bm = sh_m[1][0];
            const DevComplex<T> ab = sh_n[0][1];
            const DevComplex<T> bb = sh_n[1][1];

            const DevComplex<T> k1p = -kap * y1 + a0 * y2;
            const DevComplex<T> k1q =  kap * y2 - b0 * y1;
            const DevComplex<T> u2p = y1 + d_half * k1p;
            const DevComplex<T> u2q = y2 + d_half * k1q;
            const DevComplex<T> k2p = -kap * u2p + am * u2q;
            const DevComplex<T> k2q =  kap * u2q - bm * u2p;
            const DevComplex<T> u3p = y1 + d_half * k2p;
            const DevComplex<T> u3q = y2 + d_half * k2q;
            const DevComplex<T> k3p = -kap * u3p + am * u3q;
            const DevComplex<T> k3q =  kap * u3q - bm * u3p;
            const DevComplex<T> u4p = y1 + dx_rem * k3p;
            const DevComplex<T> u4q = y2 + dx_rem * k3q;
            const DevComplex<T> k4p = -kap * u4p + ab * u4q;
            const DevComplex<T> k4q =  kap * u4q - bb * u4p;

            y1 += d_sixth * (k1p + T(2) * (k2p + k3p) + k4p);
            y2 += d_sixth * (k1q + T(2) * (k2q + k3q) + k4q);
        }
    }

    DevComplex<T> logd;
    if constexpr (RelMode == 0) {
        logd = (y2 / y1 - DevComplex<T>(T(1), T(0))) * (T(1) / r_mt);
    } else if constexpr (RelMode == 1) {
        logd = (T(2) * s_m_mt * y2) / y1;
    } else {
        logd = DevComplex<T>((-kap - T(1)) / r_mt, T(0)) +
               (DevComplex<T>(two_c, T(0)) + (e_tot_ha - v0_ha) * inv_c) * (y2 / y1);
    }

    out_pmt_re[tid] = static_cast<double>(y1.re);
    out_pmt_im[tid] = static_cast<double>(y1.im);
    out_logd_re[tid] = static_cast<double>(logd.re);
    out_logd_im[tid] = static_cast<double>(logd.im);
}

using cd = std::complex<double>;

cd matching_tan_delta_host(cd k_eff, cd log_deriv, cd j_l, cd y_l, cd dj_l, cd dy_l) {
    const cd num = k_eff * dj_l - log_deriv * j_l;
    const cd den = k_eff * dy_l - log_deriv * y_l;
    if (std::abs(den) < 1e-300 && std::abs(num) < 1e-300) return cd(0.0, 0.0);
    return num / den;
}

cd tan_delta_to_t_host(cd tan_d, cd* out_delta) {
    const cd i_unit(0.0, 1.0);
    const cd t = tan_d / (1.0 - i_unit * tan_d);
    if (out_delta) {
        const cd s = 1.0 + 2.0 * i_unit * t;
        *out_delta = std::log(s) / (2.0 * i_unit);
    }
    return t;
}

template <typename T, typename PotT>
void launch_rk4_coop(
    int rel_mode_i,
    int grid,
    int block,
    cudaStream_t stream,
    int n_e,
    int n_p,
    int nr,
    int l_start,
    int l_end,
    const int* d_entry_lcap,
    const int* d_entry_toff,
    const int* d_entry_wf_base,
    const int* d_twf,
    const int* d_proto_z,
    const int* d_proto_imt,
    const int* d_proto_ieval,
    const double* d_proto_rmt,
    const double* d_proto_h,
    const double* d_proto_r,
    const double* d_energies,
    const double* d_v0_re,
    const double* d_v0_im,
    double ef_tr_ry,
    const PotT* d_vre,
    const PotT* d_vim,
    double* d_ldre,
    double* d_ldim,
    double* d_pmre,
    double* d_pmim,
    double* d_wf_pre,
    double* d_wf_pim,
    double* d_wf_qre,
    double* d_wf_qim) {
    if (rel_mode_i == 0) {
        continuum_rk4_coop_kernel<T, PotT, 0><<<grid, block, 0, stream>>>(
            n_e, n_p, nr, l_start, l_end, d_entry_lcap, d_entry_toff, d_entry_wf_base, d_twf,
            d_proto_z, d_proto_imt, d_proto_ieval, d_proto_rmt, d_proto_h, d_proto_r,
            d_energies, d_v0_re, d_v0_im, ef_tr_ry, d_vre, d_vim,
            d_ldre, d_ldim, d_pmre, d_pmim, d_wf_pre, d_wf_pim, d_wf_qre, d_wf_qim);
    } else if (rel_mode_i == 1) {
        continuum_rk4_coop_kernel<T, PotT, 1><<<grid, block, 0, stream>>>(
            n_e, n_p, nr, l_start, l_end, d_entry_lcap, d_entry_toff, d_entry_wf_base, d_twf,
            d_proto_z, d_proto_imt, d_proto_ieval, d_proto_rmt, d_proto_h, d_proto_r,
            d_energies, d_v0_re, d_v0_im, ef_tr_ry, d_vre, d_vim,
            d_ldre, d_ldim, d_pmre, d_pmim, d_wf_pre, d_wf_pim, d_wf_qre, d_wf_qim);
    } else {
        continuum_rk4_coop_kernel<T, PotT, 2><<<grid, block, 0, stream>>>(
            n_e, n_p, nr, l_start, l_end, d_entry_lcap, d_entry_toff, d_entry_wf_base, d_twf,
            d_proto_z, d_proto_imt, d_proto_ieval, d_proto_rmt, d_proto_h, d_proto_r,
            d_energies, d_v0_re, d_v0_im, ef_tr_ry, d_vre, d_vim,
            d_ldre, d_ldim, d_pmre, d_pmim, d_wf_pre, d_wf_pim, d_wf_qre, d_wf_qim);
    }
}

}  // namespace

bool is_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

bool get_device_info(
    std::string& name,
    int& sm_major,
    int& sm_minor,
    double& vram_mb) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        name.clear();
        sm_major = 0;
        sm_minor = 0;
        vram_mb = 0.0;
        return false;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return false;
    }
    name = prop.name;
    sm_major = prop.major;
    sm_minor = prop.minor;
    vram_mb = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);
    return true;
}

int lowdin_superpose_gpu(
    const std::vector<atomic::AtomSolution>& species_atoms,
    const std::vector<int>& site_species,
    const std::vector<int>& proto_rep_site,
    const std::vector<std::vector<double>>& dist,
    int precision,
    std::vector<mt::PrototypePotential>& prototypes,
    GpuTelemetry* tel) {
    if (!is_available()) return 90;
    if (prototypes.empty()) return 0;

    GpuContext& ctx = gpu_ctx();
    std::lock_guard<std::mutex> lock(ctx.mtx);
    if (!ctx.ensure_init()) return 92;

    cudaStream_t stream = ctx.stream;
    cublasHandle_t handle = ctx.cublas;
    ctx.d_arena.reset_call();
    ctx.h_arena.reset_call();

    cudaEventRecord(ctx.ev_start, stream);

    const int n_proto = static_cast<int>(prototypes.size());
    const int n_sp = static_cast<int>(species_atoms.size());
    const size_t nat = site_species.size();
    const bool use_fp64 = (precision == 0);

    /* 1. Build species Lowdin antiderivative tables once in FP64 on host (~20 us/species) */
    std::vector<int> sp_n(n_sp, 0), sp_off(n_sp, 0);
    std::vector<double> sp_r0(n_sp, 0.0), sp_rtail(n_sp, 0.0), sp_inv_h(n_sp, 0.0);
    std::vector<double> all_fv_d, all_frho_d, all_gv_d, all_grho_d;
    for (int s = 0; s < n_sp; ++s) {
        const auto& at = species_atoms[s];
        if (at.z == 0 || at.r.size() < 2) continue;
        const int ns = static_cast<int>(at.r.size());
        sp_n[s] = ns;
        sp_off[s] = static_cast<int>(all_fv_d.size());
        sp_r0[s] = at.r.front();
        sp_rtail[s] = at.r.back();
        sp_inv_h[s] = static_cast<double>(ns - 1) / std::log(at.r.back() / at.r.front());
        std::vector<double> fv, frho, gv, grho;
        build_species_tables_fast(at, fv, frho, gv, grho);
        all_fv_d.insert(all_fv_d.end(), fv.begin(), fv.end());
        all_frho_d.insert(all_frho_d.end(), frho.begin(), frho.end());
        all_gv_d.insert(all_gv_d.end(), gv.begin(), gv.end());
        all_grho_d.insert(all_grho_d.end(), grho.begin(), grho.end());
    }

    if (all_fv_d.empty()) {
        cudaEventRecord(ctx.ev_stop, stream);
        cudaEventSynchronize(ctx.ev_stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx.ev_start, ctx.ev_stop);
        if (tel) {
            tel->backend_used = 1;
            tel->precision_used = precision;
            tel->mt_gpu_ms = static_cast<double>(ms);
            tel->peak_vram_mb = std::max(tel->peak_vram_mb, ctx.d_arena.peak_mb());
        }
        return 0;
    }

    const size_t sp_total = all_fv_d.size();

    /* 2. Group prototypes by (species_index, r.size()) and collect neighbor lists */
    struct GemmTask {
        int sp_self = 0;
        int sp_nbr = 0;
        int ng = 0;
        int ng_pad = 0;
        int nr = 0;
        int nr_pad = 0;
        int M = 0;
        double d_lo = 0.0;
        double d_hi = 0.0;
        double h_d = 0.0;
        size_t total_edges = 0;
        std::vector<int> p_list;
        std::vector<double> edge_d;
        std::vector<int> edge_off;
    };

    std::map<std::pair<int, int>, std::vector<int>> self_groups;
    for (int pid = 0; pid < n_proto; ++pid) {
        self_groups[{prototypes[pid].species_index, static_cast<int>(prototypes[pid].r.size())}].push_back(pid);
    }

    std::vector<GemmTask> gemm_tasks;
    std::vector<int> direct_pids;

    struct GroupMeta {
        int sp_self = 0;
        int nr = 0;
        int nr_pad = 0;
        int ng = 0;
        std::vector<int> p_list;
        std::vector<int> task_indices;
    };
    std::vector<GroupMeta> groups;
    groups.reserve(self_groups.size());

    size_t max_ng_pad = 0, max_nr_pad = 0, max_M = 0;
    size_t max_group_elems = 0;
    size_t max_direct_r = 0, max_direct_edges = 0;
    int max_direct_nr_need = 0;

    for (const auto& [gkey, p_list] : self_groups) {
        const int ng = static_cast<int>(p_list.size());
        const int nr_full = gkey.second;
        const std::vector<double>& r_dst = prototypes[p_list[0]].r;

        double r_need = 0.0;
        for (int pid : p_list) {
            r_need = std::max(r_need, std::max(prototypes[pid].r_ws_bohr, prototypes[pid].r_mt_bohr) * 1.08 + 0.25);
        }
        int nr = 0;
        while (nr < nr_full && r_dst[nr] <= r_need) ++nr;
        nr = std::min(nr_full, std::max(nr + 4, 16));

        const int ng_pad = (ng + 15) & ~15;
        const int nr_pad = (nr + 15) & ~15;

        GroupMeta gm{};
        gm.sp_self = gkey.first;
        gm.nr = nr;
        gm.nr_pad = nr_pad;
        gm.ng = ng;
        gm.p_list = p_list;

        const double d_safe_min = r_need * 1.05;
        bool any_gemm = false;
        for (int sp_nbr = 0; sp_nbr < n_sp; ++sp_nbr) {
            if (sp_n[sp_nbr] == 0) continue;
            const double d_cut = std::min(25.0, sp_rtail[sp_nbr] + r_need);
            double d_min = 1e9, d_max = 0.0;
            size_t total_edges = 0;
            std::vector<int> edge_off(ng + 1, 0);
            std::vector<double> edge_d;
            edge_d.reserve(static_cast<size_t>(ng) * 64);

            for (int g = 0; g < ng; ++g) {
                const int rep = proto_rep_site[p_list[g]];
                const auto& drow = dist[rep];
                for (size_t j = 0; j < nat; ++j) {
                    if (j == static_cast<size_t>(rep) || site_species[j] != sp_nbr) continue;
                    const double d = drow[j];
                    /* Route close neighbors (d <= 1.05*r_need) to exact direct Lowdin to avoid cusp ringing */
                    if (d <= d_cut && d > d_safe_min) {
                        edge_d.push_back(d);
                        if (d < d_min) d_min = d;
                        if (d > d_max) d_max = d;
                    }
                }
                edge_off[g + 1] = static_cast<int>(edge_d.size());
            }
            total_edges = edge_d.size();
            if (total_edges == 0) continue;

            const double d_lo = std::max(1e-6, d_min * 0.995);
            const double d_hi = std::min(25.001, std::max(d_lo + 0.05, d_max * 1.001));
            const double log_span = std::log(d_hi / d_lo);

            int M_val = 128;
            if (precision == 0 /* FP64 */) {
                M_val = std::clamp(((static_cast<int>(std::ceil(log_span / 0.005)) + 1 + 15) & ~15), 256, 448);
            } else if (precision == 1 /* FP32 */) {
                M_val = std::clamp(((static_cast<int>(std::ceil(log_span / 0.014)) + 1 + 15) & ~15), 128, 224);
            } else {
                M_val = 128;
            }

            /* Use direct kernel only when group is tiny (avoids tabulating M basis vectors for 1..3 sites) */
            if (ng >= 4 && total_edges >= static_cast<size_t>(M_val) * 2) {
                GemmTask gt{};
                gt.sp_self = gkey.first;
                gt.sp_nbr = sp_nbr;
                gt.ng = ng;
                gt.ng_pad = ng_pad;
                gt.nr = nr;
                gt.nr_pad = nr_pad;
                gt.M = M_val;
                gt.d_lo = d_lo;
                gt.d_hi = d_hi;
                gt.h_d = log_span / static_cast<double>(M_val - 1);
                gt.total_edges = total_edges;
                gt.p_list = p_list;
                gt.edge_d = std::move(edge_d);
                gt.edge_off = std::move(edge_off);
                gm.task_indices.push_back(static_cast<int>(gemm_tasks.size()));
                gemm_tasks.push_back(std::move(gt));

                max_ng_pad = std::max(max_ng_pad, static_cast<size_t>(ng_pad));
                max_nr_pad = std::max(max_nr_pad, static_cast<size_t>(nr_pad));
                max_M = std::max(max_M, static_cast<size_t>(M_val));
                any_gemm = true;
            }
        }

        if (any_gemm) {
            max_group_elems = std::max(max_group_elems, static_cast<size_t>(ng) * nr);
            groups.push_back(std::move(gm));
        }

        /* Always route uncovered (pid, sp_nbr) pairs and close edges (d <= d_safe_min) to direct CSR */
        for (int pid : p_list) {
            const size_t rep = static_cast<size_t>(proto_rep_site[pid]);
            const auto& drow = dist[rep];
            bool needs_direct = false;
            for (int sp_nbr = 0; sp_nbr < n_sp; ++sp_nbr) {
                if (sp_n[sp_nbr] == 0) continue;
                bool in_gemm = false;
                if (any_gemm) {
                    for (int tidx : groups.back().task_indices) {
                        if (gemm_tasks[tidx].sp_nbr == sp_nbr) {
                            in_gemm = true;
                            break;
                        }
                    }
                }
                if (!in_gemm) {
                    needs_direct = true;
                    break;
                }
            }
            if (!needs_direct) {
                for (size_t j = 0; j < nat; ++j) {
                    if (j == rep) continue;
                    const int spj = site_species[j];
                    if (sp_n[spj] == 0) continue;
                    const double d = drow[j];
                    if (d > 1e-12 && d <= d_safe_min && d <= std::min(25.0, sp_rtail[spj] + r_need)) {
                        needs_direct = true;
                        break;
                    }
                }
            }
            if (needs_direct) {
                direct_pids.push_back(pid);
            }
        }
    }

    /* Build direct CSR for uncovered (pid, sp_nbr) pairs */
    std::vector<int> dir_nr_need, dir_r_off, dir_csr_off, dir_csr_sp;
    std::vector<double> dir_r_dst, dir_csr_d;
    std::vector<int> dir_pid_map;
    if (!direct_pids.empty()) {
        dir_csr_off.push_back(0);
        for (int pid : direct_pids) {
            const auto& pot = prototypes[pid];
            const int nr_full = static_cast<int>(pot.r.size());
            const double r_need = std::max(pot.r_ws_bohr, pot.r_mt_bohr) * 1.08 + 0.25;
            int nr = 0;
            while (nr < nr_full && pot.r[nr] <= r_need) ++nr;
            nr = std::min(nr_full, std::max(nr + 4, 16));

            /* Identify which sp_nbr are covered by a GEMM task for this pid and its group's d_safe_min */
            std::vector<uint8_t> sp_covered(n_sp, 0);
            double grp_d_safe_min = 0.0;
            for (const auto& gm : groups) {
                if (gm.sp_self != pot.species_index) continue;
                if (std::find(gm.p_list.begin(), gm.p_list.end(), pid) != gm.p_list.end()) {
                    double grp_r_need = 0.0;
                    for (int gp : gm.p_list) {
                        grp_r_need = std::max(
                            grp_r_need,
                            std::max(prototypes[gp].r_ws_bohr, prototypes[gp].r_mt_bohr) * 1.08 + 0.25);
                    }
                    grp_d_safe_min = grp_r_need * 1.05;
                    for (int tidx : gm.task_indices) {
                        sp_covered[gemm_tasks[tidx].sp_nbr] = 1;
                    }
                    break;
                }
            }

            const size_t rep = static_cast<size_t>(proto_rep_site[pid]);
            const auto& drow = dist[rep];
            const int start_e = static_cast<int>(dir_csr_sp.size());
            for (size_t j = 0; j < nat; ++j) {
                if (j == rep) continue;
                const int spj = site_species[j];
                if (sp_n[spj] == 0) continue;
                const double d = drow[j];
                if (sp_covered[spj] && d > grp_d_safe_min) continue;
                if (d <= std::min(25.0, sp_rtail[spj] + r_need) && d > 1e-12) {
                    dir_csr_sp.push_back(spj);
                    dir_csr_d.push_back(d);
                }
            }
            if (static_cast<int>(dir_csr_sp.size()) > start_e) {
                dir_pid_map.push_back(pid);
                dir_nr_need.push_back(nr);
                dir_r_off.push_back(static_cast<int>(dir_r_dst.size()));
                dir_r_dst.insert(dir_r_dst.end(), pot.r.begin(), pot.r.begin() + nr);
                max_direct_nr_need = std::max(max_direct_nr_need, nr);
                dir_csr_off.push_back(static_cast<int>(dir_csr_sp.size()));
            }
        }
        max_direct_r = dir_r_dst.size();
        max_direct_edges = dir_csr_sp.size();
    }

    /* 3. Compute exact upper-bound VRAM and pinned host staging requirements once */
    ArenaSizer d_sz(256);
    ArenaSizer h_sz(64);
    const size_t scalar_elem = use_fp64 ? sizeof(double) : sizeof(float);
    auto add_typed = [&](ArenaSizer& sz, size_t cnt, size_t esz) {
        if (cnt == 0) return;
        const size_t off = align_up(sz.offset, sz.align);
        sz.offset = off + cnt * esz;
        if (sz.offset > sz.peak) sz.peak = sz.offset;
    };

    /* Persistent species tables for the duration of lowdin_superpose_gpu */
    add_typed(d_sz, sp_total, scalar_elem); /* fv */
    add_typed(d_sz, sp_total, scalar_elem); /* frho */
    add_typed(d_sz, sp_total, scalar_elem); /* gv */
    add_typed(d_sz, sp_total, scalar_elem); /* grho */
    add_typed(h_sz, sp_total * 4, scalar_elem);

    const size_t sp_mark_d = d_sz.offset;
    const size_t sp_mark_h = h_sz.offset;

    /* Scratch for stacked basis + single GEMM */
    if (!groups.empty()) {
        const size_t max_nr2 = 2 * max_nr_pad;
        size_t max_grp_h_w = 0;
        for (const auto& gm : groups) {
            size_t sum_w = 0;
            for (int tidx : gm.task_indices) {
                sum_w += static_cast<size_t>(gemm_tasks[tidx].M) * gemm_tasks[tidx].ng_pad;
            }
            max_grp_h_w = std::max(max_grp_h_w, sum_w);
        }
        add_typed(d_sz, max_nr_pad, scalar_elem);              /* d_r_dst */
        add_typed(d_sz, max_group_elems, sizeof(double));      /* d_acc_dv */
        add_typed(d_sz, max_group_elems, sizeof(double));      /* d_acc_drho_vol */
        add_typed(d_sz, max_nr2 * max_M, scalar_elem);         /* d_B_stack */
        add_typed(d_sz, max_M * max_ng_pad, scalar_elem);      /* d_W */
        add_typed(d_sz, max_nr2 * max_ng_pad, scalar_elem);    /* d_C_stack */
        if (precision == 3) {
            add_typed(d_sz, 2, sizeof(float));                 /* d_max_VR */
            add_typed(d_sz, max_nr2 * max_M, sizeof(__half));  /* d_B16 */
            add_typed(d_sz, max_M * max_ng_pad, sizeof(__half)); /* d_W16 */
        }
        add_typed(h_sz, max_nr_pad, scalar_elem);
        add_typed(h_sz, max_grp_h_w + std::max<size_t>(1024, static_cast<size_t>(n_sp) * 64), scalar_elem);
        add_typed(h_sz, max_group_elems, sizeof(double));
        add_typed(h_sz, max_group_elems, sizeof(double));
    }

    /* Scratch for direct fallback (if any) */
    if (!dir_pid_map.empty()) {
        d_sz.offset = sp_mark_d;
        h_sz.offset = sp_mark_h;
        const size_t nd = dir_pid_map.size();
        add_typed(d_sz, nd, sizeof(int));
        add_typed(d_sz, nd, sizeof(int));
        add_typed(d_sz, nd + 1, sizeof(int));
        add_typed(d_sz, max_direct_edges, sizeof(int));
        add_typed(d_sz, n_sp, sizeof(int));
        add_typed(d_sz, n_sp, sizeof(int));
        add_typed(d_sz, max_direct_r, scalar_elem);
        add_typed(d_sz, max_direct_edges, scalar_elem);
        add_typed(d_sz, n_sp, scalar_elem);
        add_typed(d_sz, n_sp, scalar_elem);
        add_typed(d_sz, n_sp, scalar_elem);
        add_typed(d_sz, max_direct_r, scalar_elem);
        add_typed(d_sz, max_direct_r, scalar_elem);

        add_typed(h_sz, nd * 3 + 1 + max_direct_edges + n_sp * 2 + 256, sizeof(int));
        add_typed(h_sz, max_direct_r + max_direct_edges + n_sp * 3 + 256, scalar_elem);
        add_typed(h_sz, max_direct_r * 2 + 256, scalar_elem);
    }

    if (ctx.d_arena.reserve(d_sz.peak) != cudaSuccess ||
        ctx.h_arena.reserve(h_sz.peak) != cudaSuccess) {
        return 92;
    }

    /* Upload species tables once (FP64 or FP32) */
    void* d_fv_v = nullptr;
    void* d_frho_v = nullptr;
    void* d_gv_v = nullptr;
    void* d_grho_v = nullptr;
    if (use_fp64) {
        double* d_fv = ctx.d_arena.alloc<double>(sp_total);
        double* d_frho = ctx.d_arena.alloc<double>(sp_total);
        double* d_gv = ctx.d_arena.alloc<double>(sp_total);
        double* d_grho = ctx.d_arena.alloc<double>(sp_total);
        double* h_st = ctx.h_arena.alloc<double>(sp_total * 4);
        std::memcpy(h_st + 0 * sp_total, all_fv_d.data(), sp_total * sizeof(double));
        std::memcpy(h_st + 1 * sp_total, all_frho_d.data(), sp_total * sizeof(double));
        std::memcpy(h_st + 2 * sp_total, all_gv_d.data(), sp_total * sizeof(double));
        std::memcpy(h_st + 3 * sp_total, all_grho_d.data(), sp_total * sizeof(double));
        cudaMemcpyAsync(d_fv, h_st + 0 * sp_total, sp_total * sizeof(double), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_frho, h_st + 1 * sp_total, sp_total * sizeof(double), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_gv, h_st + 2 * sp_total, sp_total * sizeof(double), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_grho, h_st + 3 * sp_total, sp_total * sizeof(double), cudaMemcpyHostToDevice, stream);
        d_fv_v = d_fv; d_frho_v = d_frho; d_gv_v = d_gv; d_grho_v = d_grho;
    } else {
        float* d_fv = ctx.d_arena.alloc<float>(sp_total);
        float* d_frho = ctx.d_arena.alloc<float>(sp_total);
        float* d_gv = ctx.d_arena.alloc<float>(sp_total);
        float* d_grho = ctx.d_arena.alloc<float>(sp_total);
        float* h_st = ctx.h_arena.alloc<float>(sp_total * 4);
        for (size_t i = 0; i < sp_total; ++i) {
            h_st[0 * sp_total + i] = static_cast<float>(all_fv_d[i]);
            h_st[1 * sp_total + i] = static_cast<float>(all_frho_d[i]);
            h_st[2 * sp_total + i] = static_cast<float>(all_gv_d[i]);
            h_st[3 * sp_total + i] = static_cast<float>(all_grho_d[i]);
        }
        cudaMemcpyAsync(d_fv, h_st + 0 * sp_total, sp_total * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_frho, h_st + 1 * sp_total, sp_total * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_gv, h_st + 2 * sp_total, sp_total * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_grho, h_st + 3 * sp_total, sp_total * sizeof(float), cudaMemcpyHostToDevice, stream);
        d_fv_v = d_fv; d_frho_v = d_frho; d_gv_v = d_gv; d_grho_v = d_grho;
    }

    const size_t base_d_mark = ctx.d_arena.mark();
    const size_t base_h_mark = ctx.h_arena.mark();

    /* 4. Execute Pure GPU Basis Tabulation + Single Stacked GEMM per (self_group, sp_nbr) */
    if (!groups.empty()) {
        cublasSetMathMode(
            handle,
            (precision == 0) ? CUBLAS_PEDANTIC_MATH :
            (precision == 1) ? CUBLAS_DEFAULT_MATH :
            (precision == 2) ? CUBLAS_TF32_TENSOR_OP_MATH :
                               CUBLAS_TENSOR_OP_MATH);

        for (const auto& gm : groups) {
            ctx.d_arena.rewind(base_d_mark);
            ctx.h_arena.rewind(base_h_mark);

            const int ng = gm.ng;
            const int nr = gm.nr;
            const int nr_pad = gm.nr_pad;
            const int nr2 = 2 * nr_pad;
            const size_t grp_elems = static_cast<size_t>(ng) * nr;
            const auto& r_dst = prototypes[gm.p_list[0]].r;

            void* d_rdst_v = nullptr;
            if (use_fp64) {
                double* d_r = ctx.d_arena.alloc<double>(nr_pad);
                double* h_r = ctx.h_arena.alloc<double>(nr_pad);
                std::memcpy(h_r, r_dst.data(), nr * sizeof(double));
                for (int k = nr; k < nr_pad; ++k) h_r[k] = 1.0;
                cudaMemcpyAsync(d_r, h_r, nr_pad * sizeof(double), cudaMemcpyHostToDevice, stream);
                d_rdst_v = d_r;
            } else {
                float* d_r = ctx.d_arena.alloc<float>(nr_pad);
                float* h_r = ctx.h_arena.alloc<float>(nr_pad);
                for (int k = 0; k < nr; ++k) h_r[k] = static_cast<float>(r_dst[k]);
                for (int k = nr; k < nr_pad; ++k) h_r[k] = 1.0f;
                cudaMemcpyAsync(d_r, h_r, nr_pad * sizeof(float), cudaMemcpyHostToDevice, stream);
                d_rdst_v = d_r;
            }

            double* d_acc_dv = ctx.d_arena.alloc<double>(grp_elems);
            double* d_acc_drho_vol = ctx.d_arena.alloc<double>(grp_elems);
            cudaMemsetAsync(d_acc_dv, 0, grp_elems * sizeof(double), stream);
            cudaMemsetAsync(d_acc_drho_vol, 0, grp_elems * sizeof(double), stream);

            const size_t task_d_mark = ctx.d_arena.mark();

            for (int tidx : gm.task_indices) {
                const GemmTask& gt = gemm_tasks[tidx];
                ctx.d_arena.rewind(task_d_mark);
                /* Note: h_arena is NOT rewound here so back-to-back async H2D DMAs stay race-free! */

                const int M = gt.M;
                const int ng_pad = gt.ng_pad;
                const int sp = gt.sp_nbr;
                const int ns = sp_n[sp];
                const int soff = sp_off[sp];

                const dim3 b_blk(128, 1);
                const dim3 b_grd((nr_pad + 127) / 128, M);
                const dim3 a_blk(128, 1);
                const dim3 a_grd((nr + 127) / 128, ng);

                if (precision == 0 /* FP64 cublasDgemm */) {
                    const size_t w_sz = static_cast<size_t>(M) * ng_pad;
                    const size_t b_sz = static_cast<size_t>(nr2) * M;
                    const size_t c_sz = static_cast<size_t>(nr2) * ng_pad;

                    double* d_B = ctx.d_arena.alloc<double>(b_sz);
                    double* d_W = ctx.d_arena.alloc<double>(w_sz);
                    double* d_C = ctx.d_arena.alloc<double>(c_sz);
                    double* h_W = ctx.h_arena.alloc<double>(w_sz);
                    std::memset(h_W, 0, w_sz * sizeof(double));

                    const double d_lo = gt.d_lo;
                    const double h_d = gt.h_d;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ng >= 32)
#endif
                    for (int g = 0; g < ng; ++g) {
                        double* col = h_W + static_cast<size_t>(g) * M;
                        const int e0 = gt.edge_off[g];
                        const int e1 = gt.edge_off[g + 1];
                        for (int e = e0; e < e1; ++e) {
                            const double d = gt.edge_d[e];
                            const double pos = std::clamp(std::log(d / d_lo) / h_d, 0.0, static_cast<double>(M - 1));
                            const int idx = std::min(static_cast<int>(pos), M - 2);
                            int m0 = (idx == 0) ? 0 : idx - 1;
                            if (m0 + 3 >= M) m0 = M - 4;
                            const double u = pos - static_cast<double>(m0);
                            const double u0 = u, u1 = u - 1.0, u2 = u - 2.0, u3 = u - 3.0;
                            col[m0 + 0] += -(u1 * u2 * u3) * (1.0 / 6.0);
                            col[m0 + 1] +=  (u0 * u2 * u3) * 0.5;
                            col[m0 + 2] += -(u0 * u1 * u3) * 0.5;
                            col[m0 + 3] +=  (u0 * u1 * u2) * (1.0 / 6.0);
                        }
                    }

                    cudaMemcpyAsync(d_W, h_W, w_sz * sizeof(double), cudaMemcpyHostToDevice, stream);

                    build_lowdin_basis_stacked_kernel<double, false><<<b_grd, b_blk, 0, stream>>>(
                        M, nr, nr_pad, d_lo, h_d, static_cast<const double*>(d_rdst_v),
                        ns, sp_r0[sp], sp_rtail[sp], sp_inv_h[sp],
                        static_cast<const double*>(d_fv_v) + soff,
                        static_cast<const double*>(d_frho_v) + soff,
                        static_cast<const double*>(d_gv_v) + soff,
                        static_cast<const double*>(d_grho_v) + soff,
                        d_B, nullptr);

                    const double alpha = 1.0, beta = 0.0;
                    if (cublasDgemm(
                            handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            nr2, ng_pad, M,
                            &alpha,
                            d_B, nr2,
                            d_W, M,
                            &beta,
                            d_C, nr2) != CUBLAS_STATUS_SUCCESS) {
                        return 92;
                    }

                    accum_C_stack_to_group_kernel<double, false><<<a_grd, a_blk, 0, stream>>>(
                        ng, nr, nr_pad, 1.0f, nullptr, d_C, d_acc_dv, d_acc_drho_vol);
                } else {
                    const size_t w_sz = static_cast<size_t>(M) * ng_pad;
                    const size_t b_sz = static_cast<size_t>(nr2) * M;
                    const size_t c_sz = static_cast<size_t>(nr2) * ng_pad;

                    float* d_B = ctx.d_arena.alloc<float>(b_sz);
                    float* d_W = ctx.d_arena.alloc<float>(w_sz);
                    float* d_C = ctx.d_arena.alloc<float>(c_sz);
                    float* d_max_VR = (precision == 3) ? ctx.d_arena.alloc<float>(2) : nullptr;
                    __half* d_B16 = (precision == 3) ? ctx.d_arena.alloc<__half>(b_sz) : nullptr;
                    __half* d_W16 = (precision == 3) ? ctx.d_arena.alloc<__half>(w_sz) : nullptr;

                    float* h_W = ctx.h_arena.alloc<float>(w_sz);
                    std::memset(h_W, 0, w_sz * sizeof(float));

                    const double d_lo = gt.d_lo;
                    const double h_d = gt.h_d;
                    float max_W = 0.0f;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : max_W) if(ng >= 32)
#endif
                    for (int g = 0; g < ng; ++g) {
                        float* col = h_W + static_cast<size_t>(g) * M;
                        const int e0 = gt.edge_off[g];
                        const int e1 = gt.edge_off[g + 1];
                        for (int e = e0; e < e1; ++e) {
                            const double d = gt.edge_d[e];
                            const double pos = std::clamp(std::log(d / d_lo) / h_d, 0.0, static_cast<double>(M - 1));
                            const int idx = std::min(static_cast<int>(pos), M - 2);
                            int m0 = (idx == 0) ? 0 : idx - 1;
                            if (m0 + 3 >= M) m0 = M - 4;
                            const double u = pos - static_cast<double>(m0);
                            const double u0 = u, u1 = u - 1.0, u2 = u - 2.0, u3 = u - 3.0;
                            col[m0 + 0] += static_cast<float>(-(u1 * u2 * u3) * (1.0 / 6.0));
                            col[m0 + 1] += static_cast<float>( (u0 * u2 * u3) * 0.5);
                            col[m0 + 2] += static_cast<float>(-(u0 * u1 * u3) * 0.5);
                            col[m0 + 3] += static_cast<float>( (u0 * u1 * u2) * (1.0 / 6.0));
                        }
                        if (precision == 3) {
                            for (int m = 0; m < M; ++m) {
                                max_W = std::max(max_W, std::abs(col[m]));
                            }
                        }
                    }

                    cudaMemcpyAsync(d_W, h_W, w_sz * sizeof(float), cudaMemcpyHostToDevice, stream);

                    if (precision == 3 /* Tensor-FP16 single stacked GEMM with zero D2H sync */) {
                        cudaMemsetAsync(d_max_VR, 0, 2 * sizeof(float), stream);
                        build_lowdin_basis_stacked_kernel<float, true><<<b_grd, b_blk, 0, stream>>>(
                            M, nr, nr_pad, static_cast<float>(d_lo), static_cast<float>(h_d),
                            static_cast<const float*>(d_rdst_v),
                            ns, static_cast<float>(sp_r0[sp]), static_cast<float>(sp_rtail[sp]),
                            static_cast<float>(sp_inv_h[sp]),
                            static_cast<const float*>(d_fv_v) + soff,
                            static_cast<const float*>(d_frho_v) + soff,
                            static_cast<const float*>(d_gv_v) + soff,
                            static_cast<const float*>(d_grho_v) + soff,
                            d_B, d_max_VR);

                        const float sW = (max_W > 1e-30f) ? (512.0f / max_W) : 1.0f;
                        const float inv_sW = (max_W > 1e-30f) ? (max_W / 512.0f) : 1.0f;
                        scale_B_f32_to_f16_stacked_kernel<<<static_cast<int>((b_sz + 255) / 256), 256, 0, stream>>>(
                            nr2, nr_pad, M, d_max_VR, d_B, d_B16);
                        float_to_half_kernel<<<static_cast<int>((w_sz + 255) / 256), 256, 0, stream>>>(
                            w_sz, sW, d_W, d_W16);

                        const float alpha = 1.0f, beta = 0.0f;
                        if (cublasGemmEx(
                                handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                nr2, ng_pad, M,
                                &alpha,
                                d_B16, CUDA_R_16F, nr2,
                                d_W16, CUDA_R_16F, M,
                                &beta,
                                d_C, CUDA_R_32F, nr2,
                                CUBLAS_COMPUTE_32F_FAST_16F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                            return 92;
                        }

                        accum_C_stack_to_group_kernel<float, true><<<a_grd, a_blk, 0, stream>>>(
                            ng, nr, nr_pad, inv_sW, d_max_VR, d_C, d_acc_dv, d_acc_drho_vol);
                    } else {
                        build_lowdin_basis_stacked_kernel<float, false><<<b_grd, b_blk, 0, stream>>>(
                            M, nr, nr_pad, static_cast<float>(d_lo), static_cast<float>(h_d),
                            static_cast<const float*>(d_rdst_v),
                            ns, static_cast<float>(sp_r0[sp]), static_cast<float>(sp_rtail[sp]),
                            static_cast<float>(sp_inv_h[sp]),
                            static_cast<const float*>(d_fv_v) + soff,
                            static_cast<const float*>(d_frho_v) + soff,
                            static_cast<const float*>(d_gv_v) + soff,
                            static_cast<const float*>(d_grho_v) + soff,
                            d_B, nullptr);

                        const float alpha = 1.0f, beta = 0.0f;
                        if (precision == 2 /* Mixed TF32 Tensor Core */) {
                            if (cublasGemmEx(
                                    handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                    nr2, ng_pad, M,
                                    &alpha,
                                    d_B, CUDA_R_32F, nr2,
                                    d_W, CUDA_R_32F, M,
                                    &beta,
                                    d_C, CUDA_R_32F, nr2,
                                    CUBLAS_COMPUTE_32F_FAST_TF32,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                                return 92;
                            }
                        } else {
                            if (cublasSgemm(
                                    handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                    nr2, ng_pad, M,
                                    &alpha,
                                    d_B, nr2,
                                    d_W, M,
                                    &beta,
                                    d_C, nr2) != CUBLAS_STATUS_SUCCESS) {
                                return 92;
                            }
                        }

                        accum_C_stack_to_group_kernel<float, false><<<a_grd, a_blk, 0, stream>>>(
                            ng, nr, nr_pad, 1.0f, nullptr, d_C, d_acc_dv, d_acc_drho_vol);
                    }
                }
            }

            /* Single D2H copy per self_group! */
            double* h_acc_dv = ctx.h_arena.alloc<double>(grp_elems);
            double* h_acc_dr = ctx.h_arena.alloc<double>(grp_elems);
            cudaMemcpyAsync(h_acc_dv, d_acc_dv, grp_elems * sizeof(double), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_acc_dr, d_acc_drho_vol, grp_elems * sizeof(double), cudaMemcpyDeviceToHost, stream);
            const cudaError_t sync_err = cudaStreamSynchronize(stream);
    const cudaError_t last_err = cudaGetLastError();
    if (sync_err != cudaSuccess || last_err != cudaSuccess) {
        return 93;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ng >= 16)
#endif
            for (int g = 0; g < ng; ++g) {
                auto& pot = prototypes[gm.p_list[g]];
                const double* dv_row = h_acc_dv + static_cast<size_t>(g) * nr;
                const double* dr_row = h_acc_dr + static_cast<size_t>(g) * nr;
                for (int k = 0; k < nr; ++k) {
                    const double rk = pot.r[k];
                    pot.v_coul_ry[k] += dv_row[k];
                    pot.rho_rad[k] += (kFourPi * rk * rk) * dr_row[k];
                }
            }
        }
    }

    /* 5. Direct CUDA CSR fallback for tiny uncovered groups (e.g. single absorber site) */
    if (!dir_pid_map.empty()) {
        ctx.d_arena.rewind(base_d_mark);
        ctx.h_arena.rewind(base_h_mark);

        const int nd = static_cast<int>(dir_pid_map.size());
        const size_t n_rdst = dir_r_dst.size();
        const size_t n_edges = dir_csr_sp.size();

        int* d_p_nr = ctx.d_arena.alloc<int>(nd);
        int* d_p_off = ctx.d_arena.alloc<int>(nd);
        int* d_csr_off = ctx.d_arena.alloc<int>(nd + 1);
        int* d_csr_sp = ctx.d_arena.alloc<int>(n_edges);
        int* d_sp_n = ctx.d_arena.alloc<int>(n_sp);
        int* d_sp_off = ctx.d_arena.alloc<int>(n_sp);

        int* h_p_nr = ctx.h_arena.alloc<int>(nd);
        int* h_p_off = ctx.h_arena.alloc<int>(nd);
        int* h_csr_off = ctx.h_arena.alloc<int>(nd + 1);
        int* h_csr_sp = ctx.h_arena.alloc<int>(n_edges);
        int* h_sp_n = ctx.h_arena.alloc<int>(n_sp);
        int* h_sp_off = ctx.h_arena.alloc<int>(n_sp);
        std::memcpy(h_p_nr, dir_nr_need.data(), nd * sizeof(int));
        std::memcpy(h_p_off, dir_r_off.data(), nd * sizeof(int));
        std::memcpy(h_csr_off, dir_csr_off.data(), (nd + 1) * sizeof(int));
        std::memcpy(h_csr_sp, dir_csr_sp.data(), n_edges * sizeof(int));
        std::memcpy(h_sp_n, sp_n.data(), n_sp * sizeof(int));
        std::memcpy(h_sp_off, sp_off.data(), n_sp * sizeof(int));

        cudaMemcpyAsync(d_p_nr, h_p_nr, nd * sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_p_off, h_p_off, nd * sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_csr_off, h_csr_off, (nd + 1) * sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_csr_sp, h_csr_sp, n_edges * sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_sp_n, h_sp_n, n_sp * sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_sp_off, h_sp_off, n_sp * sizeof(int), cudaMemcpyHostToDevice, stream);

        const int total_threads = nd * max_direct_nr_need;
        const int block = 256;
        const int grid = (total_threads + block - 1) / block;

        if (use_fp64) {
            double* d_rdst = ctx.d_arena.alloc<double>(n_rdst);
            double* d_csrd = ctx.d_arena.alloc<double>(n_edges);
            double* d_sr0 = ctx.d_arena.alloc<double>(n_sp);
            double* d_srt = ctx.d_arena.alloc<double>(n_sp);
            double* d_sih = ctx.d_arena.alloc<double>(n_sp);
            double* d_dv = ctx.d_arena.alloc<double>(n_rdst);
            double* d_drho = ctx.d_arena.alloc<double>(n_rdst);

            double* h_rdst = ctx.h_arena.alloc<double>(n_rdst);
            double* h_csrd = ctx.h_arena.alloc<double>(n_edges);
            double* h_sr0 = ctx.h_arena.alloc<double>(n_sp);
            double* h_srt = ctx.h_arena.alloc<double>(n_sp);
            double* h_sih = ctx.h_arena.alloc<double>(n_sp);
            double* h_dv = ctx.h_arena.alloc<double>(n_rdst);
            double* h_drho = ctx.h_arena.alloc<double>(n_rdst);

            std::memcpy(h_rdst, dir_r_dst.data(), n_rdst * sizeof(double));
            std::memcpy(h_csrd, dir_csr_d.data(), n_edges * sizeof(double));
            std::memcpy(h_sr0, sp_r0.data(), n_sp * sizeof(double));
            std::memcpy(h_srt, sp_rtail.data(), n_sp * sizeof(double));
            std::memcpy(h_sih, sp_inv_h.data(), n_sp * sizeof(double));

            cudaMemcpyAsync(d_rdst, h_rdst, n_rdst * sizeof(double), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_csrd, h_csrd, n_edges * sizeof(double), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_sr0, h_sr0, n_sp * sizeof(double), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_srt, h_srt, n_sp * sizeof(double), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_sih, h_sih, n_sp * sizeof(double), cudaMemcpyHostToDevice, stream);

            lowdin_direct_kernel<double><<<grid, block, 0, stream>>>(
                nd, max_direct_nr_need, d_p_nr, d_p_off, d_rdst,
                d_csr_off, d_csr_sp, d_csrd,
                d_sp_n, d_sp_off, d_sr0, d_srt, d_sih,
                static_cast<const double*>(d_fv_v),
                static_cast<const double*>(d_frho_v),
                static_cast<const double*>(d_gv_v),
                static_cast<const double*>(d_grho_v),
                d_dv, d_drho);

            cudaMemcpyAsync(h_dv, d_dv, n_rdst * sizeof(double), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_drho, d_drho, n_rdst * sizeof(double), cudaMemcpyDeviceToHost, stream);
            const cudaError_t sync_err = cudaStreamSynchronize(stream);
    const cudaError_t last_err = cudaGetLastError();
    if (sync_err != cudaSuccess || last_err != cudaSuccess) {
        return 93;
    }

            for (int di = 0; di < nd; ++di) {
                const int pid = dir_pid_map[di];
                const int off = dir_r_off[di];
                const int nr = dir_nr_need[di];
                for (int k = 0; k < nr; ++k) {
                    prototypes[pid].v_coul_ry[k] += h_dv[off + k];
                    prototypes[pid].rho_rad[k] += h_drho[off + k];
                }
            }
        } else {
            float* d_rdst = ctx.d_arena.alloc<float>(n_rdst);
            float* d_csrd = ctx.d_arena.alloc<float>(n_edges);
            float* d_sr0 = ctx.d_arena.alloc<float>(n_sp);
            float* d_srt = ctx.d_arena.alloc<float>(n_sp);
            float* d_sih = ctx.d_arena.alloc<float>(n_sp);
            float* d_dv = ctx.d_arena.alloc<float>(n_rdst);
            float* d_drho = ctx.d_arena.alloc<float>(n_rdst);

            float* h_rdst = ctx.h_arena.alloc<float>(n_rdst);
            float* h_csrd = ctx.h_arena.alloc<float>(n_edges);
            float* h_sr0 = ctx.h_arena.alloc<float>(n_sp);
            float* h_srt = ctx.h_arena.alloc<float>(n_sp);
            float* h_sih = ctx.h_arena.alloc<float>(n_sp);
            float* h_dv = ctx.h_arena.alloc<float>(n_rdst);
            float* h_drho = ctx.h_arena.alloc<float>(n_rdst);

            for (size_t i = 0; i < n_rdst; ++i) h_rdst[i] = static_cast<float>(dir_r_dst[i]);
            for (size_t i = 0; i < n_edges; ++i) h_csrd[i] = static_cast<float>(dir_csr_d[i]);
            for (int i = 0; i < n_sp; ++i) {
                h_sr0[i] = static_cast<float>(sp_r0[i]);
                h_srt[i] = static_cast<float>(sp_rtail[i]);
                h_sih[i] = static_cast<float>(sp_inv_h[i]);
            }

            cudaMemcpyAsync(d_rdst, h_rdst, n_rdst * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_csrd, h_csrd, n_edges * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_sr0, h_sr0, n_sp * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_srt, h_srt, n_sp * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_sih, h_sih, n_sp * sizeof(float), cudaMemcpyHostToDevice, stream);

            lowdin_direct_kernel<float><<<grid, block, 0, stream>>>(
                nd, max_direct_nr_need, d_p_nr, d_p_off, d_rdst,
                d_csr_off, d_csr_sp, d_csrd,
                d_sp_n, d_sp_off, d_sr0, d_srt, d_sih,
                static_cast<const float*>(d_fv_v),
                static_cast<const float*>(d_frho_v),
                static_cast<const float*>(d_gv_v),
                static_cast<const float*>(d_grho_v),
                d_dv, d_drho);

            cudaMemcpyAsync(h_dv, d_dv, n_rdst * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_drho, d_drho, n_rdst * sizeof(float), cudaMemcpyDeviceToHost, stream);
            const cudaError_t sync_err = cudaStreamSynchronize(stream);
    const cudaError_t last_err = cudaGetLastError();
    if (sync_err != cudaSuccess || last_err != cudaSuccess) {
        return 93;
    }

            for (int di = 0; di < nd; ++di) {
                const int pid = dir_pid_map[di];
                const int off = dir_r_off[di];
                const int nr = dir_nr_need[di];
                for (int k = 0; k < nr; ++k) {
                    prototypes[pid].v_coul_ry[k] += static_cast<double>(h_dv[off + k]);
                    prototypes[pid].rho_rad[k] += static_cast<double>(h_drho[off + k]);
                }
            }
        }
    }

    cudaEventRecord(ctx.ev_stop, stream);
    const cudaError_t ev_sync_err = cudaEventSynchronize(ctx.ev_stop);
    const cudaError_t ev_last_err = cudaGetLastError();
    if (ev_sync_err != cudaSuccess || ev_last_err != cudaSuccess) {
        return 93;
    }
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ctx.ev_start, ctx.ev_stop);

    if (tel) {
        tel->backend_used = 1;
        tel->precision_used = precision;
        tel->mt_gpu_ms = static_cast<double>(elapsed_ms);
        tel->peak_vram_mb = std::max(tel->peak_vram_mb, ctx.d_arena.peak_mb());
    }
    return 0;
}

int compute_tmatrix_gpu(
    const mt::MuffinTinModel& mt,
    const std::vector<double>& energies_ry,
    const cont::ContinuumOptions& opt,
    int precision,
    cont::TMatrixSolution& out_sol,
    GpuTelemetry* tel) {
    if (!is_available()) return 90;
    if (mt.prototypes.empty() || energies_ry.empty()) return 1;

    const int n_e = static_cast<int>(energies_ry.size());
    const int n_p = static_cast<int>(mt.prototypes.size());
    const int nr = static_cast<int>(mt.prototypes[0].r.size());
    for (int ip = 1; ip < n_p; ++ip) {
        if (static_cast<int>(mt.prototypes[ip].r.size()) != nr) return 93;
    }

    GpuContext& ctx = gpu_ctx();
    std::lock_guard<std::mutex> lock(ctx.mtx);
    if (!ctx.ensure_init()) return 92;

    cudaStream_t stream = ctx.stream;
    ctx.d_arena.reset_call();
    ctx.h_arena.reset_call();

    cudaEventRecord(ctx.ev_start, stream);

    out_sol = cont::TMatrixSolution{};
    out_sol.options = opt;
    out_sol.energies_ry = energies_ry;
    out_sol.n_energies = n_e;
    out_sol.n_prototypes = n_p;
    out_sol.atom_to_proto.assign(mt.atom_to_proto.begin(), mt.atom_to_proto.end());
    out_sol.table.resize(static_cast<size_t>(n_e) * static_cast<size_t>(n_p));
    out_sol.k_eff_per_energy.resize(static_cast<size_t>(n_e));
    out_sol.v0_ry_per_energy.resize(static_cast<size_t>(n_e));

    /* 1. Compute per-energy v0_ry and k_eff on host in FP64 */
    const bool use_mpse =
        (opt.poles_override != nullptr) ||
        (mt.xc == mt::XcType::MpseComplex) ||
        (mt.xc == mt::XcType::MpseReal) ||
        (mt.xc == mt::XcType::PennComplex);
    const bool mpse_real_only = (mt.xc == mt::XcType::MpseReal);
    mpse::PoleSet auto_poles{};
    const mpse::PoleSet* active_poles = opt.poles_override;
    mpse::MpseConfig active_mpse_cfg{};
    if (opt.mpse_override) {
        active_mpse_cfg = *opt.mpse_override;
    } else if (mt.xc == mt::XcType::PennComplex) {
        active_mpse_cfg.dispersion = mpse::DispersionMode::PennFpa;
    }
    if (use_mpse && !active_poles) {
        if (mpse::build_auto_poles_from_mt(
                mt, active_mpse_cfg.atomic_density_bohr3, 0.0, 16, auto_poles) != 0) {
            return 3;
        }
        active_poles = &auto_poles;
    }

    double vx_static = 0.0;
    mt::eval_exchange_correlation(mt::XcType::XAlphaReal, mt.rs_int, 0.0, mt.alpha_xalpha, &vx_static, nullptr);
    const double gamma = std::max(0.0, opt.gamma_ry);
    const double c_au = TARIS_SPEED_OF_LIGHT_AU;

    std::vector<cd> v0_ry_vec(n_e), k_eff_vec(n_e);
    std::vector<double> v0_ha_re(n_e), v0_ha_im(n_e), imfp_vim_ry(n_e, -1.0);
    bool has_imfp_override = false;

    for (int ie = 0; ie < n_e; ++ie) {
        double v0_re_xc = 0.0, v0_im_xc = 0.0;
        if (use_mpse) {
            const auto pt = mpse::eval_mpse_point(
                *active_poles, active_mpse_cfg, mt.rs_int, mt.rs_int,
                energies_ry[ie], static_cast<int>(opt.mode), mpse_real_only);
            v0_re_xc = pt.re_ry;
            v0_im_xc = pt.im_mag_ry;
        } else {
            mt::eval_exchange_correlation(mt.xc, mt.rs_int, energies_ry[ie], mt.alpha_xalpha, &v0_re_xc, &v0_im_xc);
        }
        const double v0_re_val = (mt.v_cons_ry - vx_static) + v0_re_xc + opt.v0_shift_ry;
        const double e_tot_val = energies_ry[ie] + mt.ef_tr_ry;
        double vim_total = gamma + v0_im_xc;
        if (static_cast<size_t>(ie) < opt.imfp_override_bohr.size() &&
            opt.imfp_override_bohr[static_cast<size_t>(ie)] > 0.0) {
            vim_total = cont::imfp_bohr_to_vim_ry(
                e_tot_val, v0_re_val, opt.imfp_override_bohr[static_cast<size_t>(ie)], opt.mode);
            imfp_vim_ry[ie] = vim_total;
            has_imfp_override = true;
        }
        const cd v0_ry(v0_re_val, -vim_total);
        v0_ry_vec[ie] = v0_ry;
        out_sol.v0_ry_per_energy[ie] = v0_ry;
        v0_ha_re[ie] = 0.5 * v0_ry.real();
        v0_ha_im[ie] = 0.5 * v0_ry.imag();

        const cd e_tot_ry(e_tot_val, 0.0);
        const cd de_ry = e_tot_ry - v0_ry;
        cd k2 = de_ry;
        if (opt.mode != cont::RelativisticMode::NR) {
            const cd de_ha = 0.5 * de_ry;
            k2 = de_ry * (1.0 + de_ha / (2.0 * c_au * c_au));
        }
        cd k_eff = std::sqrt(k2);
        if (k_eff.imag() < 0.0) k_eff = -k_eff;
        if (std::abs(k_eff) < 1e-6) k_eff = cd(1e-6, 0.0);
        k_eff_vec[ie] = k_eff;
        out_sol.k_eff_per_energy[ie] = k_eff;
    }

    int l_max_ke_override = -1;
    if (opt.lmax_mode == cont::LmaxMode::MaxKe) {
        const double e_max = *std::max_element(energies_ry.begin(), energies_ry.end());
        double r_max_mt = 0.0;
        for (const auto& p : mt.prototypes) r_max_mt = std::max(r_max_mt, p.r_mt_bohr);
        const double k_approx = std::sqrt(std::max(1.0, e_max + mt.ef_tr_ry - (mt.v_cons_ry + opt.v0_shift_ry)));
        l_max_ke_override = std::clamp(
            static_cast<int>(std::ceil(k_approx * r_max_mt)) + 8,
            4,
            std::clamp(opt.max_tl, 0, 64));
    }

    /* 2. Build prototype metadata and entry/channel layout (zero atomic counter needed!) */
    std::vector<int> proto_z(n_p), proto_imt(n_p), proto_ieval(n_p);
    std::vector<double> proto_rmt(n_p), proto_h(n_p);
    const size_t n_pr = static_cast<size_t>(n_p) * nr;
    std::vector<double> proto_r(n_pr), proto_rho(n_pr), proto_vcoul(n_pr);

    for (int ip = 0; ip < n_p; ++ip) {
        const auto& p = mt.prototypes[ip];
        proto_z[ip] = p.z;
        size_t i_mt = 0;
        while (i_mt + 1 < static_cast<size_t>(nr) && p.r[i_mt + 1] <= p.r_mt_bohr) ++i_mt;
        proto_imt[ip] = static_cast<int>(i_mt);
        proto_ieval[ip] = std::min(nr, static_cast<int>(i_mt) + 3);
        proto_rmt[ip] = p.r_mt_bohr;
        proto_h[ip] = std::log(p.r.back() / p.r.front()) / static_cast<double>(nr - 1);
        const size_t off = static_cast<size_t>(ip) * nr;
        std::memcpy(proto_r.data() + off, p.r.data(), nr * sizeof(double));
        std::memcpy(proto_rho.data() + off, p.rho_rad.data(), nr * sizeof(double));
        std::memcpy(proto_vcoul.data() + off, p.v_coul_ry.data(), nr * sizeof(double));
    }

    const int rel_mode_i = static_cast<int>(opt.mode);
    const int l_promote_thresh = (opt.l_promote_cutoff >= 0) ? opt.l_promote_cutoff : 14;
    const int n_entries = n_e * n_p;
    std::vector<int> entry_lcap(n_entries, 0);
    std::vector<int> entry_toff(n_entries, 0);
    std::vector<int> entry_wf_base(n_entries, 0);
    std::vector<int> task_wf_slot;
    task_wf_slot.reserve(static_cast<size_t>(n_entries) * 20);

    int wf_slot_count = 0;
    int total_tasks = 0;
    int promoted_l_count = 0;
    int max_ch_low = 0;
    int max_ch_high = 0;

    for (int ie = 0; ie < n_e; ++ie) {
        for (int ip = 0; ip < n_p; ++ip) {
            const int l_cap = (l_max_ke_override >= 0)
                ? std::clamp(l_max_ke_override, 0, 64)
                : cont::choose_energy_lmax(mt.prototypes[ip], k_eff_vec[ie].real(), opt);
            const int eidx = ie * n_p + ip;
            entry_lcap[eidx] = l_cap;
            entry_toff[eidx] = total_tasks;
            entry_wf_base[eidx] = static_cast<int>(task_wf_slot.size());

            const bool keep_wf_proto = mt.prototypes[ip].is_absorber || (n_p <= 8);
            const int n_ch = (rel_mode_i == 2) ? (2 * l_cap + 1) : (l_cap + 1);
            for (int c = 0; c < n_ch; ++c) {
                int l = (rel_mode_i == 2) ? ((c == 0) ? 0 : ((c + 1) >> 1)) : c;
                if ((precision == 2 || precision == 3) && l >= l_promote_thresh) {
                    ++promoted_l_count;
                }
                if (keep_wf_proto && l <= 6) {
                    task_wf_slot.push_back(wf_slot_count++);
                } else {
                    task_wf_slot.push_back(-1);
                }
            }
            if (precision == 2 || precision == 3) {
                const int l_lo_max = std::min(l_cap, l_promote_thresh - 1);
                const int ch_lo = (l_lo_max < 0)
                    ? 0
                    : ((rel_mode_i == 2) ? (2 * l_lo_max + 1) : (l_lo_max + 1));
                max_ch_low = std::max(max_ch_low, ch_lo);
                if (l_cap >= l_promote_thresh) {
                    const int ch_hi = n_ch - ch_lo;
                    max_ch_high = std::max(max_ch_high, ch_hi);
                }
            } else {
                max_ch_low = std::max(max_ch_low, n_ch);
            }
            total_tasks += n_ch;
        }
    }

    const int n_tasks = total_tasks;
    const size_t n_pot = static_cast<size_t>(n_e) * n_p * nr;
    const size_t wf_elems = static_cast<size_t>(wf_slot_count) * nr;
    const bool need_dbl_pot = (precision == 0) || (promoted_l_count > 0);
    const bool need_flt_pot = (precision != 0);

    /* Optional HL or MPSE energy table built in parallel on host */
    const bool use_hl_tbl =
        !use_mpse && (mt.xc == mt::XcType::HedinLundqvistReal || mt.xc == mt::XcType::HedinLundqvistComplex);
    constexpr int kHlK = mt::HlEnergyTable::kMaxCoeffs;
    std::vector<double> h_hl_meta, h_hl_coeffs;
    std::vector<int> h_hl_n;
    std::vector<mpse::MpseEnergyTable> h_mpse_tbls;
    DevMpseTable* d_mpse_cached = nullptr;
    uint64_t mpse_cache_key = 0;
    if (use_mpse || use_hl_tbl) {
        double rs_min = 1e30, rs_max = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(min : rs_min) reduction(max : rs_max) if(n_p >= 16)
#endif
        for (int ip = 0; ip < n_p; ++ip) {
            const auto& proto = mt.prototypes[ip];
            const int lim = proto_ieval[ip];
            for (int k = 0; k < lim; ++k) {
                const double ri = proto.r[k];
                const double rho_i = std::max(1e-30, proto.rho_rad[k] / (kFourPi * ri * ri));
                const double rs_i = std::max(std::cbrt(3.0 / (kFourPi * rho_i)), 1e-6);
                if (rs_i < rs_min) rs_min = rs_i;
                if (rs_i > rs_max) rs_max = rs_i;
            }
        }
        if (use_mpse && rs_min <= rs_max && rs_max > 0.0) {
            mpse_cache_key = mpse::hash_mpse_key(
                *active_poles, active_mpse_cfg, mt.rs_int, rs_min, rs_max,
                static_cast<int>(opt.mode), mpse_real_only, energies_ry.size(), energies_ry.data());
            d_mpse_cached = ctx.find_mpse_cache(mpse_cache_key, n_e);
            if (!d_mpse_cached) {
                h_mpse_tbls = mpse::build_mpse_energy_tables(
                    *active_poles, active_mpse_cfg, mt.rs_int, energies_ry.data(),
                    static_cast<size_t>(n_e), rs_min, rs_max, static_cast<int>(opt.mode), mpse_real_only);
            }
        } else if (use_hl_tbl && rs_min <= rs_max && rs_max > 0.0) {
            h_hl_meta.assign(static_cast<size_t>(n_e) * 8, 0.0);
            h_hl_coeffs.assign(static_cast<size_t>(n_e) * 2 * kHlK, 0.0);
            h_hl_n.assign(static_cast<size_t>(n_e) * 2, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(n_e > 1)
#endif
            for (int ie = 0; ie < n_e; ++ie) {
                const auto tbl = mt::build_hl_energy_table(energies_ry[ie], rs_min, rs_max);
                double* m = h_hl_meta.data() + ie * 8;
                m[0] = tbl.rs_min;
                m[1] = tbl.rs_max;
                m[2] = tbl.u_min;
                m[3] = tbl.u_max;
                m[4] = tbl.has_cusp ? 1.0 : 0.0;
                m[5] = tbl.u_cusp;
                m[6] = tbl.s_left_max;
                m[7] = tbl.s_right_max;
                h_hl_n[ie * 2] = tbl.n_left;
                h_hl_n[ie * 2 + 1] = tbl.n_right;
                double* cl = h_hl_coeffs.data() + (ie * 2) * kHlK;
                std::memcpy(cl, tbl.c_left, kHlK * sizeof(double));
                std::memcpy(cl + kHlK, tbl.c_right, kHlK * sizeof(double));
            }
        }
    }

    /* 3. Compute exact arena sizes upfront (zero mid-pipeline cudaFree stalls!) */
    ArenaSizer d_sz(256);
    ArenaSizer h_sz(64);
    d_sz.add<int>(n_p);      /* proto_z */
    d_sz.add<int>(n_p);      /* proto_imt */
    d_sz.add<int>(n_p);      /* proto_ieval */
    d_sz.add<double>(n_p);   /* proto_rmt */
    d_sz.add<double>(n_p);   /* proto_h */
    d_sz.add<double>(n_pr);  /* proto_r */
    d_sz.add<double>(n_pr);  /* proto_rho */
    d_sz.add<double>(n_pr);  /* proto_vcoul */
    d_sz.add<double>(n_pr);  /* proto_rs */
    d_sz.add<double>(n_pr);  /* proto_u_rs */
    d_sz.add<double>(n_e);   /* energies */
    d_sz.add<double>(n_e);   /* imfp_vim */
    d_sz.add<double>(n_e);   /* v0_re */
    d_sz.add<double>(n_e);   /* v0_im */
    if (need_dbl_pot) { d_sz.add<double>(n_pot); d_sz.add<double>(n_pot); }
    if (need_flt_pot) { d_sz.add<float>(n_pot);  d_sz.add<float>(n_pot); }

    const size_t hl_mark_d = d_sz.offset;
    if (!h_hl_meta.empty()) {
        d_sz.add<double>(h_hl_meta.size());
        d_sz.add<double>(h_hl_coeffs.size());
        d_sz.add<int>(h_hl_n.size());
    }
    /* Rewind after eval_vopt_kernel so RK4 arrays reuse the HL table VRAM slot! */
    d_sz.rewind(hl_mark_d);
    d_sz.add<int>(n_entries);       /* entry_lcap */
    d_sz.add<int>(n_entries);       /* entry_toff */
    d_sz.add<int>(n_entries);       /* entry_wf_base */
    d_sz.add<int>(task_wf_slot.size());
    d_sz.add<double>(n_tasks);      /* ldre */
    d_sz.add<double>(n_tasks);      /* ldim */
    d_sz.add<double>(n_tasks);      /* pmre */
    d_sz.add<double>(n_tasks);      /* pmim */
    if (wf_slot_count > 0) {
        d_sz.add<double>(wf_elems);
        d_sz.add<double>(wf_elems);
        d_sz.add<double>(wf_elems);
        d_sz.add<double>(wf_elems);
    }

    h_sz.add<int>(n_p); h_sz.add<int>(n_p); h_sz.add<int>(n_p);
    h_sz.add<double>(n_p); h_sz.add<double>(n_p);
    h_sz.add<double>(n_pr); h_sz.add<double>(n_pr); h_sz.add<double>(n_pr);
    h_sz.add<double>(n_e); h_sz.add<double>(n_e); h_sz.add<double>(n_e); h_sz.add<double>(n_e);
    h_sz.add<double>(h_hl_meta.size()); h_sz.add<double>(h_hl_coeffs.size()); h_sz.add<int>(h_hl_n.size());
    h_sz.add<int>(n_entries); h_sz.add<int>(n_entries); h_sz.add<int>(n_entries);
    h_sz.add<int>(task_wf_slot.size());
    h_sz.add<double>(n_tasks); h_sz.add<double>(n_tasks); h_sz.add<double>(n_tasks); h_sz.add<double>(n_tasks);
    if (wf_slot_count > 0) {
        h_sz.add<double>(wf_elems); h_sz.add<double>(wf_elems);
        h_sz.add<double>(wf_elems); h_sz.add<double>(wf_elems);
    }

    if (ctx.d_arena.reserve(d_sz.peak) != cudaSuccess ||
        ctx.h_arena.reserve(h_sz.peak) != cudaSuccess) {
        return 92;
    }

    /* Allocate persistent stage buffers from device arena */
    int* d_proto_z = ctx.d_arena.alloc<int>(n_p);
    int* d_proto_imt = ctx.d_arena.alloc<int>(n_p);
    int* d_proto_ieval = ctx.d_arena.alloc<int>(n_p);
    double* d_proto_rmt = ctx.d_arena.alloc<double>(n_p);
    double* d_proto_h = ctx.d_arena.alloc<double>(n_p);
    double* d_proto_r = ctx.d_arena.alloc<double>(n_pr);
    double* d_proto_rho = ctx.d_arena.alloc<double>(n_pr);
    double* d_proto_vcoul = ctx.d_arena.alloc<double>(n_pr);
    double* d_proto_rs = ctx.d_arena.alloc<double>(n_pr);
    double* d_proto_u_rs = ctx.d_arena.alloc<double>(n_pr);
    double* d_energies = ctx.d_arena.alloc<double>(n_e);
    double* d_imfp_vim = ctx.d_arena.alloc<double>(n_e);
    double* d_v0_re = ctx.d_arena.alloc<double>(n_e);
    double* d_v0_im = ctx.d_arena.alloc<double>(n_e);
    double* d_vre_d = need_dbl_pot ? ctx.d_arena.alloc<double>(n_pot) : nullptr;
    double* d_vim_d = need_dbl_pot ? ctx.d_arena.alloc<double>(n_pot) : nullptr;
    float* d_vre_f = need_flt_pot ? ctx.d_arena.alloc<float>(n_pot) : nullptr;
    float* d_vim_f = need_flt_pot ? ctx.d_arena.alloc<float>(n_pot) : nullptr;

    /* Pinned H2D staging copies */
    auto stage_copy = [&](auto* dst_dev, const auto* src_host, size_t cnt) {
        using Elem = std::remove_pointer_t<decltype(dst_dev)>;
        if (cnt == 0) return;
        Elem* h_buf = ctx.h_arena.alloc<Elem>(cnt);
        std::memcpy(h_buf, src_host, cnt * sizeof(Elem));
        cudaMemcpyAsync(dst_dev, h_buf, cnt * sizeof(Elem), cudaMemcpyHostToDevice, stream);
    };

    stage_copy(d_proto_z, proto_z.data(), n_p);
    stage_copy(d_proto_imt, proto_imt.data(), n_p);
    stage_copy(d_proto_ieval, proto_ieval.data(), n_p);
    stage_copy(d_proto_rmt, proto_rmt.data(), n_p);
    stage_copy(d_proto_h, proto_h.data(), n_p);
    stage_copy(d_proto_r, proto_r.data(), n_pr);
    stage_copy(d_proto_rho, proto_rho.data(), n_pr);
    stage_copy(d_proto_vcoul, proto_vcoul.data(), n_pr);
    stage_copy(d_energies, energies_ry.data(), n_e);
    stage_copy(d_imfp_vim, imfp_vim_ry.data(), n_e);
    stage_copy(d_v0_re, v0_ha_re.data(), n_e);
    stage_copy(d_v0_im, v0_ha_im.data(), n_e);

    /* Stage 2A-0: Precompute prototype-invariant rs and u_rs once */
    {
        const int block = 256;
        const int grid = static_cast<int>((n_pr + block - 1) / block);
        compute_proto_rs_kernel<<<grid, block, 0, stream>>>(
            n_p, nr, d_proto_ieval, d_proto_r, d_proto_rho, d_proto_rs, d_proto_u_rs);
    }

    /* Stage 2A: Batched V_opt kernel */
    const size_t reuse_mark = ctx.d_arena.mark();
    if (d_mpse_cached || !h_mpse_tbls.empty()) {
        DevMpseTable* d_mpse_tbls =
            d_mpse_cached ? d_mpse_cached : ctx.get_or_upload_mpse(mpse_cache_key, h_mpse_tbls, stream);
        if (!d_mpse_tbls) {
            return 92;
        }
        const int block = 256;
        const int pk_total = n_p * nr;
        const dim3 grid(static_cast<unsigned int>((pk_total + block - 1) / block),
                        static_cast<unsigned int>(n_e));
        if (precision == 0) {
            eval_vopt_mpse_kernel<true, false><<<grid, block, 0, stream>>>(
                n_p, nr, gamma, d_imfp_vim, d_mpse_tbls,
                d_proto_ieval, d_proto_rs, d_proto_u_rs, d_proto_vcoul,
                d_vre_d, d_vim_d, nullptr, nullptr);
        } else if (need_dbl_pot) {
            eval_vopt_mpse_kernel<true, true><<<grid, block, 0, stream>>>(
                n_p, nr, gamma, d_imfp_vim, d_mpse_tbls,
                d_proto_ieval, d_proto_rs, d_proto_u_rs, d_proto_vcoul,
                d_vre_d, d_vim_d, d_vre_f, d_vim_f);
        } else {
            eval_vopt_mpse_kernel<false, true><<<grid, block, 0, stream>>>(
                n_p, nr, gamma, d_imfp_vim, d_mpse_tbls,
                d_proto_ieval, d_proto_rs, d_proto_u_rs, d_proto_vcoul,
                nullptr, nullptr, d_vre_f, d_vim_f);
        }
    } else {
        double* d_hl_meta = nullptr;
        double* d_hl_coeffs = nullptr;
        int* d_hl_n = nullptr;
        if (!h_hl_meta.empty()) {
            d_hl_meta = ctx.d_arena.alloc<double>(h_hl_meta.size());
            d_hl_coeffs = ctx.d_arena.alloc<double>(h_hl_coeffs.size());
            d_hl_n = ctx.d_arena.alloc<int>(h_hl_n.size());
            stage_copy(d_hl_meta, h_hl_meta.data(), h_hl_meta.size());
            stage_copy(d_hl_coeffs, h_hl_coeffs.data(), h_hl_coeffs.size());
            stage_copy(d_hl_n, h_hl_n.data(), h_hl_n.size());
        }
        const int block = 256;
        const int grid = static_cast<int>((n_pot + block - 1) / block);
        const int xc_i = static_cast<int>(mt.xc);
        if (precision == 0) {
            eval_vopt_kernel<double, true, false><<<grid, block, 0, stream>>>(
                n_e, n_p, nr, xc_i, mt.alpha_xalpha, gamma,
                d_energies, d_imfp_vim, d_hl_meta, d_hl_coeffs, d_hl_n,
                d_proto_ieval, d_proto_rs, d_proto_u_rs, d_proto_vcoul,
                d_vre_d, d_vim_d, nullptr, nullptr);
        } else if (need_dbl_pot) {
            eval_vopt_kernel<double, true, true><<<grid, block, 0, stream>>>(
                n_e, n_p, nr, xc_i, mt.alpha_xalpha, gamma,
                d_energies, d_imfp_vim, d_hl_meta, d_hl_coeffs, d_hl_n,
                d_proto_ieval, d_proto_rs, d_proto_u_rs, d_proto_vcoul,
                d_vre_d, d_vim_d, d_vre_f, d_vim_f);
        } else {
            eval_vopt_kernel<float, false, true><<<grid, block, 0, stream>>>(
                n_e, n_p, nr, xc_i, static_cast<float>(mt.alpha_xalpha), static_cast<float>(gamma),
                d_energies, d_imfp_vim, d_hl_meta, d_hl_coeffs, d_hl_n,
                d_proto_ieval, d_proto_rs, d_proto_u_rs, d_proto_vcoul,
                nullptr, nullptr, d_vre_f, d_vim_f);
        }
    }
    /* Instant zero-stall arena rewind (replaces cudaFree(d_hl_meta)!) */
    ctx.d_arena.rewind(reuse_mark);

    /* Stage 2B: Cooperative CTA Tiled Shared-Memory Continuum RK4 */
    int* d_entry_lcap = ctx.d_arena.alloc<int>(n_entries);
    int* d_entry_toff = ctx.d_arena.alloc<int>(n_entries);
    int* d_entry_wf_base = ctx.d_arena.alloc<int>(n_entries);
    int* d_twf = ctx.d_arena.alloc<int>(task_wf_slot.size());
    double* d_ldre = ctx.d_arena.alloc<double>(n_tasks);
    double* d_ldim = ctx.d_arena.alloc<double>(n_tasks);
    double* d_pmre = ctx.d_arena.alloc<double>(n_tasks);
    double* d_pmim = ctx.d_arena.alloc<double>(n_tasks);
    double* d_wf_pre = nullptr;
    double* d_wf_pim = nullptr;
    double* d_wf_qre = nullptr;
    double* d_wf_qim = nullptr;
    if (wf_slot_count > 0) {
        d_wf_pre = ctx.d_arena.alloc<double>(wf_elems);
        d_wf_pim = ctx.d_arena.alloc<double>(wf_elems);
        d_wf_qre = ctx.d_arena.alloc<double>(wf_elems);
        d_wf_qim = ctx.d_arena.alloc<double>(wf_elems);
        cudaMemsetAsync(d_wf_pre, 0, wf_elems * sizeof(double), stream);
        cudaMemsetAsync(d_wf_pim, 0, wf_elems * sizeof(double), stream);
        cudaMemsetAsync(d_wf_qre, 0, wf_elems * sizeof(double), stream);
        cudaMemsetAsync(d_wf_qim, 0, wf_elems * sizeof(double), stream);
    }

    stage_copy(d_entry_lcap, entry_lcap.data(), n_entries);
    stage_copy(d_entry_toff, entry_toff.data(), n_entries);
    stage_copy(d_entry_wf_base, entry_wf_base.data(), n_entries);
    stage_copy(d_twf, task_wf_slot.data(), task_wf_slot.size());

    auto choose_block = [](int max_ch) -> int {
        if (max_ch <= 32) return 32;
        if (max_ch <= 64) return 64;
        if (max_ch <= 128) return 128;
        return 256;
    };

    if (precision == 0 /* FP64 */) {
        launch_rk4_coop<double, double>(
            rel_mode_i, n_entries, choose_block(max_ch_low), stream,
            n_e, n_p, nr, 0, 64,
            d_entry_lcap, d_entry_toff, d_entry_wf_base, d_twf,
            d_proto_z, d_proto_imt, d_proto_ieval, d_proto_rmt, d_proto_h, d_proto_r,
            d_energies, d_v0_re, d_v0_im, mt.ef_tr_ry, d_vre_d, d_vim_d,
            d_ldre, d_ldim, d_pmre, d_pmim, d_wf_pre, d_wf_pim, d_wf_qre, d_wf_qim);
    } else if (precision == 1 /* FP32 */) {
        launch_rk4_coop<float, float>(
            rel_mode_i, n_entries, choose_block(max_ch_low), stream,
            n_e, n_p, nr, 0, 64,
            d_entry_lcap, d_entry_toff, d_entry_wf_base, d_twf,
            d_proto_z, d_proto_imt, d_proto_ieval, d_proto_rmt, d_proto_h, d_proto_r,
            d_energies, d_v0_re, d_v0_im, mt.ef_tr_ry, d_vre_f, d_vim_f,
            d_ldre, d_ldim, d_pmre, d_pmim, d_wf_pre, d_wf_pim, d_wf_qre, d_wf_qim);
    } else {
        /* Mixed (TF32) / Tensor-FP16: split FP32 (l < cutoff) and promoted FP64 (l >= cutoff)
         * into two divergence-free kernel launches! */
        if (l_promote_thresh > 0 && max_ch_low > 0) {
            launch_rk4_coop<float, float>(
                rel_mode_i, n_entries, choose_block(max_ch_low), stream,
                n_e, n_p, nr, 0, l_promote_thresh - 1,
                d_entry_lcap, d_entry_toff, d_entry_wf_base, d_twf,
                d_proto_z, d_proto_imt, d_proto_ieval, d_proto_rmt, d_proto_h, d_proto_r,
                d_energies, d_v0_re, d_v0_im, mt.ef_tr_ry, d_vre_f, d_vim_f,
                d_ldre, d_ldim, d_pmre, d_pmim, d_wf_pre, d_wf_pim, d_wf_qre, d_wf_qim);
        }
        if (promoted_l_count > 0) {
            launch_rk4_coop<double, double>(
                rel_mode_i, n_entries, choose_block(max_ch_high), stream,
                n_e, n_p, nr, l_promote_thresh, 64,
                d_entry_lcap, d_entry_toff, d_entry_wf_base, d_twf,
                d_proto_z, d_proto_imt, d_proto_ieval, d_proto_rmt, d_proto_h, d_proto_r,
                d_energies, d_v0_re, d_v0_im, mt.ef_tr_ry, d_vre_d, d_vim_d,
                d_ldre, d_ldim, d_pmre, d_pmim, d_wf_pre, d_wf_pim, d_wf_qre, d_wf_qim);
        }
    }

    /* Pinned async D2H readback */
    double* h_ldre = ctx.h_arena.alloc<double>(n_tasks);
    double* h_ldim = ctx.h_arena.alloc<double>(n_tasks);
    double* h_pmre = ctx.h_arena.alloc<double>(n_tasks);
    double* h_pmim = ctx.h_arena.alloc<double>(n_tasks);
    cudaMemcpyAsync(h_ldre, d_ldre, n_tasks * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_ldim, d_ldim, n_tasks * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_pmre, d_pmre, n_tasks * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_pmim, d_pmim, n_tasks * sizeof(double), cudaMemcpyDeviceToHost, stream);

    double* h_wf_pre = nullptr;
    double* h_wf_pim = nullptr;
    double* h_wf_qre = nullptr;
    double* h_wf_qim = nullptr;
    if (wf_slot_count > 0) {
        h_wf_pre = ctx.h_arena.alloc<double>(wf_elems);
        h_wf_pim = ctx.h_arena.alloc<double>(wf_elems);
        h_wf_qre = ctx.h_arena.alloc<double>(wf_elems);
        h_wf_qim = ctx.h_arena.alloc<double>(wf_elems);
        cudaMemcpyAsync(h_wf_pre, d_wf_pre, wf_elems * sizeof(double), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_wf_pim, d_wf_pim, wf_elems * sizeof(double), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_wf_qre, d_wf_qre, wf_elems * sizeof(double), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_wf_qim, d_wf_qim, wf_elems * sizeof(double), cudaMemcpyDeviceToHost, stream);
    }

    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    const cudaError_t last_err = cudaGetLastError();
    if (sync_err != cudaSuccess || last_err != cudaSuccess) {
        return 93;
    }

    /* 3. OpenMP-parallel Host FP64 Bessel matching & wavefunction normalization (stack arrays!) */
    const cd i_unit(0.0, 1.0);
    const bool is_real_pot = opt.real_phases_only || ((!has_imfp_override) && (opt.gamma_ry <= 0.0) && (
        mt.xc == mt::XcType::XAlphaReal ||
        mt.xc == mt::XcType::DiracHaraReal ||
        mt.xc == mt::XcType::HedinLundqvistReal));
    double max_u = 0.0;
    int global_l = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : max_u, global_l) if(n_entries >= 4)
#endif
    for (int eidx = 0; eidx < n_entries; ++eidx) {
        const int ie = eidx / n_p;
        const int ip = eidx % n_p;
        const cd k_eff = k_eff_vec[ie];
        const cd v0_ry = v0_ry_vec[ie];
        const int l_cap = entry_lcap[eidx];
        const double r_mt = proto_rmt[ip];
        const int i_mt = proto_imt[ip];
        const cd z_mt = k_eff * r_mt;

        double jr[65], ji[65], yr[65], yi[65];
        double djr[65], dji[65], dyr[65], dyi[65];
        detail::complex_bessel_jy_impl(
            z_mt.real(), z_mt.imag(), l_cap,
            jr, ji, yr, yi, djr, dji, dyr, dyi);

        cont::PrototypeEnergyScattering ent{};
        ent.proto_idx = ip;
        ent.energy_idx = ie;
        ent.e_kin_ry = energies_ry[ie];
        ent.k_eff = k_eff;
        ent.v0_ry = v0_ry;
        ent.channels.reserve(static_cast<size_t>(l_cap + 1));

        int t_cursor = entry_toff[eidx];
        int wf_cursor = entry_wf_base[eidx];
        int consecutive_small = 0;

        for (int l = 0; l <= l_cap; ++l) {
            const cd j_l(jr[l], ji[l]);
            const cd y_l(yr[l], yi[l]);
            const cd dj_l(djr[l], dji[l]);
            const cd dy_l(dyr[l], dyi[l]);
            const cd h_plus = j_l + i_unit * y_l;

            cont::EnergyChannelResult ch{};
            ch.l = l;

            const int idx0 = t_cursor++;
            const int wfs0 = task_wf_slot[wf_cursor++];
            const cd log_d0(h_ldre[idx0], h_ldim[idx0]);
            const cd p_mt0(h_pmre[idx0], h_pmim[idx0]);
            const cd tan_d0 = matching_tan_delta_host(k_eff, log_d0, j_l, y_l, dj_l, dy_l);
            ch.t = tan_delta_to_t_host(tan_d0, &ch.delta);
            if (opt.real_phases_only) {
                const double dre = ch.delta.real();
                ch.delta = cd(dre, 0.0);
                ch.t = cd(std::cos(dre), std::sin(dre)) * std::sin(dre);
            }

            if (wfs0 >= 0) {
                const size_t base = static_cast<size_t>(wfs0) * nr;
                const cd ext_mt = r_mt * (j_l + i_unit * ch.t * h_plus);
                const cd norm = (std::abs(p_mt0) > 1e-300) ? (ext_mt / p_mt0) : cd(1.0, 0.0);
                ch.p_plus.assign(nr, cd(0.0, 0.0));
                ch.q_plus.assign(nr, cd(0.0, 0.0));
                for (int k = 0; k <= i_mt; ++k) {
                    ch.p_plus[k] = cd(h_wf_pre[base + k], h_wf_pim[base + k]) * norm;
                    ch.q_plus[k] = cd(h_wf_qre[base + k], h_wf_qim[base + k]) * norm;
                }
            }

            if (opt.mode == cont::RelativisticMode::SO && l >= 1) {
                const int idx1 = t_cursor++;
                const int wfs1 = task_wf_slot[wf_cursor++];
                const cd log_d1(h_ldre[idx1], h_ldim[idx1]);
                const cd p_mt1(h_pmre[idx1], h_pmim[idx1]);
                const cd tan_d1 = matching_tan_delta_host(k_eff, log_d1, j_l, y_l, dj_l, dy_l);
                ch.t_minus = tan_delta_to_t_host(tan_d1, &ch.delta_minus);
                if (opt.real_phases_only) {
                    const double dre = ch.delta_minus.real();
                    ch.delta_minus = cd(dre, 0.0);
                    ch.t_minus = cd(std::cos(dre), std::sin(dre)) * std::sin(dre);
                }
                if (wfs1 >= 0) {
                    const size_t base = static_cast<size_t>(wfs1) * nr;
                    const cd ext_mt = r_mt * (j_l + i_unit * ch.t_minus * h_plus);
                    const cd norm = (std::abs(p_mt1) > 1e-300) ? (ext_mt / p_mt1) : cd(1.0, 0.0);
                    ch.p_minus.assign(nr, cd(0.0, 0.0));
                    ch.q_minus.assign(nr, cd(0.0, 0.0));
                    for (int k = 0; k <= i_mt; ++k) {
                        ch.p_minus[k] = cd(h_wf_pre[base + k], h_wf_pim[base + k]) * norm;
                        ch.q_minus[k] = cd(h_wf_qre[base + k], h_wf_qim[base + k]) * norm;
                    }
                }
            } else if (opt.mode == cont::RelativisticMode::SO && l == 0) {
                ch.t_minus = cd(0.0, 0.0);
                ch.delta_minus = cd(0.0, 0.0);
            } else {
                ch.t_minus = ch.t;
                ch.delta_minus = ch.delta;
                if (!ch.p_plus.empty()) {
                    ch.p_minus = ch.p_plus;
                    ch.q_minus = ch.q_plus;
                }
            }

            const double mag2 = std::norm(ch.t);
            max_u = std::max(max_u, is_real_pot ? std::abs(ch.t.imag() - mag2) : std::max(0.0, mag2 - ch.t.imag()));
            if (opt.mode == cont::RelativisticMode::SO && l >= 1) {
                const double mag2m = std::norm(ch.t_minus);
                max_u = std::max(max_u, is_real_pot ? std::abs(ch.t_minus.imag() - mag2m) : std::max(0.0, mag2m - ch.t_minus.imag()));
            }

            const double mag_t = std::max(std::abs(ch.t), std::abs(ch.t_minus));
            ent.channels.push_back(std::move(ch));

            if (opt.lmax_mode == cont::LmaxMode::TrueKe && l_max_ke_override < 0) {
                if (static_cast<double>(l) > std::max(1.0, k_eff.real()) * r_mt + 1.0 &&
                    mag_t < opt.tl_threshold) {
                    ++consecutive_small;
                    if (consecutive_small >= 2) break;
                } else {
                    consecutive_small = 0;
                }
            }
        }

        ent.lmax_used = static_cast<int>(ent.channels.size()) - 1;
        global_l = std::max(global_l, ent.lmax_used);
        out_sol.table[static_cast<size_t>(eidx)] = std::move(ent);
    }

    out_sol.max_l_global = global_l;

    cudaEventRecord(ctx.ev_stop, stream);
    const cudaError_t ev_sync_err = cudaEventSynchronize(ctx.ev_stop);
    const cudaError_t ev_last_err = cudaGetLastError();
    if (ev_sync_err != cudaSuccess || ev_last_err != cudaSuccess) {
        return 93;
    }
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ctx.ev_start, ctx.ev_stop);

    if (tel) {
        tel->backend_used = 1;
        tel->precision_used = precision;
        tel->promoted_l_count = promoted_l_count;
        tel->cont_gpu_ms = static_cast<double>(elapsed_ms);
        tel->peak_vram_mb = std::max(tel->peak_vram_mb, ctx.d_arena.peak_mb());
        tel->max_unitarity_err = max_u;
    }
    return 0;
}

struct TMatrixDeviceCache {
    void* d_slab = nullptr;
    taris_tmat_device_view_t view{};
};

void free_tmatrix_device_cache(TMatrixDeviceCache*& cache) {
    if (!cache) return;
    if (cache->d_slab) {
        cudaFree(cache->d_slab);
        cache->d_slab = nullptr;
    }
    delete cache;
    cache = nullptr;
}

int get_tmatrix_device_ptrs(
    const cont::TMatrixSolution& sol,
    TMatrixDeviceCache*& cache,
    taris_tmat_device_view_t* out_view) {
    if (!out_view) return 1;
    *out_view = taris_tmat_device_view_t{};
    if (!is_available()) return 90;

    if (cache && cache->d_slab) {
        *out_view = cache->view;
        return 0;
    }

    const int n_e = sol.n_energies;
    const int n_p = sol.n_prototypes;
    const int n_atoms = static_cast<int>(sol.atom_to_proto.size());
    const int stride = std::max(1, sol.max_l_global + 1);
    if (n_e <= 0 || n_p <= 0) return 1;

    const size_t n_entries = static_cast<size_t>(n_e) * static_cast<size_t>(n_p);
    const size_t n_ch = n_entries * static_cast<size_t>(stride);

    auto align256 = [](size_t x) -> size_t {
        return (x + 255u) & ~size_t(255u);
    };

    const size_t bytes_k = static_cast<size_t>(n_e) * 2u * sizeof(double);
    const size_t bytes_ch = n_ch * 2u * sizeof(double);
    const size_t bytes_lmax = n_entries * sizeof(int);
    const size_t bytes_a2p = static_cast<size_t>(n_atoms) * sizeof(int);

    const size_t off_k = 0;
    const size_t off_tp = align256(off_k + bytes_k);
    const size_t off_tm = align256(off_tp + bytes_ch);
    const size_t off_dp = align256(off_tm + bytes_ch);
    const size_t off_dm = align256(off_dp + bytes_ch);
    const size_t off_lmax = align256(off_dm + bytes_ch);
    const size_t off_a2p = align256(off_lmax + bytes_lmax);
    const size_t total_bytes = align256(off_a2p + bytes_a2p);

    std::vector<double> h_k(static_cast<size_t>(n_e) * 2u, 0.0);
    for (int ie = 0; ie < n_e; ++ie) {
        const auto& k = sol.k_eff_per_energy[static_cast<size_t>(ie)];
        h_k[static_cast<size_t>(ie) * 2u] = k.real();
        h_k[static_cast<size_t>(ie) * 2u + 1u] = k.imag();
    }

    std::vector<double> h_tp(n_ch * 2u, 0.0);
    std::vector<double> h_tm(n_ch * 2u, 0.0);
    std::vector<double> h_dp(n_ch * 2u, 0.0);
    std::vector<double> h_dm(n_ch * 2u, 0.0);
    std::vector<int> h_lmax(n_entries, 0);

    for (size_t idx = 0; idx < n_entries; ++idx) {
        const auto& ent = sol.table[idx];
        h_lmax[idx] = ent.lmax_used;
        const size_t base = idx * static_cast<size_t>(stride);
        const size_t copy_n = std::min(ent.channels.size(), static_cast<size_t>(stride));
        for (size_t l = 0; l < copy_n; ++l) {
            const auto& ch = ent.channels[l];
            const size_t pos = (base + l) * 2u;
            h_tp[pos] = ch.t.real();
            h_tp[pos + 1u] = ch.t.imag();
            h_tm[pos] = ch.t_minus.real();
            h_tm[pos + 1u] = ch.t_minus.imag();
            h_dp[pos] = ch.delta.real();
            h_dp[pos + 1u] = ch.delta.imag();
            h_dm[pos] = ch.delta_minus.real();
            h_dm[pos + 1u] = ch.delta_minus.imag();
        }
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 90;

    void* d_slab = nullptr;
    if (cudaMalloc(&d_slab, total_bytes) != cudaSuccess || !d_slab) return 91;

    char* base = static_cast<char*>(d_slab);
    bool ok = true;
    ok = ok && (cudaMemcpy(base + off_k, h_k.data(), bytes_k, cudaMemcpyHostToDevice) == cudaSuccess);
    ok = ok && (cudaMemcpy(base + off_tp, h_tp.data(), bytes_ch, cudaMemcpyHostToDevice) == cudaSuccess);
    ok = ok && (cudaMemcpy(base + off_tm, h_tm.data(), bytes_ch, cudaMemcpyHostToDevice) == cudaSuccess);
    ok = ok && (cudaMemcpy(base + off_dp, h_dp.data(), bytes_ch, cudaMemcpyHostToDevice) == cudaSuccess);
    ok = ok && (cudaMemcpy(base + off_dm, h_dm.data(), bytes_ch, cudaMemcpyHostToDevice) == cudaSuccess);
    ok = ok && (cudaMemcpy(base + off_lmax, h_lmax.data(), bytes_lmax, cudaMemcpyHostToDevice) == cudaSuccess);
    if (n_atoms > 0) {
        ok = ok && (cudaMemcpy(base + off_a2p, sol.atom_to_proto.data(), bytes_a2p, cudaMemcpyHostToDevice) == cudaSuccess);
    }
    if (!ok) {
        cudaFree(d_slab);
        return 91;
    }

    auto* next_cache = new (std::nothrow) TMatrixDeviceCache{};
    if (!next_cache) {
        cudaFree(d_slab);
        return 91;
    }
    next_cache->d_slab = d_slab;
    next_cache->view.n_energies = n_e;
    next_cache->view.n_prototypes = n_p;
    next_cache->view.n_atoms = n_atoms;
    next_cache->view.stride = stride;
    next_cache->view.device_id = dev;
    next_cache->view.d_k_eff = reinterpret_cast<const double*>(base + off_k);
    next_cache->view.d_t_plus = reinterpret_cast<const double*>(base + off_tp);
    next_cache->view.d_t_minus = reinterpret_cast<const double*>(base + off_tm);
    next_cache->view.d_delta_plus = reinterpret_cast<const double*>(base + off_dp);
    next_cache->view.d_delta_minus = reinterpret_cast<const double*>(base + off_dm);
    next_cache->view.d_lmax_used = reinterpret_cast<const int*>(base + off_lmax);
    next_cache->view.d_atom_to_proto = (n_atoms > 0) ? reinterpret_cast<const int*>(base + off_a2p) : nullptr;

    cache = next_cache;
    *out_view = cache->view;
    return 0;
}

}  // namespace taris::gpu
