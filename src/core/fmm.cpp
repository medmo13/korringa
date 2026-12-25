/**
 * @file fmm.cpp
 * @brief O(N) Damped-Helmholtz Octree Fast Multipole Method (FMM) for large-scale
 *        PED/HAXPES multiple scattering with complex damped wavevector k_tilde = k_r + i * k_i.
 *
 * Mathematical Formulation (Greengard & Huang 2002; Cheng et al. 2006; Rokhlin 1990):
 *   Partition pairs (a, b) disjointly via adaptive dual-tree traversal into:
 *     1) Near-field U-list pairs (leaf colleagues & close neighbors): evaluated via
 *        exact deduplicated RTR / Crystal Bond-Shell GEMM (near_plan).
 *     2) Far-field well-separated V-list box pairs (r_A + r_B) / d_{AB} <= mac_theta:
 *        Factorized exact Helmholtz addition theorem:
 *          G^0(R_a - R_b) = J^0(R_a - R_A) * G^0(R_A - R_B) * J^0(R_B - R_b)
 *        across arbitrary hierarchical levels (P2M -> M2M -> M2L -> L2L -> L2P),
 *        with automatic exponential IMFP box-pair culling exp(-k_i * d_min) < imfp_prune_tau.
 *   Exact Algebraic Transpose (Pendry 1976; Barton & Shirley 1985):
 *     (G^0_fmm)^T reverses near_plan and executes the exact rectangular transpose chain
 *     L2P^T -> L2L^T -> M2L^T -> M2M^T -> P2M^T without conjugation, preserving
 *     <u, G^0 v> == <(G^0)^T u, v> to machine precision.
 *
 * References:
 *   - L. Greengard and J. Huang, J. Comput. Phys. 180, 642 (2002)
 *   - H. Cheng, W. Y. Crutchfield, Z. Gimbutas, L. F. Greengard, J. F. Ethridge,
 *     J. Huang, V. Rokhlin, N. Yarvin, and J. Zhao, J. Comput. Phys. 216, 300 (2006)
 *   - V. Rokhlin, J. Comput. Phys. 86, 414 (1990)
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976); J. J. Barton and D. A. Shirley, PRB 32, 1892 (1985)
 */

#include "korringa/fmm.hpp"
#include "korringa/threading_blas.hpp"
#include "korringa/cuda_backend.hpp"
#include "korringa/potential.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <list>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <xmmintrin.h>
#endif


namespace korringa {

namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

constexpr int fmm_axial_ml_offset(int l_max, int m) noexcept {
    if (m == 0) return 0;
    int k = (m > 0) ? m : -m;
    int base = (2 * k - 1) * (l_max + 1) - k * (k - 1);
    return (m > 0) ? base : (base + (l_max - k + 1));
}

// ============================================================================
// Sparse Gaunt Cache for Both G_ax(r) (Hankel) and J_ax(r) (Regular Bessel)
// ============================================================================
struct FmmGauntEntry {
    int l = 0;
    int lp = 0;
    int offset_l_lp = 0;
    int offset_lp_l = 0;
    int lpp_begin = 0;
    int lpp_count = 0;
};

struct FmmGauntCache {
    int l_max = -1;
    std::vector<FmmGauntEntry> entries;
    std::vector<int> lpp_idx;
    std::vector<int> pow_i_phase;
    std::vector<double> weights;
};

const FmmGauntCache& get_fmm_gaunt_cache(int l_max) {
    static std::mutex s_mtx;
    static std::unordered_map<int, FmmGauntCache> s_caches;
    std::lock_guard<std::mutex> lock(s_mtx);
    auto it = s_caches.find(l_max);
    if (it != s_caches.end()) return it->second;

    FmmGauntCache cache;
    cache.l_max = l_max;
    for (int m = 0; m <= l_max; ++m) {
        int m_off = gax_m_offset(l_max, m);
        int dim_m = l_max - m + 1;
        for (int l = m; l <= l_max; ++l) {
            for (int lp = m; lp <= l; ++lp) {
                FmmGauntEntry ent;
                ent.l = l;
                ent.lp = lp;
                ent.offset_l_lp = m_off + (l - m) * dim_m + (lp - m);
                ent.offset_lp_l = m_off + (lp - m) * dim_m + (l - m);
                ent.lpp_begin = static_cast<int>(cache.weights.size());

                double pref = std::sqrt(static_cast<double>(2 * l + 1) * static_cast<double>(2 * lp + 1));
                double m_sign = (m & 1) ? -1.0 : 1.0;
                for (int lpp = l - lp; lpp <= l + lp; lpp += 2) {
                    double g0 = math::wigner_3j_000(lp, l, lpp);
                    if (g0 == 0.0) continue;
                    double gm = (m == 0) ? g0 : math::wigner_3j(lp, l, lpp, -m, m, 0);
                    if (gm == 0.0) continue;
                    double w = m_sign * static_cast<double>(2 * lpp + 1) * pref * g0 * gm;
                    int ph = (l - lp + lpp + 4 * l_max) & 3;
                    cache.lpp_idx.push_back(lpp);
                    cache.pow_i_phase.push_back(ph);
                    cache.weights.push_back(w);
                }
                ent.lpp_count = static_cast<int>(cache.weights.size()) - ent.lpp_begin;
                cache.entries.push_back(ent);
            }
        }
    }
    auto ins = s_caches.emplace(l_max, std::move(cache));
    return ins.first->second;
}

void compute_axial_tables(int l_max,
                          c64 k_tilde,
                          const std::vector<double>& unique_r,
                          bool regular_bessel,
                          std::vector<c64>& ax_f64,
                          std::vector<c32>* ax_f32 = nullptr) {
    int n_r = static_cast<int>(unique_r.size());
    int gax_stride = gax_size_per_r(l_max);
    ax_f64.assign(static_cast<size_t>(n_r) * gax_stride, c64(0.0, 0.0));
    if (ax_f32) ax_f32->assign(static_cast<size_t>(n_r) * gax_stride, c32(0.0f, 0.0f));
    if (n_r == 0) return;

    const FmmGauntCache& cache = get_fmm_gaunt_cache(l_max);
    int n_ent = static_cast<int>(cache.entries.size());

    parallel_for(0, n_r, [&](int ir) {
        c64* out64 = ax_f64.data() + static_cast<size_t>(ir) * gax_stride;
        c32* out32 = ax_f32 ? (ax_f32->data() + static_cast<size_t>(ir) * gax_stride) : nullptr;
        double r = unique_r[ir];
        if (regular_bessel && r < 1e-12) {
            // Limit J^0(0) == I
            for (int m = 0; m <= l_max; ++m) {
                int m_off = gax_m_offset(l_max, m);
                int dim_m = l_max - m + 1;
                for (int l = m; l <= l_max; ++l) {
                    int idx = m_off + (l - m) * dim_m + (l - m);
                    out64[idx] = c64(1.0, 0.0);
                    if (out32) out32[idx] = c32(1.0f, 0.0f);
                }
            }
            return;
        }

        std::vector<c64> f_buf(2 * l_max + 1);
        c64 z = k_tilde * r;
        if (regular_bessel) {
            math::sph_bessel_jy_array(2 * l_max, z, f_buf.data(), nullptr);
        } else {
            math::sph_hankel1_array(2 * l_max, z, f_buf.data());
        }

        for (int ie = 0; ie < n_ent; ++ie) {
            const auto& ent = cache.entries[ie];
            c64 sum(0.0, 0.0);
            int end = ent.lpp_begin + ent.lpp_count;
            for (int k = ent.lpp_begin; k < end; ++k) {
                sum += math::pow_i(cache.pow_i_phase[k]) * (f_buf[cache.lpp_idx[k]] * cache.weights[k]);
            }
            out64[ent.offset_l_lp] = sum;
            if (out32) out32[ent.offset_l_lp] = c32(static_cast<float>(sum.real()), static_cast<float>(sum.imag()));
            if (ent.l != ent.lp) {
                c64 sym = (((ent.l - ent.lp) & 1) != 0) ? -sum : sum;
                out64[ent.offset_lp_l] = sym;
                if (out32) out32[ent.offset_lp_l] = c32(static_cast<float>(sym.real()), static_cast<float>(sym.imag()));
            }
        }
    }, 2);
}

void deduplicate_fmm_values(const std::vector<double>& vals,
                            bool enable,
                            double tol,
                            std::vector<int>& idx_out,
                            std::vector<double>& unique_out) {
    int n = static_cast<int>(vals.size());
    idx_out.resize(n);
    if (n == 0) {
        unique_out.clear();
        return;
    }
    if (!enable) {
        unique_out = vals;
        for (int i = 0; i < n; ++i) idx_out[i] = i;
        return;
    }
    std::vector<std::pair<double, int>> sorted(n);
    for (int i = 0; i < n; ++i) sorted[i] = {vals[i], i};
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    unique_out.clear();
    double rep = sorted[0].first;
    int cur = 0;
    unique_out.push_back(rep);
    idx_out[sorted[0].second] = cur;
    for (int i = 1; i < n; ++i) {
        if (sorted[i].first - rep > tol) {
            rep = sorted[i].first;
            cur = static_cast<int>(unique_out.size());
            unique_out.push_back(rep);
        }
        idx_out[sorted[i].second] = cur;
    }
}

void compute_fmm_d_tables(int l_max,
                          const std::vector<double>& unique_ct,
                          std::vector<double>& d64,
                          std::vector<float>* d32 = nullptr) {
    int n_t = static_cast<int>(unique_ct.size());
    int d_stride = math::wigner_d_total_size(l_max);
    d64.resize(static_cast<size_t>(n_t) * d_stride);
    if (d32) d32->resize(static_cast<size_t>(n_t) * d_stride);

    parallel_for(0, n_t, [&](int it) {
        double ct = std::clamp(unique_ct[it], -1.0, 1.0);
        double beta = std::acos(ct);
        double* dst64 = d64.data() + static_cast<size_t>(it) * d_stride;
        math::wigner_d_all(l_max, beta, dst64);
        if (d32) {
            float* dst32 = d32->data() + static_cast<size_t>(it) * d_stride;
            for (int k = 0; k < d_stride; ++k) dst32[k] = static_cast<float>(dst64[k]);
        }
    }, 2);
}

// ============================================================================
// Rectangular Exact RTR Transform Block (used for P2M, M2M, M2L, L2L, L2P & Transpose)
// ============================================================================
template <typename TScalar, typename TComplex>
void apply_rect_rtr_block(int table_lmax,
                          int out_lmax,
                          int in_lmax,
                          int q,
                          bool transpose,
                          bool conjugate,
                          const TScalar* d_tab,
                          const TComplex* ax_tab,
                          double phi_val,
                          const TComplex* X_in,
                          TComplex* Y_out) {
    int mu_lim = std::min(out_lmax, in_lmax);
    int l_rot = std::max(out_lmax, in_lmax);
    int n_ch_in = n_channels(in_lmax);

    TScalar s_in = (transpose != conjugate) ? TScalar(-1) : TScalar(1);
    TScalar s_out = -s_in;

    constexpr int MAX_STACK_M = 128;
    TComplex exp_in_stack[MAX_STACK_M], exp_out_stack[MAX_STACK_M];
    std::vector<TComplex> exp_in_heap, exp_out_heap;
    TComplex* exp_in = exp_in_stack;
    TComplex* exp_out = exp_out_stack;
    if (2 * l_rot + 1 > MAX_STACK_M) {
        exp_in_heap.resize(static_cast<size_t>(2 * l_rot + 1));
        exp_out_heap.resize(static_cast<size_t>(2 * l_rot + 1));
        exp_in = exp_in_heap.data();
        exp_out = exp_out_heap.data();
    }
    exp_in[l_rot] = TComplex(TScalar(1), TScalar(0));
    exp_out[l_rot] = TComplex(TScalar(1), TScalar(0));
    if (l_rot > 0) {
        TScalar c1 = static_cast<TScalar>(std::cos(phi_val));
        TScalar s1 = static_cast<TScalar>(std::sin(phi_val));
        TScalar cm = TScalar(1), sm = TScalar(0);
        for (int m = 1; m <= l_rot; ++m) {
            TScalar cn = cm * c1 - sm * s1;
            TScalar sn = sm * c1 + cm * s1;
            cm = cn;
            sm = sn;
            exp_in[l_rot + m] = TComplex(cm, s_in * sm);
            exp_in[l_rot - m] = TComplex(cm, -s_in * sm);
            exp_out[l_rot + m] = TComplex(cm, s_out * sm);
            exp_out[l_rot - m] = TComplex(cm, -s_out * sm);
        }
    }

    thread_local std::vector<TComplex> x_rot;
    thread_local std::vector<TComplex> v_buf;
    thread_local std::vector<TComplex> w_buf;
    x_rot.resize(static_cast<size_t>(n_ch_in) * q);
    v_buf.assign(static_cast<size_t>(n_ch_in) * q, TComplex(0, 0));
    w_buf.assign(static_cast<size_t>(n_channels(out_lmax)) * q, TComplex(0, 0));

    for (int l = 0; l <= in_lmax; ++l) {
        int L0 = l * l;
        for (int m = -l; m <= l; ++m) {
            TComplex ep = exp_in[m + l_rot];
            const TComplex* sr = X_in + static_cast<size_t>(L0 + (m + l)) * q;
            TComplex* dr = x_rot.data() + static_cast<size_t>(L0 + (m + l)) * q;
            for (int c = 0; c < q; ++c) dr[c] = sr[c] * ep;
        }
    }

    for (int l = 0; l <= in_lmax; ++l) {
        const TScalar* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L0 = l * l;
        int m_l = std::min(l, mu_lim);
        for (int mu = -m_l; mu <= m_l; ++mu) {
            int am = std::abs(mu);
            int v_idx = fmm_axial_ml_offset(in_lmax, mu) + (l - am);
            TComplex* vr = v_buf.data() + static_cast<size_t>(v_idx) * q;
            int mu_col = mu + l;
            for (int m_off = 0; m_off < dim; ++m_off) {
                TScalar dv = d_blk[m_off * dim + mu_col];
                const TComplex* xr = x_rot.data() + static_cast<size_t>(L0 + m_off) * q;
                for (int c = 0; c < q; ++c) vr[c] += xr[c] * dv;
            }
        }
    }

    for (int mu = -mu_lim; mu <= mu_lim; ++mu) {
        int am = std::abs(mu);
        const TComplex* ax_blk = ax_tab + gax_m_offset(table_lmax, am);
        int g_dim = table_lmax - am + 1;
        int v_base = fmm_axial_ml_offset(in_lmax, mu);
        for (int l_dst = am; l_dst <= out_lmax; ++l_dst) {
            TComplex* wr = w_buf.data() + static_cast<size_t>(l_dst * (l_dst + 1) + mu) * q;
            for (int l_src = am; l_src <= in_lmax; ++l_src) {
                TComplex aval = transpose
                                    ? ax_blk[(l_src - am) * g_dim + (l_dst - am)]
                                    : ax_blk[(l_dst - am) * g_dim + (l_src - am)];
                if (conjugate) aval = std::conj(aval);
                const TComplex* vr = v_buf.data() + static_cast<size_t>(v_base + (l_src - am)) * q;
                for (int c = 0; c < q; ++c) wr[c] += aval * vr[c];
            }
        }
    }

    for (int l = 0; l <= out_lmax; ++l) {
        const TScalar* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L0 = l * l;
        int m_l = std::min(l, mu_lim);
        for (int m = -l; m <= l; ++m) {
            TComplex ep = exp_out[m + l_rot];
            const TScalar* d_row = d_blk + (m + l) * dim;
            TComplex* yr = Y_out + static_cast<size_t>(L0 + (m + l)) * q;
            for (int mu = -m_l; mu <= m_l; ++mu) {
                TComplex sc = ep * d_row[mu + l];
                const TComplex* wr = w_buf.data() + static_cast<size_t>(L0 + (mu + l)) * q;
                for (int c = 0; c < q; ++c) yr[c] += sc * wr[c];
            }
        }
    }
}

// ============================================================================
// High-Frequency Rokhlin Plane-Wave Utilities (Cheng et al. 2006; Rokhlin 1990)
// ============================================================================

// ============================================================================
// Scoped Worker Scratch Pool & Register-Blocked AVX2 Matrix Kernels (Zero OpenBLAS/TLS Leak)
// ============================================================================
// RAII MXCSR FTZ/DAZ guard for FP32 PW workers: prevents 100-cycle subnormal traps
// near polar Gauss-Legendre nodes (sin(theta)^|m| < 1e-38) and restores exact caller MXCSR.
struct ScopedFtzDazGuard {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int saved_csr = 0;
    bool active = false;
    explicit ScopedFtzDazGuard(bool enable) noexcept {
        if (enable) {
            saved_csr = _mm_getcsr();
            _mm_setcsr(saved_csr | 0x8040u); // FTZ (bit 15) + DAZ (bit 6)
            active = true;
        }
    }
    ~ScopedFtzDazGuard() noexcept {
        if (active) _mm_setcsr(saved_csr);
    }
#else
    explicit ScopedFtzDazGuard(bool) noexcept {}
#endif
    ScopedFtzDazGuard(const ScopedFtzDazGuard&) = delete;
    ScopedFtzDazGuard& operator=(const ScopedFtzDazGuard&) = delete;
};

template <typename TComplex>
struct PwWorkerSlotPool {
    struct Slot {
        std::vector<TComplex> bufA;
        std::vector<TComplex> bufB;
        std::vector<TComplex> bufC;
        std::vector<TComplex> bufD;
        std::vector<TComplex> bufE;
    };
    std::deque<Slot> slots;
    std::vector<int> free_stack;
    std::mutex mtx;

    explicit PwWorkerSlotPool(int n_slots = 0) {
        int cap = std::max(1, n_slots > 0 ? n_slots : effective_num_threads() + 4);
        slots.resize(cap);
        free_stack.reserve(cap);
        for (int i = cap - 1; i >= 0; --i) free_stack.push_back(i);
    }

    int acquire() {
        std::lock_guard<std::mutex> lk(mtx);
        if (!free_stack.empty()) {
            int id = free_stack.back();
            free_stack.pop_back();
            return id;
        }
        int id = static_cast<int>(slots.size());
        slots.emplace_back();
        return id;
    }

    void release(int id) {
        std::lock_guard<std::mutex> lk(mtx);
        free_stack.push_back(id);
    }
};

#if defined(__x86_64__) || defined(_M_X64)
// Register-blocked real C[M, N] = A[M, K] * B[K, N] (holds 4 rows x 16 floats in YMM across K!)
[[gnu::target("avx2,fma")]] void rmat_nn_f32_avx2(int M, int N, int K,
                                                   const float* A, int ldA,
                                                   const float* B,
                                                   float* C) noexcept {
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const float* a0 = A + static_cast<size_t>(i) * ldA;
        const float* a1 = a0 + ldA;
        const float* a2 = a1 + ldA;
        const float* a3 = a2 + ldA;
        float* c0 = C + static_cast<size_t>(i) * N;
        float* c1 = c0 + N;
        float* c2 = c1 + N;
        float* c3 = c2 + N;
        int j = 0;
        for (; j + 16 <= N; j += 16) {
            __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps();
            __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
            __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps();
            __m256 r30 = _mm256_setzero_ps(), r31 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const float* bk = B + static_cast<size_t>(k) * N + j;
                __m256 b0 = _mm256_loadu_ps(bk);
                __m256 b1 = _mm256_loadu_ps(bk + 8);
                __m256 va0 = _mm256_set1_ps(a0[k]);
                __m256 va1 = _mm256_set1_ps(a1[k]);
                __m256 va2 = _mm256_set1_ps(a2[k]);
                __m256 va3 = _mm256_set1_ps(a3[k]);
                r00 = _mm256_fmadd_ps(va0, b0, r00); r01 = _mm256_fmadd_ps(va0, b1, r01);
                r10 = _mm256_fmadd_ps(va1, b0, r10); r11 = _mm256_fmadd_ps(va1, b1, r11);
                r20 = _mm256_fmadd_ps(va2, b0, r20); r21 = _mm256_fmadd_ps(va2, b1, r21);
                r30 = _mm256_fmadd_ps(va3, b0, r30); r31 = _mm256_fmadd_ps(va3, b1, r31);
            }
            _mm256_storeu_ps(c0 + j, r00); _mm256_storeu_ps(c0 + j + 8, r01);
            _mm256_storeu_ps(c1 + j, r10); _mm256_storeu_ps(c1 + j + 8, r11);
            _mm256_storeu_ps(c2 + j, r20); _mm256_storeu_ps(c2 + j + 8, r21);
            _mm256_storeu_ps(c3 + j, r30); _mm256_storeu_ps(c3 + j + 8, r31);
        }
        for (; j + 8 <= N; j += 8) {
            __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
            __m256 r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m256 b0 = _mm256_loadu_ps(B + static_cast<size_t>(k) * N + j);
                r0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), b0, r0);
                r1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), b0, r1);
                r2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), b0, r2);
                r3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), b0, r3);
            }
            _mm256_storeu_ps(c0 + j, r0); _mm256_storeu_ps(c1 + j, r1);
            _mm256_storeu_ps(c2 + j, r2); _mm256_storeu_ps(c3 + j, r3);
        }
        for (; j < N; ++j) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                float bk = B[static_cast<size_t>(k) * N + j];
                s0 += a0[k] * bk; s1 += a1[k] * bk; s2 += a2[k] * bk; s3 += a3[k] * bk;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }
    for (; i < M; ++i) {
        const float* a0 = A + static_cast<size_t>(i) * ldA;
        float* c0 = C + static_cast<size_t>(i) * N;
        int j = 0;
        for (; j + 8 <= N; j += 8) {
            __m256 r0 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                r0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), _mm256_loadu_ps(B + static_cast<size_t>(k) * N + j), r0);
            }
            _mm256_storeu_ps(c0 + j, r0);
        }
        for (; j < N; ++j) {
            float s0 = 0.0f;
            for (int k = 0; k < K; ++k) s0 += a0[k] * B[static_cast<size_t>(k) * N + j];
            c0[j] = s0;
        }
    }
}

[[gnu::target("avx2,fma")]] void rmat_nn_f64_avx2(int M, int N, int K,
                                                   const double* A, int ldA,
                                                   const double* B,
                                                   double* C) noexcept {
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const double* a0 = A + static_cast<size_t>(i) * ldA;
        const double* a1 = a0 + ldA;
        const double* a2 = a1 + ldA;
        const double* a3 = a2 + ldA;
        double* c0 = C + static_cast<size_t>(i) * N;
        double* c1 = c0 + N;
        double* c2 = c1 + N;
        double* c3 = c2 + N;
        int j = 0;
        for (; j + 8 <= N; j += 8) {
            __m256d r00 = _mm256_setzero_pd(), r01 = _mm256_setzero_pd();
            __m256d r10 = _mm256_setzero_pd(), r11 = _mm256_setzero_pd();
            __m256d r20 = _mm256_setzero_pd(), r21 = _mm256_setzero_pd();
            __m256d r30 = _mm256_setzero_pd(), r31 = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                const double* bk = B + static_cast<size_t>(k) * N + j;
                __m256d b0 = _mm256_loadu_pd(bk);
                __m256d b1 = _mm256_loadu_pd(bk + 4);
                __m256d va0 = _mm256_set1_pd(a0[k]);
                __m256d va1 = _mm256_set1_pd(a1[k]);
                __m256d va2 = _mm256_set1_pd(a2[k]);
                __m256d va3 = _mm256_set1_pd(a3[k]);
                r00 = _mm256_fmadd_pd(va0, b0, r00); r01 = _mm256_fmadd_pd(va0, b1, r01);
                r10 = _mm256_fmadd_pd(va1, b0, r10); r11 = _mm256_fmadd_pd(va1, b1, r11);
                r20 = _mm256_fmadd_pd(va2, b0, r20); r21 = _mm256_fmadd_pd(va2, b1, r21);
                r30 = _mm256_fmadd_pd(va3, b0, r30); r31 = _mm256_fmadd_pd(va3, b1, r31);
            }
            _mm256_storeu_pd(c0 + j, r00); _mm256_storeu_pd(c0 + j + 4, r01);
            _mm256_storeu_pd(c1 + j, r10); _mm256_storeu_pd(c1 + j + 4, r11);
            _mm256_storeu_pd(c2 + j, r20); _mm256_storeu_pd(c2 + j + 4, r21);
            _mm256_storeu_pd(c3 + j, r30); _mm256_storeu_pd(c3 + j + 4, r31);
        }
        for (; j + 4 <= N; j += 4) {
            __m256d r0 = _mm256_setzero_pd(), r1 = _mm256_setzero_pd();
            __m256d r2 = _mm256_setzero_pd(), r3 = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                __m256d b0 = _mm256_loadu_pd(B + static_cast<size_t>(k) * N + j);
                r0 = _mm256_fmadd_pd(_mm256_set1_pd(a0[k]), b0, r0);
                r1 = _mm256_fmadd_pd(_mm256_set1_pd(a1[k]), b0, r1);
                r2 = _mm256_fmadd_pd(_mm256_set1_pd(a2[k]), b0, r2);
                r3 = _mm256_fmadd_pd(_mm256_set1_pd(a3[k]), b0, r3);
            }
            _mm256_storeu_pd(c0 + j, r0); _mm256_storeu_pd(c1 + j, r1);
            _mm256_storeu_pd(c2 + j, r2); _mm256_storeu_pd(c3 + j, r3);
        }
        for (; j < N; ++j) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int k = 0; k < K; ++k) {
                double bk = B[static_cast<size_t>(k) * N + j];
                s0 += a0[k] * bk; s1 += a1[k] * bk; s2 += a2[k] * bk; s3 += a3[k] * bk;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }
    for (; i < M; ++i) {
        const double* a0 = A + static_cast<size_t>(i) * ldA;
        double* c0 = C + static_cast<size_t>(i) * N;
        int j = 0;
        for (; j + 4 <= N; j += 4) {
            __m256d r0 = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                r0 = _mm256_fmadd_pd(_mm256_set1_pd(a0[k]), _mm256_loadu_pd(B + static_cast<size_t>(k) * N + j), r0);
            }
            _mm256_storeu_pd(c0 + j, r0);
        }
        for (; j < N; ++j) {
            double s0 = 0.0;
            for (int k = 0; k < K; ++k) s0 += a0[k] * B[static_cast<size_t>(k) * N + j];
            c0[j] = s0;
        }
    }
}

[[gnu::target("avx2,fma")]] void rmat_tn_f32_avx2(int M, int N, int K,
                                                   const float* A, int ldA,
                                                   const float* B,
                                                   float* C) noexcept {
    // Tile j in 16-float blocks, accumulate 4 rows of C across K inside registers
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        float* c0 = C + static_cast<size_t>(i) * N;
        float* c1 = c0 + N;
        float* c2 = c1 + N;
        float* c3 = c2 + N;
        int j = 0;
        for (; j + 8 <= N; j += 8) {
            __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
            __m256 r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const float* ak = A + static_cast<size_t>(k) * ldA + i;
                __m256 b0 = _mm256_loadu_ps(B + static_cast<size_t>(k) * N + j);
                r0 = _mm256_fmadd_ps(_mm256_set1_ps(ak[0]), b0, r0);
                r1 = _mm256_fmadd_ps(_mm256_set1_ps(ak[1]), b0, r1);
                r2 = _mm256_fmadd_ps(_mm256_set1_ps(ak[2]), b0, r2);
                r3 = _mm256_fmadd_ps(_mm256_set1_ps(ak[3]), b0, r3);
            }
            _mm256_storeu_ps(c0 + j, r0); _mm256_storeu_ps(c1 + j, r1);
            _mm256_storeu_ps(c2 + j, r2); _mm256_storeu_ps(c3 + j, r3);
        }
        for (; j < N; ++j) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int k = 0; k < K; ++k) {
                const float* ak = A + static_cast<size_t>(k) * ldA + i;
                float b = B[static_cast<size_t>(k) * N + j];
                s0 += ak[0] * b; s1 += ak[1] * b; s2 += ak[2] * b; s3 += ak[3] * b;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }
    for (; i < M; ++i) {
        float* c0 = C + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            float s0 = 0.0f;
            for (int k = 0; k < K; ++k) s0 += A[static_cast<size_t>(k) * ldA + i] * B[static_cast<size_t>(k) * N + j];
            c0[j] = s0;
        }
    }
}

[[gnu::target("avx2,fma")]] void rmat_tn_f64_avx2(int M, int N, int K,
                                                   const double* A, int ldA,
                                                   const double* B,
                                                   double* C) noexcept {
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        double* c0 = C + static_cast<size_t>(i) * N;
        double* c1 = c0 + N;
        double* c2 = c1 + N;
        double* c3 = c2 + N;
        int j = 0;
        for (; j + 4 <= N; j += 4) {
            __m256d r0 = _mm256_setzero_pd(), r1 = _mm256_setzero_pd();
            __m256d r2 = _mm256_setzero_pd(), r3 = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                const double* ak = A + static_cast<size_t>(k) * ldA + i;
                __m256d b0 = _mm256_loadu_pd(B + static_cast<size_t>(k) * N + j);
                r0 = _mm256_fmadd_pd(_mm256_set1_pd(ak[0]), b0, r0);
                r1 = _mm256_fmadd_pd(_mm256_set1_pd(ak[1]), b0, r1);
                r2 = _mm256_fmadd_pd(_mm256_set1_pd(ak[2]), b0, r2);
                r3 = _mm256_fmadd_pd(_mm256_set1_pd(ak[3]), b0, r3);
            }
            _mm256_storeu_pd(c0 + j, r0); _mm256_storeu_pd(c1 + j, r1);
            _mm256_storeu_pd(c2 + j, r2); _mm256_storeu_pd(c3 + j, r3);
        }
        for (; j < N; ++j) {
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int k = 0; k < K; ++k) {
                const double* ak = A + static_cast<size_t>(k) * ldA + i;
                double b = B[static_cast<size_t>(k) * N + j];
                s0 += ak[0] * b; s1 += ak[1] * b; s2 += ak[2] * b; s3 += ak[3] * b;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }
    for (; i < M; ++i) {
        double* c0 = C + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            double s0 = 0.0;
            for (int k = 0; k < K; ++k) s0 += A[static_cast<size_t>(k) * ldA + i] * B[static_cast<size_t>(k) * N + j];
            c0[j] = s0;
        }
    }
}

[[gnu::target("avx2,fma")]] void cmat_nn_f32_avx2(int M, int N, int K,
                                                   const c32* A, int ldA,
                                                   const c32* B,
                                                   c32* C) noexcept {
    const float* bf = reinterpret_cast<const float*>(B);
    float* cf = reinterpret_cast<float*>(C);
    const __m256 vsign = _mm256_set_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    int N2 = 2 * N;
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const c32* a0 = A + static_cast<size_t>(i) * ldA;
        const c32* a1 = a0 + ldA;
        const c32* a2 = a1 + ldA;
        const c32* a3 = a2 + ldA;
        float* c0 = cf + static_cast<size_t>(i) * N2;
        float* c1 = c0 + N2;
        float* c2 = c1 + N2;
        float* c3 = c2 + N2;
        int j = 0;
        for (; j + 16 <= N2; j += 16) {
            __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps();
            __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
            __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps();
            __m256 r30 = _mm256_setzero_ps(), r31 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const float* bp = bf + static_cast<size_t>(k) * N2 + j;
                __m256 vb0 = _mm256_loadu_ps(bp);
                __m256 vb1 = _mm256_loadu_ps(bp + 8);
                __m256 sw0 = _mm256_xor_ps(_mm256_permute_ps(vb0, 0xB1), vsign);
                __m256 sw1 = _mm256_xor_ps(_mm256_permute_ps(vb1, 0xB1), vsign);
                { __m256 vr = _mm256_set1_ps(a0[k].real()), vi = _mm256_set1_ps(a0[k].imag());
                  r00 = _mm256_fmadd_ps(vb0, vr, _mm256_fmadd_ps(sw0, vi, r00));
                  r01 = _mm256_fmadd_ps(vb1, vr, _mm256_fmadd_ps(sw1, vi, r01)); }
                { __m256 vr = _mm256_set1_ps(a1[k].real()), vi = _mm256_set1_ps(a1[k].imag());
                  r10 = _mm256_fmadd_ps(vb0, vr, _mm256_fmadd_ps(sw0, vi, r10));
                  r11 = _mm256_fmadd_ps(vb1, vr, _mm256_fmadd_ps(sw1, vi, r11)); }
                { __m256 vr = _mm256_set1_ps(a2[k].real()), vi = _mm256_set1_ps(a2[k].imag());
                  r20 = _mm256_fmadd_ps(vb0, vr, _mm256_fmadd_ps(sw0, vi, r20));
                  r21 = _mm256_fmadd_ps(vb1, vr, _mm256_fmadd_ps(sw1, vi, r21)); }
                { __m256 vr = _mm256_set1_ps(a3[k].real()), vi = _mm256_set1_ps(a3[k].imag());
                  r30 = _mm256_fmadd_ps(vb0, vr, _mm256_fmadd_ps(sw0, vi, r30));
                  r31 = _mm256_fmadd_ps(vb1, vr, _mm256_fmadd_ps(sw1, vi, r31)); }
            }
            _mm256_storeu_ps(c0 + j, r00); _mm256_storeu_ps(c0 + j + 8, r01);
            _mm256_storeu_ps(c1 + j, r10); _mm256_storeu_ps(c1 + j + 8, r11);
            _mm256_storeu_ps(c2 + j, r20); _mm256_storeu_ps(c2 + j + 8, r21);
            _mm256_storeu_ps(c3 + j, r30); _mm256_storeu_ps(c3 + j + 8, r31);
        }
        for (; j + 8 <= N2; j += 8) {
            __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
            __m256 r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m256 vb = _mm256_loadu_ps(bf + static_cast<size_t>(k) * N2 + j);
                __m256 sw = _mm256_xor_ps(_mm256_permute_ps(vb, 0xB1), vsign);
                r0 = _mm256_fmadd_ps(vb, _mm256_set1_ps(a0[k].real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(a0[k].imag()), r0));
                r1 = _mm256_fmadd_ps(vb, _mm256_set1_ps(a1[k].real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(a1[k].imag()), r1));
                r2 = _mm256_fmadd_ps(vb, _mm256_set1_ps(a2[k].real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(a2[k].imag()), r2));
                r3 = _mm256_fmadd_ps(vb, _mm256_set1_ps(a3[k].real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(a3[k].imag()), r3));
            }
            _mm256_storeu_ps(c0 + j, r0); _mm256_storeu_ps(c1 + j, r1);
            _mm256_storeu_ps(c2 + j, r2); _mm256_storeu_ps(c3 + j, r3);
        }
        for (; j + 2 <= N2; j += 2) {
            float r0=0,i0=0,r1=0,i1=0,r2=0,i2=0,r3=0,i3=0;
            for (int k = 0; k < K; ++k) {
                float br = bf[static_cast<size_t>(k) * N2 + j], bi = bf[static_cast<size_t>(k) * N2 + j + 1];
                r0 += a0[k].real()*br - a0[k].imag()*bi; i0 += a0[k].real()*bi + a0[k].imag()*br;
                r1 += a1[k].real()*br - a1[k].imag()*bi; i1 += a1[k].real()*bi + a1[k].imag()*br;
                r2 += a2[k].real()*br - a2[k].imag()*bi; i2 += a2[k].real()*bi + a2[k].imag()*br;
                r3 += a3[k].real()*br - a3[k].imag()*bi; i3 += a3[k].real()*bi + a3[k].imag()*br;
            }
            c0[j]=r0; c0[j+1]=i0; c1[j]=r1; c1[j+1]=i1; c2[j]=r2; c2[j+1]=i2; c3[j]=r3; c3[j+1]=i3;
        }
    }
    for (; i < M; ++i) {
        const c32* a0 = A + static_cast<size_t>(i) * ldA;
        float* c0 = cf + static_cast<size_t>(i) * N2;
        int j = 0;
        for (; j + 8 <= N2; j += 8) {
            __m256 r0 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m256 vb = _mm256_loadu_ps(bf + static_cast<size_t>(k) * N2 + j);
                __m256 sw = _mm256_xor_ps(_mm256_permute_ps(vb, 0xB1), vsign);
                r0 = _mm256_fmadd_ps(vb, _mm256_set1_ps(a0[k].real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(a0[k].imag()), r0));
            }
            _mm256_storeu_ps(c0 + j, r0);
        }
        for (; j + 2 <= N2; j += 2) {
            float sr=0, si=0;
            for (int k = 0; k < K; ++k) {
                float br = bf[static_cast<size_t>(k) * N2 + j], bi = bf[static_cast<size_t>(k) * N2 + j + 1];
                sr += a0[k].real()*br - a0[k].imag()*bi; si += a0[k].real()*bi + a0[k].imag()*br;
            }
            c0[j] = sr; c0[j+1] = si;
        }
    }
}

[[gnu::target("avx2,fma")]] void cmat_tn_f32_avx2(int M, int N, int K,
                                                   const c32* A, int ldA,
                                                   const c32* B,
                                                   c32* C) noexcept {
    const float* bf = reinterpret_cast<const float*>(B);
    float* cf = reinterpret_cast<float*>(C);
    const __m256 vsign = _mm256_set_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    int N2 = 2 * N;
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        float* c0 = cf + static_cast<size_t>(i) * N2;
        float* c1 = c0 + N2;
        float* c2 = c1 + N2;
        float* c3 = c2 + N2;
        int j = 0;
        for (; j + 16 <= N2; j += 16) {
            __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps();
            __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
            __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps();
            __m256 r30 = _mm256_setzero_ps(), r31 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const c32* ak = A + static_cast<size_t>(k) * ldA + i;
                const float* bp = bf + static_cast<size_t>(k) * N2 + j;
                __m256 vb0 = _mm256_loadu_ps(bp);
                __m256 vb1 = _mm256_loadu_ps(bp + 8);
                __m256 sw0 = _mm256_xor_ps(_mm256_permute_ps(vb0, 0xB1), vsign);
                __m256 sw1 = _mm256_xor_ps(_mm256_permute_ps(vb1, 0xB1), vsign);
                { __m256 vr = _mm256_set1_ps(ak[0].real()), vi = _mm256_set1_ps(ak[0].imag());
                  r00 = _mm256_fmadd_ps(vb0, vr, _mm256_fmadd_ps(sw0, vi, r00));
                  r01 = _mm256_fmadd_ps(vb1, vr, _mm256_fmadd_ps(sw1, vi, r01)); }
                { __m256 vr = _mm256_set1_ps(ak[1].real()), vi = _mm256_set1_ps(ak[1].imag());
                  r10 = _mm256_fmadd_ps(vb0, vr, _mm256_fmadd_ps(sw0, vi, r10));
                  r11 = _mm256_fmadd_ps(vb1, vr, _mm256_fmadd_ps(sw1, vi, r11)); }
                { __m256 vr = _mm256_set1_ps(ak[2].real()), vi = _mm256_set1_ps(ak[2].imag());
                  r20 = _mm256_fmadd_ps(vb0, vr, _mm256_fmadd_ps(sw0, vi, r20));
                  r21 = _mm256_fmadd_ps(vb1, vr, _mm256_fmadd_ps(sw1, vi, r21)); }
                { __m256 vr = _mm256_set1_ps(ak[3].real()), vi = _mm256_set1_ps(ak[3].imag());
                  r30 = _mm256_fmadd_ps(vb0, vr, _mm256_fmadd_ps(sw0, vi, r30));
                  r31 = _mm256_fmadd_ps(vb1, vr, _mm256_fmadd_ps(sw1, vi, r31)); }
            }
            _mm256_storeu_ps(c0 + j, r00); _mm256_storeu_ps(c0 + j + 8, r01);
            _mm256_storeu_ps(c1 + j, r10); _mm256_storeu_ps(c1 + j + 8, r11);
            _mm256_storeu_ps(c2 + j, r20); _mm256_storeu_ps(c2 + j + 8, r21);
            _mm256_storeu_ps(c3 + j, r30); _mm256_storeu_ps(c3 + j + 8, r31);
        }
        for (; j + 8 <= N2; j += 8) {
            __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
            __m256 r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const c32* ak = A + static_cast<size_t>(k) * ldA + i;
                __m256 vb = _mm256_loadu_ps(bf + static_cast<size_t>(k) * N2 + j);
                __m256 sw = _mm256_xor_ps(_mm256_permute_ps(vb, 0xB1), vsign);
                r0 = _mm256_fmadd_ps(vb, _mm256_set1_ps(ak[0].real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(ak[0].imag()), r0));
                r1 = _mm256_fmadd_ps(vb, _mm256_set1_ps(ak[1].real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(ak[1].imag()), r1));
                r2 = _mm256_fmadd_ps(vb, _mm256_set1_ps(ak[2].real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(ak[2].imag()), r2));
                r3 = _mm256_fmadd_ps(vb, _mm256_set1_ps(ak[3].real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(ak[3].imag()), r3));
            }
            _mm256_storeu_ps(c0 + j, r0); _mm256_storeu_ps(c1 + j, r1);
            _mm256_storeu_ps(c2 + j, r2); _mm256_storeu_ps(c3 + j, r3);
        }
        for (; j + 2 <= N2; j += 2) {
            float r0=0,i0=0,r1=0,i1=0,r2=0,i2=0,r3=0,i3=0;
            for (int k = 0; k < K; ++k) {
                const c32* ak = A + static_cast<size_t>(k) * ldA + i;
                float br = bf[static_cast<size_t>(k) * N2 + j], bi = bf[static_cast<size_t>(k) * N2 + j + 1];
                r0 += ak[0].real()*br - ak[0].imag()*bi; i0 += ak[0].real()*bi + ak[0].imag()*br;
                r1 += ak[1].real()*br - ak[1].imag()*bi; i1 += ak[1].real()*bi + ak[1].imag()*br;
                r2 += ak[2].real()*br - ak[2].imag()*bi; i2 += ak[2].real()*bi + ak[2].imag()*br;
                r3 += ak[3].real()*br - ak[3].imag()*bi; i3 += ak[3].real()*bi + ak[3].imag()*br;
            }
            c0[j]=r0; c0[j+1]=i0; c1[j]=r1; c1[j+1]=i1; c2[j]=r2; c2[j+1]=i2; c3[j]=r3; c3[j+1]=i3;
        }
    }
    for (; i < M; ++i) {
        float* c0 = cf + static_cast<size_t>(i) * N2;
        int j = 0;
        for (; j + 8 <= N2; j += 8) {
            __m256 r0 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                c32 av = A[static_cast<size_t>(k) * ldA + i];
                __m256 vb = _mm256_loadu_ps(bf + static_cast<size_t>(k) * N2 + j);
                __m256 sw = _mm256_xor_ps(_mm256_permute_ps(vb, 0xB1), vsign);
                r0 = _mm256_fmadd_ps(vb, _mm256_set1_ps(av.real()), _mm256_fmadd_ps(sw, _mm256_set1_ps(av.imag()), r0));
            }
            _mm256_storeu_ps(c0 + j, r0);
        }
        for (; j + 2 <= N2; j += 2) {
            float sr=0, si=0;
            for (int k = 0; k < K; ++k) {
                c32 av = A[static_cast<size_t>(k) * ldA + i];
                float br = bf[static_cast<size_t>(k) * N2 + j], bi = bf[static_cast<size_t>(k) * N2 + j + 1];
                sr += av.real()*br - av.imag()*bi; si += av.real()*bi + av.imag()*br;
            }
            c0[j] = sr; c0[j+1] = si;
        }
    }
}

[[gnu::target("avx2,fma")]] void cmat_nn_f64_avx2(int M, int N, int K,
                                                   const c64* A, int ldA,
                                                   const c64* B,
                                                   c64* C) noexcept {
    const double* bf = reinterpret_cast<const double*>(B);
    double* cf = reinterpret_cast<double*>(C);
    int N2 = 2 * N;
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const c64* a0 = A + static_cast<size_t>(i) * ldA;
        const c64* a1 = a0 + ldA;
        const c64* a2 = a1 + ldA;
        const c64* a3 = a2 + ldA;
        double* c0 = cf + static_cast<size_t>(i) * N2;
        double* c1 = c0 + N2;
        double* c2 = c1 + N2;
        double* c3 = c2 + N2;
        int j = 0;
        for (; j + 4 <= N2; j += 4) {
            __m256d r0 = _mm256_setzero_pd(), r1 = _mm256_setzero_pd();
            __m256d r2 = _mm256_setzero_pd(), r3 = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                __m256d vb = _mm256_loadu_pd(bf + static_cast<size_t>(k) * N2 + j);
                __m256d vb_sw = _mm256_permute_pd(vb, 0x5);
                { double ar = a0[k].real(), ai = a0[k].imag(); r0 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai,-ai,ai,-ai), r0)); }
                { double ar = a1[k].real(), ai = a1[k].imag(); r1 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai,-ai,ai,-ai), r1)); }
                { double ar = a2[k].real(), ai = a2[k].imag(); r2 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai,-ai,ai,-ai), r2)); }
                { double ar = a3[k].real(), ai = a3[k].imag(); r3 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai,-ai,ai,-ai), r3)); }
            }
            _mm256_storeu_pd(c0 + j, r0); _mm256_storeu_pd(c1 + j, r1);
            _mm256_storeu_pd(c2 + j, r2); _mm256_storeu_pd(c3 + j, r3);
        }
        for (; j + 2 <= N2; j += 2) {
            double r0=0,i0=0,r1=0,i1=0,r2=0,i2=0,r3=0,i3=0;
            for (int k = 0; k < K; ++k) {
                double br = bf[static_cast<size_t>(k) * N2 + j], bi = bf[static_cast<size_t>(k) * N2 + j + 1];
                r0 += a0[k].real()*br - a0[k].imag()*bi; i0 += a0[k].real()*bi + a0[k].imag()*br;
                r1 += a1[k].real()*br - a1[k].imag()*bi; i1 += a1[k].real()*bi + a1[k].imag()*br;
                r2 += a2[k].real()*br - a2[k].imag()*bi; i2 += a2[k].real()*bi + a2[k].imag()*br;
                r3 += a3[k].real()*br - a3[k].imag()*bi; i3 += a3[k].real()*bi + a3[k].imag()*br;
            }
            c0[j]=r0; c0[j+1]=i0; c1[j]=r1; c1[j+1]=i1; c2[j]=r2; c2[j+1]=i2; c3[j]=r3; c3[j+1]=i3;
        }
    }
    for (; i < M; ++i) {
        const c64* a0 = A + static_cast<size_t>(i) * ldA;
        double* c0 = cf + static_cast<size_t>(i) * N2;
        int j = 0;
        for (; j + 4 <= N2; j += 4) {
            __m256d r0 = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                double ar = a0[k].real(), ai = a0[k].imag();
                __m256d vb = _mm256_loadu_pd(bf + static_cast<size_t>(k) * N2 + j);
                __m256d vb_sw = _mm256_permute_pd(vb, 0x5);
                r0 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai, -ai, ai, -ai), r0));
            }
            _mm256_storeu_pd(c0 + j, r0);
        }
        for (; j + 2 <= N2; j += 2) {
            double sr=0, si=0;
            for (int k = 0; k < K; ++k) {
                double br = bf[static_cast<size_t>(k) * N2 + j], bi = bf[static_cast<size_t>(k) * N2 + j + 1];
                sr += a0[k].real()*br - a0[k].imag()*bi; si += a0[k].real()*bi + a0[k].imag()*br;
            }
            c0[j] = sr; c0[j+1] = si;
        }
    }
}

[[gnu::target("avx2,fma")]] void cmat_tn_f64_avx2(int M, int N, int K,
                                                   const c64* A, int ldA,
                                                   const c64* B,
                                                   c64* C) noexcept {
    const double* bf = reinterpret_cast<const double*>(B);
    double* cf = reinterpret_cast<double*>(C);
    int N2 = 2 * N;
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        double* c0 = cf + static_cast<size_t>(i) * N2;
        double* c1 = c0 + N2;
        double* c2 = c1 + N2;
        double* c3 = c2 + N2;
        int j = 0;
        for (; j + 4 <= N2; j += 4) {
            __m256d r0 = _mm256_setzero_pd(), r1 = _mm256_setzero_pd();
            __m256d r2 = _mm256_setzero_pd(), r3 = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                const c64* ak = A + static_cast<size_t>(k) * ldA + i;
                __m256d vb = _mm256_loadu_pd(bf + static_cast<size_t>(k) * N2 + j);
                __m256d vb_sw = _mm256_permute_pd(vb, 0x5);
                { double ar = ak[0].real(), ai = ak[0].imag(); r0 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai,-ai,ai,-ai), r0)); }
                { double ar = ak[1].real(), ai = ak[1].imag(); r1 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai,-ai,ai,-ai), r1)); }
                { double ar = ak[2].real(), ai = ak[2].imag(); r2 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai,-ai,ai,-ai), r2)); }
                { double ar = ak[3].real(), ai = ak[3].imag(); r3 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai,-ai,ai,-ai), r3)); }
            }
            _mm256_storeu_pd(c0 + j, r0); _mm256_storeu_pd(c1 + j, r1);
            _mm256_storeu_pd(c2 + j, r2); _mm256_storeu_pd(c3 + j, r3);
        }
        for (; j + 2 <= N2; j += 2) {
            double r0=0,i0=0,r1=0,i1=0,r2=0,i2=0,r3=0,i3=0;
            for (int k = 0; k < K; ++k) {
                const c64* ak = A + static_cast<size_t>(k) * ldA + i;
                double br = bf[static_cast<size_t>(k) * N2 + j], bi = bf[static_cast<size_t>(k) * N2 + j + 1];
                r0 += ak[0].real()*br - ak[0].imag()*bi; i0 += ak[0].real()*bi + ak[0].imag()*br;
                r1 += ak[1].real()*br - ak[1].imag()*bi; i1 += ak[1].real()*bi + ak[1].imag()*br;
                r2 += ak[2].real()*br - ak[2].imag()*bi; i2 += ak[2].real()*bi + ak[2].imag()*br;
                r3 += ak[3].real()*br - ak[3].imag()*bi; i3 += ak[3].real()*bi + ak[3].imag()*br;
            }
            c0[j]=r0; c0[j+1]=i0; c1[j]=r1; c1[j+1]=i1; c2[j]=r2; c2[j+1]=i2; c3[j]=r3; c3[j+1]=i3;
        }
    }
    for (; i < M; ++i) {
        double* c0 = cf + static_cast<size_t>(i) * N2;
        int j = 0;
        for (; j + 4 <= N2; j += 4) {
            __m256d r0 = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                c64 av = A[static_cast<size_t>(k) * ldA + i];
                double ar = av.real(), ai = av.imag();
                __m256d vb = _mm256_loadu_pd(bf + static_cast<size_t>(k) * N2 + j);
                __m256d vb_sw = _mm256_permute_pd(vb, 0x5);
                r0 = _mm256_fmadd_pd(vb, _mm256_set1_pd(ar), _mm256_fmadd_pd(vb_sw, _mm256_set_pd(ai, -ai, ai, -ai), r0));
            }
            _mm256_storeu_pd(c0 + j, r0);
        }
        for (; j + 2 <= N2; j += 2) {
            double sr=0, si=0;
            for (int k = 0; k < K; ++k) {
                c64 av = A[static_cast<size_t>(k) * ldA + i];
                double br = bf[static_cast<size_t>(k) * N2 + j], bi = bf[static_cast<size_t>(k) * N2 + j + 1];
                sr += av.real()*br - av.imag()*bi; si += av.real()*bi + av.imag()*br;
            }
            c0[j] = sr; c0[j+1] = si;
        }
    }
}
#endif

template <typename TScalar>
inline void fmm_rmat_nn(int M, int N, int K, const TScalar* A, int ldA, const TScalar* B, TScalar* C) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_capabilities().has_avx2 && detect_cpu_capabilities().has_fma) {
        if constexpr (std::is_same_v<TScalar, float>) rmat_nn_f32_avx2(M, N, K, A, ldA, B, C);
        else rmat_nn_f64_avx2(M, N, K, A, ldA, B, C);
        return;
    }
#endif
    for (int i = 0; i < M; ++i) {
        const TScalar* ar = A + static_cast<size_t>(i) * ldA;
        TScalar* cr = C + static_cast<size_t>(i) * N;
        std::fill_n(cr, N, TScalar(0));
        for (int k = 0; k < K; ++k) {
            TScalar a = ar[k];
            const TScalar* br = B + static_cast<size_t>(k) * N;
            for (int j = 0; j < N; ++j) cr[j] += a * br[j];
        }
    }
}

template <typename TScalar>
inline void fmm_rmat_tn(int M, int N, int K, const TScalar* A, int ldA, const TScalar* B, TScalar* C) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_capabilities().has_avx2 && detect_cpu_capabilities().has_fma) {
        if constexpr (std::is_same_v<TScalar, float>) rmat_tn_f32_avx2(M, N, K, A, ldA, B, C);
        else rmat_tn_f64_avx2(M, N, K, A, ldA, B, C);
        return;
    }
#endif
    std::fill_n(C, static_cast<size_t>(M) * N, TScalar(0));
    for (int k = 0; k < K; ++k) {
        const TScalar* ak = A + static_cast<size_t>(k) * ldA;
        const TScalar* bk = B + static_cast<size_t>(k) * N;
        for (int i = 0; i < M; ++i) {
            TScalar a = ak[i];
            TScalar* cr = C + static_cast<size_t>(i) * N;
            for (int j = 0; j < N; ++j) cr[j] += a * bk[j];
        }
    }
}

template <typename TComplex>
inline void fmm_cmat_nn(int M, int N, int K, const TComplex* A, int ldA, const TComplex* B, TComplex* C) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_capabilities().has_avx2 && detect_cpu_capabilities().has_fma) {
        if constexpr (std::is_same_v<TComplex, c32>) cmat_nn_f32_avx2(M, N, K, A, ldA, B, C);
        else cmat_nn_f64_avx2(M, N, K, A, ldA, B, C);
        return;
    }
#endif
    for (int i = 0; i < M; ++i) {
        const TComplex* ar = A + static_cast<size_t>(i) * ldA;
        TComplex* cr = C + static_cast<size_t>(i) * N;
        std::fill_n(cr, N, TComplex(0, 0));
        for (int k = 0; k < K; ++k) {
            TComplex a = ar[k];
            const TComplex* br = B + static_cast<size_t>(k) * N;
            for (int j = 0; j < N; ++j) cr[j] += a * br[j];
        }
    }
}

template <typename TComplex>
inline void fmm_cmat_tn(int M, int N, int K, const TComplex* A, int ldA, const TComplex* B, TComplex* C) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (detect_cpu_capabilities().has_avx2 && detect_cpu_capabilities().has_fma) {
        if constexpr (std::is_same_v<TComplex, c32>) cmat_tn_f32_avx2(M, N, K, A, ldA, B, C);
        else cmat_tn_f64_avx2(M, N, K, A, ldA, B, C);
        return;
    }
#endif
    std::fill_n(C, static_cast<size_t>(M) * N, TComplex(0, 0));
    for (int k = 0; k < K; ++k) {
        const TComplex* ak = A + static_cast<size_t>(k) * ldA;
        const TComplex* bk = B + static_cast<size_t>(k) * N;
        for (int i = 0; i < M; ++i) {
            TComplex a = ak[i];
            TComplex* cr = C + static_cast<size_t>(i) * N;
            for (int j = 0; j < N; ++j) cr[j] += a * bk[j];
        }
    }
}

struct PwPairInfo {
    int pair_idx = 0;
    int L_tr = 0;
    int g_id = 0; // Index into pw_grids (coarser level = larger L)
};

struct PwLevelGrid {
    int level = 0;
    int L = 0;
    int n_th = 0; // Forced even so antipodal / octant symmetries pair cleanly
    int n_ph = 0;
    int Q = 0;
    std::vector<double> ct;
    std::vector<double> sth; // [n_th] = sqrt(1 - ct^2)
    std::vector<double> w_th;
    std::vector<double> w_unit; // [Q] = w_th[it] / (2 * n_ph)
    std::vector<double> phi;
    std::vector<double> cph; // [n_ph] = cos(phi)
    std::vector<double> sph; // [n_ph] = sin(phi)
    std::vector<double> sx, sy, sz; // [Q]
    std::vector<double> y_phi0;     // [n_th * n_ch(max_lmax)]
    std::vector<float> y_phi0_f32;
    std::vector<c64> e_pos_m_phi;   // [n_ph * (2*max_lmax + 1)]
    std::vector<c64> e_neg_m_phi;
    std::vector<c32> e_pos_m_phi_f32;
    std::vector<c32> e_neg_m_phi_f32;
};

struct PwInterp {
    int coarse_grid = -1;
    int fine_grid = -1;
    int L_c = 0;
    int n_th_c = 0;
    int n_ph_c = 0;
    int n_th_f = 0;
    int n_ph_f = 0;
    int h_th_c = 0;
    int h_th_f = 0;
    int h_ph_c = 0;
    int h_ph_f = 0;
    int n_m_even = 0;
    int n_m_odd = 0;
    std::vector<int> even_abs_m;
    std::vector<int> odd_abs_m;

    // Half-period phi Fourier matrices (2x fewer FLOPs vs full-grid DFT)
    std::vector<c64> E_fwd_even, E_fwd_odd;
    std::vector<c32> E_fwd_even_f32, E_fwd_odd_f32;
    std::vector<c64> E_bwd_even, E_bwd_odd;
    std::vector<c32> E_bwd_even_f32, E_bwd_odd_f32;

    // Centrosymmetric Gauss-Legendre theta parity matrices (2x fewer FLOPs & 2x smaller tables)
    std::vector<double> I_even, I_odd;
    std::vector<float> I_even_f32, I_odd_f32;
};

struct PwTransGroup {
    int r_id = 0;
    double dx = 0.0;
    double dy = 0.0;
    double dz = 0.0;
    int L_pos = -1; // max L_tr for +1 pairs (-1 if none)
    int L_neg = -1; // max L_tr for -1 pairs (-1 if none)
};

struct PwGridM2LPair {
    int target_box = 0;
    int source_box = 0;
    int tg_id = 0;
    int8_t sign = 1; // +1 uses canonical (dx,dy,dz), -1 uses antipodal (-dx,-dy,-dz)
};

struct PwGridM2L {
    int g_id = 0;
    std::vector<PwTransGroup> tgroups;
    std::vector<PwGridM2LPair> pairs;
    // Forward CSR (grouped by target_box, only active targets on this grid)
    std::vector<int> fwd_boxes;
    std::vector<int> fwd_ptr;
    std::vector<int> fwd_idx;
    // Transpose CSR (grouped by source_box, only active sources on this grid)
    std::vector<int> rev_boxes;
    std::vector<int> rev_ptr;
    std::vector<int> rev_idx;
    // Precomputed full-strip M2L plane-wave tables [2 * n_tg * Q]
    bool has_T_pw = false;
    std::vector<c32> T_pw_f32;
    bool has_T_pw_f64 = false;
    std::vector<c64> T_pw_f64;
};

void compute_gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.resize(n);
    w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 24; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-15) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * pp * pp);
        w[n - 1 - i] = w[i];
    }
}

PwLevelGrid build_pw_level_grid(int level, int L_ord, int max_lmax) {
    PwLevelGrid g;
    g.level = level;
    g.L = std::max(1, L_ord);
    g.n_th = (g.L + 2) + ((g.L + 2) & 1); // even for exact 4-way octant pairing
    g.n_ph = 2 * g.n_th;
    g.Q = g.n_th * g.n_ph;
    compute_gauss_legendre(g.n_th, g.ct, g.w_th);
    g.sth.resize(g.n_th);
    for (int it = 0; it < g.n_th; ++it) {
        g.sth[it] = std::sqrt(std::max(0.0, 1.0 - g.ct[it] * g.ct[it]));
    }
    g.phi.resize(g.n_ph);
    g.cph.resize(g.n_ph);
    g.sph.resize(g.n_ph);
    double dph = TWO_PI / static_cast<double>(g.n_ph);
    for (int j = 0; j < g.n_ph; ++j) {
        g.phi[j] = static_cast<double>(j) * dph;
        g.cph[j] = std::cos(g.phi[j]);
        g.sph[j] = std::sin(g.phi[j]);
    }

    g.w_unit.resize(g.Q);
    g.sx.resize(g.Q);
    g.sy.resize(g.Q);
    g.sz.resize(g.Q);
    for (int it = 0; it < g.n_th; ++it) {
        double cth = g.ct[it];
        double sth = g.sth[it];
        double wu = g.w_th[it] / (2.0 * static_cast<double>(g.n_ph));
        for (int ip = 0; ip < g.n_ph; ++ip) {
            int q = it * g.n_ph + ip;
            g.w_unit[q] = wu;
            g.sx[q] = sth * g.cph[ip];
            g.sy[q] = sth * g.sph[ip];
            g.sz[q] = cth;
        }
    }

    int n_ch_max = n_channels(max_lmax);
    g.y_phi0.resize(static_cast<size_t>(g.n_th) * n_ch_max);
    g.y_phi0_f32.resize(g.y_phi0.size());
    // Orthonormalized associated Legendre recurrence with underflow flush
    // prevents overflow/denormals for high multipole cutoffs (L_pw >= 151) near poles
    // (08_wideband_damped_fmm / fmm_math_mod.f90).
    auto eval_ylm_theta_bounded = [](int lmax, double cos_th, double sin_th, double* y_out) noexcept {
        int nch = n_channels(lmax);
        std::fill_n(y_out, nch, 0.0);
        double x = std::clamp(cos_th, -1.0, 1.0);
        double s = std::max(0.0, sin_th);
        double pmm = 1.0 / std::sqrt(FOUR_PI);
        y_out[0] = pmm;
        for (int m = 0; m <= lmax; ++m) {
            if (m > 0) {
                pmm *= std::sqrt(static_cast<double>(2 * m + 1) / static_cast<double>(2 * m)) * s;
                if (std::abs(pmm) < 1e-280) { pmm = 0.0; continue; }
            }
            double cs = (m & 1) ? -1.0 : 1.0;
            y_out[lm_to_L(m, m)] = cs * pmm;
            if (m > 0) y_out[lm_to_L(m, -m)] = pmm;
            if (m == lmax) break;

            double p1 = x * std::sqrt(static_cast<double>(2 * m + 3)) * pmm;
            if (std::abs(p1) < 1e-280) p1 = 0.0;
            y_out[lm_to_L(m + 1, m)] = cs * p1;
            if (m > 0) y_out[lm_to_L(m + 1, -m)] = p1;

            double p0 = pmm;
            double m2 = static_cast<double>(m) * static_cast<double>(m);
            for (int l = m + 2; l <= lmax; ++l) {
                double l2 = static_cast<double>(l) * static_cast<double>(l);
                double lm1_2 = static_cast<double>(l - 1) * static_cast<double>(l - 1);
                double a_lm = std::sqrt((4.0 * l2 - 1.0) / (l2 - m2));
                double b_lm = std::sqrt((lm1_2 - m2) / (4.0 * lm1_2 - 1.0));
                double p2 = a_lm * (x * p1 - b_lm * p0);
                if (!std::isfinite(p2) || std::abs(p2) < 1e-280) p2 = 0.0;
                p0 = p1;
                p1 = p2;
                y_out[lm_to_L(l, m)] = cs * p2;
                if (m > 0) y_out[lm_to_L(l, -m)] = p2;
            }
        }
    };
    std::vector<double> y_tmp(n_ch_max);
    for (int it = 0; it < g.n_th; ++it) {
        eval_ylm_theta_bounded(max_lmax, g.ct[it], g.sth[it], y_tmp.data());
        double* dst = g.y_phi0.data() + static_cast<size_t>(it) * n_ch_max;
        float* dst32 = g.y_phi0_f32.data() + static_cast<size_t>(it) * n_ch_max;
        for (int L = 0; L < n_ch_max; ++L) {
            dst[L] = y_tmp[L];
            dst32[L] = (std::abs(dst[L]) < 1e-28) ? 0.0f : static_cast<float>(dst[L]);
        }
    }

    int n_m = 2 * max_lmax + 1;
    g.e_pos_m_phi.resize(static_cast<size_t>(g.n_ph) * n_m);
    g.e_neg_m_phi.resize(static_cast<size_t>(g.n_ph) * n_m);
    g.e_pos_m_phi_f32.resize(g.e_pos_m_phi.size());
    g.e_neg_m_phi_f32.resize(g.e_neg_m_phi.size());
    for (int ip = 0; ip < g.n_ph; ++ip) {
        double ph = g.phi[ip];
        for (int m = -max_lmax; m <= max_lmax; ++m) {
            double c = std::cos(static_cast<double>(m) * ph);
            double s = std::sin(static_cast<double>(m) * ph);
            size_t idx = static_cast<size_t>(ip) * n_m + (m + max_lmax);
            g.e_pos_m_phi[idx] = c64(c, s);
            g.e_neg_m_phi[idx] = c64(c, -s);
            g.e_pos_m_phi_f32[idx] = c32(static_cast<float>(c), static_cast<float>(s));
            g.e_neg_m_phi_f32[idx] = c32(static_cast<float>(c), static_cast<float>(-s));
        }
    }
    return g;
}

PwInterp build_pw_interp(const PwLevelGrid& gc, const PwLevelGrid& gf, int cg_id, int fg_id) {
    PwInterp u;
    u.coarse_grid = cg_id;
    u.fine_grid = fg_id;
    u.L_c = gc.L;
    u.n_th_c = gc.n_th;
    u.n_ph_c = gc.n_ph;
    u.n_th_f = gf.n_th;
    u.n_ph_f = gf.n_ph;
    u.h_th_c = gc.n_th >> 1;
    u.h_th_f = gf.n_th >> 1;
    u.h_ph_c = gc.n_ph >> 1;
    u.h_ph_f = gf.n_ph >> 1;

    std::vector<int> even_ms, odd_ms;
    for (int m = -u.L_c; m <= u.L_c; ++m) {
        if ((m & 1) == 0) { even_ms.push_back(m); u.even_abs_m.push_back(std::abs(m)); }
        else              { odd_ms.push_back(m);  u.odd_abs_m.push_back(std::abs(m)); }
    }
    u.n_m_even = static_cast<int>(even_ms.size());
    u.n_m_odd  = static_cast<int>(odd_ms.size());

    double inv_nph = 1.0 / static_cast<double>(u.n_ph_c);
    u.E_fwd_even.resize(static_cast<size_t>(u.n_m_even) * u.h_ph_c);
    u.E_fwd_even_f32.resize(u.E_fwd_even.size());
    for (int ie = 0; ie < u.n_m_even; ++ie) {
        int m = even_ms[ie];
        for (int j = 0; j < u.h_ph_c; ++j) {
            double ang = -static_cast<double>(m) * gc.phi[j];
            c64 v(inv_nph * std::cos(ang), inv_nph * std::sin(ang));
            u.E_fwd_even[static_cast<size_t>(ie) * u.h_ph_c + j] = v;
            u.E_fwd_even_f32[static_cast<size_t>(ie) * u.h_ph_c + j] = c32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
        }
    }
    u.E_fwd_odd.resize(static_cast<size_t>(u.n_m_odd) * u.h_ph_c);
    u.E_fwd_odd_f32.resize(u.E_fwd_odd.size());
    for (int io = 0; io < u.n_m_odd; ++io) {
        int m = odd_ms[io];
        for (int j = 0; j < u.h_ph_c; ++j) {
            double ang = -static_cast<double>(m) * gc.phi[j];
            c64 v(inv_nph * std::cos(ang), inv_nph * std::sin(ang));
            u.E_fwd_odd[static_cast<size_t>(io) * u.h_ph_c + j] = v;
            u.E_fwd_odd_f32[static_cast<size_t>(io) * u.h_ph_c + j] = c32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
        }
    }

    u.E_bwd_even.resize(static_cast<size_t>(u.h_ph_f) * u.n_m_even);
    u.E_bwd_even_f32.resize(u.E_bwd_even.size());
    u.E_bwd_odd.resize(static_cast<size_t>(u.h_ph_f) * u.n_m_odd);
    u.E_bwd_odd_f32.resize(u.E_bwd_odd.size());
    for (int j = 0; j < u.h_ph_f; ++j) {
        double ph = gf.phi[j];
        for (int ie = 0; ie < u.n_m_even; ++ie) {
            double ang = static_cast<double>(even_ms[ie]) * ph;
            c64 v(std::cos(ang), std::sin(ang));
            u.E_bwd_even[static_cast<size_t>(j) * u.n_m_even + ie] = v;
            u.E_bwd_even_f32[static_cast<size_t>(j) * u.n_m_even + ie] = c32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
        }
        for (int io = 0; io < u.n_m_odd; ++io) {
            double ang = static_cast<double>(odd_ms[io]) * ph;
            c64 v(std::cos(ang), std::sin(ang));
            u.E_bwd_odd[static_cast<size_t>(j) * u.n_m_odd + io] = v;
            u.E_bwd_odd_f32[static_cast<size_t>(j) * u.n_m_odd + io] = c32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
        }
    }

    int n_ch_c = n_channels(u.L_c);
    std::vector<double> yc(static_cast<size_t>(u.h_th_c) * n_ch_c);
    std::vector<double> yf(static_cast<size_t>(u.h_th_f) * n_ch_c);
    auto eval_interp_ylm_bounded = [](int lmax, double cos_th, double sin_th, double* y_out) noexcept {
        std::fill_n(y_out, n_channels(lmax), 0.0);
        double x = std::clamp(cos_th, -1.0, 1.0);
        double s = std::max(0.0, sin_th);
        double pmm = 1.0 / std::sqrt(FOUR_PI);
        y_out[0] = pmm;
        for (int m = 0; m <= lmax; ++m) {
            if (m > 0) {
                pmm *= std::sqrt(static_cast<double>(2 * m + 1) / static_cast<double>(2 * m)) * s;
                if (std::abs(pmm) < 1e-280) { pmm = 0.0; continue; }
            }
            double cs = (m & 1) ? -1.0 : 1.0;
            y_out[lm_to_L(m, m)] = cs * pmm;
            if (m > 0) y_out[lm_to_L(m, -m)] = pmm;
            if (m == lmax) break;
            double p1 = x * std::sqrt(static_cast<double>(2 * m + 3)) * pmm;
            if (std::abs(p1) < 1e-280) p1 = 0.0;
            y_out[lm_to_L(m + 1, m)] = cs * p1;
            if (m > 0) y_out[lm_to_L(m + 1, -m)] = p1;
            double p0 = pmm;
            double m2 = static_cast<double>(m) * static_cast<double>(m);
            for (int l = m + 2; l <= lmax; ++l) {
                double l2 = static_cast<double>(l) * static_cast<double>(l);
                double lm1_2 = static_cast<double>(l - 1) * static_cast<double>(l - 1);
                double a_lm = std::sqrt((4.0 * l2 - 1.0) / (l2 - m2));
                double b_lm = std::sqrt((lm1_2 - m2) / (4.0 * lm1_2 - 1.0));
                double p2 = a_lm * (x * p1 - b_lm * p0);
                if (!std::isfinite(p2) || std::abs(p2) < 1e-280) p2 = 0.0;
                p0 = p1;
                p1 = p2;
                y_out[lm_to_L(l, m)] = cs * p2;
                if (m > 0) y_out[lm_to_L(l, -m)] = p2;
            }
        }
    };
    for (int it = 0; it < u.h_th_c; ++it) {
        eval_interp_ylm_bounded(u.L_c, gc.ct[it], gc.sth[it], yc.data() + static_cast<size_t>(it) * n_ch_c);
    }
    for (int it = 0; it < u.h_th_f; ++it) {
        eval_interp_ylm_bounded(u.L_c, gf.ct[it], gf.sth[it], yf.data() + static_cast<size_t>(it) * n_ch_c);
    }

    size_t i_sz = static_cast<size_t>(u.L_c + 1) * u.h_th_f * u.h_th_c;
    u.I_even.assign(i_sz, 0.0);
    u.I_odd.assign(i_sz, 0.0);
    parallel_for(0, u.L_c + 1, [&](int am) {
        double* out_e = u.I_even.data() + static_cast<size_t>(am) * u.h_th_f * u.h_th_c;
        double* out_o = u.I_odd.data()  + static_cast<size_t>(am) * u.h_th_f * u.h_th_c;
        for (int l = am; l <= u.L_c; ++l) {
            int L = lm_to_L(l, am);
            double* dst = (((l - am) & 1) == 0) ? out_e : out_o;
            for (int itf = 0; itf < u.h_th_f; ++itf) {
                double pf = TWO_PI * yf[static_cast<size_t>(itf) * n_ch_c + L];
                double* row = dst + static_cast<size_t>(itf) * u.h_th_c;
                for (int itc = 0; itc < u.h_th_c; ++itc) {
                    row[itc] += pf * gc.w_th[itc] * yc[static_cast<size_t>(itc) * n_ch_c + L];
                }
            }
        }
    }, 2);
    u.I_even_f32.resize(i_sz);
    u.I_odd_f32.resize(i_sz);
    for (size_t i = 0; i < i_sz; ++i) {
        double ve = u.I_even[i], vo = u.I_odd[i];
        u.I_even_f32[i] = (std::abs(ve) < 1e-28) ? 0.0f : static_cast<float>(ve);
        u.I_odd_f32[i]  = (std::abs(vo) < 1e-28) ? 0.0f : static_cast<float>(vo);
    }
    return u;
}

template <typename TComplex, typename TScalar>
void theta_interp_parity_fwd(const PwInterp& u,
                             const std::vector<int>& abs_ms,
                             int n_m_grp,
                             const TComplex* F_m,
                             TComplex* G_m,
                             int q,
                             TScalar* tmp_in,
                             TScalar* tmp_out) noexcept {
    int hc = u.h_th_c, hf = u.h_th_f;
    int nc = u.n_th_c, nf = u.n_th_f;
    size_t i_stride = static_cast<size_t>(hf) * hc;
    int w2 = 2 * q;
    TScalar* Fp = tmp_in;
    TScalar* Fm = Fp + static_cast<size_t>(hc) * w2;
    TScalar* Gp = tmp_out;
    TScalar* Gm = Gp + static_cast<size_t>(hf) * w2;

    for (int mi = 0; mi < n_m_grp; ++mi) {
        const TScalar* fr = reinterpret_cast<const TScalar*>(F_m + static_cast<size_t>(mi) * nc * q);
        for (int itc = 0; itc < hc; ++itc) {
            const TScalar* a = fr + static_cast<size_t>(itc) * w2;
            const TScalar* b = fr + static_cast<size_t>(nc - 1 - itc) * w2;
            TScalar* dp = Fp + static_cast<size_t>(itc) * w2;
            TScalar* dm = Fm + static_cast<size_t>(itc) * w2;
            for (int c = 0; c < w2; ++c) { dp[c] = a[c] + b[c]; dm[c] = a[c] - b[c]; }
        }
        int am = abs_ms[mi];
        if constexpr (std::is_same_v<TScalar, double>) {
            fmm_rmat_nn<double>(hf, w2, hc, u.I_even.data() + static_cast<size_t>(am) * i_stride, hc, Fp, Gp);
            fmm_rmat_nn<double>(hf, w2, hc, u.I_odd.data()  + static_cast<size_t>(am) * i_stride, hc, Fm, Gm);
        } else {
            fmm_rmat_nn<float>(hf, w2, hc, u.I_even_f32.data() + static_cast<size_t>(am) * i_stride, hc, Fp, Gp);
            fmm_rmat_nn<float>(hf, w2, hc, u.I_odd_f32.data()  + static_cast<size_t>(am) * i_stride, hc, Fm, Gm);
        }
        TScalar* gr = reinterpret_cast<TScalar*>(G_m + static_cast<size_t>(mi) * nf * q);
        for (int itf = 0; itf < hf; ++itf) {
            const TScalar* gp = Gp + static_cast<size_t>(itf) * w2;
            const TScalar* gm = Gm + static_cast<size_t>(itf) * w2;
            TScalar* d0 = gr + static_cast<size_t>(itf) * w2;
            TScalar* d1 = gr + static_cast<size_t>(nf - 1 - itf) * w2;
            for (int c = 0; c < w2; ++c) { d0[c] = gp[c] + gm[c]; d1[c] = gp[c] - gm[c]; }
        }
    }
}

template <typename TComplex, typename TScalar>
void theta_interp_parity_bwd(const PwInterp& u,
                             const std::vector<int>& abs_ms,
                             int n_m_grp,
                             const TComplex* H_m,
                             TComplex* K_m,
                             int q,
                             TScalar* tmp_in,
                             TScalar* tmp_out) noexcept {
    int hc = u.h_th_c, hf = u.h_th_f;
    int nc = u.n_th_c, nf = u.n_th_f;
    size_t i_stride = static_cast<size_t>(hf) * hc;
    int w2 = 2 * q;
    TScalar* Hp = tmp_in;
    TScalar* Hm = Hp + static_cast<size_t>(hf) * w2;
    TScalar* Kp = tmp_out;
    TScalar* Km = Kp + static_cast<size_t>(hc) * w2;

    for (int mi = 0; mi < n_m_grp; ++mi) {
        const TScalar* hr = reinterpret_cast<const TScalar*>(H_m + static_cast<size_t>(mi) * nf * q);
        for (int itf = 0; itf < hf; ++itf) {
            const TScalar* a = hr + static_cast<size_t>(itf) * w2;
            const TScalar* b = hr + static_cast<size_t>(nf - 1 - itf) * w2;
            TScalar* dp = Hp + static_cast<size_t>(itf) * w2;
            TScalar* dm = Hm + static_cast<size_t>(itf) * w2;
            for (int c = 0; c < w2; ++c) { dp[c] = a[c] + b[c]; dm[c] = a[c] - b[c]; }
        }
        int am = abs_ms[mi];
        if constexpr (std::is_same_v<TScalar, double>) {
            fmm_rmat_tn<double>(hc, w2, hf, u.I_even.data() + static_cast<size_t>(am) * i_stride, hc, Hp, Kp);
            fmm_rmat_tn<double>(hc, w2, hf, u.I_odd.data()  + static_cast<size_t>(am) * i_stride, hc, Hm, Km);
        } else {
            fmm_rmat_tn<float>(hc, w2, hf, u.I_even_f32.data() + static_cast<size_t>(am) * i_stride, hc, Hp, Kp);
            fmm_rmat_tn<float>(hc, w2, hf, u.I_odd_f32.data()  + static_cast<size_t>(am) * i_stride, hc, Hm, Km);
        }
        TScalar* kr = reinterpret_cast<TScalar*>(K_m + static_cast<size_t>(mi) * nc * q);
        for (int itc = 0; itc < hc; ++itc) {
            const TScalar* kp = Kp + static_cast<size_t>(itc) * w2;
            const TScalar* km = Km + static_cast<size_t>(itc) * w2;
            TScalar* d0 = kr + static_cast<size_t>(itc) * w2;
            TScalar* d1 = kr + static_cast<size_t>(nc - 1 - itc) * w2;
            for (int c = 0; c < w2; ++c) { d0[c] = kp[c] + km[c]; d1[c] = kp[c] - km[c]; }
        }
    }
}

template <typename TComplex, typename TScalar>
void apply_pw_upsample_typed(const PwInterp& u, const TComplex* in_c, TComplex* out_f, int q, bool accumulate,
                             typename PwWorkerSlotPool<TComplex>::Slot& ws) {
    int n_m = 2 * u.L_c + 1;
    size_t xp_sz = static_cast<size_t>(u.h_ph_c) * u.n_th_c * q;
    size_t f_sz  = static_cast<size_t>(n_m) * u.n_th_c * q;
    size_t g_sz  = static_cast<size_t>(n_m) * u.n_th_f * q;
    size_t yp_sz = static_cast<size_t>(u.h_ph_f) * u.n_th_f * q;
    size_t ti_sz = static_cast<size_t>(u.n_th_c) * q;
    size_t to_sz = static_cast<size_t>(u.n_th_f) * q;
    if (ws.bufA.size() < 2 * xp_sz) ws.bufA.resize(2 * xp_sz);
    if (ws.bufB.size() < std::max(f_sz, 2 * yp_sz)) ws.bufB.resize(std::max(f_sz, 2 * yp_sz));
    if (ws.bufD.size() < g_sz + ti_sz) ws.bufD.resize(g_sz + ti_sz);
    if (ws.bufE.size() < to_sz) ws.bufE.resize(to_sz);

    TComplex* X_plus  = ws.bufA.data();
    TComplex* X_minus = X_plus + xp_sz;
    TComplex* F_even  = ws.bufB.data();
    TComplex* F_odd   = F_even + static_cast<size_t>(u.n_m_even) * u.n_th_c * q;
    TComplex* G_even  = ws.bufD.data();
    TComplex* G_odd   = G_even + static_cast<size_t>(u.n_m_even) * u.n_th_f * q;
    TScalar*  tmp_in  = reinterpret_cast<TScalar*>(ws.bufD.data() + g_sz);
    TScalar*  tmp_out = reinterpret_cast<TScalar*>(ws.bufE.data());
    TComplex* Y_plus  = ws.bufB.data();
    TComplex* Y_minus = Y_plus + yp_sz;

    for (int itc = 0; itc < u.n_th_c; ++itc) {
        const TComplex* r0 = in_c + static_cast<size_t>(itc) * u.n_ph_c * q;
        const TComplex* r1 = r0 + static_cast<size_t>(u.h_ph_c) * q;
        for (int j = 0; j < u.h_ph_c; ++j) {
            const TComplex* s0 = r0 + static_cast<size_t>(j) * q;
            const TComplex* s1 = r1 + static_cast<size_t>(j) * q;
            size_t dst_off = (static_cast<size_t>(j) * u.n_th_c + itc) * q;
            TComplex* dp = X_plus + dst_off;
            TComplex* dm = X_minus + dst_off;
            for (int c = 0; c < q; ++c) { dp[c] = s0[c] + s1[c]; dm[c] = s0[c] - s1[c]; }
        }
    }

    {
        int N1 = u.n_th_c * q, K1 = u.h_ph_c;
        int M3 = u.h_ph_f, N3 = u.n_th_f * q;
        if constexpr (std::is_same_v<TComplex, c64>) {
            fmm_cmat_nn<c64>(u.n_m_even, N1, K1, u.E_fwd_even.data(), K1, X_plus,  F_even);
            fmm_cmat_nn<c64>(u.n_m_odd,  N1, K1, u.E_fwd_odd.data(),  K1, X_minus, F_odd);
        } else {
            fmm_cmat_nn<c32>(u.n_m_even, N1, K1, u.E_fwd_even_f32.data(), K1, X_plus,  F_even);
            fmm_cmat_nn<c32>(u.n_m_odd,  N1, K1, u.E_fwd_odd_f32.data(),  K1, X_minus, F_odd);
        }
        theta_interp_parity_fwd<TComplex, TScalar>(u, u.even_abs_m, u.n_m_even, F_even, G_even, q, tmp_in, tmp_out);
        theta_interp_parity_fwd<TComplex, TScalar>(u, u.odd_abs_m,  u.n_m_odd,  F_odd,  G_odd,  q, tmp_in, tmp_out);
        if constexpr (std::is_same_v<TComplex, c64>) {
            fmm_cmat_nn<c64>(M3, N3, u.n_m_even, u.E_bwd_even.data(), u.n_m_even, G_even, Y_plus);
            fmm_cmat_nn<c64>(M3, N3, u.n_m_odd,  u.E_bwd_odd.data(),  u.n_m_odd,  G_odd,  Y_minus);
        } else {
            fmm_cmat_nn<c32>(M3, N3, u.n_m_even, u.E_bwd_even_f32.data(), u.n_m_even, G_even, Y_plus);
            fmm_cmat_nn<c32>(M3, N3, u.n_m_odd,  u.E_bwd_odd_f32.data(),  u.n_m_odd,  G_odd,  Y_minus);
        }
    }

    for (int itf = 0; itf < u.n_th_f; ++itf) {
        TComplex* d_row0 = out_f + static_cast<size_t>(itf) * u.n_ph_f * q;
        TComplex* d_row1 = d_row0 + static_cast<size_t>(u.h_ph_f) * q;
        for (int jf = 0; jf < u.h_ph_f; ++jf) {
            size_t src_off = (static_cast<size_t>(jf) * u.n_th_f + itf) * q;
            const TComplex* yp = Y_plus  + src_off;
            const TComplex* ym = Y_minus + src_off;
            TComplex* d0 = d_row0 + static_cast<size_t>(jf) * q;
            TComplex* d1 = d_row1 + static_cast<size_t>(jf) * q;
            if (accumulate) {
                for (int c = 0; c < q; ++c) { d0[c] += yp[c] + ym[c]; d1[c] += yp[c] - ym[c]; }
            } else {
                for (int c = 0; c < q; ++c) { d0[c] = yp[c] + ym[c]; d1[c] = yp[c] - ym[c]; }
            }
        }
    }
}

template <typename TComplex, typename TScalar>
void apply_pw_upsample_transpose_typed(const PwInterp& u, const TComplex* in_f, TComplex* out_c, int q, bool accumulate,
                                       typename PwWorkerSlotPool<TComplex>::Slot& ws) {
    int n_m = 2 * u.L_c + 1;
    size_t xp_sz = static_cast<size_t>(u.h_ph_f) * u.n_th_f * q;
    size_t h_sz  = static_cast<size_t>(n_m) * u.n_th_f * q;
    size_t k_sz  = static_cast<size_t>(n_m) * u.n_th_c * q;
    size_t yp_sz = static_cast<size_t>(u.h_ph_c) * u.n_th_c * q;
    size_t ti_sz = static_cast<size_t>(u.n_th_f) * q;
    size_t to_sz = static_cast<size_t>(u.n_th_c) * q;
    if (ws.bufA.size() < 2 * xp_sz) ws.bufA.resize(2 * xp_sz);
    if (ws.bufB.size() < std::max(h_sz, 2 * yp_sz)) ws.bufB.resize(std::max(h_sz, 2 * yp_sz));
    if (ws.bufD.size() < k_sz + ti_sz) ws.bufD.resize(k_sz + ti_sz);
    if (ws.bufE.size() < to_sz) ws.bufE.resize(to_sz);

    TComplex* X_plus  = ws.bufA.data();
    TComplex* X_minus = X_plus + xp_sz;
    TComplex* H_even  = ws.bufB.data();
    TComplex* H_odd   = H_even + static_cast<size_t>(u.n_m_even) * u.n_th_f * q;
    TComplex* K_even  = ws.bufD.data();
    TComplex* K_odd   = K_even + static_cast<size_t>(u.n_m_even) * u.n_th_c * q;
    TScalar*  tmp_in  = reinterpret_cast<TScalar*>(ws.bufD.data() + k_sz);
    TScalar*  tmp_out = reinterpret_cast<TScalar*>(ws.bufE.data());
    TComplex* Y_plus  = ws.bufB.data();
    TComplex* Y_minus = Y_plus + yp_sz;

    for (int itf = 0; itf < u.n_th_f; ++itf) {
        const TComplex* r0 = in_f + static_cast<size_t>(itf) * u.n_ph_f * q;
        const TComplex* r1 = r0 + static_cast<size_t>(u.h_ph_f) * q;
        for (int jf = 0; jf < u.h_ph_f; ++jf) {
            const TComplex* s0 = r0 + static_cast<size_t>(jf) * q;
            const TComplex* s1 = r1 + static_cast<size_t>(jf) * q;
            size_t dst_off = (static_cast<size_t>(jf) * u.n_th_f + itf) * q;
            TComplex* dp = X_plus  + dst_off;
            TComplex* dm = X_minus + dst_off;
            for (int c = 0; c < q; ++c) { dp[c] = s0[c] + s1[c]; dm[c] = s0[c] - s1[c]; }
        }
    }

    {
        int N1 = u.n_th_f * q, K1 = u.h_ph_f;
        int M3 = u.h_ph_c, N3 = u.n_th_c * q;
        if constexpr (std::is_same_v<TComplex, c64>) {
            fmm_cmat_tn<c64>(u.n_m_even, N1, K1, u.E_bwd_even.data(), u.n_m_even, X_plus,  H_even);
            fmm_cmat_tn<c64>(u.n_m_odd,  N1, K1, u.E_bwd_odd.data(),  u.n_m_odd,  X_minus, H_odd);
        } else {
            fmm_cmat_tn<c32>(u.n_m_even, N1, K1, u.E_bwd_even_f32.data(), u.n_m_even, X_plus,  H_even);
            fmm_cmat_tn<c32>(u.n_m_odd,  N1, K1, u.E_bwd_odd_f32.data(),  u.n_m_odd,  X_minus, H_odd);
        }
        theta_interp_parity_bwd<TComplex, TScalar>(u, u.even_abs_m, u.n_m_even, H_even, K_even, q, tmp_in, tmp_out);
        theta_interp_parity_bwd<TComplex, TScalar>(u, u.odd_abs_m,  u.n_m_odd,  H_odd,  K_odd,  q, tmp_in, tmp_out);
        if constexpr (std::is_same_v<TComplex, c64>) {
            fmm_cmat_tn<c64>(M3, N3, u.n_m_even, u.E_fwd_even.data(), M3, K_even, Y_plus);
            fmm_cmat_tn<c64>(M3, N3, u.n_m_odd,  u.E_fwd_odd.data(),  M3, K_odd,  Y_minus);
        } else {
            fmm_cmat_tn<c32>(M3, N3, u.n_m_even, u.E_fwd_even_f32.data(), M3, K_even, Y_plus);
            fmm_cmat_tn<c32>(M3, N3, u.n_m_odd,  u.E_fwd_odd_f32.data(),  M3, K_odd,  Y_minus);
        }
    }

    for (int itc = 0; itc < u.n_th_c; ++itc) {
        TComplex* d_row0 = out_c + static_cast<size_t>(itc) * u.n_ph_c * q;
        TComplex* d_row1 = d_row0 + static_cast<size_t>(u.h_ph_c) * q;
        for (int j = 0; j < u.h_ph_c; ++j) {
            size_t src_off = (static_cast<size_t>(j) * u.n_th_c + itc) * q;
            const TComplex* yp = Y_plus  + src_off;
            const TComplex* ym = Y_minus + src_off;
            TComplex* d0 = d_row0 + static_cast<size_t>(j) * q;
            TComplex* d1 = d_row1 + static_cast<size_t>(j) * q;
            if (accumulate) {
                for (int c = 0; c < q; ++c) { d0[c] += yp[c] + ym[c]; d1[c] += yp[c] - ym[c]; }
            } else {
                for (int c = 0; c < q; ++c) { d0[c] = yp[c] + ym[c]; d1[c] = yp[c] - ym[c]; }
            }
        }
    }
}

template <typename TComplex>
inline void write_t_pair(TComplex* dst, int k, double re, double im) noexcept {
    using TScalar = std::conditional_t<std::is_same_v<TComplex, c64>, double, float>;
    dst[k] = TComplex(static_cast<TScalar>(re), static_cast<TScalar>(im));
}

#if defined(__x86_64__) || defined(_M_X64)
struct LegRecurrenceTable {
    static constexpr int MAX_NU = 1024;
    double a[MAX_NU + 1]{};
    double b[MAX_NU + 1]{};
    LegRecurrenceTable() {
        for (int nu = 2; nu <= MAX_NU; ++nu) {
            a[nu] = static_cast<double>(2 * nu - 1) / static_cast<double>(nu);
            b[nu] = -static_cast<double>(nu - 1) / static_cast<double>(nu);
        }
    }
};
inline const LegRecurrenceTable& leg_rec_table() {
    static const LegRecurrenceTable tbl;
    return tbl;
}

template <typename TComplex>
[[gnu::target("avx2,fma")]] void eval_pw_translation_strip_avx2(const PwLevelGrid& g,
                                                                 int q0,
                                                                 int cnt,
                                                                 double dx,
                                                                 double dy,
                                                                 double dz,
                                                                 const c64* coeffs,
                                                                 int L_pos,
                                                                 int L_neg,
                                                                 TComplex* T_pos,
                                                                 TComplex* T_neg) {
    const double* sx = g.sx.data() + q0;
    const double* sy = g.sy.data() + q0;
    const double* sz = g.sz.data() + q0;
    const double* wu = g.w_unit.data() + q0;
    const auto& ltbl = leg_rec_table();

    bool has_p = (L_pos >= 0);
    bool has_n = (L_neg >= 0);
    if (!has_p && !has_n) return;

    int L_min = (has_p && has_n) ? std::min(L_pos, L_neg) : (has_p ? L_pos : L_neg);
    int L_max = std::max(L_pos, L_neg);
    if (L_max > LegRecurrenceTable::MAX_NU) L_max = LegRecurrenceTable::MAX_NU;
    if (!has_p) { dx = -dx; dy = -dy; dz = -dz; }

    const __m256d vdx = _mm256_set1_pd(dx);
    const __m256d vdy = _mm256_set1_pd(dy);
    const __m256d vdz = _mm256_set1_pd(dz);
    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d vmone = _mm256_set1_pd(-1.0);
    const __m256d vc0r = _mm256_set1_pd(coeffs[0].real());
    const __m256d vc0i = _mm256_set1_pd(coeffs[0].imag());
    const __m256d vc1r = _mm256_set1_pd((L_max >= 1) ? coeffs[1].real() : 0.0);
    const __m256d vc1i = _mm256_set1_pd((L_max >= 1) ? coeffs[1].imag() : 0.0);

    int k = 0;
    for (; k + 8 <= cnt; k += 8) {
        __m256d mu0 = _mm256_fmadd_pd(_mm256_loadu_pd(sz + k), vdz,
                      _mm256_fmadd_pd(_mm256_loadu_pd(sy + k), vdy,
                      _mm256_mul_pd(_mm256_loadu_pd(sx + k), vdx)));
        __m256d mu1 = _mm256_fmadd_pd(_mm256_loadu_pd(sz + k + 4), vdz,
                      _mm256_fmadd_pd(_mm256_loadu_pd(sy + k + 4), vdy,
                      _mm256_mul_pd(_mm256_loadu_pd(sx + k + 4), vdx)));
        mu0 = _mm256_min_pd(vone, _mm256_max_pd(vmone, mu0));
        mu1 = _mm256_min_pd(vone, _mm256_max_pd(vmone, mu1));
        __m256d p0_0 = vone, p1_0 = mu0;
        __m256d p0_1 = vone, p1_1 = mu1;

        if (has_p && has_n) {
            __m256d er0 = vc0r, ei0 = vc0i, er1 = vc0r, ei1 = vc0i;
            __m256d or0 = (L_min >= 1) ? _mm256_mul_pd(vc1r, mu0) : _mm256_setzero_pd();
            __m256d oi0 = (L_min >= 1) ? _mm256_mul_pd(vc1i, mu0) : _mm256_setzero_pd();
            __m256d or1 = (L_min >= 1) ? _mm256_mul_pd(vc1r, mu1) : _mm256_setzero_pd();
            __m256d oi1 = (L_min >= 1) ? _mm256_mul_pd(vc1i, mu1) : _mm256_setzero_pd();
            int nu = 2;
            for (; nu + 1 <= L_min; nu += 2) {
                __m256d va0 = _mm256_set1_pd(ltbl.a[nu]);
                __m256d vb0 = _mm256_set1_pd(ltbl.b[nu]);
                __m256d p2_0 = _mm256_fmadd_pd(va0, _mm256_mul_pd(mu0, p1_0), _mm256_mul_pd(vb0, p0_0));
                __m256d p2_1 = _mm256_fmadd_pd(va0, _mm256_mul_pd(mu1, p1_1), _mm256_mul_pd(vb0, p0_1));
                __m256d cr0 = _mm256_set1_pd(coeffs[nu].real()), ci0 = _mm256_set1_pd(coeffs[nu].imag());
                er0 = _mm256_fmadd_pd(cr0, p2_0, er0); ei0 = _mm256_fmadd_pd(ci0, p2_0, ei0);
                er1 = _mm256_fmadd_pd(cr0, p2_1, er1); ei1 = _mm256_fmadd_pd(ci0, p2_1, ei1);

                __m256d va1 = _mm256_set1_pd(ltbl.a[nu + 1]);
                __m256d vb1 = _mm256_set1_pd(ltbl.b[nu + 1]);
                __m256d p3_0 = _mm256_fmadd_pd(va1, _mm256_mul_pd(mu0, p2_0), _mm256_mul_pd(vb1, p1_0));
                __m256d p3_1 = _mm256_fmadd_pd(va1, _mm256_mul_pd(mu1, p2_1), _mm256_mul_pd(vb1, p1_1));
                __m256d cr1 = _mm256_set1_pd(coeffs[nu + 1].real()), ci1 = _mm256_set1_pd(coeffs[nu + 1].imag());
                or0 = _mm256_fmadd_pd(cr1, p3_0, or0); oi0 = _mm256_fmadd_pd(ci1, p3_0, oi0);
                or1 = _mm256_fmadd_pd(cr1, p3_1, or1); oi1 = _mm256_fmadd_pd(ci1, p3_1, oi1);
                p0_0 = p2_0; p1_0 = p3_0;
                p0_1 = p2_1; p1_1 = p3_1;
            }
            if (nu <= L_min) {
                __m256d va = _mm256_set1_pd(ltbl.a[nu]);
                __m256d vb = _mm256_set1_pd(ltbl.b[nu]);
                __m256d p2_0 = _mm256_fmadd_pd(va, _mm256_mul_pd(mu0, p1_0), _mm256_mul_pd(vb, p0_0));
                __m256d p2_1 = _mm256_fmadd_pd(va, _mm256_mul_pd(mu1, p1_1), _mm256_mul_pd(vb, p0_1));
                p0_0 = p1_0; p1_0 = p2_0; p0_1 = p1_1; p1_1 = p2_1;
                __m256d cr = _mm256_set1_pd(coeffs[nu].real()), ci = _mm256_set1_pd(coeffs[nu].imag());
                er0 = _mm256_fmadd_pd(cr, p2_0, er0); ei0 = _mm256_fmadd_pd(ci, p2_0, ei0);
                er1 = _mm256_fmadd_pd(cr, p2_1, er1); ei1 = _mm256_fmadd_pd(ci, p2_1, ei1);
            }
            __m256d pr0 = _mm256_add_pd(er0, or0), pi0 = _mm256_add_pd(ei0, oi0);
            __m256d nr0 = _mm256_sub_pd(er0, or0), ni0 = _mm256_sub_pd(ei0, oi0);
            __m256d pr1 = _mm256_add_pd(er1, or1), pi1 = _mm256_add_pd(ei1, oi1);
            __m256d nr1 = _mm256_sub_pd(er1, or1), ni1 = _mm256_sub_pd(ei1, oi1);
            for (int m = L_min + 1; m <= L_max; ++m) {
                __m256d p2_0 = (m == 1) ? mu0 : _mm256_fmadd_pd(_mm256_set1_pd(ltbl.a[m]), _mm256_mul_pd(mu0, p1_0), _mm256_mul_pd(_mm256_set1_pd(ltbl.b[m]), p0_0));
                __m256d p2_1 = (m == 1) ? mu1 : _mm256_fmadd_pd(_mm256_set1_pd(ltbl.a[m]), _mm256_mul_pd(mu1, p1_1), _mm256_mul_pd(_mm256_set1_pd(ltbl.b[m]), p0_1));
                if (m >= 2) { p0_0 = p1_0; p1_0 = p2_0; p0_1 = p1_1; p1_1 = p2_1; }
                __m256d cr = _mm256_set1_pd(coeffs[m].real()), ci = _mm256_set1_pd(coeffs[m].imag());
                if (m <= L_pos) {
                    pr0 = _mm256_fmadd_pd(cr, p2_0, pr0); pi0 = _mm256_fmadd_pd(ci, p2_0, pi0);
                    pr1 = _mm256_fmadd_pd(cr, p2_1, pr1); pi1 = _mm256_fmadd_pd(ci, p2_1, pi1);
                } else {
                    double sgn = (m & 1) ? -1.0 : 1.0;
                    __m256d scr = _mm256_set1_pd(sgn * coeffs[m].real());
                    __m256d sci = _mm256_set1_pd(sgn * coeffs[m].imag());
                    nr0 = _mm256_fmadd_pd(scr, p2_0, nr0); ni0 = _mm256_fmadd_pd(sci, p2_0, ni0);
                    nr1 = _mm256_fmadd_pd(scr, p2_1, nr1); ni1 = _mm256_fmadd_pd(sci, p2_1, ni1);
                }
            }
            __m256d w0 = _mm256_loadu_pd(wu + k), w1 = _mm256_loadu_pd(wu + k + 4);
            pr0 = _mm256_mul_pd(pr0, w0); pi0 = _mm256_mul_pd(pi0, w0);
            pr1 = _mm256_mul_pd(pr1, w1); pi1 = _mm256_mul_pd(pi1, w1);
            nr0 = _mm256_mul_pd(nr0, w0); ni0 = _mm256_mul_pd(ni0, w0);
            nr1 = _mm256_mul_pd(nr1, w1); ni1 = _mm256_mul_pd(ni1, w1);
            if constexpr (std::is_same_v<TComplex, c64>) {
                double* tp = reinterpret_cast<double*>(T_pos + k);
                double* tn = reinterpret_cast<double*>(T_neg + k);
                __m256d lo0 = _mm256_unpacklo_pd(pr0, pi0), hi0 = _mm256_unpackhi_pd(pr0, pi0);
                _mm256_storeu_pd(tp,     _mm256_permute2f128_pd(lo0, hi0, 0x20));
                _mm256_storeu_pd(tp + 4, _mm256_permute2f128_pd(lo0, hi0, 0x31));
                __m256d lo1 = _mm256_unpacklo_pd(pr1, pi1), hi1 = _mm256_unpackhi_pd(pr1, pi1);
                _mm256_storeu_pd(tp + 8,  _mm256_permute2f128_pd(lo1, hi1, 0x20));
                _mm256_storeu_pd(tp + 12, _mm256_permute2f128_pd(lo1, hi1, 0x31));

                __m256d nlo0 = _mm256_unpacklo_pd(nr0, ni0), nhi0 = _mm256_unpackhi_pd(nr0, ni0);
                _mm256_storeu_pd(tn,     _mm256_permute2f128_pd(nlo0, nhi0, 0x20));
                _mm256_storeu_pd(tn + 4, _mm256_permute2f128_pd(nlo0, nhi0, 0x31));
                __m256d nlo1 = _mm256_unpacklo_pd(nr1, ni1), nhi1 = _mm256_unpackhi_pd(nr1, ni1);
                _mm256_storeu_pd(tn + 8,  _mm256_permute2f128_pd(nlo1, nhi1, 0x20));
                _mm256_storeu_pd(tn + 12, _mm256_permute2f128_pd(nlo1, nhi1, 0x31));
            } else {
                float* tp = reinterpret_cast<float*>(T_pos + k);
                float* tn = reinterpret_cast<float*>(T_neg + k);
                __m256 prf = _mm256_permute2f128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(pr0)), _mm256_castps128_ps256(_mm256_cvtpd_ps(pr1)), 0x20);
                __m256 pif = _mm256_permute2f128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(pi0)), _mm256_castps128_ps256(_mm256_cvtpd_ps(pi1)), 0x20);
                __m256 lo = _mm256_unpacklo_ps(prf, pif), hi = _mm256_unpackhi_ps(prf, pif);
                _mm256_storeu_ps(tp,     _mm256_permute2f128_ps(lo, hi, 0x20));
                _mm256_storeu_ps(tp + 8, _mm256_permute2f128_ps(lo, hi, 0x31));

                __m256 nrf = _mm256_permute2f128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(nr0)), _mm256_castps128_ps256(_mm256_cvtpd_ps(nr1)), 0x20);
                __m256 nif = _mm256_permute2f128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(ni0)), _mm256_castps128_ps256(_mm256_cvtpd_ps(ni1)), 0x20);
                __m256 nlo = _mm256_unpacklo_ps(nrf, nif), nhi = _mm256_unpackhi_ps(nrf, nif);
                _mm256_storeu_ps(tn,     _mm256_permute2f128_ps(nlo, nhi, 0x20));
                _mm256_storeu_ps(tn + 8, _mm256_permute2f128_ps(nlo, nhi, 0x31));
            }
        } else {
            __m256d sr0 = (L_min >= 1) ? _mm256_fmadd_pd(vc1r, mu0, vc0r) : vc0r;
            __m256d si0 = (L_min >= 1) ? _mm256_fmadd_pd(vc1i, mu0, vc0i) : vc0i;
            __m256d sr1 = (L_min >= 1) ? _mm256_fmadd_pd(vc1r, mu1, vc0r) : vc0r;
            __m256d si1 = (L_min >= 1) ? _mm256_fmadd_pd(vc1i, mu1, vc0i) : vc0i;
            for (int nu = 2; nu <= L_min; ++nu) {
                __m256d va = _mm256_set1_pd(ltbl.a[nu]);
                __m256d vb = _mm256_set1_pd(ltbl.b[nu]);
                __m256d p2_0 = _mm256_fmadd_pd(va, _mm256_mul_pd(mu0, p1_0), _mm256_mul_pd(vb, p0_0));
                __m256d p2_1 = _mm256_fmadd_pd(va, _mm256_mul_pd(mu1, p1_1), _mm256_mul_pd(vb, p0_1));
                p0_0 = p1_0; p1_0 = p2_0; p0_1 = p1_1; p1_1 = p2_1;
                __m256d cr = _mm256_set1_pd(coeffs[nu].real()), ci = _mm256_set1_pd(coeffs[nu].imag());
                sr0 = _mm256_fmadd_pd(cr, p2_0, sr0); si0 = _mm256_fmadd_pd(ci, p2_0, si0);
                sr1 = _mm256_fmadd_pd(cr, p2_1, sr1); si1 = _mm256_fmadd_pd(ci, p2_1, si1);
            }
            __m256d w0 = _mm256_loadu_pd(wu + k), w1 = _mm256_loadu_pd(wu + k + 4);
            sr0 = _mm256_mul_pd(sr0, w0); si0 = _mm256_mul_pd(si0, w0);
            sr1 = _mm256_mul_pd(sr1, w1); si1 = _mm256_mul_pd(si1, w1);
            TComplex* dst = has_p ? (T_pos + k) : (T_neg + k);
            if constexpr (std::is_same_v<TComplex, c64>) {
                double* td = reinterpret_cast<double*>(dst);
                __m256d lo0 = _mm256_unpacklo_pd(sr0, si0), hi0 = _mm256_unpackhi_pd(sr0, si0);
                _mm256_storeu_pd(td,      _mm256_permute2f128_pd(lo0, hi0, 0x20));
                _mm256_storeu_pd(td + 4,  _mm256_permute2f128_pd(lo0, hi0, 0x31));
                __m256d lo1 = _mm256_unpacklo_pd(sr1, si1), hi1 = _mm256_unpackhi_pd(sr1, si1);
                _mm256_storeu_pd(td + 8,  _mm256_permute2f128_pd(lo1, hi1, 0x20));
                _mm256_storeu_pd(td + 12, _mm256_permute2f128_pd(lo1, hi1, 0x31));
            } else {
                float* tf = reinterpret_cast<float*>(dst);
                __m256 rf = _mm256_permute2f128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(sr0)), _mm256_castps128_ps256(_mm256_cvtpd_ps(sr1)), 0x20);
                __m256 imf = _mm256_permute2f128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(si0)), _mm256_castps128_ps256(_mm256_cvtpd_ps(si1)), 0x20);
                __m256 lo = _mm256_unpacklo_ps(rf, imf), hi = _mm256_unpackhi_ps(rf, imf);
                _mm256_storeu_ps(tf,     _mm256_permute2f128_ps(lo, hi, 0x20));
                _mm256_storeu_ps(tf + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
            }
        }
    }
    for (; k < cnt; ++k) {
        double m = std::clamp(sx[k] * dx + sy[k] * dy + sz[k] * dz, -1.0, 1.0);
        double p0 = 1.0, p1 = m;
        double er = coeffs[0].real(), ei = coeffs[0].imag();
        double or_ = (L_min >= 1) ? coeffs[1].real() * m : 0.0;
        double oi_ = (L_min >= 1) ? coeffs[1].imag() * m : 0.0;
        for (int nu = 2; nu <= L_min; ++nu) {
            double p2 = ltbl.a[nu] * m * p1 + ltbl.b[nu] * p0;
            p0 = p1; p1 = p2;
            if ((nu & 1) == 0) { er += coeffs[nu].real() * p2; ei += coeffs[nu].imag() * p2; }
            else { or_ += coeffs[nu].real() * p2; oi_ += coeffs[nu].imag() * p2; }
        }
        double pr = er + or_, pi = ei + oi_, nr = er - or_, ni = ei - oi_;
        for (int nu = L_min + 1; nu <= L_max; ++nu) {
            double p2 = (nu == 1) ? m : (ltbl.a[nu] * m * p1 + ltbl.b[nu] * p0);
            if (nu >= 2) { p0 = p1; p1 = p2; }
            if (nu <= L_pos) { pr += coeffs[nu].real() * p2; pi += coeffs[nu].imag() * p2; }
            else { double sgn = (nu & 1) ? -1.0 : 1.0; nr += sgn * coeffs[nu].real() * p2; ni += sgn * coeffs[nu].imag() * p2; }
        }
        double w = wu[k];
        if (has_p && has_n) { write_t_pair(T_pos, k, w * pr, w * pi); write_t_pair(T_neg, k, w * nr, w * ni); }
        else if (has_p) write_t_pair(T_pos, k, w * pr, w * pi);
        else write_t_pair(T_neg, k, w * pr, w * pi);
    }
}
#endif

template <typename TComplex>
void eval_pw_translation_strip(const PwLevelGrid& g,
                               int q0,
                               int cnt,
                               double dx,
                               double dy,
                               double dz,
                               const c64* coeffs,
                               int L_pos,
                               int L_neg,
                               TComplex* T_pos,
                               TComplex* T_neg) {
#if defined(__x86_64__) || defined(_M_X64)
    const auto& caps = detect_cpu_capabilities();
    if (caps.has_avx2 && caps.has_fma) {
        eval_pw_translation_strip_avx2<TComplex>(g, q0, cnt, dx, dy, dz, coeffs, L_pos, L_neg, T_pos, T_neg);
        return;
    }
#endif
    bool has_p = (L_pos >= 0);
    bool has_n = (L_neg >= 0);
    if (!has_p && !has_n) return;
    int L_min = (has_p && has_n) ? std::min(L_pos, L_neg) : (has_p ? L_pos : L_neg);
    int L_max = std::max(L_pos, L_neg);
    if (!has_p) { dx = -dx; dy = -dy; dz = -dz; }
    const double* sx = g.sx.data() + q0;
    const double* sy = g.sy.data() + q0;
    const double* sz = g.sz.data() + q0;
    const double* wu = g.w_unit.data() + q0;
    for (int k = 0; k < cnt; ++k) {
        double m = std::clamp(sx[k] * dx + sy[k] * dy + sz[k] * dz, -1.0, 1.0);
        double p0 = 1.0, p1 = m;
        double er = coeffs[0].real(), ei = coeffs[0].imag();
        double or_ = (L_min >= 1) ? coeffs[1].real() * m : 0.0;
        double oi_ = (L_min >= 1) ? coeffs[1].imag() * m : 0.0;
        for (int nu = 2; nu <= L_min; ++nu) {
            double p2 = (static_cast<double>(2 * nu - 1) * m * p1 - static_cast<double>(nu - 1) * p0) / static_cast<double>(nu);
            p0 = p1; p1 = p2;
            if ((nu & 1) == 0) { er += coeffs[nu].real() * p2; ei += coeffs[nu].imag() * p2; }
            else { or_ += coeffs[nu].real() * p2; oi_ += coeffs[nu].imag() * p2; }
        }
        double pr = er + or_, pi = ei + oi_, nr = er - or_, ni = ei - oi_;
        for (int nu = L_min + 1; nu <= L_max; ++nu) {
            double p2 = (nu == 1) ? m : (static_cast<double>(2 * nu - 1) * m * p1 - static_cast<double>(nu - 1) * p0) / static_cast<double>(nu);
            if (nu >= 2) { p0 = p1; p1 = p2; }
            if (nu <= L_pos) { pr += coeffs[nu].real() * p2; pi += coeffs[nu].imag() * p2; }
            else { double sgn = (nu & 1) ? -1.0 : 1.0; nr += sgn * coeffs[nu].real() * p2; ni += sgn * coeffs[nu].imag() * p2; }
        }
        double w = wu[k];
        if (has_p && has_n) { write_t_pair(T_pos, k, w * pr, w * pi); write_t_pair(T_neg, k, w * nr, w * ni); }
        else if (has_p) write_t_pair(T_pos, k, w * pr, w * pi);
        else write_t_pair(T_neg, k, w * pr, w * pi);
    }
}

// Unified AVX2+FMA diagonal complex scaling across both (s, q):
//   dst[k * q + c] (+)= w[k] * src[k * q + c],  0 <= k < cnt, 0 <= c < q
// Serves both M2L accum_strip (Accum=true) and M2M/L2L apply_precomputed_shift.
#if defined(__x86_64__) || defined(_M_X64)
template <bool Accum>
[[gnu::target("avx2,fma")]] inline void diag_fma_256_f32(const float* sp,
                                                        float* dp,
                                                        __m256 vtr,
                                                        __m256 vti,
                                                        __m256 vsgn) noexcept {
    __m256 vs = _mm256_loadu_ps(sp);
    __m256 sw = _mm256_xor_ps(_mm256_permute_ps(vs, 0xB1), vsgn);
    __m256 res = Accum ? _mm256_fmadd_ps(vs, vtr, _mm256_fmadd_ps(sw, vti, _mm256_loadu_ps(dp)))
                       : _mm256_fmadd_ps(vs, vtr, _mm256_mul_ps(sw, vti));
    _mm256_storeu_ps(dp, res);
}

template <bool Accum>
[[gnu::target("avx2,fma")]] inline void diag_fma_128_f32(const float* sp,
                                                        float* dp,
                                                        __m128 vtr,
                                                        __m128 vti,
                                                        __m128 vsgn) noexcept {
    __m128 vs = _mm_loadu_ps(sp);
    __m128 sw = _mm_xor_ps(_mm_permute_ps(vs, 0xB1), vsgn);
    __m128 res = Accum ? _mm_fmadd_ps(vs, vtr, _mm_fmadd_ps(sw, vti, _mm_loadu_ps(dp)))
                       : _mm_fmadd_ps(vs, vtr, _mm_mul_ps(sw, vti));
    _mm_storeu_ps(dp, res);
}

template <bool Accum>
[[gnu::target("avx2,fma")]] inline void diag_fma_256_f64(const double* sp,
                                                        double* dp,
                                                        __m256d vtr,
                                                        __m256d vti,
                                                        __m256d vsgn) noexcept {
    __m256d vs = _mm256_loadu_pd(sp);
    __m256d sw = _mm256_xor_pd(_mm256_permute_pd(vs, 0x5), vsgn);
    __m256d res = Accum ? _mm256_fmadd_pd(vs, vtr, _mm256_fmadd_pd(sw, vti, _mm256_loadu_pd(dp)))
                        : _mm256_fmadd_pd(vs, vtr, _mm256_mul_pd(sw, vti));
    _mm256_storeu_pd(dp, res);
}

template <bool Accum>
[[gnu::target("avx2,fma")]] inline void diag_scale_complex_f32_avx2(int cnt, int q,
                                                                   const c32* w,
                                                                   const c32* src,
                                                                   c32* dst) noexcept {
    const float* wf = reinterpret_cast<const float*>(w);
    const float* sf = reinterpret_cast<const float*>(src);
    float* df = reinterpret_cast<float*>(dst);
    const __m256 vsign = _mm256_set_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m128 vsign128 = _mm256_castps256_ps128(vsign);

    if (q == 1) {
        int k = 0;
        for (; k + 4 <= cnt; k += 4) {
            __m256 vw = _mm256_loadu_ps(wf + 2 * k);
            diag_fma_256_f32<Accum>(sf + 2 * k, df + 2 * k, _mm256_moveldup_ps(vw), _mm256_movehdup_ps(vw), vsign);
        }
        for (; k < cnt; ++k) {
            float tr = wf[2 * k], ti = wf[2 * k + 1];
            float sr = sf[2 * k], si = sf[2 * k + 1];
            if constexpr (Accum) { df[2 * k] += tr * sr - ti * si; df[2 * k + 1] += tr * si + ti * sr; }
            else                 { df[2 * k]  = tr * sr - ti * si; df[2 * k + 1]  = tr * si + ti * sr; }
        }
        return;
    }

    if (q == 2) {
        int k = 0;
        for (; k + 2 <= cnt; k += 2) {
            __m128 vw128 = _mm_loadu_ps(wf + 2 * k);
            __m256 vtr = _mm256_set_m128(_mm_permute_ps(vw128, 0xAA), _mm_permute_ps(vw128, 0x00));
            __m256 vti = _mm256_set_m128(_mm_permute_ps(vw128, 0xFF), _mm_permute_ps(vw128, 0x55));
            diag_fma_256_f32<Accum>(sf + 4 * k, df + 4 * k, vtr, vti, vsign);
        }
        if (k < cnt) {
            diag_fma_128_f32<Accum>(sf + 4 * k, df + 4 * k, _mm_set1_ps(wf[2 * k]), _mm_set1_ps(wf[2 * k + 1]), vsign128);
        }
        return;
    }

    if (q == 3) {
        int k = 0;
        for (; k + 4 <= cnt; k += 4) {
            __m128 vw01 = _mm_loadu_ps(wf + 2 * k);
            __m128 vw23 = _mm_loadu_ps(wf + 2 * k + 4);
            __m128 r0 = _mm_permute_ps(vw01, 0x00), i0 = _mm_permute_ps(vw01, 0x55);
            __m128 r1 = _mm_permute_ps(vw01, 0xAA), i1 = _mm_permute_ps(vw01, 0xFF);
            __m128 r2 = _mm_permute_ps(vw23, 0x00), i2 = _mm_permute_ps(vw23, 0x55);
            __m128 r3 = _mm_permute_ps(vw23, 0xAA), i3 = _mm_permute_ps(vw23, 0xFF);

            __m256 vr0 = _mm256_blend_ps(_mm256_set_m128(r0, r0), _mm256_set_m128(r1, r0), 0xC0);
            __m256 vi0 = _mm256_blend_ps(_mm256_set_m128(i0, i0), _mm256_set_m128(i1, i0), 0xC0);
            __m256 vr1 = _mm256_set_m128(r2, r1);
            __m256 vi1 = _mm256_set_m128(i2, i1);
            __m256 vr2 = _mm256_blend_ps(_mm256_set_m128(r3, r3), _mm256_set_m128(r3, r2), 0x03);
            __m256 vi2 = _mm256_blend_ps(_mm256_set_m128(i3, i3), _mm256_set_m128(i3, i2), 0x03);

            const float* sp = sf + 6 * k;
            float* dp = df + 6 * k;
            diag_fma_256_f32<Accum>(sp,      dp,      vr0, vi0, vsign);
            diag_fma_256_f32<Accum>(sp + 8,  dp + 8,  vr1, vi1, vsign);
            diag_fma_256_f32<Accum>(sp + 16, dp + 16, vr2, vi2, vsign);
        }
        for (; k < cnt; ++k) {
            float tr = wf[2 * k], ti = wf[2 * k + 1];
            const float* sp = sf + 6 * k;
            float* dp = df + 6 * k;
            diag_fma_128_f32<Accum>(sp, dp, _mm_set1_ps(tr), _mm_set1_ps(ti), vsign128);
            float sr = sp[4], si = sp[5];
            if constexpr (Accum) { dp[4] += tr * sr - ti * si; dp[5] += tr * si + ti * sr; }
            else                 { dp[4]  = tr * sr - ti * si; dp[5]  = tr * si + ti * sr; }
        }
        return;
    }

    if (q == 6) {
        for (int k = 0; k < cnt; ++k) {
            float tr = wf[2 * k], ti = wf[2 * k + 1];
            const float* sp = sf + 12 * k;
            float* dp = df + 12 * k;
            diag_fma_256_f32<Accum>(sp,     dp,     _mm256_set1_ps(tr), _mm256_set1_ps(ti), vsign);
            diag_fma_128_f32<Accum>(sp + 8, dp + 8, _mm_set1_ps(tr),    _mm_set1_ps(ti),    vsign128);
        }
        return;
    }

    for (int k = 0; k < cnt; ++k) {
        float tr = wf[2 * k], ti = wf[2 * k + 1];
        __m256 vtr = _mm256_set1_ps(tr), vti = _mm256_set1_ps(ti);
        const float* sp = sf + static_cast<size_t>(k) * 2 * q;
        float* dp = df + static_cast<size_t>(k) * 2 * q;
        int c = 0;
        for (; c + 4 <= q; c += 4) diag_fma_256_f32<Accum>(sp + 2 * c, dp + 2 * c, vtr, vti, vsign);
        if (c + 2 <= q) {
            diag_fma_128_f32<Accum>(sp + 2 * c, dp + 2 * c, _mm256_castps256_ps128(vtr), _mm256_castps256_ps128(vti), vsign128);
            c += 2;
        }
        for (; c < q; ++c) {
            float sr = sp[2 * c], si = sp[2 * c + 1];
            if constexpr (Accum) { dp[2 * c] += tr * sr - ti * si; dp[2 * c + 1] += tr * si + ti * sr; }
            else                 { dp[2 * c]  = tr * sr - ti * si; dp[2 * c + 1]  = tr * si + ti * sr; }
        }
    }
}

template <bool Accum>
[[gnu::target("avx2,fma")]] inline void diag_scale_complex_f64_avx2(int cnt, int q,
                                                                   const c64* w,
                                                                   const c64* src,
                                                                   c64* dst) noexcept {
    const double* wd = reinterpret_cast<const double*>(w);
    const double* sd = reinterpret_cast<const double*>(src);
    double* dd = reinterpret_cast<double*>(dst);
    const __m256d vsign = _mm256_set_pd(0.0, -0.0, 0.0, -0.0);

    if (q == 1) {
        int k = 0;
        for (; k + 2 <= cnt; k += 2) {
            __m256d vw = _mm256_loadu_pd(wd + 2 * k);
            diag_fma_256_f64<Accum>(sd + 2 * k, dd + 2 * k, _mm256_movedup_pd(vw), _mm256_permute_pd(vw, 0xF), vsign);
        }
        if (k < cnt) {
            double tr = wd[2 * k], ti = wd[2 * k + 1];
            double sr = sd[2 * k], si = sd[2 * k + 1];
            if constexpr (Accum) { dd[2 * k] += tr * sr - ti * si; dd[2 * k + 1] += tr * si + ti * sr; }
            else                 { dd[2 * k]  = tr * sr - ti * si; dd[2 * k + 1]  = tr * si + ti * sr; }
        }
        return;
    }

    if (q == 3) {
        int k = 0;
        for (; k + 2 <= cnt; k += 2) {
            __m128d r0 = _mm_set1_pd(wd[2 * k]),     i0 = _mm_set1_pd(wd[2 * k + 1]);
            __m128d r1 = _mm_set1_pd(wd[2 * k + 2]), i1 = _mm_set1_pd(wd[2 * k + 3]);
            const double* sp = sd + 6 * k;
            double* dp = dd + 6 * k;
            diag_fma_256_f64<Accum>(sp,     dp,     _mm256_set_m128d(r0, r0), _mm256_set_m128d(i0, i0), vsign);
            diag_fma_256_f64<Accum>(sp + 4, dp + 4, _mm256_set_m128d(r1, r0), _mm256_set_m128d(i1, i0), vsign);
            diag_fma_256_f64<Accum>(sp + 8, dp + 8, _mm256_set_m128d(r1, r1), _mm256_set_m128d(i1, i1), vsign);
        }
        if (k < cnt) {
            double tr = wd[2 * k], ti = wd[2 * k + 1];
            const double* sp = sd + 6 * k;
            double* dp = dd + 6 * k;
            diag_fma_256_f64<Accum>(sp, dp, _mm256_set1_pd(tr), _mm256_set1_pd(ti), vsign);
            double sr = sp[4], si = sp[5];
            if constexpr (Accum) { dp[4] += tr * sr - ti * si; dp[5] += tr * si + ti * sr; }
            else                 { dp[4]  = tr * sr - ti * si; dp[5]  = tr * si + ti * sr; }
        }
        return;
    }

    if (q == 2) {
        for (int k = 0; k < cnt; ++k) {
            diag_fma_256_f64<Accum>(sd + 4 * k, dd + 4 * k, _mm256_set1_pd(wd[2 * k]), _mm256_set1_pd(wd[2 * k + 1]), vsign);
        }
        return;
    }

    for (int k = 0; k < cnt; ++k) {
        double tr = wd[2 * k], ti = wd[2 * k + 1];
        __m256d vtr = _mm256_set1_pd(tr), vti = _mm256_set1_pd(ti);
        const double* sp = sd + static_cast<size_t>(k) * 2 * q;
        double* dp = dd + static_cast<size_t>(k) * 2 * q;
        int c = 0;
        for (; c + 2 <= q; c += 2) diag_fma_256_f64<Accum>(sp + 2 * c, dp + 2 * c, vtr, vti, vsign);
        if (c < q) {
            double sr = sp[2 * c], si = sp[2 * c + 1];
            if constexpr (Accum) { dp[2 * c] += tr * sr - ti * si; dp[2 * c + 1] += tr * si + ti * sr; }
            else                 { dp[2 * c]  = tr * sr - ti * si; dp[2 * c + 1]  = tr * si + ti * sr; }
        }
    }
}
#endif

template <bool Accum, typename TComplex, typename TScalar>
inline void apply_diag_shift_impl(int cnt,
                                  int q,
                                  const TComplex* w,
                                  const TComplex* src,
                                  TComplex* dst) noexcept {
    if (cnt <= 0) return;
#if defined(__x86_64__) || defined(_M_X64)
    const auto& caps = detect_cpu_capabilities();
    if (caps.has_avx2 && caps.has_fma) {
        if constexpr (std::is_same_v<TComplex, c32>) {
            diag_scale_complex_f32_avx2<Accum>(cnt, q, w, src, dst);
        } else {
            diag_scale_complex_f64_avx2<Accum>(cnt, q, w, src, dst);
        }
        return;
    }
#endif
    // Tile cnt in L1d-resident KBLK=512 blocks so w stays hot across all q columns
    // (08_wideband_damped_fmm / fmm_engine_mod.f90).
    constexpr int KBLK = 512;
    for (int kb = 0; kb < cnt; kb += KBLK) {
        int ke = std::min(cnt, kb + KBLK);
        for (int k = kb; k < ke; ++k) {
            TScalar tr = w[k].real(), ti = w[k].imag();
            const TComplex* sp = src + static_cast<size_t>(k) * q;
            TComplex* dp = dst + static_cast<size_t>(k) * q;
            for (int c = 0; c < q; ++c) {
                TScalar sr = sp[c].real(), si = sp[c].imag();
                if constexpr (Accum) dp[c] += TComplex(tr * sr - ti * si, tr * si + ti * sr);
                else                 dp[c]  = TComplex(tr * sr - ti * si, tr * si + ti * sr);
            }
        }
    }
}

template <typename TComplex>
inline void accum_strip(int cnt, int q, const TComplex* T, const TComplex* src, TComplex* dst) noexcept {
    using TScalar = typename TComplex::value_type;
    apply_diag_shift_impl<true, TComplex, TScalar>(cnt, q, T, src, dst);
}

template <typename TComplex, typename TScalar>
inline void apply_precomputed_shift(int Q,
                                    int q,
                                    const TComplex* w,
                                    const TComplex* in_qp,
                                    TComplex* out_qp,
                                    bool accumulate) noexcept {
    if (accumulate) apply_diag_shift_impl<true, TComplex, TScalar>(Q, q, w, in_qp, out_qp);
    else            apply_diag_shift_impl<false, TComplex, TScalar>(Q, q, w, in_qp, out_qp);
}

// ============================================================================
// Cached Precomputed Auxiliary Tree Data (P2M/L2P/M2M/L2L J_ax, M2L CSR & FP32)
// ============================================================================
struct TreeShiftRef {
    int r_idx = 0;
    int th_idx = 0;
    double phi = 0.0;
};

template <typename TComplex>
struct FmmPwSlabSet {
    std::vector<TComplex> M_slab;
    std::vector<TComplex> L_slab;
    std::vector<TComplex> cup_slab;
    std::vector<TComplex> up_gf;
    std::vector<TComplex> fine_slab;
    std::vector<TComplex> T_strip;
};

struct FmmExecWorkspace {
    FmmPwSlabSet<c32> f32;
    FmmPwSlabSet<c64> f64;
    std::unique_ptr<PwWorkerSlotPool<c32>> pool32;
    std::unique_ptr<PwWorkerSlotPool<c64>> pool64;

    template <typename TComplex>
    FmmPwSlabSet<TComplex>& slabs() noexcept {
        if constexpr (std::is_same_v<TComplex, c32>) return f32;
        else return f64;
    }

    template <typename TComplex>
    PwWorkerSlotPool<TComplex>& pool() {
        if constexpr (std::is_same_v<TComplex, c32>) {
            if (!pool32) pool32 = std::make_unique<PwWorkerSlotPool<c32>>();
            return *pool32;
        } else {
            if (!pool64) pool64 = std::make_unique<PwWorkerSlotPool<c64>>();
            return *pool64;
        }
    }

    template <typename TComplex>
    void release_inactive() noexcept {
        if constexpr (std::is_same_v<TComplex, c32>) {
            if (!f64.M_slab.empty() || !f64.L_slab.empty() || !f64.up_gf.empty() || !f64.fine_slab.empty()) {
                f64 = {};
            }
        } else {
            if (!f32.M_slab.empty() || !f32.L_slab.empty() || !f32.up_gf.empty() || !f32.fine_slab.empty()) {
                f32 = {};
            }
        }
    }
};

struct SharedExecWorkspace {
    mutable std::mutex mtx;
    mutable FmmExecWorkspace ws;
    SharedExecWorkspace() = default;
    SharedExecWorkspace(const SharedExecWorkspace&) {}
    SharedExecWorkspace& operator=(const SharedExecWorkspace&) { return *this; }
};

struct PwShiftSchedule {
    std::vector<PwChildParentShift> shifts;
    std::vector<int> level_begin;     // [n_levels] shifts at parent level lev
    std::vector<int> par_level_begin; // [n_levels] active parent slice for level lev
    std::vector<int> parent_pids;     // active parent boxes ordered by level
    std::vector<int> parent_ptr;      // [parent_pids.size() + 1] slice into `shifts`
    std::vector<int> cup_shift_ids;   // indices into `shifts` needing upsample (cg != pg)
    std::vector<int> cup_level_begin; // [n_levels] slice into cup_shift_ids per parent level
    std::vector<size_t> cup_shift_q_off; // per shift index: Q-offset in level cup_slab
    std::vector<size_t> shift_offsets;   // [n_unique + 1]
    std::vector<c64> tables_f64;
    std::vector<c32> tables_f32;
};

struct FmmTreeAux {
    int table_lmax = 0;
    int max_p = 0;
    c64 k_tilde;
    DeviceMode device_mode = DeviceMode::Auto;
    bool use_gpu_near = false;
    ClusterSpec cluster_copy;

    std::vector<double> box_r_eff;

    std::vector<double> shift_unique_r;
    std::vector<double> shift_unique_ct;
    std::vector<double> shift_d_f64;
    std::vector<float> shift_d_f32;
    std::vector<c64> shift_jax_f64;
    std::vector<c32> shift_jax_f32;

    std::vector<TreeShiftRef> p2m_shift;
    std::vector<TreeShiftRef> m2m_shift;
    std::vector<TreeShiftRef> l2l_shift;
    std::vector<TreeShiftRef> l2p_shift;

    std::vector<int> sph_pair_indices;    // [n_sph] indices into plan.m2l_pairs
    std::vector<int> m2l_fwd_ptr;
    std::vector<int> m2l_fwd_pair_idx;    // indices into plan.m2l_pairs
    std::vector<int> m2l_fwd_sph_idx;     // indices into sph_pair_indices (0..n_sph-1)
    std::vector<int> m2l_rev_ptr;
    std::vector<int> m2l_rev_pair_idx;    // indices into plan.m2l_pairs
    std::vector<int> m2l_rev_sph_idx;     // indices into sph_pair_indices (0..n_sph-1)

    std::vector<float> m2l_d_f32;
    std::vector<c32> m2l_gax_f32;

    std::vector<int> leaf_boxes;
    bool has_sph = false;
    double max_sph_r_eff = 0.0;
    std::vector<uint8_t> sph_src_box;
    std::vector<uint8_t> sph_tgt_box;

    // High-frequency Rokhlin plane-wave tree data
    bool has_pw = false;
    std::vector<double> rel_x, rel_y, rel_z;
    std::vector<PwPairInfo> pw_pairs;
    std::vector<int> box_pw_grid;
    std::vector<PwLevelGrid> pw_grids;
    std::vector<PwInterp> pw_interps;
    std::vector<int> interp_lookup;
    std::vector<uint8_t> pw_src_box;
    std::vector<uint8_t> pw_tgt_box;
    std::vector<size_t> pw_M_off;
    std::vector<size_t> pw_L_off;
    size_t pw_M_tot = 0;
    size_t pw_L_tot = 0;
    std::vector<std::vector<c64>> pw_t_coeff_by_r;
    std::vector<PwGridM2L> pw_grid_m2l;
    std::vector<int> atom_pw_leaf; // [n_atoms] leaf box if pw active, else -1
    PwShiftSchedule pw_m2m;
    PwShiftSchedule pw_l2l;
    SharedExecWorkspace exec_ws;
};

struct FmmAuxKey {
    const FmmPlan* ptr = nullptr;
    int n_atoms = 0;
    int n_boxes = 0;
    int max_p = 0;
    int n_m2l = 0;
    double kr = 0.0;
    double ki = 0.0;
    double root_cx = 0.0;
    double root_half = 0.0;

    bool operator==(const FmmAuxKey& o) const noexcept {
        return ptr == o.ptr && n_atoms == o.n_atoms && n_boxes == o.n_boxes &&
               max_p == o.max_p && n_m2l == o.n_m2l && kr == o.kr && ki == o.ki &&
               root_cx == o.root_cx && root_half == o.root_half;
    }
};

template <typename TComplex, typename TScalar>
inline void build_pw_shift_vec(const PwLevelGrid& g,
                               double dx,
                               double dy,
                               double dz,
                               c64 k_t,
                               int sgn,
                               TComplex* out_w) noexcept {
    int half_th = g.n_th >> 1;
    int n_ph = g.n_ph;
    int n_th = g.n_th;
    double k_r = k_t.real(), k_i = k_t.imag();
    double sgn_d = static_cast<double>(sgn);

    std::vector<double> a_ip(n_th), ztr(half_th), zti(half_th), zbr(half_th), zbi(half_th);
    for (int ip = 0; ip < n_th; ++ip) a_ip[ip] = g.cph[ip] * dx + g.sph[ip] * dy;
    for (int it = 0; it < half_th; ++it) {
        double bz = g.ct[it] * dz;
        double ang = sgn_d * k_r * bz;
        double ep = (k_i != 0.0) ? std::exp(-sgn_d * k_i * bz) : 1.0;
        double em = (k_i != 0.0) ? (1.0 / ep) : 1.0;
        double cs = std::cos(ang), sn = std::sin(ang);
        ztr[it] = ep * cs;  zti[it] = ep * sn;
        zbr[it] = em * cs;  zbi[it] = -em * sn;
    }
    for (int it = 0; it < half_th; ++it) {
        double sth = g.sth[it];
        int it2 = n_th - 1 - it;
        double ztr_v = ztr[it], zti_v = zti[it], zbr_v = zbr[it], zbi_v = zbi[it];
        for (int ip = 0; ip < n_th; ++ip) {
            double sa = sth * a_ip[ip];
            double ang = sgn_d * k_r * sa;
            double ep = (k_i != 0.0) ? std::exp(-sgn_d * k_i * sa) : 1.0;
            double em = (k_i != 0.0) ? (1.0 / ep) : 1.0;
            double cs = std::cos(ang), sn = std::sin(ang);
            double upr = ep * cs, upi = ep * sn;
            double unr = em * cs, uni = -em * sn;
            int ip2 = ip + n_th;
            out_w[static_cast<size_t>(it)  * n_ph + ip ] = TComplex(static_cast<TScalar>(upr * ztr_v - upi * zti_v), static_cast<TScalar>(upr * zti_v + upi * ztr_v));
            out_w[static_cast<size_t>(it)  * n_ph + ip2] = TComplex(static_cast<TScalar>(unr * ztr_v - uni * zti_v), static_cast<TScalar>(unr * zti_v + uni * ztr_v));
            out_w[static_cast<size_t>(it2) * n_ph + ip ] = TComplex(static_cast<TScalar>(upr * zbr_v - upi * zbi_v), static_cast<TScalar>(upr * zbi_v + upi * zbr_v));
            out_w[static_cast<size_t>(it2) * n_ph + ip2] = TComplex(static_cast<TScalar>(unr * zbr_v - uni * zbi_v), static_cast<TScalar>(unr * zbi_v + uni * zbr_v));
        }
    }
}

template <typename TComplex, typename TScalar>
inline const TComplex* pw_schedule_tables(const PwShiftSchedule& sched) noexcept {
    if constexpr (std::is_same_v<TComplex, c32>) return sched.tables_f32.data();
    else return sched.tables_f64.data();
}

void build_pw_shift_schedule(const FmmPlan& plan,
                             const FmmTreeAux& aux,
                             const std::vector<uint8_t>& active_box,
                             int sgn,
                             PwShiftSchedule& sched) {
    int n_levels = plan.n_levels;
    int n_grids = static_cast<int>(aux.pw_grids.size());
    sched = PwShiftSchedule{};
    sched.level_begin.assign(std::max(1, n_levels), 0);
    sched.par_level_begin.assign(std::max(1, n_levels), 0);
    sched.cup_level_begin.assign(std::max(1, n_levels), 0);

    struct ShiftKey {
        int pg;
        long long qx, qy, qz;
        bool operator==(const ShiftKey& o) const noexcept {
            return pg == o.pg && qx == o.qx && qy == o.qy && qz == o.qz;
        }
    };
    struct ShiftHash {
        size_t operator()(const ShiftKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.pg) * 1000003ULL;
            h ^= static_cast<size_t>(k.qx) * 11400714819323198485ULL;
            h ^= static_cast<size_t>(k.qy) * 14029467366897019727ULL;
            h ^= static_cast<size_t>(k.qz) * 9650029242287828579ULL;
            return h;
        }
    };
    struct UniqueDef {
        int pg;
        double dx, dy, dz;
    };
    std::unordered_map<ShiftKey, int, ShiftHash> key_to_id;
    std::vector<UniqueDef> uniq;

    sched.parent_ptr.push_back(0);
    for (int lev = 0; lev + 1 < n_levels; ++lev) {
        sched.level_begin[lev] = static_cast<int>(sched.shifts.size());
        sched.par_level_begin[lev] = static_cast<int>(sched.parent_pids.size());
        sched.cup_level_begin[lev] = static_cast<int>(sched.cup_shift_ids.size());

        size_t lev_cup_q = 0;
        int b0 = plan.level_box_begin[lev];
        int b1 = plan.level_box_begin[lev + 1];
        for (int pid = b0; pid < b1; ++pid) {
            if (!active_box[pid]) continue;
            int pg = aux.box_pw_grid[pid];
            if (pg < 0) continue;
            const PwLevelGrid& Gp = aux.pw_grids[pg];
            int p_start = static_cast<int>(sched.shifts.size());
            for (int oct = 0; oct < 8; ++oct) {
                int cid = plan.boxes[pid].children[oct];
                if (cid < 0 || !active_box[cid]) continue;
                int cg = aux.box_pw_grid[cid];
                if (cg < 0) continue;
                int interp_idx = (cg == pg) ? -1 : aux.interp_lookup[static_cast<size_t>(cg) * n_grids + pg];
                double dx = plan.boxes[cid].cx - plan.boxes[pid].cx;
                double dy = plan.boxes[cid].cy - plan.boxes[pid].cy;
                double dz = plan.boxes[cid].cz - plan.boxes[pid].cz;
                ShiftKey sk{pg,
                            static_cast<long long>(std::llround(dx * 1e6)),
                            static_cast<long long>(std::llround(dy * 1e6)),
                            static_cast<long long>(std::llround(dz * 1e6))};
                auto [it, inserted] = key_to_id.emplace(sk, static_cast<int>(uniq.size()));
                if (inserted) uniq.push_back({pg, dx, dy, dz});
                int shift_idx = it->second;

                int s_id = static_cast<int>(sched.shifts.size());
                if (interp_idx >= 0) {
                    sched.cup_shift_ids.push_back(s_id);
                    sched.cup_shift_q_off.push_back(lev_cup_q);
                    lev_cup_q += static_cast<size_t>(Gp.Q);
                } else {
                    sched.cup_shift_q_off.push_back(0);
                }

                PwChildParentShift entry;
                entry.level = lev;
                entry.parent_box = pid;
                entry.child_box = cid;
                entry.parent_grid = pg;
                entry.child_grid = cg;
                entry.interp_idx = interp_idx;
                entry.shift_table_idx = shift_idx;
                sched.shifts.push_back(entry);
            }
            if (static_cast<int>(sched.shifts.size()) > p_start) {
                sched.parent_pids.push_back(pid);
                sched.parent_ptr.push_back(static_cast<int>(sched.shifts.size()));
            }
        }
    }
    if (n_levels > 0) {
        sched.level_begin[n_levels - 1] = static_cast<int>(sched.shifts.size());
        sched.par_level_begin[n_levels - 1] = static_cast<int>(sched.parent_pids.size());
        sched.cup_level_begin[n_levels - 1] = static_cast<int>(sched.cup_shift_ids.size());
    }

    int n_u = static_cast<int>(uniq.size());
    sched.shift_offsets.assign(n_u + 1, 0);
    for (int i = 0; i < n_u; ++i) {
        sched.shift_offsets[i + 1] = sched.shift_offsets[i] + static_cast<size_t>(aux.pw_grids[uniq[i].pg].Q);
    }
    size_t tot_tab = sched.shift_offsets.back();
    sched.tables_f64.resize(tot_tab);
    sched.tables_f32.resize(tot_tab);
    parallel_for(0, n_u, [&](int i) {
        const auto& u = uniq[i];
        const PwLevelGrid& Gp = aux.pw_grids[u.pg];
        c64* dst64 = sched.tables_f64.data() + sched.shift_offsets[i];
        build_pw_shift_vec<c64, double>(Gp, u.dx, u.dy, u.dz, plan.k_tilde, sgn, dst64);
        c32* dst32 = sched.tables_f32.data() + sched.shift_offsets[i];
        for (int iq = 0; iq < Gp.Q; ++iq) {
            dst32[iq] = c32(static_cast<float>(dst64[iq].real()), static_cast<float>(dst64[iq].imag()));
        }
    }, 1);
}

std::shared_ptr<const FmmTreeAux> build_tree_aux(const FmmPlan& plan,
                                               const ClusterSpec& cluster,
                                               const std::vector<int>& pair_pw_order,
                                               DeviceMode device_mode = DeviceMode::Auto) {
    auto aux = std::make_shared<FmmTreeAux>();
    aux->device_mode = device_mode;
    aux->use_gpu_near = (device_mode == DeviceMode::GPU);
    aux->cluster_copy = cluster;
    int n_atoms = plan.n_atoms;
    int n_boxes = static_cast<int>(plan.boxes.size());
    int t_lmax = std::max(plan.max_lmax, plan.max_p);
    aux->table_lmax = t_lmax;
    aux->max_p = plan.max_p;
    aux->k_tilde = plan.k_tilde;

    aux->box_r_eff.assign(n_boxes, 0.0);
    for (int bid = 0; bid < n_boxes; ++bid) {
        const auto& bx = plan.boxes[bid];
        double r2_max = 0.0;
        for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
            int a = plan.perm_atoms[idx];
            double dx = cluster.atoms[a].x - bx.cx;
            double dy = cluster.atoms[a].y - bx.cy;
            double dz = cluster.atoms[a].z - bx.cz;
            r2_max = std::max(r2_max, dx * dx + dy * dy + dz * dz);
        }
        aux->box_r_eff[bid] = std::sqrt(r2_max);
    }

    int n_m2l = static_cast<int>(plan.m2l_pairs.size());
    std::vector<int> sph_pairs;
    sph_pairs.reserve(n_m2l);
    aux->sph_src_box.assign(n_boxes, 0);
    aux->sph_tgt_box.assign(n_boxes, 0);
    aux->pw_src_box.assign(n_boxes, 0);
    aux->pw_tgt_box.assign(n_boxes, 0);

    for (int i = 0; i < n_m2l; ++i) {
        const auto& mp = plan.m2l_pairs[i];
        int pwo = (i < static_cast<int>(pair_pw_order.size())) ? pair_pw_order[i] : 0;
        if (pwo > 0) {
            aux->has_pw = true;
            aux->pw_tgt_box[mp.target_box] = 1;
            aux->pw_src_box[mp.source_box] = 1;
        } else {
            aux->has_sph = true;
            sph_pairs.push_back(i);
            aux->sph_tgt_box[mp.target_box] = 1;
            aux->sph_src_box[mp.source_box] = 1;
        }
    }

    for (int bid = 0; bid < n_boxes; ++bid) {
        const FmmBox& bx = plan.boxes[bid];
        bool is_leaf = true;
        for (int oct = 0; oct < 8; ++oct) {
            if (bx.children[oct] >= 0) { is_leaf = false; break; }
        }
        if (is_leaf) aux->leaf_boxes.push_back(bid);
        if (bx.parent >= 0) {
            if (aux->sph_src_box[bx.parent]) aux->sph_src_box[bid] = 1;
            if (aux->sph_tgt_box[bx.parent]) aux->sph_tgt_box[bid] = 1;
            if (aux->pw_src_box[bx.parent]) aux->pw_src_box[bid] = 1;
            if (aux->pw_tgt_box[bx.parent]) aux->pw_tgt_box[bid] = 1;
        }
    }
    std::sort(aux->leaf_boxes.begin(), aux->leaf_boxes.end(), [&](int a, int b) {
        return (plan.boxes[a].atom_end - plan.boxes[a].atom_begin) >
               (plan.boxes[b].atom_end - plan.boxes[b].atom_begin);
    });

    aux->rel_x.assign(n_atoms, 0.0);
    aux->rel_y.assign(n_atoms, 0.0);
    aux->rel_z.assign(n_atoms, 0.0);
    aux->atom_pw_leaf.assign(n_atoms, -1);
    for (int bid : aux->leaf_boxes) {
        const auto& bx = plan.boxes[bid];
        bool act = aux->has_pw && (aux->pw_src_box[bid] || aux->pw_tgt_box[bid]);
        for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
            int a = plan.perm_atoms[idx];
            aux->rel_x[a] = cluster.atoms[a].x - bx.cx;
            aux->rel_y[a] = cluster.atoms[a].y - bx.cy;
            aux->rel_z[a] = cluster.atoms[a].z - bx.cz;
            if (act) aux->atom_pw_leaf[a] = bid;
        }
    }

    if (aux->has_sph) {
        double max_sr = 0.0;
        for (int bid = 0; bid < n_boxes; ++bid) {
            if (!aux->sph_src_box[bid] && !aux->sph_tgt_box[bid]) continue;
            const auto& bx = plan.boxes[bid];
            for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
                int a = plan.perm_atoms[idx];
                double dx = cluster.atoms[a].x - bx.cx;
                double dy = cluster.atoms[a].y - bx.cy;
                double dz = cluster.atoms[a].z - bx.cz;
                max_sr = std::max(max_sr, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
        }
        aux->max_sph_r_eff = max_sr;
        std::vector<double> raw_r, raw_ct;
        raw_r.reserve(static_cast<size_t>(2) * (n_atoms + n_boxes));
        raw_ct.reserve(static_cast<size_t>(2) * (n_atoms + n_boxes));

        aux->p2m_shift.resize(n_atoms);
        aux->l2p_shift.resize(n_atoms);
        aux->m2m_shift.resize(n_boxes);
        aux->l2l_shift.resize(n_boxes);

        auto push_vec = [&](double dx, double dy, double dz, TreeShiftRef& ref) {
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            double ct = (r > 1e-12) ? std::clamp(dz / r, -1.0, 1.0) : 1.0;
            double phi = (r > 1e-12) ? std::atan2(dy, dx) : 0.0;
            ref.r_idx = static_cast<int>(raw_r.size());
            ref.th_idx = static_cast<int>(raw_ct.size());
            ref.phi = phi;
            raw_r.push_back(r);
            raw_ct.push_back(ct);
        };

        for (int bid = 0; bid < n_boxes; ++bid) {
            const FmmBox& bx = plan.boxes[bid];
            bool is_leaf = true;
            for (int oct = 0; oct < 8; ++oct) {
                if (bx.children[oct] >= 0) { is_leaf = false; break; }
            }
            if (is_leaf) {
                for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
                    int a = plan.perm_atoms[idx];
                    double ax = cluster.atoms[a].x, ay = cluster.atoms[a].y, az = cluster.atoms[a].z;
                    push_vec(bx.cx - ax, bx.cy - ay, bx.cz - az, aux->p2m_shift[a]);
                    push_vec(ax - bx.cx, ay - bx.cy, az - bx.cz, aux->l2p_shift[a]);
                }
            }
            if (bx.parent >= 0) {
                const FmmBox& par = plan.boxes[bx.parent];
                push_vec(par.cx - bx.cx, par.cy - bx.cy, par.cz - bx.cz, aux->m2m_shift[bid]);
                push_vec(bx.cx - par.cx, bx.cy - par.cy, bx.cz - par.cz, aux->l2l_shift[bid]);
            }
        }

        std::vector<int> r_map, ct_map;
        deduplicate_fmm_values(raw_r, true, 1e-8, r_map, aux->shift_unique_r);
        deduplicate_fmm_values(raw_ct, true, 1e-8, ct_map, aux->shift_unique_ct);

        auto remap = [&](TreeShiftRef& ref) {
            ref.r_idx = r_map[ref.r_idx];
            ref.th_idx = ct_map[ref.th_idx];
        };
        for (int a = 0; a < n_atoms; ++a) { remap(aux->p2m_shift[a]); remap(aux->l2p_shift[a]); }
        for (int bid = 0; bid < n_boxes; ++bid) {
            if (plan.boxes[bid].parent >= 0) { remap(aux->m2m_shift[bid]); remap(aux->l2l_shift[bid]); }
        }

        compute_fmm_d_tables(t_lmax, aux->shift_unique_ct, aux->shift_d_f64, &aux->shift_d_f32);
        compute_axial_tables(t_lmax, plan.k_tilde, aux->shift_unique_r, true,
                             aux->shift_jax_f64, &aux->shift_jax_f32);

        int n_sph = static_cast<int>(sph_pairs.size());
        aux->sph_pair_indices = sph_pairs;
        aux->m2l_fwd_ptr.assign(n_boxes + 1, 0);
        aux->m2l_rev_ptr.assign(n_boxes + 1, 0);
        for (int i : sph_pairs) {
            aux->m2l_fwd_ptr[plan.m2l_pairs[i].target_box + 1]++;
            aux->m2l_rev_ptr[plan.m2l_pairs[i].source_box + 1]++;
        }
        for (int b = 0; b < n_boxes; ++b) {
            aux->m2l_fwd_ptr[b + 1] += aux->m2l_fwd_ptr[b];
            aux->m2l_rev_ptr[b + 1] += aux->m2l_rev_ptr[b];
        }
        aux->m2l_fwd_pair_idx.resize(n_sph);
        aux->m2l_rev_pair_idx.resize(n_sph);
        aux->m2l_fwd_sph_idx.resize(n_sph);
        aux->m2l_rev_sph_idx.resize(n_sph);
        std::vector<int> c_fwd = aux->m2l_fwd_ptr;
        std::vector<int> c_rev = aux->m2l_rev_ptr;
        for (int k = 0; k < n_sph; ++k) {
            int i = sph_pairs[k];
            int fpos = c_fwd[plan.m2l_pairs[i].target_box]++;
            int rpos = c_rev[plan.m2l_pairs[i].source_box]++;
            aux->m2l_fwd_pair_idx[fpos] = i;
            aux->m2l_rev_pair_idx[rpos] = i;
            aux->m2l_fwd_sph_idx[fpos] = k;
            aux->m2l_rev_sph_idx[rpos] = k;
        }

        aux->m2l_d_f32.resize(plan.m2l_d_tables_f64.size());
        for (size_t i = 0; i < plan.m2l_d_tables_f64.size(); ++i) {
            aux->m2l_d_f32[i] = static_cast<float>(plan.m2l_d_tables_f64[i]);
        }
        aux->m2l_gax_f32.resize(plan.m2l_gax_tables_f64.size());
        for (size_t i = 0; i < plan.m2l_gax_tables_f64.size(); ++i) {
            aux->m2l_gax_f32[i] = c32(static_cast<float>(plan.m2l_gax_tables_f64[i].real()),
                                      static_cast<float>(plan.m2l_gax_tables_f64[i].imag()));
        }
    }

    if (aux->has_pw) {
        std::vector<int> level_L(plan.n_levels, 0);
        std::vector<uint8_t> level_active(plan.n_levels, 0);
        for (int i = 0; i < n_m2l; ++i) {
            int pwo = (i < static_cast<int>(pair_pw_order.size())) ? pair_pw_order[i] : 0;
            if (pwo <= 0) continue;
            const auto& mp = plan.m2l_pairs[i];
            int lev_a = plan.boxes[mp.target_box].level;
            int lev_b = plan.boxes[mp.source_box].level;
            int coarse_lev = std::min(lev_a, lev_b);
            level_L[coarse_lev] = std::max(level_L[coarse_lev], pwo);
        }
        double k_r = std::abs(plan.k_tilde.real());
        double alpha_leaf = std::max(2.0, 0.25 * static_cast<double>(plan.max_p));
        for (int bid = 0; bid < n_boxes; ++bid) {
            if (!aux->pw_src_box[bid] && !aux->pw_tgt_box[bid]) continue;
            int lev = plan.boxes[bid].level;
            level_active[lev] = 1;
            if (level_L[lev] == 0) {
                double max_r2 = 0.0;
                const auto& bx = plan.boxes[bid];
                for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
                    int a = plan.perm_atoms[idx];
                    double dx = cluster.atoms[a].x - bx.cx;
                    double dy = cluster.atoms[a].y - bx.cy;
                    double dz = cluster.atoms[a].z - bx.cz;
                    max_r2 = std::max(max_r2, dx * dx + dy * dy + dz * dz);
                }
                double rb = std::sqrt(max_r2);
                double xe = k_r * rb + static_cast<double>(plan.max_lmax);
                int L_b = std::max(plan.max_lmax + 4,
                                   static_cast<int>(std::ceil(xe + alpha_leaf * std::cbrt(std::max(1.0, xe)))));
                level_L[lev] = std::max(level_L[lev], L_b);
            }
        }
        for (int lev = plan.n_levels - 2; lev >= 0; --lev) {
            if (level_active[lev]) {
                level_L[lev] = std::max(level_L[lev], level_L[lev + 1]);
            }
        }

        std::vector<int> level_to_grid(plan.n_levels, -1);
        for (int lev = plan.n_levels - 1; lev >= 0; --lev) {
            if (level_L[lev] <= 0) continue;
            int found = -1;
            for (int gi = 0; gi < static_cast<int>(aux->pw_grids.size()); ++gi) {
                if (aux->pw_grids[gi].L == level_L[lev]) { found = gi; break; }
            }
            if (found < 0) {
                found = static_cast<int>(aux->pw_grids.size());
                aux->pw_grids.push_back(build_pw_level_grid(lev, level_L[lev], plan.max_lmax));
            }
            level_to_grid[lev] = found;
        }

        aux->box_pw_grid.assign(n_boxes, -1);
        for (int bid = 0; bid < n_boxes; ++bid) {
            if (aux->pw_src_box[bid] || aux->pw_tgt_box[bid]) {
                aux->box_pw_grid[bid] = level_to_grid[plan.boxes[bid].level];
            }
        }

        int n_grids = static_cast<int>(aux->pw_grids.size());
        aux->interp_lookup.assign(static_cast<size_t>(n_grids) * n_grids, -1);
        auto ensure_interp = [&](int cg, int fg) {
            if (cg < 0 || fg < 0 || cg == fg) return;
            if (aux->pw_grids[cg].L >= aux->pw_grids[fg].L) return;
            size_t key = static_cast<size_t>(cg) * n_grids + fg;
            if (aux->interp_lookup[key] >= 0) return;
            int idx = static_cast<int>(aux->pw_interps.size());
            aux->pw_interps.push_back(build_pw_interp(aux->pw_grids[cg], aux->pw_grids[fg], cg, fg));
            aux->interp_lookup[key] = idx;
        };

        for (int bid = 0; bid < n_boxes; ++bid) {
            int par = plan.boxes[bid].parent;
            if (par >= 0 && (aux->pw_src_box[bid] || aux->pw_tgt_box[bid])) {
                ensure_interp(aux->box_pw_grid[bid], aux->box_pw_grid[par]);
            }
        }

        aux->pw_M_off.assign(n_boxes, 0);
        aux->pw_L_off.assign(n_boxes, 0);
        aux->pw_M_tot = 0;
        aux->pw_L_tot = 0;
        for (int bid = 0; bid < n_boxes; ++bid) {
            int gi = aux->box_pw_grid[bid];
            if (gi < 0) continue;
            size_t sz = static_cast<size_t>(aux->pw_grids[gi].Q);
            if (aux->pw_src_box[bid]) { aux->pw_M_off[bid] = aux->pw_M_tot; aux->pw_M_tot += sz; }
            if (aux->pw_tgt_box[bid]) { aux->pw_L_off[bid] = aux->pw_L_tot; aux->pw_L_tot += sz; }
        }

        int n_ur = static_cast<int>(plan.m2l_unique_r.size());
        std::vector<int> max_L_r(n_ur, -1);
        aux->pw_grid_m2l.resize(n_grids);
        for (int gf = 0; gf < n_grids; ++gf) aux->pw_grid_m2l[gf].g_id = gf;

        struct VecKey {
            int r_id;
            long long qx, qy, qz;
            bool operator==(const VecKey& o) const noexcept {
                return r_id == o.r_id && qx == o.qx && qy == o.qy && qz == o.qz;
            }
        };
        struct VecHash {
            size_t operator()(const VecKey& k) const noexcept {
                size_t h = static_cast<size_t>(k.r_id) * 2654435761ULL;
                h ^= static_cast<size_t>(k.qx) * 11400714819323198485ULL;
                h ^= static_cast<size_t>(k.qy) * 14029467366897019727ULL + 0x9e3779b9;
                h ^= static_cast<size_t>(k.qz) * 9650029242287828579ULL;
                return h;
            }
        };
        std::vector<std::unordered_map<VecKey, int, VecHash>> tg_maps(n_grids);

        for (int i = 0; i < n_m2l; ++i) {
            int pwo = (i < static_cast<int>(pair_pw_order.size())) ? pair_pw_order[i] : 0;
            if (pwo <= 0) continue;
            const auto& mp = plan.m2l_pairs[i];
            int aid = mp.target_box, bid = mp.source_box;
            int ga = aux->box_pw_grid[aid];
            int gb = aux->box_pw_grid[bid];
            int g_fine = (aux->pw_grids[ga].L >= aux->pw_grids[gb].L) ? ga : gb;
            int g_coarse = (ga == g_fine) ? gb : ga;
            ensure_interp(g_coarse, g_fine);
            int L_eff = std::min(pwo, aux->pw_grids[g_fine].L);
            max_L_r[mp.r_id] = std::max(max_L_r[mp.r_id], L_eff);

            const FmmBox& A = plan.boxes[aid];
            const FmmBox& B = plan.boxes[bid];
            double ux = (A.cx - B.cx) / mp.r_ab;
            double uy = (A.cy - B.cy) / mp.r_ab;
            double uz = (A.cz - B.cz) / mp.r_ab;
            int8_t sgn = 1;
            if (std::abs(ux) > 1e-10) sgn = (ux < 0.0) ? -1 : 1;
            else if (std::abs(uy) > 1e-10) sgn = (uy < 0.0) ? -1 : 1;
            else if (uz < 0.0) sgn = -1;
            double cx = sgn * ux, cy = sgn * uy, cz = sgn * uz;
            VecKey vk{mp.r_id,
                      static_cast<long long>(std::llround(cx * 1e7)),
                      static_cast<long long>(std::llround(cy * 1e7)),
                      static_cast<long long>(std::llround(cz * 1e7))};
            auto& gm = aux->pw_grid_m2l[g_fine];
            auto& tmap = tg_maps[g_fine];
            auto [it, inserted] = tmap.emplace(vk, static_cast<int>(gm.tgroups.size()));
            if (inserted) {
                gm.tgroups.push_back({mp.r_id, cx, cy, cz, -1, -1});
            }
            int tg_id = it->second;
            if (sgn > 0) gm.tgroups[tg_id].L_pos = std::max(gm.tgroups[tg_id].L_pos, L_eff);
            else         gm.tgroups[tg_id].L_neg = std::max(gm.tgroups[tg_id].L_neg, L_eff);
            gm.pairs.push_back({aid, bid, tg_id, sgn});
        }

        // Build per-grid Forward & Transpose target/source CSR sorted by pair count descending
        for (int gf = 0; gf < n_grids; ++gf) {
            auto& gm = aux->pw_grid_m2l[gf];
            int np = static_cast<int>(gm.pairs.size());
            if (np == 0) continue;
            std::vector<int> f_cnt(n_boxes, 0), r_cnt(n_boxes, 0);
            for (int k = 0; k < np; ++k) {
                f_cnt[gm.pairs[k].target_box]++;
                r_cnt[gm.pairs[k].source_box]++;
            }
            std::vector<int> box_to_f(n_boxes, -1), box_to_r(n_boxes, -1);
            for (int b = 0; b < n_boxes; ++b) {
                if (f_cnt[b] > 0) gm.fwd_boxes.push_back(b);
                if (r_cnt[b] > 0) gm.rev_boxes.push_back(b);
            }
            std::sort(gm.fwd_boxes.begin(), gm.fwd_boxes.end(), [&](int a, int b) { return f_cnt[a] > f_cnt[b]; });
            std::sort(gm.rev_boxes.begin(), gm.rev_boxes.end(), [&](int a, int b) { return r_cnt[a] > r_cnt[b]; });
            for (size_t i = 0; i < gm.fwd_boxes.size(); ++i) box_to_f[gm.fwd_boxes[i]] = static_cast<int>(i);
            for (size_t i = 0; i < gm.rev_boxes.size(); ++i) box_to_r[gm.rev_boxes[i]] = static_cast<int>(i);

            gm.fwd_ptr.assign(gm.fwd_boxes.size() + 1, 0);
            for (size_t i = 0; i < gm.fwd_boxes.size(); ++i) gm.fwd_ptr[i + 1] = gm.fwd_ptr[i] + f_cnt[gm.fwd_boxes[i]];
            gm.rev_ptr.assign(gm.rev_boxes.size() + 1, 0);
            for (size_t i = 0; i < gm.rev_boxes.size(); ++i) gm.rev_ptr[i + 1] = gm.rev_ptr[i] + r_cnt[gm.rev_boxes[i]];

            gm.fwd_idx.resize(np);
            gm.rev_idx.resize(np);
            std::vector<int> pf = gm.fwd_ptr, pr = gm.rev_ptr;
            for (int k = 0; k < np; ++k) {
                gm.fwd_idx[pf[box_to_f[gm.pairs[k].target_box]]++] = k;
                gm.rev_idx[pr[box_to_r[gm.pairs[k].source_box]]++] = k;
            }
        }

        aux->pw_t_coeff_by_r.resize(n_ur);
        parallel_for(0, n_ur, [&](int ir) {
            int Lm = max_L_r[ir];
            if (Lm < 0) return;
            std::vector<c64> hbuf(Lm + 1);
            math::sph_hankel1_array(Lm, plan.k_tilde * plan.m2l_unique_r[ir], hbuf.data());
            aux->pw_t_coeff_by_r[ir].resize(Lm + 1);
            for (int nu = 0; nu <= Lm; ++nu) {
                aux->pw_t_coeff_by_r[ir][nu] = static_cast<double>(2 * nu + 1) * math::pow_i(nu) * hbuf[nu];
            }
        }, 2);

        // Precompute M2M (sgn = -1) & L2L (sgn = +1) child-parent shift schedules & diagonal tables
        build_pw_shift_schedule(plan, *aux, aux->pw_src_box, -1, aux->pw_m2m);
        build_pw_shift_schedule(plan, *aux, aux->pw_tgt_box, +1, aux->pw_l2l);

        // Pre-evaluate full-strip plane-wave translation tables T_pw [2 * n_tg * Q] within bounded RAM
        // (overflow-safe size accumulation; falls back cleanly to chunked strip evaluation when over cap).
        constexpr size_t kMaxTpwF32Bytes = 256ULL * 1024ULL * 1024ULL;
        constexpr size_t kMaxTpwF64Bytes = 192ULL * 1024ULL * 1024ULL;
        size_t total_tpw_elems = 0;
        bool tpw_overflow = false;
        for (int gf = 0; gf < n_grids; ++gf) {
            const auto& gm = aux->pw_grid_m2l[gf];
            if (!gm.pairs.empty()) {
                size_t n_tg_sz = gm.tgroups.size();
                size_t q_sz = static_cast<size_t>(aux->pw_grids[gf].Q);
                if (q_sz > 0 && n_tg_sz > (std::numeric_limits<size_t>::max() / 2) / q_sz) {
                    tpw_overflow = true;
                    break;
                }
                size_t add = 2ULL * n_tg_sz * q_sz;
                if (total_tpw_elems > std::numeric_limits<size_t>::max() - add) {
                    tpw_overflow = true;
                    break;
                }
                total_tpw_elems += add;
            }
        }
        const bool keep_tpw_f32 = (!tpw_overflow && total_tpw_elems > 0 &&
                                   total_tpw_elems <= kMaxTpwF32Bytes / sizeof(c32));
        const bool keep_tpw_f64 = (!tpw_overflow && total_tpw_elems > 0 &&
                                   total_tpw_elems <= kMaxTpwF64Bytes / sizeof(c64));
        if (keep_tpw_f32) {
            for (int gf = 0; gf < n_grids; ++gf) {
                auto& gm = aux->pw_grid_m2l[gf];
                if (gm.pairs.empty()) continue;
                const PwLevelGrid& Gf = aux->pw_grids[gf];
                int n_tg = static_cast<int>(gm.tgroups.size());
                int Q = Gf.Q;
                gm.has_T_pw = true;
                gm.T_pw_f32.assign(static_cast<size_t>(2) * n_tg * Q, c32(0.0f, 0.0f));
                if (keep_tpw_f64) {
                    gm.has_T_pw_f64 = true;
                    gm.T_pw_f64.assign(static_cast<size_t>(2) * n_tg * Q, c64(0.0, 0.0));
                    parallel_for(0, n_tg, [&](int tg) {
                        const auto& g = gm.tgroups[tg];
                        c64* Tp64 = gm.T_pw_f64.data() + static_cast<size_t>(2 * tg) * Q;
                        c64* Tn64 = gm.T_pw_f64.data() + static_cast<size_t>(2 * tg + 1) * Q;
                        eval_pw_translation_strip<c64>(Gf, 0, Q, g.dx, g.dy, g.dz,
                                                       aux->pw_t_coeff_by_r[g.r_id].data(),
                                                       g.L_pos, g.L_neg, Tp64, Tn64);
                        c32* dst32 = gm.T_pw_f32.data() + static_cast<size_t>(2 * tg) * Q;
                        const c64* src64 = gm.T_pw_f64.data() + static_cast<size_t>(2 * tg) * Q;
                        size_t n_two = static_cast<size_t>(2) * Q;
                        for (size_t i = 0; i < n_two; ++i) {
                            dst32[i] = c32(static_cast<float>(src64[i].real()), static_cast<float>(src64[i].imag()));
                        }
                    }, 1);
                } else {
                    parallel_for(0, n_tg, [&](int tg) {
                        const auto& g = gm.tgroups[tg];
                        c32* Tp = gm.T_pw_f32.data() + static_cast<size_t>(2 * tg) * Q;
                        c32* Tn = gm.T_pw_f32.data() + static_cast<size_t>(2 * tg + 1) * Q;
                        eval_pw_translation_strip<c32>(Gf, 0, Q, g.dx, g.dy, g.dz,
                                                       aux->pw_t_coeff_by_r[g.r_id].data(),
                                                       g.L_pos, g.L_neg, Tp, Tn);
                    }, 1);
                }
            }
        }
    }

    return aux;
}

struct FmmAuxCacheEntry { FmmAuxKey key; std::shared_ptr<const FmmTreeAux> aux; };
struct FmmAuxRegistry {
    std::mutex mtx;
    std::list<FmmAuxCacheEntry> lst;
};
FmmAuxRegistry& fmm_aux_registry() {
    static FmmAuxRegistry* reg = new FmmAuxRegistry();
    return *reg;
}

FmmAuxKey make_fmm_aux_key(const FmmPlan& plan) {
    FmmAuxKey k;
    k.ptr = &plan;
    k.n_atoms = plan.n_atoms;
    k.n_boxes = static_cast<int>(plan.boxes.size());
    k.max_p = plan.max_p;
    k.n_m2l = static_cast<int>(plan.m2l_pairs.size());
    k.kr = plan.k_tilde.real();
    k.ki = plan.k_tilde.imag();
    k.root_cx = plan.boxes.empty() ? 0.0 : plan.boxes[0].cx;
    k.root_half = plan.boxes.empty() ? 0.0 : plan.boxes[0].half_size;
    return k;
}

void store_fmm_aux(const FmmPlan& plan, const ClusterSpec&, std::shared_ptr<const FmmTreeAux> aux) {
    auto& reg = fmm_aux_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto& lst = reg.lst;
    FmmAuxKey k = make_fmm_aux_key(plan);
    for (auto it = lst.begin(); it != lst.end(); ++it) {
        if (it->key.ptr == &plan) { it->key = k; it->aux = std::move(aux); lst.splice(lst.begin(), lst, it); return; }
    }
    lst.push_front({k, std::move(aux)});
    while (lst.size() > 1024) lst.pop_back();
}

std::shared_ptr<const FmmTreeAux> fetch_fmm_aux(const FmmPlan& plan) {
    auto& reg = fmm_aux_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto& lst = reg.lst;
    FmmAuxKey k = make_fmm_aux_key(plan);
    for (auto it = lst.begin(); it != lst.end(); ++it) {
        if (it->key == k) { lst.splice(lst.begin(), lst, it); return it->aux; }
    }
    return nullptr;
}

void erase_fmm_aux(const FmmPlan* ptr) noexcept {
    if (!ptr) return;
    auto& reg = fmm_aux_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto& lst = reg.lst;
    for (auto it = lst.begin(); it != lst.end(); ) {
        if (it->key.ptr == ptr) it = lst.erase(it);
        else ++it;
    }
}

void rekey_fmm_aux(const FmmPlan* old_ptr, const FmmPlan& new_plan) noexcept {
    if (!old_ptr || old_ptr == &new_plan) return;
    auto& reg = fmm_aux_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto& lst = reg.lst;
    for (auto it = lst.begin(); it != lst.end(); ++it) {
        if (it->key.ptr == old_ptr) {
            it->key = make_fmm_aux_key(new_plan);
            lst.splice(lst.begin(), lst, it);
            break;
        }
    }
}

std::shared_ptr<FmmTreeAux> refresh_tree_aux_energy(const FmmPlan& plan, const std::shared_ptr<const FmmTreeAux>& old) {
    auto aux = std::make_shared<FmmTreeAux>(*old);
    aux->k_tilde = plan.k_tilde;
    if (aux->has_sph) {
        compute_axial_tables(aux->table_lmax, plan.k_tilde, aux->shift_unique_r, true,
                             aux->shift_jax_f64, &aux->shift_jax_f32);
        aux->m2l_gax_f32.resize(plan.m2l_gax_tables_f64.size());
        for (size_t i = 0; i < plan.m2l_gax_tables_f64.size(); ++i) {
            aux->m2l_gax_f32[i] = c32(static_cast<float>(plan.m2l_gax_tables_f64[i].real()),
                                      static_cast<float>(plan.m2l_gax_tables_f64[i].imag()));
        }
    }
    return aux;
}

// ============================================================================
// Optimized 4-way Octant-Symmetric Plane-Wave Shift Kernels (FP32 & FP64)
// Computes exp(i * sgn * k_tilde * (s_{it,ip} . d)) with 4x fewer trig/exp calls!
// ============================================================================
template <typename TComplex, typename TScalar>
inline void apply_shift_mul(const PwLevelGrid& g,
                            double dx,
                            double dy,
                            double dz,
                            c64 k_t,
                            int sgn, // -1 for P2M/M2M, +1 for L2L/L2P
                            double post_scale,
                            int q,
                            const TComplex* in_qp,
                            TComplex* out_qp,
                            bool accumulate,
                            bool transpose_ip_it_out,
                            bool transpose_ip_it_in) noexcept {
    int half_th = g.n_th >> 1;
    int n_ph = g.n_ph;
    int n_th = g.n_th;
    double k_r = k_t.real(), k_i = k_t.imag();
    double sgn_d = static_cast<double>(sgn);

    thread_local std::vector<double> a_ip, ztr, zti, zbr, zbi;
    if (static_cast<int>(a_ip.size()) < n_th) a_ip.resize(n_th);
    if (static_cast<int>(ztr.size()) < half_th) {
        ztr.resize(half_th); zti.resize(half_th); zbr.resize(half_th); zbi.resize(half_th);
    }
    for (int ip = 0; ip < n_th; ++ip) {
        a_ip[ip] = g.cph[ip] * dx + g.sph[ip] * dy;
    }
    for (int it = 0; it < half_th; ++it) {
        double bz = g.ct[it] * dz;
        double ang = sgn_d * k_r * bz;
        double ep = (k_i != 0.0) ? std::exp(-sgn_d * k_i * bz) : 1.0;
        double em = (k_i != 0.0) ? (1.0 / ep) : 1.0;
        double cs = std::cos(ang), sn = std::sin(ang);
        ztr[it] = post_scale * ep * cs;
        zti[it] = post_scale * ep * sn;
        zbr[it] = post_scale * em * cs;
        zbi[it] = -post_scale * em * sn;
    }

    auto mul_pt = [&](int it, int ip, double sr, double si) noexcept {
        size_t in_idx = transpose_ip_it_in ? (static_cast<size_t>(ip) * n_th + it) * q
                                           : (static_cast<size_t>(it) * n_ph + ip) * q;
        size_t out_idx = transpose_ip_it_out ? (static_cast<size_t>(ip) * n_th + it) * q
                                             : (static_cast<size_t>(it) * n_ph + ip) * q;
        const TComplex w(static_cast<TScalar>(sr), static_cast<TScalar>(si));
        if (accumulate) apply_diag_shift_impl<true, TComplex, TScalar>(1, q, &w, in_qp + in_idx, out_qp + out_idx);
        else            apply_diag_shift_impl<false, TComplex, TScalar>(1, q, &w, in_qp + in_idx, out_qp + out_idx);
    };

    for (int it = 0; it < half_th; ++it) {
        double sth = g.sth[it];
        int it2 = n_th - 1 - it;
        double ztr_v = ztr[it], zti_v = zti[it];
        double zbr_v = zbr[it], zbi_v = zbi[it];
        for (int ip = 0; ip < n_th; ++ip) {
            double sa = sth * a_ip[ip];
            double ang = sgn_d * k_r * sa;
            double ep = (k_i != 0.0) ? std::exp(-sgn_d * k_i * sa) : 1.0;
            double em = (k_i != 0.0) ? (1.0 / ep) : 1.0;
            double cs = std::cos(ang), sn = std::sin(ang);
            double upr = ep * cs, upi = ep * sn;
            double unr = em * cs, uni = -em * sn;

            int ip2 = ip + n_th;
            mul_pt(it,  ip,  upr * ztr_v - upi * zti_v, upr * zti_v + upi * ztr_v);
            mul_pt(it,  ip2, unr * ztr_v - uni * zti_v, unr * zti_v + uni * ztr_v);
            mul_pt(it2, ip,  upr * zbr_v - upi * zbi_v, upr * zbi_v + upi * zbr_v);
            mul_pt(it2, ip2, unr * zbr_v - uni * zbi_v, unr * zbi_v + uni * zbr_v);
        }
    }
}

// Bottom-up child->parent diagonal translation (serves M2M_pw and L2L^T)
template <typename TComplex, typename TScalar>
void run_pw_shift_up(const FmmPlan& plan,
                     const FmmTreeAux& aux,
                     const PwShiftSchedule& sched,
                     int q,
                     const std::vector<size_t>& box_q_off,
                     TComplex* slab,
                     std::vector<TComplex>& cup_slab,
                     PwWorkerSlotPool<TComplex>& pool) {
    if (sched.shifts.empty() || plan.n_levels < 2) return;
    constexpr bool is_f32 = std::is_same_v<TComplex, c32>;
    const TComplex* tab_base = pw_schedule_tables<TComplex, TScalar>(sched);

    for (int lev = plan.n_levels - 2; lev >= 0; --lev) {
        int c0 = sched.cup_level_begin[lev], c1 = sched.cup_level_begin[lev + 1];
        if (c0 < c1) {
            int last_sid = sched.cup_shift_ids[c1 - 1];
            size_t cup_tot = (sched.cup_shift_q_off[last_sid] +
                              static_cast<size_t>(aux.pw_grids[sched.shifts[last_sid].parent_grid].Q)) * q;
            if (cup_slab.size() < cup_tot) cup_slab.resize(cup_tot);
            parallel_for(c0, c1, [&](int ic) {
                ScopedFtzDazGuard ftz(is_f32);
                int s_id = sched.cup_shift_ids[ic];
                const auto& sh = sched.shifts[s_id];
                int sid = pool.acquire();
                apply_pw_upsample_typed<TComplex, TScalar>(
                    aux.pw_interps[sh.interp_idx],
                    slab + box_q_off[sh.child_box] * q,
                    cup_slab.data() + sched.cup_shift_q_off[s_id] * q,
                    q, false, pool.slots[sid]);
                pool.release(sid);
            }, 1);
        }
        int p0 = sched.par_level_begin[lev], p1 = sched.par_level_begin[lev + 1];
        parallel_for(p0, p1, [&](int ip) {
            ScopedFtzDazGuard ftz(is_f32);
            int pid = sched.parent_pids[ip];
            TComplex* dst_P = slab + box_q_off[pid] * q;
            for (int k = sched.parent_ptr[ip]; k < sched.parent_ptr[ip + 1]; ++k) {
                const auto& sh = sched.shifts[k];
                const TComplex* src_C = (sh.interp_idx >= 0)
                    ? (cup_slab.data() + sched.cup_shift_q_off[k] * q)
                    : (slab + box_q_off[sh.child_box] * q);
                const TComplex* W = tab_base + sched.shift_offsets[sh.shift_table_idx];
                apply_precomputed_shift<TComplex, TScalar>(aux.pw_grids[sh.parent_grid].Q, q, W, src_C, dst_P, true);
            }
        }, 1);
    }
}

// Top-down parent->child diagonal translation (serves L2L_pw and M2M^T)
template <typename TComplex, typename TScalar>
void run_pw_shift_down(const FmmPlan& plan,
                       const FmmTreeAux& aux,
                       const PwShiftSchedule& sched,
                       int q,
                       const std::vector<size_t>& box_q_off,
                       TComplex* slab,
                       PwWorkerSlotPool<TComplex>& pool) {
    if (sched.shifts.empty() || plan.n_levels < 2) return;
    constexpr bool is_f32 = std::is_same_v<TComplex, c32>;
    const TComplex* tab_base = pw_schedule_tables<TComplex, TScalar>(sched);

    for (int lev = 0; lev + 1 < plan.n_levels; ++lev) {
        int s0 = sched.level_begin[lev], s1 = sched.level_begin[lev + 1];
        if (s0 >= s1) continue;
        parallel_for(s0, s1, [&](int k) {
            ScopedFtzDazGuard ftz(is_f32);
            const auto& sh = sched.shifts[k];
            const PwLevelGrid& Gp = aux.pw_grids[sh.parent_grid];
            const TComplex* src_P = slab + box_q_off[sh.parent_box] * q;
            TComplex* dst_C = slab + box_q_off[sh.child_box] * q;
            const TComplex* W = tab_base + sched.shift_offsets[sh.shift_table_idx];
            if (sh.interp_idx < 0) {
                apply_precomputed_shift<TComplex, TScalar>(Gp.Q, q, W, src_P, dst_C, true);
            } else {
                int sid = pool.acquire();
                auto& ws = pool.slots[sid];
                size_t tsz = static_cast<size_t>(Gp.Q) * q;
                if (ws.bufC.size() < tsz) ws.bufC.resize(tsz);
                TComplex* tmp_p = ws.bufC.data();
                apply_precomputed_shift<TComplex, TScalar>(Gp.Q, q, W, src_P, tmp_p, false);
                apply_pw_upsample_transpose_typed<TComplex, TScalar>(aux.pw_interps[sh.interp_idx], tmp_p, dst_C, q, true, ws);
                pool.release(sid);
            }
        }, 1);
    }
}


// Per-grid scoped upsampling + bounded-RAM M2L translation (serves both forward & transpose)
template <typename TComplex, typename TScalar>
void run_pw_m2l(int n_boxes,
                const FmmTreeAux& aux,
                int q,
                bool transpose,
                const std::vector<size_t>& src_q_off,
                const TComplex* src_slab,
                const std::vector<size_t>& dst_q_off,
                TComplex* dst_slab,
                FmmPwSlabSet<TComplex>& slabs,
                PwWorkerSlotPool<TComplex>& pool) {
    int n_grids = static_cast<int>(aux.pw_grids.size());
    constexpr bool is_f32 = std::is_same_v<TComplex, c32>;
    const TComplex zero(TScalar(0), TScalar(0));
    auto find_interp = [&](int cg, int fg) -> const PwInterp& {
        return aux.pw_interps[aux.interp_lookup[static_cast<size_t>(cg) * n_grids + fg]];
    };

    for (int gf = 0; gf < n_grids; ++gf) {
        const auto& gm = aux.pw_grid_m2l[gf];
        if (gm.pairs.empty()) continue;
        const PwLevelGrid& Gf = aux.pw_grids[gf];
        int n_tg = static_cast<int>(gm.tgroups.size());
        const auto& dst_boxes = transpose ? gm.rev_boxes : gm.fwd_boxes;
        const auto& dst_ptr   = transpose ? gm.rev_ptr   : gm.fwd_ptr;
        const auto& dst_idx   = transpose ? gm.rev_idx   : gm.fwd_idx;
        const auto& opp_boxes = transpose ? gm.fwd_boxes : gm.rev_boxes;
        const auto& opp_ptr   = transpose ? gm.fwd_ptr   : gm.rev_ptr;

        int n_act = static_cast<int>(dst_boxes.size());
        size_t box_q = static_cast<size_t>(Gf.Q) * q;
        size_t box_bytes = box_q * sizeof(TComplex);

        std::vector<int> same_ias, fine_ias;
        for (int ia = 0; ia < n_act; ++ia) {
            if (aux.box_pw_grid[dst_boxes[ia]] == gf) same_ias.push_back(ia);
            else fine_ias.push_back(ia);
        }

        std::vector<int> up_srcs;
        std::vector<int> src_up_idx(n_boxes, -1);
        for (int ib = 0; ib < static_cast<int>(opp_boxes.size()); ++ib) {
            int bid = opp_boxes[ib];
            if (aux.box_pw_grid[bid] != gf && opp_ptr[ib] < opp_ptr[ib + 1]) {
                src_up_idx[bid] = static_cast<int>(up_srcs.size());
                up_srcs.push_back(bid);
            }
        }

        const size_t max_src_chunk = std::max<size_t>(32, (640ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, box_bytes));
        const size_t max_tgt_chunk = std::max<size_t>(32, (640ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, box_bytes));
        const bool single_up = (up_srcs.size() <= max_src_chunk);
        if (single_up && !up_srcs.empty()) {
            size_t need_up = up_srcs.size() * box_q;
            if (slabs.up_gf.size() < need_up) slabs.up_gf.resize(need_up);
            parallel_for(0, static_cast<int>(up_srcs.size()), [&](int iu) {
                ScopedFtzDazGuard ftz(is_f32);
                int bid = up_srcs[iu];
                int gb = aux.box_pw_grid[bid];
                int sid = pool.acquire();
                apply_pw_upsample_typed<TComplex, TScalar>(
                    find_interp(gb, gf), src_slab + src_q_off[bid] * q,
                    slabs.up_gf.data() + static_cast<size_t>(iu) * box_q, q, false, pool.slots[sid]);
                pool.release(sid);
            }, 1);
        }

        bool use_precomp_T = false;
        const TComplex* T_pw_ptr = nullptr;
        if constexpr (is_f32) {
            if (gm.has_T_pw && !gm.T_pw_f32.empty()) {
                use_precomp_T = true;
                T_pw_ptr = gm.T_pw_f32.data();
            }
        } else {
            if (gm.has_T_pw_f64 && !gm.T_pw_f64.empty()) {
                use_precomp_T = true;
                T_pw_ptr = gm.T_pw_f64.data();
            }
        }

        int B_q = use_precomp_T
            ? std::min(Gf.Q, std::max(512, 4096 / std::max(1, q)))
            : std::clamp(static_cast<int>((20ULL * 1024ULL * 1024ULL) / (std::max(1, n_tg) * 2ULL * sizeof(TComplex))), 64, 4096);
        if (!use_precomp_T) {
            size_t need_T = static_cast<size_t>(2) * n_tg * B_q;
            if (slabs.T_strip.size() < need_T) slabs.T_strip.resize(need_T);
        }

        size_t n_tchunks = fine_ias.empty() ? 1 : ((fine_ias.size() + max_tgt_chunk - 1) / max_tgt_chunk);
        for (size_t tc = 0; tc < n_tchunks; ++tc) {
            size_t t0 = tc * max_tgt_chunk;
            size_t t1 = fine_ias.empty() ? 0 : std::min(fine_ias.size(), t0 + max_tgt_chunk);
            size_t n_fine_c = t1 - t0;
            size_t need_fine = n_fine_c * box_q;
            if (need_fine > 0) {
                if (slabs.fine_slab.size() < need_fine) slabs.fine_slab.resize(need_fine);
                std::fill_n(slabs.fine_slab.data(), need_fine, zero);
            }

            std::vector<int> chunk_ias;
            std::vector<int> fine_slot(n_act, -1);
            if (tc == 0) {
                chunk_ias.reserve(same_ias.size() + n_fine_c);
                for (int ia : same_ias) chunk_ias.push_back(ia);
            } else {
                chunk_ias.reserve(n_fine_c);
            }
            for (size_t k = 0; k < n_fine_c; ++k) {
                int ia = fine_ias[t0 + k];
                fine_slot[ia] = static_cast<int>(k);
                chunk_ias.push_back(ia);
            }

            size_t n_schunks = single_up ? 1 : ((up_srcs.size() + max_src_chunk - 1) / max_src_chunk);
            for (size_t sc = 0; sc < n_schunks; ++sc) {
                size_t s0 = single_up ? 0 : (sc * max_src_chunk);
                size_t s1 = single_up ? up_srcs.size() : std::min(up_srcs.size(), s0 + max_src_chunk);
                if (!single_up && s0 < s1) {
                    size_t need_up = (s1 - s0) * box_q;
                    if (slabs.up_gf.size() < need_up) slabs.up_gf.resize(need_up);
                    parallel_for(0, static_cast<int>(s1 - s0), [&](int iu) {
                        ScopedFtzDazGuard ftz(is_f32);
                        int bid = up_srcs[s0 + iu];
                        int gb = aux.box_pw_grid[bid];
                        int sid = pool.acquire();
                        apply_pw_upsample_typed<TComplex, TScalar>(
                            find_interp(gb, gf), src_slab + src_q_off[bid] * q,
                            slabs.up_gf.data() + static_cast<size_t>(iu) * box_q, q, false, pool.slots[sid]);
                        pool.release(sid);
                    }, 1);
                }

                std::vector<int> act_tgs;
                if (!use_precomp_T) {
                    std::vector<uint8_t> tg_used(n_tg, 0);
                    for (int ia : chunk_ias) {
                        int p0 = dst_ptr[ia], p1 = dst_ptr[ia + 1];
                        for (int ip = p0; ip < p1; ++ip) {
                            const auto& pr = gm.pairs[dst_idx[ip]];
                            int opp = transpose ? pr.target_box : pr.source_box;
                            int su = src_up_idx[opp];
                            if (su < 0) {
                                if (sc == 0) tg_used[pr.tg_id] = 1;
                            } else if (static_cast<size_t>(su) >= s0 && static_cast<size_t>(su) < s1) {
                                tg_used[pr.tg_id] = 1;
                            }
                        }
                    }
                    act_tgs.reserve(n_tg);
                    for (int tg = 0; tg < n_tg; ++tg) if (tg_used[tg]) act_tgs.push_back(tg);
                }

                for (int q0 = 0; q0 < Gf.Q; q0 += B_q) {
                    int cnt = std::min(B_q, Gf.Q - q0);
                    if (!use_precomp_T) {
                        parallel_for(0, static_cast<int>(act_tgs.size()), [&](int itg) {
                            ScopedFtzDazGuard ftz(is_f32);
                            int tg = act_tgs[itg];
                            const auto& g = gm.tgroups[tg];
                            TComplex* Tp = slabs.T_strip.data() + static_cast<size_t>(2 * tg) * cnt;
                            TComplex* Tn = slabs.T_strip.data() + static_cast<size_t>(2 * tg + 1) * cnt;
                            eval_pw_translation_strip<TComplex>(Gf, q0, cnt, g.dx, g.dy, g.dz,
                                                                aux.pw_t_coeff_by_r[g.r_id].data(),
                                                                g.L_pos, g.L_neg, Tp, Tn);
                        }, 1);
                    }
                    parallel_for(0, static_cast<int>(chunk_ias.size()), [&](int ci) {
                        ScopedFtzDazGuard ftz(is_f32);
                        int ia = chunk_ias[ci];
                        int dst_box = dst_boxes[ia];
                        TComplex* dst_ptr_box = ((fine_slot[ia] < 0) ? (dst_slab + dst_q_off[dst_box] * q)
                                                                     : (slabs.fine_slab.data() + static_cast<size_t>(fine_slot[ia]) * box_q))
                                                + static_cast<size_t>(q0) * q;
                        int sid = pool.acquire();
                        auto& ws = pool.slots[sid];
                        size_t lsz = static_cast<size_t>(cnt) * q;
                        if (ws.bufC.size() < lsz) ws.bufC.resize(lsz);
                        TComplex* loc_acc = ws.bufC.data();
                        std::fill_n(loc_acc, lsz, zero);

                        int p0 = dst_ptr[ia], p1 = dst_ptr[ia + 1];
                        bool any_hit = false;
                        for (int ip = p0; ip < p1; ++ip) {
                            const auto& pr = gm.pairs[dst_idx[ip]];
                            int opp = transpose ? pr.target_box : pr.source_box;
                            int su = src_up_idx[opp];
                            const TComplex* src_box = nullptr;
                            if (su < 0) {
                                if (sc != 0) continue;
                                src_box = src_slab + src_q_off[opp] * q;
                            } else {
                                if (static_cast<size_t>(su) < s0 || static_cast<size_t>(su) >= s1) continue;
                                src_box = slabs.up_gf.data() + (static_cast<size_t>(su) - s0) * box_q;
                            }
                            any_hit = true;
                            size_t t_slot = static_cast<size_t>(2) * pr.tg_id + (pr.sign < 0 ? 1 : 0);
                            const TComplex* Tv = use_precomp_T
                                ? (T_pw_ptr + t_slot * Gf.Q + q0)
                                : (slabs.T_strip.data() + t_slot * cnt);
                            accum_strip<TComplex>(cnt, q, Tv, src_box + static_cast<size_t>(q0) * q, loc_acc);
                        }
                        if (any_hit) {
                            for (size_t i = 0; i < lsz; ++i) dst_ptr_box[i] += loc_acc[i];
                        }
                        pool.release(sid);
                    }, 1);
                }
            }

            parallel_for(0, static_cast<int>(n_fine_c), [&](int k) {
                ScopedFtzDazGuard ftz(is_f32);
                int dst_box = dst_boxes[fine_ias[t0 + k]];
                int gd = aux.box_pw_grid[dst_box];
                int sid = pool.acquire();
                apply_pw_upsample_transpose_typed<TComplex, TScalar>(
                    find_interp(gd, gf), slabs.fine_slab.data() + static_cast<size_t>(k) * box_q,
                    dst_slab + dst_q_off[dst_box] * q, q, true, pool.slots[sid]);
                pool.release(sid);
            }, 1);
        }
    }
}

template <typename TComplex, typename TScalar>
void apply_pw_impl(const FmmPlan& plan,
                   const FmmTreeAux& aux,
                   const TComplex* X,
                   TComplex* Y,
                   int q,
                   bool transpose) {
    int n_boxes = static_cast<int>(plan.boxes.size());
    int n_leaves = static_cast<int>(aux.leaf_boxes.size());
    int max_lmax = plan.max_lmax;
    int n_ch_max = n_channels(max_lmax);
    int n_m_max = 2 * max_lmax + 1;
    c64 k_t = plan.k_tilde;
    constexpr bool is_f32 = std::is_same_v<TComplex, c32>;

    const TComplex zero(TScalar(0), TScalar(0));
    std::unique_lock<std::mutex> ws_lock(aux.exec_ws.mtx, std::try_to_lock);
    std::unique_ptr<FmmExecWorkspace> fallback_ws;
    FmmExecWorkspace* exec_ws_ptr = nullptr;
    if (ws_lock.owns_lock()) {
        exec_ws_ptr = &aux.exec_ws.ws;
    } else {
        fallback_ws = std::make_unique<FmmExecWorkspace>();
        exec_ws_ptr = fallback_ws.get();
    }
    exec_ws_ptr->release_inactive<TComplex>();
    FmmPwSlabSet<TComplex>& slabs = exec_ws_ptr->slabs<TComplex>();
    PwWorkerSlotPool<TComplex>& pool = exec_ws_ptr->pool<TComplex>();

    const auto& M_q_off = aux.pw_M_off;
    const auto& L_q_off = aux.pw_L_off;
    const size_t M_tot = aux.pw_M_tot * q;
    const size_t L_tot = aux.pw_L_tot * q;

    if (!transpose) {
        if (slabs.M_slab.size() < M_tot) slabs.M_slab.resize(M_tot);
        std::fill_n(slabs.M_slab.data(), M_tot, zero);

        // 1. P2M_pw: leaf boxes -> M_slab (theta parity across y_phi0)
        parallel_for(0, n_leaves, [&](int il) {
            ScopedFtzDazGuard ftz(is_f32);
            int bid = aux.leaf_boxes[il];
            if (!aux.pw_src_box[bid]) return;
            const FmmBox& bx = plan.boxes[bid];
            const PwLevelGrid& g = aux.pw_grids[aux.box_pw_grid[bid]];
            int h_th = g.n_th >> 1;
            TComplex* M_B = slabs.M_slab.data() + M_q_off[bid] * q;
            int sid = pool.acquire();
            auto& ws = pool.slots[sid];
            for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
                int b = plan.perm_atoms[idx];
                int lb = plan.atom_lmax[b];
                int n_m = 2 * lb + 1;
                size_t f_sz = static_cast<size_t>(n_m) * g.n_th * q;
                size_t s_sz = static_cast<size_t>(g.n_ph) * g.n_th * q;
                if (ws.bufA.size() < f_sz) ws.bufA.resize(f_sz);
                if (ws.bufB.size() < s_sz) ws.bufB.resize(s_sz);
                if (ws.bufC.size() < static_cast<size_t>(2 * n_m) * q) ws.bufC.resize(static_cast<size_t>(2 * n_m) * q);
                TComplex* F = ws.bufA.data();
                TComplex* S_rad = ws.bufB.data();
                TComplex* Ev_buf = ws.bufC.data();
                TComplex* Od_buf = Ev_buf + static_cast<size_t>(n_m) * q;
                const TComplex* Xb = X + static_cast<size_t>(plan.atom_offset[b]) * q;

                for (int it = 0; it < h_th; ++it) {
                    const TScalar* y0_row = nullptr;
                    if constexpr (std::is_same_v<TScalar, double>) y0_row = g.y_phi0.data() + static_cast<size_t>(it) * n_ch_max;
                    else y0_row = g.y_phi0_f32.data() + static_cast<size_t>(it) * n_ch_max;
                    std::fill_n(Ev_buf, static_cast<size_t>(2 * n_m) * q, zero);
                    for (int l = 0; l <= lb; ++l) {
                        c64 ph64 = math::pow_i(3 * (l & 3));
                        TComplex ph(static_cast<TScalar>(ph64.real()), static_cast<TScalar>(ph64.imag()));
                        for (int m = -l; m <= l; ++m) {
                            int L = lm_to_L(l, m);
                            TComplex coef = ph * y0_row[L];
                            const TComplex* xrow = Xb + static_cast<size_t>(L) * q;
                            TComplex* dst = (((l - std::abs(m)) & 1) == 0 ? Ev_buf : Od_buf) + static_cast<size_t>(m + lb) * q;
                            for (int c = 0; c < q; ++c) dst[c] += coef * xrow[c];
                        }
                    }
                    int it2 = g.n_th - 1 - it;
                    for (int mi = 0; mi < n_m; ++mi) {
                        const TComplex* ev = Ev_buf + static_cast<size_t>(mi) * q;
                        const TComplex* od = Od_buf + static_cast<size_t>(mi) * q;
                        TComplex* f0 = F + (static_cast<size_t>(mi) * g.n_th + it) * q;
                        TComplex* f1 = F + (static_cast<size_t>(mi) * g.n_th + it2) * q;
                        for (int c = 0; c < q; ++c) { f0[c] = ev[c] + od[c]; f1[c] = ev[c] - od[c]; }
                    }
                }
                {
                    int M1 = g.n_ph, N1 = g.n_th * q, K1 = n_m;
                    if constexpr (std::is_same_v<TComplex, c64>) {
                        fmm_cmat_nn<c64>(M1, N1, K1, g.e_pos_m_phi.data() + (max_lmax - lb), n_m_max, F, S_rad);
                    } else {
                        fmm_cmat_nn<c32>(M1, N1, K1, g.e_pos_m_phi_f32.data() + (max_lmax - lb), n_m_max, F, S_rad);
                    }
                }
                apply_shift_mul<TComplex, TScalar>(g, aux.rel_x[b], aux.rel_y[b], aux.rel_z[b],
                                                   k_t, -1, 1.0, q, S_rad, M_B, true, false, true);
            }
            pool.release(sid);
        }, 1);

        // 2. M2M_pw: precomputed bottom-up schedule & diagonal tables
        run_pw_shift_up<TComplex, TScalar>(plan, aux, aux.pw_m2m, q, M_q_off, slabs.M_slab.data(), slabs.cup_slab, pool);

        // 3. M2L_pw: precomputed CSR + T_pw / chunked strip evaluation
        if (slabs.L_slab.size() < L_tot) slabs.L_slab.resize(L_tot);
        std::fill_n(slabs.L_slab.data(), L_tot, zero);
        run_pw_m2l<TComplex, TScalar>(n_boxes, aux, q, false, M_q_off, slabs.M_slab.data(),
                                      L_q_off, slabs.L_slab.data(), slabs, pool);

        // 4. L2L_pw: precomputed top-down schedule & diagonal tables
        run_pw_shift_down<TComplex, TScalar>(plan, aux, aux.pw_l2l, q, L_q_off, slabs.L_slab.data(), pool);

        // 5. L2P_pw: leaf boxes -> atoms (theta parity across y_phi0)
        parallel_for(0, plan.n_atoms, [&](int a) {
            ScopedFtzDazGuard ftz(is_f32);
            int aid = aux.atom_pw_leaf[a];
            if (aid < 0) return;
            const PwLevelGrid& g = aux.pw_grids[aux.box_pw_grid[aid]];
            int h_th = g.n_th >> 1;
            const TComplex* L_A = slabs.L_slab.data() + L_q_off[aid] * q;
            int la = plan.atom_lmax[a];
            int n_m = 2 * la + 1;
            int sid = pool.acquire();
            auto& ws = pool.slots[sid];
            size_t s_sz = static_cast<size_t>(g.n_ph) * g.n_th * q;
            size_t g_sz = static_cast<size_t>(n_m) * g.n_th * q;
            if (ws.bufA.size() < s_sz) ws.bufA.resize(s_sz);
            if (ws.bufB.size() < g_sz) ws.bufB.resize(g_sz);
            if (ws.bufC.size() < static_cast<size_t>(2 * n_m) * q) ws.bufC.resize(static_cast<size_t>(2 * n_m) * q);
            TComplex* S_rec = ws.bufA.data();
            TComplex* G_th = ws.bufB.data();
            TComplex* Ev_buf = ws.bufC.data();
            TComplex* Od_buf = Ev_buf + static_cast<size_t>(n_m) * q;

            apply_shift_mul<TComplex, TScalar>(g, aux.rel_x[a], aux.rel_y[a], aux.rel_z[a],
                                               k_t, +1, FOUR_PI, q, L_A, S_rec, false, true, false);
            {
                int M1 = n_m, N1 = g.n_th * q, K1 = g.n_ph;
                if constexpr (std::is_same_v<TComplex, c64>) {
                    fmm_cmat_tn<c64>(M1, N1, K1, g.e_neg_m_phi.data() + (max_lmax - la), n_m_max, S_rec, G_th);
                } else {
                    fmm_cmat_tn<c32>(M1, N1, K1, g.e_neg_m_phi_f32.data() + (max_lmax - la), n_m_max, S_rec, G_th);
                }
            }

            TComplex* Ya = Y + static_cast<size_t>(plan.atom_offset[a]) * q;
            for (int it = 0; it < h_th; ++it) {
                int it2 = g.n_th - 1 - it;
                for (int mi = 0; mi < n_m; ++mi) {
                    const TComplex* g0 = G_th + (static_cast<size_t>(mi) * g.n_th + it) * q;
                    const TComplex* g1 = G_th + (static_cast<size_t>(mi) * g.n_th + it2) * q;
                    TComplex* ev = Ev_buf + static_cast<size_t>(mi) * q;
                    TComplex* od = Od_buf + static_cast<size_t>(mi) * q;
                    for (int c = 0; c < q; ++c) { ev[c] = g0[c] + g1[c]; od[c] = g0[c] - g1[c]; }
                }
                const TScalar* y0_row = nullptr;
                if constexpr (std::is_same_v<TScalar, double>) y0_row = g.y_phi0.data() + static_cast<size_t>(it) * n_ch_max;
                else y0_row = g.y_phi0_f32.data() + static_cast<size_t>(it) * n_ch_max;
                for (int l = 0; l <= la; ++l) {
                    c64 ph64 = math::pow_i(l & 3);
                    TComplex ph(static_cast<TScalar>(ph64.real()), static_cast<TScalar>(ph64.imag()));
                    for (int m = -l; m <= l; ++m) {
                        int L = lm_to_L(l, m);
                        TComplex coef = ph * y0_row[L];
                        const TComplex* src = (((l - std::abs(m)) & 1) == 0 ? Ev_buf : Od_buf) + static_cast<size_t>(m + la) * q;
                        TComplex* yp = Ya + static_cast<size_t>(L) * q;
                        for (int c = 0; c < q; ++c) yp[c] += coef * src[c];
                    }
                }
            }
            pool.release(sid);
        }, 4);
    } else {
        // Exact Algebraic Transpose: L2P^T -> L2L^T -> M2L^T -> M2M^T -> P2M^T
        if (slabs.L_slab.size() < L_tot) slabs.L_slab.resize(L_tot);
        std::fill_n(slabs.L_slab.data(), L_tot, zero);

        // 1. L2P^T
        parallel_for(0, n_leaves, [&](int il) {
            ScopedFtzDazGuard ftz(is_f32);
            int aid = aux.leaf_boxes[il];
            if (!aux.pw_tgt_box[aid]) return;
            const FmmBox& bx = plan.boxes[aid];
            const PwLevelGrid& g = aux.pw_grids[aux.box_pw_grid[aid]];
            int h_th = g.n_th >> 1;
            TComplex* L_A = slabs.L_slab.data() + L_q_off[aid] * q;
            int sid = pool.acquire();
            auto& ws = pool.slots[sid];
            for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
                int a = plan.perm_atoms[idx];
                int la = plan.atom_lmax[a];
                int n_m = 2 * la + 1;
                size_t g_sz = static_cast<size_t>(n_m) * g.n_th * q;
                size_t s_sz = static_cast<size_t>(g.n_ph) * g.n_th * q;
                if (ws.bufA.size() < g_sz) ws.bufA.resize(g_sz);
                if (ws.bufB.size() < s_sz) ws.bufB.resize(s_sz);
                if (ws.bufC.size() < static_cast<size_t>(2 * n_m) * q) ws.bufC.resize(static_cast<size_t>(2 * n_m) * q);
                TComplex* G_th = ws.bufA.data();
                TComplex* S_rec = ws.bufB.data();
                TComplex* Ev_buf = ws.bufC.data();
                TComplex* Od_buf = Ev_buf + static_cast<size_t>(n_m) * q;
                const TComplex* Xa = X + static_cast<size_t>(plan.atom_offset[a]) * q;

                for (int it = 0; it < h_th; ++it) {
                    const TScalar* y0_row = nullptr;
                    if constexpr (std::is_same_v<TScalar, double>) y0_row = g.y_phi0.data() + static_cast<size_t>(it) * n_ch_max;
                    else y0_row = g.y_phi0_f32.data() + static_cast<size_t>(it) * n_ch_max;
                    std::fill_n(Ev_buf, static_cast<size_t>(2 * n_m) * q, zero);
                    for (int l = 0; l <= la; ++l) {
                        c64 ph64 = math::pow_i(l & 3);
                        TComplex ph(static_cast<TScalar>(ph64.real()), static_cast<TScalar>(ph64.imag()));
                        for (int m = -l; m <= l; ++m) {
                            int L = lm_to_L(l, m);
                            TComplex coef = ph * y0_row[L];
                            const TComplex* xp = Xa + static_cast<size_t>(L) * q;
                            TComplex* dst = (((l - std::abs(m)) & 1) == 0 ? Ev_buf : Od_buf) + static_cast<size_t>(m + la) * q;
                            for (int c = 0; c < q; ++c) dst[c] += coef * xp[c];
                        }
                    }
                    int it2 = g.n_th - 1 - it;
                    for (int mi = 0; mi < n_m; ++mi) {
                        const TComplex* ev = Ev_buf + static_cast<size_t>(mi) * q;
                        const TComplex* od = Od_buf + static_cast<size_t>(mi) * q;
                        TComplex* g0 = G_th + (static_cast<size_t>(mi) * g.n_th + it) * q;
                        TComplex* g1 = G_th + (static_cast<size_t>(mi) * g.n_th + it2) * q;
                        for (int c = 0; c < q; ++c) { g0[c] = ev[c] + od[c]; g1[c] = ev[c] - od[c]; }
                    }
                }
                {
                    int M1 = g.n_ph, N1 = g.n_th * q, K1 = n_m;
                    if constexpr (std::is_same_v<TComplex, c64>) {
                        fmm_cmat_nn<c64>(M1, N1, K1, g.e_neg_m_phi.data() + (max_lmax - la), n_m_max, G_th, S_rec);
                    } else {
                        fmm_cmat_nn<c32>(M1, N1, K1, g.e_neg_m_phi_f32.data() + (max_lmax - la), n_m_max, G_th, S_rec);
                    }
                }
                apply_shift_mul<TComplex, TScalar>(g, aux.rel_x[a], aux.rel_y[a], aux.rel_z[a],
                                                   k_t, +1, FOUR_PI, q, S_rec, L_A, true, false, true);
            }
            pool.release(sid);
        }, 1);

        // 2. L2L^T: precomputed bottom-up schedule & diagonal tables
        run_pw_shift_up<TComplex, TScalar>(plan, aux, aux.pw_l2l, q, L_q_off, slabs.L_slab.data(), slabs.cup_slab, pool);

        // 3. M2L^T: precomputed CSR + T_pw / chunked strip evaluation
        if (slabs.M_slab.size() < M_tot) slabs.M_slab.resize(M_tot);
        std::fill_n(slabs.M_slab.data(), M_tot, zero);
        run_pw_m2l<TComplex, TScalar>(n_boxes, aux, q, true, L_q_off, slabs.L_slab.data(),
                                      M_q_off, slabs.M_slab.data(), slabs, pool);

        // 4. M2M^T: precomputed top-down schedule & diagonal tables
        run_pw_shift_down<TComplex, TScalar>(plan, aux, aux.pw_m2m, q, M_q_off, slabs.M_slab.data(), pool);

        // 5. P2M^T
        parallel_for(0, plan.n_atoms, [&](int b) {
            ScopedFtzDazGuard ftz(is_f32);
            int bid = aux.atom_pw_leaf[b];
            if (bid < 0) return;
            const PwLevelGrid& g = aux.pw_grids[aux.box_pw_grid[bid]];
            int h_th = g.n_th >> 1;
            const TComplex* M_B = slabs.M_slab.data() + M_q_off[bid] * q;
            int lb = plan.atom_lmax[b];
            int n_m = 2 * lb + 1;
            int sid = pool.acquire();
            auto& ws = pool.slots[sid];
            size_t s_sz = static_cast<size_t>(g.n_ph) * g.n_th * q;
            size_t f_sz = static_cast<size_t>(n_m) * g.n_th * q;
            if (ws.bufA.size() < s_sz) ws.bufA.resize(s_sz);
            if (ws.bufB.size() < f_sz) ws.bufB.resize(f_sz);
            if (ws.bufC.size() < static_cast<size_t>(2 * n_m) * q) ws.bufC.resize(static_cast<size_t>(2 * n_m) * q);
            TComplex* S_rad = ws.bufA.data();
            TComplex* F_th = ws.bufB.data();
            TComplex* Ev_buf = ws.bufC.data();
            TComplex* Od_buf = Ev_buf + static_cast<size_t>(n_m) * q;

            apply_shift_mul<TComplex, TScalar>(g, aux.rel_x[b], aux.rel_y[b], aux.rel_z[b],
                                               k_t, -1, 1.0, q, M_B, S_rad, false, true, false);
            {
                int M1 = n_m, N1 = g.n_th * q, K1 = g.n_ph;
                if constexpr (std::is_same_v<TComplex, c64>) {
                    fmm_cmat_tn<c64>(M1, N1, K1, g.e_pos_m_phi.data() + (max_lmax - lb), n_m_max, S_rad, F_th);
                } else {
                    fmm_cmat_tn<c32>(M1, N1, K1, g.e_pos_m_phi_f32.data() + (max_lmax - lb), n_m_max, S_rad, F_th);
                }
            }

            TComplex* Yb = Y + static_cast<size_t>(plan.atom_offset[b]) * q;
            for (int it = 0; it < h_th; ++it) {
                int it2 = g.n_th - 1 - it;
                for (int mi = 0; mi < n_m; ++mi) {
                    const TComplex* f0 = F_th + (static_cast<size_t>(mi) * g.n_th + it) * q;
                    const TComplex* f1 = F_th + (static_cast<size_t>(mi) * g.n_th + it2) * q;
                    TComplex* ev = Ev_buf + static_cast<size_t>(mi) * q;
                    TComplex* od = Od_buf + static_cast<size_t>(mi) * q;
                    for (int c = 0; c < q; ++c) { ev[c] = f0[c] + f1[c]; od[c] = f0[c] - f1[c]; }
                }
                const TScalar* y0_row = nullptr;
                if constexpr (std::is_same_v<TScalar, double>) y0_row = g.y_phi0.data() + static_cast<size_t>(it) * n_ch_max;
                else y0_row = g.y_phi0_f32.data() + static_cast<size_t>(it) * n_ch_max;
                for (int l = 0; l <= lb; ++l) {
                    c64 ph64 = math::pow_i(3 * (l & 3));
                    TComplex ph(static_cast<TScalar>(ph64.real()), static_cast<TScalar>(ph64.imag()));
                    for (int m = -l; m <= l; ++m) {
                        int L = lm_to_L(l, m);
                        TComplex coef = ph * y0_row[L];
                        const TComplex* src = (((l - std::abs(m)) & 1) == 0 ? Ev_buf : Od_buf) + static_cast<size_t>(m + lb) * q;
                        TComplex* yp = Yb + static_cast<size_t>(L) * q;
                        for (int c = 0; c < q; ++c) yp[c] += coef * src[c];
                    }
                }
            }
            pool.release(sid);
        }, 4);
    }
}

// ============================================================================
// Templated Hierarchical FMM Operator Execution (FP64 & FP32)
// ============================================================================
template <typename TScalar, typename TComplex>
void apply_g0_fmm_impl(const FmmPlan& plan,
                       const TComplex* X,
                       TComplex* Y,
                       int q,
                       bool transpose,
                       bool conjugate) {
    if (q <= 0) throw std::invalid_argument("apply_g0_fmm: q must be > 0");
    if (plan.n_dim == 0 || plan.n_atoms == 0) return;

    auto aux = fetch_fmm_aux(plan);
    if (aux && aux->device_mode != DeviceMode::CPU && cuda_available()) {
        const CudaBackendOps* ops = get_cuda_backend();
        if (ops) {
            if constexpr (std::is_same_v<TComplex, c32>) {
                if (ops->apply_fmm_gpu_f32 &&
                    ops->apply_fmm_gpu_f32(plan, aux->cluster_copy, X, Y, q, transpose, conjugate)) {
                    return;
                }
            } else {
                if (ops->apply_fmm_gpu_f64 &&
                    ops->apply_fmm_gpu_f64(plan, aux->cluster_copy, X, Y, q, transpose, conjugate)) {
                    return;
                }
            }
        }
    }

    // 1. Exact Near-Field U-list contribution (initializes Y)
    if (plan.near_plan && plan.near_plan->n_edges > 0) {
        bool did_gpu = false;
        if (aux && aux->use_gpu_near) {
            const CudaBackendOps* ops = get_cuda_backend();
            if (ops) {
                if constexpr (std::is_same_v<TComplex, c32>) {
                    if (ops->apply_g0_host_f32 && ops->apply_g0_host_f32(*plan.near_plan, X, Y, q, transpose, conjugate)) {
                        did_gpu = true;
                    }
                } else {
                    if (ops->apply_g0_host_f64 && ops->apply_g0_host_f64(*plan.near_plan, X, Y, q, transpose, conjugate)) {
                        did_gpu = true;
                    }
                }
            }
        }
        if (!did_gpu) {
            if constexpr (std::is_same_v<TComplex, c64>) {
                apply_g0_cpu_f64(*plan.near_plan, X, Y, q, transpose, conjugate);
            } else {
                apply_g0_cpu_f32(*plan.near_plan, X, Y, q, transpose, conjugate);
            }
        }
    } else {
        std::fill_n(Y, static_cast<size_t>(plan.n_dim) * q, TComplex(0, 0));
    }

    if (plan.m2l_pairs.empty()) return;
    if (!aux) {
        throw std::runtime_error("apply_g0_fmm: missing tree auxiliary tables for FmmPlan");
    }

    int n_boxes = static_cast<int>(plan.boxes.size());
    int n_leaves = static_cast<int>(aux->leaf_boxes.size());

    if (aux->has_sph) {
        int max_p = plan.max_p;
        int box_ch = n_channels(max_p);
        int t_lmax = aux->table_lmax;
        int shift_d_stride = math::wigner_d_total_size(t_lmax);
        int shift_j_stride = gax_size_per_r(t_lmax);
        int m2l_d_stride = math::wigner_d_total_size(max_p);
        int m2l_g_stride = gax_size_per_r(max_p);

        const TScalar* sd_base = nullptr;
        const TComplex* sj_base = nullptr;
        const TScalar* md_base = nullptr;
        const TComplex* mg_base = nullptr;
        if constexpr (std::is_same_v<TScalar, double>) {
            sd_base = aux->shift_d_f64.data();
            sj_base = aux->shift_jax_f64.data();
            md_base = plan.m2l_d_tables_f64.data();
            mg_base = plan.m2l_gax_tables_f64.data();
        } else {
            sd_base = aux->shift_d_f32.data();
            sj_base = aux->shift_jax_f32.data();
            md_base = aux->m2l_d_f32.data();
            mg_base = aux->m2l_gax_f32.data();
        }

        size_t box_elems = static_cast<size_t>(box_ch) * q;
        std::vector<TComplex> M_boxes(static_cast<size_t>(n_boxes) * box_elems, TComplex(0, 0));
        std::vector<TComplex> L_boxes(static_cast<size_t>(n_boxes) * box_elems, TComplex(0, 0));

        if (!transpose) {
            parallel_for(0, n_leaves, [&](int il) {
                int bid = aux->leaf_boxes[il];
                if (!aux->sph_src_box[bid]) return;
                const FmmBox& bx = plan.boxes[bid];
                TComplex* M_B = M_boxes.data() + static_cast<size_t>(bid) * box_elems;
                for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
                    int b = plan.perm_atoms[idx];
                    const TreeShiftRef& sh = aux->p2m_shift[b];
                    apply_rect_rtr_block<TScalar, TComplex>(
                        t_lmax, bx.multipole_p, plan.atom_lmax[b], q, false, conjugate,
                        sd_base + static_cast<size_t>(sh.th_idx) * shift_d_stride,
                        sj_base + static_cast<size_t>(sh.r_idx) * shift_j_stride,
                        sh.phi, X + static_cast<size_t>(plan.atom_offset[b]) * q, M_B);
                }
            }, 1);

            for (int lev = plan.n_levels - 2; lev >= 0; --lev) {
                int b0 = plan.level_box_begin[lev];
                int b1 = plan.level_box_begin[lev + 1];
                parallel_for(b0, b1, [&](int pid) {
                    if (!aux->sph_src_box[pid]) return;
                    const FmmBox& par = plan.boxes[pid];
                    TComplex* M_P = M_boxes.data() + static_cast<size_t>(pid) * box_elems;
                    for (int oct = 0; oct < 8; ++oct) {
                        int cid = par.children[oct];
                        if (cid < 0 || !aux->sph_src_box[cid]) continue;
                        const TreeShiftRef& sh = aux->m2m_shift[cid];
                        apply_rect_rtr_block<TScalar, TComplex>(
                            t_lmax, par.multipole_p, plan.boxes[cid].multipole_p, q, false, conjugate,
                            sd_base + static_cast<size_t>(sh.th_idx) * shift_d_stride,
                            sj_base + static_cast<size_t>(sh.r_idx) * shift_j_stride,
                            sh.phi, M_boxes.data() + static_cast<size_t>(cid) * box_elems, M_P);
                    }
                }, 1);
            }

            parallel_for(0, n_boxes, [&](int aid) {
                int p0 = aux->m2l_fwd_ptr[aid];
                int p1 = aux->m2l_fwd_ptr[aid + 1];
                if (p0 >= p1) return;
                TComplex* L_A = L_boxes.data() + static_cast<size_t>(aid) * box_elems;
                int pa = plan.boxes[aid].multipole_p;
                for (int ip = p0; ip < p1; ++ip) {
                    const auto& mp = plan.m2l_pairs[aux->m2l_fwd_pair_idx[ip]];
                    int pb = plan.boxes[mp.source_box].multipole_p;
                    apply_rect_rtr_block<TScalar, TComplex>(
                        max_p, pa, pb, q, false, conjugate,
                        md_base + static_cast<size_t>(mp.theta_id) * m2l_d_stride,
                        mg_base + static_cast<size_t>(mp.r_id) * m2l_g_stride,
                        mp.phi, M_boxes.data() + static_cast<size_t>(mp.source_box) * box_elems, L_A);
                }
            }, 1);

            for (int lev = 1; lev < plan.n_levels; ++lev) {
                int b0 = plan.level_box_begin[lev];
                int b1 = plan.level_box_begin[lev + 1];
                parallel_for(b0, b1, [&](int cid) {
                    if (!aux->sph_tgt_box[cid]) return;
                    const FmmBox& ch = plan.boxes[cid];
                    int pid = ch.parent;
                    if (pid < 0 || !aux->sph_tgt_box[pid]) return;
                    const TreeShiftRef& sh = aux->l2l_shift[cid];
                    apply_rect_rtr_block<TScalar, TComplex>(
                        t_lmax, ch.multipole_p, plan.boxes[pid].multipole_p, q, false, conjugate,
                        sd_base + static_cast<size_t>(sh.th_idx) * shift_d_stride,
                        sj_base + static_cast<size_t>(sh.r_idx) * shift_j_stride,
                        sh.phi, L_boxes.data() + static_cast<size_t>(pid) * box_elems,
                        L_boxes.data() + static_cast<size_t>(cid) * box_elems);
                }, 1);
            }

            parallel_for(0, n_leaves, [&](int il) {
                int aid = aux->leaf_boxes[il];
                if (!aux->sph_tgt_box[aid]) return;
                const FmmBox& bx = plan.boxes[aid];
                const TComplex* L_A = L_boxes.data() + static_cast<size_t>(aid) * box_elems;
                for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
                    int a = plan.perm_atoms[idx];
                    const TreeShiftRef& sh = aux->l2p_shift[a];
                    apply_rect_rtr_block<TScalar, TComplex>(
                        t_lmax, plan.atom_lmax[a], bx.multipole_p, q, false, conjugate,
                        sd_base + static_cast<size_t>(sh.th_idx) * shift_d_stride,
                        sj_base + static_cast<size_t>(sh.r_idx) * shift_j_stride,
                        sh.phi, L_A, Y + static_cast<size_t>(plan.atom_offset[a]) * q);
                }
            }, 1);
        } else {
            parallel_for(0, n_leaves, [&](int il) {
                int aid = aux->leaf_boxes[il];
                if (!aux->sph_tgt_box[aid]) return;
                const FmmBox& bx = plan.boxes[aid];
                TComplex* L_A = L_boxes.data() + static_cast<size_t>(aid) * box_elems;
                for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
                    int a = plan.perm_atoms[idx];
                    const TreeShiftRef& sh = aux->l2p_shift[a];
                    apply_rect_rtr_block<TScalar, TComplex>(
                        t_lmax, bx.multipole_p, plan.atom_lmax[a], q, true, conjugate,
                        sd_base + static_cast<size_t>(sh.th_idx) * shift_d_stride,
                        sj_base + static_cast<size_t>(sh.r_idx) * shift_j_stride,
                        sh.phi, X + static_cast<size_t>(plan.atom_offset[a]) * q, L_A);
                }
            }, 1);

            for (int lev = plan.n_levels - 2; lev >= 0; --lev) {
                int b0 = plan.level_box_begin[lev];
                int b1 = plan.level_box_begin[lev + 1];
                parallel_for(b0, b1, [&](int pid) {
                    if (!aux->sph_tgt_box[pid]) return;
                    const FmmBox& par = plan.boxes[pid];
                    TComplex* L_P = L_boxes.data() + static_cast<size_t>(pid) * box_elems;
                    for (int oct = 0; oct < 8; ++oct) {
                        int cid = par.children[oct];
                        if (cid < 0 || !aux->sph_tgt_box[cid]) continue;
                        const TreeShiftRef& sh = aux->l2l_shift[cid];
                        apply_rect_rtr_block<TScalar, TComplex>(
                            t_lmax, par.multipole_p, plan.boxes[cid].multipole_p, q, true, conjugate,
                            sd_base + static_cast<size_t>(sh.th_idx) * shift_d_stride,
                            sj_base + static_cast<size_t>(sh.r_idx) * shift_j_stride,
                            sh.phi, L_boxes.data() + static_cast<size_t>(cid) * box_elems, L_P);
                    }
                }, 1);
            }

            parallel_for(0, n_boxes, [&](int bid) {
                int p0 = aux->m2l_rev_ptr[bid];
                int p1 = aux->m2l_rev_ptr[bid + 1];
                if (p0 >= p1) return;
                TComplex* M_B = M_boxes.data() + static_cast<size_t>(bid) * box_elems;
                int pb = plan.boxes[bid].multipole_p;
                for (int ip = p0; ip < p1; ++ip) {
                    const auto& mp = plan.m2l_pairs[aux->m2l_rev_pair_idx[ip]];
                    int pa = plan.boxes[mp.target_box].multipole_p;
                    apply_rect_rtr_block<TScalar, TComplex>(
                        max_p, pb, pa, q, true, conjugate,
                        md_base + static_cast<size_t>(mp.theta_id) * m2l_d_stride,
                        mg_base + static_cast<size_t>(mp.r_id) * m2l_g_stride,
                        mp.phi, L_boxes.data() + static_cast<size_t>(mp.target_box) * box_elems, M_B);
                }
            }, 1);

            for (int lev = 1; lev < plan.n_levels; ++lev) {
                int b0 = plan.level_box_begin[lev];
                int b1 = plan.level_box_begin[lev + 1];
                parallel_for(b0, b1, [&](int cid) {
                    if (!aux->sph_src_box[cid]) return;
                    const FmmBox& ch = plan.boxes[cid];
                    int pid = ch.parent;
                    if (pid < 0 || !aux->sph_src_box[pid]) return;
                    const TreeShiftRef& sh = aux->m2m_shift[cid];
                    apply_rect_rtr_block<TScalar, TComplex>(
                        t_lmax, plan.boxes[cid].multipole_p, plan.boxes[pid].multipole_p, q, true, conjugate,
                        sd_base + static_cast<size_t>(sh.th_idx) * shift_d_stride,
                        sj_base + static_cast<size_t>(sh.r_idx) * shift_j_stride,
                        sh.phi, M_boxes.data() + static_cast<size_t>(pid) * box_elems,
                        M_boxes.data() + static_cast<size_t>(cid) * box_elems);
                }, 1);
            }

            parallel_for(0, n_leaves, [&](int il) {
                int bid = aux->leaf_boxes[il];
                if (!aux->sph_src_box[bid]) return;
                const FmmBox& bx = plan.boxes[bid];
                const TComplex* M_B = M_boxes.data() + static_cast<size_t>(bid) * box_elems;
                for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
                    int b = plan.perm_atoms[idx];
                    const TreeShiftRef& sh = aux->p2m_shift[b];
                    apply_rect_rtr_block<TScalar, TComplex>(
                        t_lmax, plan.atom_lmax[b], bx.multipole_p, q, true, conjugate,
                        sd_base + static_cast<size_t>(sh.th_idx) * shift_d_stride,
                        sj_base + static_cast<size_t>(sh.r_idx) * shift_j_stride,
                        sh.phi, M_B, Y + static_cast<size_t>(plan.atom_offset[b]) * q);
                }
            }, 1);
        }
    }

    if (aux->has_pw) {
        size_t total_elems = static_cast<size_t>(plan.n_dim) * q;
        if (!conjugate) {
            apply_pw_impl<TComplex, TScalar>(plan, *aux, X, Y, q, transpose);
        } else {
            std::vector<TComplex> X_c(total_elems), Y_c(total_elems, TComplex(0, 0));
            for (size_t i = 0; i < total_elems; ++i) X_c[i] = std::conj(X[i]);
            apply_pw_impl<TComplex, TScalar>(plan, *aux, X_c.data(), Y_c.data(), q, transpose);
            for (size_t i = 0; i < total_elems; ++i) Y[i] += std::conj(Y_c[i]);
        }
    }
}

// Assemble pure RTR near_plan strictly over U-list leaf pairs in O(N * deg_near)
std::shared_ptr<RTRPlan> build_near_field_rtr_plan(const ClusterSpec& cluster,
                                                   const FmmPlan& fmm_plan,
                                                   c64 k_tilde,
                                                   const PropagatorConfig& prop_cfg) {
    auto np = std::make_shared<RTRPlan>();
    int n_atoms = fmm_plan.n_atoms;
    np->n_atoms = n_atoms;
    np->max_lmax = fmm_plan.max_lmax;
    np->max_n_ch = n_channels(fmm_plan.max_lmax);
    np->n_dim = fmm_plan.n_dim;
    np->k_tilde = k_tilde;
    np->atom_lmax = fmm_plan.atom_lmax;
    np->atom_offset = fmm_plan.atom_offset;
    np->dof_compression_ratio = 1.0;

    if (n_atoms <= 1) {
        np->row_ptr.assign(n_atoms + 1, 0);
        np->rev_col_ptr.assign(n_atoms + 1, 0);
        np->nn_row_ptr.assign(n_atoms + 1, 0);
        return np;
    }

    struct RawEdge {
        int col = 0;
        double r = 0.0;
        double ct = 0.0;
        double phi = 0.0;
        float w = 1.0f;
    };
    std::vector<std::vector<RawEdge>> rows(n_atoms);
    double k_i = k_tilde.imag();
    double r_nn = 1e300;

    std::vector<int> leaf_boxes;
    for (int bid = 0; bid < static_cast<int>(fmm_plan.boxes.size()); ++bid) {
        bool is_leaf = true;
        for (int oct = 0; oct < 8; ++oct) {
            if (fmm_plan.boxes[bid].children[oct] >= 0) {
                is_leaf = false;
                break;
            }
        }
        if (is_leaf) leaf_boxes.push_back(bid);
    }

    for (int aid : leaf_boxes) {
        const FmmBox& bA = fmm_plan.boxes[aid];
        for (int ia = bA.atom_begin; ia < bA.atom_end; ++ia) {
            int a = fmm_plan.perm_atoms[ia];
            double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
            auto& row = rows[a];
            for (int bid : bA.u_list) {
                const FmmBox& bB = fmm_plan.boxes[bid];
                for (int ib = bB.atom_begin; ib < bB.atom_end; ++ib) {
                    int b = fmm_plan.perm_atoms[ib];
                    if (a == b) continue;
                    double dx = xa - cluster.atoms[b].x;
                    double dy = ya - cluster.atoms[b].y;
                    double dz = za - cluster.atoms[b].z;
                    double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (r < r_nn) r_nn = r;
                    if (r < 1e-12) {
                        throw std::invalid_argument("build_fmm_plan: overlapping atoms detected");
                    }
                    if (prop_cfg.enable_k5_prune && k_i > 0.0 && std::exp(-r * k_i) < prop_cfg.prune_tau) {
                        continue;
                    }
                    float w = 1.0f;
                    if (prop_cfg.use_c2_taper && prop_cfg.taper_rc_A > 0.0) {
                        if (r >= prop_cfg.taper_rc_A) continue;
                        double s = std::clamp((prop_cfg.taper_rc_A - r) / std::max(prop_cfg.taper_width_A, 1e-12), 0.0, 1.0);
                        w = static_cast<float>(s * s * s * (10.0 - 15.0 * s + 6.0 * s * s));
                        if (w == 0.0f) continue;
                    }
                    if (prop_cfg.enable_cdw_edges && prop_cfg.cdw_damping_scale > 0.0) {
                        double T_cdw = (prop_cfg.cdw_temperature_K >= 0.0)
                                           ? prop_cfg.cdw_temperature_K
                                           : cluster.temperature_K;
                        double w_cdw = compute_pair_cdw_weight(
                            cluster, a, b, r, fmm_plan.k_tilde.real(), T_cdw,
                            prop_cfg.cdw_damping_scale, prop_cfg.cdw_include_zpm);
                        w = static_cast<float>(static_cast<double>(w) * w_cdw);
                        if (w == 0.0f) continue;
                    }
                    double ct = std::clamp(dz / r, -1.0, 1.0);
                    double phi = std::atan2(dy, dx);
                    row.push_back({b, r, ct, phi, w});
                }
            }
        }
    }

    np->r_nn_A = (r_nn < 1e200) ? r_nn : 0.0;
    double r_nn_thresh = prop_cfg.near_neighbor_cutoff_factor * np->r_nn_A + 1e-12;

    np->row_ptr.assign(n_atoms + 1, 0);
    np->nn_row_ptr.assign(n_atoms + 1, 0);
    for (int a = 0; a < n_atoms; ++a) {
        np->row_ptr[a + 1] = np->row_ptr[a] + static_cast<int>(rows[a].size());
        int nn_c = 0;
        for (const auto& re : rows[a]) {
            if (re.r <= r_nn_thresh) ++nn_c;
        }
        np->nn_row_ptr[a + 1] = np->nn_row_ptr[a] + nn_c;
    }

    int n_edges = np->row_ptr.back();
    int n_nn_edges = np->nn_row_ptr.back();
    np->n_edges = n_edges;
    np->n_nn_edges = n_nn_edges;
    long long tot_pairs = static_cast<long long>(n_atoms) * (n_atoms - 1);
    np->prune_ratio = (tot_pairs > 0) ? (1.0 - static_cast<double>(n_edges) / static_cast<double>(tot_pairs)) : 0.0;

    np->col_idx.resize(n_edges);
    np->phi_f64.resize(n_edges);
    np->phi_f32.resize(n_edges);
    np->taper_weights.resize(n_edges);
    np->nn_edge_idx.resize(n_nn_edges);
    np->edge_l_eff.resize(n_edges);

    std::vector<double> edge_r(n_edges), edge_ct(n_edges);
    parallel_for(0, n_atoms, [&](int a) {
        int e = np->row_ptr[a];
        int nnp = np->nn_row_ptr[a];
        int la = np->atom_lmax[a];
        for (const auto& re : rows[a]) {
            np->col_idx[e] = re.col;
            edge_r[e] = re.r;
            edge_ct[e] = re.ct;
            np->phi_f64[e] = re.phi;
            np->phi_f32[e] = static_cast<float>(re.phi);
            np->taper_weights[e] = re.w;
            np->edge_l_eff[e] = std::min(la, np->atom_lmax[re.col]);
            if (re.r <= r_nn_thresh) np->nn_edge_idx[nnp++] = e;
            ++e;
        }
    }, 8);

    deduplicate_fmm_values(edge_r, prop_cfg.enable_k3_dedup, prop_cfg.dedup_tol, np->r_idx, np->unique_r);
    deduplicate_fmm_values(edge_ct, prop_cfg.enable_k3_dedup, prop_cfg.dedup_tol, np->theta_idx, np->unique_cos_theta);
    np->n_unique_r = static_cast<int>(np->unique_r.size());
    np->n_unique_theta = static_cast<int>(np->unique_cos_theta.size());

    compute_fmm_d_tables(np->max_lmax, np->unique_cos_theta, np->d_tables_f64, &np->d_tables_f32);
    compute_axial_tables(np->max_lmax, k_tilde, np->unique_r, false, np->gax_tables_f64, &np->gax_tables_f32);
    for (const auto& v : np->gax_tables_f64) {
        float fre = static_cast<float>(v.real()), fim = static_cast<float>(v.imag());
        if (!std::isfinite(fre) || !std::isfinite(fim) ||
            std::abs(v.real()) > 1e30 || std::abs(v.imag()) > 1e30) {
            np->gax_f32_overflow = true;
            break;
        }
    }

    // Build reverse CSR for transpose sweep
    np->rev_col_ptr.assign(n_atoms + 1, 0);
    for (int e = 0; e < n_edges; ++e) np->rev_col_ptr[np->col_idx[e] + 1]++;
    for (int b = 0; b < n_atoms; ++b) np->rev_col_ptr[b + 1] += np->rev_col_ptr[b];
    np->rev_target_a.resize(n_edges);
    np->rev_edge_idx.resize(n_edges);
    std::vector<int> cursor = np->rev_col_ptr;
    for (int a = 0; a < n_atoms; ++a) {
        for (int e = np->row_ptr[a]; e < np->row_ptr[a + 1]; ++e) {
            int pos = cursor[np->col_idx[e]]++;
            np->rev_target_a[pos] = a;
            np->rev_edge_idx[pos] = e;
        }
    }

    return np;
}

void release_fmm_plan_gpu_ctx(const FmmPlan& plan) noexcept {
    if (plan.gpu_ctx != nullptr) {
        const CudaBackendOps* ops = get_cuda_backend();
        if (ops && ops->release_fmm_gpu_context) {
            ops->release_fmm_gpu_context(plan.gpu_ctx);
        }
        plan.gpu_ctx = nullptr;
    }
}

} // namespace

// ============================================================================
// FmmPlan RAII & Public FMM APIs
// ============================================================================

FmmPlan::~FmmPlan() {
    release_fmm_plan_gpu_ctx(*this);
    erase_fmm_aux(this);
}

FmmPlan::FmmPlan(FmmPlan&& other) noexcept
    : n_atoms(std::exchange(other.n_atoms, 0)),
      max_lmax(std::exchange(other.max_lmax, 0)),
      n_dim(std::exchange(other.n_dim, 0)),
      max_p(other.max_p),
      n_levels(std::exchange(other.n_levels, 0)),
      k_tilde(other.k_tilde),
      multipole_error_bound(other.multipole_error_bound),
      atom_lmax(std::move(other.atom_lmax)),
      atom_offset(std::move(other.atom_offset)),
      boxes(std::move(other.boxes)),
      level_box_begin(std::move(other.level_box_begin)),
      perm_atoms(std::move(other.perm_atoms)),
      inv_perm(std::move(other.inv_perm)),
      near_plan(std::move(other.near_plan)),
      m2l_pairs(std::move(other.m2l_pairs)),
      m2l_unique_r(std::move(other.m2l_unique_r)),
      m2l_unique_cos_theta(std::move(other.m2l_unique_cos_theta)),
      m2l_d_tables_f64(std::move(other.m2l_d_tables_f64)),
      m2l_gax_tables_f64(std::move(other.m2l_gax_tables_f64)),
      gpu_ctx(std::exchange(other.gpu_ctx, nullptr)),
      m2l_f32_overflow(other.m2l_f32_overflow) {
    rekey_fmm_aux(&other, *this);
}

FmmPlan& FmmPlan::operator=(FmmPlan&& other) noexcept {
    if (this == &other) return *this;
    release_fmm_plan_gpu_ctx(*this);
    erase_fmm_aux(this);
    n_atoms = std::exchange(other.n_atoms, 0);
    max_lmax = std::exchange(other.max_lmax, 0);
    n_dim = std::exchange(other.n_dim, 0);
    max_p = other.max_p;
    n_levels = std::exchange(other.n_levels, 0);
    k_tilde = other.k_tilde;
    multipole_error_bound = other.multipole_error_bound;
    atom_lmax = std::move(other.atom_lmax);
    atom_offset = std::move(other.atom_offset);
    boxes = std::move(other.boxes);
    level_box_begin = std::move(other.level_box_begin);
    perm_atoms = std::move(other.perm_atoms);
    inv_perm = std::move(other.inv_perm);
    near_plan = std::move(other.near_plan);
    m2l_pairs = std::move(other.m2l_pairs);
    m2l_unique_r = std::move(other.m2l_unique_r);
    m2l_unique_cos_theta = std::move(other.m2l_unique_cos_theta);
    m2l_d_tables_f64 = std::move(other.m2l_d_tables_f64);
    m2l_gax_tables_f64 = std::move(other.m2l_gax_tables_f64);
    gpu_ctx = std::exchange(other.gpu_ctx, nullptr);
    m2l_f32_overflow = other.m2l_f32_overflow;
    rekey_fmm_aux(&other, *this);
    return *this;
}

std::shared_ptr<FmmPlan> build_fmm_plan(const ClusterSpec& cluster,
                                        c64 k_tilde,
                                        const FmmConfig& fmm_cfg,
                                        const PropagatorConfig& prop_cfg,
                                        const TMatrixTable* tmat,
                                        int energy_idx,
                                        StageTimings* timings) {
    auto t0 = std::chrono::steady_clock::now();
    auto plan = std::make_shared<FmmPlan>();

    // Single-knob FMM3D-style precision selector: when fmm_eps > 0, auto-choose (p, mac_theta)
    FmmConfig eff_fmm_cfg = fmm_cfg;
    if (eff_fmm_cfg.fmm_eps > 0.0) {
        if (eff_fmm_cfg.fmm_eps <= 1e-6) {
            eff_fmm_cfg.multipole_order = std::max(eff_fmm_cfg.multipole_order, 14);
            eff_fmm_cfg.mac_theta = std::min(eff_fmm_cfg.mac_theta, 0.45);
        } else if (eff_fmm_cfg.fmm_eps <= 1e-4) {
            eff_fmm_cfg.multipole_order = 12;
            eff_fmm_cfg.mac_theta = 0.55;
        } else if (eff_fmm_cfg.fmm_eps <= 1e-3) {
            eff_fmm_cfg.multipole_order = 10;
            eff_fmm_cfg.mac_theta = 0.60;
        } else {
            eff_fmm_cfg.multipole_order = 8;
            eff_fmm_cfg.mac_theta = 0.65;
        }
    }

    int n_atoms = cluster.n_atoms();
    plan->n_atoms = n_atoms;
    plan->k_tilde = k_tilde;
    plan->max_p = std::clamp(eff_fmm_cfg.multipole_order, 0, 31);
    plan->atom_lmax.resize(n_atoms);
    plan->atom_offset.assign(n_atoms + 1, 0);

    int max_lmax = cluster.l_max;
    for (int a = 0; a < n_atoms; ++a) {
        int la = cluster.atom_lmax(a);
        if (tmat != nullptr && !tmat->per_atom_lmax.empty()) {
            la = std::min(la, tmat->atom_effective_lmax(energy_idx, a, n_atoms));
        }
        plan->atom_lmax[a] = la;
        if (la > max_lmax) max_lmax = la;
        plan->atom_offset[a + 1] = plan->atom_offset[a] + n_channels(la);
    }
    plan->max_lmax = max_lmax;
    plan->n_dim = plan->atom_offset.back();

    if (n_atoms == 0) {
        plan->n_levels = 0;
        plan->level_box_begin = {0};
        plan->near_plan = build_rtr_plan(cluster, k_tilde, prop_cfg, tmat, energy_idx, nullptr);
        if (timings) timings->fmm_build_ms += elapsed_ms(t0);
        return plan;
    }

    if (std::max(max_lmax, plan->max_p) > 31 && n_atoms > 1) {
        // Clamp table safety to wigner_d capacity (l<=63 -> max_p<=31 since 2*max_p<=62)
        if (max_lmax > 63) {
            throw std::invalid_argument("build_fmm_plan: max_lmax > 63 exceeds Wigner-d capacity");
        }
    }

    // 1. Build Octree Level-by-Level
    double xmin = 1e300, ymin = 1e300, zmin = 1e300;
    double xmax = -1e300, ymax = -1e300, zmax = -1e300;
    for (int a = 0; a < n_atoms; ++a) {
        xmin = std::min(xmin, cluster.atoms[a].x);
        xmax = std::max(xmax, cluster.atoms[a].x);
        ymin = std::min(ymin, cluster.atoms[a].y);
        ymax = std::max(ymax, cluster.atoms[a].y);
        zmin = std::min(zmin, cluster.atoms[a].z);
        zmax = std::max(zmax, cluster.atoms[a].z);
    }
    double root_cx = 0.5 * (xmin + xmax);
    double root_cy = 0.5 * (ymin + ymax);
    double root_cz = 0.5 * (zmin + zmax);
    double cur_hx = 0.5 * (xmax - xmin) + 0.01;
    double cur_hy = 0.5 * (ymax - ymin) + 0.01;
    double cur_hz = 0.5 * (zmax - zmin) + 0.01;
    double root_half = std::max({cur_hx, cur_hy, cur_hz});

    plan->perm_atoms.resize(n_atoms);
    for (int a = 0; a < n_atoms; ++a) plan->perm_atoms[a] = a;

    FmmBox root;
    root.box_id = 0;
    root.level = 0;
    root.parent = -1;
    root.cx = root_cx;
    root.cy = root_cy;
    root.cz = root_cz;
    root.half_size = root_half;
    root.atom_begin = 0;
    root.atom_end = n_atoms;
    root.multipole_p = plan->max_p;
    plan->boxes.push_back(root);
    plan->level_box_begin.push_back(0);

    int leaf_cap = std::max(1, fmm_cfg.leaf_max_atoms);
    int lev_begin = 0;
    int lev_end = 1;
    int level = 0;
    std::vector<int> oct_buf[8];

    while (lev_begin < lev_end) {
        plan->level_box_begin.push_back(lev_end);
        if (level >= 14) break;
        double hmax = std::max({cur_hx, cur_hy, cur_hz});
        if (hmax <= 1e-6) break;
        bool sx = (cur_hx > 0.60 * hmax);
        bool sy = (cur_hy > 0.60 * hmax);
        bool sz = (cur_hz > 0.60 * hmax);
        if (!sx && !sy && !sz) sx = sy = sz = true;
        double chx = sx ? 0.5 * cur_hx : cur_hx;
        double chy = sy ? 0.5 * cur_hy : cur_hy;
        double chz = sz ? 0.5 * cur_hz : cur_hz;
        double child_hs = std::max({chx, chy, chz});
        int next_lev_start = static_cast<int>(plan->boxes.size());

        for (int bid = lev_begin; bid < lev_end; ++bid) {
            int a0 = plan->boxes[bid].atom_begin;
            int a1 = plan->boxes[bid].atom_end;
            if (a1 - a0 <= leaf_cap) continue;

            double cx = plan->boxes[bid].cx;
            double cy = plan->boxes[bid].cy;
            double cz = plan->boxes[bid].cz;
            for (int oct = 0; oct < 8; ++oct) oct_buf[oct].clear();
            for (int idx = a0; idx < a1; ++idx) {
                int a = plan->perm_atoms[idx];
                int oct = (sx && cluster.atoms[a].x >= cx ? 1 : 0) |
                          (sy && cluster.atoms[a].y >= cy ? 2 : 0) |
                          (sz && cluster.atoms[a].z >= cz ? 4 : 0);
                oct_buf[oct].push_back(a);
            }

            int pos = a0;
            for (int oct = 0; oct < 8; ++oct) {
                if (oct_buf[oct].empty()) continue;
                int child_id = static_cast<int>(plan->boxes.size());
                int cnt = static_cast<int>(oct_buf[oct].size());
                std::copy_n(oct_buf[oct].data(), cnt, plan->perm_atoms.data() + pos);

                FmmBox ch;
                ch.box_id = child_id;
                ch.level = level + 1;
                ch.parent = bid;
                ch.cx = sx ? (cx + ((oct & 1) ? chx : -chx)) : cx;
                ch.cy = sy ? (cy + ((oct & 2) ? chy : -chy)) : cy;
                ch.cz = sz ? (cz + ((oct & 4) ? chz : -chz)) : cz;
                ch.half_size = child_hs;
                ch.atom_begin = pos;
                ch.atom_end = pos + cnt;
                ch.multipole_p = plan->max_p;
                plan->boxes[bid].children[oct] = child_id;
                plan->boxes.push_back(ch);
                pos += cnt;
            }
        }

        int next_lev_end = static_cast<int>(plan->boxes.size());
        if (next_lev_end == next_lev_start) break;
        lev_begin = next_lev_start;
        lev_end = next_lev_end;
        cur_hx = chx;
        cur_hy = chy;
        cur_hz = chz;
        ++level;
    }
    plan->n_levels = static_cast<int>(plan->level_box_begin.size()) - 1;

    plan->inv_perm.resize(n_atoms);
    for (int i = 0; i < n_atoms; ++i) plan->inv_perm[plan->perm_atoms[i]] = i;

    int n_boxes = static_cast<int>(plan->boxes.size());
    std::vector<double> r_eff(n_boxes, 0.0);
    std::vector<int> box_lmax(n_boxes, 0);
    std::vector<uint8_t> is_leaf(n_boxes, 1);
    for (int bid = 0; bid < n_boxes; ++bid) {
        const auto& bx = plan->boxes[bid];
        for (int oct = 0; oct < 8; ++oct) {
            if (bx.children[oct] >= 0) {
                is_leaf[bid] = 0;
                break;
            }
        }
        int max_bl = 0;
        double max_r2 = 0.0;
        for (int idx = bx.atom_begin; idx < bx.atom_end; ++idx) {
            int a = plan->perm_atoms[idx];
            double dx = cluster.atoms[a].x - bx.cx;
            double dy = cluster.atoms[a].y - bx.cy;
            double dz = cluster.atoms[a].z - bx.cz;
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > max_r2) max_r2 = r2;
            max_bl = std::max(max_bl, plan->atom_lmax[a]);
        }
        box_lmax[bid] = max_bl;
        r_eff[bid] = std::sqrt(max_r2);
    }

    // 2. Dual-Tree Partition of ALL pairs (A, B) into Disjoint U-list and M2L V-list
    double mac_theta = std::clamp(eff_fmm_cfg.mac_theta, 0.1, 0.99);
    double k_r = std::abs(k_tilde.real());
    double k_i = k_tilde.imag();
    double max_pair_bound = 0.0;
    std::vector<int> pair_pw_order;
    bool any_sph = false;

    auto is_well_separated = [&](int aid, int bid, double& d_out, double& rho_out,
                                 double& d_min_out, int& pw_ord_out) -> bool {
        if (aid == bid) return false;
        const auto& A = plan->boxes[aid];
        const auto& B = plan->boxes[bid];
        double dx = A.cx - B.cx, dy = A.cy - B.cy, dz = A.cz - B.cz;
        d_out = std::sqrt(dx * dx + dy * dy + dz * dz);
        double r_sum = r_eff[aid] + r_eff[bid];
        if (d_out <= r_sum + 1e-12) return false;
        rho_out = r_sum / d_out;
        d_min_out = d_out - r_sum;
        if (rho_out > mac_theta) return false;

        int p_eff = std::min(A.multipole_p, B.multipole_p);
        double kr_rmax = k_r * std::max(r_eff[aid], r_eff[bid]);
        int lmax_pair = std::max(box_lmax[aid], box_lmax[bid]);
        double sph_cap = std::max(0.5, 0.25 * static_cast<double>(std::max(0, p_eff - lmax_pair)));
        if (kr_rmax <= std::min(0.42 * static_cast<double>(p_eff), sph_cap)) {
            pw_ord_out = 0;
            return true;
        }

        // High-frequency Helmholtz regime: Rokhlin diagonal plane-wave expansion
        double xe = k_r * r_sum + static_cast<double>(box_lmax[aid] + box_lmax[bid]);
        double alpha_eb = std::max(0.5, 0.25 * static_cast<double>(p_eff) - 0.3);
        int L_min_req = static_cast<int>(std::ceil(xe + 0.75 * std::cbrt(std::max(1.0, xe))));
        int L_pw = static_cast<int>(std::ceil(xe + alpha_eb * std::cbrt(std::max(1.0, xe))));
        int L_cap = static_cast<int>(std::floor(k_r * d_out + 0.90 * std::cbrt(std::max(1.0, k_r * d_out))));
        if (k_r * d_out >= 14.0 && L_pw <= L_cap) {
            int ord = std::max(1, std::clamp(L_pw, L_min_req, L_cap));
            if (std::min(A.level, B.level) <= 2 && ord > 112) {
                return false;
            }
            pw_ord_out = ord;
            return true;
        }
        return false;
    };

    std::vector<std::pair<int, int>> stack;
    stack.reserve(4096);
    stack.emplace_back(0, 0);

    while (!stack.empty()) {
        auto [aid, bid] = stack.back();
        stack.pop_back();

        double d = 0.0, rho = 0.0, d_min = 0.0;
        int pw_ord = 0;
        if (is_well_separated(aid, bid, d, rho, d_min, pw_ord)) {
            double imfp_att = (k_i > 0.0) ? std::exp(-k_i * d_min) : 1.0;
            if (k_i > 0.0 && imfp_att < fmm_cfg.imfp_prune_tau) {
                max_pair_bound = std::max(max_pair_bound, imfp_att);
                continue;
            }
            const auto& A = plan->boxes[aid];
            const auto& B = plan->boxes[bid];
            int p_eff = std::min(A.multipole_p, B.multipole_p);
            double bnd = std::pow(rho, p_eff + 1) / std::max(1.0 - rho, 1e-12) * imfp_att;
            if (pw_ord > 0) {
                double alpha_eb = std::max(0.5, 0.25 * static_cast<double>(p_eff) - 0.3);
                double pw_tail = std::exp(-1.5 * alpha_eb * alpha_eb) * imfp_att;
                bnd = std::max(bnd, pw_tail);
            }
            max_pair_bound = std::max(max_pair_bound, bnd);

            FmmPlan::M2LPair mp;
            mp.target_box = aid;
            mp.source_box = bid;
            mp.r_ab = d;
            mp.cos_theta = std::clamp((A.cz - B.cz) / d, -1.0, 1.0);
            mp.phi = std::atan2(A.cy - B.cy, A.cx - B.cx);
            plan->boxes[aid].v_list.push_back(bid);
            plan->m2l_pairs.push_back(mp);
            pair_pw_order.push_back(pw_ord);
            if (pw_ord == 0) any_sph = true;
            continue;
        }

        if (is_leaf[aid] && is_leaf[bid]) {
            plan->boxes[aid].u_list.push_back(bid);
        } else if (is_leaf[aid] || (!is_leaf[bid] && r_eff[bid] >= r_eff[aid])) {
            const auto& B = plan->boxes[bid];
            for (int oct = 0; oct < 8; ++oct) {
                if (B.children[oct] >= 0) stack.emplace_back(aid, B.children[oct]);
            }
        } else {
            const auto& A = plan->boxes[aid];
            for (int oct = 0; oct < 8; ++oct) {
                if (A.children[oct] >= 0) stack.emplace_back(A.children[oct], bid);
            }
        }
    }

    plan->multipole_error_bound = max_pair_bound;

    // 3. Deduplicate M2L geometries & compute M2L tables
    int n_m2l = static_cast<int>(plan->m2l_pairs.size());
    std::vector<double> m_r(n_m2l), m_ct(n_m2l);
    for (int i = 0; i < n_m2l; ++i) {
        m_r[i] = plan->m2l_pairs[i].r_ab;
        m_ct[i] = plan->m2l_pairs[i].cos_theta;
    }
    std::vector<int> mr_idx, mct_idx;
    deduplicate_fmm_values(m_r, prop_cfg.enable_k3_dedup, prop_cfg.dedup_tol, mr_idx, plan->m2l_unique_r);
    deduplicate_fmm_values(m_ct, prop_cfg.enable_k3_dedup, prop_cfg.dedup_tol, mct_idx, plan->m2l_unique_cos_theta);
    for (int i = 0; i < n_m2l; ++i) {
        plan->m2l_pairs[i].r_id = mr_idx[i];
        plan->m2l_pairs[i].theta_id = mct_idx[i];
    }

    if (any_sph) {
        compute_fmm_d_tables(plan->max_p, plan->m2l_unique_cos_theta, plan->m2l_d_tables_f64);
        compute_axial_tables(plan->max_p, k_tilde, plan->m2l_unique_r, false, plan->m2l_gax_tables_f64);
    }

    // 4. Build Exact Near-Field U-list RTR Plan + Cache Tree Shift Auxiliary Tables
    plan->near_plan = build_near_field_rtr_plan(cluster, *plan, k_tilde, prop_cfg);
    auto aux = build_tree_aux(*plan, cluster, pair_pw_order, fmm_cfg.device);
    plan->m2l_f32_overflow = (plan->near_plan && plan->near_plan->gax_f32_overflow);
    if (!plan->m2l_f32_overflow) {
        for (const auto& v : plan->m2l_gax_tables_f64) {
            float fre = static_cast<float>(v.real()), fim = static_cast<float>(v.imag());
            if (!std::isfinite(fre) || !std::isfinite(fim) ||
                std::abs(v.real()) > 1e30 || std::abs(v.imag()) > 1e30) {
                plan->m2l_f32_overflow = true;
                break;
            }
        }
    }
    store_fmm_aux(*plan, cluster, aux);

    if (timings) {
        timings->fmm_build_ms += elapsed_ms(t0);
    }
    return plan;
}

void update_fmm_energy(FmmPlan& plan,
                       const ClusterSpec& cluster,
                       c64 k_tilde,
                       const FmmConfig& fmm_cfg,
                       const PropagatorConfig& prop_cfg,
                       const TMatrixTable* tmat,
                       int energy_idx) {
    int n_atoms = cluster.n_atoms();
    bool same_lmax = (plan.n_atoms == n_atoms);
    if (same_lmax) {
        for (int a = 0; a < n_atoms; ++a) {
            int la = cluster.atom_lmax(a);
            if (tmat != nullptr && !tmat->per_atom_lmax.empty()) {
                la = std::min(la, tmat->atom_effective_lmax(energy_idx, a, n_atoms));
            }
            if (plan.atom_lmax[a] != la) {
                same_lmax = false;
                break;
            }
        }
    }

    auto old_aux = fetch_fmm_aux(plan);
    bool needs_pw_rebuild = !old_aux || old_aux->has_pw ||
                            (std::abs(k_tilde.real()) * old_aux->max_sph_r_eff >
                             0.90 * static_cast<double>(plan.max_p) + 1.0);
    if (!same_lmax || needs_pw_rebuild || fmm_cfg.multipole_order != plan.max_p ||
        prop_cfg.enable_k5_prune || prop_cfg.enable_k5_ltrunc ||
        prop_cfg.enable_cdw_edges || fmm_cfg.imfp_prune_tau > 0.0) {
        // Safely rebuild if IMFP pruning, adaptive l_max, or wideband Helmholtz regime may alter tree partitioning
        auto rebuilt = build_fmm_plan(cluster, k_tilde, fmm_cfg, prop_cfg, tmat, energy_idx, nullptr);
        plan = std::move(*rebuilt);
        return;
    }

    release_fmm_plan_gpu_ctx(plan);
    plan.k_tilde = k_tilde;
    if (old_aux->has_sph) {
        compute_axial_tables(plan.max_p, k_tilde, plan.m2l_unique_r, false, plan.m2l_gax_tables_f64);
    }
    if (plan.near_plan) {
        update_rtr_energy(*plan.near_plan, cluster, k_tilde, prop_cfg, tmat, energy_idx);
    }
    auto new_aux = refresh_tree_aux_energy(plan, old_aux);
    new_aux->device_mode = fmm_cfg.device;
    new_aux->use_gpu_near = (fmm_cfg.device == DeviceMode::GPU);
    store_fmm_aux(plan, cluster, new_aux);
}

bool export_fmm_host_tables(const FmmPlan& plan,
                            const ClusterSpec& cluster,
                            FmmHostTables& out) {
    (void)cluster;
    out = FmmHostTables{};
    if (plan.n_atoms <= 0 || plan.boxes.empty()) return false;
    auto aux = fetch_fmm_aux(plan);
    if (!aux) return false;

    int n_atoms = plan.n_atoms;
    int n_boxes = static_cast<int>(plan.boxes.size());

    out.n_atoms = n_atoms;
    out.n_boxes = n_boxes;
    out.n_levels = plan.n_levels;
    out.n_dim = plan.n_dim;
    out.max_lmax = plan.max_lmax;
    out.max_p = plan.max_p;
    out.table_lmax = aux->table_lmax;
    out.k_tilde = plan.k_tilde;
    out.has_pw = aux->has_pw;
    out.has_sph = aux->has_sph;

    out.box_level.resize(n_boxes);
    out.box_parent.resize(n_boxes);
    out.box_children.resize(static_cast<size_t>(n_boxes) * 8);
    out.atom_begin.resize(n_boxes);
    out.atom_end.resize(n_boxes);
    out.box_multipole_p.resize(n_boxes);
    out.box_cx.resize(n_boxes);
    out.box_cy.resize(n_boxes);
    out.box_cz.resize(n_boxes);
    out.box_half_size.resize(n_boxes);
    out.box_r_eff.resize(n_boxes);
    for (int b = 0; b < n_boxes; ++b) {
        const FmmBox& bx = plan.boxes[b];
        out.box_level[b] = bx.level;
        out.box_parent[b] = bx.parent;
        for (int oct = 0; oct < 8; ++oct) {
            out.box_children[static_cast<size_t>(b) * 8 + oct] = bx.children[oct];
        }
        out.atom_begin[b] = bx.atom_begin;
        out.atom_end[b] = bx.atom_end;
        out.box_multipole_p[b] = bx.multipole_p;
        out.box_cx[b] = static_cast<float>(bx.cx);
        out.box_cy[b] = static_cast<float>(bx.cy);
        out.box_cz[b] = static_cast<float>(bx.cz);
        out.box_half_size[b] = static_cast<float>(bx.half_size);
        out.box_r_eff[b] = (b < static_cast<int>(aux->box_r_eff.size()))
            ? static_cast<float>(aux->box_r_eff[b]) : 0.0f;
    }

    out.perm_atoms = plan.perm_atoms;
    out.inv_perm = plan.inv_perm;
    out.atom_lmax = plan.atom_lmax;
    out.atom_offset = plan.atom_offset;
    out.box_pw_grid = aux->has_pw ? aux->box_pw_grid : std::vector<int>(n_boxes, -1);
    out.atom_pw_leaf = aux->has_pw ? aux->atom_pw_leaf : std::vector<int>(n_atoms, -1);
    out.level_box_begin = plan.level_box_begin;
    out.leaf_boxes = aux->leaf_boxes;

    out.rel_x.resize(n_atoms);
    out.rel_y.resize(n_atoms);
    out.rel_z.resize(n_atoms);
    for (int a = 0; a < n_atoms; ++a) {
        out.rel_x[a] = static_cast<float>(aux->rel_x[a]);
        out.rel_y[a] = static_cast<float>(aux->rel_y[a]);
        out.rel_z[a] = static_cast<float>(aux->rel_z[a]);
    }

    out.pw_src_box = aux->pw_src_box;
    out.pw_tgt_box = aux->pw_tgt_box;
    out.sph_src_box = aux->sph_src_box;
    out.sph_tgt_box = aux->sph_tgt_box;

    auto to_f32 = [](const std::vector<double>& src) {
        std::vector<float> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = static_cast<float>(src[i]);
        return dst;
    };

    if (aux->has_pw) {
        int n_grids = static_cast<int>(aux->pw_grids.size());
        out.pw_grids.resize(n_grids);
        int y_stride = n_channels(plan.max_lmax);
        int em_stride = 2 * plan.max_lmax + 1;
        for (int gi = 0; gi < n_grids; ++gi) {
            const PwLevelGrid& sg = aux->pw_grids[gi];
            PwGridHostData& dg = out.pw_grids[gi];
            dg.level = sg.level;
            dg.L = sg.L;
            dg.n_theta = sg.n_th;
            dg.n_phi = sg.n_ph;
            dg.Q = sg.Q;
            dg.y_phi0_stride = y_stride;
            dg.e_m_phi_stride = em_stride;
            dg.sx = to_f32(sg.sx);
            dg.sy = to_f32(sg.sy);
            dg.sz = to_f32(sg.sz);
            dg.w_unit = to_f32(sg.w_unit);
            dg.ct = to_f32(sg.ct);
            dg.sth = to_f32(sg.sth);
            dg.w_th = to_f32(sg.w_th);
            dg.phi = to_f32(sg.phi);
            dg.cph = to_f32(sg.cph);
            dg.sph = to_f32(sg.sph);
            dg.y_phi0_f32 = sg.y_phi0_f32;
            dg.e_pos_m_phi_f32 = sg.e_pos_m_phi_f32;
            dg.e_neg_m_phi_f32 = sg.e_neg_m_phi_f32;
        }

        out.pw_interps.resize(aux->pw_interps.size());
        for (size_t ii = 0; ii < aux->pw_interps.size(); ++ii) {
            const PwInterp& si = aux->pw_interps[ii];
            PwInterpHostData& di = out.pw_interps[ii];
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
            di.even_abs_m = si.even_abs_m;
            di.odd_abs_m = si.odd_abs_m;
            di.E_fwd_even_f32 = si.E_fwd_even_f32;
            di.E_fwd_odd_f32 = si.E_fwd_odd_f32;
            di.E_bwd_even_f32 = si.E_bwd_even_f32;
            di.E_bwd_odd_f32 = si.E_bwd_odd_f32;
            di.I_even_f32 = si.I_even_f32;
            di.I_odd_f32 = si.I_odd_f32;
        }
        out.interp_lookup = aux->interp_lookup;

        out.pw_M_off = aux->pw_M_off;
        out.pw_L_off = aux->pw_L_off;
        out.pw_M_tot = aux->pw_M_tot;
        out.pw_L_tot = aux->pw_L_tot;

        out.pw_m2m_shifts = aux->pw_m2m.shifts;
        out.pw_l2l_shifts = aux->pw_l2l.shifts;
        out.pw_m2m_shift_offsets = aux->pw_m2m.shift_offsets;
        out.pw_m2m_shift_tables = aux->pw_m2m.tables_f32;
        out.pw_l2l_shift_offsets = aux->pw_l2l.shift_offsets;
        out.pw_l2l_shift_tables = aux->pw_l2l.tables_f32;

        out.pw_grid_m2l.resize(n_grids);
        for (int gf = 0; gf < n_grids; ++gf) {
            const PwGridM2L& sm = aux->pw_grid_m2l[gf];
            PwGridM2LHostData& dm = out.pw_grid_m2l[gf];
            dm.g_id = sm.g_id;
            dm.n_tg = static_cast<int>(sm.tgroups.size());
            dm.Q = aux->pw_grids[gf].Q;
            dm.tgroups.resize(sm.tgroups.size());
            for (size_t it = 0; it < sm.tgroups.size(); ++it) {
                dm.tgroups[it] = {sm.tgroups[it].r_id,
                                  static_cast<float>(sm.tgroups[it].dx),
                                  static_cast<float>(sm.tgroups[it].dy),
                                  static_cast<float>(sm.tgroups[it].dz),
                                  sm.tgroups[it].L_pos,
                                  sm.tgroups[it].L_neg};
            }
            dm.pairs.resize(sm.pairs.size());
            for (size_t ip = 0; ip < sm.pairs.size(); ++ip) {
                dm.pairs[ip] = {sm.pairs[ip].target_box, sm.pairs[ip].source_box,
                                sm.pairs[ip].tg_id, sm.pairs[ip].sign};
            }
            dm.fwd_boxes = sm.fwd_boxes;
            dm.fwd_ptr = sm.fwd_ptr;
            dm.fwd_idx = sm.fwd_idx;
            dm.rev_boxes = sm.rev_boxes;
            dm.rev_ptr = sm.rev_ptr;
            dm.rev_idx = sm.rev_idx;
            dm.has_T_pw = sm.has_T_pw;
            if (sm.has_T_pw) dm.T_pw = sm.T_pw_f32;
        }

        int n_ur = static_cast<int>(aux->pw_t_coeff_by_r.size());
        out.pw_t_coeff_ptr.assign(n_ur + 1, 0);
        for (int ir = 0; ir < n_ur; ++ir) {
            out.pw_t_coeff_ptr[ir + 1] = out.pw_t_coeff_ptr[ir] + static_cast<int>(aux->pw_t_coeff_by_r[ir].size());
        }
        out.pw_t_coeff_vals.resize(out.pw_t_coeff_ptr.back());
        for (int ir = 0; ir < n_ur; ++ir) {
            int p0 = out.pw_t_coeff_ptr[ir];
            const auto& row = aux->pw_t_coeff_by_r[ir];
            for (size_t k = 0; k < row.size(); ++k) {
                out.pw_t_coeff_vals[p0 + static_cast<int>(k)] = c32(
                    static_cast<float>(row[k].real()), static_cast<float>(row[k].imag()));
            }
        }
    }

    if (aux->has_sph) {
        auto pack_shift_vec = [](const std::vector<TreeShiftRef>& src, std::vector<SphShiftHostRef>& dst) {
            dst.resize(src.size());
            for (size_t i = 0; i < src.size(); ++i) {
                dst[i] = {src[i].r_idx, src[i].th_idx, static_cast<float>(src[i].phi)};
            }
        };
        pack_shift_vec(aux->p2m_shift, out.p2m_shift);
        pack_shift_vec(aux->l2p_shift, out.l2p_shift);
        pack_shift_vec(aux->m2m_shift, out.m2m_shift);
        pack_shift_vec(aux->l2l_shift, out.l2l_shift);
        out.shift_d_f32 = aux->shift_d_f32;
        out.shift_jax_f32 = aux->shift_jax_f32;

        int n_sph = static_cast<int>(aux->sph_pair_indices.size());
        out.sph_m2l_pairs.resize(n_sph);
        for (int k = 0; k < n_sph; ++k) {
            const auto& mp = plan.m2l_pairs[aux->sph_pair_indices[k]];
            out.sph_m2l_pairs[k] = {mp.target_box, mp.source_box, mp.r_id, mp.theta_id, static_cast<float>(mp.phi)};
        }
        out.sph_m2l_fwd_ptr = aux->m2l_fwd_ptr;
        out.sph_m2l_fwd_pair_idx = aux->m2l_fwd_sph_idx;
        out.sph_m2l_rev_ptr = aux->m2l_rev_ptr;
        out.sph_m2l_rev_pair_idx = aux->m2l_rev_sph_idx;
        out.m2l_d_f32 = aux->m2l_d_f32;
        out.m2l_gax_f32 = aux->m2l_gax_f32;
    }

    return true;
}

void apply_g0_fmm(const FmmPlan& plan, const c64* X, c64* Y, int q,
                  bool transpose, bool conjugate) {
    apply_g0_fmm_impl<double, c64>(plan, X, Y, q, transpose, conjugate);
}

void apply_g0_fmm_f32(const FmmPlan& plan, const c32* X, c32* Y, int q,
                      bool transpose, bool conjugate) {
    if (plan.m2l_f32_overflow || (plan.near_plan && plan.near_plan->gax_f32_overflow)) {
        size_t sz = static_cast<size_t>(plan.n_dim) * std::max(0, q);
        std::vector<c64> X64(sz), Y64(sz);
        for (size_t i = 0; i < sz; ++i) X64[i] = c64(X[i].real(), X[i].imag());
        apply_g0_fmm_impl<double, c64>(plan, X64.data(), Y64.data(), q, transpose, conjugate);
        for (size_t i = 0; i < sz; ++i) Y[i] = c32(static_cast<float>(Y64[i].real()), static_cast<float>(Y64[i].imag()));
        return;
    }
    apply_g0_fmm_impl<float, c32>(plan, X, Y, q, transpose, conjugate);
}

} // namespace korringa
