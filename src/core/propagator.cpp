/**
 * @file propagator.cpp
 * @brief Exact variable-block Rotate-Translate-Rotate (RTR) free propagator G^0 and
 *        algebraic transpose (G^0)^T, Crystal Bond-Shell batched BLAS3 GEMM (Shell-GEMM),
 *        x86-64 runtime-dispatched AVX-512 / AVX2+FMA Planar SIMD operators, dense
 *        system/subblock assembly, and Rehr-Albers Directed Edge-State DP + Wynn-epsilon.
 *
 * Physics & Algorithmic Design:
 *   - Axial Gaunt Decomposition (Danos & Maximon 1965; Korringa 1947; Kohn & Rostoker 1954):
 *       G^0(R_{ab}) = E(alpha)^* D(beta) G^0_ax(r) D(beta)^T E(alpha)
 *     using symmetric storage of m >= 0 blocks in G^0_ax(r) via (G_ax^{-m}) = (G_ax^{+m})
 *     and parity symmetry (G_ax^m)_{l', l} = (-1)^{l - l'} (G_ax^m)_{l, l'}.
 *   - Exact Algebraic Transpose for Helmholtz Reciprocity (Pendry 1976; Barton & Shirley 1985):
 *       (G^0_{ab})^T = E(alpha) D(beta) G^0_ax(r)^T D(beta)^T E(alpha)^*
 *     differing critically in conjugation & azimuthal twist signs from Hermitian (G^0)^H.
 *   - Crystal Bond-Shell Batching (Shell-GEMM):
 *     Pairs (a <- b) sharing identical displacement vectors (dx, dy, dz) within
 *     shell_gemm_tol_A are clustered into BondShells and evaluated as stacked
 *     BLAS3 matrix-matrix products (SingleThreadBlasGuard + zgemm_/cgemm_),
 *     converting irregular sparse RTR sweeps into peak-FMA cache-resident GEMM.
 *   - Rehr-Albers Separable Curved-Wave Edge-State DP (Rehr & Albers 1990; Wynn 1956):
 *     Weighted SVD modes on axial G_ax(r) of order nu in [0..6] (N_lambda <= 28)
 *     factorized per-bond in O(N_at^2 * N_lambda * n_ch) with exact single-scattering
 *     bootstrap and optional scalar Wynn-epsilon Pade resummation across orders.
 *
 * References:
 *   - J. Korringa, Physica 13, 392 (1947); W. Kohn and N. Rostoker, Phys. Rev. 94, 1111 (1954)
 *   - M. Danos and L. C. Maximon, J. Math. Phys. 6, 766 (1965)
 *   - J. J. Rehr and R. C. Albers, Phys. Rev. B 41, 8139 (1990)
 *   - P. Wynn, Math. Tables Aids Comput. 10, 91 (1956)
 *   - C. Brouder et al., Phys. Rev. B 37, 2430 (1988)
 */

#include "korringa/propagator.hpp"
#include "korringa/cuda_backend.hpp"
#include "korringa/post.hpp"
#include "korringa/potential.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

extern "C" {
void zgemm_(const char* transa, const char* transb,
            const int* m, const int* n, const int* k,
            const korringa::c64* alpha, const korringa::c64* a, const int* lda,
            const korringa::c64* b, const int* ldb,
            const korringa::c64* beta, korringa::c64* c, const int* ldc);
void cgemm_(const char* transa, const char* transb,
            const int* m, const int* n, const int* k,
            const korringa::c32* alpha, const korringa::c32* a, const int* lda,
            const korringa::c32* b, const int* ldb,
            const korringa::c32* beta, korringa::c32* c, const int* ldc);
void zgesvd_(const char* jobu, const char* jobvt,
             const int* m, const int* n,
             korringa::c64* a, const int* lda,
             double* s,
             korringa::c64* u, const int* ldu,
             korringa::c64* vt, const int* ldvt,
             korringa::c64* work, const int* lwork,
             double* rwork, int* info);
}

namespace korringa {

namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Compact index in [0 .. (l_max+1)^2 - 1] ordered by m = 0, +1, -1, +2, -2, ...
constexpr int axial_ml_offset(int l_max, int m) noexcept {
    if (m == 0) return 0;
    int k = (m > 0) ? m : -m;
    int base = (2 * k - 1) * (l_max + 1) - k * (k - 1);
    return (m > 0) ? base : (base + (l_max - k + 1));
}

// ============================================================================
// Sparse Gaunt Cache for Exact Axial Propagator G_ax(r)
// ============================================================================
struct GaxGauntEntry {
    int l = 0;
    int lp = 0;
    int offset_l_lp = 0;
    int offset_lp_l = 0;
    int lpp_begin = 0;
    int lpp_count = 0;
};

struct GaxGauntCache {
    int l_max = -1;
    std::vector<GaxGauntEntry> entries;
    std::vector<int> lpp_idx;
    std::vector<int> pow_i_phase;
    std::vector<double> weights;
};

const GaxGauntCache& get_gax_gaunt_cache(int l_max) {
    static std::mutex s_mtx;
    static std::unordered_map<int, GaxGauntCache> s_caches;
    std::lock_guard<std::mutex> lock(s_mtx);
    auto it = s_caches.find(l_max);
    if (it != s_caches.end()) return it->second;

    GaxGauntCache cache;
    cache.l_max = l_max;
    for (int m = 0; m <= l_max; ++m) {
        int m_off = gax_m_offset(l_max, m);
        int dim_m = l_max - m + 1;
        for (int l = m; l <= l_max; ++l) {
            for (int lp = m; lp <= l; ++lp) {
                GaxGauntEntry ent;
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

void compute_all_gax_tables(int l_max,
                            c64 k_tilde,
                            const std::vector<double>& unique_r,
                            std::vector<c64>& gax_f64,
                            std::vector<c32>& gax_f32,
                            bool* overflow_out = nullptr) {
    int n_r = static_cast<int>(unique_r.size());
    int gax_stride = gax_size_per_r(l_max);
    gax_f64.assign(static_cast<size_t>(n_r) * gax_stride, c64(0.0, 0.0));
    gax_f32.assign(static_cast<size_t>(n_r) * gax_stride, c32(0.0f, 0.0f));
    if (overflow_out) *overflow_out = false;
    if (n_r == 0) return;

    const GaxGauntCache& cache = get_gax_gaunt_cache(l_max);
    int n_ent = static_cast<int>(cache.entries.size());
    std::vector<uint8_t> r_overflow(static_cast<size_t>(n_r), 0);

    parallel_for(0, n_r, [&](int ir) {
        std::vector<c64> h_buf(2 * l_max + 1);
        c64 z = k_tilde * unique_r[ir];
        math::sph_hankel1_array(2 * l_max, z, h_buf.data());
        c64* out64 = gax_f64.data() + static_cast<size_t>(ir) * gax_stride;
        c32* out32 = gax_f32.data() + static_cast<size_t>(ir) * gax_stride;
        uint8_t local_ovf = 0;

        for (int ie = 0; ie < n_ent; ++ie) {
            const auto& ent = cache.entries[ie];
            c64 sum(0.0, 0.0);
            int end = ent.lpp_begin + ent.lpp_count;
            for (int k = ent.lpp_begin; k < end; ++k) {
                c64 term = h_buf[cache.lpp_idx[k]] * cache.weights[k];
                sum += math::pow_i(cache.pow_i_phase[k]) * term;
            }
            out64[ent.offset_l_lp] = sum;
            float f_re = static_cast<float>(sum.real());
            float f_im = static_cast<float>(sum.imag());
            if (!std::isfinite(f_re) || !std::isfinite(f_im) ||
                std::abs(sum.real()) > 1e30 || std::abs(sum.imag()) > 1e30) {
                local_ovf = 1;
                f_re = static_cast<float>(std::clamp(sum.real(), -1e30, 1e30));
                f_im = static_cast<float>(std::clamp(sum.imag(), -1e30, 1e30));
            }
            out32[ent.offset_l_lp] = c32(f_re, f_im);
            if (ent.l != ent.lp) {
                c64 sym = (((ent.l - ent.lp) & 1) != 0) ? -sum : sum;
                out64[ent.offset_lp_l] = sym;
                float s_re = (((ent.l - ent.lp) & 1) != 0) ? -f_re : f_re;
                float s_im = (((ent.l - ent.lp) & 1) != 0) ? -f_im : f_im;
                out32[ent.offset_lp_l] = c32(s_re, s_im);
            }
        }
        r_overflow[static_cast<size_t>(ir)] = local_ovf;
    }, 2);

    if (overflow_out) {
        for (uint8_t v : r_overflow) {
            if (v != 0) {
                *overflow_out = true;
                break;
            }
        }
    }
}

void deduplicate_values(const std::vector<double>& vals,
                        bool enable_dedup,
                        double tol,
                        std::vector<int>& idx_out,
                        std::vector<double>& unique_out) {
    int n = static_cast<int>(vals.size());
    idx_out.resize(n);
    if (n == 0) {
        unique_out.clear();
        return;
    }
    if (!enable_dedup) {
        unique_out = vals;
        for (int i = 0; i < n; ++i) idx_out[i] = i;
        return;
    }

    std::vector<std::pair<double, int>> sorted(n);
    for (int i = 0; i < n; ++i) sorted[i] = {vals[i], i};
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    unique_out.clear();
    double rep = sorted[0].first;
    int cur_id = 0;
    unique_out.push_back(rep);
    idx_out[sorted[0].second] = cur_id;

    for (int i = 1; i < n; ++i) {
        if (sorted[i].first - rep > tol) {
            rep = sorted[i].first;
            cur_id = static_cast<int>(unique_out.size());
            unique_out.push_back(rep);
        }
        idx_out[sorted[i].second] = cur_id;
    }
}

// 1st-order SU(2) Taylor displacement clustering for disordered / thermally rattled
// clusters (Conv_EYE). Groups sorted values within `tol` and stores the cluster
// centroid as the representative value to halve maximum displacement error vs left-endpoint dedup.
void cluster_values_centroid(const std::vector<double>& vals,
                             double tol,
                             std::vector<int>& idx_out,
                             std::vector<double>& unique_out) {
    int n = static_cast<int>(vals.size());
    idx_out.resize(n);
    if (n == 0) {
        unique_out.clear();
        return;
    }
    double eff_tol = std::max(0.0, tol);
    std::vector<std::pair<double, int>> sorted(n);
    for (int i = 0; i < n; ++i) sorted[i] = {vals[i], i};
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    unique_out.clear();
    double start_val = sorted[0].first;
    double sum_val = start_val;
    int count = 1;
    int cur_id = 0;
    idx_out[sorted[0].second] = cur_id;

    for (int i = 1; i < n; ++i) {
        double v = sorted[i].first;
        if (v - start_val > eff_tol) {
            unique_out.push_back(sum_val / static_cast<double>(count));
            start_val = v;
            sum_val = v;
            count = 1;
            cur_id = static_cast<int>(unique_out.size());
        } else {
            sum_val += v;
            ++count;
        }
        idx_out[sorted[i].second] = cur_id;
    }
    unique_out.push_back(sum_val / static_cast<double>(count));
}

void build_reverse_csr(int n_atoms,
                       const std::vector<int>& row_ptr,
                       const std::vector<int>& col_idx,
                       std::vector<int>& rev_col_ptr,
                       std::vector<int>& rev_target_a,
                       std::vector<int>& rev_edge_idx) {
    int n_edges = static_cast<int>(col_idx.size());
    rev_col_ptr.assign(n_atoms + 1, 0);
    for (int e = 0; e < n_edges; ++e) rev_col_ptr[col_idx[e] + 1]++;
    for (int b = 0; b < n_atoms; ++b) rev_col_ptr[b + 1] += rev_col_ptr[b];

    rev_target_a.resize(n_edges);
    rev_edge_idx.resize(n_edges);
    std::vector<int> cursor = rev_col_ptr;
    for (int a = 0; a < n_atoms; ++a) {
        for (int e = row_ptr[a]; e < row_ptr[a + 1]; ++e) {
            int b = col_idx[e];
            int pos = cursor[b]++;
            rev_target_a[pos] = a;
            rev_edge_idx[pos] = e;
        }
    }
}

void build_nn_reverse_csr(int n_atoms,
                          const std::vector<int>& nn_row_ptr,
                          const std::vector<int>& nn_edge_idx,
                          const std::vector<int>& col_idx,
                          std::vector<int>& nn_t_row_ptr,
                          std::vector<int>& nn_t_col_idx,
                          std::vector<int>& nn_t_edge_idx) {
    int n_nn = static_cast<int>(nn_edge_idx.size());
    nn_t_row_ptr.assign(n_atoms + 1, 0);
    for (int p = 0; p < n_nn; ++p) nn_t_row_ptr[col_idx[nn_edge_idx[p]] + 1]++;
    for (int b = 0; b < n_atoms; ++b) nn_t_row_ptr[b + 1] += nn_t_row_ptr[b];

    nn_t_col_idx.resize(n_nn);
    nn_t_edge_idx.resize(n_nn);
    std::vector<int> cursor = nn_t_row_ptr;
    for (int a = 0; a < n_atoms; ++a) {
        for (int p = nn_row_ptr[a]; p < nn_row_ptr[a + 1]; ++p) {
            int e = nn_edge_idx[p];
            int b = col_idx[e];
            int pos = cursor[b]++;
            nn_t_col_idx[pos] = a;
            nn_t_edge_idx[pos] = e;
        }
    }
}

void compute_born_edge_leff(const ClusterSpec& cluster,
                            const RTRPlan& plan,
                            const TMatrixTable* tmat,
                            int energy_idx,
                            const PropagatorConfig& cfg,
                            std::vector<int>& edge_l_eff) {
    int n_atoms = plan.n_atoms;
    int n_edges = plan.n_edges;
    int l_max = plan.max_lmax;
    edge_l_eff.resize(n_edges);

    if (!cfg.enable_k5_ltrunc || tmat == nullptr || n_edges == 0) {
        for (int a = 0; a < n_atoms; ++a) {
            int la = plan.atom_lmax[a];
            for (int e = plan.row_ptr[a]; e < plan.row_ptr[a + 1]; ++e) {
                int b = plan.col_idx[e];
                edge_l_eff[e] = std::min(la, plan.atom_lmax[b]);
            }
        }
        return;
    }

    int n_types = std::max(1, tmat->n_types);
    int n_r = plan.n_unique_r;
    int lp1 = l_max + 1;

    std::vector<double> gax_norm2(static_cast<size_t>(n_r) * lp1 * lp1, 0.0);
    parallel_for(0, n_r, [&](int ir) {
        const c64* g = plan.gax_tables_f64.data() + static_cast<size_t>(ir) * gax_size_per_r(l_max);
        double* dst = gax_norm2.data() + static_cast<size_t>(ir) * lp1 * lp1;
        for (int m = 0; m <= l_max; ++m) {
            int m_off = gax_m_offset(l_max, m);
            int dim = l_max - m + 1;
            double mult = (m == 0) ? 1.0 : 2.0;
            for (int l = m; l <= l_max; ++l) {
                for (int lp = m; lp <= l_max; ++lp) {
                    const c64& v = g[m_off + (l - m) * dim + (lp - m)];
                    dst[l * lp1 + lp] += mult * std::norm(v);
                }
            }
        }
    }, 4);

    std::vector<double> t2(static_cast<size_t>(n_types) * lp1, 0.0);
    for (int it = 0; it < n_types; ++it) {
        for (int l = 0; l <= std::min(l_max, tmat->l_max); ++l) {
            c64 tv = tmat->t_at(energy_idx, it, l, !tmat->t_thermal.empty());
            t2[static_cast<size_t>(it) * lp1 + l] = std::norm(tv);
        }
    }

    std::vector<int> atom_type(n_atoms, 0);
    for (int a = 0; a < n_atoms; ++a) {
        if (a < static_cast<int>(tmat->atom_to_type.size())) {
            atom_type[a] = tmat->atom_to_type[a];
        } else if (cluster.atoms[a].species_id >= 0 &&
                   cluster.atoms[a].species_id < n_types) {
            atom_type[a] = cluster.atoms[a].species_id;
        }
    }

    std::vector<int> leff_cache(static_cast<size_t>(n_r) * n_types * n_types, l_max);
    double keep_frac = 1.0 - cfg.born_ltrunc_tol;
    parallel_for(0, n_r, [&](int ir) {
        const double* gn2 = gax_norm2.data() + static_cast<size_t>(ir) * lp1 * lp1;
        std::vector<double> cum(lp1, 0.0);
        for (int ta = 0; ta < n_types; ++ta) {
            for (int tb = 0; tb < n_types; ++tb) {
                double running = 0.0;
                for (int Lc = 0; Lc <= l_max; ++Lc) {
                    double add = t2[ta * lp1 + Lc] * t2[tb * lp1 + Lc] * gn2[Lc * lp1 + Lc];
                    for (int k = 0; k < Lc; ++k) {
                        add += t2[ta * lp1 + Lc] * t2[tb * lp1 + k] * gn2[Lc * lp1 + k];
                        add += t2[ta * lp1 + k] * t2[tb * lp1 + Lc] * gn2[k * lp1 + Lc];
                    }
                    running += add;
                    cum[Lc] = running;
                }
                int chosen = l_max;
                if (running > 0.0) {
                    double target = keep_frac * running;
                    int min_l = std::min(1, l_max);
                    for (int Lc = min_l; Lc <= l_max; ++Lc) {
                        if (cum[Lc] >= target) {
                            chosen = Lc;
                            break;
                        }
                    }
                }
                leff_cache[(static_cast<size_t>(ir) * n_types + ta) * n_types + tb] = chosen;
            }
        }
    }, 2);

    parallel_for(0, n_atoms, [&](int a) {
        int la = plan.atom_lmax[a];
        int ta = atom_type[a];
        for (int e = plan.row_ptr[a]; e < plan.row_ptr[a + 1]; ++e) {
            int b = plan.col_idx[e];
            int l_pair = std::min(la, plan.atom_lmax[b]);
            int ir = plan.r_idx[e];
            int tb = atom_type[b];
            int lc = leff_cache[(static_cast<size_t>(ir) * n_types + ta) * n_types + tb];
            edge_l_eff[e] = std::min(l_pair, lc);
        }
    }, 4);
}

// ============================================================================
// Pure Free-Space Block Assembly for BondShell (O(l^4) Factorized RTR)
// ============================================================================
void assemble_pure_g0_block(int table_lmax,
                            int l_eff,
                            int max_la,
                            int max_lb,
                            float w_taper,
                            const double* d_tab,
                            const c64* g_tab,
                            double phi,
                            std::vector<c64>& G_f64,
                            std::vector<c32>& G_f32) {
    int n_ch_a = n_channels(max_la);
    int n_ch_b = n_channels(max_lb);
    size_t tot = static_cast<size_t>(n_ch_a) * n_ch_b;
    G_f64.assign(tot, c64(0.0, 0.0));
    G_f32.assign(tot, c32(0.0f, 0.0f));
    if (w_taper == 0.0f) return;

    int l_cut = std::min(l_eff, std::min(max_la, max_lb));
    int n_ch_cut = n_channels(l_cut);
    int n_mu = 2 * l_cut + 1;

    std::vector<c64> exp_pos(2 * l_cut + 1);
    for (int m = -l_cut; m <= l_cut; ++m) {
        double ang = static_cast<double>(m) * phi;
        exp_pos[m + l_cut] = c64(std::cos(ang), std::sin(ang));
    }

    // W[(mu + l_cut) * (l_cut + 1) * n_ch_cut + l * n_ch_cut + L'] = g_ax^{|mu|}(l, l') * d^{l'}_{m', mu}
    std::vector<c64> W(static_cast<size_t>(n_mu) * (l_cut + 1) * n_ch_cut, c64(0.0, 0.0));
    size_t l_stride = n_ch_cut;
    size_t mu_stride = static_cast<size_t>(l_cut + 1) * l_stride;

    for (int mu = -l_cut; mu <= l_cut; ++mu) {
        int am = std::abs(mu);
        const c64* g_blk = g_tab + gax_m_offset(table_lmax, am);
        int g_dim = table_lmax - am + 1;
        c64* W_mu = W.data() + static_cast<size_t>(mu + l_cut) * mu_stride;

        for (int lp = am; lp <= l_cut; ++lp) {
            const double* dlp = d_tab + math::wigner_d_offset(lp);
            int dim_lp = 2 * lp + 1;
            int lp0 = lp * lp;
            for (int mp_off = 0; mp_off < dim_lp; ++mp_off) {
                double dval = dlp[mp_off * dim_lp + (mu + lp)];
                int L_p = lp0 + mp_off;
                for (int l = am; l <= l_cut; ++l) {
                    const c64& gval = g_blk[(l - am) * g_dim + (lp - am)];
                    W_mu[static_cast<size_t>(l) * l_stride + L_p] = gval * dval;
                }
            }
        }
    }

    double wt = static_cast<double>(w_taper);
    for (int l = 0; l <= l_cut; ++l) {
        const double* dl = d_tab + math::wigner_d_offset(l);
        int dim_l = 2 * l + 1;
        int L0 = l * l;
        for (int m_off = 0; m_off < dim_l; ++m_off) {
            int m = m_off - l;
            int L = L0 + m_off;
            c64 row_scale = std::conj(exp_pos[m + l_cut]) * wt;
            const double* d_row = dl + m_off * dim_l;

            for (int lp = 0; lp <= l_cut; ++lp) {
                int L0p = lp * lp;
                int dim_lp = 2 * lp + 1;
                int mu_lim = std::min(l, lp);
                for (int mp_off = 0; mp_off < dim_lp; ++mp_off) {
                    int mp = mp_off - lp;
                    int L_p = L0p + mp_off;
                    c64 acc(0.0, 0.0);
                    for (int mu = -mu_lim; mu <= mu_lim; ++mu) {
                        double d1 = d_row[mu + l];
                        const c64& wv = W[static_cast<size_t>(mu + l_cut) * mu_stride +
                                          static_cast<size_t>(l) * l_stride + L_p];
                        acc += wv * d1;
                    }
                    c64 val = row_scale * acc * exp_pos[mp + l_cut];
                    size_t idx = static_cast<size_t>(L) * n_ch_b + L_p;
                    G_f64[idx] = val;
                    G_f32[idx] = c32(static_cast<float>(val.real()), static_cast<float>(val.imag()));
                }
            }
        }
    }
}

void build_bond_shells(const ClusterSpec& cluster,
                       RTRPlan& plan,
                       const PropagatorConfig& cfg) {
    plan.bond_shells.clear();
    plan.leftover_edges.clear();
    if (plan.n_edges == 0 ||
        (cfg.mode != PropagatorMode::ShellGEMM && cfg.mode != PropagatorMode::Auto)) {
        return;
    }

    int n_atoms = plan.n_atoms;
    int min_batch = std::max(2, cfg.shell_min_batch);
    double tol_A = std::max(cfg.shell_gemm_tol_A, 1e-8);

    const bool use_lattice_dedup =
        (plan.lattice_spacing_A > 0.0) &&
        (static_cast<int>(plan.lattice_coords.size()) == n_atoms * 3);

    struct EdgeInfo {
        int edge_idx = 0;
        int a = 0;
        int b = 0;
        int la = 0;
        int lb = 0;
        int l_eff = 0;
        int r_id = 0;
        int th_id = 0;
        int qw = 0;
        long long dx_i = 0;
        long long dy_i = 0;
        long long dz_i = 0;
        double dx = 0.0;
        double dy = 0.0;
        double dz = 0.0;
    };

    int n_buckets = use_lattice_dedup ? std::max(1, std::min(256, n_atoms)) : std::max(1, plan.n_unique_r);
    std::vector<int> r_cnt(n_buckets, 0);
    for (int a = 0; a < n_atoms; ++a) {
        for (int e = plan.row_ptr[a]; e < plan.row_ptr[a + 1]; ++e) {
            if (plan.taper_weights[e] == 0.0f) continue;
            if (use_lattice_dedup) {
                int b = plan.col_idx[e];
                long long dxi = plan.lattice_coords[static_cast<size_t>(a) * 3 + 0] -
                                plan.lattice_coords[static_cast<size_t>(b) * 3 + 0];
                long long dyi = plan.lattice_coords[static_cast<size_t>(a) * 3 + 1] -
                                plan.lattice_coords[static_cast<size_t>(b) * 3 + 1];
                long long dzi = plan.lattice_coords[static_cast<size_t>(a) * 3 + 2] -
                                plan.lattice_coords[static_cast<size_t>(b) * 3 + 2];
                uint64_t h = static_cast<uint64_t>(dxi * dxi + dyi * dyi + dzi * dzi);
                r_cnt[static_cast<int>(h % static_cast<uint64_t>(n_buckets))]++;
            } else {
                r_cnt[plan.r_idx[e]]++;
            }
        }
    }
    std::vector<int> r_off(n_buckets + 1, 0);
    for (int ir = 0; ir < n_buckets; ++ir) r_off[ir + 1] = r_off[ir] + r_cnt[ir];
    int n_active = r_off[n_buckets];
    if (n_active == 0) return;

    std::vector<EdgeInfo> edges(n_active);
    {
        std::vector<int> r_cur = r_off;
        for (int a = 0; a < n_atoms; ++a) {
            double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
            int la = plan.atom_lmax[a];
            for (int e = plan.row_ptr[a]; e < plan.row_ptr[a + 1]; ++e) {
                float wt = plan.taper_weights[e];
                if (wt == 0.0f) continue;
                int b = plan.col_idx[e];
                int ir = plan.r_idx[e];
                long long dxi = 0, dyi = 0, dzi = 0;
                int bucket = ir;
                if (use_lattice_dedup) {
                    dxi = plan.lattice_coords[static_cast<size_t>(a) * 3 + 0] -
                          plan.lattice_coords[static_cast<size_t>(b) * 3 + 0];
                    dyi = plan.lattice_coords[static_cast<size_t>(a) * 3 + 1] -
                          plan.lattice_coords[static_cast<size_t>(b) * 3 + 1];
                    dzi = plan.lattice_coords[static_cast<size_t>(a) * 3 + 2] -
                          plan.lattice_coords[static_cast<size_t>(b) * 3 + 2];
                    uint64_t h = static_cast<uint64_t>(dxi * dxi + dyi * dyi + dzi * dzi);
                    bucket = static_cast<int>(h % static_cast<uint64_t>(n_buckets));
                }
                edges[r_cur[bucket]++] = {
                    e, a, b, la, plan.atom_lmax[b], plan.edge_l_eff[e],
                    ir, plan.theta_idx[e],
                    static_cast<int>(std::llround(static_cast<double>(wt) * 1e6)),
                    dxi, dyi, dzi,
                    xa - cluster.atoms[b].x, ya - cluster.atoms[b].y, za - cluster.atoms[b].z
                };
            }
        }
    }

    // Sort independent buckets in parallel across threads!
    parallel_for(0, n_buckets, [&](int ir) {
        int i0 = r_off[ir], i1 = r_off[ir + 1];
        if (i1 - i0 > 1) {
            if (use_lattice_dedup) {
                std::sort(edges.begin() + i0, edges.begin() + i1, [](const EdgeInfo& x, const EdgeInfo& y) {
                    return std::tie(x.la, x.lb, x.l_eff, x.qw, x.dx_i, x.dy_i, x.dz_i) <
                           std::tie(y.la, y.lb, y.l_eff, y.qw, y.dx_i, y.dy_i, y.dz_i);
                });
            } else {
                std::sort(edges.begin() + i0, edges.begin() + i1, [](const EdgeInfo& x, const EdgeInfo& y) {
                    return std::tie(x.la, x.lb, x.l_eff, x.qw, x.th_id, x.dx, x.dy, x.dz) <
                           std::tie(y.la, y.lb, y.l_eff, y.qw, y.th_id, y.dx, y.dy, y.dz);
                });
            }
        }
    }, 1);

    struct Group {
        size_t begin = 0;
        size_t end = 0;
        size_t count() const noexcept { return end - begin; }
        size_t mem_bytes() const noexcept { return 0; }
    };
    std::vector<Group> cand_groups;
    std::vector<int> small_leftover;

    size_t i = 0;
    while (i < edges.size()) {
        size_t j = i + 1;
        const auto& base = edges[i];
        while (j < edges.size()) {
            const auto& cur = edges[j];
            if (use_lattice_dedup) {
                if (cur.la != base.la || cur.lb != base.lb || cur.l_eff != base.l_eff ||
                    cur.qw != base.qw || cur.dx_i != base.dx_i || cur.dy_i != base.dy_i ||
                    cur.dz_i != base.dz_i) {
                    break;
                }
            } else {
                if (cur.la != base.la || cur.lb != base.lb || cur.l_eff != base.l_eff ||
                    cur.qw != base.qw || cur.r_id != base.r_id || cur.th_id != base.th_id) {
                    break;
                }
                if (std::abs(cur.dx - base.dx) > tol_A ||
                    std::abs(cur.dy - base.dy) > tol_A ||
                    std::abs(cur.dz - base.dz) > tol_A) {
                    break;
                }
            }
            ++j;
        }
        if (static_cast<int>(j - i) >= min_batch) {
            cand_groups.push_back({i, j});
        } else {
            for (size_t k = i; k < j; ++k) small_leftover.push_back(edges[k].edge_idx);
        }
        i = j;
    }

    if (cand_groups.empty()) return;

    // Prioritize highest-multiplicity shells first and respect memory cap
    std::sort(cand_groups.begin(), cand_groups.end(), [&](const Group& g1, const Group& g2) {
        return g1.count() > g2.count();
    });

    const bool may_use_gpu = (cfg.device != DeviceMode::CPU) && (get_cuda_backend() != nullptr);
    const bool need_gblock = may_use_gpu;
    // B_vram / RAM auto-switch cap for G_bare(+-R); excess shells fall through to L2 RTR
    const size_t cfg_cap_bytes = (cfg.shell_gemm_max_mb > 0.0)
                                     ? static_cast<size_t>(cfg.shell_gemm_max_mb * 1024.0 * 1024.0)
                                     : (192ULL * 1024ULL * 1024ULL);
    size_t max_shell_bytes = need_gblock
                                 ? std::min(cfg_cap_bytes,
                                            static_cast<size_t>(cfg.mode == PropagatorMode::ShellGEMM
                                                                    ? (256ULL * 1024ULL * 1024ULL)
                                                                    : (192ULL * 1024ULL * 1024ULL)))
                                 : cfg_cap_bytes;
    size_t used_bytes = 0;
    size_t covered_edges = 0;
    size_t keep_groups = 0;

    for (size_t g = 0; g < cand_groups.size(); ++g) {
        const auto& rep = edges[cand_groups[g].begin];
        size_t blk_elems = static_cast<size_t>(n_channels(rep.la)) * n_channels(rep.lb);
        size_t bytes = need_gblock ? (blk_elems * (cfg.precision == PrecisionMode::FP64 ? sizeof(c64) : sizeof(c32))) : 0ULL;
        if (need_gblock && used_bytes + bytes > max_shell_bytes) {
            for (size_t k = cand_groups[g].begin; k < cand_groups[g].end; ++k) {
                small_leftover.push_back(edges[k].edge_idx);
            }
            continue;
        }
        used_bytes += bytes;
        covered_edges += cand_groups[g].count();
        if (g != keep_groups) cand_groups[keep_groups] = cand_groups[g];
        ++keep_groups;
    }
    cand_groups.resize(keep_groups);

    if (cfg.mode == PropagatorMode::Auto &&
        !(plan.n_atoms >= 180 &&
          covered_edges >= 8ULL * keep_groups &&
          covered_edges * 10ULL >= static_cast<size_t>(edges.size()) * 4ULL)) {
        return;
    }

    plan.bond_shells.resize(cand_groups.size());
    int d_stride = math::wigner_d_total_size(plan.max_lmax);
    int gax_stride = gax_size_per_r(plan.max_lmax);

    parallel_for(0, static_cast<int>(cand_groups.size()), [&](int g) {
        const auto& grp = cand_groups[g];
        const auto& rep = edges[grp.begin];
        BondShell& sh = plan.bond_shells[g];
        size_t m_s = grp.count();
        sh.target_atoms.resize(m_s);
        sh.source_atoms.resize(m_s);

        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (size_t k = 0; k < m_s; ++k) {
            const auto& e = edges[grp.begin + k];
            sh.target_atoms[k] = e.a;
            sh.source_atoms[k] = e.b;
            sx += e.dx;
            sy += e.dy;
            sz += e.dz;
        }
        double inv_m = 1.0 / static_cast<double>(m_s);
        sh.dx = sx * inv_m;
        sh.dy = sy * inv_m;
        sh.dz = sz * inv_m;
        sh.r_ab = std::sqrt(sh.dx * sh.dx + sh.dy * sh.dy + sh.dz * sh.dz);
        sh.cos_theta = std::clamp(sh.dz / std::max(sh.r_ab, 1e-12), -1.0, 1.0);
        sh.phi = std::atan2(sh.dy, sh.dx);
        sh.r_id = rep.r_id;
        sh.theta_id = rep.th_id;
        sh.l_eff = rep.l_eff;
        sh.max_la = rep.la;
        sh.max_lb = rep.lb;
        sh.taper_weight = plan.taper_weights[rep.edge_idx];

        if (need_gblock) {
            assemble_pure_g0_block(plan.max_lmax, sh.l_eff, sh.max_la, sh.max_lb, sh.taper_weight,
                                   plan.d_tables_f64.data() + static_cast<size_t>(sh.theta_id) * d_stride,
                                   plan.gax_tables_f64.data() + static_cast<size_t>(sh.r_id) * gax_stride,
                                   sh.phi, sh.G_block_f64, sh.G_block_f32);
            if (cfg.precision != PrecisionMode::FP64) {
                std::vector<c64>().swap(sh.G_block_f64);
            }
        }
    }, 1);

    // Undirected {+-R_g} half-storage pairing (Theorem 11):
    // For any antipodal pair of shells (+R, -R) with matching (l_eff, taper_weight)
    // and compatible (la, lb) == (lb', la'), store G_block ONLY on the canonical
    // (+R) partner; (-R) sets is_neg_partner=true and applies P_tilde G(+R)^T P_tilde.
    plan.n_undirected_shells = 0;
    plan.shell_gblock_bytes = 0;
    {
        auto hash_combine = [](uint64_t h, uint64_t v) -> uint64_t {
            v += 0x9e3779b97f4a7c15ULL;
            v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
            v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
            v = v ^ (v >> 31);
            return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        };
        std::unordered_map<uint64_t, std::vector<int>> owner_buckets;
        owner_buckets.reserve(plan.bond_shells.size() * 2 + 1);
        const double inv_q = 1.0 / std::max(tol_A, 1e-6);
        const double eps = std::max(tol_A * 0.5, 1e-9);
        for (int g = 0; g < static_cast<int>(plan.bond_shells.size()); ++g) {
            BondShell& sh = plan.bond_shells[g];
            double x = sh.dx, y = sh.dy, z = sh.dz;
            if (x < -eps || (std::abs(x) <= eps && (y < -eps || (std::abs(y) <= eps && z < -eps)))) {
                x = -x; y = -y; z = -z;
            }
            int qw = static_cast<int>(std::llround(static_cast<double>(sh.taper_weight) * 1e6));
            uint64_t h = 0;
            h = hash_combine(h, static_cast<uint64_t>(std::llround(x * inv_q)));
            h = hash_combine(h, static_cast<uint64_t>(std::llround(y * inv_q)));
            h = hash_combine(h, static_cast<uint64_t>(std::llround(z * inv_q)));
            h = hash_combine(h, static_cast<uint64_t>(std::min(sh.max_la, sh.max_lb)));
            h = hash_combine(h, static_cast<uint64_t>(std::max(sh.max_la, sh.max_lb)));
            h = hash_combine(h, static_cast<uint64_t>(sh.l_eff));
            h = hash_combine(h, static_cast<uint64_t>(qw));
            auto& bkt = owner_buckets[h];
            int matched = -1;
            for (int cand : bkt) {
                const BondShell& own = plan.bond_shells[cand];
                if (own.l_eff == sh.l_eff &&
                    std::abs(own.taper_weight - sh.taper_weight) <= 1e-6f &&
                    own.max_la == sh.max_lb && own.max_lb == sh.max_la &&
                    std::abs(own.dx + sh.dx) <= tol_A &&
                    std::abs(own.dy + sh.dy) <= tol_A &&
                    std::abs(own.dz + sh.dz) <= tol_A) {
                    matched = cand;
                    break;
                }
            }
            if (matched >= 0 && need_gblock) {
                sh.pair_shell_idx = matched;
                sh.is_neg_partner = true;
                std::vector<c64>().swap(sh.G_block_f64);
                std::vector<c32>().swap(sh.G_block_f32);
            } else {
                sh.pair_shell_idx = -1;
                sh.is_neg_partner = false;
                bkt.push_back(g);
                ++plan.n_undirected_shells;
            }
            plan.shell_gblock_bytes += sh.G_block_f64.size() * sizeof(c64) +
                                       sh.G_block_f32.size() * sizeof(c32);
        }
    }

    plan.leftover_edges.swap(small_leftover);
}

// ============================================================================
// Shell-GEMM Execution Helper (Forward, Transpose, Conjugate Transpose)
// ============================================================================
struct ShellChunkTask {
    int shell_idx = 0;
    int begin = 0;
    int count = 0;
};

// ============================================================================
// Runtime-Dispatched SIMD Planar RTR Edge Kernel (Scalar / AVX2+FMA / AVX-512)
// ============================================================================
struct RtrScratch64 {
    std::vector<double> xrot_re, xrot_im;
    std::vector<double> v_re, v_im;
    std::vector<double> w_re, w_im;
    std::vector<double> z_re, z_im;
    std::vector<double> cos_phi, sin_phi;

    void ensure(int l_max, int n_ch, int stride) {
        size_t sz = static_cast<size_t>(n_ch) * stride;
        if (xrot_re.size() < sz) {
            xrot_re.resize(sz); xrot_im.resize(sz);
            v_re.resize(sz); v_im.resize(sz);
            w_re.resize(sz); w_im.resize(sz);
            z_re.resize(sz); z_im.resize(sz);
        }
        size_t ps = static_cast<size_t>(2 * l_max + 1);
        if (cos_phi.size() < ps) {
            cos_phi.resize(ps);
            sin_phi.resize(ps);
        }
    }
};

struct RtrScratch32 {
    std::vector<float> xrot_re, xrot_im;
    std::vector<float> v_re, v_im;
    std::vector<float> w_re, w_im;
    std::vector<float> z_re, z_im;
    std::vector<float> cos_phi, sin_phi;

    void ensure(int l_max, int n_ch, int stride) {
        size_t sz = static_cast<size_t>(n_ch) * stride;
        if (xrot_re.size() < sz) {
            xrot_re.resize(sz); xrot_im.resize(sz);
            v_re.resize(sz); v_im.resize(sz);
            w_re.resize(sz); w_im.resize(sz);
            z_re.resize(sz); z_im.resize(sz);
        }
        size_t ps = static_cast<size_t>(2 * l_max + 1);
        if (cos_phi.size() < ps) {
            cos_phi.resize(ps);
            sin_phi.resize(ps);
        }
    }
};

template <typename T>
inline void fill_cos_sin_phi(int l_eff, T phi_val, T* cos_out, T* sin_out) noexcept {
    cos_out[l_eff] = T(1);
    sin_out[l_eff] = T(0);
    if (l_eff <= 0) return;
    T c1 = std::cos(phi_val);
    T s1 = std::sin(phi_val);
    T cm = T(1), sm = T(0);
    for (int m = 1; m <= l_eff; ++m) {
        T cn = cm * c1 - sm * s1;
        T sn = sm * c1 + cm * s1;
        cm = cn;
        sm = sn;
        cos_out[l_eff + m] = cm;
        sin_out[l_eff + m] = sm;
        cos_out[l_eff - m] = cm;
        sin_out[l_eff - m] = -sm;
    }
}

// Applies ONE edge RTR operator on planar buffers x_src -> y_dst (accumulates into y_dst)
// Handles forward, algebraic transpose ((G0)^T), and conjugate transpose ((G0)^H).
void apply_edge_rtr_f64_scalar(int table_lmax,
                               int l_eff,
                               int q,
                               int scratch_stride,
                               int src_stride,
                               int dst_stride,
                               double w_taper,
                               bool transpose,
                               bool conjugate,
                               const double* d_tab,
                               const c64* g_tab,
                               double phi_val,
                               const double* src_re,
                               const double* src_im,
                               double* dst_re,
                               double* dst_im,
                               RtrScratch64& sc) noexcept {
    int n_ch_eff = n_channels(l_eff);
    int d_gax_stride = gax_size_per_r(table_lmax);
    (void)d_gax_stride;

    // Step 0 phase: Forward & G0^H twist by +alpha; algebraic transpose G0^T twists by -alpha
    double s_in = (transpose != conjugate) ? -1.0 : 1.0;
    double s_out = -s_in;
    fill_cos_sin_phi<double>(l_eff, phi_val, sc.cos_phi.data(), sc.sin_phi.data());

    for (int l = 0; l <= l_eff; ++l) {
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            double cp = sc.cos_phi[m + l_eff];
            double sp = s_in * sc.sin_phi[m + l_eff];
            const double* sr = src_re + static_cast<size_t>(L) * src_stride;
            const double* si = src_im + static_cast<size_t>(L) * src_stride;
            double* xr = sc.xrot_re.data() + static_cast<size_t>(L) * scratch_stride;
            double* xi = sc.xrot_im.data() + static_cast<size_t>(L) * scratch_stride;
            for (int c = 0; c < q; ++c) {
                double a = sr[c], b = si[c];
                xr[c] = a * cp - b * sp;
                xi[c] = a * sp + b * cp;
            }
        }
    }

    // Step 1: Rotate x_rot -> v via sigma_xz parity-split d(beta)^T
    // Exploits d^l_{-m, -mu}(beta) = (-1)^{m - mu} d^l_{m, mu}(beta) to pair (+m, -m)
    // and compute v(+mu), v(-mu) simultaneously with ~2x fewer multiplies for l >= 1.
    for (int l = 0; l <= l_eff; ++l) {
        int L_base = l * l;
        if (l == 0) {
            int v_idx = axial_ml_offset(l_eff, 0);
            double* vr = sc.v_re.data() + static_cast<size_t>(v_idx) * scratch_stride;
            double* vi = sc.v_im.data() + static_cast<size_t>(v_idx) * scratch_stride;
            const double* xr = sc.xrot_re.data() + static_cast<size_t>(L_base) * scratch_stride;
            const double* xi = sc.xrot_im.data() + static_cast<size_t>(L_base) * scratch_stride;
            std::copy_n(xr, q, vr);
            std::copy_n(xi, q, vi);
            continue;
        }
        const double* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        // mu = 0: d^l_{-m, 0} = (-1)^m d^l_{m, 0}
        {
            double* v0r = sc.v_re.data() + static_cast<size_t>(axial_ml_offset(l_eff, 0) + l) * scratch_stride;
            double* v0i = sc.v_im.data() + static_cast<size_t>(axial_ml_offset(l_eff, 0) + l) * scratch_stride;
            double d0 = d_blk[l * dim + l];
            const double* x0r = sc.xrot_re.data() + static_cast<size_t>(L_base + l) * scratch_stride;
            const double* x0i = sc.xrot_im.data() + static_cast<size_t>(L_base + l) * scratch_stride;
            for (int c = 0; c < q; ++c) {
                v0r[c] = d0 * x0r[c];
                v0i[c] = d0 * x0i[c];
            }
            for (int m = 1; m <= l; ++m) {
                double dm = d_blk[(m + l) * dim + l];
                double sgn = (m & 1) ? -1.0 : 1.0;
                const double* xpr = sc.xrot_re.data() + static_cast<size_t>(L_base + (m + l)) * scratch_stride;
                const double* xpi = sc.xrot_im.data() + static_cast<size_t>(L_base + (m + l)) * scratch_stride;
                const double* xmr = sc.xrot_re.data() + static_cast<size_t>(L_base + (-m + l)) * scratch_stride;
                const double* xmi = sc.xrot_im.data() + static_cast<size_t>(L_base + (-m + l)) * scratch_stride;
                for (int c = 0; c < q; ++c) {
                    v0r[c] += dm * (xpr[c] + sgn * xmr[c]);
                    v0i[c] += dm * (xpi[c] + sgn * xmi[c]);
                }
            }
        }
        // mu = 1..l paired (+mu, -mu) via even/odd sigma_xz parity blocks
        for (int mu = 1; mu <= l; ++mu) {
            double* vpr = sc.v_re.data() + static_cast<size_t>(axial_ml_offset(l_eff, mu) + (l - mu)) * scratch_stride;
            double* vpi = sc.v_im.data() + static_cast<size_t>(axial_ml_offset(l_eff, mu) + (l - mu)) * scratch_stride;
            double* vmr = sc.v_re.data() + static_cast<size_t>(axial_ml_offset(l_eff, -mu) + (l - mu)) * scratch_stride;
            double* vmi = sc.v_im.data() + static_cast<size_t>(axial_ml_offset(l_eff, -mu) + (l - mu)) * scratch_stride;
            double sgn_mu = (mu & 1) ? -1.0 : 1.0;
            double d0p = d_blk[l * dim + (mu + l)];
            const double* x0r = sc.xrot_re.data() + static_cast<size_t>(L_base + l) * scratch_stride;
            const double* x0i = sc.xrot_im.data() + static_cast<size_t>(L_base + l) * scratch_stride;
            for (int c = 0; c < q; ++c) {
                double er = d0p * x0r[c];
                double ei = d0p * x0i[c];
                vpr[c] = er;
                vpi[c] = ei;
                vmr[c] = sgn_mu * er;
                vmi[c] = sgn_mu * ei;
            }
            for (int m = 1; m <= l; ++m) {
                double sgn_m = (m & 1) ? -1.0 : 1.0;
                double dp = d_blk[(m + l) * dim + (mu + l)];
                double dm = d_blk[(-m + l) * dim + (mu + l)];
                double d_even = 0.5 * (dp + sgn_m * dm);
                double d_odd  = 0.5 * (dp - sgn_m * dm);
                const double* xpr = sc.xrot_re.data() + static_cast<size_t>(L_base + (m + l)) * scratch_stride;
                const double* xpi = sc.xrot_im.data() + static_cast<size_t>(L_base + (m + l)) * scratch_stride;
                const double* xmr = sc.xrot_re.data() + static_cast<size_t>(L_base + (-m + l)) * scratch_stride;
                const double* xmi = sc.xrot_im.data() + static_cast<size_t>(L_base + (-m + l)) * scratch_stride;
                for (int c = 0; c < q; ++c) {
                    double ep_r = xpr[c] + sgn_m * xmr[c];
                    double ep_i = xpi[c] + sgn_m * xmi[c];
                    double om_r = xpr[c] - sgn_m * xmr[c];
                    double om_i = xpi[c] - sgn_m * xmi[c];
                    double e_r = d_even * ep_r;
                    double e_i = d_even * ep_i;
                    double o_r = d_odd * om_r;
                    double o_i = d_odd * om_i;
                    vpr[c] += e_r + o_r;
                    vpi[c] += e_i + o_i;
                    vmr[c] += sgn_mu * (e_r - o_r);
                    vmi[c] += sgn_mu * (e_i - o_i);
                }
            }
        }
    }

    // Step 2: Axial G_ax (or G_ax^T or G_ax^H)
    for (int mu = -l_eff; mu <= l_eff; ++mu) {
        int abs_mu = std::abs(mu);
        const c64* g_blk = g_tab + gax_m_offset(table_lmax, abs_mu);
        int g_dim = table_lmax - abs_mu + 1;
        int v_base = axial_ml_offset(l_eff, mu);
        for (int l = abs_mu; l <= l_eff; ++l) {
            double* wr = sc.w_re.data() + static_cast<size_t>(l * (l + 1) + mu) * scratch_stride;
            double* wi = sc.w_im.data() + static_cast<size_t>(l * (l + 1) + mu) * scratch_stride;
            std::fill_n(wr, q, 0.0);
            std::fill_n(wi, q, 0.0);
            for (int lp = abs_mu; lp <= l_eff; ++lp) {
                c64 gval = transpose ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                     : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                double gr = gval.real();
                double gi = conjugate ? -gval.imag() : gval.imag();
                const double* vr = sc.v_re.data() + static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride;
                const double* vi = sc.v_im.data() + static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride;
                for (int c = 0; c < q; ++c) {
                    wr[c] += gr * vr[c] - gi * vi[c];
                    wi[c] += gr * vi[c] + gi * vr[c];
                }
            }
        }
    }

    // Step 3: d(beta) and untwist into dst
    (void)n_ch_eff;
    for (int l = 0; l <= l_eff; ++l) {
        const double* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            double* zr = sc.z_re.data();
            double* zi = sc.z_im.data();
            std::fill_n(zr, q, 0.0);
            std::fill_n(zi, q, 0.0);
            const double* d_row = d_blk + (m + l) * dim;
            for (int mu_off = 0; mu_off < dim; ++mu_off) {
                double dval = d_row[mu_off];
                const double* wr = sc.w_re.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride;
                const double* wi = sc.w_im.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride;
                for (int c = 0; c < q; ++c) {
                    zr[c] += dval * wr[c];
                    zi[c] += dval * wi[c];
                }
            }
            double cp = w_taper * sc.cos_phi[m + l_eff];
            double sp = w_taper * s_out * sc.sin_phi[m + l_eff];
            double* dr = dst_re + static_cast<size_t>(L) * dst_stride;
            double* di = dst_im + static_cast<size_t>(L) * dst_stride;
            for (int c = 0; c < q; ++c) {
                dr[c] += zr[c] * cp - zi[c] * sp;
                di[c] += zr[c] * sp + zi[c] * cp;
            }
        }
    }
}

void apply_edge_rtr_f32_scalar(int table_lmax,
                               int l_eff,
                               int q,
                               int scratch_stride,
                               int src_stride,
                               int dst_stride,
                               float w_taper,
                               bool transpose,
                               bool conjugate,
                               const float* d_tab,
                               const c32* g_tab,
                               float phi_val,
                               const float* src_re,
                               const float* src_im,
                               float* dst_re,
                               float* dst_im,
                               RtrScratch32& sc) noexcept {
    float s_in = (transpose != conjugate) ? -1.0f : 1.0f;
    float s_out = -s_in;
    fill_cos_sin_phi<float>(l_eff, phi_val, sc.cos_phi.data(), sc.sin_phi.data());

    for (int l = 0; l <= l_eff; ++l) {
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            float cp = sc.cos_phi[m + l_eff];
            float sp = s_in * sc.sin_phi[m + l_eff];
            const float* sr = src_re + static_cast<size_t>(L) * src_stride;
            const float* si = src_im + static_cast<size_t>(L) * src_stride;
            float* xr = sc.xrot_re.data() + static_cast<size_t>(L) * scratch_stride;
            float* xi = sc.xrot_im.data() + static_cast<size_t>(L) * scratch_stride;
            for (int c = 0; c < q; ++c) {
                float a = sr[c], b = si[c];
                xr[c] = a * cp - b * sp;
                xi[c] = a * sp + b * cp;
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const float* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int mu = -l; mu <= l; ++mu) {
            int abs_mu = std::abs(mu);
            int v_idx = axial_ml_offset(l_eff, mu) + (l - abs_mu);
            float* vr = sc.v_re.data() + static_cast<size_t>(v_idx) * scratch_stride;
            float* vi = sc.v_im.data() + static_cast<size_t>(v_idx) * scratch_stride;
            std::fill_n(vr, q, 0.0f);
            std::fill_n(vi, q, 0.0f);
            int mu_col = mu + l;
            for (int m_off = 0; m_off < dim; ++m_off) {
                float dval = d_blk[m_off * dim + mu_col];
                const float* xr = sc.xrot_re.data() + static_cast<size_t>(L_base + m_off) * scratch_stride;
                const float* xi = sc.xrot_im.data() + static_cast<size_t>(L_base + m_off) * scratch_stride;
                for (int c = 0; c < q; ++c) {
                    vr[c] += dval * xr[c];
                    vi[c] += dval * xi[c];
                }
            }
        }
    }

    for (int mu = -l_eff; mu <= l_eff; ++mu) {
        int abs_mu = std::abs(mu);
        const c32* g_blk = g_tab + gax_m_offset(table_lmax, abs_mu);
        int g_dim = table_lmax - abs_mu + 1;
        int v_base = axial_ml_offset(l_eff, mu);
        for (int l = abs_mu; l <= l_eff; ++l) {
            float* wr = sc.w_re.data() + static_cast<size_t>(l * (l + 1) + mu) * scratch_stride;
            float* wi = sc.w_im.data() + static_cast<size_t>(l * (l + 1) + mu) * scratch_stride;
            std::fill_n(wr, q, 0.0f);
            std::fill_n(wi, q, 0.0f);
            for (int lp = abs_mu; lp <= l_eff; ++lp) {
                c32 gval = transpose ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                     : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                float gr = gval.real();
                float gi = conjugate ? -gval.imag() : gval.imag();
                const float* vr = sc.v_re.data() + static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride;
                const float* vi = sc.v_im.data() + static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride;
                for (int c = 0; c < q; ++c) {
                    wr[c] += gr * vr[c] - gi * vi[c];
                    wi[c] += gr * vi[c] + gi * vr[c];
                }
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const float* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            float* zr = sc.z_re.data();
            float* zi = sc.z_im.data();
            std::fill_n(zr, q, 0.0f);
            std::fill_n(zi, q, 0.0f);
            const float* d_row = d_blk + (m + l) * dim;
            for (int mu_off = 0; mu_off < dim; ++mu_off) {
                float dval = d_row[mu_off];
                const float* wr = sc.w_re.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride;
                const float* wi = sc.w_im.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride;
                for (int c = 0; c < q; ++c) {
                    zr[c] += dval * wr[c];
                    zi[c] += dval * wi[c];
                }
            }
            float cp = w_taper * sc.cos_phi[m + l_eff];
            float sp = w_taper * s_out * sc.sin_phi[m + l_eff];
            float* dr = dst_re + static_cast<size_t>(L) * dst_stride;
            float* di = dst_im + static_cast<size_t>(L) * dst_stride;
            for (int c = 0; c < q; ++c) {
                dr[c] += zr[c] * cp - zi[c] * sp;
                di[c] += zr[c] * sp + zi[c] * cp;
            }
        }
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
[[gnu::target("avx2,fma")]]
void apply_edge_rtr_f64_avx2(int table_lmax,
                             int l_eff,
                             int q,
                             int scratch_stride,
                             int src_stride,
                             int dst_stride,
                             double w_taper,
                             bool transpose,
                             bool conjugate,
                             const double* d_tab,
                             const c64* g_tab,
                             double phi_val,
                             const double* src_re,
                             const double* src_im,
                             double* dst_re,
                             double* dst_im,
                             RtrScratch64& sc) noexcept {
    double s_in = (transpose != conjugate) ? -1.0 : 1.0;
    double s_out = -s_in;
    fill_cos_sin_phi<double>(l_eff, phi_val, sc.cos_phi.data(), sc.sin_phi.data());
    int q_vec = (q + 3) & ~3;

    for (int l = 0; l <= l_eff; ++l) {
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            double cp = sc.cos_phi[m + l_eff];
            double sp = s_in * sc.sin_phi[m + l_eff];
            __m256d vcp = _mm256_set1_pd(cp);
            __m256d vsp = _mm256_set1_pd(sp);
            const double* sr = src_re + static_cast<size_t>(L) * src_stride;
            const double* si = src_im + static_cast<size_t>(L) * src_stride;
            double* xr = sc.xrot_re.data() + static_cast<size_t>(L) * scratch_stride;
            double* xi = sc.xrot_im.data() + static_cast<size_t>(L) * scratch_stride;
            int c = 0;
            for (; c + 4 <= q; c += 4) {
                __m256d a = _mm256_loadu_pd(sr + c);
                __m256d b = _mm256_loadu_pd(si + c);
                _mm256_storeu_pd(xr + c, _mm256_fnmadd_pd(b, vsp, _mm256_mul_pd(a, vcp)));
                _mm256_storeu_pd(xi + c, _mm256_fmadd_pd(b, vcp, _mm256_mul_pd(a, vsp)));
            }
            for (; c < q; ++c) {
                double a = sr[c], b = si[c];
                xr[c] = a * cp - b * sp;
                xi[c] = a * sp + b * cp;
            }
            for (; c < q_vec; ++c) {
                xr[c] = 0.0;
                xi[c] = 0.0;
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const double* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int mu = -l; mu <= l; ++mu) {
            int abs_mu = std::abs(mu);
            int v_idx = axial_ml_offset(l_eff, mu) + (l - abs_mu);
            double* vr = sc.v_re.data() + static_cast<size_t>(v_idx) * scratch_stride;
            double* vi = sc.v_im.data() + static_cast<size_t>(v_idx) * scratch_stride;
            int mu_col = mu + l;
            for (int c = 0; c < q_vec; c += 4) {
                __m256d ar = _mm256_setzero_pd();
                __m256d ai = _mm256_setzero_pd();
                for (int m_off = 0; m_off < dim; ++m_off) {
                    __m256d vd = _mm256_set1_pd(d_blk[m_off * dim + mu_col]);
                    const double* xr = sc.xrot_re.data() + static_cast<size_t>(L_base + m_off) * scratch_stride + c;
                    const double* xi = sc.xrot_im.data() + static_cast<size_t>(L_base + m_off) * scratch_stride + c;
                    ar = _mm256_fmadd_pd(vd, _mm256_loadu_pd(xr), ar);
                    ai = _mm256_fmadd_pd(vd, _mm256_loadu_pd(xi), ai);
                }
                _mm256_storeu_pd(vr + c, ar);
                _mm256_storeu_pd(vi + c, ai);
            }
        }
    }

    {
        const c64* g_blk0 = g_tab + gax_m_offset(table_lmax, 0);
        int g_dim0 = table_lmax + 1;
        for (int l = 0; l <= l_eff; ++l) {
            double* wr = sc.w_re.data() + static_cast<size_t>(l * (l + 1)) * scratch_stride;
            double* wi = sc.w_im.data() + static_cast<size_t>(l * (l + 1)) * scratch_stride;
            for (int c = 0; c < q_vec; c += 4) {
                __m256d ar = _mm256_setzero_pd(), ai = _mm256_setzero_pd();
                for (int lp = 0; lp <= l_eff; ++lp) {
                    c64 gval = transpose ? g_blk0[lp * g_dim0 + l] : g_blk0[l * g_dim0 + lp];
                    __m256d vgr = _mm256_set1_pd(gval.real());
                    __m256d vgi = _mm256_set1_pd(conjugate ? -gval.imag() : gval.imag());
                    __m256d vvr = _mm256_loadu_pd(sc.v_re.data() + static_cast<size_t>(lp) * scratch_stride + c);
                    __m256d vvi = _mm256_loadu_pd(sc.v_im.data() + static_cast<size_t>(lp) * scratch_stride + c);
                    ar = _mm256_fmadd_pd(vgr, vvr, _mm256_fnmadd_pd(vgi, vvi, ar));
                    ai = _mm256_fmadd_pd(vgr, vvi, _mm256_fmadd_pd(vgi, vvr, ai));
                }
                _mm256_storeu_pd(wr + c, ar);
                _mm256_storeu_pd(wi + c, ai);
            }
        }
    }
    for (int abs_mu = 1; abs_mu <= l_eff; ++abs_mu) {
        const c64* g_blk = g_tab + gax_m_offset(table_lmax, abs_mu);
        int g_dim = table_lmax - abs_mu + 1;
        int vp_base = axial_ml_offset(l_eff, abs_mu);
        int vn_base = axial_ml_offset(l_eff, -abs_mu);
        for (int l = abs_mu; l <= l_eff; ++l) {
            double* wrp = sc.w_re.data() + static_cast<size_t>(l * (l + 1) + abs_mu) * scratch_stride;
            double* wip = sc.w_im.data() + static_cast<size_t>(l * (l + 1) + abs_mu) * scratch_stride;
            double* wrn = sc.w_re.data() + static_cast<size_t>(l * (l + 1) - abs_mu) * scratch_stride;
            double* win = sc.w_im.data() + static_cast<size_t>(l * (l + 1) - abs_mu) * scratch_stride;
            for (int c = 0; c < q_vec; c += 4) {
                __m256d arp = _mm256_setzero_pd(), aip = _mm256_setzero_pd();
                __m256d arn = _mm256_setzero_pd(), ain = _mm256_setzero_pd();
                for (int lp = abs_mu; lp <= l_eff; ++lp) {
                    c64 gval = transpose ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                         : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                    __m256d vgr = _mm256_set1_pd(gval.real());
                    __m256d vgi = _mm256_set1_pd(conjugate ? -gval.imag() : gval.imag());
                    int off = lp - abs_mu;
                    __m256d vrp = _mm256_loadu_pd(sc.v_re.data() + static_cast<size_t>(vp_base + off) * scratch_stride + c);
                    __m256d vip = _mm256_loadu_pd(sc.v_im.data() + static_cast<size_t>(vp_base + off) * scratch_stride + c);
                    __m256d vrn = _mm256_loadu_pd(sc.v_re.data() + static_cast<size_t>(vn_base + off) * scratch_stride + c);
                    __m256d vin = _mm256_loadu_pd(sc.v_im.data() + static_cast<size_t>(vn_base + off) * scratch_stride + c);
                    arp = _mm256_fmadd_pd(vgr, vrp, _mm256_fnmadd_pd(vgi, vip, arp));
                    aip = _mm256_fmadd_pd(vgr, vip, _mm256_fmadd_pd(vgi, vrp, aip));
                    arn = _mm256_fmadd_pd(vgr, vrn, _mm256_fnmadd_pd(vgi, vin, arn));
                    ain = _mm256_fmadd_pd(vgr, vin, _mm256_fmadd_pd(vgi, vrn, ain));
                }
                _mm256_storeu_pd(wrp + c, arp); _mm256_storeu_pd(wip + c, aip);
                _mm256_storeu_pd(wrn + c, arn); _mm256_storeu_pd(win + c, ain);
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const double* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            const double* d_row = d_blk + (m + l) * dim;
            double cp = w_taper * sc.cos_phi[m + l_eff];
            double sp = w_taper * s_out * sc.sin_phi[m + l_eff];
            __m256d vcp = _mm256_set1_pd(cp);
            __m256d vsp = _mm256_set1_pd(sp);
            double* dr = dst_re + static_cast<size_t>(L) * dst_stride;
            double* di = dst_im + static_cast<size_t>(L) * dst_stride;
            int c = 0;
            for (; c + 4 <= q; c += 4) {
                __m256d zr = _mm256_setzero_pd();
                __m256d zi = _mm256_setzero_pd();
                for (int mu_off = 0; mu_off < dim; ++mu_off) {
                    __m256d vd = _mm256_set1_pd(d_row[mu_off]);
                    const double* wr = sc.w_re.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    const double* wi = sc.w_im.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    zr = _mm256_fmadd_pd(vd, _mm256_loadu_pd(wr), zr);
                    zi = _mm256_fmadd_pd(vd, _mm256_loadu_pd(wi), zi);
                }
                __m256d yr = _mm256_loadu_pd(dr + c);
                __m256d yi = _mm256_loadu_pd(di + c);
                yr = _mm256_fmadd_pd(zr, vcp, yr);
                yr = _mm256_fnmadd_pd(zi, vsp, yr);
                yi = _mm256_fmadd_pd(zr, vsp, yi);
                yi = _mm256_fmadd_pd(zi, vcp, yi);
                _mm256_storeu_pd(dr + c, yr);
                _mm256_storeu_pd(di + c, yi);
            }
            if (c < q) {
                __m256d zr = _mm256_setzero_pd();
                __m256d zi = _mm256_setzero_pd();
                for (int mu_off = 0; mu_off < dim; ++mu_off) {
                    __m256d vd = _mm256_set1_pd(d_row[mu_off]);
                    const double* wr = sc.w_re.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    const double* wi = sc.w_im.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    zr = _mm256_fmadd_pd(vd, _mm256_loadu_pd(wr), zr);
                    zi = _mm256_fmadd_pd(vd, _mm256_loadu_pd(wi), zi);
                }
                alignas(32) double tr[4], ti[4];
                _mm256_store_pd(tr, _mm256_fnmadd_pd(zi, vsp, _mm256_mul_pd(zr, vcp)));
                _mm256_store_pd(ti, _mm256_fmadd_pd(zi, vcp, _mm256_mul_pd(zr, vsp)));
                for (int k = 0; c + k < q; ++k) {
                    dr[c + k] += tr[k];
                    di[c + k] += ti[k];
                }
            }
        }
    }
}

[[gnu::target("avx512f,avx512dq,fma")]]
void apply_edge_rtr_f64_avx512(int table_lmax,
                               int l_eff,
                               int q,
                               int scratch_stride,
                               int src_stride,
                               int dst_stride,
                               double w_taper,
                               bool transpose,
                               bool conjugate,
                               const double* d_tab,
                               const c64* g_tab,
                               double phi_val,
                               const double* src_re,
                               const double* src_im,
                               double* dst_re,
                               double* dst_im,
                               RtrScratch64& sc) noexcept {
    if (q < 8) {
        apply_edge_rtr_f64_avx2(table_lmax, l_eff, q, scratch_stride, src_stride, dst_stride,
                                w_taper, transpose, conjugate, d_tab, g_tab, phi_val,
                                src_re, src_im, dst_re, dst_im, sc);
        return;
    }

    double s_in = (transpose != conjugate) ? -1.0 : 1.0;
    double s_out = -s_in;
    for (int m = -l_eff; m <= l_eff; ++m) {
        double ang = static_cast<double>(m) * phi_val;
        sc.cos_phi[m + l_eff] = std::cos(ang);
        sc.sin_phi[m + l_eff] = std::sin(ang);
    }

    for (int l = 0; l <= l_eff; ++l) {
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            double cp = sc.cos_phi[m + l_eff];
            double sp = s_in * sc.sin_phi[m + l_eff];
            __m512d vcp = _mm512_set1_pd(cp);
            __m512d vsp = _mm512_set1_pd(sp);
            const double* sr = src_re + static_cast<size_t>(L) * src_stride;
            const double* si = src_im + static_cast<size_t>(L) * src_stride;
            double* xr = sc.xrot_re.data() + static_cast<size_t>(L) * scratch_stride;
            double* xi = sc.xrot_im.data() + static_cast<size_t>(L) * scratch_stride;
            int c = 0;
            for (; c + 8 <= q; c += 8) {
                __m512d a = _mm512_loadu_pd(sr + c);
                __m512d b = _mm512_loadu_pd(si + c);
                _mm512_storeu_pd(xr + c, _mm512_fnmadd_pd(b, vsp, _mm512_mul_pd(a, vcp)));
                _mm512_storeu_pd(xi + c, _mm512_fmadd_pd(b, vcp, _mm512_mul_pd(a, vsp)));
            }
            for (; c < q; ++c) {
                double a = sr[c], b = si[c];
                xr[c] = a * cp - b * sp;
                xi[c] = a * sp + b * cp;
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const double* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int mu = -l; mu <= l; ++mu) {
            int abs_mu = std::abs(mu);
            int v_idx = axial_ml_offset(l_eff, mu) + (l - abs_mu);
            double* vr = sc.v_re.data() + static_cast<size_t>(v_idx) * scratch_stride;
            double* vi = sc.v_im.data() + static_cast<size_t>(v_idx) * scratch_stride;
            int mu_col = mu + l;
            int c = 0;
            for (; c + 8 <= q; c += 8) {
                __m512d ar = _mm512_setzero_pd();
                __m512d ai = _mm512_setzero_pd();
                for (int m_off = 0; m_off < dim; ++m_off) {
                    __m512d vd = _mm512_set1_pd(d_blk[m_off * dim + mu_col]);
                    const double* xr = sc.xrot_re.data() + static_cast<size_t>(L_base + m_off) * scratch_stride + c;
                    const double* xi = sc.xrot_im.data() + static_cast<size_t>(L_base + m_off) * scratch_stride + c;
                    ar = _mm512_fmadd_pd(vd, _mm512_loadu_pd(xr), ar);
                    ai = _mm512_fmadd_pd(vd, _mm512_loadu_pd(xi), ai);
                }
                _mm512_storeu_pd(vr + c, ar);
                _mm512_storeu_pd(vi + c, ai);
            }
            for (; c < q; ++c) {
                double ar = 0.0, ai = 0.0;
                for (int m_off = 0; m_off < dim; ++m_off) {
                    double dv = d_blk[m_off * dim + mu_col];
                    ar += dv * sc.xrot_re[static_cast<size_t>(L_base + m_off) * scratch_stride + c];
                    ai += dv * sc.xrot_im[static_cast<size_t>(L_base + m_off) * scratch_stride + c];
                }
                vr[c] = ar;
                vi[c] = ai;
            }
        }
    }

    for (int mu = -l_eff; mu <= l_eff; ++mu) {
        int abs_mu = std::abs(mu);
        const c64* g_blk = g_tab + gax_m_offset(table_lmax, abs_mu);
        int g_dim = table_lmax - abs_mu + 1;
        int v_base = axial_ml_offset(l_eff, mu);
        for (int l = abs_mu; l <= l_eff; ++l) {
            double* wr = sc.w_re.data() + static_cast<size_t>(l * (l + 1) + mu) * scratch_stride;
            double* wi = sc.w_im.data() + static_cast<size_t>(l * (l + 1) + mu) * scratch_stride;
            int c = 0;
            for (; c + 8 <= q; c += 8) {
                __m512d ar = _mm512_setzero_pd();
                __m512d ai = _mm512_setzero_pd();
                for (int lp = abs_mu; lp <= l_eff; ++lp) {
                    c64 gval = transpose ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                         : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                    __m512d vgr = _mm512_set1_pd(gval.real());
                    __m512d vgi = _mm512_set1_pd(conjugate ? -gval.imag() : gval.imag());
                    const double* vr = sc.v_re.data() + static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride + c;
                    const double* vi = sc.v_im.data() + static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride + c;
                    __m512d vvr = _mm512_loadu_pd(vr);
                    __m512d vvi = _mm512_loadu_pd(vi);
                    ar = _mm512_fmadd_pd(vgr, vvr, ar);
                    ar = _mm512_fnmadd_pd(vgi, vvi, ar);
                    ai = _mm512_fmadd_pd(vgr, vvi, ai);
                    ai = _mm512_fmadd_pd(vgi, vvr, ai);
                }
                _mm512_storeu_pd(wr + c, ar);
                _mm512_storeu_pd(wi + c, ai);
            }
            for (; c < q; ++c) {
                double ar = 0.0, ai = 0.0;
                for (int lp = abs_mu; lp <= l_eff; ++lp) {
                    c64 gval = transpose ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                         : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                    double gr = gval.real();
                    double gi = conjugate ? -gval.imag() : gval.imag();
                    double vr = sc.v_re[static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride + c];
                    double vi = sc.v_im[static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride + c];
                    ar += gr * vr - gi * vi;
                    ai += gr * vi + gi * vr;
                }
                wr[c] = ar;
                wi[c] = ai;
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const double* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            const double* d_row = d_blk + (m + l) * dim;
            double cp = w_taper * sc.cos_phi[m + l_eff];
            double sp = w_taper * s_out * sc.sin_phi[m + l_eff];
            __m512d vcp = _mm512_set1_pd(cp);
            __m512d vsp = _mm512_set1_pd(sp);
            double* dr = dst_re + static_cast<size_t>(L) * dst_stride;
            double* di = dst_im + static_cast<size_t>(L) * dst_stride;
            int c = 0;
            for (; c + 8 <= q; c += 8) {
                __m512d zr = _mm512_setzero_pd();
                __m512d zi = _mm512_setzero_pd();
                for (int mu_off = 0; mu_off < dim; ++mu_off) {
                    __m512d vd = _mm512_set1_pd(d_row[mu_off]);
                    const double* wr = sc.w_re.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    const double* wi = sc.w_im.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    zr = _mm512_fmadd_pd(vd, _mm512_loadu_pd(wr), zr);
                    zi = _mm512_fmadd_pd(vd, _mm512_loadu_pd(wi), zi);
                }
                __m512d yr = _mm512_loadu_pd(dr + c);
                __m512d yi = _mm512_loadu_pd(di + c);
                yr = _mm512_fmadd_pd(zr, vcp, yr);
                yr = _mm512_fnmadd_pd(zi, vsp, yr);
                yi = _mm512_fmadd_pd(zr, vsp, yi);
                yi = _mm512_fmadd_pd(zi, vcp, yi);
                _mm512_storeu_pd(dr + c, yr);
                _mm512_storeu_pd(di + c, yi);
            }
            for (; c < q; ++c) {
                double zr = 0.0, zi = 0.0;
                for (int mu_off = 0; mu_off < dim; ++mu_off) {
                    double dv = d_row[mu_off];
                    zr += dv * sc.w_re[static_cast<size_t>(L_base + mu_off) * scratch_stride + c];
                    zi += dv * sc.w_im[static_cast<size_t>(L_base + mu_off) * scratch_stride + c];
                }
                dr[c] += zr * cp - zi * sp;
                di[c] += zr * sp + zi * cp;
            }
        }
    }
}

[[gnu::target("avx2,fma")]]
void apply_edge_rtr_f32_avx2(int table_lmax,
                             int l_eff,
                             int q,
                             int scratch_stride,
                             int src_stride,
                             int dst_stride,
                             float w_taper,
                             bool transpose,
                             bool conjugate,
                             const float* d_tab,
                             const c32* g_tab,
                             float phi_val,
                             const float* src_re,
                             const float* src_im,
                             float* dst_re,
                             float* dst_im,
                             RtrScratch32& sc) noexcept {
    float s_in = (transpose != conjugate) ? -1.0f : 1.0f;
    float s_out = -s_in;
    fill_cos_sin_phi<float>(l_eff, phi_val, sc.cos_phi.data(), sc.sin_phi.data());
    int q_vec = (q + 7) & ~7;

    for (int l = 0; l <= l_eff; ++l) {
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            float cp = sc.cos_phi[m + l_eff];
            float sp = s_in * sc.sin_phi[m + l_eff];
            __m256 vcp = _mm256_set1_ps(cp);
            __m256 vsp = _mm256_set1_ps(sp);
            const float* sr = src_re + static_cast<size_t>(L) * src_stride;
            const float* si = src_im + static_cast<size_t>(L) * src_stride;
            float* xr = sc.xrot_re.data() + static_cast<size_t>(L) * scratch_stride;
            float* xi = sc.xrot_im.data() + static_cast<size_t>(L) * scratch_stride;
            int c = 0;
            for (; c + 8 <= q; c += 8) {
                __m256 a = _mm256_loadu_ps(sr + c);
                __m256 b = _mm256_loadu_ps(si + c);
                _mm256_storeu_ps(xr + c, _mm256_fnmadd_ps(b, vsp, _mm256_mul_ps(a, vcp)));
                _mm256_storeu_ps(xi + c, _mm256_fmadd_ps(b, vcp, _mm256_mul_ps(a, vsp)));
            }
            for (; c < q; ++c) {
                float a = sr[c], b = si[c];
                xr[c] = a * cp - b * sp;
                xi[c] = a * sp + b * cp;
            }
            for (; c < q_vec; ++c) {
                xr[c] = 0.0f;
                xi[c] = 0.0f;
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const float* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int mu = -l; mu <= l; ++mu) {
            int abs_mu = std::abs(mu);
            int v_idx = axial_ml_offset(l_eff, mu) + (l - abs_mu);
            float* vr = sc.v_re.data() + static_cast<size_t>(v_idx) * scratch_stride;
            float* vi = sc.v_im.data() + static_cast<size_t>(v_idx) * scratch_stride;
            int mu_col = mu + l;
            for (int c = 0; c < q_vec; c += 8) {
                __m256 ar = _mm256_setzero_ps();
                __m256 ai = _mm256_setzero_ps();
                for (int m_off = 0; m_off < dim; ++m_off) {
                    __m256 vd = _mm256_set1_ps(d_blk[m_off * dim + mu_col]);
                    const float* xr = sc.xrot_re.data() + static_cast<size_t>(L_base + m_off) * scratch_stride + c;
                    const float* xi = sc.xrot_im.data() + static_cast<size_t>(L_base + m_off) * scratch_stride + c;
                    ar = _mm256_fmadd_ps(vd, _mm256_loadu_ps(xr), ar);
                    ai = _mm256_fmadd_ps(vd, _mm256_loadu_ps(xi), ai);
                }
                _mm256_storeu_ps(vr + c, ar);
                _mm256_storeu_ps(vi + c, ai);
            }
        }
    }

    {
        const c32* g_blk0 = g_tab + gax_m_offset(table_lmax, 0);
        int g_dim0 = table_lmax + 1;
        for (int l = 0; l <= l_eff; ++l) {
            float* wr = sc.w_re.data() + static_cast<size_t>(l * (l + 1)) * scratch_stride;
            float* wi = sc.w_im.data() + static_cast<size_t>(l * (l + 1)) * scratch_stride;
            for (int c = 0; c < q_vec; c += 8) {
                __m256 ar = _mm256_setzero_ps(), ai = _mm256_setzero_ps();
                for (int lp = 0; lp <= l_eff; ++lp) {
                    c32 gval = transpose ? g_blk0[lp * g_dim0 + l] : g_blk0[l * g_dim0 + lp];
                    __m256 vgr = _mm256_set1_ps(gval.real());
                    __m256 vgi = _mm256_set1_ps(conjugate ? -gval.imag() : gval.imag());
                    __m256 vvr = _mm256_loadu_ps(sc.v_re.data() + static_cast<size_t>(lp) * scratch_stride + c);
                    __m256 vvi = _mm256_loadu_ps(sc.v_im.data() + static_cast<size_t>(lp) * scratch_stride + c);
                    ar = _mm256_fmadd_ps(vgr, vvr, _mm256_fnmadd_ps(vgi, vvi, ar));
                    ai = _mm256_fmadd_ps(vgr, vvi, _mm256_fmadd_ps(vgi, vvr, ai));
                }
                _mm256_storeu_ps(wr + c, ar);
                _mm256_storeu_ps(wi + c, ai);
            }
        }
    }
    for (int abs_mu = 1; abs_mu <= l_eff; ++abs_mu) {
        const c32* g_blk = g_tab + gax_m_offset(table_lmax, abs_mu);
        int g_dim = table_lmax - abs_mu + 1;
        int vp_base = axial_ml_offset(l_eff, abs_mu);
        int vn_base = axial_ml_offset(l_eff, -abs_mu);
        for (int l = abs_mu; l <= l_eff; ++l) {
            float* wrp = sc.w_re.data() + static_cast<size_t>(l * (l + 1) + abs_mu) * scratch_stride;
            float* wip = sc.w_im.data() + static_cast<size_t>(l * (l + 1) + abs_mu) * scratch_stride;
            float* wrn = sc.w_re.data() + static_cast<size_t>(l * (l + 1) - abs_mu) * scratch_stride;
            float* win = sc.w_im.data() + static_cast<size_t>(l * (l + 1) - abs_mu) * scratch_stride;
            for (int c = 0; c < q_vec; c += 8) {
                __m256 arp = _mm256_setzero_ps(), aip = _mm256_setzero_ps();
                __m256 arn = _mm256_setzero_ps(), ain = _mm256_setzero_ps();
                for (int lp = abs_mu; lp <= l_eff; ++lp) {
                    c32 gval = transpose ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                         : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                    __m256 vgr = _mm256_set1_ps(gval.real());
                    __m256 vgi = _mm256_set1_ps(conjugate ? -gval.imag() : gval.imag());
                    int off = lp - abs_mu;
                    __m256 vrp = _mm256_loadu_ps(sc.v_re.data() + static_cast<size_t>(vp_base + off) * scratch_stride + c);
                    __m256 vip = _mm256_loadu_ps(sc.v_im.data() + static_cast<size_t>(vp_base + off) * scratch_stride + c);
                    __m256 vrn = _mm256_loadu_ps(sc.v_re.data() + static_cast<size_t>(vn_base + off) * scratch_stride + c);
                    __m256 vin = _mm256_loadu_ps(sc.v_im.data() + static_cast<size_t>(vn_base + off) * scratch_stride + c);
                    arp = _mm256_fmadd_ps(vgr, vrp, _mm256_fnmadd_ps(vgi, vip, arp));
                    aip = _mm256_fmadd_ps(vgr, vip, _mm256_fmadd_ps(vgi, vrp, aip));
                    arn = _mm256_fmadd_ps(vgr, vrn, _mm256_fnmadd_ps(vgi, vin, arn));
                    ain = _mm256_fmadd_ps(vgr, vin, _mm256_fmadd_ps(vgi, vrn, ain));
                }
                _mm256_storeu_ps(wrp + c, arp); _mm256_storeu_ps(wip + c, aip);
                _mm256_storeu_ps(wrn + c, arn); _mm256_storeu_ps(win + c, ain);
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const float* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            const float* d_row = d_blk + (m + l) * dim;
            float cp = w_taper * sc.cos_phi[m + l_eff];
            float sp = w_taper * s_out * sc.sin_phi[m + l_eff];
            __m256 vcp = _mm256_set1_ps(cp);
            __m256 vsp = _mm256_set1_ps(sp);
            float* dr = dst_re + static_cast<size_t>(L) * dst_stride;
            float* di = dst_im + static_cast<size_t>(L) * dst_stride;
            int c = 0;
            for (; c + 8 <= q; c += 8) {
                __m256 zr = _mm256_setzero_ps();
                __m256 zi = _mm256_setzero_ps();
                for (int mu_off = 0; mu_off < dim; ++mu_off) {
                    __m256 vd = _mm256_set1_ps(d_row[mu_off]);
                    const float* wr = sc.w_re.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    const float* wi = sc.w_im.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    zr = _mm256_fmadd_ps(vd, _mm256_loadu_ps(wr), zr);
                    zi = _mm256_fmadd_ps(vd, _mm256_loadu_ps(wi), zi);
                }
                __m256 yr = _mm256_loadu_ps(dr + c);
                __m256 yi = _mm256_loadu_ps(di + c);
                yr = _mm256_fmadd_ps(zr, vcp, yr);
                yr = _mm256_fnmadd_ps(zi, vsp, yr);
                yi = _mm256_fmadd_ps(zr, vsp, yi);
                yi = _mm256_fmadd_ps(zi, vcp, yi);
                _mm256_storeu_ps(dr + c, yr);
                _mm256_storeu_ps(di + c, yi);
            }
            if (c < q) {
                __m256 zr = _mm256_setzero_ps();
                __m256 zi = _mm256_setzero_ps();
                for (int mu_off = 0; mu_off < dim; ++mu_off) {
                    __m256 vd = _mm256_set1_ps(d_row[mu_off]);
                    const float* wr = sc.w_re.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    const float* wi = sc.w_im.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    zr = _mm256_fmadd_ps(vd, _mm256_loadu_ps(wr), zr);
                    zi = _mm256_fmadd_ps(vd, _mm256_loadu_ps(wi), zi);
                }
                alignas(32) float tr[8], ti[8];
                _mm256_store_ps(tr, _mm256_fnmadd_ps(zi, vsp, _mm256_mul_ps(zr, vcp)));
                _mm256_store_ps(ti, _mm256_fmadd_ps(zi, vcp, _mm256_mul_ps(zr, vsp)));
                for (int k = 0; c + k < q; ++k) {
                    dr[c + k] += tr[k];
                    di[c + k] += ti[k];
                }
            }
        }
    }
}

[[gnu::target("avx512f,avx512dq,fma")]]
void apply_edge_rtr_f32_avx512(int table_lmax,
                               int l_eff,
                               int q,
                               int scratch_stride,
                               int src_stride,
                               int dst_stride,
                               float w_taper,
                               bool transpose,
                               bool conjugate,
                               const float* d_tab,
                               const c32* g_tab,
                               float phi_val,
                               const float* src_re,
                               const float* src_im,
                               float* dst_re,
                               float* dst_im,
                               RtrScratch32& sc) noexcept {
    if (q < 16) {
        apply_edge_rtr_f32_avx2(table_lmax, l_eff, q, scratch_stride, src_stride, dst_stride,
                                w_taper, transpose, conjugate, d_tab, g_tab, phi_val,
                                src_re, src_im, dst_re, dst_im, sc);
        return;
    }

    float s_in = (transpose != conjugate) ? -1.0f : 1.0f;
    float s_out = -s_in;
    fill_cos_sin_phi<float>(l_eff, phi_val, sc.cos_phi.data(), sc.sin_phi.data());

    for (int l = 0; l <= l_eff; ++l) {
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            float cp = sc.cos_phi[m + l_eff];
            float sp = s_in * sc.sin_phi[m + l_eff];
            __m512 vcp = _mm512_set1_ps(cp);
            __m512 vsp = _mm512_set1_ps(sp);
            const float* sr = src_re + static_cast<size_t>(L) * src_stride;
            const float* si = src_im + static_cast<size_t>(L) * src_stride;
            float* xr = sc.xrot_re.data() + static_cast<size_t>(L) * scratch_stride;
            float* xi = sc.xrot_im.data() + static_cast<size_t>(L) * scratch_stride;
            int c = 0;
            for (; c + 16 <= q; c += 16) {
                __m512 a = _mm512_loadu_ps(sr + c);
                __m512 b = _mm512_loadu_ps(si + c);
                _mm512_storeu_ps(xr + c, _mm512_fnmadd_ps(b, vsp, _mm512_mul_ps(a, vcp)));
                _mm512_storeu_ps(xi + c, _mm512_fmadd_ps(b, vcp, _mm512_mul_ps(a, vsp)));
            }
            for (; c < q; ++c) {
                float a = sr[c], b = si[c];
                xr[c] = a * cp - b * sp;
                xi[c] = a * sp + b * cp;
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const float* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int mu = -l; mu <= l; ++mu) {
            int abs_mu = std::abs(mu);
            int v_idx = axial_ml_offset(l_eff, mu) + (l - abs_mu);
            float* vr = sc.v_re.data() + static_cast<size_t>(v_idx) * scratch_stride;
            float* vi = sc.v_im.data() + static_cast<size_t>(v_idx) * scratch_stride;
            int mu_col = mu + l;
            int c = 0;
            for (; c + 16 <= q; c += 16) {
                __m512 ar = _mm512_setzero_ps();
                __m512 ai = _mm512_setzero_ps();
                for (int m_off = 0; m_off < dim; ++m_off) {
                    __m512 vd = _mm512_set1_ps(d_blk[m_off * dim + mu_col]);
                    const float* xr = sc.xrot_re.data() + static_cast<size_t>(L_base + m_off) * scratch_stride + c;
                    const float* xi = sc.xrot_im.data() + static_cast<size_t>(L_base + m_off) * scratch_stride + c;
                    ar = _mm512_fmadd_ps(vd, _mm512_loadu_ps(xr), ar);
                    ai = _mm512_fmadd_ps(vd, _mm512_loadu_ps(xi), ai);
                }
                _mm512_storeu_ps(vr + c, ar);
                _mm512_storeu_ps(vi + c, ai);
            }
            for (; c < q; ++c) {
                float ar = 0.0f, ai = 0.0f;
                for (int m_off = 0; m_off < dim; ++m_off) {
                    float dv = d_blk[m_off * dim + mu_col];
                    ar += dv * sc.xrot_re[static_cast<size_t>(L_base + m_off) * scratch_stride + c];
                    ai += dv * sc.xrot_im[static_cast<size_t>(L_base + m_off) * scratch_stride + c];
                }
                vr[c] = ar;
                vi[c] = ai;
            }
        }
    }

    for (int mu = -l_eff; mu <= l_eff; ++mu) {
        int abs_mu = std::abs(mu);
        const c32* g_blk = g_tab + gax_m_offset(table_lmax, abs_mu);
        int g_dim = table_lmax - abs_mu + 1;
        int v_base = axial_ml_offset(l_eff, mu);
        for (int l = abs_mu; l <= l_eff; ++l) {
            float* wr = sc.w_re.data() + static_cast<size_t>(l * (l + 1) + mu) * scratch_stride;
            float* wi = sc.w_im.data() + static_cast<size_t>(l * (l + 1) + mu) * scratch_stride;
            int c = 0;
            for (; c + 16 <= q; c += 16) {
                __m512 ar = _mm512_setzero_ps();
                __m512 ai = _mm512_setzero_ps();
                for (int lp = abs_mu; lp <= l_eff; ++lp) {
                    c32 gval = transpose ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                         : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                    __m512 vgr = _mm512_set1_ps(gval.real());
                    __m512 vgi = _mm512_set1_ps(conjugate ? -gval.imag() : gval.imag());
                    const float* vr = sc.v_re.data() + static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride + c;
                    const float* vi = sc.v_im.data() + static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride + c;
                    __m512 vvr = _mm512_loadu_ps(vr);
                    __m512 vvi = _mm512_loadu_ps(vi);
                    ar = _mm512_fmadd_ps(vgr, vvr, ar);
                    ar = _mm512_fnmadd_ps(vgi, vvi, ar);
                    ai = _mm512_fmadd_ps(vgr, vvi, ai);
                    ai = _mm512_fmadd_ps(vgi, vvr, ai);
                }
                _mm512_storeu_ps(wr + c, ar);
                _mm512_storeu_ps(wi + c, ai);
            }
            for (; c < q; ++c) {
                float ar = 0.0f, ai = 0.0f;
                for (int lp = abs_mu; lp <= l_eff; ++lp) {
                    c32 gval = transpose ? g_blk[(lp - abs_mu) * g_dim + (l - abs_mu)]
                                         : g_blk[(l - abs_mu) * g_dim + (lp - abs_mu)];
                    float gr = gval.real();
                    float gi = conjugate ? -gval.imag() : gval.imag();
                    float vr = sc.v_re[static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride + c];
                    float vi = sc.v_im[static_cast<size_t>(v_base + (lp - abs_mu)) * scratch_stride + c];
                    ar += gr * vr - gi * vi;
                    ai += gr * vi + gi * vr;
                }
                wr[c] = ar;
                wi[c] = ai;
            }
        }
    }

    for (int l = 0; l <= l_eff; ++l) {
        const float* d_blk = d_tab + math::wigner_d_offset(l);
        int dim = 2 * l + 1;
        int L_base = l * l;
        for (int m = -l; m <= l; ++m) {
            int L = L_base + (m + l);
            const float* d_row = d_blk + (m + l) * dim;
            float cp = w_taper * sc.cos_phi[m + l_eff];
            float sp = w_taper * s_out * sc.sin_phi[m + l_eff];
            __m512 vcp = _mm512_set1_ps(cp);
            __m512 vsp = _mm512_set1_ps(sp);
            float* dr = dst_re + static_cast<size_t>(L) * dst_stride;
            float* di = dst_im + static_cast<size_t>(L) * dst_stride;
            int c = 0;
            for (; c + 16 <= q; c += 16) {
                __m512 zr = _mm512_setzero_ps();
                __m512 zi = _mm512_setzero_ps();
                for (int mu_off = 0; mu_off < dim; ++mu_off) {
                    __m512 vd = _mm512_set1_ps(d_row[mu_off]);
                    const float* wr = sc.w_re.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    const float* wi = sc.w_im.data() + static_cast<size_t>(L_base + mu_off) * scratch_stride + c;
                    zr = _mm512_fmadd_ps(vd, _mm512_loadu_ps(wr), zr);
                    zi = _mm512_fmadd_ps(vd, _mm512_loadu_ps(wi), zi);
                }
                __m512 yr = _mm512_loadu_ps(dr + c);
                __m512 yi = _mm512_loadu_ps(di + c);
                yr = _mm512_fmadd_ps(zr, vcp, yr);
                yr = _mm512_fnmadd_ps(zi, vsp, yr);
                yi = _mm512_fmadd_ps(zr, vsp, yi);
                yi = _mm512_fmadd_ps(zi, vcp, yi);
                _mm512_storeu_ps(dr + c, yr);
                _mm512_storeu_ps(di + c, yi);
            }
            for (; c < q; ++c) {
                float zr = 0.0f, zi = 0.0f;
                for (int mu_off = 0; mu_off < dim; ++mu_off) {
                    float dv = d_row[mu_off];
                    zr += dv * sc.w_re[static_cast<size_t>(L_base + mu_off) * scratch_stride + c];
                    zi += dv * sc.w_im[static_cast<size_t>(L_base + mu_off) * scratch_stride + c];
                }
                dr[c] += zr * cp - zi * sp;
                di[c] += zr * sp + zi * cp;
            }
        }
    }
}
#endif

inline void dispatch_edge_rtr_f64(SimdIsa isa, int table_lmax, int l_eff, int q, int scratch_stride,
                                  int src_stride, int dst_stride, double w_taper, bool transpose,
                                  bool conjugate, const double* d_tab, const c64* g_tab,
                                  double phi_val, const double* src_re, const double* src_im,
                                  double* dst_re, double* dst_im, RtrScratch64& sc) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (isa == SimdIsa::AVX512_FMA) {
        apply_edge_rtr_f64_avx512(table_lmax, l_eff, q, scratch_stride, src_stride, dst_stride,
                                  w_taper, transpose, conjugate, d_tab, g_tab, phi_val,
                                  src_re, src_im, dst_re, dst_im, sc);
        return;
    }
    if (isa == SimdIsa::AVX2_FMA) {
        apply_edge_rtr_f64_avx2(table_lmax, l_eff, q, scratch_stride, src_stride, dst_stride,
                                w_taper, transpose, conjugate, d_tab, g_tab, phi_val,
                                src_re, src_im, dst_re, dst_im, sc);
        return;
    }
#else
    (void)isa;
#endif
    apply_edge_rtr_f64_scalar(table_lmax, l_eff, q, scratch_stride, src_stride, dst_stride,
                              w_taper, transpose, conjugate, d_tab, g_tab, phi_val,
                              src_re, src_im, dst_re, dst_im, sc);
}

inline void dispatch_edge_rtr_f32(SimdIsa isa, int table_lmax, int l_eff, int q, int scratch_stride,
                                  int src_stride, int dst_stride, float w_taper, bool transpose,
                                  bool conjugate, const float* d_tab, const c32* g_tab,
                                  float phi_val, const float* src_re, const float* src_im,
                                  float* dst_re, float* dst_im, RtrScratch32& sc) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (isa == SimdIsa::AVX512_FMA) {
        apply_edge_rtr_f32_avx512(table_lmax, l_eff, q, scratch_stride, src_stride, dst_stride,
                                  w_taper, transpose, conjugate, d_tab, g_tab, phi_val,
                                  src_re, src_im, dst_re, dst_im, sc);
        return;
    }
    if (isa == SimdIsa::AVX2_FMA) {
        apply_edge_rtr_f32_avx2(table_lmax, l_eff, q, scratch_stride, src_stride, dst_stride,
                                w_taper, transpose, conjugate, d_tab, g_tab, phi_val,
                                src_re, src_im, dst_re, dst_im, sc);
        return;
    }
#else
    (void)isa;
#endif
    apply_edge_rtr_f32_scalar(table_lmax, l_eff, q, scratch_stride, src_stride, dst_stride,
                              w_taper, transpose, conjugate, d_tab, g_tab, phi_val,
                              src_re, src_im, dst_re, dst_im, sc);
}

// Helper structs matching apply_shells_gemm_impl view protocol
struct PlanarPackView64 {
    ConstPlanarView<double> in_planar;
    PlanarView<double> out_planar;
    const c64* in_interleaved = nullptr;
    c64* out_interleaved = nullptr;
};

struct PlanarPackView32 {
    ConstPlanarView<float> in_planar;
    PlanarView<float> out_planar;
    const c32* in_interleaved = nullptr;
    c32* out_interleaved = nullptr;
};

// Runs CSR RTR (or leftover edges after Shell-GEMM) on interleaved or planar buffers
template <typename TScalar, typename TComplex>
void run_rtr_edges_impl(const RTRPlan& plan,
                        const void* X_in,
                        bool X_is_planar,
                        void* Y_out,
                        bool Y_is_planar,
                        int q,
                        bool transpose,
                        bool conjugate,
                        bool near_only,
                        bool leftover_only) {
    int n_atoms = plan.n_atoms;
    int l_max = plan.max_lmax;
    int n_ch_max = plan.max_n_ch;
    int d_stride = math::wigner_d_total_size(l_max);
    int gax_stride = gax_size_per_r(l_max);
    SimdIsa isa = detect_cpu_capabilities().best_isa;
    int q_pad = (q + 15) & ~15;

    const TScalar* d_tab_base = nullptr;
    const TComplex* gax_base = nullptr;
    if constexpr (std::is_same_v<TScalar, double>) {
        d_tab_base = plan.d_tables_f64.data();
        gax_base = plan.gax_tables_f64.data();
    } else {
        d_tab_base = plan.d_tables_f32.data();
        gax_base = plan.gax_tables_f32.data();
    }

    // Build per-target linked-list if running leftover_only edges
    std::vector<int> head;
    std::vector<int> next;
    std::vector<int> edge_fwd_target;
    if (leftover_only) {
        if (plan.leftover_edges.empty()) return;
        int n_left = static_cast<int>(plan.leftover_edges.size());
        head.assign(n_atoms, -1);
        next.assign(n_left, -1);
        edge_fwd_target.resize(plan.n_edges);
        for (int a = 0; a < n_atoms; ++a) {
            for (int e = plan.row_ptr[a]; e < plan.row_ptr[a + 1]; ++e) {
                edge_fwd_target[e] = a;
            }
        }
        for (int idx = 0; idx < n_left; ++idx) {
            int e = plan.leftover_edges[idx];
            int tgt = transpose ? plan.col_idx[e] : edge_fwd_target[e];
            next[idx] = head[tgt];
            head[tgt] = idx;
        }
    }

    // Near-only transpose CSR (constructed lazily on first use when needed)
    std::vector<int> nn_t_row_ptr, nn_t_col_idx, nn_t_edge_idx;
    const int* row_ptr = nullptr;
    const int* col_idx = nullptr;
    const int* edge_map = nullptr;
    if (!leftover_only) {
        if (!near_only) {
            if (!transpose) {
                row_ptr = plan.row_ptr.data();
                col_idx = plan.col_idx.data();
            } else {
                row_ptr = plan.rev_col_ptr.data();
                col_idx = plan.rev_target_a.data();
                edge_map = plan.rev_edge_idx.data();
            }
        } else {
            if (!transpose) {
                row_ptr = plan.nn_row_ptr.data();
                col_idx = plan.col_idx.data();
                edge_map = plan.nn_edge_idx.data();
            } else {
                build_nn_reverse_csr(n_atoms, plan.nn_row_ptr, plan.nn_edge_idx, plan.col_idx,
                                     nn_t_row_ptr, nn_t_col_idx, nn_t_edge_idx);
                row_ptr = nn_t_row_ptr.data();
                col_idx = nn_t_col_idx.data();
                edge_map = nn_t_edge_idx.data();
            }
        }
    }

    std::vector<TScalar> pre_x_re, pre_x_im;
    if (!X_is_planar) {
        pre_x_re.resize(static_cast<size_t>(plan.n_dim) * q_pad);
        pre_x_im.resize(static_cast<size_t>(plan.n_dim) * q_pad);
        const TComplex* Xc_all = static_cast<const TComplex*>(X_in);
        parallel_for(0, plan.n_dim, [&](int row) {
            const TComplex* sr = Xc_all + static_cast<size_t>(row) * q;
            TScalar* dr = pre_x_re.data() + static_cast<size_t>(row) * q_pad;
            TScalar* di = pre_x_im.data() + static_cast<size_t>(row) * q_pad;
            for (int c = 0; c < q; ++c) {
                dr[c] = sr[c].real();
                di[c] = sr[c].imag();
            }
            for (int c = q; c < q_pad; ++c) {
                dr[c] = TScalar(0);
                di[c] = TScalar(0);
            }
        }, 64);
    }

    parallel_for(0, n_atoms, [&](int target) {
        int off_t = plan.atom_offset[target];
        int l_max_t = plan.atom_lmax[target];
        int n_ch_t = n_channels(l_max_t);

        if constexpr (std::is_same_v<TScalar, double>) {
            thread_local RtrScratch64 sc;
            sc.ensure(l_max, n_ch_max, q_pad);
            thread_local std::vector<double> loc_y_re, loc_y_im;
            if (!Y_is_planar) {
                size_t ysz = static_cast<size_t>(n_ch_t) * q_pad;
                if (loc_y_re.size() < ysz) { loc_y_re.resize(ysz); loc_y_im.resize(ysz); }
                std::fill_n(loc_y_re.data(), ysz, 0.0);
                std::fill_n(loc_y_im.data(), ysz, 0.0);
            }

            const auto* Xp = X_is_planar ? static_cast<const ConstPlanarView<double>*>(X_in) : nullptr;
            auto* Yp = Y_is_planar ? static_cast<PlanarView<double>*>(Y_out) : nullptr;
            c64* Yc = Y_is_planar ? nullptr : static_cast<c64*>(Y_out);

            double* dst_re = Y_is_planar ? Yp->row_re(off_t) : loc_y_re.data();
            double* dst_im = Y_is_planar ? Yp->row_im(off_t) : loc_y_im.data();
            int dst_stride = Y_is_planar ? Yp->stride : q_pad;

            auto process_edge = [&](int e, int source) {
                float wf = plan.taper_weights[e];
                if (wf == 0.0f) return;
                int l_eff = std::min(plan.edge_l_eff[e], std::min(l_max_t, plan.atom_lmax[source]));
                int off_s = plan.atom_offset[source];
                const double* src_re = X_is_planar ? Xp->row_re(off_s) : (pre_x_re.data() + static_cast<size_t>(off_s) * q_pad);
                const double* src_im = X_is_planar ? Xp->row_im(off_s) : (pre_x_im.data() + static_cast<size_t>(off_s) * q_pad);
                int src_stride = X_is_planar ? Xp->stride : q_pad;
                dispatch_edge_rtr_f64(
                    isa, l_max, l_eff, q, q_pad, src_stride, dst_stride,
                    static_cast<double>(wf), transpose, conjugate,
                    d_tab_base + static_cast<size_t>(plan.theta_idx[e]) * d_stride,
                    gax_base + static_cast<size_t>(plan.r_idx[e]) * gax_stride,
                    plan.phi_f64[e], src_re, src_im, dst_re, dst_im, sc);
            };

            if (leftover_only) {
                if (head[target] < 0) return;
                for (int idx = head[target]; idx >= 0; idx = next[idx]) {
                    int e = plan.leftover_edges[idx];
                    int source = transpose ? edge_fwd_target[e] : plan.col_idx[e];
                    process_edge(e, source);
                }
            } else {
                if (row_ptr[target] >= row_ptr[target + 1]) return;
                for (int p = row_ptr[target]; p < row_ptr[target + 1]; ++p) {
                    int e = edge_map ? edge_map[p] : p;
                    int source = edge_map ? (transpose ? col_idx[p] : plan.col_idx[e]) : col_idx[p];
                    process_edge(e, source);
                }
            }

            if (!Y_is_planar) {
                c64* Yt = Yc + static_cast<size_t>(off_t) * q;
                for (int L = 0; L < n_ch_t; ++L) {
                    const double* sr = loc_y_re.data() + static_cast<size_t>(L) * q_pad;
                    const double* si = loc_y_im.data() + static_cast<size_t>(L) * q_pad;
                    c64* drow = Yt + static_cast<size_t>(L) * q;
                    for (int c = 0; c < q; ++c) drow[c] += c64(sr[c], si[c]);
                }
            }
        } else {
            thread_local RtrScratch32 sc;
            sc.ensure(l_max, n_ch_max, q_pad);
            thread_local std::vector<float> loc_y_re, loc_y_im;
            if (!Y_is_planar) {
                size_t ysz = static_cast<size_t>(n_ch_t) * q_pad;
                if (loc_y_re.size() < ysz) { loc_y_re.resize(ysz); loc_y_im.resize(ysz); }
                std::fill_n(loc_y_re.data(), ysz, 0.0f);
                std::fill_n(loc_y_im.data(), ysz, 0.0f);
            }

            const auto* Xp = X_is_planar ? static_cast<const ConstPlanarView<float>*>(X_in) : nullptr;
            auto* Yp = Y_is_planar ? static_cast<PlanarView<float>*>(Y_out) : nullptr;
            c32* Yc = Y_is_planar ? nullptr : static_cast<c32*>(Y_out);

            float* dst_re = Y_is_planar ? Yp->row_re(off_t) : loc_y_re.data();
            float* dst_im = Y_is_planar ? Yp->row_im(off_t) : loc_y_im.data();
            int dst_stride = Y_is_planar ? Yp->stride : q_pad;

            auto process_edge = [&](int e, int source) {
                float wf = plan.taper_weights[e];
                if (wf == 0.0f) return;
                int l_eff = std::min(plan.edge_l_eff[e], std::min(l_max_t, plan.atom_lmax[source]));
                int off_s = plan.atom_offset[source];
                const float* src_re = X_is_planar ? Xp->row_re(off_s) : (pre_x_re.data() + static_cast<size_t>(off_s) * q_pad);
                const float* src_im = X_is_planar ? Xp->row_im(off_s) : (pre_x_im.data() + static_cast<size_t>(off_s) * q_pad);
                int src_stride = X_is_planar ? Xp->stride : q_pad;
                dispatch_edge_rtr_f32(
                    isa, l_max, l_eff, q, q_pad, src_stride, dst_stride,
                    wf, transpose, conjugate,
                    d_tab_base + static_cast<size_t>(plan.theta_idx[e]) * d_stride,
                    gax_base + static_cast<size_t>(plan.r_idx[e]) * gax_stride,
                    plan.phi_f32[e], src_re, src_im, dst_re, dst_im, sc);
            };

            if (leftover_only) {
                if (head[target] < 0) return;
                for (int idx = head[target]; idx >= 0; idx = next[idx]) {
                    int e = plan.leftover_edges[idx];
                    int source = transpose ? edge_fwd_target[e] : plan.col_idx[e];
                    process_edge(e, source);
                }
            } else {
                if (row_ptr[target] >= row_ptr[target + 1]) return;
                for (int p = row_ptr[target]; p < row_ptr[target + 1]; ++p) {
                    int e = edge_map ? edge_map[p] : p;
                    int source = edge_map ? (transpose ? col_idx[p] : plan.col_idx[e]) : col_idx[p];
                    process_edge(e, source);
                }
            }

            if (!Y_is_planar) {
                c32* Yt = Yc + static_cast<size_t>(off_t) * q;
                for (int L = 0; L < n_ch_t; ++L) {
                    const float* sr = loc_y_re.data() + static_cast<size_t>(L) * q_pad;
                    const float* si = loc_y_im.data() + static_cast<size_t>(L) * q_pad;
                    c32* drow = Yt + static_cast<size_t>(L) * q;
                    for (int c = 0; c < q; ++c) drow[c] += c32(sr[c], si[c]);
                }
            }
        }
    }, 1);
}

// Assemble one dense off-diagonal block for A = I - T*G0 (transpose=false) or I - (G0)^T * T (transpose=true)
template <typename TScalar, typename TComplex>
void assemble_block_cpu(int table_lmax,
                        int l_eff,
                        int n_ch_a,
                        int n_ch_b,
                        TScalar w_taper,
                        const TScalar* d_tab,
                        const TComplex* g_tab,
                        double phi,
                        const TComplex* t_a,
                        const TComplex* t_b,
                        bool transpose,
                        int ld_col,
                        TComplex* A_block_colmajor) {
    int max_la = 0, m_dum = 0;
    L_to_lm(n_ch_a - 1, max_la, m_dum);
    int max_lb = 0;
    L_to_lm(n_ch_b - 1, max_lb, m_dum);
    int l_cut = std::min(l_eff, std::min(max_la, max_lb));

    std::vector<TComplex> exp_pos(2 * l_cut + 1);
    for (int m = -l_cut; m <= l_cut; ++m) {
        double ang = static_cast<double>(m) * phi;
        exp_pos[m + l_cut] = TComplex(static_cast<TScalar>(std::cos(ang)),
                                      static_cast<TScalar>(std::sin(ang)));
    }

    int n_ch_cut = n_channels(l_cut);
    int n_mu = 2 * l_cut + 1;
    std::vector<TComplex> W(static_cast<size_t>(n_mu) * (l_cut + 1) * n_ch_cut, TComplex(0, 0));
    size_t l_stride = n_ch_cut;
    size_t mu_stride = static_cast<size_t>(l_cut + 1) * l_stride;

    for (int mu = -l_cut; mu <= l_cut; ++mu) {
        int am = std::abs(mu);
        const TComplex* g_blk = g_tab + gax_m_offset(table_lmax, am);
        int g_dim = table_lmax - am + 1;
        TComplex* W_mu = W.data() + static_cast<size_t>(mu + l_cut) * mu_stride;
        for (int lp = am; lp <= l_cut; ++lp) {
            const TScalar* dlp = d_tab + math::wigner_d_offset(lp);
            int dim_lp = 2 * lp + 1;
            int lp0 = lp * lp;
            for (int mp_off = 0; mp_off < dim_lp; ++mp_off) {
                TScalar dval = dlp[mp_off * dim_lp + (mu + lp)];
                int L_p = lp0 + mp_off;
                for (int l = am; l <= l_cut; ++l) {
                    const TComplex& gval = g_blk[(l - am) * g_dim + (lp - am)];
                    W_mu[static_cast<size_t>(l) * l_stride + L_p] = gval * dval;
                }
            }
        }
    }

    // Standard block G0_{ab}: row L=(l,m) at atom a, col L'=(lp,mp) at atom b.
    // Forward block at (row=L at a, col=L' at b): -w * t_a[L] * G0_{ab}[L, L']
    // Transpose block at (row=L' at b, col=L at a): -w * (G0_{ab})^T[L', L] * t_a[L] = (-w * t_a[L] * G0_{ab}[L, L']) transposed!
    for (int l = 0; l <= l_cut; ++l) {
        const TScalar* dl = d_tab + math::wigner_d_offset(l);
        int dim_l = 2 * l + 1;
        int L0 = l * l;
        for (int m_off = 0; m_off < dim_l; ++m_off) {
            int m = m_off - l;
            int L = L0 + m_off;
            TComplex left_s = (-w_taper) * std::conj(exp_pos[m + l_cut]) * t_a[L];
            (void)t_b;
            const TScalar* d_row = dl + m_off * dim_l;
            for (int lp = 0; lp <= l_cut; ++lp) {
                int L0p = lp * lp;
                int dim_lp = 2 * lp + 1;
                int mu_lim = std::min(l, lp);
                for (int mp_off = 0; mp_off < dim_lp; ++mp_off) {
                    int mp = mp_off - lp;
                    int L_p = L0p + mp_off;
                    TComplex acc(0, 0);
                    for (int mu = -mu_lim; mu <= mu_lim; ++mu) {
                        TScalar d1 = d_row[mu + l];
                        const TComplex& wv = W[static_cast<size_t>(mu + l_cut) * mu_stride +
                                               static_cast<size_t>(l) * l_stride + L_p];
                        acc += wv * d1;
                    }
                    TComplex val = left_s * acc * exp_pos[mp + l_cut];
                    if (!transpose) {
                        A_block_colmajor[static_cast<size_t>(L_p) * ld_col + L] = val;
                    } else {
                        A_block_colmajor[static_cast<size_t>(L) * ld_col + L_p] = val;
                    }
                }
            }
        }
    }
}

template <typename TScalar, typename TComplex>
void assemble_subblock_cpu_impl(const RTRPlan& plan,
                                const int* atom_indices,
                                int n_sub,
                                const TComplex* t_diag,
                                TComplex* A_sub_colmajor,
                                bool transpose) {
    if (n_sub <= 0) return;

    std::vector<int> sub_off(n_sub + 1, 0);
    std::vector<int> atom_to_sub(plan.n_atoms, -1);
    for (int i = 0; i < n_sub; ++i) {
        int a = atom_indices[i];
        if (a < 0 || a >= plan.n_atoms) {
            throw std::out_of_range("assemble_subblock_cpu: atom index out of range");
        }
        atom_to_sub[a] = i;
        sub_off[i + 1] = sub_off[i] + n_channels(plan.atom_lmax[a]);
    }
    int N_sub = sub_off.back();
    std::fill_n(A_sub_colmajor, static_cast<size_t>(N_sub) * N_sub, TComplex(0, 0));
    for (int i = 0; i < N_sub; ++i) A_sub_colmajor[static_cast<size_t>(i) * N_sub + i] = TComplex(1, 0);
    if (plan.n_edges == 0) return;

    int d_stride = math::wigner_d_total_size(plan.max_lmax);
    int gax_stride = gax_size_per_r(plan.max_lmax);
    const TScalar* d_base = nullptr;
    const TComplex* g_base = nullptr;
    if constexpr (std::is_same_v<TScalar, double>) {
        d_base = plan.d_tables_f64.data();
        g_base = plan.gax_tables_f64.data();
    } else {
        d_base = plan.d_tables_f32.data();
        g_base = plan.gax_tables_f32.data();
    }

    parallel_for(0, n_sub, [&](int ia) {
        int a = atom_indices[ia];
        int off_a = plan.atom_offset[a];
        int n_ch_a = n_channels(plan.atom_lmax[a]);
        for (int e = plan.row_ptr[a]; e < plan.row_ptr[a + 1]; ++e) {
            int b = plan.col_idx[e];
            int ib = atom_to_sub[b];
            if (ib < 0) continue;
            TScalar w = static_cast<TScalar>(plan.taper_weights[e]);
            if (w == TScalar(0)) continue;
            int off_b = plan.atom_offset[b];
            int n_ch_b = n_channels(plan.atom_lmax[b]);

            TComplex* dst = !transpose
                                ? (A_sub_colmajor + static_cast<size_t>(sub_off[ib]) * N_sub + sub_off[ia])
                                : (A_sub_colmajor + static_cast<size_t>(sub_off[ia]) * N_sub + sub_off[ib]);
            assemble_block_cpu<TScalar, TComplex>(
                plan.max_lmax, plan.edge_l_eff[e], n_ch_a, n_ch_b, w,
                d_base + static_cast<size_t>(plan.theta_idx[e]) * d_stride,
                g_base + static_cast<size_t>(plan.r_idx[e]) * gax_stride,
                plan.phi_f64[e], t_diag + off_a, t_diag + off_b, transpose, N_sub, dst);
        }
    }, 2);
}

// ============================================================================
// Rehr-Albers Separable Curved-Wave Modes & Scalar Wynn-Epsilon Pade
// ============================================================================
struct RaModeInfo {
    int mu = 0;
    int abs_mu = 0;
    int k_idx = 0;
};

inline std::vector<RaModeInfo> build_ra_modes(int nu) {
    std::vector<RaModeInfo> modes;
    modes.reserve(ra_n_lambda(nu));
    for (int mu = -nu; mu <= nu; ++mu) {
        int am = std::abs(mu);
        int k_max = (nu - am) / 2;
        for (int k = 0; k <= k_max; ++k) modes.push_back({mu, am, k});
    }
    return modes;
}

inline void build_ra_radial_modes(int l_max,
                                  int nu,
                                  c64 k_tilde,
                                  const std::vector<double>& unique_r,
                                  const std::vector<double>& w_l,
                                  const std::vector<RaModeInfo>& modes,
                                  std::vector<c64>& u_modes_out,
                                  std::vector<c64>& v_modes_out) {
    int n_r = static_cast<int>(unique_r.size());
    int n_lam = static_cast<int>(modes.size());
    int lp1 = l_max + 1;
    u_modes_out.assign(static_cast<size_t>(n_r) * lp1 * n_lam, c64(0.0, 0.0));
    v_modes_out.assign(static_cast<size_t>(n_r) * lp1 * n_lam, c64(0.0, 0.0));
    if (n_r == 0) return;

    int m_lim = std::min(nu, l_max);
    const GaxGauntCache& gcache = get_gax_gaunt_cache(l_max);

    int k_stride = nu / 2 + 1;
    std::vector<std::vector<int>> modes_for_mk((m_lim + 1) * k_stride);
    for (int lam = 0; lam < n_lam; ++lam) {
        if (modes[lam].abs_mu <= m_lim) {
            modes_for_mk[modes[lam].abs_mu * k_stride + modes[lam].k_idx].push_back(lam);
        }
    }

    // Group entries by m
    std::vector<std::vector<int>> ent_by_m(l_max + 1);
    for (int ie = 0; ie < static_cast<int>(gcache.entries.size()); ++ie) {
        // Compute m from offset
        int m_found = 0;
        for (int m = 0; m <= l_max; ++m) {
            if (gcache.entries[ie].offset_l_lp >= gax_m_offset(l_max, m)) m_found = m;
            else break;
        }
        ent_by_m[m_found].push_back(ie);
    }

    SingleThreadBlasGuard blas_guard;
    parallel_for(0, n_r, [&](int ir) {
        std::vector<c64> h_buf(2 * l_max + 1);
        std::vector<c64> A_col(lp1 * lp1);
        std::vector<c64> U_col(lp1 * lp1);
        std::vector<c64> VT_col(lp1 * lp1);
        std::vector<double> S_vals(lp1);
        std::vector<double> rwork(5 * lp1 + 16);
        int lwork = 4 * lp1 + 64;
        std::vector<c64> work(lwork);

        c64 z = k_tilde * unique_r[ir];
        math::sph_hankel1_array(2 * l_max, z, h_buf.data());
        c64* u_dst = u_modes_out.data() + static_cast<size_t>(ir) * lp1 * n_lam;
        c64* v_dst = v_modes_out.data() + static_cast<size_t>(ir) * lp1 * n_lam;

        for (int m = 0; m <= m_lim; ++m) {
            int dim = l_max - m + 1;
            std::fill(A_col.begin(), A_col.begin() + dim * dim, c64(0.0, 0.0));
            for (int ie : ent_by_m[m]) {
                const auto& ent = gcache.entries[ie];
                c64 sum(0.0, 0.0);
                int end = ent.lpp_begin + ent.lpp_count;
                for (int k = ent.lpp_begin; k < end; ++k) {
                    sum += math::pow_i(gcache.pow_i_phase[k]) * (h_buf[gcache.lpp_idx[k]] * gcache.weights[k]);
                }
                double wl = w_l[ent.l];
                double wlp = w_l[ent.lp];
                A_col[(ent.lp - m) * dim + (ent.l - m)] = sum * (wl * wlp);
                if (ent.l != ent.lp) {
                    c64 sym = (((ent.l - ent.lp) & 1) != 0) ? -sum : sum;
                    A_col[(ent.l - m) * dim + (ent.lp - m)] = sym * (wl * wlp);
                }
            }

            const char jobu = 'S', jobvt = 'S';
            int info = 0;
            zgesvd_(&jobu, &jobvt, &dim, &dim, A_col.data(), &dim,
                    S_vals.data(), U_col.data(), &dim, VT_col.data(), &dim,
                    work.data(), &lwork, rwork.data(), &info);
            if (info != 0) {
                throw std::runtime_error("build_ra_radial_modes: zgesvd_ failed");
            }

            int r_m = (nu - m) / 2 + 1;
            int k_use = std::min(r_m, dim);
            for (int k = 0; k < k_use; ++k) {
                double sq_s = std::sqrt(std::max(0.0, S_vals[k]));
                const auto& lams = modes_for_mk[m * k_stride + k];
                for (int l_off = 0; l_off < dim; ++l_off) {
                    int l = m + l_off;
                    double inv_wl = sq_s / w_l[l];
                    c64 u_c = U_col[k * dim + l_off] * inv_wl;
                    c64 v_c = VT_col[l_off * dim + k] * inv_wl;
                    for (int lam : lams) {
                        u_dst[l * n_lam + lam] = u_c;
                        v_dst[l * n_lam + lam] = v_c;
                    }
                }
            }
        }
    }, 1);
}

inline c64 wynn_epsilon_resum(const c64* terms, int n_orders, int skip_init) {
    if (n_orders <= 0) return c64(0.0, 0.0);
    int k0 = std::min(skip_init, n_orders - 1);
    c64 prefix(0.0, 0.0);
    for (int i = 0; i < k0; ++i) prefix += terms[i];

    int m = n_orders - k0;
    std::vector<c64> s(m);
    c64 acc(0.0, 0.0);
    for (int i = 0; i < m; ++i) {
        acc += terms[k0 + i];
        s[i] = acc;
    }
    if (m <= 2) return prefix + s.back();

    std::vector<c64> e_prev(m + 1, c64(0.0, 0.0));
    std::vector<c64> e_curr = s;
    c64 best = s.back();

    for (int col = 1; col < m; ++col) {
        int next_len = m - col;
        std::vector<c64> e_next(next_len);
        bool breakdown = false;
        for (int i = 0; i < next_len; ++i) {
            c64 diff = e_curr[i + 1] - e_curr[i];
            if (std::abs(diff) < 1e-30) {
                breakdown = true;
                break;
            }
            c64 prev_val = (col == 1) ? c64(0.0, 0.0) : e_prev[i + 1];
            e_next[i] = prev_val + c64(1.0, 0.0) / diff;
        }
        if (breakdown) break;
        if ((col & 1) == 0 && next_len > 0) {
            c64 cand = e_next.back();
            if (std::isfinite(cand.real()) && std::isfinite(cand.imag())) best = cand;
        }
        e_prev.swap(e_curr);
        e_curr.swap(e_next);
    }
    return prefix + best;
}

bool edgedp_svd_lstsq_c64(int m,
                          int n,
                          const std::vector<c64>& A_in,
                          const std::vector<c64>& b_in,
                          double rcond,
                          std::vector<c64>& x_out) {
    if (m <= 0 || n <= 0) return false;
    int k = std::min(m, n);
    std::vector<c64> A = A_in;
    std::vector<double> S(k, 0.0);
    std::vector<c64> U(static_cast<size_t>(m) * k, c64(0.0, 0.0));
    std::vector<c64> VT(static_cast<size_t>(k) * n, c64(0.0, 0.0));
    std::vector<double> rwork(static_cast<size_t>(5) * k, 0.0);

    const char jobu = 'S', jobvt = 'S';
    int lwork = -1, info = 0;
    c64 work_query(0.0, 0.0);
    zgesvd_(&jobu, &jobvt, &m, &n, A.data(), &m, S.data(),
            U.data(), &m, VT.data(), &k, &work_query, &lwork, rwork.data(), &info);
    if (info != 0) return false;
    lwork = std::max(1, static_cast<int>(work_query.real()) + 1);
    std::vector<c64> work(lwork);
    zgesvd_(&jobu, &jobvt, &m, &n, A.data(), &m, S.data(),
            U.data(), &m, VT.data(), &k, work.data(), &lwork, rwork.data(), &info);
    if (info != 0 || S[0] <= 1e-300 || !std::isfinite(S[0])) return false;

    double thresh = rcond * S[0];
    std::vector<c64> utb(k, c64(0.0, 0.0));
    for (int j = 0; j < k; ++j) {
        if (S[j] <= thresh) continue;
        c64 dot(0.0, 0.0);
        const c64* uj = U.data() + static_cast<size_t>(j) * m;
        for (int i = 0; i < m; ++i) dot += std::conj(uj[i]) * b_in[i];
        utb[j] = dot / S[j];
    }

    x_out.assign(n, c64(0.0, 0.0));
    for (int j = 0; j < k; ++j) {
        if (S[j] <= thresh) continue;
        c64 coeff = utb[j];
        for (int i = 0; i < n; ++i) {
            x_out[i] += std::conj(VT[static_cast<size_t>(i) * k + j]) * coeff;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(x_out[i].real()) || !std::isfinite(x_out[i].imag())) return false;
    }
    return true;
}

bool edgedp_extrapolate_mpe_rre(const c64* seq,
                                int n_terms,
                                int vec_len,
                                int mode,
                                std::vector<c64>& out) {
    if (seq == nullptr || vec_len <= 0 || n_terms <= 0) {
        out.clear();
        return false;
    }
    auto copy_last = [&]() {
        out.resize(vec_len);
        std::copy_n(seq + static_cast<size_t>(n_terms - 1) * vec_len, vec_len, out.data());
    };
    if (n_terms < 3 || (mode != 2 && mode != 3)) {
        copy_last();
        return false;
    }

    int m = n_terms - 1;
    int k = m - 1;
    auto get_S = [&](int j, int r) -> c64 {
        return seq[static_cast<size_t>(j) * vec_len + r];
    };

    if (mode == 2) {
        std::vector<c64> A(static_cast<size_t>(vec_len) * k);
        std::vector<c64> b(vec_len);
        for (int j = 0; j < k; ++j) {
            c64* col = A.data() + static_cast<size_t>(j) * vec_len;
            for (int r = 0; r < vec_len; ++r) col[r] = get_S(j + 1, r) - get_S(j, r);
        }
        for (int r = 0; r < vec_len; ++r) b[r] = -(get_S(k + 1, r) - get_S(k, r));

        std::vector<c64> c_ls;
        if (!edgedp_svd_lstsq_c64(vec_len, k, A, b, 1e-12, c_ls)) {
            copy_last();
            return false;
        }
        c64 sum_c(1.0, 0.0);
        for (int j = 0; j < k; ++j) sum_c += c_ls[j];
        if (std::abs(sum_c) < 1e-14 || !std::isfinite(sum_c.real()) || !std::isfinite(sum_c.imag())) {
            copy_last();
            return false;
        }
        out.assign(vec_len, c64(0.0, 0.0));
        c64 inv_sum = c64(1.0, 0.0) / sum_c;
        for (int j = 0; j < k; ++j) {
            c64 gam = c_ls[j] * inv_sum;
            for (int r = 0; r < vec_len; ++r) out[r] += gam * get_S(j, r);
        }
        for (int r = 0; r < vec_len; ++r) out[r] += inv_sum * get_S(k, r);
    } else {
        std::vector<c64> V(static_cast<size_t>(vec_len) * k);
        std::vector<c64> b(vec_len);
        for (int r = 0; r < vec_len; ++r) b[r] = -(get_S(1, r) - get_S(0, r));
        for (int j = 0; j < k; ++j) {
            c64* col = V.data() + static_cast<size_t>(j) * vec_len;
            for (int r = 0; r < vec_len; ++r) {
                c64 u_j = get_S(j + 1, r) - get_S(j, r);
                c64 u_jp1 = get_S(j + 2, r) - get_S(j + 1, r);
                col[r] = u_jp1 - u_j;
            }
        }
        std::vector<c64> a_ls;
        if (!edgedp_svd_lstsq_c64(vec_len, k, V, b, 1e-12, a_ls)) {
            copy_last();
            return false;
        }
        out.resize(vec_len);
        for (int r = 0; r < vec_len; ++r) out[r] = get_S(0, r);
        for (int j = 0; j < k; ++j) {
            c64 aj = a_ls[j];
            for (int r = 0; r < vec_len; ++r) out[r] += aj * (get_S(j + 1, r) - get_S(j, r));
        }
    }

    for (int r = 0; r < vec_len; ++r) {
        if (!std::isfinite(out[r].real()) || !std::isfinite(out[r].imag())) {
            copy_last();
            return false;
        }
    }
    return true;
}

inline c64 edp_m_rad(int l_c, int l_f, c64 rad_minus, c64 rad_plus) noexcept {
    if (l_c >= 1 && l_f == l_c - 1) return rad_minus;
    return rad_plus;
}


// Zero-TLS planar G_block micro-GEMM: (o_re, o_im)[M x N] += op(G) * (p_re, p_im)[K x N]
#if defined(__x86_64__) || defined(_M_X64)
[[gnu::target("avx2,fma")]]
inline void shell_planar_gblock_f32_avx2(int M, int K, int n_cols, int stride,
                                         const c32* G, int ldG,
                                         bool transpose, bool conjugate,
                                         const float* p_re, const float* p_im,
                                         float* o_re, float* o_im) noexcept {
    float csgn = conjugate ? -1.0f : 1.0f;
    for (int r = 0; r < M; ++r) {
        float* or_row = o_re + static_cast<size_t>(r) * stride;
        float* oi_row = o_im + static_cast<size_t>(r) * stride;
        int c = 0;
        for (; c + 8 <= n_cols; c += 8) {
            __m256 ar = _mm256_setzero_ps(), ai = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                c32 gv = transpose ? G[static_cast<size_t>(k) * ldG + r] : G[static_cast<size_t>(r) * ldG + k];
                __m256 vgr = _mm256_set1_ps(gv.real());
                __m256 vgi = _mm256_set1_ps(csgn * gv.imag());
                __m256 pr = _mm256_loadu_ps(p_re + static_cast<size_t>(k) * stride + c);
                __m256 pi = _mm256_loadu_ps(p_im + static_cast<size_t>(k) * stride + c);
                ar = _mm256_fmadd_ps(vgr, pr, _mm256_fnmadd_ps(vgi, pi, ar));
                ai = _mm256_fmadd_ps(vgr, pi, _mm256_fmadd_ps(vgi, pr, ai));
            }
            _mm256_storeu_ps(or_row + c, ar);
            _mm256_storeu_ps(oi_row + c, ai);
        }
        for (; c < n_cols; ++c) {
            float ar = 0.0f, ai = 0.0f;
            for (int k = 0; k < K; ++k) {
                c32 gv = transpose ? G[static_cast<size_t>(k) * ldG + r] : G[static_cast<size_t>(r) * ldG + k];
                float gr = gv.real(), gi = csgn * gv.imag();
                float pr = p_re[static_cast<size_t>(k) * stride + c];
                float pi = p_im[static_cast<size_t>(k) * stride + c];
                ar += gr * pr - gi * pi;
                ai += gr * pi + gi * pr;
            }
            or_row[c] = ar;
            oi_row[c] = ai;
        }
    }
}

[[gnu::target("avx2,fma")]]
inline void shell_planar_gblock_f64_avx2(int M, int K, int n_cols, int stride,
                                         const c64* G, int ldG,
                                         bool transpose, bool conjugate,
                                         const double* p_re, const double* p_im,
                                         double* o_re, double* o_im) noexcept {
    double csgn = conjugate ? -1.0 : 1.0;
    for (int r = 0; r < M; ++r) {
        double* or_row = o_re + static_cast<size_t>(r) * stride;
        double* oi_row = o_im + static_cast<size_t>(r) * stride;
        int c = 0;
        for (; c + 4 <= n_cols; c += 4) {
            __m256d ar = _mm256_setzero_pd(), ai = _mm256_setzero_pd();
            for (int k = 0; k < K; ++k) {
                c64 gv = transpose ? G[static_cast<size_t>(k) * ldG + r] : G[static_cast<size_t>(r) * ldG + k];
                __m256d vgr = _mm256_set1_pd(gv.real());
                __m256d vgi = _mm256_set1_pd(csgn * gv.imag());
                __m256d pr = _mm256_loadu_pd(p_re + static_cast<size_t>(k) * stride + c);
                __m256d pi = _mm256_loadu_pd(p_im + static_cast<size_t>(k) * stride + c);
                ar = _mm256_fmadd_pd(vgr, pr, _mm256_fnmadd_pd(vgi, pi, ar));
                ai = _mm256_fmadd_pd(vgr, pi, _mm256_fmadd_pd(vgi, pr, ai));
            }
            _mm256_storeu_pd(or_row + c, ar);
            _mm256_storeu_pd(oi_row + c, ai);
        }
        for (; c < n_cols; ++c) {
            double ar = 0.0, ai = 0.0;
            for (int k = 0; k < K; ++k) {
                c64 gv = transpose ? G[static_cast<size_t>(k) * ldG + r] : G[static_cast<size_t>(r) * ldG + k];
                double gr = gv.real(), gi = csgn * gv.imag();
                double pr = p_re[static_cast<size_t>(k) * stride + c];
                double pi = p_im[static_cast<size_t>(k) * stride + c];
                ar += gr * pr - gi * pi;
                ai += gr * pi + gi * pr;
            }
            or_row[c] = ar;
            oi_row[c] = ai;
        }
    }
}
#endif

template <typename TScalar, typename TComplex>
inline void shell_planar_gblock_gemm(SimdIsa isa, int M, int K, int n_cols, int stride,
                                     const TComplex* G, int ldG, bool transpose, bool conjugate,
                                     const TScalar* p_re, const TScalar* p_im,
                                     TScalar* o_re, TScalar* o_im) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (isa >= SimdIsa::AVX2_FMA) {
        if constexpr (std::is_same_v<TScalar, float>) shell_planar_gblock_f32_avx2(M, K, n_cols, stride, G, ldG, transpose, conjugate, p_re, p_im, o_re, o_im);
        else shell_planar_gblock_f64_avx2(M, K, n_cols, stride, G, ldG, transpose, conjugate, p_re, p_im, o_re, o_im);
        return;
    }
#endif
    (void)isa;
    TScalar csgn = conjugate ? TScalar(-1) : TScalar(1);
    for (int r = 0; r < M; ++r) {
        TScalar* or_row = o_re + static_cast<size_t>(r) * stride;
        TScalar* oi_row = o_im + static_cast<size_t>(r) * stride;
        for (int c = 0; c < n_cols; ++c) {
            TScalar ar(0), ai(0);
            for (int k = 0; k < K; ++k) {
                TComplex gv = transpose ? G[static_cast<size_t>(k) * ldG + r] : G[static_cast<size_t>(r) * ldG + k];
                TScalar gr = gv.real(), gi = csgn * gv.imag();
                TScalar pr = p_re[static_cast<size_t>(k) * stride + c];
                TScalar pi = p_im[static_cast<size_t>(k) * stride + c];
                ar += gr * pr - gi * pi;
                ai += gr * pi + gi * pr;
            }
            or_row[c] = ar;
            oi_row[c] = ai;
        }
    }
}

template <typename TComplex, typename TShellView>
void apply_shells_gemm_impl(const RTRPlan& plan,
                            const TShellView& X_view,
                            bool X_is_planar,
                            TShellView& Y_view,
                            bool Y_is_planar,
                            int q,
                            bool transpose,
                            bool conjugate) {
    using TScalar = std::conditional_t<std::is_same_v<TComplex, c64>, double, float>;
    int n_shells = static_cast<int>(plan.bond_shells.size());
    if (n_shells == 0 || q <= 0) return;

    int l_max = plan.max_lmax;
    int d_stride = math::wigner_d_total_size(l_max);
    int gax_stride = gax_size_per_r(l_max);
    SimdIsa isa = detect_cpu_capabilities().best_isa;

    const TScalar* d_tab_base = nullptr;
    const TComplex* gax_base = nullptr;
    if constexpr (std::is_same_v<TScalar, double>) {
        d_tab_base = plan.d_tables_f64.data();
        gax_base = plan.gax_tables_f64.data();
    } else {
        d_tab_base = plan.d_tables_f32.data();
        gax_base = plan.gax_tables_f32.data();
    }

    int batch_edges = std::max(2, std::min(16, (std::is_same_v<TScalar, float> ? 48 : 24) / std::max(1, q)));
    std::vector<ShellChunkTask> tasks;
    tasks.reserve(static_cast<size_t>(n_shells) * 2);
    for (int s = 0; s < n_shells; ++s) {
        int m_s = static_cast<int>(plan.bond_shells[s].target_atoms.size());
        for (int pos = 0; pos < m_s; pos += batch_edges) {
            tasks.push_back({s, pos, std::min(batch_edges, m_s - pos)});
        }
    }
    if (tasks.empty()) return;

#ifdef _OPENMP
    const bool need_locks = (omp_get_max_threads() > 1) || (global_thread_pool().num_threads() > 1);
#else
    const bool need_locks = (global_thread_pool().num_threads() > 1);
#endif
    std::vector<std::atomic<uint8_t>> atom_locks(need_locks ? plan.n_atoms : 0);
    for (auto& lk : atom_locks) lk.store(0, std::memory_order_relaxed);

    SingleThreadBlasGuard blas_guard;
    parallel_for(0, static_cast<int>(tasks.size()), [&](int itask) {
        const auto& tk = tasks[itask];
        const BondShell& sh = plan.bond_shells[tk.shell_idx];
        int n_ch_a = n_channels(sh.max_la);
        int n_ch_b = n_channels(sh.max_lb);
        int in_ch = transpose ? n_ch_a : n_ch_b;
        int out_ch = transpose ? n_ch_b : n_ch_a;
        int l_eff = std::min(sh.l_eff, std::min(sh.max_la, sh.max_lb));
        int l_cut_ch = n_channels(l_eff);
        int n_cols = tk.count * q;
        int col_pad = (n_cols + 15) & ~15;

        if constexpr (std::is_same_v<TScalar, double>) {
            const BondShell* g_owner = &sh;
            bool flip_neg = false;
            if (sh.is_neg_partner && sh.pair_shell_idx >= 0 &&
                !plan.bond_shells[sh.pair_shell_idx].G_block_f64.empty()) {
                g_owner = &plan.bond_shells[sh.pair_shell_idx];
                flip_neg = true;
            }
            const bool use_gblock = !g_owner->G_block_f64.empty() && (l_eff <= 4 || q >= 24);
            int op_in_ch = use_gblock ? std::min(in_ch, l_cut_ch) : l_cut_ch;
            int op_out_ch = use_gblock ? std::min(out_ch, l_cut_ch) : l_cut_ch;
            thread_local RtrScratch64 sc;
            sc.ensure(l_max, l_cut_ch, col_pad);
            thread_local std::vector<double> p_re, p_im, o_re, o_im;
            size_t psz = static_cast<size_t>(std::max(op_in_ch, op_out_ch)) * col_pad;
            if (p_re.size() < psz) { p_re.resize(psz); p_im.resize(psz); o_re.resize(psz); o_im.resize(psz); }

            for (int k = 0; k < tk.count; ++k) {
                int src_atom = transpose ? sh.target_atoms[tk.begin + k] : sh.source_atoms[tk.begin + k];
                int off_s = plan.atom_offset[src_atom];
                int col0 = k * q;
                if (X_is_planar) {
                    for (int L = 0; L < op_in_ch; ++L) {
                        const double* xr = X_view.in_planar.row_re(off_s + L);
                        const double* xi = X_view.in_planar.row_im(off_s + L);
                        std::copy_n(xr, q, p_re.data() + static_cast<size_t>(L) * col_pad + col0);
                        std::copy_n(xi, q, p_im.data() + static_cast<size_t>(L) * col_pad + col0);
                    }
                } else {
                    const c64* X_src = X_view.in_interleaved + static_cast<size_t>(off_s) * q;
                    for (int L = 0; L < op_in_ch; ++L) {
                        const c64* srow = X_src + static_cast<size_t>(L) * q;
                        double* dr = p_re.data() + static_cast<size_t>(L) * col_pad + col0;
                        double* di = p_im.data() + static_cast<size_t>(L) * col_pad + col0;
                        for (int c = 0; c < q; ++c) { dr[c] = srow[c].real(); di[c] = srow[c].imag(); }
                    }
                }
            }
            for (int L = 0; L < op_in_ch; ++L) {
                double* dr = p_re.data() + static_cast<size_t>(L) * col_pad;
                double* di = p_im.data() + static_cast<size_t>(L) * col_pad;
                for (int c = n_cols; c < col_pad; ++c) { dr[c] = 0.0; di[c] = 0.0; }
            }

            if (use_gblock) {
                if (flip_neg) {
                    // Exact Theorem 11 antipodal action: G(-R) = P_tilde * G(+R)^T * P_tilde
                    thread_local std::vector<double> pt_re, pt_im, ot_re, ot_im;
                    pt_re.resize(psz); pt_im.resize(psz); ot_re.resize(psz); ot_im.resize(psz);
                    for (int l = 0; l <= l_eff; ++l) {
                        int base = l * l;
                        for (int m = -l; m <= l; ++m) {
                            int Ld = base + (m + l);
                            int Ls = base + (-m + l);
                            double sgn = (std::abs(m) & 1) ? -1.0 : 1.0;
                            if (Ls < op_in_ch && Ld < op_in_ch) {
                                const double* sr = p_re.data() + static_cast<size_t>(Ls) * col_pad;
                                const double* si = p_im.data() + static_cast<size_t>(Ls) * col_pad;
                                double* dr = pt_re.data() + static_cast<size_t>(Ld) * col_pad;
                                double* di = pt_im.data() + static_cast<size_t>(Ld) * col_pad;
                                for (int c = 0; c < n_cols; ++c) { dr[c] = sgn * sr[c]; di[c] = sgn * si[c]; }
                            }
                        }
                    }
                    shell_planar_gblock_gemm<double, c64>(
                        isa, op_out_ch, op_in_ch, n_cols, col_pad,
                        g_owner->G_block_f64.data(), n_channels(g_owner->max_lb),
                        !transpose, conjugate,
                        pt_re.data(), pt_im.data(), ot_re.data(), ot_im.data());
                    for (int l = 0; l <= l_eff; ++l) {
                        int base = l * l;
                        for (int m = -l; m <= l; ++m) {
                            int Ld = base + (m + l);
                            int Ls = base + (-m + l);
                            double sgn = (std::abs(m) & 1) ? -1.0 : 1.0;
                            if (Ls < op_out_ch && Ld < op_out_ch) {
                                const double* sr = ot_re.data() + static_cast<size_t>(Ls) * col_pad;
                                const double* si = ot_im.data() + static_cast<size_t>(Ls) * col_pad;
                                double* dr = o_re.data() + static_cast<size_t>(Ld) * col_pad;
                                double* di = o_im.data() + static_cast<size_t>(Ld) * col_pad;
                                for (int c = 0; c < n_cols; ++c) { dr[c] = sgn * sr[c]; di[c] = sgn * si[c]; }
                            }
                        }
                    }
                } else {
                    shell_planar_gblock_gemm<double, c64>(
                        isa, op_out_ch, op_in_ch, n_cols, col_pad,
                        g_owner->G_block_f64.data(), n_ch_b, transpose, conjugate,
                        p_re.data(), p_im.data(), o_re.data(), o_im.data());
                }
            } else {
                std::fill_n(o_re.data(), static_cast<size_t>(l_cut_ch) * col_pad, 0.0);
                std::fill_n(o_im.data(), static_cast<size_t>(l_cut_ch) * col_pad, 0.0);
                dispatch_edge_rtr_f64(
                    isa, l_max, l_eff, n_cols, col_pad, col_pad, col_pad,
                    static_cast<double>(sh.taper_weight), transpose, conjugate,
                    d_tab_base + static_cast<size_t>(sh.theta_id) * d_stride,
                    gax_base + static_cast<size_t>(sh.r_id) * gax_stride,
                    sh.phi, p_re.data(), p_im.data(), o_re.data(), o_im.data(), sc);
            }

            int add_ch = std::min(out_ch, op_out_ch);
            for (int k = 0; k < tk.count; ++k) {
                int tgt_atom = transpose ? sh.source_atoms[tk.begin + k] : sh.target_atoms[tk.begin + k];
                int off_t = plan.atom_offset[tgt_atom];
                int col0 = k * q;
                if (need_locks) { while (atom_locks[tgt_atom].exchange(1, std::memory_order_acquire) != 0) {} }
                if (Y_is_planar) {
                    for (int L = 0; L < add_ch; ++L) {
                        const double* sr = o_re.data() + static_cast<size_t>(L) * col_pad + col0;
                        const double* si = o_im.data() + static_cast<size_t>(L) * col_pad + col0;
                        double* yr = Y_view.out_planar.row_re(off_t + L);
                        double* yi = Y_view.out_planar.row_im(off_t + L);
                        for (int c = 0; c < q; ++c) { yr[c] += sr[c]; yi[c] += si[c]; }
                    }
                } else {
                    c64* Y_tgt = Y_view.out_interleaved + static_cast<size_t>(off_t) * q;
                    for (int L = 0; L < add_ch; ++L) {
                        const double* sr = o_re.data() + static_cast<size_t>(L) * col_pad + col0;
                        const double* si = o_im.data() + static_cast<size_t>(L) * col_pad + col0;
                        c64* dst = Y_tgt + static_cast<size_t>(L) * q;
                        for (int c = 0; c < q; ++c) dst[c] += c64(sr[c], si[c]);
                    }
                }
                if (need_locks) atom_locks[tgt_atom].store(0, std::memory_order_release);
            }
        } else {
            const BondShell* g_owner = &sh;
            bool flip_neg = false;
            if (sh.is_neg_partner && sh.pair_shell_idx >= 0 &&
                !plan.bond_shells[sh.pair_shell_idx].G_block_f32.empty()) {
                g_owner = &plan.bond_shells[sh.pair_shell_idx];
                flip_neg = true;
            }
            const bool use_gblock = !g_owner->G_block_f32.empty() && (l_eff <= 4 || q >= 24);
            int op_in_ch = use_gblock ? std::min(in_ch, l_cut_ch) : l_cut_ch;
            int op_out_ch = use_gblock ? std::min(out_ch, l_cut_ch) : l_cut_ch;
            thread_local RtrScratch32 sc;
            sc.ensure(l_max, l_cut_ch, col_pad);
            thread_local std::vector<float> p_re, p_im, o_re, o_im;
            size_t psz = static_cast<size_t>(std::max(op_in_ch, op_out_ch)) * col_pad;
            if (p_re.size() < psz) { p_re.resize(psz); p_im.resize(psz); o_re.resize(psz); o_im.resize(psz); }

            for (int k = 0; k < tk.count; ++k) {
                int src_atom = transpose ? sh.target_atoms[tk.begin + k] : sh.source_atoms[tk.begin + k];
                int off_s = plan.atom_offset[src_atom];
                int col0 = k * q;
                if (X_is_planar) {
                    for (int L = 0; L < op_in_ch; ++L) {
                        const float* xr = X_view.in_planar.row_re(off_s + L);
                        const float* xi = X_view.in_planar.row_im(off_s + L);
                        std::copy_n(xr, q, p_re.data() + static_cast<size_t>(L) * col_pad + col0);
                        std::copy_n(xi, q, p_im.data() + static_cast<size_t>(L) * col_pad + col0);
                    }
                } else {
                    const c32* X_src = X_view.in_interleaved + static_cast<size_t>(off_s) * q;
                    for (int L = 0; L < op_in_ch; ++L) {
                        const c32* srow = X_src + static_cast<size_t>(L) * q;
                        float* dr = p_re.data() + static_cast<size_t>(L) * col_pad + col0;
                        float* di = p_im.data() + static_cast<size_t>(L) * col_pad + col0;
                        for (int c = 0; c < q; ++c) { dr[c] = srow[c].real(); di[c] = srow[c].imag(); }
                    }
                }
            }
            for (int L = 0; L < op_in_ch; ++L) {
                float* dr = p_re.data() + static_cast<size_t>(L) * col_pad;
                float* di = p_im.data() + static_cast<size_t>(L) * col_pad;
                for (int c = n_cols; c < col_pad; ++c) { dr[c] = 0.0f; di[c] = 0.0f; }
            }

            if (use_gblock) {
                if (flip_neg) {
                    thread_local std::vector<float> pt_re, pt_im, ot_re, ot_im;
                    pt_re.resize(psz); pt_im.resize(psz); ot_re.resize(psz); ot_im.resize(psz);
                    for (int l = 0; l <= l_eff; ++l) {
                        int base = l * l;
                        for (int m = -l; m <= l; ++m) {
                            int Ld = base + (m + l);
                            int Ls = base + (-m + l);
                            float sgn = (std::abs(m) & 1) ? -1.0f : 1.0f;
                            if (Ls < op_in_ch && Ld < op_in_ch) {
                                const float* sr = p_re.data() + static_cast<size_t>(Ls) * col_pad;
                                const float* si = p_im.data() + static_cast<size_t>(Ls) * col_pad;
                                float* dr = pt_re.data() + static_cast<size_t>(Ld) * col_pad;
                                float* di = pt_im.data() + static_cast<size_t>(Ld) * col_pad;
                                for (int c = 0; c < n_cols; ++c) { dr[c] = sgn * sr[c]; di[c] = sgn * si[c]; }
                            }
                        }
                    }
                    shell_planar_gblock_gemm<float, c32>(
                        isa, op_out_ch, op_in_ch, n_cols, col_pad,
                        g_owner->G_block_f32.data(), n_channels(g_owner->max_lb),
                        !transpose, conjugate,
                        pt_re.data(), pt_im.data(), ot_re.data(), ot_im.data());
                    for (int l = 0; l <= l_eff; ++l) {
                        int base = l * l;
                        for (int m = -l; m <= l; ++m) {
                            int Ld = base + (m + l);
                            int Ls = base + (-m + l);
                            float sgn = (std::abs(m) & 1) ? -1.0f : 1.0f;
                            if (Ls < op_out_ch && Ld < op_out_ch) {
                                const float* sr = ot_re.data() + static_cast<size_t>(Ls) * col_pad;
                                const float* si = ot_im.data() + static_cast<size_t>(Ls) * col_pad;
                                float* dr = o_re.data() + static_cast<size_t>(Ld) * col_pad;
                                float* di = o_im.data() + static_cast<size_t>(Ld) * col_pad;
                                for (int c = 0; c < n_cols; ++c) { dr[c] = sgn * sr[c]; di[c] = sgn * si[c]; }
                            }
                        }
                    }
                } else {
                    shell_planar_gblock_gemm<float, c32>(
                        isa, op_out_ch, op_in_ch, n_cols, col_pad,
                        g_owner->G_block_f32.data(), n_ch_b, transpose, conjugate,
                        p_re.data(), p_im.data(), o_re.data(), o_im.data());
                }
            } else {
                std::fill_n(o_re.data(), static_cast<size_t>(l_cut_ch) * col_pad, 0.0f);
                std::fill_n(o_im.data(), static_cast<size_t>(l_cut_ch) * col_pad, 0.0f);
                dispatch_edge_rtr_f32(
                    isa, l_max, l_eff, n_cols, col_pad, col_pad, col_pad,
                    sh.taper_weight, transpose, conjugate,
                    d_tab_base + static_cast<size_t>(sh.theta_id) * d_stride,
                    gax_base + static_cast<size_t>(sh.r_id) * gax_stride,
                    static_cast<float>(sh.phi), p_re.data(), p_im.data(), o_re.data(), o_im.data(), sc);
            }

            int add_ch = std::min(out_ch, op_out_ch);
            for (int k = 0; k < tk.count; ++k) {
                int tgt_atom = transpose ? sh.source_atoms[tk.begin + k] : sh.target_atoms[tk.begin + k];
                int off_t = plan.atom_offset[tgt_atom];
                int col0 = k * q;
                if (need_locks) { while (atom_locks[tgt_atom].exchange(1, std::memory_order_acquire) != 0) {} }
                if (Y_is_planar) {
                    for (int L = 0; L < add_ch; ++L) {
                        const float* sr = o_re.data() + static_cast<size_t>(L) * col_pad + col0;
                        const float* si = o_im.data() + static_cast<size_t>(L) * col_pad + col0;
                        float* yr = Y_view.out_planar.row_re(off_t + L);
                        float* yi = Y_view.out_planar.row_im(off_t + L);
                        for (int c = 0; c < q; ++c) { yr[c] += sr[c]; yi[c] += si[c]; }
                    }
                } else {
                    c32* Y_tgt = Y_view.out_interleaved + static_cast<size_t>(off_t) * q;
                    for (int L = 0; L < add_ch; ++L) {
                        const float* sr = o_re.data() + static_cast<size_t>(L) * col_pad + col0;
                        const float* si = o_im.data() + static_cast<size_t>(L) * col_pad + col0;
                        c32* dst = Y_tgt + static_cast<size_t>(L) * q;
                        for (int c = 0; c < q; ++c) dst[c] += c32(sr[c], si[c]);
                    }
                }
                if (need_locks) atom_locks[tgt_atom].store(0, std::memory_order_release);
            }
        }
    }, 1);
}

} // namespace

// ============================================================================
// Public RTR & Shell-GEMM APIs
// ============================================================================

std::shared_ptr<RTRPlan> build_rtr_plan(const ClusterSpec& cluster,
                                        c64 k_tilde,
                                        const PropagatorConfig& cfg,
                                        const TMatrixTable* tmat,
                                        int energy_idx,
                                        StageTimings* timings) {
    auto t0 = std::chrono::steady_clock::now();
    auto plan = std::make_shared<RTRPlan>();

    int n_atoms = cluster.n_atoms();
    plan->n_atoms = n_atoms;
    plan->k_tilde = k_tilde;
    plan->atom_lmax.resize(n_atoms);
    plan->atom_offset.assign(n_atoms + 1, 0);

    int max_lmax = cluster.l_max;
    int ref_uniform_l = cluster.l_max;
    if (tmat != nullptr && tmat->l_max > ref_uniform_l) ref_uniform_l = tmat->l_max;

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
    plan->max_n_ch = n_channels(max_lmax);
    plan->n_dim = plan->atom_offset.back();
    int uniform_n_dim = n_atoms * n_channels(ref_uniform_l);
    plan->dof_compression_ratio = (plan->n_dim > 0)
                                      ? std::max(1.0, static_cast<double>(uniform_n_dim) / static_cast<double>(plan->n_dim))
                                      : 1.0;

    if (!std::isfinite(cfg.lattice_spacing_A) || cfg.lattice_spacing_A < 0.0) {
        throw std::invalid_argument("build_rtr_plan: lattice_spacing_A must be finite and >= 0");
    }
    if (cfg.lattice_spacing_A > 0.0 && cfg.lattice_spacing_A < 1e-12) {
        throw std::invalid_argument("build_rtr_plan: lattice_spacing_A must be >= 1e-12 A when positive");
    }

    if (n_atoms <= 1) {
        plan->row_ptr.assign(n_atoms + 1, 0);
        plan->rev_col_ptr.assign(n_atoms + 1, 0);
        plan->nn_row_ptr.assign(n_atoms + 1, 0);
        if (timings) timings->propagator_build_ms += elapsed_ms(t0);
        return plan;
    }

    // Opt-in integer-lattice offset deduplication (verifies all atoms lie within shell_gemm_tol_A)
    bool use_exact_lat_disp = false;
    if (cfg.lattice_spacing_A > 0.0) {
        const double a_lat = cfg.lattice_spacing_A;
        const double lat_tol = std::max(cfg.shell_gemm_tol_A, 1e-12);
        std::vector<long long> lat_ijk(static_cast<size_t>(n_atoms) * 3, 0);
        double max_dev = 0.0;
        auto try_quantize = [&](double ox, double oy, double oz) -> bool {
            max_dev = 0.0;
            for (int a = 0; a < n_atoms; ++a) {
                double rx = cluster.atoms[a].x - ox;
                double ry = cluster.atoms[a].y - oy;
                double rz = cluster.atoms[a].z - oz;
                if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz) ||
                    std::max({std::abs(rx), std::abs(ry), std::abs(rz)}) / a_lat > 1e15) {
                    return false;
                }
                long long ix = std::llround(rx / a_lat);
                long long iy = std::llround(ry / a_lat);
                long long iz = std::llround(rz / a_lat);
                double dx_err = std::abs(rx - static_cast<double>(ix) * a_lat);
                double dy_err = std::abs(ry - static_cast<double>(iy) * a_lat);
                double dz_err = std::abs(rz - static_cast<double>(iz) * a_lat);
                double dev = std::max({dx_err, dy_err, dz_err});
                if (dev > lat_tol) return false;
                if (dev > max_dev) max_dev = dev;
                lat_ijk[static_cast<size_t>(a) * 3 + 0] = ix;
                lat_ijk[static_cast<size_t>(a) * 3 + 1] = iy;
                lat_ijk[static_cast<size_t>(a) * 3 + 2] = iz;
            }
            return true;
        };
        if (try_quantize(0.0, 0.0, 0.0) ||
            try_quantize(cluster.atoms[0].x, cluster.atoms[0].y, cluster.atoms[0].z)) {
            plan->lattice_spacing_A = a_lat;
            plan->lattice_coords = std::move(lat_ijk);
            use_exact_lat_disp = (max_dev <= 1e-10);
        }
    }

    if (max_lmax > 63) {
        throw std::invalid_argument("build_rtr_plan: max_lmax > 63 exceeds Wigner-d tower capacity");
    }

    struct RawEdge {
        int col = 0;
        double r = 0.0;
        double ct = 0.0;
        double phi = 0.0;
        float w = 1.0f;
        bool is_nn = false;
    };

    // Bounded-extent 3D spatial hash cell grid for O(N) nearest-neighbor and cutoff queries.
    struct SpatialCellGrid {
        double xmin = 0.0, ymin = 0.0, zmin = 0.0;
        double inv_h = 1.0;
        uint32_t mask = 0;
        std::vector<uint64_t> cell_keys;
        std::vector<int> cell_heads;
        std::vector<int> atom_next;
        int max_pop = 0;

        static uint64_t pack_key(int ix, int iy, int iz) noexcept {
            return (static_cast<uint64_t>(ix) << 42) |
                   (static_cast<uint64_t>(iy) << 21) |
                   static_cast<uint64_t>(iz);
        }

        static uint32_t hash_key(uint64_t k) noexcept {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33;
            k *= 0xc4ceb9fe1a85ec53ULL;
            k ^= k >> 33;
            return static_cast<uint32_t>(k);
        }

        bool build(const ClusterSpec& cl, double bx_min, double by_min, double bz_min,
                   double max_span, double h) {
            if (h <= 0.0 || max_span / h > 500000.0) return false;
            int n = cl.n_atoms();
            xmin = bx_min; ymin = by_min; zmin = bz_min;
            inv_h = 1.0 / h;
            uint32_t cap = 64;
            while (cap < static_cast<uint32_t>(n) * 4U) cap <<= 1;
            mask = cap - 1U;
            cell_keys.assign(cap, UINT64_MAX);
            cell_heads.assign(cap, -1);
            atom_next.assign(n, -1);
            std::vector<int> cell_pops(cap, 0);
            max_pop = 0;

            for (int a = 0; a < n; ++a) {
                int ix = static_cast<int>(std::floor((cl.atoms[a].x - xmin) * inv_h)) + 16;
                int iy = static_cast<int>(std::floor((cl.atoms[a].y - ymin) * inv_h)) + 16;
                int iz = static_cast<int>(std::floor((cl.atoms[a].z - zmin) * inv_h)) + 16;
                if (ix < 0 || ix >= (1 << 20) || iy < 0 || iy >= (1 << 20) || iz < 0 || iz >= (1 << 20)) {
                    return false;
                }
                uint64_t key = pack_key(ix, iy, iz);
                uint32_t slot = hash_key(key) & mask;
                while (cell_keys[slot] != UINT64_MAX && cell_keys[slot] != key) {
                    slot = (slot + 1U) & mask;
                }
                cell_keys[slot] = key;
                atom_next[a] = cell_heads[slot];
                cell_heads[slot] = a;
                max_pop = std::max(max_pop, ++cell_pops[slot]);
            }
            return true;
        }

        int find_head(int ix, int iy, int iz) const noexcept {
            if (ix < 0 || iy < 0 || iz < 0) return -1;
            uint64_t key = pack_key(ix, iy, iz);
            uint32_t slot = hash_key(key) & mask;
            while (cell_keys[slot] != UINT64_MAX) {
                if (cell_keys[slot] == key) return cell_heads[slot];
                slot = (slot + 1U) & mask;
            }
            return -1;
        }

        void cell_coords(const AtomSite& at, int& ix, int& iy, int& iz) const noexcept {
            ix = static_cast<int>(std::floor((at.x - xmin) * inv_h)) + 16;
            iy = static_cast<int>(std::floor((at.y - ymin) * inv_h)) + 16;
            iz = static_cast<int>(std::floor((at.z - zmin) * inv_h)) + 16;
        }
    };

    double xmin = 1e300, ymin = 1e300, zmin = 1e300;
    double xmax = -1e300, ymax = -1e300, zmax = -1e300;
    for (int a = 0; a < n_atoms; ++a) {
        xmin = std::min(xmin, cluster.atoms[a].x); xmax = std::max(xmax, cluster.atoms[a].x);
        ymin = std::min(ymin, cluster.atoms[a].y); ymax = std::max(ymax, cluster.atoms[a].y);
        zmin = std::min(zmin, cluster.atoms[a].z); zmax = std::max(zmax, cluster.atoms[a].z);
    }
    double max_span = std::max({xmax - xmin, ymax - ymin, zmax - zmin});

    double r_nn = 1e300;
    if (n_atoms >= 128) {
        int axis = ((xmax - xmin) >= (ymax - ymin) && (xmax - xmin) >= (zmax - zmin))
                       ? 0
                       : (((ymax - ymin) >= (zmax - zmin)) ? 1 : 2);
        auto coord = [&](int a) noexcept {
            return (axis == 0) ? cluster.atoms[a].x : ((axis == 1) ? cluster.atoms[a].y : cluster.atoms[a].z);
        };
        std::vector<int> order(n_atoms);
        for (int a = 0; a < n_atoms; ++a) order[a] = a;
        std::sort(order.begin(), order.end(), [&](int u, int v) { return coord(u) < coord(v); });

        double r_est2 = 1e300;
        for (int i = 0; i < n_atoms; ++i) {
            int a = order[i];
            double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
            int lim = std::min(n_atoms, i + 33);
            for (int j = i + 1; j < lim; ++j) {
                int b = order[j];
                double dx = xa - cluster.atoms[b].x;
                double dy = ya - cluster.atoms[b].y;
                double dz = za - cluster.atoms[b].z;
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < r_est2) r_est2 = r2;
            }
        }
        double h_nn = std::max(std::sqrt(r_est2) * (1.0 + 1e-6), 1e-6);
        SpatialCellGrid nn_grid;
        bool ok_grid = nn_grid.build(cluster, xmin, ymin, zmin, max_span, h_nn);
        if (ok_grid && nn_grid.max_pop > 128) {
            // Refine cell width if many atoms clustered inside a single coarse estimate cell
            double dense_r2 = r_est2;
            for (size_t s = 0; s < nn_grid.cell_heads.size(); ++s) {
                if (nn_grid.cell_heads[s] < 0) continue;
                int cnt = 0;
                for (int b = nn_grid.cell_heads[s]; b >= 0; b = nn_grid.atom_next[b]) ++cnt;
                if (cnt > 128) {
                    int b0 = nn_grid.cell_heads[s];
                    for (int b = nn_grid.atom_next[b0]; b >= 0; b = nn_grid.atom_next[b]) {
                        double dx = cluster.atoms[b0].x - cluster.atoms[b].x;
                        double dy = cluster.atoms[b0].y - cluster.atoms[b].y;
                        double dz = cluster.atoms[b0].z - cluster.atoms[b].z;
                        double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < dense_r2) dense_r2 = r2;
                    }
                }
            }
            if (dense_r2 < r_est2) {
                h_nn = std::max(std::sqrt(dense_r2) * (1.0 + 1e-6), 1e-6);
                ok_grid = nn_grid.build(cluster, xmin, ymin, zmin, max_span, h_nn);
            }
        }
        if (ok_grid) {
            std::vector<double> atom_min_r2(n_atoms, 1e300);
            parallel_for(0, n_atoms, [&](int a) {
                double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
                int ix, iy, iz;
                nn_grid.cell_coords(cluster.atoms[a], ix, iy, iz);
                double best = 1e300;
                for (int ox = -1; ox <= 1; ++ox) {
                    for (int oy = -1; oy <= 1; ++oy) {
                        for (int oz = -1; oz <= 1; ++oz) {
                            for (int b = nn_grid.find_head(ix + ox, iy + oy, iz + oz); b >= 0; b = nn_grid.atom_next[b]) {
                                if (b <= a) continue;
                                double dx = xa - cluster.atoms[b].x;
                                double dy = ya - cluster.atoms[b].y;
                                double dz = za - cluster.atoms[b].z;
                                double r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 < best) best = r2;
                            }
                        }
                    }
                }
                atom_min_r2[a] = best;
            }, 8);
            for (double v : atom_min_r2) {
                if (v < r_nn) r_nn = v;
            }
        } else {
            for (int a = 0; a < n_atoms; ++a) {
                double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
                for (int b = a + 1; b < n_atoms; ++b) {
                    double dx = xa - cluster.atoms[b].x;
                    double dy = ya - cluster.atoms[b].y;
                    double dz = za - cluster.atoms[b].z;
                    double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 < r_nn) r_nn = r2;
                }
            }
        }
    } else {
        for (int a = 0; a < n_atoms; ++a) {
            double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
            for (int b = a + 1; b < n_atoms; ++b) {
                double dx = xa - cluster.atoms[b].x;
                double dy = ya - cluster.atoms[b].y;
                double dz = za - cluster.atoms[b].z;
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < r_nn) r_nn = r2;
            }
        }
    }
    r_nn = std::sqrt(r_nn);
    if (r_nn < 1e-12) {
        throw std::invalid_argument("build_rtr_plan: overlapping atoms detected (r_nn < 1e-12 A)");
    }
    plan->r_nn_A = r_nn;
    double r_nn_thresh = cfg.near_neighbor_cutoff_factor * r_nn + 1e-12;

    std::vector<std::vector<RawEdge>> rows(n_atoms);
    double k_i = k_tilde.imag();

    const bool has_taper_cut = (cfg.use_c2_taper && cfg.taper_rc_A > 0.0);
    const bool has_imfp_cut = (cfg.enable_k5_prune && k_i > 0.0);
    double r_cut = 1e300;
    if (has_taper_cut) r_cut = std::min(r_cut, cfg.taper_rc_A);
    if (has_imfp_cut) {
        double r_imfp = (cfg.prune_tau >= 1.0)
                            ? 0.0
                            : ((cfg.prune_tau > 0.0) ? (-std::log(cfg.prune_tau) / k_i) : 1e300);
        r_cut = std::min(r_cut, r_imfp);
    }

    SpatialCellGrid cut_grid;
    double r_cut_search = (r_cut < 1e290) ? (std::max(r_cut, 0.0) * (1.0 + 1e-9) + 1e-9) : 0.0;
    double r_cut_search2 = r_cut_search * r_cut_search;
    bool use_cut_grid = (n_atoms >= 64) && (r_cut < 1e290) && (r_cut > 0.0) &&
                        cut_grid.build(cluster, xmin, ymin, zmin, max_span, r_cut_search);

    const double T_cdw = (cfg.cdw_temperature_K >= 0.0) ? cfg.cdw_temperature_K : cluster.temperature_K;
    const double kr_cdw = k_tilde.real();

    auto push_filtered_edge = [&](std::vector<RawEdge>& row, int a, int b,
                                  double dx, double dy, double dz, double r) {
        if (cfg.enable_k5_prune && k_i > 0.0) {
            if (std::exp(-r * k_i) < cfg.prune_tau) return;
        }
        float w = 1.0f;
        if (cfg.use_c2_taper && cfg.taper_rc_A > 0.0) {
            if (r >= cfg.taper_rc_A) return;
            double s = std::clamp((cfg.taper_rc_A - r) / std::max(cfg.taper_width_A, 1e-12), 0.0, 1.0);
            double sw = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
            w = static_cast<float>(sw);
            if (w == 0.0f) return;
        }
        if (cfg.enable_cdw_edges && cfg.cdw_damping_scale > 0.0) {
            double w_cdw = compute_pair_cdw_weight(
                cluster, a, b, r, kr_cdw, T_cdw, cfg.cdw_damping_scale, cfg.cdw_include_zpm);
            w = static_cast<float>(static_cast<double>(w) * w_cdw);
            if (w == 0.0f) return;
        }
        double ct = std::clamp(dz / r, -1.0, 1.0);
        double phi = std::atan2(dy, dx);
        row.push_back({b, r, ct, phi, w, r <= r_nn_thresh});
    };

    if (r_cut <= 0.0) {
        // Finite cutoff <= 0 leaves all neighbor rows empty cleanly
    } else if (use_cut_grid) {
        parallel_for(0, n_atoms, [&](int a) {
            double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
            int ix, iy, iz;
            cut_grid.cell_coords(cluster.atoms[a], ix, iy, iz);
            auto& row = rows[a];
            for (int ox = -1; ox <= 1; ++ox) {
                for (int oy = -1; oy <= 1; ++oy) {
                    for (int oz = -1; oz <= 1; ++oz) {
                        for (int b = cut_grid.find_head(ix + ox, iy + oy, iz + oz); b >= 0; b = cut_grid.atom_next[b]) {
                            if (a == b) continue;
                            double dx = xa - cluster.atoms[b].x;
                            double dy = ya - cluster.atoms[b].y;
                            double dz = za - cluster.atoms[b].z;
                            if (use_exact_lat_disp) {
                                dx = static_cast<double>(
                                         plan->lattice_coords[static_cast<size_t>(a) * 3 + 0] -
                                         plan->lattice_coords[static_cast<size_t>(b) * 3 + 0]) *
                                     plan->lattice_spacing_A;
                                dy = static_cast<double>(
                                         plan->lattice_coords[static_cast<size_t>(a) * 3 + 1] -
                                         plan->lattice_coords[static_cast<size_t>(b) * 3 + 1]) *
                                     plan->lattice_spacing_A;
                                dz = static_cast<double>(
                                         plan->lattice_coords[static_cast<size_t>(a) * 3 + 2] -
                                         plan->lattice_coords[static_cast<size_t>(b) * 3 + 2]) *
                                     plan->lattice_spacing_A;
                            }
                            double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 > r_cut_search2) continue;
                            push_filtered_edge(row, a, b, dx, dy, dz, std::sqrt(r2));
                        }
                    }
                }
            }
            std::sort(row.begin(), row.end(), [](const RawEdge& u, const RawEdge& v) { return u.col < v.col; });
        }, 2);
    } else {
        parallel_for(0, n_atoms, [&](int a) {
            double xa = cluster.atoms[a].x, ya = cluster.atoms[a].y, za = cluster.atoms[a].z;
            auto& row = rows[a];
            if (r_cut >= 1e290) row.reserve(n_atoms - 1);
            for (int b = 0; b < n_atoms; ++b) {
                if (a == b) continue;
                double dx = xa - cluster.atoms[b].x;
                double dy = ya - cluster.atoms[b].y;
                double dz = za - cluster.atoms[b].z;
                if (use_exact_lat_disp) {
                    dx = static_cast<double>(
                             plan->lattice_coords[static_cast<size_t>(a) * 3 + 0] -
                             plan->lattice_coords[static_cast<size_t>(b) * 3 + 0]) *
                         plan->lattice_spacing_A;
                    dy = static_cast<double>(
                             plan->lattice_coords[static_cast<size_t>(a) * 3 + 1] -
                             plan->lattice_coords[static_cast<size_t>(b) * 3 + 1]) *
                         plan->lattice_spacing_A;
                    dz = static_cast<double>(
                             plan->lattice_coords[static_cast<size_t>(a) * 3 + 2] -
                             plan->lattice_coords[static_cast<size_t>(b) * 3 + 2]) *
                         plan->lattice_spacing_A;
                }
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r_cut < 1e290 && r2 > r_cut_search2) continue;
                push_filtered_edge(row, a, b, dx, dy, dz, std::sqrt(r2));
            }
        }, 2);
    }

    plan->row_ptr.assign(n_atoms + 1, 0);
    plan->nn_row_ptr.assign(n_atoms + 1, 0);
    for (int a = 0; a < n_atoms; ++a) {
        plan->row_ptr[a + 1] = plan->row_ptr[a] + static_cast<int>(rows[a].size());
        int nn_cnt = 0;
        for (const auto& re : rows[a]) {
            if (re.is_nn) ++nn_cnt;
        }
        plan->nn_row_ptr[a + 1] = plan->nn_row_ptr[a] + nn_cnt;
    }

    int n_edges = plan->row_ptr.back();
    int n_nn_edges = plan->nn_row_ptr.back();
    plan->n_edges = n_edges;
    plan->n_nn_edges = n_nn_edges;
    long long total_pairs = static_cast<long long>(n_atoms) * (n_atoms - 1);
    plan->prune_ratio = (total_pairs > 0) ? (1.0 - static_cast<double>(n_edges) / static_cast<double>(total_pairs)) : 0.0;

    plan->col_idx.resize(n_edges);
    plan->phi_f64.resize(n_edges);
    plan->phi_f32.resize(n_edges);
    plan->taper_weights.resize(n_edges);
    plan->nn_edge_idx.resize(n_nn_edges);

    std::vector<double> edge_r(n_edges);
    std::vector<double> edge_ct(n_edges);
    parallel_for(0, n_atoms, [&](int a) {
        int e = plan->row_ptr[a];
        int nnp = plan->nn_row_ptr[a];
        for (const auto& re : rows[a]) {
            plan->col_idx[e] = re.col;
            edge_r[e] = re.r;
            edge_ct[e] = re.ct;
            plan->phi_f64[e] = re.phi;
            plan->phi_f32[e] = static_cast<float>(re.phi);
            plan->taper_weights[e] = re.w;
            if (re.is_nn) plan->nn_edge_idx[nnp++] = e;
            ++e;
        }
    }, 8);

    if (cfg.enable_su2_taylor_cluster && cfg.su2_taylor_tol > 0.0) {
        double taylor_tol = std::max(cfg.dedup_tol, cfg.su2_taylor_tol);
        cluster_values_centroid(edge_r, taylor_tol, plan->r_idx, plan->unique_r);
        cluster_values_centroid(edge_ct, taylor_tol, plan->theta_idx, plan->unique_cos_theta);
    } else {
        deduplicate_values(edge_r, cfg.enable_k3_dedup, cfg.dedup_tol, plan->r_idx, plan->unique_r);
        deduplicate_values(edge_ct, cfg.enable_k3_dedup, cfg.dedup_tol, plan->theta_idx, plan->unique_cos_theta);
    }
    plan->n_unique_r = static_cast<int>(plan->unique_r.size());
    plan->n_unique_theta = static_cast<int>(plan->unique_cos_theta.size());

    int d_stride = math::wigner_d_total_size(max_lmax);
    plan->d_tables_f64.resize(static_cast<size_t>(plan->n_unique_theta) * d_stride);
    plan->d_tables_f32.resize(static_cast<size_t>(plan->n_unique_theta) * d_stride);

    // Deduplicate |cos(theta)| via exact Wigner-d parity:
    //   d^l_{m', m}(pi - theta) = (-1)^{l + m'} d^l_{m', -m}(theta)
    // Halves double-precision Wigner-d evaluations on symmetric slabs/crystals.
    std::vector<double> abs_ct(plan->n_unique_theta);
    for (int it = 0; it < plan->n_unique_theta; ++it) {
        abs_ct[it] = std::abs(std::clamp(plan->unique_cos_theta[it], -1.0, 1.0));
    }
    std::vector<int> abs_th_idx;
    std::vector<double> unique_abs_ct;
    deduplicate_values(abs_ct, cfg.enable_k3_dedup, cfg.dedup_tol, abs_th_idx, unique_abs_ct);
    plan->n_unique_abs_theta = static_cast<int>(unique_abs_ct.size());

    std::vector<double> abs_d_f64(static_cast<size_t>(plan->n_unique_abs_theta) * d_stride);
    parallel_for(0, plan->n_unique_abs_theta, [&](int ia) {
        double beta = std::acos(std::clamp(unique_abs_ct[ia], 0.0, 1.0));
        math::wigner_d_all(max_lmax, beta, abs_d_f64.data() + static_cast<size_t>(ia) * d_stride);
    }, 2);

    parallel_for(0, plan->n_unique_theta, [&](int it) {
        double ct = std::clamp(plan->unique_cos_theta[it], -1.0, 1.0);
        const double* src64 = abs_d_f64.data() + static_cast<size_t>(abs_th_idx[it]) * d_stride;
        double* d64 = plan->d_tables_f64.data() + static_cast<size_t>(it) * d_stride;
        float* d32 = plan->d_tables_f32.data() + static_cast<size_t>(it) * d_stride;
        if (ct >= 0.0) {
            std::copy_n(src64, d_stride, d64);
        } else {
            // Exact reflection parity: d^l_{mp, m}(pi - theta) = (-1)^{l + mp} d^l_{mp, -m}(theta)
            for (int l = 0; l <= max_lmax; ++l) {
                int dim = 2 * l + 1;
                int off = math::wigner_d_offset(l);
                for (int mp = -l; mp <= l; ++mp) {
                    double sgn = ((l + mp) & 1) ? -1.0 : 1.0;
                    const double* sr = src64 + off + (mp + l) * dim;
                    double* dr = d64 + off + (mp + l) * dim;
                    for (int m = -l; m <= l; ++m) {
                        dr[m + l] = sgn * sr[-m + l];
                    }
                }
            }
        }
        for (int k = 0; k < d_stride; ++k) d32[k] = static_cast<float>(d64[k]);
    }, 2);

    compute_all_gax_tables(max_lmax, k_tilde, plan->unique_r, plan->gax_tables_f64, plan->gax_tables_f32,
                           &plan->gax_f32_overflow);
    compute_born_edge_leff(cluster, *plan, tmat, energy_idx, cfg, plan->edge_l_eff);
    build_reverse_csr(n_atoms, plan->row_ptr, plan->col_idx,
                      plan->rev_col_ptr, plan->rev_target_a, plan->rev_edge_idx);

    build_bond_shells(cluster, *plan, cfg);

    if (timings) {
        timings->propagator_build_ms += elapsed_ms(t0);
    }
    return plan;
}

void update_rtr_energy(RTRPlan& plan,
                       const ClusterSpec& cluster,
                       c64 k_tilde,
                       const PropagatorConfig& cfg,
                       const TMatrixTable* tmat,
                       int energy_idx) {
    plan.gpu_ctx.reset();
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

    bool same_active_set = same_lmax && !cfg.enable_cdw_edges;
    if (same_active_set && cfg.enable_k5_prune) {
        double max_r = plan.unique_r.empty()
                           ? 0.0
                           : *std::max_element(plan.unique_r.begin(), plan.unique_r.end());
        bool unpruned_before = (plan.prune_ratio == 0.0);
        bool unpruned_now = (k_tilde.imag() <= 0.0) ||
                            (std::exp(-max_r * k_tilde.imag()) >= cfg.prune_tau);
        if (!(unpruned_before && unpruned_now)) same_active_set = false;
    }

    if (!same_active_set) {
        auto rebuilt = build_rtr_plan(cluster, k_tilde, cfg, tmat, energy_idx, nullptr);
        plan = std::move(*rebuilt);
        return;
    }

    plan.k_tilde = k_tilde;
    compute_all_gax_tables(plan.max_lmax, k_tilde, plan.unique_r, plan.gax_tables_f64, plan.gax_tables_f32,
                           &plan.gax_f32_overflow);
    compute_born_edge_leff(cluster, plan, tmat, energy_idx, cfg, plan.edge_l_eff);

    if (!plan.bond_shells.empty()) {
        if (cfg.enable_k5_ltrunc) {
            build_bond_shells(cluster, plan, cfg);
        } else {
            int d_stride = math::wigner_d_total_size(plan.max_lmax);
            int gax_stride = gax_size_per_r(plan.max_lmax);
            parallel_for(0, static_cast<int>(plan.bond_shells.size()), [&](int g) {
                BondShell& sh = plan.bond_shells[g];
                if (sh.is_neg_partner) return; // shares antipodal owner's G_block
                assemble_pure_g0_block(
                    plan.max_lmax, sh.l_eff, sh.max_la, sh.max_lb, sh.taper_weight,
                    plan.d_tables_f64.data() + static_cast<size_t>(sh.theta_id) * d_stride,
                    plan.gax_tables_f64.data() + static_cast<size_t>(sh.r_id) * gax_stride,
                    sh.phi, sh.G_block_f64, sh.G_block_f32);
            }, 1);
        }
    }
}



void apply_g0_cpu_f64(const RTRPlan& plan, const c64* X, c64* Y, int q,
                      bool transpose, bool conjugate) {
    if (q <= 0) throw std::invalid_argument("apply_g0_cpu_f64: q must be > 0");
    if (plan.n_dim == 0 || plan.n_atoms == 0) return;
    std::fill_n(Y, static_cast<size_t>(plan.n_dim) * q, c64(0.0, 0.0));
    if (plan.n_edges == 0) return;

    if (!plan.bond_shells.empty()) {
        PlanarMatrix<double> Xp(plan.n_dim, q);
        pack_interleaved_to_planar_f64(X, plan.n_dim, q, Xp.view());
        ConstPlanarView<double> Xvp = Xp.view();
        PlanarPackView64 Xv{Xvp, {}, nullptr, nullptr};
        PlanarPackView64 Yv{{}, {}, nullptr, Y};
        apply_shells_gemm_impl<c64>(plan, Xv, true, Yv, false, q, transpose, conjugate);
        if (!plan.leftover_edges.empty()) {
            run_rtr_edges_impl<double, c64>(plan, &Xvp, true, Y, false, q, transpose, conjugate, false, true);
        }
        return;
    }

    run_rtr_edges_impl<double, c64>(plan, X, false, Y, false, q, transpose, conjugate, false, false);
}

void apply_g0_cpu_f32(const RTRPlan& plan, const c32* X, c32* Y, int q,
                      bool transpose, bool conjugate) {
    if (q <= 0) throw std::invalid_argument("apply_g0_cpu_f32: q must be > 0");
    if (plan.n_dim == 0 || plan.n_atoms == 0) return;
    if (plan.gax_f32_overflow) {
        size_t sz = static_cast<size_t>(plan.n_dim) * q;
        std::vector<c64> X64(sz), Y64(sz);
        for (size_t i = 0; i < sz; ++i) X64[i] = c64(X[i].real(), X[i].imag());
        apply_g0_cpu_f64(plan, X64.data(), Y64.data(), q, transpose, conjugate);
        for (size_t i = 0; i < sz; ++i) Y[i] = c32(static_cast<float>(Y64[i].real()), static_cast<float>(Y64[i].imag()));
        return;
    }
    std::fill_n(Y, static_cast<size_t>(plan.n_dim) * q, c32(0.0f, 0.0f));
    if (plan.n_edges == 0) return;

    if (!plan.bond_shells.empty()) {
        PlanarMatrix<float> Xp(plan.n_dim, q);
        pack_interleaved_to_planar_f32(X, plan.n_dim, q, Xp.view());
        ConstPlanarView<float> Xvp = Xp.view();
        PlanarPackView32 Xv{Xvp, {}, nullptr, nullptr};
        PlanarPackView32 Yv{{}, {}, nullptr, Y};
        apply_shells_gemm_impl<c32>(plan, Xv, true, Yv, false, q, transpose, conjugate);
        if (!plan.leftover_edges.empty()) {
            run_rtr_edges_impl<float, c32>(plan, &Xvp, true, Y, false, q, transpose, conjugate, false, true);
        }
        return;
    }

    run_rtr_edges_impl<float, c32>(plan, X, false, Y, false, q, transpose, conjugate, false, false);
}

void apply_g0_near_cpu_f32(const RTRPlan& plan, const c32* X, c32* Y, int q,
                           bool transpose, bool conjugate) {
    if (q <= 0) throw std::invalid_argument("apply_g0_near_cpu_f32: q must be > 0");
    if (plan.n_dim == 0 || plan.n_atoms == 0) return;
    std::fill_n(Y, static_cast<size_t>(plan.n_dim) * q, c32(0.0f, 0.0f));
    if (plan.n_nn_edges == 0) return;
    if (plan.gax_f32_overflow) {
        size_t sz = static_cast<size_t>(plan.n_dim) * q;
        std::vector<c64> X64(sz), Y64(sz, c64(0.0, 0.0));
        for (size_t i = 0; i < sz; ++i) X64[i] = c64(X[i].real(), X[i].imag());
        run_rtr_edges_impl<double, c64>(plan, X64.data(), false, Y64.data(), false, q, transpose, conjugate, true, false);
        for (size_t i = 0; i < sz; ++i) Y[i] = c32(static_cast<float>(Y64[i].real()), static_cast<float>(Y64[i].imag()));
        return;
    }

    run_rtr_edges_impl<float, c32>(plan, X, false, Y, false, q, transpose, conjugate, true, false);
}

void apply_g0_planar_f64(const RTRPlan& plan, ConstPlanarView<double> X,
                         PlanarView<double> Y, bool transpose, bool conjugate) {
    int q = X.cols;
    if (q <= 0 || X.rows != plan.n_dim || Y.rows != plan.n_dim || Y.cols != q) {
        throw std::invalid_argument("apply_g0_planar_f64: invalid view dimensions");
    }
    size_t used = static_cast<size_t>(Y.rows) * Y.stride;
    if (used > 0) {
        std::fill_n(Y.re, used, 0.0);
        std::fill_n(Y.im, used, 0.0);
    }
    if (plan.n_dim == 0 || plan.n_atoms == 0 || plan.n_edges == 0) return;

    if (!plan.bond_shells.empty()) {
        PlanarPackView64 Xv{X, {}, nullptr, nullptr};
        PlanarPackView64 Yv{{}, Y, nullptr, nullptr};
        apply_shells_gemm_impl<c64>(plan, Xv, true, Yv, true, q, transpose, conjugate);
        if (!plan.leftover_edges.empty()) {
            run_rtr_edges_impl<double, c64>(plan, &X, true, &Y, true, q, transpose, conjugate, false, true);
        }
        return;
    }

    run_rtr_edges_impl<double, c64>(plan, &X, true, &Y, true, q, transpose, conjugate, false, false);
}

void apply_g0_planar_f32(const RTRPlan& plan, ConstPlanarView<float> X,
                         PlanarView<float> Y, bool transpose, bool conjugate) {
    int q = X.cols;
    if (q <= 0 || X.rows != plan.n_dim || Y.rows != plan.n_dim || Y.cols != q) {
        throw std::invalid_argument("apply_g0_planar_f32: invalid view dimensions");
    }
    size_t used = static_cast<size_t>(Y.rows) * Y.stride;
    if (used > 0) {
        std::fill_n(Y.re, used, 0.0f);
        std::fill_n(Y.im, used, 0.0f);
    }
    if (plan.n_dim == 0 || plan.n_atoms == 0 || plan.n_edges == 0) return;

    if (!plan.bond_shells.empty()) {
        PlanarPackView32 Xv{X, {}, nullptr, nullptr};
        PlanarPackView32 Yv{{}, Y, nullptr, nullptr};
        apply_shells_gemm_impl<c32>(plan, Xv, true, Yv, true, q, transpose, conjugate);
        if (!plan.leftover_edges.empty()) {
            run_rtr_edges_impl<float, c32>(plan, &X, true, &Y, true, q, transpose, conjugate, false, true);
        }
        return;
    }

    run_rtr_edges_impl<float, c32>(plan, &X, true, &Y, true, q, transpose, conjugate, false, false);
}

void assemble_system_matrix_cpu_f64(const RTRPlan& plan, const c64* t_diag,
                                    c64* A_colmajor, bool transpose) {
    int N = plan.n_dim;
    if (N == 0) return;
    std::fill_n(A_colmajor, static_cast<size_t>(N) * N, c64(0.0, 0.0));
    for (int i = 0; i < N; ++i) A_colmajor[static_cast<size_t>(i) * N + i] = c64(1.0, 0.0);
    if (plan.n_edges == 0) return;

    int d_stride = math::wigner_d_total_size(plan.max_lmax);
    int gax_stride = gax_size_per_r(plan.max_lmax);

    parallel_for(0, plan.n_atoms, [&](int a) {
        int off_a = plan.atom_offset[a];
        int n_ch_a = n_channels(plan.atom_lmax[a]);
        for (int e = plan.row_ptr[a]; e < plan.row_ptr[a + 1]; ++e) {
            int b = plan.col_idx[e];
            double w = static_cast<double>(plan.taper_weights[e]);
            if (w == 0.0) continue;
            int off_b = plan.atom_offset[b];
            int n_ch_b = n_channels(plan.atom_lmax[b]);
            c64* dst = !transpose ? (A_colmajor + static_cast<size_t>(off_b) * N + off_a)
                                  : (A_colmajor + static_cast<size_t>(off_a) * N + off_b);
            assemble_block_cpu<double, c64>(
                plan.max_lmax, plan.edge_l_eff[e], n_ch_a, n_ch_b, w,
                plan.d_tables_f64.data() + static_cast<size_t>(plan.theta_idx[e]) * d_stride,
                plan.gax_tables_f64.data() + static_cast<size_t>(plan.r_idx[e]) * gax_stride,
                plan.phi_f64[e], t_diag + off_a, t_diag + off_b, transpose, N, dst);
        }
    }, 2);
}

void assemble_subblock_cpu_f64(const RTRPlan& plan, const int* atom_indices,
                               int n_sub, const c64* t_diag,
                               c64* A_sub_colmajor, bool transpose) {
    assemble_subblock_cpu_impl<double, c64>(plan, atom_indices, n_sub, t_diag, A_sub_colmajor, transpose);
}

void assemble_subblock_cpu_f32(const RTRPlan& plan, const int* atom_indices,
                               int n_sub, const c32* t_diag_f32,
                               c32* A_sub_colmajor, bool transpose) {
    assemble_subblock_cpu_impl<float, c32>(plan, atom_indices, n_sub, t_diag_f32, A_sub_colmajor, transpose);
}

// ============================================================================
// FRAME_Q Pole-Free Bond Rotation Helpers (newped)
// ============================================================================

std::array<double, 9> frame_q_matrix() noexcept {
    // Q = R_z(0.4123) * R_x(0.7311) * R_z(1.1291)
    constexpr double a = 0.4123;
    constexpr double b = 0.7311;
    constexpr double g = 1.1291;
    const double ca = std::cos(a), sa = std::sin(a);
    const double cb = std::cos(b), sb = std::sin(b);
    const double cg = std::cos(g), sg = std::sin(g);

    // M = R_x(b) * R_z(g)
    const double m00 = cg,       m01 = -sg,      m02 = 0.0;
    const double m10 = cb * sg,  m11 = cb * cg,  m12 = -sb;
    const double m20 = sb * sg,  m21 = sb * cg,  m22 = cb;

    // Q = R_z(a) * M
    return {
        ca * m00 - sa * m10, ca * m01 - sa * m11, ca * m02 - sa * m12,
        sa * m00 + ca * m10, sa * m01 + ca * m11, sa * m02 + ca * m12,
        m20,                 m21,                 m22
    };
}

void compute_frame_q_bond_angles(double dx,
                                 double dy,
                                 double dz,
                                 double& r_out,
                                 double& alpha_out,
                                 double& beta_out) noexcept {
    const auto Q = frame_q_matrix();
    const double rx = Q[0] * dx + Q[1] * dy + Q[2] * dz;
    const double ry = Q[3] * dx + Q[4] * dy + Q[5] * dz;
    const double rz = Q[6] * dx + Q[7] * dy + Q[8] * dz;
    r_out = std::sqrt(rx * rx + ry * ry + rz * rz);
    const double rho = std::hypot(rx, ry);
    beta_out = std::atan2(rho, rz);
    alpha_out = std::atan2(ry, rx);
}

void apply_g0_via_frame_q_cpu(const ClusterSpec& cluster,
                              const RTRPlan& plan,
                              const c64* X,
                              c64* Y,
                              int q,
                              bool transpose,
                              bool conjugate) {
    if (q <= 0) throw std::invalid_argument("apply_g0_via_frame_q_cpu: q must be > 0");
    if (plan.n_dim == 0 || plan.n_atoms == 0) return;
    if (static_cast<int>(cluster.atoms.size()) != plan.n_atoms) {
        throw std::invalid_argument("apply_g0_via_frame_q_cpu: cluster.atoms size mismatch with plan");
    }
    std::fill_n(Y, static_cast<size_t>(plan.n_dim) * q, c64(0.0, 0.0));
    if (plan.n_edges == 0) return;

    const int l_max = plan.max_lmax;
    const int d_stride = math::wigner_d_total_size(l_max);
    const int gax_stride = gax_size_per_r(l_max);

    // Exact Euler representation of Q = R_z(gamma1 - pi/2) * R_y(theta1) * R_z(gamma2 + pi/2)
    // => W^l(Q)_{m, mp} = exp(-i*m*phi_L) * d^l_{m, mp}(theta1) * exp(-i*mp*phi_R)
    constexpr double phi_L = 0.4123 - 0.5 * PI;
    constexpr double theta1 = 0.7311;
    constexpr double phi_R = 1.1291 + 0.5 * PI;

    std::vector<double> d_Q(d_stride);
    math::wigner_d_all(l_max, theta1, d_Q.data());

    std::vector<c64> exp_L(2 * l_max + 1), exp_R(2 * l_max + 1);
    for (int m = -l_max; m <= l_max; ++m) {
        double aL = -static_cast<double>(m) * phi_L;
        double aR = -static_cast<double>(m) * phi_R;
        exp_L[m + l_max] = c64(std::cos(aL), std::sin(aL));
        exp_R[m + l_max] = c64(std::cos(aR), std::sin(aR));
    }

    // Precompute W^l(Q) [dim x dim] row-major per l
    std::vector<std::vector<c64>> WQ(l_max + 1);
    for (int l = 0; l <= l_max; ++l) {
        int dim = 2 * l + 1;
        WQ[l].resize(static_cast<size_t>(dim) * dim);
        const double* dl = d_Q.data() + math::wigner_d_offset(l);
        for (int m = -l; m <= l; ++m) {
            c64 eL = exp_L[m + l_max];
            for (int mp = -l; mp <= l; ++mp) {
                double dv = dl[(m + l) * dim + (mp + l)];
                WQ[l][static_cast<size_t>(m + l) * dim + (mp + l)] =
                    eL * dv * exp_R[mp + l_max];
            }
        }
    }

    const bool conj_mode = (transpose != conjugate);
    // Input transform: W(Q) if !conj_mode, else W(Q)^*
    // Output transform: W(Q)^H if !conj_mode, else W(Q)^T
    const int q_pad = (q + 15) & ~15;
    PlanarMatrix<double> X_rot(plan.n_dim, q_pad);
    PlanarMatrix<double> Y_rot(plan.n_dim, q_pad);
    X_rot.zero();
    Y_rot.zero();

    parallel_for(0, plan.n_atoms, [&](int a) {
        int off = plan.atom_offset[a];
        int la = plan.atom_lmax[a];
        auto Xv = X_rot.view();
        for (int l = 0; l <= la; ++l) {
            int dim = 2 * l + 1;
            int L0 = off + l * l;
            const c64* Wl = WQ[l].data();
            for (int m_off = 0; m_off < dim; ++m_off) {
                double* dr = Xv.row_re(L0 + m_off);
                double* di = Xv.row_im(L0 + m_off);
                for (int c = 0; c < q; ++c) {
                    c64 acc(0.0, 0.0);
                    for (int mp_off = 0; mp_off < dim; ++mp_off) {
                        c64 wv = Wl[static_cast<size_t>(m_off) * dim + mp_off];
                        if (conj_mode) wv = std::conj(wv);
                        acc += wv * X[static_cast<size_t>(L0 + mp_off) * q + c];
                    }
                    dr[c] = acc.real();
                    di[c] = acc.imag();
                }
            }
        }
    }, 2);

    const bool use_lat =
        (plan.lattice_spacing_A > 0.0) &&
        (static_cast<int>(plan.lattice_coords.size()) == plan.n_atoms * 3);
    const SimdIsa isa = detect_cpu_capabilities().best_isa;
    const int* row_ptr = transpose ? plan.rev_col_ptr.data() : plan.row_ptr.data();
    const int* col_idx = transpose ? plan.rev_target_a.data() : plan.col_idx.data();
    const int* edge_map = transpose ? plan.rev_edge_idx.data() : nullptr;

    parallel_for(0, plan.n_atoms, [&](int target) {
        if (row_ptr[target] >= row_ptr[target + 1]) return;
        thread_local RtrScratch64 sc;
        thread_local std::vector<double> d_edge;
        sc.ensure(l_max, plan.max_n_ch, q_pad);
        if (static_cast<int>(d_edge.size()) < d_stride) d_edge.resize(d_stride);

        int off_t = plan.atom_offset[target];
        int l_max_t = plan.atom_lmax[target];
        auto Xv = X_rot.view();
        auto Yv = Y_rot.view();
        double* dst_re = Yv.row_re(off_t);
        double* dst_im = Yv.row_im(off_t);

        for (int p = row_ptr[target]; p < row_ptr[target + 1]; ++p) {
            int e = edge_map ? edge_map[p] : p;
            float wf = plan.taper_weights[e];
            if (wf == 0.0f) continue;
            int source = col_idx[p];
            int a_pair = transpose ? source : target;
            int b_pair = transpose ? target : source;
            double dx = 0.0, dy = 0.0, dz = 0.0;
            if (use_lat) {
                dx = static_cast<double>(
                         plan.lattice_coords[static_cast<size_t>(a_pair) * 3 + 0] -
                         plan.lattice_coords[static_cast<size_t>(b_pair) * 3 + 0]) *
                     plan.lattice_spacing_A;
                dy = static_cast<double>(
                         plan.lattice_coords[static_cast<size_t>(a_pair) * 3 + 1] -
                         plan.lattice_coords[static_cast<size_t>(b_pair) * 3 + 1]) *
                     plan.lattice_spacing_A;
                dz = static_cast<double>(
                         plan.lattice_coords[static_cast<size_t>(a_pair) * 3 + 2] -
                         plan.lattice_coords[static_cast<size_t>(b_pair) * 3 + 2]) *
                     plan.lattice_spacing_A;
            } else {
                dx = cluster.atoms[a_pair].x - cluster.atoms[b_pair].x;
                dy = cluster.atoms[a_pair].y - cluster.atoms[b_pair].y;
                dz = cluster.atoms[a_pair].z - cluster.atoms[b_pair].z;
            }
            double r_q = 0.0, alpha_q = 0.0, beta_q = 0.0;
            compute_frame_q_bond_angles(dx, dy, dz, r_q, alpha_q, beta_q);
            (void)r_q;
            int l_eff = std::min(plan.edge_l_eff[e], std::min(l_max_t, plan.atom_lmax[source]));
            math::wigner_d_all(l_eff, beta_q, d_edge.data());

            int off_s = plan.atom_offset[source];
            dispatch_edge_rtr_f64(
                isa, l_max, l_eff, q, q_pad, Xv.stride, Yv.stride,
                static_cast<double>(wf), transpose, conjugate,
                d_edge.data(),
                plan.gax_tables_f64.data() + static_cast<size_t>(plan.r_idx[e]) * gax_stride,
                alpha_q, Xv.row_re(off_s), Xv.row_im(off_s), dst_re, dst_im, sc);
        }
    }, 1);

    // Output inverse frame rotation: W(Q)^H (when !conj_mode) or W(Q)^T (when conj_mode)
    parallel_for(0, plan.n_atoms, [&](int a) {
        int off = plan.atom_offset[a];
        int la = plan.atom_lmax[a];
        auto Yv = Y_rot.view();
        for (int l = 0; l <= la; ++l) {
            int dim = 2 * l + 1;
            int L0 = off + l * l;
            const c64* Wl = WQ[l].data();
            for (int m_off = 0; m_off < dim; ++m_off) {
                c64* dst = Y + static_cast<size_t>(L0 + m_off) * q;
                for (int c = 0; c < q; ++c) {
                    c64 acc(0.0, 0.0);
                    for (int mp_off = 0; mp_off < dim; ++mp_off) {
                        // (W^H)_{m, mp} = conj(W_{mp, m}); (W^T)_{m, mp} = W_{mp, m}
                        c64 wv = Wl[static_cast<size_t>(mp_off) * dim + m_off];
                        if (!conj_mode) wv = std::conj(wv);
                        c64 yv(Yv.row_re(L0 + mp_off)[c], Yv.row_im(L0 + mp_off)[c]);
                        acc += wv * yv;
                    }
                    dst[c] = acc;
                }
            }
        }
    }, 2);
}

// ============================================================================
// Rehr-Albers Directed Edge-State DP + Wynn-Epsilon CPU Implementation
// ============================================================================
EdgeDPResult run_edgedp(const ClusterSpec& cluster,
                        const InitialStateSpec& init_state,
                        const TMatrixTable& tmat,
                        int energy_idx,
                        const DetectorGrid& grid,
                        const PropagatorConfig& prop_cfg,
                        const PostConfig& post_cfg) {
    auto t0_total = std::chrono::steady_clock::now();

    int n_atoms = cluster.n_atoms();
    int n_angles = grid.size();
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("run_edgedp: energy_idx out of range");
    }
    validate_tmatrix_norm_mode(tmat.norm_mode);
    if (!tmat.has_radial) {
        throw std::invalid_argument(
            "run_edgedp: TMatrixTable has has_radial=false (radial dipole integrals are required)");
    }
    if (energy_idx >= static_cast<int>(tmat.k_tilde.size()) ||
        !std::isfinite(tmat.k_tilde[energy_idx].real()) ||
        !std::isfinite(tmat.k_tilde[energy_idx].imag())) {
        throw std::invalid_argument("run_edgedp: non-finite k_tilde entry");
    }
    if (!std::isfinite(tmat.effective_v0(energy_idx))) {
        throw std::invalid_argument("run_edgedp: non-finite effective_v0 entry");
    }
    if (energy_idx < static_cast<int>(tmat.imfp_A.size()) &&
        !std::isfinite(tmat.imfp_A[energy_idx])) {
        throw std::invalid_argument("run_edgedp: non-finite imfp_A entry");
    }
    if (energy_idx < static_cast<int>(tmat.radial_dipole_minus.size()) &&
        (!std::isfinite(tmat.radial_dipole_minus[energy_idx].real()) ||
         !std::isfinite(tmat.radial_dipole_minus[energy_idx].imag()))) {
        throw std::invalid_argument("run_edgedp: non-finite radial_dipole_minus entry");
    }
    if (energy_idx < static_cast<int>(tmat.radial_dipole_plus.size()) &&
        (!std::isfinite(tmat.radial_dipole_plus[energy_idx].real()) ||
         !std::isfinite(tmat.radial_dipole_plus[energy_idx].imag()))) {
        throw std::invalid_argument("run_edgedp: non-finite radial_dipole_plus entry");
    }
    for (int t = 0; t < tmat.n_types; ++t) {
        for (int l = 0; l <= tmat.l_max; ++l) {
            const size_t idx =
                static_cast<size_t>((energy_idx * tmat.n_types + t) * (tmat.l_max + 1) + l);
            if (idx < tmat.t_bare.size()) {
                const c64 v = tmat.t_bare[idx];
                if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
                    throw std::invalid_argument("run_edgedp: non-finite t_bare entry");
                }
            }
            if (idx < tmat.t_thermal.size()) {
                const c64 v = tmat.t_thermal[idx];
                if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
                    throw std::invalid_argument("run_edgedp: non-finite t_thermal entry");
                }
            }
        }
    }
    if (prop_cfg.ra_nu < 0 || prop_cfg.ra_nu > 6) {
        throw std::invalid_argument("run_edgedp: ra_nu must be in 0..6");
    }
    if (prop_cfg.max_scattering_order < 0) {
        throw std::invalid_argument("run_edgedp: max_scattering_order must be >= 0");
    }

    int nu = prop_cfg.ra_nu;
    int max_ord = prop_cfg.max_scattering_order;
    int n_orders = max_ord + 1;
    bool coherent = !init_state.coherent_terms.empty();

    // Handle multi-emitter incoherent ensembles by averaging/summing per-emitter EdgeDP runs
    if (!coherent && init_state.emitter_indices.size() > 1) {
        int n_em = static_cast<int>(init_state.emitter_indices.size());
        std::vector<double> w(n_em, 1.0);
        if (!init_state.emitter_weights.empty()) w = init_state.emitter_weights;

        EdgeDPResult merged;
        merged.n_orders = n_orders;
        merged.q_rhs = init_state.q_rhs();
        merged.post.energy_ext_eV = tmat.energies_ext_eV[energy_idx];
        merged.post.intensity.assign(n_angles, 0.0);
        merged.post.intensity_direct.assign(n_angles, 0.0);
        merged.post.chi.assign(n_angles, 0.0);
        if (post_cfg.store_per_emitter) {
            merged.post.per_emitter_intensity.assign(static_cast<size_t>(n_em) * n_angles, 0.0);
        }

        for (int ie = 0; ie < n_em; ++ie) {
            InitialStateSpec single = init_state;
            single.emitter_indices = {init_state.emitter_indices[ie]};
            single.emitter_weights.clear();
            PostConfig sub_pcfg = post_cfg;
            sub_pcfg.cone_sigma_deg = 0.0;
            EdgeDPResult sub = run_edgedp(cluster, single, tmat, energy_idx, grid, prop_cfg, sub_pcfg);
            for (int d = 0; d < n_angles; ++d) {
                merged.post.intensity[d] += w[ie] * sub.post.intensity[d];
                merged.post.intensity_direct[d] += w[ie] * sub.post.intensity_direct[d];
                if (post_cfg.store_per_emitter) {
                    merged.post.per_emitter_intensity[static_cast<size_t>(ie) * n_angles + d] = sub.post.intensity[d];
                }
            }
            merged.timings.propagator_build_ms += sub.timings.propagator_build_ms;
            merged.timings.solve_ms += sub.timings.solve_ms;
            merged.timings.post_ms += sub.timings.post_ms;
        }
        for (int d = 0; d < n_angles; ++d) {
            merged.post.chi[d] = (merged.post.intensity_direct[d] > 1e-300)
                                     ? ((merged.post.intensity[d] - merged.post.intensity_direct[d]) /
                                        merged.post.intensity_direct[d])
                                     : 0.0;
            if (!std::isfinite(merged.post.intensity[d]) ||
                !std::isfinite(merged.post.intensity_direct[d]) ||
                !std::isfinite(merged.post.chi[d])) {
                throw std::runtime_error("run_edgedp: non-finite post output in merged result");
            }
        }
        merged.timings.total_ms = elapsed_ms(t0_total);
        merged.timings.method_used = "EdgeDP";
        merged.timings.formulation_used = "Forward";
        merged.timings.propagator_used = "EdgeDP";
        merged.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
        merged.timings.host_rss_mib = current_host_rss_mib();
        merged.post.timings = merged.timings;
        return merged;
    }

    auto t0_prop = std::chrono::steady_clock::now();

    // Variable-block atom offsets
    std::vector<int> atom_lmax(n_atoms);
    std::vector<int> atom_off(n_atoms + 1, 0);
    int max_lmax = cluster.l_max;
    for (int a = 0; a < n_atoms; ++a) {
        int la = cluster.atom_lmax(a);
        if (!tmat.per_atom_lmax.empty()) {
            la = std::min(la, tmat.atom_effective_lmax(energy_idx, a, n_atoms));
        }
        atom_lmax[a] = la;
        if (la > max_lmax) max_lmax = la;
        atom_off[a + 1] = atom_off[a] + n_channels(la);
    }
    int n_dim = atom_off.back();
    int max_n_ch = n_channels(max_lmax);
    c64 k_tilde = tmat.k_tilde[energy_idx];
    double E_ext_eV = tmat.energies_ext_eV[energy_idx];
    double V0_eV = tmat.effective_v0(energy_idx);
    double k_r = k_tilde.real();
    double imfp_A = (energy_idx < static_cast<int>(tmat.imfp_A.size())) ? tmat.imfp_A[energy_idx] : -1.0;
    double inv_2imfp = (imfp_A > 0.0 && imfp_A < 1e29) ? (1.0 / (2.0 * imfp_A)) : std::max(0.0, k_tilde.imag());

    c64 rad_minus(0.0, 0.0), rad_plus(0.0, 0.0);
    if (energy_idx < static_cast<int>(tmat.radial_dipole_minus.size())) rad_minus = tmat.radial_dipole_minus[energy_idx];
    if (energy_idx < static_cast<int>(tmat.radial_dipole_plus.size())) rad_plus = tmat.radial_dipole_plus[energy_idx];

    // Build initial source C^{(0)} [n_dim x q_rhs]
    bool use_cartesian_pol = false;
    int q_rhs = init_state.q_rhs();
    if (coherent) {
        for (const auto& t : init_state.coherent_terms) {
            if (!t.include_all_m) {
                use_cartesian_pol = true;
                q_rhs = 3;
                break;
            }
        }
    }

    std::vector<c64> C0(static_cast<size_t>(n_dim) * q_rhs, c64(0.0, 0.0));
    int em_idx = (!init_state.emitter_indices.empty()) ? init_state.emitter_indices[0] : cluster.emitter_index;
    if (coherent) {
        if (use_cartesian_pol) {
            constexpr c64 cart_vecs[3][3] = {
                {c64(1, 0), c64(0, 0), c64(0, 0)},
                {c64(0, 0), c64(1, 0), c64(0, 0)},
                {c64(0, 0), c64(0, 0), c64(1, 0)},
            };
            for (const auto& term : init_state.coherent_terms) {
                int a = term.atom_index;
                if (a < 0 || a >= n_atoms) throw std::out_of_range("run_edgedp: coherent term atom out of range");
                int lc = term.l_core;
                int qt = dipole_rhs_count(lc);
                std::vector<c64> A_dip(static_cast<size_t>(2 * lc + 1) * qt);
                for (int alpha = 0; alpha < 3; ++alpha) {
                    compute_angular_dipole_matrix(lc, cart_vecs[alpha], A_dip.data());
                    int m_lo = term.include_all_m ? -lc : term.m_core;
                    int m_hi = term.include_all_m ? lc : term.m_core;
                    for (int mc = m_lo; mc <= m_hi; ++mc) {
                        if (mc < -lc || mc > lc) continue;
                        int im = mc + lc;
                        for (int k = 0; k < qt; ++k) {
                            c64 d = A_dip[static_cast<size_t>(im) * qt + k];
                            if (d == c64(0, 0)) continue;
                            int lf = 0, mf = 0;
                            dipole_col_to_lm(lc, k, lf, mf);
                            if (lf <= atom_lmax[a]) {
                                c64 mr = edp_m_rad(lc, lf, rad_minus, rad_plus);
                                C0[static_cast<size_t>(atom_off[a] + lm_to_L(lf, mf)) * 3 + alpha] += term.coeff * mr * d;
                            }
                        }
                    }
                }
            }
            em_idx = init_state.coherent_terms.empty() ? 0 : init_state.coherent_terms[0].atom_index;
        } else {
            int lc = init_state.l_core;
            for (const auto& term : init_state.coherent_terms) {
                int a = term.atom_index;
                if (a < 0 || a >= n_atoms) throw std::out_of_range("run_edgedp: coherent term atom out of range");
                for (int k = 0; k < q_rhs; ++k) {
                    int lf = 0, mf = 0;
                    dipole_col_to_lm(lc, k, lf, mf);
                    if (lf <= atom_lmax[a]) {
                        c64 mr = edp_m_rad(lc, lf, rad_minus, rad_plus);
                        C0[static_cast<size_t>(atom_off[a] + lm_to_L(lf, mf)) * q_rhs + k] += term.coeff * mr;
                    }
                }
            }
            em_idx = init_state.coherent_terms.empty() ? 0 : init_state.coherent_terms[0].atom_index;
        }
    } else {
        if (em_idx < 0 || em_idx >= n_atoms) throw std::out_of_range("run_edgedp: emitter_index out of range");
        for (int k = 0; k < q_rhs; ++k) {
            int lf = 0, mf = 0;
            dipole_col_to_lm(init_state.l_core, k, lf, mf);
            if (lf <= atom_lmax[em_idx]) {
                c64 mr = edp_m_rad(init_state.l_core, lf, rad_minus, rad_plus);
                C0[static_cast<size_t>(atom_off[em_idx] + lm_to_L(lf, mf)) * q_rhs + k] = mr;
            }
        }
    }

    // Build per-atom T-matrix diagonal table
    std::vector<c64> t_all(static_cast<size_t>(n_atoms) * max_n_ch, c64(0.0, 0.0));
    bool use_thermal = !tmat.t_thermal.empty();
    for (int a = 0; a < n_atoms; ++a) {
        int la = std::min(atom_lmax[a], tmat.l_max);
        c64* dst = t_all.data() + static_cast<size_t>(a) * max_n_ch;
        for (int l = 0; l <= la; ++l) {
            c64 tv = tmat.t_for_atom(energy_idx, a, l, use_thermal);
            int L0 = l * l;
            for (int k = 0; k < 2 * l + 1; ++k) dst[L0 + k] = tv;
        }
    }

    // Build exact RTRPlan only if SS bootstrap or high-order propagation needs geometry
    // Reuse deduplicated geometry, Wigner-d, and G_ax directly from build_rtr_plan
    PropagatorConfig rtr_cfg = prop_cfg;
    rtr_cfg.mode = PropagatorMode::PairRTR;
    auto plan = build_rtr_plan(cluster, k_tilde, rtr_cfg, &tmat, energy_idx, nullptr);

    std::vector<RaModeInfo> modes = build_ra_modes(nu);
    int n_lam = static_cast<int>(modes.size());
    std::vector<double> w_l(max_lmax + 1, 1.0);
    for (int l = 0; l <= max_lmax; ++l) {
        double avg_t = 0.0;
        for (int a = 0; a < n_atoms; ++a) {
            if (l <= atom_lmax[a]) avg_t = std::max(avg_t, std::abs(t_all[static_cast<size_t>(a) * max_n_ch + lm_to_L(l, 0)]));
        }
        w_l[l] = std::sqrt(std::max(1e-12, avg_t));
    }

    std::vector<c64> u_modes, v_modes;
    if ((max_ord >= 2 || (max_ord >= 1 && !prop_cfg.edgedp_ss_bootstrap)) && plan->n_unique_r > 0) {
        build_ra_radial_modes(max_lmax, nu, k_tilde, plan->unique_r, w_l, modes, u_modes, v_modes);
    }

    double prop_ms = elapsed_ms(t0_prop);
    auto t0_solve = std::chrono::steady_clock::now();

    std::vector<c64> C_orders(static_cast<size_t>(n_orders) * n_dim * q_rhs, c64(0.0, 0.0));
    std::copy(C0.begin(), C0.end(), C_orders.begin());

    // Exact Single Scattering at order 1
    if (max_ord >= 1 && n_atoms > 1) {
        c64* C1 = C_orders.data() + static_cast<size_t>(n_dim) * q_rhs;
        if (prop_cfg.edgedp_ss_bootstrap) {
            std::vector<c64> G0C0(static_cast<size_t>(n_dim) * q_rhs, c64(0.0, 0.0));
            apply_g0_cpu_f64(*plan, C0.data(), G0C0.data(), q_rhs, false, false);
            for (int a = 0; a < n_atoms; ++a) {
                int off_a = atom_off[a];
                int n_ch_a = n_channels(atom_lmax[a]);
                const c64* ta = t_all.data() + static_cast<size_t>(a) * max_n_ch;
                for (int L = 0; L < n_ch_a; ++L) {
                    const c64* src = G0C0.data() + static_cast<size_t>(off_a + L) * q_rhs;
                    c64* dst = C1 + static_cast<size_t>(off_a + L) * q_rhs;
                    for (int k = 0; k < q_rhs; ++k) dst[k] = ta[L] * src[k];
                }
            }
        }
    }

    // Factorized O(N_at^2 * N_lambda * n_ch) separable DP sweeps for n = 2..max_ord (or 1..max_ord without SS bootstrap)
    int start_ord = (prop_cfg.edgedp_ss_bootstrap && max_ord >= 1) ? 2 : 1;
    int m_lim = std::min(nu, max_lmax);
    int d_stride = math::wigner_d_total_size(max_lmax);
    int r_stride = (max_lmax + 1) * n_lam;

    // Group Rehr-Albers modes by mu for ultra-fast mu-block separable transforms
    std::vector<std::vector<int>> lams_of_mu(2 * m_lim + 1);
    for (int lam = 0; lam < n_lam; ++lam) {
        if (modes[lam].abs_mu <= m_lim) {
            lams_of_mu[modes[lam].mu + m_lim].push_back(lam);
        }
    }

    for (int ord = start_ord; ord <= max_ord; ++ord) {
        const c64* C_prev = C_orders.data() + static_cast<size_t>(ord - 1) * n_dim * q_rhs;
        c64* C_cur = C_orders.data() + static_cast<size_t>(ord) * n_dim * q_rhs;

        parallel_for(0, n_atoms, [&](int a) {
            int off_a = atom_off[a];
            int la_max = atom_lmax[a];
            int n_ch_a = n_channels(la_max);
            const c64* ta = t_all.data() + static_cast<size_t>(a) * max_n_ch;

            std::vector<c64> x_rot(static_cast<size_t>(max_n_ch) * q_rhs);
            std::vector<c64> v_tilde(static_cast<size_t>(max_lmax + 1) * q_rhs);
            std::vector<c64> s_lam(static_cast<size_t>(n_lam) * q_rhs);
            std::vector<c64> w_tilde(static_cast<size_t>((max_lmax + 1) * (2 * m_lim + 1)) * q_rhs);
            std::vector<c64> acc_a(static_cast<size_t>(n_ch_a) * q_rhs, c64(0.0, 0.0));
            std::vector<c64> exp_pos(2 * max_lmax + 1);

            for (int e = plan->row_ptr[a]; e < plan->row_ptr[a + 1]; ++e) {
                float wf = plan->taper_weights[e];
                if (wf == 0.0f) continue;
                int b = plan->col_idx[e];
                int lb_max = atom_lmax[b];
                int off_b = atom_off[b];

                const double* d_tab = plan->d_tables_f64.data() + static_cast<size_t>(plan->theta_idx[e]) * d_stride;
                const c64* u_rad = u_modes.data() + static_cast<size_t>(plan->r_idx[e]) * r_stride;
                const c64* v_rad = v_modes.data() + static_cast<size_t>(plan->r_idx[e]) * r_stride;
                double phi = plan->phi_f64[e];

                int l_rot = std::max(la_max, lb_max);
                for (int m = -l_rot; m <= l_rot; ++m) {
                    double ang = static_cast<double>(m) * phi;
                    exp_pos[m + l_rot] = c64(std::cos(ang), std::sin(ang));
                }

                // 1. Apply V_{ab} to C_prev[b] -> s_lam[lam, k] (only |mu| <= m_lim)
                const c64* X_b = C_prev + static_cast<size_t>(off_b) * q_rhs;
                for (int l = 0; l <= lb_max; ++l) {
                    int L0 = l * l;
                    for (int mp = -l; mp <= l; ++mp) {
                        c64 ep = exp_pos[mp + l_rot];
                        const c64* src = X_b + static_cast<size_t>(L0 + (mp + l)) * q_rhs;
                        c64* dst = x_rot.data() + static_cast<size_t>(L0 + (mp + l)) * q_rhs;
                        for (int k = 0; k < q_rhs; ++k) dst[k] = src[k] * ep;
                    }
                }

                int mu_lim_b = std::min(m_lim, lb_max);
                std::fill(s_lam.begin(), s_lam.end(), c64(0.0, 0.0));
                std::fill(w_tilde.begin(), w_tilde.end(), c64(0.0, 0.0));

                for (int mu = -mu_lim_b; mu <= mu_lim_b; ++mu) {
                    int am = std::abs(mu);
                    for (int lp = am; lp <= lb_max; ++lp) {
                        const double* d_blk = d_tab + math::wigner_d_offset(lp);
                        int dim = 2 * lp + 1;
                        int L0 = lp * lp;
                        c64* vt = v_tilde.data() + static_cast<size_t>(lp) * q_rhs;
                        std::fill_n(vt, q_rhs, c64(0.0, 0.0));
                        for (int mp_off = 0; mp_off < dim; ++mp_off) {
                            double dv = d_blk[mp_off * dim + (mu + lp)];
                            const c64* xr = x_rot.data() + static_cast<size_t>(L0 + mp_off) * q_rhs;
                            for (int k = 0; k < q_rhs; ++k) vt[k] += xr[k] * dv;
                        }
                    }

                    const auto& lams = lams_of_mu[mu + m_lim];
                    for (int lam : lams) {
                        c64* sl = s_lam.data() + static_cast<size_t>(lam) * q_rhs;
                        for (int lp = am; lp <= lb_max; ++lp) {
                            c64 vr = v_rad[lp * n_lam + lam];
                            const c64* vt = v_tilde.data() + static_cast<size_t>(lp) * q_rhs;
                            for (int k = 0; k < q_rhs; ++k) sl[k] += vr * vt[k];
                        }
                        // Accumulate u_rad[l, lam] * s_lam[lam] directly per mu
                        for (int l = am; l <= la_max; ++l) {
                            c64 ur = u_rad[l * n_lam + lam];
                            c64* wt = w_tilde.data() + (static_cast<size_t>(l) * (2 * m_lim + 1) + (mu + m_lim)) * q_rhs;
                            for (int k = 0; k < q_rhs; ++k) wt[k] += ur * sl[k];
                        }
                    }
                }

                // 2. Rotate back via d(beta) and untwist by w_taper * exp(-i m phi)
                double wt_f = static_cast<double>(wf);
                for (int l = 0; l <= la_max; ++l) {
                    const double* d_blk = d_tab + math::wigner_d_offset(l);
                    int dim = 2 * l + 1;
                    int L0 = l * l;
                    int mu_l = std::min(m_lim, l);
                    for (int m = -l; m <= l; ++m) {
                        int L = L0 + (m + l);
                        c64 untwist = std::conj(exp_pos[m + l_rot]) * wt_f;
                        const double* d_row = d_blk + (m + l) * dim;
                        c64* out = acc_a.data() + static_cast<size_t>(L) * q_rhs;
                        for (int mu = -mu_l; mu <= mu_l; ++mu) {
                            double dv = d_row[mu + l];
                            c64 sc_u = untwist * dv;
                            const c64* wt = w_tilde.data() + (static_cast<size_t>(l) * (2 * m_lim + 1) + (mu + m_lim)) * q_rhs;
                            for (int k = 0; k < q_rhs; ++k) out[k] += sc_u * wt[k];
                        }
                    }
                }
            }

            c64* dst_a = C_cur + static_cast<size_t>(off_a) * q_rhs;
            for (int L = 0; L < n_ch_a; ++L) {
                c64 t_L = ta[L];
                const c64* src = acc_a.data() + static_cast<size_t>(L) * q_rhs;
                c64* dst = dst_a + static_cast<size_t>(L) * q_rhs;
                for (int k = 0; k < q_rhs; ++k) dst[k] = t_L * src[k];
            }
        }, 2);
    }

    double solve_ms = elapsed_ms(t0_solve);
    auto t0_post = std::chrono::steady_clock::now();

    EdgeDPResult result;
    result.n_orders = n_orders;
    result.q_rhs = q_rhs;
    result.order_amps.assign(static_cast<size_t>(n_orders) * n_angles * q_rhs, c64(0.0, 0.0));
    result.post.energy_ext_eV = E_ext_eV;
    result.post.intensity.assign(n_angles, 0.0);
    result.post.intensity_direct.assign(n_angles, 0.0);
    result.post.chi.assign(n_angles, 0.0);
    if (post_cfg.store_detector_amps) {
        result.post.detector_amps.assign(static_cast<size_t>(n_angles) * q_rhs, c64(0.0, 0.0));
    }

    // Project all orders onto detector angles (applying Snell + 1D smooth barrier if configured)
    std::vector<uint8_t> valid(n_angles, 0);
    std::vector<c64> barrier_t(n_angles, c64(0.0, 0.0));
    std::vector<double> sin_i(n_angles, 0.0), cos_i(n_angles, 0.0);

    // Deduplicate barrier solve by unique theta_ext
    if (n_angles > 0) {
        std::vector<std::pair<double, int>> th_idx(n_angles);
        for (int p = 0; p < n_angles; ++p) th_idx[p] = {grid.theta_ext_deg[p], p};
        std::sort(th_idx.begin(), th_idx.end());
        std::vector<double> uniq_th;
        std::vector<int> map_th(n_angles);
        uniq_th.push_back(th_idx[0].first);
        map_th[th_idx[0].second] = 0;
        for (int i = 1; i < n_angles; ++i) {
            if (std::abs(th_idx[i].first - uniq_th.back()) > 1e-11) uniq_th.push_back(th_idx[i].first);
            map_th[th_idx[i].second] = static_cast<int>(uniq_th.size()) - 1;
        }
        int n_u = static_cast<int>(uniq_th.size());
        std::vector<uint8_t> u_ok(n_u, 0);
        std::vector<double> u_st(n_u, 0.0), u_ct(n_u, 0.0);
        std::vector<c64> u_tb(n_u, c64(0.0, 0.0));
        parallel_for(0, n_u, [&](int iu) {
            double tr = uniq_th[iu] * DEG2RAD;
            double st = 0.0, ct = 0.0;
            if (compute_snell_refraction(tr, E_ext_eV, V0_eV - tmat.v_mt0_eV, st, ct)) {
                u_ok[iu] = 1;
                u_st[iu] = st;
                u_ct[iu] = ct;
                u_tb[iu] = (post_cfg.barrier_model == BarrierModel::SharpSnell)
                               ? c64(1.0, 0.0)
                               : eval_smooth_barrier_1d(E_ext_eV, tr, V0_eV, tmat.v_mt0_eV, post_cfg, nullptr, nullptr);
            }
        }, 1);
        for (int p = 0; p < n_angles; ++p) {
            int iu = map_th[p];
            valid[p] = u_ok[iu];
            sin_i[p] = u_st[iu];
            cos_i[p] = u_ct[iu];
            barrier_t[p] = u_tb[iu];
        }
    }

    // BLAS3 tiled order projection across (angles x atoms x n_orders*q_rhs)
    std::vector<double> ax(n_atoms), ay(n_atoms), az(n_atoms), atom_u2(n_atoms, 0.0);
    for (int a = 0; a < n_atoms; ++a) {
        ax[a] = cluster.atoms[a].x;
        ay[a] = cluster.atoms[a].y;
        az[a] = cluster.atoms[a].z;
        if (post_cfg.farfield_dw) {
            if (cluster.atoms[a].u2_3d_A2 >= 0.0) atom_u2[a] = cluster.atoms[a].u2_3d_A2;
            else {
                int itype = (a < static_cast<int>(tmat.atom_to_type.size())) ? tmat.atom_to_type[a] : 0;
                if (itype >= 0 && itype < static_cast<int>(tmat.u2_3d_A2.size())) atom_u2[a] = tmat.u2_3d_A2[itype];
            }
        }
    }

    if (n_angles > 0 && n_atoms > 0) {
        int M_cols = n_orders * q_rhs;
        int K_tot = n_atoms * max_n_ch;
        // Pack C_mat [K_tot x M_cols] row-major
        std::vector<c64> C_mat(static_cast<size_t>(K_tot) * M_cols, c64(0.0, 0.0));
        parallel_for(0, n_orders, [&](int ord) {
            const c64* Co = C_orders.data() + static_cast<size_t>(ord) * n_dim * q_rhs;
            for (int a = 0; a < n_atoms; ++a) {
                int off_a = atom_off[a];
                int n_ch_a = n_channels(atom_lmax[a]);
                c64* dst_a = C_mat.data() + static_cast<size_t>(a * max_n_ch) * M_cols + ord * q_rhs;
                for (int L = 0; L < n_ch_a; ++L) {
                    const c64* src = Co + static_cast<size_t>(off_a + L) * q_rhs;
                    c64* dst = dst_a + static_cast<size_t>(L) * M_cols;
                    std::copy_n(src, q_rhs, dst);
                }
            }
        }, 1);

        int p_tile = 256;
        int ex_idx = em_idx;
        double ex = ax[ex_idx], ey = ay[ex_idx], ez = az[ex_idx];

        SingleThreadBlasGuard blas_guard;
        int n_tiles = (n_angles + p_tile - 1) / p_tile;
        parallel_for(0, n_tiles, [&](int itile) {
            int p0 = itile * p_tile;
            int p_cnt = std::min(p_tile, n_angles - p0);
            std::vector<c64> F_tile(static_cast<size_t>(p_cnt) * K_tot);
            std::vector<c64> A_tile(static_cast<size_t>(p_cnt) * M_cols);
            std::vector<c64> Y_buf(max_n_ch);

            for (int pl = 0; pl < p_cnt; ++pl) {
                int p = p0 + pl;
                c64* Fp = F_tile.data() + static_cast<size_t>(pl) * K_tot;
                if (!valid[p]) {
                    std::fill_n(Fp, K_tot, c64(0.0, 0.0));
                    continue;
                }
                double st_i = sin_i[p], ct_i = cos_i[p];
                double ph_rad = grid.phi_ext_deg[p] * DEG2RAD;
                double sp = std::sin(ph_rad), cp = std::cos(ph_rad);
                double kx_u = st_i * cp, ky_u = st_i * sp, kz_u = ct_i;
                double kx = k_r * kx_u, ky = k_r * ky_u, kz = k_r * kz_u;

                math::sph_harm_all(max_lmax, ct_i, std::abs(st_i), ph_rad, Y_buf.data());
                for (int l = 0; l <= max_lmax; ++l) {
                    c64 pm = math::pow_minus_i(l + 1);
                    int base = l * l;
                    for (int k = 0; k < 2 * l + 1; ++k) Y_buf[base + k] *= pm;
                }

                c64 tb = barrier_t[p];
                for (int a = 0; a < n_atoms; ++a) {
                    double xa = ax[a], ya = ay[a], za = az[a];
                    double depth = (cluster.z_surf > za) ? (cluster.z_surf - za) : 0.0;
                    double att = (inv_2imfp > 0.0) ? std::exp(-depth * inv_2imfp / ct_i) : 1.0;
                    double dw = 1.0;
                    if (post_cfg.farfield_dw && !coherent && a != ex_idx) {
                        double u2 = atom_u2[a];
                        if (u2 > 0.0) {
                            double dx = xa - ex, dy = ya - ey, dz = za - ez;
                            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                            if (r > 1e-12) {
                                double cos_je = (kx_u * dx + ky_u * dy + kz_u * dz) / r;
                                double arg = (1.0 / 3.0) * k_r * k_r * u2 * (1.0 - cos_je);
                                if (arg > 0.0) dw = std::exp(-arg);
                            }
                        }
                    }
                    double ph_arg = -(kx * xa + ky * ya + kz * za);
                    c64 wa = tb * (att * dw) * c64(std::cos(ph_arg), std::sin(ph_arg));
                    c64* Fpa = Fp + static_cast<size_t>(a) * max_n_ch;
                    int n_ch_a = n_channels(atom_lmax[a]);
                    for (int L = 0; L < n_ch_a; ++L) Fpa[L] = wa * Y_buf[L];
                    for (int L = n_ch_a; L < max_n_ch; ++L) Fpa[L] = c64(0.0, 0.0);
                }
            }

            // A_tile[p_cnt x M_cols] = F_tile[p_cnt x K_tot] * C_mat[K_tot x M_cols]
            const char tN = 'N';
            const c64 one(1.0, 0.0), zero(0.0, 0.0);
            zgemm_(&tN, &tN, &M_cols, &p_cnt, &K_tot, &one,
                   C_mat.data(), &M_cols, F_tile.data(), &K_tot,
                   &zero, A_tile.data(), &M_cols);

            for (int pl = 0; pl < p_cnt; ++pl) {
                int p = p0 + pl;
                const c64* row = A_tile.data() + static_cast<size_t>(pl) * M_cols;
                for (int ord = 0; ord < n_orders; ++ord) {
                    c64* dst = result.order_amps.data() + (static_cast<size_t>(ord) * n_angles + p) * q_rhs;
                    std::copy_n(row + ord * q_rhs, q_rhs, dst);
                }
            }
        }, 1);
    }

    // Sum / Wynn-epsilon Pade across orders and contract polarization
    int l_c = init_state.l_core;
    int n_mi = 2 * l_c + 1;
    std::vector<int8_t> dip_p;
    std::vector<double> dip_g;
    if (!use_cartesian_pol) {
        dip_p.assign(static_cast<size_t>(n_mi) * q_rhs, 99);
        dip_g.assign(static_cast<size_t>(n_mi) * q_rhs, 0.0);
        double pref = std::sqrt(FOUR_PI / 3.0);
        for (int im = 0; im < n_mi; ++im) {
            int m_i = im - l_c;
            for (int ku = 0; ku < q_rhs; ++ku) {
                int lf = 0, mf = 0;
                dipole_col_to_lm(l_c, ku, lf, mf);
                int pv = mf - m_i;
                if (pv >= -1 && pv <= 1) {
                    dip_p[static_cast<size_t>(im) * q_rhs + ku] = static_cast<int8_t>(pv);
                    dip_g[static_cast<size_t>(im) * q_rhs + ku] = pref * math::gaunt_coeff(lf, mf, l_c, m_i, 1, pv);
                }
            }
        }
    }

    size_t ord_stride = static_cast<size_t>(n_angles) * q_rhs;
    const int extrap_mode = prop_cfg.edgedp_extrap_mode;
    const bool use_vec_extrap = (extrap_mode == 2 || extrap_mode == 3) && n_orders >= 4;
    const bool use_scalar_wynn = (extrap_mode == 1) || (extrap_mode == 0 && prop_cfg.edgedp_wynn_pade);

    // Shared-denominator vector MPE (mode 2) or RRE (mode 3) across all valid detector amplitudes
    // eliminates Froissart doublets vs independent scalar Wynn-epsilon extrapolation (Sidi 1988, 2017).
    std::vector<c64> vec_extrap_ms;
    std::vector<int> angle_vec_slot;
    bool vec_extrap_ok = false;
    if (use_vec_extrap) {
        angle_vec_slot.assign(n_angles, -1);
        int n_valid = 0;
        for (int p = 0; p < n_angles; ++p) {
            if (valid[p]) angle_vec_slot[p] = n_valid++;
        }
        int vec_len = n_valid * q_rhs;
        int n_ms_terms = n_orders - 1; // Keep direct wave f^(0) outside extrapolation (matches skip_init=1)
        if (vec_len > 0 && n_ms_terms >= 3) {
            std::vector<c64> seq_mat(static_cast<size_t>(n_ms_terms) * vec_len, c64(0.0, 0.0));
            for (int p = 0; p < n_angles; ++p) {
                int slot = angle_vec_slot[p];
                if (slot < 0) continue;
                for (int ku = 0; ku < q_rhs; ++ku) {
                    const c64* base = result.order_amps.data() + static_cast<size_t>(p) * q_rhs + ku;
                    c64 acc(0.0, 0.0);
                    int col = slot * q_rhs + ku;
                    for (int k = 0; k < n_ms_terms; ++k) {
                        acc += base[static_cast<size_t>(k + 1) * ord_stride];
                        seq_mat[static_cast<size_t>(k) * vec_len + col] = acc;
                    }
                }
            }
            vec_extrap_ok = edgedp_extrapolate_mpe_rre(
                seq_mat.data(), n_ms_terms, vec_len, extrap_mode, vec_extrap_ms);
        }
    }

    parallel_for(0, n_angles, [&](int p) {
        if (!valid[p]) return;
        std::vector<c64> psi(q_rhs), psi0(q_rhs), seq(n_orders);
        for (int ku = 0; ku < q_rhs; ++ku) {
            const c64* base = result.order_amps.data() + static_cast<size_t>(p) * q_rhs + ku;
            psi0[ku] = base[0];
            if (vec_extrap_ok) {
                int col = angle_vec_slot[p] * q_rhs + ku;
                psi[ku] = base[0] + vec_extrap_ms[col];
            } else if (use_scalar_wynn) {
                for (int ord = 0; ord < n_orders; ++ord) seq[ord] = base[static_cast<size_t>(ord) * ord_stride];
                psi[ku] = wynn_epsilon_resum(seq.data(), n_orders, 1);
            } else {
                c64 acc(0.0, 0.0);
                for (int ord = 0; ord < n_orders; ++ord) acc += base[static_cast<size_t>(ord) * ord_stride];
                psi[ku] = acc;
            }
        }
        if (post_cfg.store_detector_amps) {
            std::copy_n(psi.data(), q_rhs, result.post.detector_amps.data() + static_cast<size_t>(p) * q_rhs);
        }

        double th_rad = grid.theta_ext_deg[p] * DEG2RAD;
        double ph_rad = grid.phi_ext_deg[p] * DEG2RAD;
        c64 eps1[3], eps2[3];
        int n_pol = 1;
        compute_polarization_vectors(post_cfg, th_rad, ph_rad, eps1, eps2, n_pol);

        double s_I = 0.0, s_I0 = 0.0;
        if (use_cartesian_pol) {
            for (int ip = 0; ip < n_pol; ++ip) {
                const c64* eps = (ip == 0) ? eps1 : eps2;
                c64 a = eps[0] * psi[0] + eps[1] * psi[1] + eps[2] * psi[2];
                c64 a0 = eps[0] * psi0[0] + eps[1] * psi0[1] + eps[2] * psi0[2];
                s_I += std::norm(a);
                s_I0 += std::norm(a0);
            }
        } else {
            constexpr double inv_rt2 = 0.70710678118654752440;
            for (int ip = 0; ip < n_pol; ++ip) {
                const c64* eps = (ip == 0) ? eps1 : eps2;
                c64 e_sph[3];
                e_sph[0] = c64(eps[0].real() - eps[1].imag(), eps[0].imag() + eps[1].real()) * inv_rt2;
                e_sph[1] = eps[2];
                e_sph[2] = c64(-eps[0].real() - eps[1].imag(), -eps[0].imag() + eps[1].real()) * inv_rt2;
                for (int im = 0; im < n_mi; ++im) {
                    c64 a_tot(0.0, 0.0), a_dir(0.0, 0.0);
                    size_t base = static_cast<size_t>(im) * q_rhs;
                    for (int ku = 0; ku < q_rhs; ++ku) {
                        int pv = dip_p[base + ku];
                        double gp = dip_g[base + ku];
                        if (pv >= -1 && pv <= 1 && gp != 0.0) {
                            c64 w = e_sph[pv + 1] * gp;
                            a_tot += w * psi[ku];
                            a_dir += w * psi0[ku];
                        }
                    }
                    s_I += std::norm(a_tot);
                    s_I0 += std::norm(a_dir);
                }
            }
        }
        double I_val = s_I / static_cast<double>(n_pol);
        double I0_val = s_I0 / static_cast<double>(n_pol);
        result.post.intensity[p] = I_val;
        result.post.intensity_direct[p] = I0_val;
        result.post.chi[p] = (I0_val > 1e-300) ? ((I_val - I0_val) / I0_val) : 0.0;
    }, 8);

    // Optional Gaussian cone blur
    if (post_cfg.cone_sigma_deg > 0.0 && n_angles > 1) {
        double sig_r = post_cfg.cone_sigma_deg * DEG2RAD;
        double inv_2sig2 = 0.5 / (sig_r * sig_r);
        double max_gam = std::min(PI, 5.0 * sig_r);
        double cos_cut = std::cos(max_gam);
        double chord_cut = 2.0 * std::sin(0.5 * max_gam);
        std::vector<double> ux(n_angles), uy(n_angles), uz(n_angles);
        for (int i = 0; i < n_angles; ++i) {
            double th = grid.theta_ext_deg[i] * DEG2RAD, ph = grid.phi_ext_deg[i] * DEG2RAD;
            ux[i] = std::sin(th) * std::cos(ph);
            uy[i] = std::sin(th) * std::sin(ph);
            uz[i] = std::cos(th);
        }
        std::vector<double> Ism(n_angles, 0.0), I0sm(n_angles, 0.0);
        parallel_for(0, n_angles, [&](int i) {
            if (!valid[i]) return;
            double ws = 0.0, is = 0.0, i0s = 0.0;
            for (int j = 0; j < n_angles; ++j) {
                if (!valid[j] || std::abs(uz[i] - uz[j]) > chord_cut) continue;
                double dot = ux[i] * ux[j] + uy[i] * uy[j] + uz[i] * uz[j];
                if (dot < cos_cut) continue;
                double w = std::exp(-std::pow(std::acos(std::min(1.0, dot)), 2) * inv_2sig2);
                ws += w;
                is += w * result.post.intensity[j];
                i0s += w * result.post.intensity_direct[j];
            }
            if (ws > 0.0) { Ism[i] = is / ws; I0sm[i] = i0s / ws; }
        }, 16);
        result.post.intensity.swap(Ism);
        result.post.intensity_direct.swap(I0sm);
        for (int i = 0; i < n_angles; ++i) {
            result.post.chi[i] = (valid[i] && result.post.intensity_direct[i] > 1e-300)
                                     ? ((result.post.intensity[i] - result.post.intensity_direct[i]) /
                                        result.post.intensity_direct[i])
                                     : 0.0;
        }
    }

    if (post_cfg.store_per_emitter && !coherent) {
        result.post.per_emitter_intensity = result.post.intensity;
    }

    double post_ms = elapsed_ms(t0_post);
    result.timings.propagator_build_ms = prop_ms;
    result.timings.solve_ms = solve_ms;
    result.timings.post_ms = post_ms;
    result.timings.total_ms = elapsed_ms(t0_total);
    result.timings.iterations = n_orders;
    result.timings.host_rss_mib = current_host_rss_mib();
    result.timings.method_used = "EdgeDP";
    result.timings.formulation_used = "Forward";
    result.timings.propagator_used = "EdgeDP";
    for (int d = 0; d < n_angles; ++d) {
        if (!std::isfinite(result.post.intensity[d]) ||
            !std::isfinite(result.post.intensity_direct[d]) ||
            !std::isfinite(result.post.chi[d])) {
            throw std::runtime_error("run_edgedp: non-finite post output");
        }
    }
    result.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
    result.post.timings = result.timings;
    return result;
}

} // namespace korringa
