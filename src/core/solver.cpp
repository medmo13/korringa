/**
 * @file solver.cpp
 * @brief Multi-gear variable-block multiple-scattering linear solvers for korringa:
 *        Forward (I - T G^0) C = C^0, exact algebraic Helmholtz Reciprocity
 *        (I - (G^0)^T T) W = P, coherent multi-center LCAO/Wannier initial states,
 *        mixed-precision restarted FGMRES + batched SIMD-planar CGS2, regime
 *        preconditioners (P3_ord2 & P2_core), OpenMP/LAPACK Dense LU with dynamic
 *        BLAS thread guard, Optical-Theorem Convergent Born Series (P-CBS),
 *        Damped-Helmholtz FMM dispatch, ErrorCertificate, and run_ped_scan.
 *
 * Dual Algebraic Equivalence (Pendry 1976; Barton & Shirley 1985):
 *   For detector functional p_d and initial-state source c^0:
 *     psi(k_d) = p_d^T (I - T G^0)^{-1} c^0 == (c^0)^T (I - (G^0)^T T)^{-1} p_d
 *   Formulation::Auto selects Reciprocity when M_det < N_emit * q_rhs, and Forward
 *   otherwise, solving Reciprocity columns in cache-optimal column batches.
 *
 * References:
 *   - J. Korringa, Physica 13, 392 (1947); W. Kohn & N. Rostoker, PR 94, 1111 (1954)
 *   - J. B. Pendry, Surf. Sci. 57, 679 (1976); J. J. Barton & D. A. Shirley, PRB 32, 1892 (1985)
 *   - J. Cohen and U. Fano, Phys. Rev. 150, 30 (1966) [two-center orbital interference]
 *   - Y. Saad, SIAM J. Sci. Comput. 14, 461 (1993) [Flexible GMRES]
 *   - L. Giraud, J. Langou, and M. Rozloznik, Comput. Math. Appl. 50, 1069 (2005) [CGS2]
 *   - G. Osnabrugge et al., J. Comput. Phys. 322, 113 (2016) [Optical-Theorem CBS]
 *   - L. Greengard & J. Huang, JCP 180, 642 (2002); H. Cheng et al., JCP 216, 300 (2006)
 *   - J. J. Rehr & R. C. Albers, PRB 41, 8139 (1990); P. Wynn (1956)
 */

#include "korringa/solver.hpp"
#include "korringa/solvers_ext.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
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

namespace {

// ============================================================================
// Dynamic x86-64 BLAS Thread Guard (prevents hybrid P+E core spin contention)
// ============================================================================
class DenseLuBlasThreadGuard {
public:
    explicit DenseLuBlasThreadGuard(int matrix_dim) noexcept {
        if (std::getenv("OPENBLAS_NUM_THREADS") != nullptr ||
            std::getenv("MKL_NUM_THREADS") != nullptr ||
            std::getenv("BLIS_NUM_THREADS") != nullptr) {
            return;
        }
        saved_ = query_blas_threads();
        int max_t = effective_num_threads();
        // On hybrid x86-64 CPUs (e.g. 6P+8E), capping dense LU to P-core concurrency
        // eliminates E-core synchronization stalls in zgetrf_/cgetrf_.
        int target = (matrix_dim < 384)
                         ? 1
                         : ((matrix_dim < 3000) ? std::min(4, max_t) : std::min(8, max_t));
        set_blas_num_threads(std::max(1, target));
        active_ = true;
    }

    ~DenseLuBlasThreadGuard() noexcept {
        if (!active_) return;
        int ob = (saved_.has_openblas && saved_.openblas_threads > 0) ? saved_.openblas_threads : 0;
        int mk = (saved_.has_mkl && saved_.mkl_threads > 0) ? saved_.mkl_threads : 0;
        int bl = (saved_.has_blis && saved_.blis_threads > 0) ? saved_.blis_threads : 0;
        int restore = std::max({1, ob, mk, bl});
        set_blas_num_threads(restore);
    }

    DenseLuBlasThreadGuard(const DenseLuBlasThreadGuard&) = delete;
    DenseLuBlasThreadGuard& operator=(const DenseLuBlasThreadGuard&) = delete;

private:
    BlasThreadStatus saved_{};
    bool active_ = false;
};

struct StageTelemetry {
    std::chrono::steady_clock::time_point t_start;
    double peak_rss_mib = 0.0;
    double peak_vram_mib = 0.0;
    bool track_gpu = false;

    explicit StageTelemetry(bool gpu = false)
        : t_start(std::chrono::steady_clock::now()), track_gpu(gpu) {
        sample();
    }

    void sample() noexcept {
        double rss = std::max(peak_host_rss_mib(), current_host_rss_mib());
        if (rss > peak_rss_mib) peak_rss_mib = rss;
        if (track_gpu && cuda_available()) {
            double v = gpu_vram_used_mib();
            if (v > peak_vram_mib) peak_vram_mib = v;
        }
    }

    double elapsed_ms() const noexcept {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t_start)
            .count();
    }
};

// ============================================================================
// Variable-Block Layout, T-Matrix Diagonal, & ErrorCertificate Helpers
// ============================================================================
struct AtomLayout {
    int n_atoms = 0;
    int n_dim = 0;
    std::vector<int> atom_lmax;
    std::vector<int> atom_offset;
};

AtomLayout resolve_atom_layout(const ClusterSpec& cluster, const RTRPlan& plan) {
    AtomLayout lay;
    lay.n_atoms = cluster.n_atoms();
    if (plan.n_atoms == lay.n_atoms &&
        static_cast<int>(plan.atom_lmax.size()) == lay.n_atoms &&
        static_cast<int>(plan.atom_offset.size()) == lay.n_atoms + 1 &&
        plan.n_dim == plan.atom_offset[lay.n_atoms]) {
        lay.atom_lmax = plan.atom_lmax;
        lay.atom_offset = plan.atom_offset;
        lay.n_dim = plan.n_dim;
    } else {
        lay.atom_lmax.resize(lay.n_atoms);
        for (int a = 0; a < lay.n_atoms; ++a) {
            lay.atom_lmax[a] = cluster.atom_lmax(a);
        }
        lay.atom_offset = cluster.atom_offsets();
        lay.n_dim = lay.n_atoms > 0 ? lay.atom_offset[lay.n_atoms] : 0;
    }
    return lay;
}

void validate_tmat_finite(const ClusterSpec& cluster,
                          const AtomLayout& lay,
                          const TMatrixTable& tmat,
                          int energy_idx,
                          bool thermal) {
    validate_tmatrix_norm_mode(tmat.norm_mode);
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("build_t_diag: energy_idx out of range");
    }
    int n_at = std::min(lay.n_atoms, cluster.n_atoms());
    for (int a = 0; a < n_at; ++a) {
        int l_lim = std::min(lay.atom_lmax[a], tmat.l_max);
        for (int l = 0; l <= l_lim; ++l) {
            c64 tl = tmat.t_for_atom(energy_idx, a, l, thermal);
            if (!std::isfinite(tl.real()) || !std::isfinite(tl.imag())) {
                throw std::invalid_argument(
                    "build_t_diag: non-finite T-matrix entry at energy_idx=" +
                    std::to_string(energy_idx) + ", atom=" + std::to_string(a) +
                    ", l=" + std::to_string(l));
            }
        }
    }
}

void validate_solver_output_finite(const SolverOutput& out, const char* context) {
    for (size_t i = 0; i < out.C_total.size(); ++i) {
        if (!std::isfinite(out.C_total[i].real()) || !std::isfinite(out.C_total[i].imag())) {
            throw std::runtime_error(std::string(context) + ": non-finite entry in C_total");
        }
    }
    for (size_t i = 0; i < out.C_direct.size(); ++i) {
        if (!std::isfinite(out.C_direct[i].real()) || !std::isfinite(out.C_direct[i].imag())) {
            throw std::runtime_error(std::string(context) + ": non-finite entry in C_direct");
        }
    }
}

std::vector<c64> build_t_diag(const ClusterSpec& cluster,
                              const AtomLayout& lay,
                              const TMatrixTable& tmat,
                              int energy_idx,
                              bool thermal) {
    validate_tmat_finite(cluster, lay, tmat, energy_idx, thermal);
    std::vector<c64> t_diag(static_cast<size_t>(lay.n_dim), c64(0.0, 0.0));
    int n_at = std::min(lay.n_atoms, cluster.n_atoms());
    for (int a = 0; a < n_at; ++a) {
        int l_lim = std::min(lay.atom_lmax[a], tmat.l_max);
        int base = lay.atom_offset[a];
        for (int l = 0; l <= l_lim; ++l) {
            c64 tl = tmat.t_for_atom(energy_idx, a, l, thermal);
            for (int m = -l; m <= l; ++m) {
                t_diag[base + lm_to_L(l, m)] = tl;
            }
        }
    }
    return t_diag;
}

ErrorCertificate compute_error_certificate(const ClusterSpec& cluster,
                                           const AtomLayout& lay,
                                           const TMatrixTable& tmat,
                                           int energy_idx,
                                           const RTRPlan& plan,
                                           const FmmPlan* fmm_plan,
                                           double krylov_rel_residual,
                                           double est_rho = 0.0) {
    ErrorCertificate cert{};
    cert.krylov_rel_residual = krylov_rel_residual;

    int lmin = (lay.n_atoms > 0) ? std::numeric_limits<int>::max() : 0;
    int lmax = 0;
    double n_uni = 0.0;
    for (int a = 0; a < lay.n_atoms; ++a) {
        int la = lay.atom_lmax[a];
        if (la < lmin) lmin = la;
        if (la > lmax) lmax = la;
        n_uni += static_cast<double>(n_channels(cluster.l_max));
    }
    cert.lmax_min_used = (lay.n_atoms > 0) ? lmin : 0;
    cert.lmax_max_used = lmax;
    cert.dof_compression_ratio =
        (plan.dof_compression_ratio > 0.0 && plan.n_atoms == lay.n_atoms)
            ? plan.dof_compression_ratio
            : ((lay.n_dim > 0) ? (n_uni / static_cast<double>(lay.n_dim)) : 1.0);

    double max_tail = 0.0;
    if (!tmat.tail_t_norm.empty() && lay.n_atoms > 0) {
        if (static_cast<int>(tmat.tail_t_norm.size()) == lay.n_atoms) {
            for (int a = 0; a < lay.n_atoms; ++a) {
                max_tail = std::max(max_tail, tmat.tail_t_norm[a]);
            }
        } else {
            size_t base = static_cast<size_t>(energy_idx) * lay.n_atoms;
            if (base + lay.n_atoms <= tmat.tail_t_norm.size()) {
                for (int a = 0; a < lay.n_atoms; ++a) {
                    max_tail = std::max(max_tail, tmat.tail_t_norm[base + a]);
                }
            }
        }
    }
    cert.lmax_truncation_bound = max_tail;
    cert.fmm_multipole_bound = (fmm_plan != nullptr) ? fmm_plan->multipole_error_bound : 0.0;
    const double rho_clamped = std::clamp(std::isfinite(est_rho) ? est_rho : 0.0, 0.0, 0.95);
    const double resolvent_gain = 1.0 / std::max(0.05, 1.0 - rho_clamped);
    // Factor of 2 converts relative wave-amplitude perturbation to quadratic intensity perturbation.
    cert.total_estimated_bound =
        2.0 * resolvent_gain *
        (cert.krylov_rel_residual + cert.lmax_truncation_bound + cert.fmm_multipole_bound);
    return cert;
}

std::string method_to_string(SolverMethod m) {
    switch (m) {
        case SolverMethod::Auto: return "Auto";
        case SolverMethod::SingleScattering: return "SS";
        case SolverMethod::DenseLU: return "DenseLU";
        case SolverMethod::DenseLU_FP16: return "DenseLU_FP16";
        case SolverMethod::FGMRES_P3_Ord2: return "FGMRES_P3_Ord2";
        case SolverMethod::FGMRES_P2_Core: return "FGMRES_P2_Core";
        case SolverMethod::CBS: return "CBS";
        case SolverMethod::EdgeDP: return "EdgeDP";
        case SolverMethod::SymLDL: return "SymLDL";
        case SolverMethod::COCG: return "COCG";
        case SolverMethod::BiCGSTAB_Tree: return "BiCGSTAB_Tree";
        case SolverMethod::FGMRES_Tree: return "FGMRES_Tree";
        case SolverMethod::FGMRES_PMultigrid: return "FGMRES_PMultigrid";
        case SolverMethod::OutwardSweep: return "OutwardSweep";
        case SolverMethod::FGMRES_Sweep: return "FGMRES_Sweep";
        case SolverMethod::RenormSeries_Omega: return "RenormSeries_Omega";
        case SolverMethod::EdgeDP_DAG: return "EdgeDP_DAG";
        case SolverMethod::Block_PCOCR: return "Block_PCOCR";
        case SolverMethod::Block_PCOCR_StarTree: return "Block_PCOCR_StarTree";
        case SolverMethod::Tree_Cheb4_RRE: return "Tree_Cheb4_RRE";
        default: return "Unknown";
    }
}

std::string precision_to_string(PrecisionMode p) {
    switch (p) {
        case PrecisionMode::FP64: return "FP64";
        case PrecisionMode::FP32: return "FP32";
        case PrecisionMode::MixedFP32_FP64: return "MixedFP32_FP64";
        case PrecisionMode::FP16_FP64: return "FP16_FP64";
        default: return "unknown";
    }
}

std::string propagator_name(const RTRPlan& plan, const FmmPlan* fmm_plan) {
    if (fmm_plan != nullptr) return "FmmOctree";
    if (!plan.bond_shells.empty()) return "ShellGEMM";
    return "PairRTR";
}

bool resolve_use_gpu(DeviceMode mode, int n_dim) {
    bool compiled = cuda_compiled();
    bool avail = compiled && cuda_available();
    if (mode == DeviceMode::CPU) return false;
    if (mode == DeviceMode::GPU) {
        if (!avail) {
            throw std::runtime_error("DeviceMode::GPU requested, but CUDA backend is unavailable");
        }
        return true;
    }
    return avail && (n_dim >= 128);
}

// ============================================================================
// Unified Matrix-Free Propagator Dispatch (RTR / ShellGEMM / FMM / GPU hook)
// ============================================================================
void apply_prop_f64(const RTRPlan& plan,
                    const FmmPlan* fmm_plan,
                    DeviceMode dev,
                    const c64* X,
                    c64* Y,
                    int q,
                    bool transpose) {
    if (fmm_plan != nullptr) {
        apply_g0_fmm(*fmm_plan, X, Y, q, transpose, false);
        return;
    }
    // Ampere workstation GPUs have 1:64 FP64:FP32 throughput; on DeviceMode::Auto,
    // multi-threaded CPU FP64 RTR avoids PCIe roundtrips and outperforms gpu_host64.
    if (dev == DeviceMode::GPU && resolve_use_gpu(dev, plan.n_dim)) {
        const CudaBackendOps* ops = get_cuda_backend();
        if (ops && ops->apply_g0_host_f64 && ops->apply_g0_host_f64(plan, X, Y, q, transpose, false)) {
            return;
        }
    }
    apply_g0_cpu_f64(plan, X, Y, q, transpose, false);
}

void apply_prop_f32(const RTRPlan& plan,
                    const FmmPlan* fmm_plan,
                    DeviceMode dev,
                    const c32* X,
                    c32* Y,
                    int q,
                    bool transpose) {
    if (fmm_plan != nullptr) {
        apply_g0_fmm_f32(*fmm_plan, X, Y, q, transpose, false);
        return;
    }
    if (resolve_use_gpu(dev, plan.n_dim)) {
        const CudaBackendOps* ops = get_cuda_backend();
        if (ops && ops->apply_g0_host_f32 && ops->apply_g0_host_f32(plan, X, Y, q, transpose, false)) {
            return;
        }
    }
    apply_g0_cpu_f32(plan, X, Y, q, transpose, false);
}

template <typename T>
void apply_prop_planar(const RTRPlan& plan,
                       const FmmPlan* fmm_plan,
                       DeviceMode dev,
                       ConstPlanarView<T> X,
                       PlanarView<T> Y,
                       bool transpose,
                       std::vector<std::complex<T>>& scratch_in,
                       std::vector<std::complex<T>>& scratch_out) {
    const int n_dim = X.rows;
    const int q = X.cols;
    bool use_gpu = std::is_same_v<T, double>
                       ? (dev == DeviceMode::GPU && resolve_use_gpu(dev, n_dim))
                       : resolve_use_gpu(dev, n_dim);
    if (fmm_plan == nullptr && !use_gpu) {
        if constexpr (std::is_same_v<T, double>) {
            apply_g0_planar_f64(plan, X, Y, transpose, false);
        } else {
            apply_g0_planar_f32(plan, X, Y, transpose, false);
        }
        return;
    }

    size_t sz = static_cast<size_t>(n_dim) * q;
    scratch_in.resize(sz);
    scratch_out.resize(sz);
    if constexpr (std::is_same_v<T, double>) {
        unpack_planar_to_interleaved_f64(X, scratch_in.data());
        apply_prop_f64(plan, fmm_plan, dev, scratch_in.data(), scratch_out.data(), q, transpose);
        pack_interleaved_to_planar_f64(scratch_out.data(), n_dim, q, Y);
    } else {
        unpack_planar_to_interleaved_f32(X, scratch_in.data());
        apply_prop_f32(plan, fmm_plan, dev, scratch_in.data(), scratch_out.data(), q, transpose);
        pack_interleaved_to_planar_f32(scratch_out.data(), n_dim, q, Y);
    }
}

void apply_prop_near_f32(const RTRPlan& plan,
                         const FmmPlan* fmm_plan,
                         const c32* X,
                         c32* Y,
                         int q,
                         bool transpose) {
    const RTRPlan& near_ref =
        (fmm_plan != nullptr && fmm_plan->near_plan != nullptr) ? *fmm_plan->near_plan : plan;
    apply_g0_near_cpu_f32(near_ref, X, Y, q, transpose, false);
}

// ============================================================================
// Outer FP64 Operator & Residual Evaluators (Interleaved [n_dim x q])
// ============================================================================
void eval_outer_residual_f64(const RTRPlan& plan,
                             const FmmPlan* fmm_plan,
                             DeviceMode dev,
                             const std::vector<c64>& t_diag,
                             int N,
                             int q,
                             bool transpose,
                             const c64* B_row,
                             const c64* X_row,
                             c64* R_row,
                             std::vector<c64>& tmp1,
                             std::vector<c64>& tmp2) {
    size_t sz = static_cast<size_t>(N) * q;
    tmp1.resize(sz);
    tmp2.resize(sz);
    if (!transpose) {
        // Forward: R = B - (X - T * G0 * X)
        apply_prop_f64(plan, fmm_plan, dev, X_row, tmp1.data(), q, false);
        parallel_for(0, N, [&](int r) {
            c64 td = t_diag[r];
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) {
                R_row[base + c] = B_row[base + c] - (X_row[base + c] - td * tmp1[base + c]);
            }
        }, 256);
    } else {
        // Reciprocity: R = B - (X - (G0)^T * T * X)
        parallel_for(0, N, [&](int r) {
            c64 td = t_diag[r];
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) {
                tmp1[base + c] = td * X_row[base + c];
            }
        }, 256);
        apply_prop_f64(plan, fmm_plan, dev, tmp1.data(), tmp2.data(), q, true);
        parallel_for(0, N, [&](int r) {
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) {
                R_row[base + c] = B_row[base + c] - (X_row[base + c] - tmp2[base + c]);
            }
        }, 256);
    }
}

double frob_norm_f64(const c64* data, size_t len) noexcept {
    if (len < 16384) {
        double s = 0.0;
        for (size_t i = 0; i < len; ++i) s += std::norm(data[i]);
        return std::sqrt(s);
    }
    int nt = std::min(effective_num_threads(), static_cast<int>(len / 4096));
    if (nt <= 1) {
        double s = 0.0;
        for (size_t i = 0; i < len; ++i) s += std::norm(data[i]);
        return std::sqrt(s);
    }
    std::vector<double> partial(nt, 0.0);
    parallel_for(0, nt, [&](int tid) {
        size_t i0 = (len * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
        size_t i1 = (len * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
        double ls = 0.0;
        for (size_t i = i0; i < i1; ++i) ls += std::norm(data[i]);
        partial[tid] = ls;
    }, 1);
    double s = 0.0;
    for (double v : partial) s += v;
    return std::sqrt(s);
}

void compute_col_norms_rowmajor_f64(int N, int q, const c64* M, std::vector<double>& norms) {
    norms.assign(q, 0.0);
    if (static_cast<size_t>(N) * q < 16384) {
        for (int r = 0; r < N; ++r) {
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) norms[c] += std::norm(M[base + c]);
        }
        for (int c = 0; c < q; ++c) norms[c] = std::sqrt(norms[c]);
        return;
    }
    int nt = std::min(effective_num_threads(), std::max(1, N / 256));
    std::vector<double> partial(static_cast<size_t>(nt) * q, 0.0);
    parallel_for(0, nt, [&](int tid) {
        int r0 = (N * tid) / nt;
        int r1 = (N * (tid + 1)) / nt;
        double* dst = partial.data() + static_cast<size_t>(tid) * q;
        for (int r = r0; r < r1; ++r) {
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) dst[c] += std::norm(M[base + c]);
        }
    }, 1);
    for (int tid = 0; tid < nt; ++tid) {
        const double* src = partial.data() + static_cast<size_t>(tid) * q;
        for (int c = 0; c < q; ++c) norms[c] += src[c];
    }
    for (int c = 0; c < q; ++c) norms[c] = std::sqrt(norms[c]);
}

void transpose_row_to_col_f64(int N, int q, const c64* src_row, c64* dst_col) {
    parallel_for(0, N, [&](int r) {
        size_t row_off = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            dst_col[static_cast<size_t>(c) * N + r] = src_row[row_off + c];
        }
    }, 256);
}

void transpose_col_to_row_f64(int N, int q, const c64* src_col, c64* dst_row) {
    parallel_for(0, N, [&](int r) {
        size_t row_off = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            dst_row[row_off + c] = src_col[static_cast<size_t>(c) * N + r];
        }
    }, 256);
}

void transpose_row_f64_to_col_f32(int N, int q, const c64* src_row, c32* dst_col, double scale) {
    parallel_for(0, N, [&](int r) {
        size_t row_off = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            c64 v = src_row[row_off + c] * scale;
            dst_col[static_cast<size_t>(c) * N + r] =
                c32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
        }
    }, 256);
}

void transpose_col_f32_to_row_f64_accum(int N, int q, const c32* src_col, c64* dst_row,
                                        double scale, bool accum) {
    parallel_for(0, N, [&](int r) {
        size_t row_off = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            c32 v = src_col[static_cast<size_t>(c) * N + r];
            c64 add(static_cast<double>(v.real()) * scale, static_cast<double>(v.imag()) * scale);
            if (accum) {
                dst_row[row_off + c] += add;
            } else {
                dst_row[row_off + c] = add;
            }
        }
    }, 256);
}

// ============================================================================
// Single Scattering (0-iteration) Solver
// ============================================================================
SolverOutput solve_ss_core(const ClusterSpec& cluster,
                           const AtomLayout& lay,
                           const RTRPlan& plan,
                           const FmmPlan* fmm_plan,
                           const std::vector<c64>& t_diag,
                           const c64* B_row,
                           int q,
                           bool is_reciprocity,
                           const SolverConfig& cfg,
                           StageTelemetry& tel) {
    int N = lay.n_dim;
    size_t sz = static_cast<size_t>(N) * q;

    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = N;
    out.q_rhs = q;
    out.formulation_used = is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row, B_row + sz);
    out.C_total.resize(sz);

    if (!is_reciprocity) {
        // Forward: C = C0 + T * G0 * C0
        if (cfg.precision == PrecisionMode::FP32) {
            std::vector<c32> B32(sz), G032(sz);
            parallel_for(0, N, [&](int r) {
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    B32[base + c] = c32(static_cast<float>(B_row[base + c].real()),
                                        static_cast<float>(B_row[base + c].imag()));
                }
            }, 256);
            apply_prop_f32(plan, fmm_plan, cfg.device, B32.data(), G032.data(), q, false);
            parallel_for(0, N, [&](int r) {
                c64 td = t_diag[r];
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    c64 g0(G032[base + c].real(), G032[base + c].imag());
                    out.C_total[base + c] = B_row[base + c] + td * g0;
                }
            }, 256);
        } else {
            std::vector<c64> G064(sz);
            apply_prop_f64(plan, fmm_plan, cfg.device, B_row, G064.data(), q, false);
            parallel_for(0, N, [&](int r) {
                c64 td = t_diag[r];
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    out.C_total[base + c] = B_row[base + c] + td * G064[base + c];
                }
            }, 256);
        }
    } else {
        // Reciprocity: W = P + (G0)^T * (T * P)
        if (cfg.precision == PrecisionMode::FP32) {
            std::vector<c32> TP32(sz), G0T32(sz);
            parallel_for(0, N, [&](int r) {
                c64 td = t_diag[r];
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    c64 v = td * B_row[base + c];
                    TP32[base + c] = c32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
                }
            }, 256);
            apply_prop_f32(plan, fmm_plan, cfg.device, TP32.data(), G0T32.data(), q, true);
            parallel_for(0, N, [&](int r) {
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    c64 g0t(G0T32[base + c].real(), G0T32[base + c].imag());
                    out.C_total[base + c] = B_row[base + c] + g0t;
                }
            }, 256);
        } else {
            std::vector<c64> TP64(sz), G0T64(sz);
            parallel_for(0, N, [&](int r) {
                c64 td = t_diag[r];
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) TP64[base + c] = td * B_row[base + c];
            }, 256);
            apply_prop_f64(plan, fmm_plan, cfg.device, TP64.data(), G0T64.data(), q, true);
            parallel_for(0, N, [&](int r) {
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) out.C_total[base + c] = B_row[base + c] + G0T64[base + c];
            }, 256);
        }
    }

    (void)cluster;
    tel.sample();
    out.timings.iterations = 0;
    out.timings.restart_cycles = 0;
    out.timings.final_rel_residual = 0.0;
    out.timings.solve_ms = tel.elapsed_ms();
    out.timings.total_ms = out.timings.solve_ms;
    out.timings.host_rss_mib = tel.peak_rss_mib;
    out.timings.gpu_vram_mib = tel.peak_vram_mib;
    out.timings.method_used = "SS";
    out.timings.device_used = "CPU";
    out.timings.precision_used = "FP64";
    return out;
}

// ============================================================================
// Dense LU Solver (LAPACK zgetrf/zgetrs & cgetrf/cgetrs + FP64 Refinement)
// ============================================================================
SolverOutput solve_dense_lu_core(const AtomLayout& lay,
                                 const RTRPlan& plan,
                                 const FmmPlan* fmm_plan,
                                 const std::vector<c64>& t_diag,
                                 const c64* B_row,
                                 int q,
                                 bool is_reciprocity,
                                 const SolverConfig& cfg,
                                 StageTelemetry& tel) {
    int N = lay.n_dim;
    size_t sz = static_cast<size_t>(N) * q;
    DenseLuBlasThreadGuard blas_guard(N);

    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = N;
    out.q_rhs = q;
    out.formulation_used = is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row, B_row + sz);

    if (N == 0 || q == 0) {
        out.C_total = out.C_direct;
        return out;
    }

    // Assemble system matrix on RTRPlan (Forward: I - T G^0; Reciprocity: I - (G^0)^T T)
    const RTRPlan& sys_plan =
        (fmm_plan != nullptr && fmm_plan->near_plan != nullptr && plan.n_atoms != lay.n_atoms)
            ? *fmm_plan->near_plan
            : plan;
    std::vector<c64> A_col(static_cast<size_t>(N) * N);
    assemble_system_matrix_cpu_f64(sys_plan, t_diag.data(), A_col.data(), is_reciprocity);
    tel.sample();

    std::vector<int> ipiv(N);
    int info = 0;
    char trans_n = 'N';
    std::vector<c64> X_scaled(sz, c64(0.0, 0.0));
    std::vector<c64> R_scaled(sz), tmp1, tmp2;

    // Subnormal-safe per-column componentwise scaling: scale = max(max|re|, max|im|)
    std::vector<double> col_scale(q, 0.0);
    for (int r = 0; r < N; ++r) {
        const c64* row = B_row + static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            double re = row[c].real();
            double im = row[c].imag();
            if (!std::isfinite(re) || !std::isfinite(im)) {
                throw std::invalid_argument("solve_dense_lu_core: non-finite RHS entry");
            }
            double ar = std::abs(re);
            double ai = std::abs(im);
            if (ar > col_scale[c]) col_scale[c] = ar;
            if (ai > col_scale[c]) col_scale[c] = ai;
        }
    }
    std::vector<c64> B_scaled(sz, c64(0.0, 0.0));
    parallel_for(0, N, [&](int r) {
        size_t row_off = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            double sc = col_scale[c];
            if (sc > 0.0) {
                B_scaled[row_off + c] =
                    c64(B_row[row_off + c].real() / sc, B_row[row_off + c].imag() / sc);
            }
        }
    }, 256);

    double b_norm = frob_norm_f64(B_scaled.data(), sz);
    double rel_res = 0.0;
    int ref_steps = 0;

    bool use_f32_lu = (cfg.precision == PrecisionMode::FP32 ||
                       cfg.precision == PrecisionMode::MixedFP32_FP64 ||
                       cfg.precision == PrecisionMode::FP16_FP64);

    if (use_f32_lu) {
        std::vector<double> lambda(N, 1.0);
        if (cfg.use_diagonal_balancing) {
            std::vector<double> r_max(N, 0.0);
            for (int col = 0; col < N; ++col) {
                size_t off = static_cast<size_t>(col) * N;
                double c_max = 0.0;
                for (int row = 0; row < N; ++row) {
                    double av = std::abs(A_col[off + row]);
                    if (av > c_max) c_max = av;
                    if (av > r_max[row]) r_max[row] = av;
                }
                if (c_max > r_max[col]) r_max[col] = c_max;
            }
            for (int i = 0; i < N; ++i) {
                double ri = std::isfinite(r_max[i]) ? std::max(r_max[i], 1e-12) : 1.0;
                lambda[i] = std::clamp(1.0 / std::sqrt(ri), 1e-6, 1e6);
            }
        }

        std::vector<c32> A32(static_cast<size_t>(N) * N);
        if (cfg.use_diagonal_balancing) {
            parallel_for(0, N, [&](int col) {
                size_t off = static_cast<size_t>(col) * N;
                double lj = lambda[col];
                for (int row = 0; row < N; ++row) {
                    const c64 v = A_col[off + row] * (lambda[row] * lj);
                    A32[off + row] = c32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
                }
            }, 16);
        } else {
            parallel_for(0, N, [&](int col) {
                size_t off = static_cast<size_t>(col) * N;
                for (int row = 0; row < N; ++row) {
                    const c64& v = A_col[off + row];
                    A32[off + row] = c32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
                }
            }, 16);
        }
        A_col.clear();
        A_col.shrink_to_fit();

        cgetrf_(&N, &N, A32.data(), &N, ipiv.data(), &info);
        if (info != 0) {
            throw std::runtime_error("LAPACK cgetrf_ failed with info=" + std::to_string(info));
        }

        std::vector<c32> X32_col(sz);
        if (cfg.use_diagonal_balancing) {
            std::vector<double> s0_col(q, 0.0);
            for (int r = 0; r < N; ++r) {
                double lr = lambda[r];
                size_t row_off = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    if (col_scale[c] > 0.0) {
                        s0_col[c] += std::norm(B_scaled[row_off + c] * lr);
                    }
                }
            }
            bool any_s0 = false;
            for (int c = 0; c < q; ++c) {
                s0_col[c] = std::sqrt(s0_col[c]);
                if (s0_col[c] > 0.0 && std::isfinite(s0_col[c])) any_s0 = true;
            }
            if (any_s0) {
                parallel_for(0, N, [&](int r) {
                    double lr = lambda[r];
                    size_t row_off = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) {
                        double sc0 = s0_col[c];
                        if (sc0 > 0.0 && std::isfinite(sc0)) {
                            c64 v = B_scaled[row_off + c] * lr;
                            X32_col[static_cast<size_t>(c) * N + r] =
                                c32(static_cast<float>(v.real() / sc0),
                                    static_cast<float>(v.imag() / sc0));
                        } else {
                            X32_col[static_cast<size_t>(c) * N + r] = c32(0.0f, 0.0f);
                        }
                    }
                }, 256);
                cgetrs_(&trans_n, &N, &q, A32.data(), &N, ipiv.data(), X32_col.data(), &N, &info);
                if (info != 0) {
                    throw std::runtime_error("LAPACK cgetrs_ failed with info=" + std::to_string(info));
                }
                parallel_for(0, N, [&](int r) {
                    double lr = lambda[r];
                    size_t row_off = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) {
                        double sc0 = s0_col[c];
                        if (sc0 > 0.0 && std::isfinite(sc0)) {
                            double fac = lr * sc0;
                            c32 v = X32_col[static_cast<size_t>(c) * N + r];
                            X_scaled[row_off + c] = c64(static_cast<double>(v.real()) * fac,
                                                        static_cast<double>(v.imag()) * fac);
                        }
                    }
                }, 256);
            }
        } else {
            transpose_row_f64_to_col_f32(N, q, B_scaled.data(), X32_col.data(), 1.0);
            cgetrs_(&trans_n, &N, &q, A32.data(), &N, ipiv.data(), X32_col.data(), &N, &info);
            if (info != 0) {
                throw std::runtime_error("LAPACK cgetrs_ failed with info=" + std::to_string(info));
            }
            transpose_col_f32_to_row_f64_accum(N, q, X32_col.data(), X_scaled.data(), 1.0, false);
        }

        eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, q, is_reciprocity,
                                B_scaled.data(), X_scaled.data(), R_scaled.data(), tmp1, tmp2);
        double r_norm = frob_norm_f64(R_scaled.data(), sz);
        rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;

        if (cfg.precision != PrecisionMode::FP32 && cfg.max_refinement_steps > 0) {
            for (int it = 0; it < cfg.max_refinement_steps; ++it) {
                if (rel_res <= cfg.refinement_tol || r_norm == 0.0) break;
                std::vector<double> s_col(q, 0.0);
                for (int r = 0; r < N; ++r) {
                    double lr = cfg.use_diagonal_balancing ? lambda[r] : 1.0;
                    size_t row_off = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) {
                        if (col_scale[c] > 0.0) {
                            s_col[c] += std::norm(R_scaled[row_off + c] * lr);
                        }
                    }
                }
                bool any_s = false;
                for (int c = 0; c < q; ++c) {
                    s_col[c] = std::sqrt(s_col[c]);
                    if (s_col[c] > 0.0 && std::isfinite(s_col[c])) any_s = true;
                }
                if (!any_s) break;

                parallel_for(0, N, [&](int r) {
                    double lr = cfg.use_diagonal_balancing ? lambda[r] : 1.0;
                    size_t row_off = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) {
                        double sc = s_col[c];
                        if (sc > 0.0 && std::isfinite(sc)) {
                            c64 v = R_scaled[row_off + c] * lr;
                            X32_col[static_cast<size_t>(c) * N + r] =
                                c32(static_cast<float>(v.real() / sc),
                                    static_cast<float>(v.imag() / sc));
                        } else {
                            X32_col[static_cast<size_t>(c) * N + r] = c32(0.0f, 0.0f);
                        }
                    }
                }, 256);
                cgetrs_(&trans_n, &N, &q, A32.data(), &N, ipiv.data(), X32_col.data(), &N, &info);
                if (info != 0) break;
                parallel_for(0, N, [&](int r) {
                    double lr = cfg.use_diagonal_balancing ? lambda[r] : 1.0;
                    size_t row_off = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) {
                        double sc = s_col[c];
                        if (sc > 0.0 && std::isfinite(sc)) {
                            double fac = lr * sc;
                            c32 v = X32_col[static_cast<size_t>(c) * N + r];
                            X_scaled[row_off + c] += c64(static_cast<double>(v.real()) * fac,
                                                         static_cast<double>(v.imag()) * fac);
                        }
                    }
                }, 256);
                ++ref_steps;

                eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, q, is_reciprocity,
                                        B_scaled.data(), X_scaled.data(), R_scaled.data(), tmp1, tmp2);
                double next_norm = frob_norm_f64(R_scaled.data(), sz);
                double next_rel = (b_norm > 0.0) ? (next_norm / b_norm) : 0.0;
                double prev_rel = rel_res;
                if (!std::isfinite(next_rel) || next_rel > prev_rel) {
                    parallel_for(0, N, [&](int r) {
                        double lr = cfg.use_diagonal_balancing ? lambda[r] : 1.0;
                        size_t row_off = static_cast<size_t>(r) * q;
                        for (int c = 0; c < q; ++c) {
                            double sc = s_col[c];
                            if (sc > 0.0 && std::isfinite(sc)) {
                                double fac = lr * sc;
                                c32 v = X32_col[static_cast<size_t>(c) * N + r];
                                X_scaled[row_off + c] -= c64(static_cast<double>(v.real()) * fac,
                                                             static_cast<double>(v.imag()) * fac);
                            }
                        }
                    }, 256);
                    eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, q, is_reciprocity,
                                            B_scaled.data(), X_scaled.data(), R_scaled.data(), tmp1, tmp2);
                    --ref_steps;
                    break;
                }
                r_norm = next_norm;
                rel_res = next_rel;
                if (next_rel > prev_rel * 0.99 && prev_rel < 1e-4) break;
            }
        }
    } else {
        zgetrf_(&N, &N, A_col.data(), &N, ipiv.data(), &info);
        if (info != 0) {
            throw std::runtime_error("LAPACK zgetrf_ failed with info=" + std::to_string(info));
        }
        std::vector<c64> X_col(sz);
        transpose_row_to_col_f64(N, q, B_scaled.data(), X_col.data());
        zgetrs_(&trans_n, &N, &q, A_col.data(), &N, ipiv.data(), X_col.data(), &N, &info);
        if (info != 0) {
            throw std::runtime_error("LAPACK zgetrs_ failed with info=" + std::to_string(info));
        }
        transpose_col_to_row_f64(N, q, X_col.data(), X_scaled.data());
        eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, q, is_reciprocity,
                                B_scaled.data(), X_scaled.data(), R_scaled.data(), tmp1, tmp2);
    }

    // Compute scale-safe unscaled relative residual across columns and restore col_scale onto X_row
    std::vector<double> norm_B_col, norm_R_col;
    compute_col_norms_rowmajor_f64(N, q, B_scaled.data(), norm_B_col);
    compute_col_norms_rowmajor_f64(N, q, R_scaled.data(), norm_R_col);
    double max_global_scale = 0.0;
    for (double sc : col_scale) {
        if (sc > max_global_scale) max_global_scale = sc;
    }
    double sum_b_rel2 = 0.0, sum_r_rel2 = 0.0;
    if (max_global_scale > 0.0) {
        for (int c = 0; c < q; ++c) {
            double ratio = col_scale[c] / max_global_scale;
            double bn = ratio * norm_B_col[c];
            double rn = ratio * norm_R_col[c];
            sum_b_rel2 += bn * bn;
            sum_r_rel2 += rn * rn;
        }
    }
    rel_res = (sum_b_rel2 > 0.0) ? std::sqrt(sum_r_rel2 / sum_b_rel2) : 0.0;

    std::vector<c64> X_row(sz, c64(0.0, 0.0));
    parallel_for(0, N, [&](int r) {
        size_t row_off = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            double sc = col_scale[c];
            if (sc > 0.0) {
                X_row[row_off + c] =
                    c64(X_scaled[row_off + c].real() * sc, X_scaled[row_off + c].imag() * sc);
            }
        }
    }, 256);

    out.C_total = std::move(X_row);
    tel.sample();
    out.timings.iterations = 1 + ref_steps;
    out.timings.final_rel_residual = rel_res;
    out.timings.solve_ms = tel.elapsed_ms();
    out.timings.total_ms = out.timings.solve_ms;
    out.timings.host_rss_mib = tel.peak_rss_mib;
    out.timings.gpu_vram_mib = tel.peak_vram_mib;
    out.timings.method_used = (cfg.method == SolverMethod::DenseLU_FP16) ? "DenseLU_FP16" : "DenseLU";
    out.timings.device_used = "CPU";
    if (cfg.method == SolverMethod::DenseLU_FP16) {
        out.timings.precision_used = "FP32_IR";
        out.timings.fallback_reason = "no_cpu_fp16_lu";
    } else if (use_f32_lu) {
        out.timings.precision_used = (cfg.precision == PrecisionMode::FP32) ? "FP32" : "FP32_IR";
    } else {
        out.timings.precision_used = "FP64";
    }
    return out;
}

// ============================================================================
// Variable-Block Spatial Core-Block Partitioning & Preconditioner (P2_core)
// ============================================================================
struct P2CorePlan {
    int n_atoms = 0;
    int k_core = 8;
    std::vector<std::vector<int>> blocks;
};

P2CorePlan build_p2_core_partition(const ClusterSpec& cluster,
                                   const AtomLayout& lay,
                                   int anchor_atom,
                                   int k_core_req,
                                   size_t max_bytes) {
    int n_at = lay.n_atoms;
    int k_core = std::max(1, std::min(k_core_req, std::max(1, n_at)));

    P2CorePlan p;
    p.n_atoms = n_at;
    p.k_core = k_core;
    if (n_at <= 0) return p;

    auto dist2 = [&](int a, int b) -> double {
        double dx = cluster.atoms[a].x - cluster.atoms[b].x;
        double dy = cluster.atoms[a].y - cluster.atoms[b].y;
        double dz = cluster.atoms[a].z - cluster.atoms[b].z;
        return dx * dx + dy * dy + dz * dz;
    };

    int anchor = std::clamp(anchor_atom, 0, n_at - 1);
    std::vector<int> order(n_at);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return dist2(a, anchor) < dist2(b, anchor); });

    std::vector<int> remaining(n_at);
    std::iota(remaining.begin(), remaining.end(), 0);
    std::vector<bool> assigned(n_at, false);
    size_t bytes_used = 0;
    for (int seed : order) {
        if (assigned[seed]) continue;
        // Prune assigned atoms in place so remaining shrinks monotonically (2x faster O(N^2) tail)
        size_t wr = 0;
        for (size_t i = 0; i < remaining.size(); ++i) {
            int a = remaining[i];
            if (!assigned[a]) remaining[wr++] = a;
        }
        remaining.resize(wr);
        int take = std::min(k_core, static_cast<int>(remaining.size()));
        auto by_dist = [&](int a, int b) { return dist2(a, seed) < dist2(b, seed); };
        if (take < static_cast<int>(remaining.size())) {
            std::nth_element(remaining.begin(), remaining.begin() + take, remaining.end(), by_dist);
        }
        std::sort(remaining.begin(), remaining.begin() + take, by_dist);

        int n_sub_dim = 0;
        for (int i = 0; i < take; ++i) {
            n_sub_dim += n_channels(lay.atom_lmax[remaining[i]]);
        }
        size_t blk_bytes = static_cast<size_t>(n_sub_dim) * n_sub_dim * sizeof(c32);
        if (!p.blocks.empty() && bytes_used + blk_bytes > max_bytes) break;

        std::vector<int> blk(remaining.begin(), remaining.begin() + take);
        for (int a : blk) assigned[a] = true;
        p.blocks.push_back(std::move(blk));
        bytes_used += blk_bytes;
    }
    return p;
}

struct P2CoreContextCPU {
    bool use_f64 = false;
    bool is_transpose = false;
    int n_dim = 0;
    int q = 0;
    int cached_n_at = -1;
    int cached_n_dim = -1;
    int cached_anchor = -1;
    int cached_k_req = -1;
    bool cached_f64 = false;
    bool cached_tr = false;

    std::vector<std::vector<int>> blocks;
    std::vector<int> block_dims;
    std::vector<std::vector<c64>> mats_f64;
    std::vector<std::vector<c32>> mats_f32;
    std::vector<std::vector<int>> ipivs;
    mutable std::vector<std::vector<c64>> rhs64_buf;
    mutable std::vector<std::vector<c32>> rhs32_buf;

    void init(const ClusterSpec& cluster,
              const AtomLayout& lay,
              const RTRPlan& plan,
              const FmmPlan* fmm_plan,
              const std::vector<c64>& t_diag,
              int anchor_atom,
              int q_rhs,
              bool transpose,
              const SolverConfig& cfg) {
        use_f64 = (cfg.precision == PrecisionMode::FP64);
        is_transpose = transpose;
        n_dim = lay.n_dim;
        q = q_rhs;

        const RTRPlan& blk_plan =
            (fmm_plan != nullptr && fmm_plan->near_plan != nullptr && plan.n_atoms != lay.n_atoms)
                ? *fmm_plan->near_plan
                : plan;

        bool reuse_geom = (cached_n_at == lay.n_atoms && cached_n_dim == n_dim &&
                           cached_anchor == anchor_atom && cached_k_req == cfg.p2_core_atoms &&
                           cached_f64 == use_f64 && cached_tr == transpose);

        if (!reuse_geom) {
            size_t budget = 1024ULL * 1024 * 1024;
            P2CorePlan part = build_p2_core_partition(cluster, lay, anchor_atom, cfg.p2_core_atoms, budget);
            blocks = std::move(part.blocks);
            int nb = static_cast<int>(blocks.size());
            block_dims.resize(nb);
            ipivs.resize(nb);
            mats_f64.resize(nb);
            mats_f32.resize(nb);
            rhs64_buf.resize(nb);
            rhs32_buf.resize(nb);
            for (int b = 0; b < nb; ++b) {
                int nd = 0;
                for (int a : blocks[b]) nd += n_channels(lay.atom_lmax[a]);
                block_dims[b] = nd;
                ipivs[b].resize(nd);
                if (use_f64) {
                    mats_f64[b].resize(static_cast<size_t>(nd) * nd);
                    rhs64_buf[b].resize(static_cast<size_t>(nd) * q);
                    mats_f32[b].clear();
                    rhs32_buf[b].clear();
                } else {
                    mats_f32[b].resize(static_cast<size_t>(nd) * nd);
                    rhs32_buf[b].resize(static_cast<size_t>(nd) * q);
                    mats_f64[b].clear();
                    rhs64_buf[b].clear();
                }
            }
            cached_n_at = lay.n_atoms;
            cached_n_dim = n_dim;
            cached_anchor = anchor_atom;
            cached_k_req = cfg.p2_core_atoms;
            cached_f64 = use_f64;
            cached_tr = transpose;
        } else {
            int nb = static_cast<int>(blocks.size());
            for (int b = 0; b < nb; ++b) {
                int nd = block_dims[b];
                if (use_f64) {
                    if (static_cast<int>(rhs64_buf[b].size()) < nd * q)
                        rhs64_buf[b].resize(static_cast<size_t>(nd) * q);
                } else {
                    if (static_cast<int>(rhs32_buf[b].size()) < nd * q)
                        rhs32_buf[b].resize(static_cast<size_t>(nd) * q);
                }
            }
        }

        int nb = static_cast<int>(blocks.size());
        std::vector<c32> t32(n_dim);
        for (int i = 0; i < n_dim; ++i) {
            t32[i] = c32(static_cast<float>(t_diag[i].real()), static_cast<float>(t_diag[i].imag()));
        }

        std::vector<int> infos(nb, 0);
        {
            SingleThreadBlasGuard blas_1t;
            parallel_for(0, nb, [&](int b) {
                int n_sub = static_cast<int>(blocks[b].size());
                int N_sub = block_dims[b];
                int info = 0;
                if (use_f64) {
                    assemble_subblock_cpu_f64(blk_plan, blocks[b].data(), n_sub, t_diag.data(),
                                              mats_f64[b].data(), is_transpose);
                    zgetrf_(&N_sub, &N_sub, mats_f64[b].data(), &N_sub, ipivs[b].data(), &info);
                } else {
                    assemble_subblock_cpu_f32(blk_plan, blocks[b].data(), n_sub, t32.data(),
                                              mats_f32[b].data(), is_transpose);
                    cgetrf_(&N_sub, &N_sub, mats_f32[b].data(), &N_sub, ipivs[b].data(), &info);
                }
                infos[b] = info;
            }, 1);
        }
        for (int b = 0; b < nb; ++b) {
            if (infos[b] != 0) {
                throw std::runtime_error("P2_core getrf_ failed block=" + std::to_string(b) +
                                         " info=" + std::to_string(infos[b]));
            }
        }
    }

    template <typename TMat>
    void apply_planar(const AtomLayout& lay, ConstPlanarView<TMat> V, PlanarView<TMat> Z) const {
        const size_t used = static_cast<size_t>(V.rows) * V.stride;
        if (used > 0) {
            std::copy_n(V.re, used, Z.re);
            std::copy_n(V.im, used, Z.im);
        }
        int nb = static_cast<int>(blocks.size());
        char trans_n = 'N';
        SingleThreadBlasGuard blas_1t;
        parallel_for(0, nb, [&](int b) {
            int N_sub = block_dims[b];
            int info = 0;
            if (use_f64) {
                c64* rhs = rhs64_buf[b].data();
                int r_sub = 0;
                for (int atom : blocks[b]) {
                    int nch_a = n_channels(lay.atom_lmax[atom]);
                    int g0 = lay.atom_offset[atom];
                    for (int L = 0; L < nch_a; ++L) {
                        const TMat* vr = V.row_re(g0 + L);
                        const TMat* vi = V.row_im(g0 + L);
                        for (int c = 0; c < q; ++c) {
                            rhs[static_cast<size_t>(c) * N_sub + r_sub] =
                                c64(static_cast<double>(vr[c]), static_cast<double>(vi[c]));
                        }
                        ++r_sub;
                    }
                }
                zgetrs_(&trans_n, &N_sub, &q, mats_f64[b].data(), &N_sub, ipivs[b].data(),
                        rhs, &N_sub, &info);
                r_sub = 0;
                for (int atom : blocks[b]) {
                    int nch_a = n_channels(lay.atom_lmax[atom]);
                    int g0 = lay.atom_offset[atom];
                    for (int L = 0; L < nch_a; ++L) {
                        TMat* zr = Z.row_re(g0 + L);
                        TMat* zi = Z.row_im(g0 + L);
                        for (int c = 0; c < q; ++c) {
                            c64 val = rhs[static_cast<size_t>(c) * N_sub + r_sub];
                            zr[c] = static_cast<TMat>(val.real());
                            zi[c] = static_cast<TMat>(val.imag());
                        }
                        ++r_sub;
                    }
                }
            } else {
                c32* rhs = rhs32_buf[b].data();
                int r_sub = 0;
                for (int atom : blocks[b]) {
                    int nch_a = n_channels(lay.atom_lmax[atom]);
                    int g0 = lay.atom_offset[atom];
                    for (int L = 0; L < nch_a; ++L) {
                        const TMat* vr = V.row_re(g0 + L);
                        const TMat* vi = V.row_im(g0 + L);
                        for (int c = 0; c < q; ++c) {
                            rhs[static_cast<size_t>(c) * N_sub + r_sub] =
                                c32(static_cast<float>(vr[c]), static_cast<float>(vi[c]));
                        }
                        ++r_sub;
                    }
                }
                cgetrs_(&trans_n, &N_sub, &q, mats_f32[b].data(), &N_sub, ipivs[b].data(),
                        rhs, &N_sub, &info);
                r_sub = 0;
                for (int atom : blocks[b]) {
                    int nch_a = n_channels(lay.atom_lmax[atom]);
                    int g0 = lay.atom_offset[atom];
                    for (int L = 0; L < nch_a; ++L) {
                        TMat* zr = Z.row_re(g0 + L);
                        TMat* zi = Z.row_im(g0 + L);
                        for (int c = 0; c < q; ++c) {
                            c32 val = rhs[static_cast<size_t>(c) * N_sub + r_sub];
                            zr[c] = static_cast<TMat>(val.real());
                            zi[c] = static_cast<TMat>(val.imag());
                        }
                        ++r_sub;
                    }
                }
            }
        }, 1);
    }
};

// ============================================================================
// Givens Rotations & Hessenberg Back-Substitution (per Krylov column)
// ============================================================================
inline void apply_givens_step(int j,
                              c64* H_col,
                              std::vector<double>& cs,
                              std::vector<c64>& sn,
                              std::vector<c64>& g) noexcept {
    for (int i = 0; i < j; ++i) {
        c64 a = H_col[i];
        c64 b = H_col[i + 1];
        H_col[i] = cs[i] * a + sn[i] * b;
        H_col[i + 1] = -std::conj(sn[i]) * a + cs[i] * b;
    }
    c64 a = H_col[j];
    c64 b = H_col[j + 1];
    double aa = std::abs(a);
    double ab = std::abs(b);
    double r = std::hypot(aa, ab);
    if (r == 0.0) {
        cs[j] = 1.0;
        sn[j] = c64(0.0, 0.0);
    } else if (aa == 0.0) {
        cs[j] = 0.0;
        sn[j] = c64(1.0, 0.0);
        H_col[j] = b;
        H_col[j + 1] = c64(0.0, 0.0);
    } else {
        double c_val = aa / r;
        c64 phase_a = a / aa;
        c64 s_val = phase_a * std::conj(b) / r;
        cs[j] = c_val;
        sn[j] = s_val;
        H_col[j] = phase_a * r;
        H_col[j + 1] = c64(0.0, 0.0);
    }
    c64 gj = g[j];
    g[j] = cs[j] * gj;
    g[j + 1] = -std::conj(sn[j]) * gj;
}

inline void back_substitute_hessenberg(int k_eff,
                                       int stride_rows,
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

template <typename T>
inline void planar_vec_dotc_axpy_dispatch(size_t n,
                                          const T* x_re, const T* x_im,
                                          const T* y_re, const T* y_im,
                                          c64& dot_out) noexcept {
    if constexpr (std::is_same_v<T, double>) {
        dot_out = planar_dotc_f64(n, x_re, x_im, y_re, y_im);
    } else {
        dot_out = planar_dotc_f32(n, x_re, x_im, y_re, y_im);
    }
}

template <typename T>
inline void planar_vec_axpy_dispatch(size_t n,
                                     c64 alpha,
                                     const T* x_re, const T* x_im,
                                     T* y_re, T* y_im) noexcept {
    if constexpr (std::is_same_v<T, double>) {
        planar_axpy_f64(n, alpha, x_re, x_im, y_re, y_im);
    } else {
        c32 a32(static_cast<float>(alpha.real()), static_cast<float>(alpha.imag()));
        planar_axpy_f32(n, a32, x_re, x_im, y_re, y_im);
    }
}

// ============================================================================
// Persistent Scan Workspace (reused across energy scan points cleanly)
// ============================================================================
struct ScanWorkspace {
    P2CoreContextCPU p2_cpu;
    std::vector<c64> pcocr_recycle_basis;
    int pcocr_recycle_cols = 0;
    int pcocr_recycle_dim = 0;
};

// ============================================================================
// Mixed-Precision Batched Restarted FGMRES + SIMD Planar CGS2 (Saad 1993)
// ============================================================================
template <typename TBasis>
SolverOutput solve_fgmres_batch_typed(const ClusterSpec& cluster,
                                      const AtomLayout& lay,
                                      const RTRPlan& plan,
                                      const FmmPlan* fmm_plan,
                                      const std::vector<c64>& t_diag,
                                      const c64* B_row_full,
                                      int q_total,
                                      int anchor_atom,
                                      bool is_reciprocity,
                                      SolverMethod method,
                                      const SolverConfig& cfg,
                                      const std::vector<c64>* warm_guess,
                                      StageTelemetry& tel,
                                      ScanWorkspace* scan_ws) {
    constexpr bool use_inner_f64 = std::is_same_v<TBasis, double>;
    SingleThreadBlasGuard blas_1t;

    const int N = lay.n_dim;
    const int m = std::max(1, cfg.gmres_restart);
    const int max_iters = std::max(1, cfg.max_iters);

    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = N;
    out.q_rhs = q_total;
    out.formulation_used = is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    size_t sz_full = static_cast<size_t>(N) * q_total;
    out.C_direct.assign(B_row_full, B_row_full + sz_full);
    out.C_total.assign(sz_full, c64(0.0, 0.0));

    if (N == 0 || q_total == 0) {
        out.timings.method_used = method_to_string(method);
        return out;
    }

    // Batch multiple Reciprocity / Forward columns into cache-optimal chunks <= 32
    // so Krylov bases fit cleanly in L3/DRAM and GPU VRAM stays well under headroom limits.
    const size_t max_basis_bytes = 256ULL * 1024 * 1024;
    size_t bytes_per_col = static_cast<size_t>(2 * m + 2) * static_cast<size_t>(N) * 2 * sizeof(TBasis);
    int batch_cap = (bytes_per_col > 0) ? static_cast<int>(max_basis_bytes / bytes_per_col) : 32;
    batch_cap = std::clamp(batch_cap, 1, 32);
    const bool use_gpu32_dispatch = resolve_use_gpu(cfg.device, N);
    if (use_gpu32_dispatch || fmm_plan != nullptr) {
        double free_mib = gpu_vram_free_mib();
        if (free_mib > 0.0) {
            // Keep GPU I/O & staging buffers <= 35% of free VRAM and <= 128 MiB per batch
            // to ensure peak VRAM fits cleanly inside <= 450 MiB constraints on 4 GiB GPUs.
            double io_budget_bytes =
                std::min(free_mib * 1024.0 * 1024.0 * 0.35, 128.0 * 1024.0 * 1024.0);
            size_t io_per_col = static_cast<size_t>(N) * 2ULL * 16ULL;
            if (io_per_col > 0) {
                int vram_cap = std::max(1, static_cast<int>(io_budget_bytes / io_per_col));
                batch_cap = std::min(batch_cap, vram_cap);
            }
        }
    }
    const int q_init_batch = std::min(q_total, batch_cap);

    // Prepare P2_core block LU once across all column batches for this energy!
    ScanWorkspace local_ws;
    ScanWorkspace& ws = (scan_ws != nullptr) ? *scan_ws : local_ws;
    auto t_pre0 = std::chrono::steady_clock::now();
    if (method == SolverMethod::FGMRES_P2_Core) {
        ws.p2_cpu.init(cluster, lay, plan, fmm_plan, t_diag, anchor_atom, q_init_batch,
                       is_reciprocity, cfg);
    }
    double precond_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count();

    std::vector<c32> t32(N);
    parallel_for(0, N, [&](int i) {
        t32[i] = c32(static_cast<float>(t_diag[i].real()), static_cast<float>(t_diag[i].imag()));
    }, 512);

    std::vector<double> all_col_scales(q_total, 0.0);
    std::vector<double> all_col_bn_scaled(q_total, 0.0);
    std::vector<double> all_col_rn_scaled(q_total, 0.0);
    int max_iters_used = 0;
    int max_cycles_used = 0;

    // Workspace vectors reused across column batches
    std::vector<c64> B_blk, X_blk, R_blk, tmp1_64, tmp2_64;
    std::vector<c32> X_blk32, G0_blk32, P1_32, V_inter32, Z_inter32, scratch32_in, scratch32_out;
    std::vector<c64> scratch64_in, scratch64_out;
    const bool use_interleaved_prop32 = (fmm_plan != nullptr) || use_gpu32_dispatch;
    const bool fast_p3_interleaved =
        (!use_inner_f64 && method == SolverMethod::FGMRES_P3_Ord2);
    const bool need_planar_batch_mats =
        use_inner_f64 || (method == SolverMethod::FGMRES_P2_Core) || !use_interleaved_prop32;

    for (int col0 = 0; col0 < q_total; col0 += batch_cap) {
        int qb = std::min(batch_cap, q_total - col0);
        if (method == SolverMethod::FGMRES_P2_Core && ws.p2_cpu.q != qb) {
            // Re-size P2 RHS scratch buffers cleanly if final tail batch has fewer columns
            auto t_tail0 = std::chrono::steady_clock::now();
            ws.p2_cpu.init(cluster, lay, plan, fmm_plan, t_diag, anchor_atom, qb, is_reciprocity, cfg);
            precond_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tail0).count();
        }

        size_t sz_b = static_cast<size_t>(N) * qb;
        B_blk.resize(sz_b);
        X_blk.resize(sz_b);
        R_blk.resize(sz_b);

        parallel_for(0, N, [&](int r) {
            const c64* src_r = B_row_full + static_cast<size_t>(r) * q_total + col0;
            c64* dst_r = B_blk.data() + static_cast<size_t>(r) * qb;
            std::copy_n(src_r, qb, dst_r);
        }, 256);

        // Subnormal-safe componentwise column scaling: scale = max(max|re|, max|im|),
        // dividing real/imag separately so 1e-310 / 1e-200 / 1e+150 RHS solve accurately.
        std::vector<double> col_scale(qb, 0.0);
        for (int r = 0; r < N; ++r) {
            const c64* row = B_blk.data() + static_cast<size_t>(r) * qb;
            for (int c = 0; c < qb; ++c) {
                double re = row[c].real();
                double im = row[c].imag();
                if (!std::isfinite(re) || !std::isfinite(im)) {
                    throw std::invalid_argument("solve_fgmres_batch_typed: non-finite RHS entry");
                }
                double ar = std::abs(re);
                double ai = std::abs(im);
                if (ar > col_scale[c]) col_scale[c] = ar;
                if (ai > col_scale[c]) col_scale[c] = ai;
            }
        }
        parallel_for(0, N, [&](int r) {
            c64* row = B_blk.data() + static_cast<size_t>(r) * qb;
            for (int c = 0; c < qb; ++c) {
                double sc = col_scale[c];
                if (sc > 0.0) {
                    row[c] = c64(row[c].real() / sc, row[c].imag() / sc);
                }
            }
        }, 256);

        std::vector<double> norm_B_col;
        compute_col_norms_rowmajor_f64(N, qb, B_blk.data(), norm_B_col);
        double b_norm = frob_norm_f64(B_blk.data(), sz_b);

        auto eval_fp32_residual = [&]() {
            X_blk32.resize(sz_b);
            G0_blk32.resize(sz_b);
            parallel_for(0, N, [&](int r) {
                size_t row_off = static_cast<size_t>(r) * qb;
                for (int c = 0; c < qb; ++c) {
                    c64 x = X_blk[row_off + c];
                    X_blk32[row_off + c] =
                        c32(static_cast<float>(x.real()), static_cast<float>(x.imag()));
                }
            }, 256);
            if (!is_reciprocity) {
                apply_prop_f32(plan, fmm_plan, cfg.device, X_blk32.data(), G0_blk32.data(), qb, false);
                parallel_for(0, N, [&](int r) {
                    c32 td = t32[r];
                    size_t row_off = static_cast<size_t>(r) * qb;
                    for (int c = 0; c < qb; ++c) {
                        c32 w = X_blk32[row_off + c] - td * G0_blk32[row_off + c];
                        R_blk[row_off + c] = B_blk[row_off + c] - c64(w.real(), w.imag());
                    }
                }, 256);
            } else {
                P1_32.resize(sz_b);
                parallel_for(0, N, [&](int r) {
                    c32 td = t32[r];
                    size_t row_off = static_cast<size_t>(r) * qb;
                    for (int c = 0; c < qb; ++c) P1_32[row_off + c] = td * X_blk32[row_off + c];
                }, 256);
                apply_prop_f32(plan, fmm_plan, cfg.device, P1_32.data(), G0_blk32.data(), qb, true);
                parallel_for(0, N, [&](int r) {
                    size_t row_off = static_cast<size_t>(r) * qb;
                    for (int c = 0; c < qb; ++c) {
                        c32 w = X_blk32[row_off + c] - G0_blk32[row_off + c];
                        R_blk[row_off + c] = B_blk[row_off + c] - c64(w.real(), w.imag());
                    }
                }, 256);
            }
        };

        // Warm-start with exact 1D Galerkin alignment + linear residual update
        bool used_fp32_warm_eval = false;
        if (warm_guess != nullptr && warm_guess->size() == sz_full) {
            parallel_for(0, N, [&](int r) {
                const c64* src_w = warm_guess->data() + static_cast<size_t>(r) * q_total + col0;
                c64* dst_x = X_blk.data() + static_cast<size_t>(r) * qb;
                for (int c = 0; c < qb; ++c) {
                    double sc = col_scale[c];
                    if (sc > 0.0) {
                        c64 wv(src_w[c].real() / sc, src_w[c].imag() / sc);
                        dst_x[c] = (std::isfinite(wv.real()) && std::isfinite(wv.imag()))
                                       ? wv
                                       : c64(0.0, 0.0);
                    } else {
                        dst_x[c] = c64(0.0, 0.0);
                    }
                }
            }, 256);
            if (!use_inner_f64) {
                eval_fp32_residual();
                used_fp32_warm_eval = true;
            } else {
                eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, qb, is_reciprocity,
                                        B_blk.data(), X_blk.data(), R_blk.data(), tmp1_64, tmp2_64);
            }
            std::vector<c64> gamma_col(qb, c64(0.0, 0.0));
            if (sz_b < 8192) {
                for (int c = 0; c < qb; ++c) {
                    c64 num(0.0, 0.0);
                    double den = 0.0;
                    for (int r = 0; r < N; ++r) {
                        size_t id = static_cast<size_t>(r) * qb + c;
                        c64 wc = B_blk[id] - R_blk[id];
                        num += std::conj(wc) * B_blk[id];
                        den += std::norm(wc);
                    }
                    gamma_col[c] = (den > 1e-30) ? (num / den) : c64(0.0, 0.0);
                }
            } else {
                int nt_g = std::min(effective_num_threads(), std::max(1, N / 256));
                std::vector<c64> p_num(static_cast<size_t>(nt_g) * qb, c64(0.0, 0.0));
                std::vector<double> p_den(static_cast<size_t>(nt_g) * qb, 0.0);
                parallel_for(0, nt_g, [&](int tid) {
                    int r0 = (N * tid) / nt_g;
                    int r1 = (N * (tid + 1)) / nt_g;
                    c64* l_num = p_num.data() + static_cast<size_t>(tid) * qb;
                    double* l_den = p_den.data() + static_cast<size_t>(tid) * qb;
                    for (int r = r0; r < r1; ++r) {
                        size_t base = static_cast<size_t>(r) * qb;
                        for (int c = 0; c < qb; ++c) {
                            c64 bc = B_blk[base + c];
                            c64 wc = bc - R_blk[base + c];
                            l_num[c] += std::conj(wc) * bc;
                            l_den[c] += std::norm(wc);
                        }
                    }
                }, 1);
                for (int c = 0; c < qb; ++c) {
                    c64 num(0.0, 0.0);
                    double den = 0.0;
                    for (int tid = 0; tid < nt_g; ++tid) {
                        num += p_num[static_cast<size_t>(tid) * qb + c];
                        den += p_den[static_cast<size_t>(tid) * qb + c];
                    }
                    gamma_col[c] = (den > 1e-30) ? (num / den) : c64(0.0, 0.0);
                }
            }
            parallel_for(0, N, [&](int r) {
                size_t row_off = static_cast<size_t>(r) * qb;
                for (int c = 0; c < qb; ++c) {
                    c64 g = gamma_col[c];
                    c64 w = B_blk[row_off + c] - R_blk[row_off + c];
                    X_blk[row_off + c] *= g;
                    R_blk[row_off + c] = B_blk[row_off + c] - g * w;
                }
            }, 256);
        } else if (cfg.use_r0_start) {
            // Optimal 1-parameter x0 + alpha*r0 initial guess (r0 = B_blk, x0 = 0):
            // minimizes ||B_blk - alpha * (A * B_blk)||_2 per column.
            X_blk = B_blk;
            if (!use_inner_f64) {
                eval_fp32_residual();
                used_fp32_warm_eval = true;
            } else {
                eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, qb, is_reciprocity,
                                        B_blk.data(), X_blk.data(), R_blk.data(), tmp1_64, tmp2_64);
            }
            std::vector<c64> alpha_col(qb, c64(0.0, 0.0));
            for (int c = 0; c < qb; ++c) {
                c64 num(0.0, 0.0);
                double den = 0.0;
                for (int r = 0; r < N; ++r) {
                    size_t id = static_cast<size_t>(r) * qb + c;
                    c64 bc = B_blk[id];
                    c64 wc = bc - R_blk[id]; // A * B_blk
                    num += std::conj(wc) * bc;
                    den += std::norm(wc);
                }
                alpha_col[c] = (den > 1e-30) ? (num / den) : c64(0.0, 0.0);
            }
            parallel_for(0, N, [&](int r) {
                size_t row_off = static_cast<size_t>(r) * qb;
                for (int c = 0; c < qb; ++c) {
                    c64 a = alpha_col[c];
                    c64 bc = B_blk[row_off + c];
                    c64 wc = bc - R_blk[row_off + c];
                    X_blk[row_off + c] = a * bc;
                    R_blk[row_off + c] = bc - a * wc;
                }
            }, 256);
        } else {
            std::fill(X_blk.begin(), X_blk.end(), c64(0.0, 0.0));
            R_blk = B_blk; // Cycle-0 exact residual when X == 0
        }

        // Allocate SIMD-aligned Planar Krylov bases:
        //   V_cols[c]: PlanarMatrix<TBasis>(m + 1, N) (contiguous along N!)
        //   Z_cols[c]: PlanarMatrix<TBasis>(m, N)
        std::vector<PlanarMatrix<TBasis>> V_cols(qb);
        std::vector<PlanarMatrix<TBasis>> Z_cols(qb);
        std::vector<PlanarMatrix<TBasis>> W_cols(qb);
        for (int c = 0; c < qb; ++c) {
            V_cols[c].resize(m + 1, N);
            Z_cols[c].resize(m, N);
            W_cols[c].resize(1, N);
        }

        // Batch planar matrices [N x qb] allocated only when needed (P2_core, FP64, or CPU planar prop)
        PlanarMatrix<TBasis> V_batch, Z_batch, P1_batch, P2_batch;
        if (need_planar_batch_mats) {
            Z_batch.resize(N, qb);
            P1_batch.resize(N, qb);
            if (!fast_p3_interleaved || is_reciprocity) {
                P2_batch.resize(N, qb);
            }
            if (use_inner_f64 || method == SolverMethod::FGMRES_P2_Core) {
                V_batch.resize(N, qb);
            }
        }

        std::vector<std::vector<c64>> H_col(qb, std::vector<c64>(static_cast<size_t>(m + 1) * m));
        std::vector<std::vector<double>> cs(qb, std::vector<double>(m, 1.0));
        std::vector<std::vector<c64>> sn(qb, std::vector<c64>(m, c64(0.0, 0.0)));
        std::vector<std::vector<c64>> g_rhs(qb, std::vector<c64>(m + 1, c64(0.0, 0.0)));
        std::vector<int> col_active(qb, 1);

        // Slice-parallel CGS2 buffers reused across iterations when qb < 8 && N >= 2048
        const int cgs_n_slices = (qb < 8 && N >= 2048)
                                     ? std::min(effective_num_threads(), std::max(1, N / 512))
                                     : 1;
        std::vector<int> cgs_r_bounds;
        std::vector<c64> cgs_partial_h;
        std::vector<double> cgs_w_dot_part;
        if (cgs_n_slices > 1) {
            cgs_r_bounds.resize(cgs_n_slices + 1, 0);
            for (int s = 1; s < cgs_n_slices; ++s) {
                cgs_r_bounds[s] =
                    static_cast<int>((static_cast<size_t>(N) * s / cgs_n_slices) & ~size_t(15));
            }
            cgs_r_bounds[cgs_n_slices] = N;
            cgs_partial_h.resize(static_cast<size_t>(cgs_n_slices) * m);
            cgs_w_dot_part.resize(cgs_n_slices, 0.0);
        }

        int total_iters = 0;
        int cycles = 0;
        int cycles_since_f64 = used_fp32_warm_eval ? 1 : 0;
        double r_norm = frob_norm_f64(R_blk.data(), sz_b);
        double rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;

        if (used_fp32_warm_eval && cfg.precision != PrecisionMode::FP32 &&
            rel_res <= std::max(5e-4, 8.0 * cfg.tol)) {
            eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, qb, is_reciprocity,
                                    B_blk.data(), X_blk.data(), R_blk.data(), tmp1_64, tmp2_64);
            cycles_since_f64 = 0;
            r_norm = frob_norm_f64(R_blk.data(), sz_b);
            rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;
        }

        // Precompute FGMRES_P3_Ord2 preconditioned direction Z[:, j] AND apply A * Z -> W_cols[c].row(0).
        // When !use_inner_f64 (FP32/Auto), this avoids Planar<->Interleaved pack/unpack thrashing.
        auto precond_and_matvec_step = [&](int j_slot) {
            if (method == SolverMethod::FGMRES_P3_Ord2) {
                const int p_ord = std::max(0, cfg.p3_order);
                if constexpr (!use_inner_f64) {
                    if (use_interleaved_prop32) {
                        Z_inter32.resize(sz_b);
                    }
                    scratch32_in.resize(sz_b);
                    scratch32_out.resize(sz_b);

                    if (p_ord == 0) {
                        if (use_interleaved_prop32) {
                            parallel_for(0, N, [&](int r) {
                                c32 td = t32[r];
                                size_t row_off = static_cast<size_t>(r) * qb;
                                for (int c = 0; c < qb; ++c) {
                                    TBasis vr = V_cols[c].view().row_re(j_slot)[r];
                                    TBasis vi = V_cols[c].view().row_im(j_slot)[r];
                                    Z_cols[c].view().row_re(j_slot)[r] = vr;
                                    Z_cols[c].view().row_im(j_slot)[r] = vi;
                                    c32 z(static_cast<float>(vr), static_cast<float>(vi));
                                    Z_inter32[row_off + c] = z;
                                    scratch32_in[row_off + c] = is_reciprocity ? (td * z) : z;
                                }
                            }, 256);
                        } else {
                            auto zb = Z_batch.view();
                            auto p1v = P1_batch.view();
                            parallel_for(0, N, [&](int r) {
                                c32 td = t32[r];
                                TBasis* zbr = zb.row_re(r);
                                TBasis* zbi = zb.row_im(r);
                                TBasis* p1r = p1v.row_re(r);
                                TBasis* p1i = p1v.row_im(r);
                                for (int c = 0; c < qb; ++c) {
                                    TBasis vr = V_cols[c].view().row_re(j_slot)[r];
                                    TBasis vi = V_cols[c].view().row_im(j_slot)[r];
                                    Z_cols[c].view().row_re(j_slot)[r] = vr;
                                    Z_cols[c].view().row_im(j_slot)[r] = vi;
                                    zbr[c] = vr;
                                    zbi[c] = vi;
                                    if (is_reciprocity) {
                                        float zr = static_cast<float>(vr), zi = static_cast<float>(vi);
                                        p1r[c] = static_cast<TBasis>(td.real() * zr - td.imag() * zi);
                                        p1i[c] = static_cast<TBasis>(td.real() * zi + td.imag() * zr);
                                    }
                                }
                            }, 256);
                        }
                    } else {
                        V_inter32.resize(sz_b);
                        parallel_for(0, N, [&](int r) {
                            c32 td = t32[r];
                            size_t row_off = static_cast<size_t>(r) * qb;
                            for (int c = 0; c < qb; ++c) {
                                c32 v(static_cast<float>(V_cols[c].view().row_re(j_slot)[r]),
                                      static_cast<float>(V_cols[c].view().row_im(j_slot)[r]));
                                V_inter32[row_off + c] = v;
                                scratch32_in[row_off + c] = is_reciprocity ? (td * v) : v;
                            }
                        }, 256);

                        for (int s = 0; s < p_ord; ++s) {
                            apply_prop_near_f32(plan, fmm_plan, scratch32_in.data(),
                                                scratch32_out.data(), qb, is_reciprocity);
                            if (s + 1 < p_ord) {
                                parallel_for(0, N, [&](int r) {
                                    c32 td = t32[r];
                                    size_t row_off = static_cast<size_t>(r) * qb;
                                    for (int c = 0; c < qb; ++c) {
                                        size_t id = row_off + c;
                                        c32 out = scratch32_out[id];
                                        c32 z = V_inter32[id] + (is_reciprocity ? out : (td * out));
                                        scratch32_in[id] = is_reciprocity ? (td * z) : z;
                                    }
                                }, 256);
                            } else if (use_interleaved_prop32) {
                                parallel_for(0, N, [&](int r) {
                                    c32 td = t32[r];
                                    size_t row_off = static_cast<size_t>(r) * qb;
                                    for (int c = 0; c < qb; ++c) {
                                        size_t id = row_off + c;
                                        c32 out = scratch32_out[id];
                                        c32 z = V_inter32[id] + (is_reciprocity ? out : (td * out));
                                        Z_inter32[id] = z;
                                        Z_cols[c].view().row_re(j_slot)[r] = static_cast<TBasis>(z.real());
                                        Z_cols[c].view().row_im(j_slot)[r] = static_cast<TBasis>(z.imag());
                                        scratch32_in[id] = is_reciprocity ? (td * z) : z;
                                    }
                                }, 256);
                            } else {
                                auto zb = Z_batch.view();
                                auto p1v = P1_batch.view();
                                parallel_for(0, N, [&](int r) {
                                    c32 td = t32[r];
                                    size_t row_off = static_cast<size_t>(r) * qb;
                                    TBasis* zbr = zb.row_re(r);
                                    TBasis* zbi = zb.row_im(r);
                                    TBasis* p1r = p1v.row_re(r);
                                    TBasis* p1i = p1v.row_im(r);
                                    for (int c = 0; c < qb; ++c) {
                                        size_t id = row_off + c;
                                        c32 out = scratch32_out[id];
                                        c32 z = V_inter32[id] + (is_reciprocity ? out : (td * out));
                                        Z_cols[c].view().row_re(j_slot)[r] = static_cast<TBasis>(z.real());
                                        Z_cols[c].view().row_im(j_slot)[r] = static_cast<TBasis>(z.imag());
                                        zbr[c] = static_cast<TBasis>(z.real());
                                        zbi[c] = static_cast<TBasis>(z.imag());
                                        if (is_reciprocity) {
                                            c32 tz = td * z;
                                            p1r[c] = static_cast<TBasis>(tz.real());
                                            p1i[c] = static_cast<TBasis>(tz.imag());
                                        }
                                    }
                                }, 256);
                            }
                        }
                    }

                    if (use_interleaved_prop32) {
                        apply_prop_f32(plan, fmm_plan, cfg.device, scratch32_in.data(),
                                       scratch32_out.data(), qb, is_reciprocity);
                        parallel_for(0, N, [&](int r) {
                            c32 td = t32[r];
                            size_t row_off = static_cast<size_t>(r) * qb;
                            for (int c = 0; c < qb; ++c) {
                                size_t id = row_off + c;
                                c32 out = scratch32_out[id];
                                c32 w = Z_inter32[id] - (is_reciprocity ? out : (td * out));
                                W_cols[c].view().row_re(0)[r] = static_cast<TBasis>(w.real());
                                W_cols[c].view().row_im(0)[r] = static_cast<TBasis>(w.imag());
                            }
                        }, 256);
                    } else if (!is_reciprocity) {
                        apply_g0_planar_f32(plan, Z_batch.view(), P1_batch.view(), false, false);
                        auto zb = Z_batch.view();
                        auto p1v = P1_batch.view();
                        parallel_for(0, N, [&](int r) {
                            float tr = t32[r].real(), ti = t32[r].imag();
                            const TBasis* zbr = zb.row_re(r);
                            const TBasis* zbi = zb.row_im(r);
                            const TBasis* p1r = p1v.row_re(r);
                            const TBasis* p1i = p1v.row_im(r);
                            for (int c = 0; c < qb; ++c) {
                                float pr = static_cast<float>(p1r[c]), pi = static_cast<float>(p1i[c]);
                                float tpr = tr * pr - ti * pi;
                                float tpi = tr * pi + ti * pr;
                                W_cols[c].view().row_re(0)[r] = zbr[c] - static_cast<TBasis>(tpr);
                                W_cols[c].view().row_im(0)[r] = zbi[c] - static_cast<TBasis>(tpi);
                            }
                        }, 256);
                    } else {
                        apply_g0_planar_f32(plan, P1_batch.view(), P2_batch.view(), true, false);
                        auto zb = Z_batch.view();
                        auto p2v = P2_batch.view();
                        parallel_for(0, N, [&](int r) {
                            const TBasis* zbr = zb.row_re(r);
                            const TBasis* zbi = zb.row_im(r);
                            const TBasis* p2r = p2v.row_re(r);
                            const TBasis* p2i = p2v.row_im(r);
                            for (int c = 0; c < qb; ++c) {
                                W_cols[c].view().row_re(0)[r] = zbr[c] - p2r[c];
                                W_cols[c].view().row_im(0)[r] = zbi[c] - p2i[c];
                            }
                        }, 256);
                    }
                    return;
                }

                // FP64 Krylov basis + FP32 interleaved P3_Ord2 polynomial preconditioning
                auto zb = Z_batch.view();
                if (p_ord == 0) {
                    parallel_for(0, N, [&](int r) {
                        TBasis* zbr = zb.row_re(r);
                        TBasis* zbi = zb.row_im(r);
                        for (int c = 0; c < qb; ++c) {
                            TBasis vr = V_cols[c].view().row_re(j_slot)[r];
                            TBasis vi = V_cols[c].view().row_im(j_slot)[r];
                            zbr[c] = vr;
                            zbi[c] = vi;
                            Z_cols[c].view().row_re(j_slot)[r] = vr;
                            Z_cols[c].view().row_im(j_slot)[r] = vi;
                        }
                    }, 256);
                } else {
                    V_inter32.resize(sz_b);
                    scratch32_in.resize(sz_b);
                    scratch32_out.resize(sz_b);
                    parallel_for(0, N, [&](int r) {
                        c32 td = t32[r];
                        size_t row_off = static_cast<size_t>(r) * qb;
                        for (int c = 0; c < qb; ++c) {
                            c32 v(static_cast<float>(V_cols[c].view().row_re(j_slot)[r]),
                                  static_cast<float>(V_cols[c].view().row_im(j_slot)[r]));
                            V_inter32[row_off + c] = v;
                            scratch32_in[row_off + c] = is_reciprocity ? (td * v) : v;
                        }
                    }, 256);
                    for (int s = 0; s < p_ord; ++s) {
                        apply_prop_near_f32(plan, fmm_plan, scratch32_in.data(),
                                            scratch32_out.data(), qb, is_reciprocity);
                        if (s + 1 < p_ord) {
                            parallel_for(0, N, [&](int r) {
                                c32 td = t32[r];
                                size_t row_off = static_cast<size_t>(r) * qb;
                                for (int c = 0; c < qb; ++c) {
                                    size_t id = row_off + c;
                                    c32 out = scratch32_out[id];
                                    c32 z = V_inter32[id] + (is_reciprocity ? out : (td * out));
                                    scratch32_in[id] = is_reciprocity ? (td * z) : z;
                                }
                            }, 256);
                        } else {
                            parallel_for(0, N, [&](int r) {
                                c32 td = t32[r];
                                size_t row_off = static_cast<size_t>(r) * qb;
                                TBasis* zbr = zb.row_re(r);
                                TBasis* zbi = zb.row_im(r);
                                for (int c = 0; c < qb; ++c) {
                                    size_t id = row_off + c;
                                    c32 out = scratch32_out[id];
                                    c32 z = V_inter32[id] + (is_reciprocity ? out : (td * out));
                                    TBasis zr = static_cast<TBasis>(z.real());
                                    TBasis zi = static_cast<TBasis>(z.imag());
                                    zbr[c] = zr;
                                    zbi[c] = zi;
                                    Z_cols[c].view().row_re(j_slot)[r] = zr;
                                    Z_cols[c].view().row_im(j_slot)[r] = zi;
                                }
                            }, 256);
                        }
                    }
                }
            } else {
                // FGMRES_P2_Core
                auto vb = V_batch.view();
                parallel_for(0, N, [&](int r) {
                    TBasis* br = vb.row_re(r);
                    TBasis* bi = vb.row_im(r);
                    for (int c = 0; c < qb; ++c) {
                        br[c] = V_cols[c].view().row_re(j_slot)[r];
                        bi[c] = V_cols[c].view().row_im(j_slot)[r];
                    }
                }, 256);
                ws.p2_cpu.apply_planar<TBasis>(lay, V_batch.view(), Z_batch.view());
                auto zb = Z_batch.view();
                parallel_for(0, N, [&](int r) {
                    const TBasis* zr = zb.row_re(r);
                    const TBasis* zi = zb.row_im(r);
                    for (int c = 0; c < qb; ++c) {
                        Z_cols[c].view().row_re(j_slot)[r] = zr[c];
                        Z_cols[c].view().row_im(j_slot)[r] = zi[c];
                    }
                }, 256);
            }

            // Apply A * Z_batch into P2_batch -> W_cols[c] = Z_batch[:, c] - P2_batch[:, c]
            if constexpr (use_inner_f64) {
                if (!is_reciprocity) {
                    apply_prop_planar<double>(plan, fmm_plan, cfg.device, Z_batch.view(),
                                              P1_batch.view(), false, scratch64_in, scratch64_out);
                    planar_diag_scale_f64(P1_batch.view(), t_diag.data(), P2_batch.view());
                } else {
                    planar_diag_scale_f64(Z_batch.view(), t_diag.data(), P1_batch.view());
                    apply_prop_planar<double>(plan, fmm_plan, cfg.device, P1_batch.view(),
                                              P2_batch.view(), true, scratch64_in, scratch64_out);
                }
            } else {
                if (!is_reciprocity) {
                    apply_prop_planar<float>(plan, fmm_plan, cfg.device, Z_batch.view(),
                                             P1_batch.view(), false, scratch32_in, scratch32_out);
                    planar_diag_scale_f32(P1_batch.view(), t32.data(), P2_batch.view());
                } else {
                    planar_diag_scale_f32(Z_batch.view(), t32.data(), P1_batch.view());
                    apply_prop_planar<float>(plan, fmm_plan, cfg.device, P1_batch.view(),
                                             P2_batch.view(), true, scratch32_in, scratch32_out);
                }
            }

            auto zb = Z_batch.view();
            auto p2v = P2_batch.view();
            parallel_for(0, N, [&](int r) {
                const TBasis* zbr = zb.row_re(r);
                const TBasis* zbi = zb.row_im(r);
                const TBasis* pr = p2v.row_re(r);
                const TBasis* pi = p2v.row_im(r);
                for (int c = 0; c < qb; ++c) {
                    W_cols[c].view().row_re(0)[r] = zbr[c] - pr[c];
                    W_cols[c].view().row_im(0)[r] = zbi[c] - pi[c];
                }
            }, 256);
        };

        while (true) {
            // Initialize normalized v_0 from current residual R_blk
            std::vector<double> col_bn2;
            compute_col_norms_rowmajor_f64(N, qb, R_blk.data(), col_bn2);
            double max_col_rel = 0.0;
            std::vector<double> inv_bn(qb, 0.0);
            for (int c = 0; c < qb; ++c) {
                double bn = col_bn2[c];
                if (norm_B_col[c] > 0.0) {
                    max_col_rel = std::max(max_col_rel, bn / norm_B_col[c]);
                    col_active[c] = (bn > 1e-30 * norm_B_col[c]) ? 1 : 0;
                } else {
                    col_active[c] = 0;
                }
                inv_bn[c] = (col_active[c] && bn > 0.0) ? (1.0 / bn) : 0.0;
                std::fill(H_col[c].begin(), H_col[c].end(), c64(0.0, 0.0));
                std::fill(g_rhs[c].begin(), g_rhs[c].end(), c64(0.0, 0.0));
                g_rhs[c][0] = c64(bn, 0.0);
            }
            if (cgs_n_slices > 1) {
                for (int c = 0; c < qb; ++c) {
                    double inv = inv_bn[c];
                    TBasis* v0r = V_cols[c].view().row_re(0);
                    TBasis* v0i = V_cols[c].view().row_im(0);
                    parallel_for(0, cgs_n_slices, [&](int s) {
                        int r0 = cgs_r_bounds[s], r1 = cgs_r_bounds[s + 1];
                        for (int r = r0; r < r1; ++r) {
                            c64 val = R_blk[static_cast<size_t>(r) * qb + c] * inv;
                            v0r[r] = static_cast<TBasis>(val.real());
                            v0i[r] = static_cast<TBasis>(val.imag());
                        }
                    }, 1);
                }
            } else {
                parallel_for(0, qb, [&](int c) {
                    double inv = inv_bn[c];
                    TBasis* v0r = V_cols[c].view().row_re(0);
                    TBasis* v0i = V_cols[c].view().row_im(0);
                    for (int r = 0; r < N; ++r) {
                        c64 val = R_blk[static_cast<size_t>(r) * qb + c] * inv;
                        v0r[r] = static_cast<TBasis>(val.real());
                        v0i[r] = static_cast<TBasis>(val.imag());
                    }
                }, 1);
            }

            if ((rel_res <= cfg.tol && max_col_rel <= cfg.tol * 2.0) || total_iters >= max_iters) {
                break;
            }

            int k_eff = 0;
            for (int j = 0; j < m && total_iters < max_iters; ++j) {
                precond_and_matvec_step(j);

                // SIMD-accelerated CGS2 orthogonalization across active columns
                std::vector<int> active_flags(qb, 0);
                if (cgs_n_slices > 1) {
                    c64 h_pass_stack[64];
                    std::vector<c64> h_pass_dyn;
                    c64* h_pass = h_pass_stack;
                    if (j + 1 > 64) {
                        h_pass_dyn.resize(j + 1);
                        h_pass = h_pass_dyn.data();
                    }
                    for (int c = 0; c < qb; ++c) {
                        auto Vv = V_cols[c].view();
                        auto Wv = W_cols[c].view();
                        if (!col_active[c]) {
                            parallel_for(0, cgs_n_slices, [&](int s) {
                                int r0 = cgs_r_bounds[s], r1 = cgs_r_bounds[s + 1];
                                std::fill_n(Vv.row_re(j + 1) + r0, r1 - r0, TBasis(0));
                                std::fill_n(Vv.row_im(j + 1) + r0, r1 - r0, TBasis(0));
                            }, 1);
                            active_flags[c] = 0;
                            continue;
                        }
                        TBasis* w_re = Wv.row_re(0);
                        TBasis* w_im = Wv.row_im(0);
                        c64* H_col_j = H_col[c].data() + static_cast<size_t>(j) * (m + 1);
                        for (int pass = 0; pass < 2; ++pass) {
                            parallel_for(0, cgs_n_slices, [&](int s) {
                                int r0 = cgs_r_bounds[s], r1 = cgs_r_bounds[s + 1];
                                size_t len = static_cast<size_t>(r1 - r0);
                                c64* ph = cgs_partial_h.data() + static_cast<size_t>(s) * (j + 1);
                                for (int i = 0; i <= j; ++i) {
                                    planar_vec_dotc_axpy_dispatch<TBasis>(
                                        len, Vv.row_re(i) + r0, Vv.row_im(i) + r0,
                                        w_re + r0, w_im + r0, ph[i]);
                                }
                            }, 1);
                            for (int i = 0; i <= j; ++i) {
                                c64 sum(0.0, 0.0);
                                for (int s = 0; s < cgs_n_slices; ++s) {
                                    sum += cgs_partial_h[static_cast<size_t>(s) * (j + 1) + i];
                                }
                                h_pass[i] = sum;
                                H_col_j[i] += sum;
                            }
                            parallel_for(0, cgs_n_slices, [&](int s) {
                                int r0 = cgs_r_bounds[s], r1 = cgs_r_bounds[s + 1];
                                size_t len = static_cast<size_t>(r1 - r0);
                                for (int i = 0; i <= j; ++i) {
                                    planar_vec_axpy_dispatch<TBasis>(
                                        len, -h_pass[i], Vv.row_re(i) + r0, Vv.row_im(i) + r0,
                                        w_re + r0, w_im + r0);
                                }
                                if (pass == 1) {
                                    c64 wd(0.0, 0.0);
                                    planar_vec_dotc_axpy_dispatch<TBasis>(
                                        len, w_re + r0, w_im + r0, w_re + r0, w_im + r0, wd);
                                    cgs_w_dot_part[s] = std::max(0.0, wd.real());
                                }
                            }, 1);
                        }
                        double w2 = 0.0;
                        for (int s = 0; s < cgs_n_slices; ++s) w2 += cgs_w_dot_part[s];
                        double h_next = std::sqrt(w2);
                        H_col_j[j + 1] = c64(h_next, 0.0);
                        apply_givens_step(j, H_col_j, cs[c], sn[c], g_rhs[c]);

                        TBasis* vn_re = Vv.row_re(j + 1);
                        TBasis* vn_im = Vv.row_im(j + 1);
                        if (h_next > 1e-14 * std::max(1.0, std::abs(g_rhs[c][0]))) {
                            TBasis inv = static_cast<TBasis>(1.0 / h_next);
                            parallel_for(0, cgs_n_slices, [&](int s) {
                                int r0 = cgs_r_bounds[s], r1 = cgs_r_bounds[s + 1];
                                for (int r = r0; r < r1; ++r) {
                                    vn_re[r] = w_re[r] * inv;
                                    vn_im[r] = w_im[r] * inv;
                                }
                            }, 1);
                        } else {
                            parallel_for(0, cgs_n_slices, [&](int s) {
                                int r0 = cgs_r_bounds[s], r1 = cgs_r_bounds[s + 1];
                                std::fill_n(vn_re + r0, r1 - r0, TBasis(0));
                                std::fill_n(vn_im + r0, r1 - r0, TBasis(0));
                            }, 1);
                            col_active[c] = 0;
                        }
                        if (norm_B_col[c] > 0.0 &&
                            std::abs(g_rhs[c][j + 1]) <= 0.5 * cfg.tol * norm_B_col[c]) {
                            col_active[c] = 0;
                        }
                        active_flags[c] = col_active[c];
                    }
                } else {
                    parallel_for(0, qb, [&](int c) {
                        if (!col_active[c]) {
                            std::fill_n(V_cols[c].view().row_re(j + 1), N, TBasis(0));
                            std::fill_n(V_cols[c].view().row_im(j + 1), N, TBasis(0));
                            return;
                        }
                        auto Vv = V_cols[c].view();
                        auto Wv = W_cols[c].view();
                        TBasis* w_re = Wv.row_re(0);
                        TBasis* w_im = Wv.row_im(0);
                        c64* H_col_j = H_col[c].data() + static_cast<size_t>(j) * (m + 1);

                        c64 h_pass_stack[64];
                        std::vector<c64> h_pass_dyn;
                        c64* h_pass = h_pass_stack;
                        if (j + 1 > 64) {
                            h_pass_dyn.resize(j + 1);
                            h_pass = h_pass_dyn.data();
                        }
                        for (int pass = 0; pass < 2; ++pass) {
                            for (int i = 0; i <= j; ++i) {
                                planar_vec_dotc_axpy_dispatch<TBasis>(
                                    N, Vv.row_re(i), Vv.row_im(i), w_re, w_im, h_pass[i]);
                                H_col_j[i] += h_pass[i];
                            }
                            for (int i = 0; i <= j; ++i) {
                                planar_vec_axpy_dispatch<TBasis>(
                                    N, -h_pass[i], Vv.row_re(i), Vv.row_im(i), w_re, w_im);
                            }
                        }

                        c64 w_dot(0.0, 0.0);
                        planar_vec_dotc_axpy_dispatch<TBasis>(N, w_re, w_im, w_re, w_im, w_dot);
                        double h_next = std::sqrt(std::max(0.0, w_dot.real()));
                        H_col_j[j + 1] = c64(h_next, 0.0);

                        apply_givens_step(j, H_col_j, cs[c], sn[c], g_rhs[c]);

                        TBasis* vn_re = Vv.row_re(j + 1);
                        TBasis* vn_im = Vv.row_im(j + 1);
                        if (h_next > 1e-14 * std::max(1.0, std::abs(g_rhs[c][0]))) {
                            TBasis inv = static_cast<TBasis>(1.0 / h_next);
                            for (int r = 0; r < N; ++r) {
                                vn_re[r] = w_re[r] * inv;
                                vn_im[r] = w_im[r] * inv;
                            }
                        } else {
                            std::fill_n(vn_re, N, TBasis(0));
                            std::fill_n(vn_im, N, TBasis(0));
                            col_active[c] = 0;
                        }
                        if (norm_B_col[c] > 0.0 &&
                            std::abs(g_rhs[c][j + 1]) <= 0.5 * cfg.tol * norm_B_col[c]) {
                            col_active[c] = 0;
                        }
                        active_flags[c] = col_active[c];
                    }, 1);
                }

                k_eff = j + 1;
                ++total_iters;
                bool any_active = std::any_of(active_flags.begin(), active_flags.end(),
                                              [](int v) { return v != 0; });
                if (!any_active) break;
            }

            // Back-substitute Hessenberg & update X_blk += Z * y in cache-friendly 256-row tiles
            double est_max_col_rel = 0.0;
            bool any_remaining_active = false;
            for (int c = 0; c < qb; ++c) {
                if (col_active[c]) any_remaining_active = true;
                if (norm_B_col[c] > 0.0) {
                    est_max_col_rel = std::max(est_max_col_rel,
                                               std::abs(g_rhs[c][k_eff]) / norm_B_col[c]);
                }
            }

            std::vector<std::vector<c64>> y_all(qb);
            for (int c = 0; c < qb; ++c) {
                if (norm_B_col[c] > 0.0) {
                    back_substitute_hessenberg(k_eff, m + 1, H_col[c], g_rhs[c], y_all[c]);
                }
            }
            constexpr int kTileRows = 256;
            const int n_tiles = (N + kTileRows - 1) / kTileRows;
            parallel_for(0, n_tiles, [&](int t_idx) {
                const int r0 = t_idx * kTileRows;
                const int blk = std::min(kTileRows, N - r0);
                double acc_re[kTileRows];
                double acc_im[kTileRows];
                for (int c = 0; c < qb; ++c) {
                    if (norm_B_col[c] == 0.0) continue;
                    std::fill_n(acc_re, blk, 0.0);
                    std::fill_n(acc_im, blk, 0.0);
                    auto Zv = Z_cols[c].view();
                    for (int i = 0; i < k_eff; ++i) {
                        const double yr = y_all[c][i].real();
                        const double yi = y_all[c][i].imag();
                        const TBasis* zr = Zv.row_re(i) + r0;
                        const TBasis* zi = Zv.row_im(i) + r0;
                        for (int k = 0; k < blk; ++k) {
                            double zre = static_cast<double>(zr[k]);
                            double zim = static_cast<double>(zi[k]);
                            acc_re[k] += zre * yr - zim * yi;
                            acc_im[k] += zre * yi + zim * yr;
                        }
                    }
                    for (int k = 0; k < blk; ++k) {
                        X_blk[static_cast<size_t>(r0 + k) * qb + c] += c64(acc_re[k], acc_im[k]);
                    }
                }
            }, 1);
            ++cycles;

            bool check_f64_now =
                use_inner_f64 ||
                (cfg.precision != PrecisionMode::FP32 &&
                 (!any_remaining_active || total_iters >= max_iters ||
                  est_max_col_rel <= std::max(5e-4, 8.0 * cfg.tol) ||
                  cycles_since_f64 >= 6));

            if (check_f64_now) {
                eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, qb, is_reciprocity,
                                        B_blk.data(), X_blk.data(), R_blk.data(), tmp1_64, tmp2_64);
                cycles_since_f64 = 0;
            } else {
                eval_fp32_residual();
                ++cycles_since_f64;
            }
            r_norm = frob_norm_f64(R_blk.data(), sz_b);
            rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;

            if (!check_f64_now && cfg.precision != PrecisionMode::FP32 &&
                ((rel_res <= cfg.tol) || total_iters >= max_iters)) {
                eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, qb, is_reciprocity,
                                        B_blk.data(), X_blk.data(), R_blk.data(), tmp1_64, tmp2_64);
                cycles_since_f64 = 0;
                r_norm = frob_norm_f64(R_blk.data(), sz_b);
                rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;
            }
            tel.sample();
        }

        // Record scaled norms and restore original column scales when writing out.C_total
        std::vector<double> col_r_norm_scaled;
        compute_col_norms_rowmajor_f64(N, qb, R_blk.data(), col_r_norm_scaled);
        for (int c = 0; c < qb; ++c) {
            all_col_scales[col0 + c] = col_scale[c];
            all_col_bn_scaled[col0 + c] = norm_B_col[c];
            all_col_rn_scaled[col0 + c] = col_r_norm_scaled[c];
        }

        parallel_for(0, N, [&](int r) {
            const c64* src_r = X_blk.data() + static_cast<size_t>(r) * qb;
            c64* dst_r = out.C_total.data() + static_cast<size_t>(r) * q_total + col0;
            for (int c = 0; c < qb; ++c) {
                double sc = col_scale[c];
                dst_r[c] = (sc > 0.0) ? c64(src_r[c].real() * sc, src_r[c].imag() * sc)
                                      : c64(0.0, 0.0);
            }
        }, 256);

        max_iters_used = std::max(max_iters_used, total_iters);
        max_cycles_used = std::max(max_cycles_used, cycles);
    }

    tel.sample();
    double max_global_scale = 0.0;
    for (double sc : all_col_scales) {
        if (sc > max_global_scale) max_global_scale = sc;
    }
    double sum_b_norm2 = 0.0;
    double sum_r_norm2 = 0.0;
    if (max_global_scale > 0.0) {
        for (int c = 0; c < q_total; ++c) {
            double ratio = all_col_scales[c] / max_global_scale;
            double bn = ratio * all_col_bn_scaled[c];
            double rn = ratio * all_col_rn_scaled[c];
            sum_b_norm2 += bn * bn;
            sum_r_norm2 += rn * rn;
        }
    }
    double global_rel_res = (sum_b_norm2 > 0.0) ? std::sqrt(sum_r_norm2 / sum_b_norm2) : 0.0;
    out.timings.preconditioner_ms = precond_ms;
    out.timings.iterations = max_iters_used;
    out.timings.restart_cycles = max_cycles_used;
    out.timings.final_rel_residual = global_rel_res;
    out.timings.solve_ms = tel.elapsed_ms();
    out.timings.total_ms = out.timings.solve_ms;
    out.timings.host_rss_mib = tel.peak_rss_mib;
    out.timings.gpu_vram_mib = tel.peak_vram_mib;
    out.timings.method_used = method_to_string(method);
    out.timings.device_used = "CPU";
    out.timings.precision_used = precision_to_string(cfg.precision);
    return out;
}

SolverOutput solve_fgmres_core(const ClusterSpec& cluster,
                               const AtomLayout& lay,
                               const RTRPlan& plan,
                               const FmmPlan* fmm_plan,
                               const std::vector<c64>& t_diag,
                               const c64* B_row,
                               int q,
                               int anchor_atom,
                               bool is_reciprocity,
                               SolverMethod method,
                               const SolverConfig& cfg,
                               const std::vector<c64>* warm_guess,
                               StageTelemetry& tel,
                               ScanWorkspace* scan_ws) {
    if (cfg.precision == PrecisionMode::FP64) {
        return solve_fgmres_batch_typed<double>(
            cluster, lay, plan, fmm_plan, t_diag, B_row, q, anchor_atom, is_reciprocity,
            method, cfg, warm_guess, tel, scan_ws);
    }
    return solve_fgmres_batch_typed<float>(
        cluster, lay, plan, fmm_plan, t_diag, B_row, q, anchor_atom, is_reciprocity,
        method, cfg, warm_guess, tel, scan_ws);
}

// ============================================================================
// Optical-Theorem Convergent Born Series (Osnabrugge et al., JCP 322, 113, 2016)
// ============================================================================
// Forward:     (I - T G^0) C = C0 => C = C0 + F where P(G0 - T^{-1})F = -P G0 C0.
// Reciprocity: (I - (G^0)^T T) W = P => set C_hat = T W solving (I - T (G^0)^T) C_hat = T P,
//              then W = P + (G^0)^T C_hat (exact identity!).
SolverOutput solve_cbs_core(const AtomLayout& lay,
                            const RTRPlan& plan,
                            const FmmPlan* fmm_plan,
                            const std::vector<c64>& t_diag,
                            const c64* B_row,
                            int q,
                            bool is_reciprocity,
                            const SolverConfig& cfg,
                            const std::vector<c64>* warm_guess,
                            StageTelemetry& tel) {
    int N = lay.n_dim;
    size_t sz = static_cast<size_t>(N) * q;
    const double weak_thresh = std::max(0.08, cfg.cbs_t_cutoff);

    std::vector<int> is_weak(N, 0);
    std::vector<c64> p_diag(N, c64(0.0, 0.0));
    std::vector<c64> inv_t_diag(N, c64(0.0, 0.0));
    for (int i = 0; i < N; ++i) {
        double t_abs = std::abs(t_diag[i]);
        if (t_abs < weak_thresh) {
            is_weak[i] = 1;
            p_diag[i] = -t_diag[i];
        } else {
            is_weak[i] = 0;
            c64 inv_t = 1.0 / t_diag[i];
            inv_t_diag[i] = inv_t;
            double neg_re = -inv_t.real();
            double p_val = (neg_re > 1e-12) ? (1.0 / neg_re) : (1.0 / std::abs(inv_t));
            p_diag[i] = c64(p_val, 0.0);
        }
    }

    // Subnormal-safe per-column componentwise scaling: scale = max(max|re|, max|im|)
    std::vector<double> col_scale(q, 0.0);
    for (int r = 0; r < N; ++r) {
        const c64* row = B_row + static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            double re = row[c].real();
            double im = row[c].imag();
            if (!std::isfinite(re) || !std::isfinite(im)) {
                throw std::invalid_argument("solve_cbs_core: non-finite RHS entry");
            }
            double ar = std::abs(re);
            double ai = std::abs(im);
            if (ar > col_scale[c]) col_scale[c] = ar;
            if (ai > col_scale[c]) col_scale[c] = ai;
        }
    }
    std::vector<c64> B_scaled(sz, c64(0.0, 0.0));
    parallel_for(0, N, [&](int r) {
        size_t base = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            double sc = col_scale[c];
            if (sc > 0.0) {
                B_scaled[base + c] =
                    c64(B_row[base + c].real() / sc, B_row[base + c].imag() / sc);
            }
        }
    }, 256);

    // Source term for CBS iteration: C_eff0 = B_scaled (Forward) or T * B_scaled (Reciprocity)
    std::vector<c64> C_eff0(sz);
    if (!is_reciprocity) {
        std::copy_n(B_scaled.data(), sz, C_eff0.data());
    } else {
        parallel_for(0, N, [&](int r) {
            c64 td = t_diag[r];
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) C_eff0[base + c] = td * B_scaled[base + c];
        }, 256);
    }

    std::vector<c64> g0_c0(sz), p_b_cbs(sz), F(sz, c64(0.0, 0.0));
    std::vector<c64> r_vec(sz), w_vec(sz), tmp1(sz), tmp2(sz), C_hat(sz);

    apply_prop_f64(plan, fmm_plan, cfg.device, C_eff0.data(), g0_c0.data(), q, is_reciprocity);
    parallel_for(0, N, [&](int r) {
        c64 pv = p_diag[r];
        size_t base = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) p_b_cbs[base + c] = -(pv * g0_c0[base + c]);
    }, 256);

    if (warm_guess != nullptr && warm_guess->size() == sz) {
        if (!is_reciprocity) {
            parallel_for(0, N, [&](int r) {
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    double sc = col_scale[c];
                    if (sc > 0.0) {
                        c64 wv((*warm_guess)[base + c].real() / sc,
                               (*warm_guess)[base + c].imag() / sc);
                        F[base + c] = (std::isfinite(wv.real()) && std::isfinite(wv.imag()))
                                          ? (wv - C_eff0[base + c])
                                          : c64(0.0, 0.0);
                    }
                }
            }, 256);
        } else {
            parallel_for(0, N, [&](int r) {
                c64 td = t_diag[r];
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    double sc = col_scale[c];
                    if (sc > 0.0) {
                        c64 wv((*warm_guess)[base + c].real() / sc,
                               (*warm_guess)[base + c].imag() / sc);
                        F[base + c] = (std::isfinite(wv.real()) && std::isfinite(wv.imag()))
                                          ? (td * wv - C_eff0[base + c])
                                          : c64(0.0, 0.0);
                    }
                }
            }, 256);
        }
    } else if (cfg.use_r0_start) {
        // Optimal 1-parameter initial guess x = alpha * B_scaled minimizing ||B_scaled - alpha * (A B_scaled)||_2.
        std::vector<c64> ab_vec(sz);
        eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, q, is_reciprocity,
                                B_scaled.data(), B_scaled.data(), ab_vec.data(), tmp1, tmp2);
        std::vector<c64> alpha_col(q, c64(0.0, 0.0));
        for (int c = 0; c < q; ++c) {
            c64 num(0.0, 0.0);
            double den = 0.0;
            for (int r = 0; r < N; ++r) {
                size_t id = static_cast<size_t>(r) * q + c;
                c64 bc = B_scaled[id];
                c64 wc = bc - ab_vec[id]; // A * B_scaled
                num += std::conj(wc) * bc;
                den += std::norm(wc);
            }
            alpha_col[c] = (den > 1e-30) ? (num / den) : c64(0.0, 0.0);
        }
        if (!is_reciprocity) {
            parallel_for(0, N, [&](int r) {
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) F[base + c] = alpha_col[c] * B_scaled[base + c] - C_eff0[base + c];
            }, 256);
        } else {
            parallel_for(0, N, [&](int r) {
                c64 td = t_diag[r];
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    F[base + c] = td * (alpha_col[c] * B_scaled[base + c]) - C_eff0[base + c];
                }
            }, 256);
        }
    }

    auto eval_PW = [&](const std::vector<c64>& x_in, std::vector<c64>& out_w, bool sub_b) {
        apply_prop_f64(plan, fmm_plan, cfg.device, x_in.data(), tmp1.data(), q, is_reciprocity);
        parallel_for(0, N, [&](int r) {
            int weak = is_weak[r];
            c64 td = t_diag[r];
            c64 invt = inv_t_diag[r];
            c64 pv = p_diag[r];
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) {
                size_t id = base + c;
                c64 val = weak ? (x_in[id] - td * tmp1[id])
                               : (pv * (tmp1[id] - invt * x_in[id]));
                if (sub_b) val -= p_b_cbs[id];
                out_w[id] = val;
            }
        }, 256);
    };

    const double b_norm = frob_norm_f64(B_scaled.data(), sz);
    const double eff0_n = is_reciprocity ? frob_norm_f64(C_eff0.data(), sz) : 0.0;
    double rel_res = 1.0;
    int iters = 0;
    int max_iters = std::max(1, cfg.max_iters);
    bool fixed_alpha = (cfg.cbs_alpha_re != 0.0 || cfg.cbs_alpha_im != 0.0);
    c64 user_alpha(cfg.cbs_alpha_re, cfg.cbs_alpha_im);
    std::vector<c64> alpha_col(q, user_alpha);
    const int cbs_nt = (sz >= 4096) ? std::min(effective_num_threads(), std::max(1, N / 256)) : 1;
    std::vector<c64> cbs_p_num(static_cast<size_t>(cbs_nt) * q, c64(0.0, 0.0));
    std::vector<double> cbs_p_den(static_cast<size_t>(cbs_nt) * q, 0.0);

    eval_PW(F, r_vec, true);
    auto recover_solution = [&]() {
        parallel_for(0, N, [&](int r) {
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) C_hat[base + c] = C_eff0[base + c] + F[base + c];
        }, 256);
    };

    auto eval_cbs_outer_rel = [&]() -> double {
        recover_solution();
        if (!is_reciprocity) {
            eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, q, false,
                                    B_scaled.data(), C_hat.data(), tmp1.data(), tmp2, g0_c0);
            double r_true = frob_norm_f64(tmp1.data(), sz);
            return (b_norm > 0.0) ? (r_true / b_norm) : 0.0;
        }
        apply_prop_f64(plan, fmm_plan, cfg.device, C_hat.data(), tmp2.data(), q, true);
        double err2 = 0.0;
        if (cbs_nt > 1) {
            std::vector<double> err_part(cbs_nt, 0.0);
            parallel_for(0, cbs_nt, [&](int tid) {
                int r0 = (N * tid) / cbs_nt;
                int r1 = (N * (tid + 1)) / cbs_nt;
                double le = 0.0;
                for (int r = r0; r < r1; ++r) {
                    c64 td = t_diag[r];
                    size_t base = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) {
                        le += std::norm(C_eff0[base + c] -
                                        (C_hat[base + c] - td * tmp2[base + c]));
                    }
                }
                err_part[tid] = le;
            }, 1);
            for (double v : err_part) err2 += v;
        } else {
            for (int r = 0; r < N; ++r) {
                c64 td = t_diag[r];
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    err2 += std::norm(C_eff0[base + c] -
                                      (C_hat[base + c] - td * tmp2[base + c]));
                }
            }
        }
        return (eff0_n > 0.0) ? (std::sqrt(err2) / eff0_n) : 0.0;
    };

    double prev_check_rel = std::numeric_limits<double>::infinity();
    double best_rel = std::numeric_limits<double>::infinity();
    std::vector<c64> best_F = F;
    bool trigger_rescue = false;

    for (int it = 0; it < max_iters; ++it) {
        if (it % 10 == 0) {
            rel_res = eval_cbs_outer_rel();
            if (std::isfinite(rel_res) && rel_res < best_rel) {
                best_rel = rel_res;
                best_F = F;
            }
            if (rel_res <= cfg.tol) break;
            if (cfg.cbs_use_osnabrugge_shift && it >= 10) {
                if (!std::isfinite(rel_res) || rel_res > 0.85 * prev_check_rel ||
                    rel_res > 1.05 * best_rel) {
                    if (std::isfinite(best_rel) && best_rel < rel_res) {
                        F = best_F;
                        eval_PW(F, r_vec, true);
                        rel_res = best_rel;
                    }
                    trigger_rescue = true;
                    break;
                }
            }
            prev_check_rel = rel_res;
        }

        if (fixed_alpha) {
            if (it > 0) eval_PW(F, r_vec, true);
            parallel_for(0, N, [&](int r) {
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) F[base + c] -= user_alpha * r_vec[base + c];
            }, 256);
        } else {
            if (it > 0 && (it % 25 == 0)) eval_PW(F, r_vec, true);
            eval_PW(r_vec, w_vec, false);
            if (cbs_nt > 1) {
                std::fill(cbs_p_num.begin(), cbs_p_num.end(), c64(0.0, 0.0));
                std::fill(cbs_p_den.begin(), cbs_p_den.end(), 0.0);
                parallel_for(0, cbs_nt, [&](int tid) {
                    int r0 = (N * tid) / cbs_nt;
                    int r1 = (N * (tid + 1)) / cbs_nt;
                    c64* ln = cbs_p_num.data() + static_cast<size_t>(tid) * q;
                    double* ld = cbs_p_den.data() + static_cast<size_t>(tid) * q;
                    for (int r = r0; r < r1; ++r) {
                        size_t base = static_cast<size_t>(r) * q;
                        for (int c = 0; c < q; ++c) {
                            c64 wc = w_vec[base + c];
                            ln[c] += std::conj(wc) * r_vec[base + c];
                            ld[c] += std::norm(wc);
                        }
                    }
                }, 1);
                for (int c = 0; c < q; ++c) {
                    c64 num(0.0, 0.0);
                    double den = 0.0;
                    for (int tid = 0; tid < cbs_nt; ++tid) {
                        num += cbs_p_num[static_cast<size_t>(tid) * q + c];
                        den += cbs_p_den[static_cast<size_t>(tid) * q + c];
                    }
                    alpha_col[c] = (den > 1e-35) ? (num / den) : c64(0.0, 0.0);
                }
            } else {
                for (int c = 0; c < q; ++c) {
                    c64 num(0.0, 0.0);
                    double den = 0.0;
                    for (int r = 0; r < N; ++r) {
                        size_t id = static_cast<size_t>(r) * q + c;
                        num += std::conj(w_vec[id]) * r_vec[id];
                        den += std::norm(w_vec[id]);
                    }
                    alpha_col[c] = (den > 1e-35) ? (num / den) : c64(0.0, 0.0);
                }
            }
            parallel_for(0, N, [&](int r) {
                size_t base = static_cast<size_t>(r) * q;
                for (int c = 0; c < q; ++c) {
                    c64 a = alpha_col[c];
                    F[base + c] -= a * r_vec[base + c];
                    r_vec[base + c] -= a * w_vec[base + c];
                }
            }, 256);
        }
        ++iters;
    }

    // Osnabrugge / g1opt complex-shift rescue on PW when 1-step CBS stalls
    if (trigger_rescue && rel_res > cfg.tol && iters < max_iters && N > 0) {
        eval_PW(F, r_vec, true);

        // 1) Compact m=10 Arnoldi Ritz-hull omega_opt search on PW
        const int m_arn = std::max(2, std::min(std::max(4, cfg.omega_arnoldi_m), N));
        std::vector<c64> V_arn(static_cast<size_t>(m_arn + 1) * N, c64(0.0, 0.0));
        std::vector<c64> H_arn(static_cast<size_t>(m_arn) * m_arn, c64(0.0, 0.0));
        std::vector<c64> g_arn(N);

        double seed_n2 = 0.0;
        for (int c = 0; c < q && seed_n2 < 1e-300; ++c) {
            seed_n2 = 0.0;
            for (int r = 0; r < N; ++r) {
                V_arn[r] = -r_vec[static_cast<size_t>(r) * q + c];
                seed_n2 += std::norm(V_arn[r]);
            }
        }
        if (seed_n2 < 1e-300) {
            seed_n2 = 0.0;
            for (int r = 0; r < N; ++r) {
                V_arn[r] = c64(std::cos(0.37 * r + 0.11), std::sin(0.53 * r - 0.17));
                seed_n2 += std::norm(V_arn[r]);
            }
        }
        double inv_sn = 1.0 / std::sqrt(seed_n2);
        for (int r = 0; r < N; ++r) V_arn[r] *= inv_sn;

        int m_actual = 0;
        for (int j = 0; j < m_arn; ++j) {
            m_actual = j + 1;
            const c64* vj = V_arn.data() + static_cast<size_t>(j) * N;
            c64* w = V_arn.data() + static_cast<size_t>(j + 1) * N;
            apply_prop_f64(plan, fmm_plan, cfg.device, vj, g_arn.data(), 1, is_reciprocity);
            for (int r = 0; r < N; ++r) {
                w[r] = is_weak[r] ? (vj[r] - t_diag[r] * g_arn[r])
                                  : (p_diag[r] * (g_arn[r] - inv_t_diag[r] * vj[r]));
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i <= j; ++i) {
                    const c64* vi = V_arn.data() + static_cast<size_t>(i) * N;
                    c64 hij(0.0, 0.0);
                    for (int r = 0; r < N; ++r) hij += std::conj(vi[r]) * w[r];
                    H_arn[static_cast<size_t>(j) * m_arn + i] += hij;
                    for (int r = 0; r < N; ++r) w[r] -= hij * vi[r];
                }
            }
            double hn = frob_norm_f64(w, N);
            if (hn < 1e-13) break;
            if (j + 1 < m_arn) H_arn[static_cast<size_t>(j) * m_arn + (j + 1)] = c64(hn, 0.0);
            double inv_h = 1.0 / hn;
            for (int r = 0; r < N; ++r) w[r] *= inv_h;
        }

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
            double g1_prev = rel_res;
            int g1_lim = std::min(max_iters, iters + 50);
            for (int k = 0; iters < g1_lim; ++k) {
                if (k > 0 && k % 10 == 0) {
                    rel_res = eval_cbs_outer_rel();
                    if (std::isfinite(rel_res) && rel_res < best_rel) {
                        best_rel = rel_res;
                        best_F = F;
                    }
                    if (rel_res <= cfg.tol) break;
                    if (!std::isfinite(rel_res) || rel_res > 0.90 * g1_prev) {
                        if (std::isfinite(best_rel) && best_rel < rel_res) {
                            F = best_F;
                            rel_res = best_rel;
                        }
                        break;
                    }
                    g1_prev = rel_res;
                }
                eval_PW(F, r_vec, true);
                parallel_for(0, N, [&](int r) {
                    size_t base = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) F[base + c] -= omega_opt * r_vec[base + c];
                }, 256);
                ++iters;
            }
            if (rel_res > cfg.tol) {
                rel_res = eval_cbs_outer_rel();
                if (std::isfinite(rel_res) && rel_res < best_rel) {
                    best_rel = rel_res;
                    best_F = F;
                }
            }
        }

        // 3) Minimal-residual restarted GMRES(32) directly on the PW operator when spectrum
        //    encircles origin or g1opt needs Krylov acceleration
        if (rel_res > cfg.tol && iters < max_iters) {
            const int m_res = std::max(2, std::min(32, N));
            std::vector<std::vector<c64>> V_g(m_res + 1, std::vector<c64>(sz, c64(0.0, 0.0)));
            std::vector<std::vector<c64>> H_g(q, std::vector<c64>(static_cast<size_t>(m_res + 1) * m_res));
            std::vector<std::vector<double>> cs_g(q, std::vector<double>(m_res, 1.0));
            std::vector<std::vector<c64>> sn_g(q, std::vector<c64>(m_res, c64(0.0, 0.0)));
            std::vector<std::vector<c64>> g_g(q, std::vector<c64>(m_res + 1, c64(0.0, 0.0)));
            std::vector<double> rmax_col(q, 0.0);
            std::vector<double> r_unit_col(q, 0.0);
            std::vector<double> r0_col(q, 0.0);
            std::vector<int> col_act(q, 1);

            while (iters < max_iters && rel_res > cfg.tol) {
                eval_PW(F, r_vec, true);
                std::fill(rmax_col.begin(), rmax_col.end(), 0.0);
                std::fill(r_unit_col.begin(), r_unit_col.end(), 0.0);
                std::fill(r0_col.begin(), r0_col.end(), 0.0);
                for (int r = 0; r < N; ++r) {
                    size_t base = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) {
                        double ar = std::abs(r_vec[base + c].real());
                        double ai = std::abs(r_vec[base + c].imag());
                        if (ar > rmax_col[c]) rmax_col[c] = ar;
                        if (ai > rmax_col[c]) rmax_col[c] = ai;
                    }
                }
                for (int r = 0; r < N; ++r) {
                    size_t base = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) {
                        double sc = rmax_col[c];
                        if (sc > 0.0) {
                            c64 scaled(r_vec[base + c].real() / sc, r_vec[base + c].imag() / sc);
                            r_unit_col[c] += std::norm(scaled);
                        }
                    }
                }
                bool any_act = false;
                for (int c = 0; c < q; ++c) {
                    r_unit_col[c] = std::sqrt(r_unit_col[c]);
                    r0_col[c] = (rmax_col[c] > 0.0) ? (rmax_col[c] * r_unit_col[c]) : 0.0;
                    col_act[c] = (rmax_col[c] > 0.0 && r_unit_col[c] > 0.0) ? 1 : 0;
                    if (col_act[c]) any_act = true;
                    std::fill(H_g[c].begin(), H_g[c].end(), c64(0.0, 0.0));
                    std::fill(g_g[c].begin(), g_g[c].end(), c64(0.0, 0.0));
                    g_g[c][0] = c64(col_act[c] ? 1.0 : 0.0, 0.0);
                }
                if (!any_act) break;

                parallel_for(0, N, [&](int r) {
                    size_t base = static_cast<size_t>(r) * q;
                    for (int c = 0; c < q; ++c) {
                        if (col_act[c]) {
                            double rmax = rmax_col[c];
                            double unorm = r_unit_col[c];
                            V_g[0][base + c] =
                                c64(-(r_vec[base + c].real() / rmax) / unorm,
                                    -(r_vec[base + c].imag() / rmax) / unorm);
                        } else {
                            V_g[0][base + c] = c64(0.0, 0.0);
                        }
                    }
                }, 256);

                int k_eff = 0;
                for (int j = 0; j < m_res && iters < max_iters; ++j) {
                    eval_PW(V_g[j], w_vec, false);
                    ++iters;
                    k_eff = j + 1;

                    bool still_active = false;
                    for (int c = 0; c < q; ++c) {
                        if (!col_act[c]) {
                            for (int r = 0; r < N; ++r) {
                                V_g[j + 1][static_cast<size_t>(r) * q + c] = c64(0.0, 0.0);
                            }
                            continue;
                        }
                        c64* hcol = H_g[c].data() + static_cast<size_t>(j) * (m_res + 1);
                        for (int pass = 0; pass < 2; ++pass) {
                            for (int i = 0; i <= j; ++i) {
                                c64 hij(0.0, 0.0);
                                for (int r = 0; r < N; ++r) {
                                    size_t id = static_cast<size_t>(r) * q + c;
                                    hij += std::conj(V_g[i][id]) * w_vec[id];
                                }
                                hcol[i] += hij;
                                for (int r = 0; r < N; ++r) {
                                    size_t id = static_cast<size_t>(r) * q + c;
                                    w_vec[id] -= hij * V_g[i][id];
                                }
                            }
                        }
                        double wn2 = 0.0;
                        for (int r = 0; r < N; ++r) wn2 += std::norm(w_vec[static_cast<size_t>(r) * q + c]);
                        double hn = std::sqrt(wn2);
                        hcol[j + 1] = c64(hn, 0.0);
                        apply_givens_step(j, hcol, cs_g[c], sn_g[c], g_g[c]);

                        if (hn > 1e-14 * std::max(1.0, r0_col[c])) {
                            double inv_h = 1.0 / hn;
                            for (int r = 0; r < N; ++r) {
                                size_t id = static_cast<size_t>(r) * q + c;
                                V_g[j + 1][id] = w_vec[id] * inv_h;
                            }
                        } else {
                            for (int r = 0; r < N; ++r) {
                                V_g[j + 1][static_cast<size_t>(r) * q + c] = c64(0.0, 0.0);
                            }
                            col_act[c] = 0;
                        }
                        if (std::abs(g_g[c][j + 1]) <= 0.25 * cfg.tol) {
                            col_act[c] = 0;
                        }
                        if (col_act[c]) still_active = true;
                    }
                    if (!still_active) break;
                }

                std::vector<c64> y_c;
                for (int c = 0; c < q; ++c) {
                    if (rmax_col[c] == 0.0 || r_unit_col[c] == 0.0) continue;
                    back_substitute_hessenberg(k_eff, m_res + 1, H_g[c], g_g[c], y_c);
                    for (int i = 0; i < k_eff; ++i) {
                        c64 yi = (y_c[i] * r_unit_col[c]) * rmax_col[c];
                        for (int r = 0; r < N; ++r) {
                            size_t id = static_cast<size_t>(r) * q + c;
                            F[id] += yi * V_g[i][id];
                        }
                    }
                }

                rel_res = eval_cbs_outer_rel();
                if (std::isfinite(rel_res) && rel_res < best_rel) {
                    best_rel = rel_res;
                    best_F = F;
                }
                if (!std::isfinite(rel_res)) break;
            }
        }
    }

    if (std::isfinite(best_rel) && best_rel < rel_res) {
        F = std::move(best_F);
    }

    recover_solution();
    std::vector<c64> X_out(sz);
    if (!is_reciprocity) {
        X_out = std::move(C_hat);
    } else {
        // Recover W = P + (G^0)^T C_hat
        apply_prop_f64(plan, fmm_plan, cfg.device, C_hat.data(), tmp1.data(), q, true);
        parallel_for(0, N, [&](int r) {
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) X_out[base + c] = B_scaled[base + c] + tmp1[base + c];
        }, 256);
    }

    eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, q, is_reciprocity,
                            B_scaled.data(), X_out.data(), tmp1.data(), tmp2, g0_c0);
    std::vector<double> norm_B_col, norm_R_col;
    compute_col_norms_rowmajor_f64(N, q, B_scaled.data(), norm_B_col);
    compute_col_norms_rowmajor_f64(N, q, tmp1.data(), norm_R_col);
    double max_global_scale = 0.0;
    for (double sc : col_scale) {
        if (sc > max_global_scale) max_global_scale = sc;
    }
    double sum_b_rel2 = 0.0, sum_r_rel2 = 0.0;
    if (max_global_scale > 0.0) {
        for (int c = 0; c < q; ++c) {
            double ratio = col_scale[c] / max_global_scale;
            double bn = ratio * norm_B_col[c];
            double rn = ratio * norm_R_col[c];
            sum_b_rel2 += bn * bn;
            sum_r_rel2 += rn * rn;
        }
    }
    rel_res = (sum_b_rel2 > 0.0) ? std::sqrt(sum_r_rel2 / sum_b_rel2) : 0.0;

    parallel_for(0, N, [&](int r) {
        size_t base = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            double sc = col_scale[c];
            X_out[base + c] = (sc > 0.0)
                                  ? c64(X_out[base + c].real() * sc, X_out[base + c].imag() * sc)
                                  : c64(0.0, 0.0);
        }
    }, 256);

    SolverOutput out;
    out.n_atoms = lay.n_atoms;
    out.n_dim = N;
    out.q_rhs = q;
    out.formulation_used = is_reciprocity ? Formulation::Reciprocity : Formulation::Forward;
    out.C_direct.assign(B_row, B_row + sz);
    out.C_total = std::move(X_out);

    tel.sample();
    out.timings.iterations = iters;
    out.timings.final_rel_residual = rel_res;
    out.timings.solve_ms = tel.elapsed_ms();
    out.timings.total_ms = out.timings.solve_ms;
    out.timings.host_rss_mib = tel.peak_rss_mib;
    out.timings.gpu_vram_mib = tel.peak_vram_mib;
    out.timings.method_used = "CBS";
    out.timings.device_used = "CPU";
    out.timings.precision_used = precision_to_string(cfg.precision);
    return out;
}

// ============================================================================
// Auto Solver Dispatch
// ============================================================================
SolverMethod resolve_solver_method(const SolverConfig& cfg,
                                   const RTRPlan& plan,
                                   const FmmPlan* fmm_plan,
                                   const TMatrixTable& tmat,
                                   int energy_idx,
                                   int n_dim,
                                   int q_rhs,
                                   bool use_gpu,
                                   bool is_reciprocity,
                                   double& est_rho_out) {
    est_rho_out = 0.0;
    if (cfg.method == SolverMethod::EdgeDP || cfg.method == SolverMethod::EdgeDP_DAG) {
        throw std::invalid_argument(
            "solve_ms: SolverMethod::EdgeDP/EdgeDP_DAG produces detector amplitudes directly; use run_edgedp, solve_edgedp_dag_cpu, or run_ped_scan");
    }
    if (cfg.method != SolverMethod::Auto) return cfg.method;

    const bool use_fmm = (fmm_plan != nullptr);
    const size_t n_sz = static_cast<size_t>(std::max(0, n_dim));
    const size_t b_vram = (use_gpu && cuda_available())
                              ? vram_budget_bytes_from_free(static_cast<size_t>(gpu_vram_free_mib() * 1024.0 * 1024.0))
                              : 0;

    // §4.3 Rule 2: Small non-FMM multi-RHS systems prefer CPU DenseLU FP32 to avoid launch overhead.
    if (!use_fmm && n_dim < 256 && q_rhs >= 8) {
        return SolverMethod::DenseLU;
    }

    // §4.3 Rule 3: High-RHS non-FMM direct solver rule when fitting VRAM/RAM budget.
    if (!use_fmm && q_rhs > std::max(64, n_dim / 20)) {
        const size_t sym_ldl_bytes = 4ULL * n_sz * (n_sz + 256ULL) + 64ULL * 1024 * 1024;
        const size_t lu_fp16_bytes = 4ULL * n_sz * n_sz + 64ULL * 1024 * 1024;
        const size_t lu_fp32_bytes = 8ULL * n_sz * n_sz + 64ULL * 1024 * 1024;
        if (use_gpu && b_vram > 0) {
            if (!is_reciprocity && sym_ldl_bytes <= b_vram) return SolverMethod::SymLDL;
            if (n_dim >= 2000 && lu_fp16_bytes <= b_vram) return SolverMethod::DenseLU_FP16;
            if (lu_fp32_bytes <= b_vram) return SolverMethod::DenseLU;
        } else if (n_dim <= 2048) {
            return SolverMethod::DenseLU;
        }
    }

    // §4.3 Rule 4/5: Default to FGMRES_P3_Ord2; escalate to P2_Core only at high spectral radius.
    // CBS is banned from Auto (FP64 vectors cost more VRAM than FGMRES(m=2) and stall without shift).
    est_rho_out = estimate_spectral_radius(plan, tmat, energy_idx, cfg.thermal_tmatrix, 3, fmm_plan);
    return (est_rho_out < 0.92) ? SolverMethod::FGMRES_P3_Ord2
                                : SolverMethod::FGMRES_P2_Core;
}

SolverOutput dispatch_cpu_solver(const ClusterSpec& cluster,
                                 const AtomLayout& lay,
                                 const RTRPlan& plan,
                                 const FmmPlan* fmm_plan,
                                 const TMatrixTable& tmat,
                                 int energy_idx,
                                 const std::vector<c64>& t_diag,
                                 const c64* B_row,
                                 int q,
                                 int anchor_atom,
                                 bool is_reciprocity,
                                 const SolverConfig& cfg,
                                 const std::vector<c64>* warm_guess,
                                 ScanWorkspace* scan_ws,
                                 bool force_cpu = false,
                                 const std::string& fallback_reason = "") {
    const bool use_gpu = force_cpu ? false : resolve_use_gpu(cfg.device, lay.n_dim);
    StageTelemetry tel(use_gpu);
    double est_rho = 0.0;
    SolverMethod chosen = resolve_solver_method(
        cfg, plan, fmm_plan, tmat, energy_idx, lay.n_dim, q, use_gpu, is_reciprocity, est_rho);

    const size_t expected_sz = static_cast<size_t>(lay.n_dim) * static_cast<size_t>(q);
    const c64* x_init =
        (warm_guess != nullptr && warm_guess->size() == expected_sz) ? warm_guess->data() : nullptr;

    std::string eff_fallback = fallback_reason;

    // Pin BLAS to one thread for the whole solve of every OpenMP-parallel solver. The guard is
    // reference counted, so nested guards inside parallel regions never touch the BLAS thread
    // pool and OpenMP x OpenBLAS pool thrashing (deadlock) cannot occur.
    std::optional<SingleThreadBlasGuard> outer_blas_guard;
    if (chosen != SolverMethod::DenseLU && chosen != SolverMethod::DenseLU_FP16) {
        outer_blas_guard.emplace();
    }

    if (cfg.enable_reflection_symmetry &&
        chosen != SolverMethod::SingleScattering &&
        chosen != SolverMethod::EdgeDP &&
        chosen != SolverMethod::EdgeDP_DAG) {
        SolverOutput refl_out;
        std::string refl_fb;
        if (solve_reflection_sectors_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q,
                                         cfg, is_reciprocity, refl_out, &refl_fb)) {
            if (refl_out.timings.method_used.empty()) {
                refl_out.timings.method_used = "Reflection2D";
            }
            refl_out.timings.requested_method = method_to_string(cfg.method);
            if (refl_out.timings.device_used.empty() || refl_out.timings.device_used == "unknown") {
                refl_out.timings.device_used = "CPU";
            }
            if (refl_out.timings.precision_used.empty() ||
                refl_out.timings.precision_used == "unknown") {
                refl_out.timings.precision_used = precision_to_string(cfg.precision);
            }
            if (refl_out.timings.fallback_reason.empty() && !eff_fallback.empty()) {
                refl_out.timings.fallback_reason = eff_fallback;
            }
            refl_out.timings.estimated_spectral_radius = est_rho;
            refl_out.timings.formulation_used = is_reciprocity ? "Reciprocity" : "Forward";
            refl_out.timings.propagator_used = propagator_name(plan, fmm_plan);
            refl_out.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
            refl_out.certificate = compute_error_certificate(
                cluster, lay, tmat, energy_idx, plan, fmm_plan,
                refl_out.timings.final_rel_residual, est_rho);
            validate_solver_output_finite(refl_out, "dispatch_cpu_solver(Reflection2D)");
            return refl_out;
        }
        if (eff_fallback.empty() && !refl_fb.empty()) {
            eff_fallback = refl_fb;
        }
    }

    SolverOutput out;
    switch (chosen) {
        case SolverMethod::SingleScattering:
            out = solve_ss_core(cluster, lay, plan, fmm_plan, t_diag, B_row, q, is_reciprocity, cfg, tel);
            break;
        case SolverMethod::DenseLU:
        case SolverMethod::DenseLU_FP16:
            out = solve_dense_lu_core(lay, plan, fmm_plan, t_diag, B_row, q, is_reciprocity, cfg, tel);
            break;
        case SolverMethod::FGMRES_P3_Ord2:
        case SolverMethod::FGMRES_P2_Core:
            out = solve_fgmres_core(cluster, lay, plan, fmm_plan, t_diag, B_row, q, anchor_atom,
                                    is_reciprocity, chosen, cfg, warm_guess, tel, scan_ws);
            break;
        case SolverMethod::CBS:
            out = solve_cbs_core(lay, plan, fmm_plan, t_diag, B_row, q, is_reciprocity, cfg, warm_guess, tel);
            break;
        case SolverMethod::SymLDL:
            out = solve_sym_ldl_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q, cfg,
                                    is_reciprocity, x_init);
            break;
        case SolverMethod::COCG:
            out = solve_cocg_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q, cfg,
                                 is_reciprocity, x_init);
            break;
        case SolverMethod::BiCGSTAB_Tree:
            out = solve_bicgstab_tree_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q, cfg,
                                          is_reciprocity, x_init);
            break;
        case SolverMethod::FGMRES_Tree:
            out = solve_fgmres_tree_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q, cfg,
                                        is_reciprocity, x_init);
            break;
        case SolverMethod::FGMRES_PMultigrid:
            out = solve_fgmres_pmultigrid_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q,
                                              cfg, is_reciprocity, x_init);
            break;
        case SolverMethod::OutwardSweep:
            out = solve_outward_sweep_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q, cfg,
                                          is_reciprocity, x_init);
            break;
        case SolverMethod::FGMRES_Sweep:
            out = solve_fgmres_sweep_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q, cfg,
                                         is_reciprocity, x_init);
            break;
        case SolverMethod::RenormSeries_Omega:
            out = solve_renorm_omega_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q, cfg,
                                         is_reciprocity, x_init);
            break;
        case SolverMethod::Block_PCOCR:
        case SolverMethod::Block_PCOCR_StarTree: {
            const bool use_star = (chosen == SolverMethod::Block_PCOCR_StarTree);
            std::vector<c64>* rec_b = nullptr;
            int* rec_k = nullptr;
            if (scan_ws != nullptr && cfg.pcocr_recycle_k > 0) {
                if (scan_ws->pcocr_recycle_dim != lay.n_dim) {
                    scan_ws->pcocr_recycle_basis.clear();
                    scan_ws->pcocr_recycle_cols = 0;
                    scan_ws->pcocr_recycle_dim = lay.n_dim;
                }
                rec_b = &scan_ws->pcocr_recycle_basis;
                rec_k = &scan_ws->pcocr_recycle_cols;
            }
            out = solve_block_pcocr_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q, cfg,
                                        is_reciprocity, use_star, x_init, rec_b, rec_k);
            break;
        }
        case SolverMethod::Tree_Cheb4_RRE:
            out = solve_tree_cheb4_rre_cpu(cluster, &plan, fmm_plan, tmat, energy_idx, B_row, q, cfg,
                                           is_reciprocity, x_init);
            break;
        default:
            throw std::invalid_argument("solve_ms: unsupported SolverMethod");
    }
    if (out.timings.method_used.empty()) {
        out.timings.method_used = method_to_string(chosen);
    }
    out.timings.requested_method = method_to_string(cfg.method);
    if (out.timings.device_used.empty() || out.timings.device_used == "unknown") {
        out.timings.device_used = "CPU";
    }
    if (out.timings.precision_used.empty() || out.timings.precision_used == "unknown") {
        out.timings.precision_used = precision_to_string(cfg.precision);
    }
    if (out.timings.fallback_reason.empty() && !eff_fallback.empty()) {
        out.timings.fallback_reason = eff_fallback;
    }

    out.timings.estimated_spectral_radius = est_rho;
    out.timings.formulation_used = is_reciprocity ? "Reciprocity" : "Forward";
    out.timings.propagator_used = propagator_name(plan, fmm_plan);
    out.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
    out.certificate = compute_error_certificate(
        cluster, lay, tmat, energy_idx, plan, fmm_plan, out.timings.final_rel_residual, est_rho);
    validate_solver_output_finite(out, "dispatch_cpu_solver");
    return out;
}

/// Dispatches single-center or coherent-orbital Forward multiple-scattering
/// solves to CUDA GPU (`solve_ms_fmm_gpu` for Damped-Helmholtz FMM per Greengard
/// & Huang 2002, or `solve_ms_gpu` for PairRTR/ShellGEMM per Saad 1993).
bool try_forward_gpu_solve(const ClusterSpec& cluster,
                           const AtomLayout& lay,
                           const RTRPlan& plan,
                           const FmmPlan* fmm_plan,
                           const InitialStateSpec& init_state,
                           int em,
                           const TMatrixTable& tmat,
                           int energy_idx,
                           const SolverConfig& cfg,
                           const std::vector<c64>* warm_guess,
                           SolverOutput& gpu_out,
                           std::string* fail_reason_out = nullptr) {
    validate_tmat_finite(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
    if (!resolve_use_gpu(cfg.device, lay.n_dim)) return false;
    const CudaBackendOps* ops = get_cuda_backend();
    if (!ops) {
        if (fail_reason_out) *fail_reason_out = "cuda_backend_missing";
        return false;
    }

    const bool use_fmm = (fmm_plan != nullptr);
    const bool is_sym_ldl = (cfg.method == SolverMethod::SymLDL);
    // Extended CPU-only solvers (COCG..EdgeDP_DAG, Block_PCOCR_StarTree, Tree_Cheb4_RRE)
    // always dispatch through dispatch_cpu_solver; Block_PCOCR & SymLDL have CUDA paths.
    if (static_cast<int>(cfg.method) >= static_cast<int>(SolverMethod::COCG) &&
        cfg.method != SolverMethod::Block_PCOCR) {
        if (fail_reason_out) *fail_reason_out = "gpu_unsupported_method";
        return false;
    }
    if (is_sym_ldl) {
        if (use_fmm || !ops->solve_sym_ldl_gpu) {
            if (fail_reason_out) *fail_reason_out = use_fmm ? "gpu_symldl_fmm_unsupported" : "gpu_symldl_unavailable";
            return false;
        }
    } else {
        if (use_fmm && !ops->solve_ms_fmm_gpu) {
            if (fail_reason_out) *fail_reason_out = "gpu_fmm_unavailable";
            return false;
        }
        if (!use_fmm && !ops->solve_ms_gpu) {
            if (fail_reason_out) *fail_reason_out = "gpu_rtr_unavailable";
            return false;
        }
    }

    InitialStateSpec eff_init = init_state;
    if (eff_init.coherent_terms.empty()) {
        eff_init.emitter_indices = {em};
        eff_init.emitter_weights.clear();
    }
    const ClusterSpec* cl_ptr = &cluster;
    ClusterSpec cl_eff;
    if (em != cluster.emitter_index) {
        cl_eff = cluster;
        cl_eff.emitter_index = em;
        cl_ptr = &cl_eff;
    }

    const bool ok =
        is_sym_ldl
            ? ops->solve_sym_ldl_gpu(*cl_ptr, eff_init, tmat, energy_idx, plan, cfg, warm_guess,
                                     gpu_out)
            : (use_fmm ? ops->solve_ms_fmm_gpu(*cl_ptr, eff_init, tmat, energy_idx, *fmm_plan, cfg,
                                               warm_guess, gpu_out)
                       : ops->solve_ms_gpu(*cl_ptr, eff_init, tmat, energy_idx, plan, cfg,
                                           warm_guess, gpu_out));
    if (!ok) {
        if (fail_reason_out && fail_reason_out->empty()) {
            *fail_reason_out = gpu_out.timings.fallback_reason.empty()
                                   ? "gpu_vram_or_dispatch_fallback"
                                   : gpu_out.timings.fallback_reason;
        }
        return false;
    }

    gpu_out.formulation_used = Formulation::Forward;
    gpu_out.timings.requested_method = method_to_string(cfg.method);
    if (gpu_out.timings.device_used.empty() || gpu_out.timings.device_used == "unknown") {
        gpu_out.timings.device_used = "GPU";
    }
    if (gpu_out.timings.precision_used.empty() || gpu_out.timings.precision_used == "unknown") {
        gpu_out.timings.precision_used = precision_to_string(cfg.precision);
    }
    if (gpu_out.timings.formulation_used.empty()) gpu_out.timings.formulation_used = "Forward";
    if (gpu_out.timings.propagator_used.empty()) {
        gpu_out.timings.propagator_used = use_fmm ? "FmmOctree" : propagator_name(plan, nullptr);
    }
    if (gpu_out.timings.simd_isa_used.empty()) gpu_out.timings.simd_isa_used = "CUDA";
    gpu_out.certificate = compute_error_certificate(
        cluster, lay, tmat, energy_idx, plan, fmm_plan, gpu_out.timings.final_rel_residual,
        gpu_out.timings.estimated_spectral_radius);
    validate_solver_output_finite(gpu_out, "try_forward_gpu_solve");
    return true;
}

/// Dispatches exact Helmholtz Reciprocity multiple-scattering solves
/// (I - (G^0)^T T) W = P (Pendry 1976; Barton & Shirley 1985) to device-resident
/// CUDA GPU (`solve_ms_reciprocity_gpu`) for both PairRTR/ShellGEMM and FMM.
bool try_reciprocity_gpu_solve(const ClusterSpec& cluster,
                               const AtomLayout& lay,
                               const RTRPlan& plan,
                               const FmmPlan* fmm_plan,
                               const TMatrixTable& tmat,
                               int energy_idx,
                               const c64* P_rhs,
                               int m_det,
                               int anchor_atom,
                               const SolverConfig& cfg,
                               const std::vector<c64>* warm_guess,
                               SolverOutput& gpu_out,
                               std::string* fail_reason_out = nullptr) {
    validate_tmat_finite(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
    if (!resolve_use_gpu(cfg.device, lay.n_dim)) return false;
    if (static_cast<int>(cfg.method) >= static_cast<int>(SolverMethod::SymLDL) &&
        cfg.method != SolverMethod::Block_PCOCR) {
        if (fail_reason_out) *fail_reason_out = "gpu_reciprocity_unsupported_method";
        return false;
    }
    const CudaBackendOps* ops = get_cuda_backend();
    if (!ops || !ops->solve_ms_reciprocity_gpu) {
        if (fail_reason_out) *fail_reason_out = "gpu_reciprocity_unavailable";
        return false;
    }

    if (!ops->solve_ms_reciprocity_gpu(cluster, lay.atom_lmax, lay.atom_offset, plan, fmm_plan, tmat,
                                       energy_idx, P_rhs, m_det, anchor_atom, cfg, warm_guess,
                                       gpu_out)) {
        if (fail_reason_out && fail_reason_out->empty()) {
            *fail_reason_out = gpu_out.timings.fallback_reason.empty()
                                   ? "gpu_vram_or_dispatch_fallback"
                                   : gpu_out.timings.fallback_reason;
        }
        return false;
    }
    gpu_out.formulation_used = Formulation::Reciprocity;
    gpu_out.timings.requested_method = method_to_string(cfg.method);
    if (gpu_out.timings.device_used.empty() || gpu_out.timings.device_used == "unknown") {
        gpu_out.timings.device_used = "GPU";
    }
    if (gpu_out.timings.precision_used.empty() || gpu_out.timings.precision_used == "unknown") {
        gpu_out.timings.precision_used = precision_to_string(cfg.precision);
    }
    if (gpu_out.timings.formulation_used.empty()) gpu_out.timings.formulation_used = "Reciprocity";
    if (gpu_out.timings.propagator_used.empty()) {
        gpu_out.timings.propagator_used = propagator_name(plan, fmm_plan);
    }
    if (gpu_out.timings.simd_isa_used.empty()) gpu_out.timings.simd_isa_used = "CUDA";
    gpu_out.certificate = compute_error_certificate(
        cluster, lay, tmat, energy_idx, plan, fmm_plan, gpu_out.timings.final_rel_residual,
        gpu_out.timings.estimated_spectral_radius);
    validate_solver_output_finite(gpu_out, "try_reciprocity_gpu_solve");
    return true;
}

// ============================================================================
// Dual-Weighted Residual (DWR) Adjoint Error Certificate Helpers
// ============================================================================
void apply_adjoint_op_f64(const RTRPlan& plan,
                          const FmmPlan* fmm_plan,
                          DeviceMode dev,
                          const std::vector<c64>& t_conj,
                          int N,
                          int q,
                          bool is_reciprocity,
                          const c64* X_row,
                          c64* Y_row,
                          std::vector<c64>& tmp1) {
    tmp1.resize(static_cast<size_t>(N) * q);
    if (!is_reciprocity) {
        // Forward dual: A^H = I - (G^0)^H * T^H
        parallel_for(0, N, [&](int r) {
            c64 tc = t_conj[r];
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) tmp1[base + c] = tc * X_row[base + c];
        }, 256);
        if (fmm_plan != nullptr) {
            apply_g0_fmm(*fmm_plan, tmp1.data(), Y_row, q, true, true);
        } else {
            bool done_gpu = false;
            if (dev == DeviceMode::GPU && resolve_use_gpu(dev, plan.n_dim)) {
                const CudaBackendOps* ops = get_cuda_backend();
                if (ops && ops->apply_g0_host_f64 &&
                    ops->apply_g0_host_f64(plan, tmp1.data(), Y_row, q, true, true)) {
                    done_gpu = true;
                }
            }
            if (!done_gpu) {
                apply_g0_cpu_f64(plan, tmp1.data(), Y_row, q, true, true);
            }
        }
        parallel_for(0, N, [&](int r) {
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) Y_row[base + c] = X_row[base + c] - Y_row[base + c];
        }, 256);
    } else {
        // Reciprocity dual: A^H = I - T^H * (G^0)^*
        if (fmm_plan != nullptr) {
            apply_g0_fmm(*fmm_plan, X_row, tmp1.data(), q, false, true);
        } else {
            bool done_gpu = false;
            if (dev == DeviceMode::GPU && resolve_use_gpu(dev, plan.n_dim)) {
                const CudaBackendOps* ops = get_cuda_backend();
                if (ops && ops->apply_g0_host_f64 &&
                    ops->apply_g0_host_f64(plan, X_row, tmp1.data(), q, false, true)) {
                    done_gpu = true;
                }
            }
            if (!done_gpu) {
                apply_g0_cpu_f64(plan, X_row, tmp1.data(), q, false, true);
            }
        }
        parallel_for(0, N, [&](int r) {
            c64 tc = t_conj[r];
            size_t base = static_cast<size_t>(r) * q;
            for (int c = 0; c < q; ++c) Y_row[base + c] = X_row[base + c] - tc * tmp1[base + c];
        }, 256);
    }
}

void solve_dual_fgmres_f64(const AtomLayout& lay,
                           const RTRPlan& plan,
                           const FmmPlan* fmm_plan,
                           const std::vector<c64>& t_diag,
                           const c64* D_row_full,
                           int q_total,
                           bool is_reciprocity,
                           const SolverConfig& cfg,
                           std::vector<c64>& Z_out) {
    const int N = lay.n_dim;
    const size_t sz_full = static_cast<size_t>(N) * q_total;
    Z_out.assign(sz_full, c64(0.0, 0.0));
    if (N == 0 || q_total == 0) return;

    SingleThreadBlasGuard blas_1t;
    const int m = std::clamp(std::max(24, cfg.gmres_restart), 4, std::max(4, std::min(64, N)));
    const int max_iters = std::max(400, cfg.max_iters * 2);
    const double dual_tol = 1e-12;

    std::vector<c64> t_conj(N);
    std::vector<c32> t_conj32(N);
    for (int i = 0; i < N; ++i) {
        t_conj[i] = std::conj(t_diag[i]);
        t_conj32[i] = c32(static_cast<float>(t_conj[i].real()), static_cast<float>(t_conj[i].imag()));
    }

    const RTRPlan& near_ref =
        (fmm_plan != nullptr && fmm_plan->near_plan != nullptr) ? *fmm_plan->near_plan : plan;
    const int p_ord = (near_ref.n_nn_edges > 0) ? std::clamp(cfg.p3_order, 0, 2) : 0;

    const size_t max_basis_bytes = 256ULL * 1024 * 1024;
    const size_t bytes_per_col = static_cast<size_t>(2 * m + 2) * static_cast<size_t>(N) * 2 * sizeof(double);
    const int batch_cap = std::clamp(
        (bytes_per_col > 0) ? static_cast<int>(max_basis_bytes / bytes_per_col) : 16, 1, 16);

    std::vector<c64> B_blk, X_blk, R_blk, tmp1, Z_inter, AZ_inter;
    std::vector<c32> V32, P32_in, P32_out;

    for (int col0 = 0; col0 < q_total; col0 += batch_cap) {
        int qb = std::min(batch_cap, q_total - col0);
        size_t sz_b = static_cast<size_t>(N) * qb;
        B_blk.resize(sz_b);
        X_blk.assign(sz_b, c64(0.0, 0.0));
        R_blk.resize(sz_b);

        parallel_for(0, N, [&](int r) {
            std::copy_n(D_row_full + static_cast<size_t>(r) * q_total + col0,
                        qb, B_blk.data() + static_cast<size_t>(r) * qb);
        }, 256);

        std::vector<double> col_scale(qb, 0.0);
        for (int r = 0; r < N; ++r) {
            const c64* row = B_blk.data() + static_cast<size_t>(r) * qb;
            for (int c = 0; c < qb; ++c) {
                col_scale[c] = std::max(col_scale[c], std::max(std::abs(row[c].real()), std::abs(row[c].imag())));
            }
        }
        parallel_for(0, N, [&](int r) {
            c64* row = B_blk.data() + static_cast<size_t>(r) * qb;
            for (int c = 0; c < qb; ++c) {
                if (col_scale[c] > 0.0) {
                    row[c] = c64(row[c].real() / col_scale[c], row[c].imag() / col_scale[c]);
                }
            }
        }, 256);
        R_blk = B_blk;

        std::vector<double> norm_B_col;
        compute_col_norms_rowmajor_f64(N, qb, B_blk.data(), norm_B_col);
        double b_norm = frob_norm_f64(B_blk.data(), sz_b);
        if (b_norm == 0.0) continue;

        std::vector<PlanarMatrix<double>> V_cols(qb), Z_cols(qb), W_cols(qb);
        for (int c = 0; c < qb; ++c) {
            V_cols[c].resize(m + 1, N);
            Z_cols[c].resize(m, N);
            W_cols[c].resize(1, N);
        }
        std::vector<std::vector<c64>> H_col(qb, std::vector<c64>(static_cast<size_t>(m + 1) * m));
        std::vector<std::vector<double>> cs(qb, std::vector<double>(m, 1.0));
        std::vector<std::vector<c64>> sn(qb, std::vector<c64>(m, c64(0.0, 0.0)));
        std::vector<std::vector<c64>> g_rhs(qb, std::vector<c64>(m + 1, c64(0.0, 0.0)));
        std::vector<int> col_active(qb, 1);

        int total_iters = 0;
        double r_norm = b_norm;
        double rel_res = 1.0;

        while (true) {
            std::vector<double> col_bn2;
            compute_col_norms_rowmajor_f64(N, qb, R_blk.data(), col_bn2);
            double max_col_rel = 0.0;
            for (int c = 0; c < qb; ++c) {
                double bn = col_bn2[c];
                if (norm_B_col[c] > 0.0) {
                    max_col_rel = std::max(max_col_rel, bn / norm_B_col[c]);
                    col_active[c] = (bn > 1e-30 * norm_B_col[c]) ? 1 : 0;
                } else {
                    col_active[c] = 0;
                }
                double inv = (col_active[c] && bn > 0.0) ? (1.0 / bn) : 0.0;
                std::fill(H_col[c].begin(), H_col[c].end(), c64(0.0, 0.0));
                std::fill(g_rhs[c].begin(), g_rhs[c].end(), c64(0.0, 0.0));
                g_rhs[c][0] = c64(bn, 0.0);
                double* v0r = V_cols[c].view().row_re(0);
                double* v0i = V_cols[c].view().row_im(0);
                for (int r = 0; r < N; ++r) {
                    c64 val = R_blk[static_cast<size_t>(r) * qb + c] * inv;
                    v0r[r] = val.real();
                    v0i[r] = val.imag();
                }
            }
            if ((rel_res <= dual_tol && max_col_rel <= dual_tol * 2.0) || total_iters >= max_iters) {
                break;
            }

            int k_eff = 0;
            for (int j = 0; j < m && total_iters < max_iters; ++j) {
                Z_inter.resize(sz_b);
                AZ_inter.resize(sz_b);
                if (p_ord == 0) {
                    parallel_for(0, N, [&](int r) {
                        size_t base = static_cast<size_t>(r) * qb;
                        for (int c = 0; c < qb; ++c) {
                            double vr = V_cols[c].view().row_re(j)[r];
                            double vi = V_cols[c].view().row_im(j)[r];
                            Z_cols[c].view().row_re(j)[r] = vr;
                            Z_cols[c].view().row_im(j)[r] = vi;
                            Z_inter[base + c] = c64(vr, vi);
                        }
                    }, 256);
                } else {
                    V32.resize(sz_b);
                    P32_in.resize(sz_b);
                    P32_out.resize(sz_b);
                    parallel_for(0, N, [&](int r) {
                        c32 tc = t_conj32[r];
                        size_t base = static_cast<size_t>(r) * qb;
                        for (int c = 0; c < qb; ++c) {
                            c32 v(static_cast<float>(V_cols[c].view().row_re(j)[r]),
                                  static_cast<float>(V_cols[c].view().row_im(j)[r]));
                            V32[base + c] = v;
                            P32_in[base + c] = !is_reciprocity ? (tc * v) : v;
                        }
                    }, 256);
                    for (int s = 0; s < p_ord; ++s) {
                        apply_g0_near_cpu_f32(near_ref, P32_in.data(), P32_out.data(), qb,
                                              !is_reciprocity, true);
                        if (s + 1 < p_ord) {
                            parallel_for(0, N, [&](int r) {
                                c32 tc = t_conj32[r];
                                size_t base = static_cast<size_t>(r) * qb;
                                for (int c = 0; c < qb; ++c) {
                                    size_t id = base + c;
                                    c32 z = V32[id] + (!is_reciprocity ? P32_out[id] : (tc * P32_out[id]));
                                    P32_in[id] = !is_reciprocity ? (tc * z) : z;
                                }
                            }, 256);
                        } else {
                            parallel_for(0, N, [&](int r) {
                                c32 tc = t_conj32[r];
                                size_t base = static_cast<size_t>(r) * qb;
                                for (int c = 0; c < qb; ++c) {
                                    size_t id = base + c;
                                    c32 z = V32[id] + (!is_reciprocity ? P32_out[id] : (tc * P32_out[id]));
                                    if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
                                        z = V32[id];
                                    }
                                    Z_cols[c].view().row_re(j)[r] = static_cast<double>(z.real());
                                    Z_cols[c].view().row_im(j)[r] = static_cast<double>(z.imag());
                                    Z_inter[id] = c64(z.real(), z.imag());
                                }
                            }, 256);
                        }
                    }
                }

                apply_adjoint_op_f64(plan, fmm_plan, cfg.device, t_conj, N, qb, is_reciprocity,
                                     Z_inter.data(), AZ_inter.data(), tmp1);
                parallel_for(0, N, [&](int r) {
                    size_t base = static_cast<size_t>(r) * qb;
                    for (int c = 0; c < qb; ++c) {
                        W_cols[c].view().row_re(0)[r] = AZ_inter[base + c].real();
                        W_cols[c].view().row_im(0)[r] = AZ_inter[base + c].imag();
                    }
                }, 256);

                std::vector<int> active_flags(qb, 0);
                parallel_for(0, qb, [&](int c) {
                    if (!col_active[c]) {
                        std::fill_n(V_cols[c].view().row_re(j + 1), N, 0.0);
                        std::fill_n(V_cols[c].view().row_im(j + 1), N, 0.0);
                        return;
                    }
                    auto Vv = V_cols[c].view();
                    auto Wv = W_cols[c].view();
                    double* w_re = Wv.row_re(0);
                    double* w_im = Wv.row_im(0);
                    c64* H_col_j = H_col[c].data() + static_cast<size_t>(j) * (m + 1);
                    std::vector<c64> h_pass(j + 1, c64(0.0, 0.0));
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int i = 0; i <= j; ++i) {
                            h_pass[i] = planar_dotc_f64(N, Vv.row_re(i), Vv.row_im(i), w_re, w_im);
                            H_col_j[i] += h_pass[i];
                        }
                        for (int i = 0; i <= j; ++i) {
                            planar_axpy_f64(N, -h_pass[i], Vv.row_re(i), Vv.row_im(i), w_re, w_im);
                        }
                    }
                    c64 w_dot = planar_dotc_f64(N, w_re, w_im, w_re, w_im);
                    double h_next = std::sqrt(std::max(0.0, w_dot.real()));
                    H_col_j[j + 1] = c64(h_next, 0.0);
                    apply_givens_step(j, H_col_j, cs[c], sn[c], g_rhs[c]);
                    double* vn_re = Vv.row_re(j + 1);
                    double* vn_im = Vv.row_im(j + 1);
                    if (h_next > 1e-15 * std::max(1.0, std::abs(g_rhs[c][0]))) {
                        double inv = 1.0 / h_next;
                        for (int r = 0; r < N; ++r) {
                            vn_re[r] = w_re[r] * inv;
                            vn_im[r] = w_im[r] * inv;
                        }
                    } else {
                        std::fill_n(vn_re, N, 0.0);
                        std::fill_n(vn_im, N, 0.0);
                        col_active[c] = 0;
                    }
                    if (norm_B_col[c] > 0.0 &&
                        std::abs(g_rhs[c][j + 1]) <= 0.5 * dual_tol * norm_B_col[c]) {
                        col_active[c] = 0;
                    }
                    active_flags[c] = col_active[c];
                }, 1);

                k_eff = j + 1;
                ++total_iters;
                if (!std::any_of(active_flags.begin(), active_flags.end(), [](int v) { return v != 0; })) {
                    break;
                }
            }

            for (int c = 0; c < qb; ++c) {
                if (norm_B_col[c] == 0.0) continue;
                std::vector<c64> y;
                back_substitute_hessenberg(k_eff, m + 1, H_col[c], g_rhs[c], y);
                auto Zv = Z_cols[c].view();
                for (int r = 0; r < N; ++r) {
                    c64 acc(0.0, 0.0);
                    for (int i = 0; i < k_eff; ++i) {
                        acc += c64(Zv.row_re(i)[r], Zv.row_im(i)[r]) * y[i];
                    }
                    X_blk[static_cast<size_t>(r) * qb + c] += acc;
                }
            }

            apply_adjoint_op_f64(plan, fmm_plan, cfg.device, t_conj, N, qb, is_reciprocity,
                                 X_blk.data(), AZ_inter.data(), tmp1);
            parallel_for(0, N, [&](int r) {
                size_t base = static_cast<size_t>(r) * qb;
                for (int c = 0; c < qb; ++c) R_blk[base + c] = B_blk[base + c] - AZ_inter[base + c];
            }, 256);
            r_norm = frob_norm_f64(R_blk.data(), sz_b);
            rel_res = (b_norm > 0.0) ? (r_norm / b_norm) : 0.0;
        }

        parallel_for(0, N, [&](int r) {
            const c64* src = X_blk.data() + static_cast<size_t>(r) * qb;
            c64* dst = Z_out.data() + static_cast<size_t>(r) * q_total + col0;
            for (int c = 0; c < qb; ++c) {
                dst[c] = (col_scale[c] > 0.0) ? c64(src[c].real() * col_scale[c],
                                                    src[c].imag() * col_scale[c])
                                              : c64(0.0, 0.0);
            }
        }, 256);
    }
}

void populate_dwr_certificate(const AtomLayout& lay,
                              const RTRPlan& plan,
                              const FmmPlan* fmm_plan,
                              const std::vector<c64>& t_diag,
                              const c64* B_row,
                              int q,
                              bool is_reciprocity,
                              const SolverConfig& cfg,
                              SolverOutput& out) {
    if (!cfg.compute_dwr_bound) return;
    const int N = lay.n_dim;
    if (N <= 0 || q <= 0 || B_row == nullptr) {
        out.certificate.dwr_functional_bound = 0.0;
        return;
    }
    const size_t sz = static_cast<size_t>(N) * q;
    if (out.C_total.size() != sz) {
        out.certificate.dwr_functional_bound = 0.0;
        return;
    }

    // Componentwise scaling of B to avoid underflow/overflow in ||B||_F and residual evaluation
    double b_scale = 0.0;
    for (size_t i = 0; i < sz; ++i) {
        double ar = std::abs(B_row[i].real());
        double ai = std::abs(B_row[i].imag());
        if (ar > b_scale) b_scale = ar;
        if (ai > b_scale) b_scale = ai;
    }
    if (b_scale == 0.0 || !std::isfinite(b_scale)) {
        out.certificate.dwr_functional_bound = 0.0;
        return;
    }

    std::vector<c64> D_row(sz), X_norm(sz), R_norm(sz), tmp1, tmp2;
    parallel_for(0, N, [&](int r) {
        size_t base = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            size_t id = base + c;
            D_row[id] = c64(B_row[id].real() / b_scale, B_row[id].imag() / b_scale);
        }
    }, 256);
    const double bn_scaled = frob_norm_f64(D_row.data(), sz);
    if (bn_scaled <= 0.0 || !std::isfinite(bn_scaled)) {
        out.certificate.dwr_functional_bound = 0.0;
        return;
    }
    parallel_for(0, N, [&](int r) {
        size_t base = static_cast<size_t>(r) * q;
        for (int c = 0; c < q; ++c) {
            size_t id = base + c;
            D_row[id] = c64(D_row[id].real() / bn_scaled, D_row[id].imag() / bn_scaled);
            double xr = out.C_total[id].real() / b_scale;
            double xi = out.C_total[id].imag() / b_scale;
            X_norm[id] = c64(xr / bn_scaled, xi / bn_scaled);
        }
    }, 256);

    // True FP64 normalized residual: R_norm = (B - A X_hat) / ||B||_F
    eval_outer_residual_f64(plan, fmm_plan, cfg.device, t_diag, N, q, is_reciprocity,
                            D_row.data(), X_norm.data(), R_norm.data(), tmp1, tmp2);

    // Solve dual system A^H Z = D (||D||_F == 1.0) to <= 1e-10
    std::vector<c64> Z_row(sz, c64(0.0, 0.0));
    if (fmm_plan == nullptr && N <= 512) {
        DenseLuBlasThreadGuard blas_guard(N);
        std::vector<c64> A_col(static_cast<size_t>(N) * N);
        assemble_system_matrix_cpu_f64(plan, t_diag.data(), A_col.data(), is_reciprocity);
        std::vector<int> ipiv(N);
        int info = 0;
        int n_lap = N;
        int q_lap = q;
        zgetrf_(&n_lap, &n_lap, A_col.data(), &n_lap, ipiv.data(), &info);
        if (info != 0) {
            throw std::runtime_error("populate_dwr_certificate: zgetrf_ failed with info=" +
                                     std::to_string(info));
        }
        std::vector<c64> Z_col(sz);
        transpose_row_to_col_f64(N, q, D_row.data(), Z_col.data());
        char trans_c = 'C';
        zgetrs_(&trans_c, &n_lap, &q_lap, A_col.data(), &n_lap, ipiv.data(),
                Z_col.data(), &n_lap, &info);
        if (info != 0) {
            throw std::runtime_error("populate_dwr_certificate: zgetrs_ failed with info=" +
                                     std::to_string(info));
        }
        transpose_col_to_row_f64(N, q, Z_col.data(), Z_row.data());
    } else {
        solve_dual_fgmres_f64(lay, plan, fmm_plan, t_diag, D_row.data(), q, is_reciprocity,
                              cfg, Z_row);
    }

    c64 zr_sum(0.0, 0.0);
    if (sz < 16384) {
        for (size_t i = 0; i < sz; ++i) {
            zr_sum += std::conj(Z_row[i]) * R_norm[i];
        }
    } else {
        int nt = std::min(effective_num_threads(), static_cast<int>(sz / 4096));
        if (nt <= 1) {
            for (size_t i = 0; i < sz; ++i) {
                zr_sum += std::conj(Z_row[i]) * R_norm[i];
            }
        } else {
            std::vector<c64> part(nt, c64(0.0, 0.0));
            parallel_for(0, nt, [&](int tid) {
                size_t i0 = (sz * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
                size_t i1 = (sz * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
                c64 loc(0.0, 0.0);
                for (size_t i = i0; i < i1; ++i) {
                    loc += std::conj(Z_row[i]) * R_norm[i];
                }
                part[tid] = loc;
            }, 1);
            for (const c64& v : part) zr_sum += v;
        }
    }

    double dwr_val = std::abs(zr_sum);
    if (!std::isfinite(dwr_val)) {
        throw std::runtime_error("populate_dwr_certificate: non-finite DWR bound");
    }
    out.certificate.dwr_functional_bound = dwr_val;
    out.certificate.total_estimated_bound =
        std::max(out.certificate.krylov_rel_residual, dwr_val) +
        out.certificate.lmax_truncation_bound +
        out.certificate.fmm_multipole_bound;
}

} // namespace

// ============================================================================
// Public Solver APIs (korringa/solver.hpp)
// ============================================================================

void build_canonical_rhs(const ClusterSpec& cluster,
                         int emitter_atom_idx,
                         int l_core,
                         const std::vector<int>& atom_lmax,
                         const std::vector<int>& atom_offset,
                         const TMatrixTable& tmat,
                         int energy_idx,
                         std::vector<c64>& C0_out,
                         int& q_rhs_out) {
    int n_at = cluster.n_atoms();
    if (n_at <= 0) throw std::invalid_argument("build_canonical_rhs: empty cluster");
    if (emitter_atom_idx < 0 || emitter_atom_idx >= n_at) {
        throw std::out_of_range("build_canonical_rhs: emitter_atom_idx out of range");
    }
    if (l_core < 0) throw std::invalid_argument("build_canonical_rhs: l_core must be >= 0");
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("build_canonical_rhs: energy_idx out of range");
    }
    if (static_cast<int>(atom_lmax.size()) < n_at ||
        static_cast<int>(atom_offset.size()) < n_at + 1) {
        throw std::invalid_argument("build_canonical_rhs: invalid atom_lmax/atom_offset size");
    }

    q_rhs_out = dipole_rhs_count(l_core);
    int n_dim = atom_offset[n_at];
    C0_out.assign(static_cast<size_t>(n_dim) * q_rhs_out, c64(0.0, 0.0));

    c64 rad_minus = (static_cast<int>(tmat.radial_dipole_minus.size()) > energy_idx)
                        ? tmat.radial_dipole_minus[energy_idx]
                        : ((l_core > 0) ? c64(1.0, 0.0) : c64(0.0, 0.0));
    c64 rad_plus = (static_cast<int>(tmat.radial_dipole_plus.size()) > energy_idx)
                       ? tmat.radial_dipole_plus[energy_idx]
                       : c64(1.0, 0.0);

    int e_off = atom_offset[emitter_atom_idx];
    int e_lmax = atom_lmax[emitter_atom_idx];
    for (int nu = 0; nu < q_rhs_out; ++nu) {
        int l_f = 0, m_f = 0;
        dipole_col_to_lm(l_core, nu, l_f, m_f);
        if (l_f > e_lmax) continue;
        c64 M_rad = (l_core > 0 && l_f == l_core - 1) ? rad_minus : rad_plus;
        int L_f = lm_to_L(l_f, m_f);
        C0_out[static_cast<size_t>(e_off + L_f) * q_rhs_out + nu] = M_rad;
    }
}

void build_initial_state_rhs(const ClusterSpec& cluster,
                             const InitialStateSpec& init_state,
                             const std::vector<int>& atom_lmax,
                             const std::vector<int>& atom_offset,
                             const TMatrixTable& tmat,
                             int energy_idx,
                             std::vector<c64>& C0_out,
                             int& q_rhs_out) {
    int n_at = cluster.n_atoms();
    if (n_at <= 0) throw std::invalid_argument("build_initial_state_rhs: empty cluster");

    if (init_state.coherent_terms.empty()) {
        int em = init_state.emitter_indices.empty() ? cluster.emitter_index
                                                    : init_state.emitter_indices.front();
        build_canonical_rhs(cluster, em, init_state.l_core, atom_lmax, atom_offset,
                            tmat, energy_idx, C0_out, q_rhs_out);
        return;
    }

    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("build_initial_state_rhs: energy_idx out of range");
    }
    if (static_cast<int>(atom_lmax.size()) < n_at ||
        static_cast<int>(atom_offset.size()) < n_at + 1) {
        throw std::invalid_argument("build_initial_state_rhs: invalid atom_lmax/atom_offset size");
    }

    bool all_include_m = true;
    for (const auto& t : init_state.coherent_terms) {
        if (t.atom_index < 0 || t.atom_index >= n_at) {
            throw std::out_of_range("build_initial_state_rhs: OrbitalTerm::atom_index out of range");
        }
        if (t.l_core < 0) throw std::invalid_argument("build_initial_state_rhs: negative l_core");
        if (!t.include_all_m) {
            all_include_m = false;
        }
    }

    c64 rad_minus = (static_cast<int>(tmat.radial_dipole_minus.size()) > energy_idx)
                        ? tmat.radial_dipole_minus[energy_idx]
                        : ((init_state.l_core > 0) ? c64(1.0, 0.0) : c64(0.0, 0.0));
    c64 rad_plus = (static_cast<int>(tmat.radial_dipole_plus.size()) > energy_idx)
                       ? tmat.radial_dipole_plus[energy_idx]
                       : c64(1.0, 0.0);

    int n_dim = atom_offset[n_at];
    if (all_include_m) {
        // Uniform isotropic shell coherent superposition across centers (e.g. 1s/2p LCAO)
        int lc = init_state.l_core;
        q_rhs_out = dipole_rhs_count(lc);
        C0_out.assign(static_cast<size_t>(n_dim) * q_rhs_out, c64(0.0, 0.0));
        for (const auto& t : init_state.coherent_terms) {
            int e_off = atom_offset[t.atom_index];
            int e_lmax = atom_lmax[t.atom_index];
            for (int nu = 0; nu < q_rhs_out; ++nu) {
                int l_f = 0, m_f = 0;
                dipole_col_to_lm(lc, nu, l_f, m_f);
                if (l_f > e_lmax) continue;
                c64 M_rad = (lc > 0 && l_f == lc - 1) ? rad_minus : rad_plus;
                int L_f = lm_to_L(l_f, m_f);
                C0_out[static_cast<size_t>(e_off + L_f) * q_rhs_out + nu] += t.coeff * M_rad;
            }
        }
        return;
    }

    // Oriented or mixed-m coherent orbital superposition: pack exact 3 Cartesian
    // dipole response columns (e_x, e_y, e_z) via compute_angular_dipole_matrix so
    // post-processing contracts sum_alpha eps_alpha * F_alpha consistently.
    q_rhs_out = 3;
    C0_out.assign(static_cast<size_t>(n_dim) * 3, c64(0.0, 0.0));
    constexpr c64 cart_eps[3][3] = {
        {c64(1.0, 0.0), c64(0.0, 0.0), c64(0.0, 0.0)},
        {c64(0.0, 0.0), c64(1.0, 0.0), c64(0.0, 0.0)},
        {c64(0.0, 0.0), c64(0.0, 0.0), c64(1.0, 0.0)}
    };

    for (const auto& t : init_state.coherent_terms) {
        int e_off = atom_offset[t.atom_index];
        int e_lmax = atom_lmax[t.atom_index];
        int m_lo = std::max(-t.l_core, t.include_all_m ? -t.l_core : t.m_core);
        int m_hi = std::min( t.l_core, t.include_all_m ?  t.l_core : t.m_core);
        int q_t = dipole_rhs_count(t.l_core);
        std::vector<c64> A_dip(static_cast<size_t>(2 * t.l_core + 1) * q_t);

        for (int alpha = 0; alpha < 3; ++alpha) {
            compute_angular_dipole_matrix(t.l_core, cart_eps[alpha], A_dip.data());
            for (int nu = 0; nu < q_t; ++nu) {
                int l_f = 0, m_f = 0;
                dipole_col_to_lm(t.l_core, nu, l_f, m_f);
                if (l_f < 0 || l_f > e_lmax) continue;
                c64 M_rad = (t.l_core > 0 && l_f == t.l_core - 1) ? rad_minus : rad_plus;
                c64 ang_sum(0.0, 0.0);
                for (int m_i = m_lo; m_i <= m_hi; ++m_i) {
                    ang_sum += A_dip[static_cast<size_t>(m_i + t.l_core) * q_t + nu];
                }
                if (ang_sum != c64(0.0, 0.0)) {
                    int L_f = lm_to_L(l_f, m_f);
                    C0_out[static_cast<size_t>(e_off + L_f) * 3 + alpha] +=
                        t.coeff * M_rad * ang_sum;
                }
            }
        }
    }
}

double estimate_spectral_radius(const RTRPlan& plan,
                                const TMatrixTable& tmat,
                                int energy_idx,
                                bool thermal,
                                int n_power_steps,
                                const FmmPlan* fmm_plan) {
    if (energy_idx < 0 || energy_idx >= tmat.n_energies()) {
        throw std::out_of_range("estimate_spectral_radius: energy_idx out of range");
    }
    int n_at = (fmm_plan != nullptr) ? fmm_plan->n_atoms : plan.n_atoms;
    int N = (fmm_plan != nullptr) ? fmm_plan->n_dim : plan.n_dim;
    const auto& lmax_vec = (fmm_plan != nullptr) ? fmm_plan->atom_lmax : plan.atom_lmax;
    const auto& off_vec = (fmm_plan != nullptr) ? fmm_plan->atom_offset : plan.atom_offset;
    int active_edges = (fmm_plan != nullptr && fmm_plan->near_plan != nullptr)
                           ? (fmm_plan->near_plan->n_edges + static_cast<int>(fmm_plan->m2l_pairs.size()))
                           : plan.n_edges;
    if (N <= 0 || n_at <= 0 || active_edges == 0) return 0.0;

    int steps = std::max(1, n_power_steps);
    std::vector<c32> t32(N, c32(0.0f, 0.0f));
    for (int a = 0; a < n_at; ++a) {
        int l_lim = std::min(lmax_vec[a], tmat.l_max);
        int base = off_vec[a];
        for (int l = 0; l <= l_lim; ++l) {
            c64 tl = tmat.t_for_atom(energy_idx, a, l, thermal);
            c32 tl32(static_cast<float>(tl.real()), static_cast<float>(tl.imag()));
            for (int m = -l; m <= l; ++m) {
                int idx = base + lm_to_L(l, m);
                if (idx < N) t32[idx] = tl32;
            }
        }
    }

    std::vector<c32> v(N), w(N);
    double nrm2 = 0.0;
    for (int i = 0; i < N; ++i) {
        float re = std::sin(1.2345f * static_cast<float>(i + 1));
        float im = std::cos(0.7891f * static_cast<float>(i + 1));
        v[i] = c32(re, im);
        nrm2 += static_cast<double>(re) * re + static_cast<double>(im) * im;
    }
    float inv0 = static_cast<float>(1.0 / std::sqrt(nrm2));
    for (int i = 0; i < N; ++i) v[i] *= inv0;

    double rho = 0.0;
    for (int s = 0; s < steps; ++s) {
        apply_prop_f32(plan, fmm_plan, DeviceMode::Auto, v.data(), w.data(), 1, false);
        double step_nrm2 = 0.0;
        for (int i = 0; i < N; ++i) {
            c32 val = t32[i] * w[i];
            v[i] = val;
            step_nrm2 += static_cast<double>(std::norm(val));
        }
        rho = std::sqrt(step_nrm2);
        if (rho <= 1e-20) return 0.0;
        float inv = static_cast<float>(1.0 / rho);
        for (int i = 0; i < N; ++i) v[i] *= inv;
    }
    return rho;
}

SolverOutput solve_ms_forward(const ClusterSpec& cluster,
                              const InitialStateSpec& init_state,
                              int emitter_atom_idx,
                              const TMatrixTable& tmat,
                              int energy_idx,
                              const RTRPlan& plan,
                              const SolverConfig& cfg,
                              const FmmPlan* fmm_plan,
                              const std::vector<c64>* warm_guess) {
    AtomLayout lay = resolve_atom_layout(cluster, plan);
    if (fmm_plan != nullptr && fmm_plan->n_atoms == lay.n_atoms &&
        static_cast<int>(fmm_plan->atom_offset.size()) == lay.n_atoms + 1) {
        lay.atom_lmax = fmm_plan->atom_lmax;
        lay.atom_offset = fmm_plan->atom_offset;
        lay.n_dim = fmm_plan->n_dim;
    }

    int em = (emitter_atom_idx >= 0)
                 ? emitter_atom_idx
                 : (init_state.emitter_indices.empty() ? cluster.emitter_index
                                                       : init_state.emitter_indices.front());

    validate_tmat_finite(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);

    // Dispatch end-to-end CUDA backend when available & applicable (FMM or RTR)
    SolverOutput gpu_out;
    std::string gpu_fail_reason;
    if (try_forward_gpu_solve(cluster, lay, plan, fmm_plan, init_state, em, tmat, energy_idx, cfg,
                              warm_guess, gpu_out, &gpu_fail_reason)) {
        if (cfg.compute_dwr_bound) {
            std::vector<c64> t_diag = build_t_diag(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
            if (gpu_out.C_direct.size() == static_cast<size_t>(lay.n_dim) * gpu_out.q_rhs) {
                populate_dwr_certificate(lay, plan, fmm_plan, t_diag, gpu_out.C_direct.data(),
                                         gpu_out.q_rhs, false, cfg, gpu_out);
            } else {
                int q = 0;
                std::vector<c64> C0;
                if (!init_state.coherent_terms.empty()) {
                    build_initial_state_rhs(cluster, init_state, lay.atom_lmax, lay.atom_offset,
                                            tmat, energy_idx, C0, q);
                } else {
                    build_canonical_rhs(cluster, em, init_state.l_core, lay.atom_lmax, lay.atom_offset,
                                        tmat, energy_idx, C0, q);
                }
                populate_dwr_certificate(lay, plan, fmm_plan, t_diag, C0.data(), q, false, cfg, gpu_out);
            }
        }
        validate_solver_output_finite(gpu_out, "solve_ms_forward(GPU)");
        return gpu_out;
    }

    int q = 0;
    std::vector<c64> C0;
    if (!init_state.coherent_terms.empty()) {
        build_initial_state_rhs(cluster, init_state, lay.atom_lmax, lay.atom_offset,
                                tmat, energy_idx, C0, q);
    } else {
        build_canonical_rhs(cluster, em, init_state.l_core, lay.atom_lmax, lay.atom_offset,
                            tmat, energy_idx, C0, q);
    }

    std::vector<c64> t_diag = build_t_diag(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
    SolverOutput out = dispatch_cpu_solver(cluster, lay, plan, fmm_plan, tmat, energy_idx, t_diag,
                                           C0.data(), q, em, false, cfg, warm_guess, nullptr,
                                           true, gpu_fail_reason);
    if (cfg.compute_dwr_bound) {
        populate_dwr_certificate(lay, plan, fmm_plan, t_diag, C0.data(), q, false, cfg, out);
    }
    validate_solver_output_finite(out, "solve_ms_forward(CPU)");
    return out;
}

SolverOutput solve_ms_reciprocity(const ClusterSpec& cluster,
                                  const TMatrixTable& tmat,
                                  int energy_idx,
                                  const RTRPlan& plan,
                                  const SolverConfig& cfg,
                                  const c64* P_rhs,
                                  int m_det,
                                  const FmmPlan* fmm_plan,
                                  const std::vector<c64>* warm_guess) {
    if (m_det <= 0) throw std::invalid_argument("solve_ms_reciprocity: m_det must be > 0");
    if (P_rhs == nullptr) throw std::invalid_argument("solve_ms_reciprocity: P_rhs is null");

    AtomLayout lay = resolve_atom_layout(cluster, plan);
    if (fmm_plan != nullptr && fmm_plan->n_atoms == lay.n_atoms &&
        static_cast<int>(fmm_plan->atom_offset.size()) == lay.n_atoms + 1) {
        lay.atom_lmax = fmm_plan->atom_lmax;
        lay.atom_offset = fmm_plan->atom_offset;
        lay.n_dim = fmm_plan->n_dim;
    }

    validate_tmat_finite(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);

    int anchor = std::clamp(cluster.emitter_index, 0, std::max(0, lay.n_atoms - 1));
    SolverOutput gpu_out;
    std::string gpu_fail_reason;
    if (try_reciprocity_gpu_solve(cluster, lay, plan, fmm_plan, tmat, energy_idx, P_rhs, m_det,
                                  anchor, cfg, warm_guess, gpu_out, &gpu_fail_reason)) {
        if (cfg.compute_dwr_bound) {
            std::vector<c64> t_diag = build_t_diag(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
            populate_dwr_certificate(lay, plan, fmm_plan, t_diag, P_rhs, m_det, true, cfg, gpu_out);
        }
        validate_solver_output_finite(gpu_out, "solve_ms_reciprocity(GPU)");
        return gpu_out;
    }

    std::vector<c64> t_diag = build_t_diag(cluster, lay, tmat, energy_idx, cfg.thermal_tmatrix);
    SolverOutput out = dispatch_cpu_solver(cluster, lay, plan, fmm_plan, tmat, energy_idx, t_diag,
                                           P_rhs, m_det, anchor, true, cfg, warm_guess, nullptr,
                                           true, gpu_fail_reason);
    if (cfg.compute_dwr_bound) {
        populate_dwr_certificate(lay, plan, fmm_plan, t_diag, P_rhs, m_det, true, cfg, out);
    }
    validate_solver_output_finite(out, "solve_ms_reciprocity(CPU)");
    return out;
}

std::vector<PostResult> run_ped_scan(const ClusterSpec& cluster,
                                     const InitialStateSpec& init_state,
                                     const PotentialConfig& pot_cfg,
                                     const PropagatorConfig& prop_cfg_in,
                                     const FmmConfig& fmm_cfg,
                                     const SolverConfig& solv_cfg,
                                     const PostConfig& post_cfg,
                                     const DetectorGrid& grid,
                                     const std::vector<double>& energies_ext_eV,
                                     const PhaseShiftTable* external_phases,
                                     const DftGridData* dft_grid) {
    if (energies_ext_eV.empty()) {
        throw std::invalid_argument("run_ped_scan: energies_ext_eV is empty");
    }
    for (size_t ie = 0; ie < energies_ext_eV.size(); ++ie) {
        const double E = energies_ext_eV[ie];
        if (!std::isfinite(E) || E <= 0.0) {
            throw std::invalid_argument(
                "run_ped_scan: energies_ext_eV must be finite and strictly positive");
        }
    }
    if (grid.size() <= 0) {
        throw std::invalid_argument("run_ped_scan: DetectorGrid is empty");
    }
    if (grid.phi_ext_deg.size() != grid.theta_ext_deg.size()) {
        throw std::invalid_argument("run_ped_scan: DetectorGrid angle array size mismatch");
    }
    for (int d = 0; d < grid.size(); ++d) {
        const double th = grid.theta_ext_deg[d];
        const double ph = grid.phi_ext_deg[d];
        if (!std::isfinite(th) || th < 0.0 || th > 90.0) {
            throw std::invalid_argument(
                "run_ped_scan: polar_theta (theta_ext_deg) must be finite and within [0, 90] deg");
        }
        if (!std::isfinite(ph)) {
            throw std::invalid_argument("run_ped_scan: phi_ext_deg must be finite");
        }
    }
    if (cluster.l_max < 0) {
        throw std::invalid_argument("run_ped_scan: cluster.l_max must be >= 0");
    }
    if (pot_cfg.l_max < 0) {
        throw std::invalid_argument("run_ped_scan: pot_cfg.l_max must be >= 0");
    }
    if (!std::isfinite(pot_cfg.imfp_override_A) ||
        (pot_cfg.imfp_override_A < 0.0 && pot_cfg.imfp_override_A != -1.0)) {
        throw std::invalid_argument(
            "run_ped_scan: pot_cfg.imfp_override_A must be finite and >= 0 (or -1.0 sentinel for unset)");
    }
    if (post_cfg.use_pol_vec) {
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(post_cfg.pol_vec[i].real()) ||
                !std::isfinite(post_cfg.pol_vec[i].imag())) {
                throw std::invalid_argument(
                    "run_ped_scan: post_cfg.pol_vec must be finite when use_pol_vec is true");
            }
        }
    }

    PropagatorConfig prop_cfg = prop_cfg_in;
    if (pot_cfg.thermal_model == ThermalModel::CorrelatedDebyeEdge) {
        prop_cfg.enable_cdw_edges = true;
        prop_cfg.cdw_include_zpm = pot_cfg.include_zpm;
    }

    StageTimings prep_timings{};
    PhaseShiftTable phases;
    if (external_phases != nullptr) {
        phases = *external_phases;
        const size_t nE_exp = energies_ext_eV.size();
        if (phases.n_energies() != static_cast<int>(nE_exp)) {
            throw std::invalid_argument(
                "run_ped_scan: external_phases n_energies does not match energies_ext_eV size");
        }
        if (phases.n_types <= 0 || phases.l_max < 0) {
            throw std::invalid_argument(
                "run_ped_scan: external_phases has invalid n_types or l_max");
        }
        if (phases.k_tilde.size() != nE_exp) {
            throw std::invalid_argument(
                "run_ped_scan: external_phases.k_tilde size does not match energies_ext_eV size");
        }
        if (!phases.v0_per_energy_eV.empty() && phases.v0_per_energy_eV.size() != nE_exp) {
            throw std::invalid_argument(
                "run_ped_scan: external_phases.v0_per_energy_eV size does not match energies_ext_eV size");
        }
        if (!phases.imfp_A.empty()) {
            if (phases.imfp_A.size() != nE_exp) {
                throw std::invalid_argument(
                    "run_ped_scan: external_phases.imfp_A size does not match energies_ext_eV size");
            }
            for (size_t ie = 0; ie < nE_exp; ++ie) {
                if (!std::isfinite(phases.imfp_A[ie]) || phases.imfp_A[ie] <= 0.0) {
                    throw std::invalid_argument(
                        "run_ped_scan: external_phases.imfp_A must be finite and strictly positive");
                }
            }
        }
        if (!phases.radial_dipole_minus.empty() && phases.radial_dipole_minus.size() != nE_exp) {
            throw std::invalid_argument(
                "run_ped_scan: external_phases.radial_dipole_minus size does not match energies_ext_eV size");
        }
        if (!phases.radial_dipole_plus.empty() && phases.radial_dipole_plus.size() != nE_exp) {
            throw std::invalid_argument(
                "run_ped_scan: external_phases.radial_dipole_plus size does not match energies_ext_eV size");
        }
        const size_t expected_delta =
            nE_exp * static_cast<size_t>(phases.n_types) * static_cast<size_t>(phases.stride_l());
        if (phases.delta_l.size() != expected_delta) {
            throw std::invalid_argument(
                "run_ped_scan: external_phases.delta_l size does not match n_energies * n_types * (l_max + 1)");
        }
    } else {
        ClusterPotentialData pot =
            build_cluster_potential(cluster, init_state, pot_cfg, dft_grid, &prep_timings);
        phases = compute_phase_shifts(cluster, pot, init_state, energies_ext_eV, pot_cfg, &prep_timings);
    }

    TMatrixTable tmat = compute_tmatrix(phases, cluster, pot_cfg, cluster.temperature_K,
                                        solv_cfg.thermal_tmatrix, &prep_timings);

    const int nE = static_cast<int>(energies_ext_eV.size());
    const int nAng = grid.size();
    std::vector<PostResult> results(nE);

    bool use_edgedp_dag = (solv_cfg.method == SolverMethod::EdgeDP_DAG);
    bool use_edgedp = use_edgedp_dag ||
                      (prop_cfg.mode == PropagatorMode::EdgeDP ||
                       solv_cfg.method == SolverMethod::EdgeDP);

    validate_tmatrix_norm_mode(tmat.norm_mode);
    if (!tmat.has_radial) {
        throw std::invalid_argument(
            "run_ped_scan: TMatrixTable has has_radial=false (radial dipole integrals are required for PED)");
    }
    for (int ie = 0; ie < nE; ++ie) {
        if (ie >= static_cast<int>(tmat.k_tilde.size()) ||
            !std::isfinite(tmat.k_tilde[ie].real()) || !std::isfinite(tmat.k_tilde[ie].imag())) {
            throw std::invalid_argument(
                "run_ped_scan: non-finite k_tilde entry at energy_idx=" + std::to_string(ie));
        }
        if (!std::isfinite(tmat.effective_v0(ie))) {
            throw std::invalid_argument(
                "run_ped_scan: non-finite effective_v0 at energy_idx=" + std::to_string(ie));
        }
        if (ie < static_cast<int>(tmat.imfp_A.size()) && !std::isfinite(tmat.imfp_A[ie])) {
            throw std::invalid_argument(
                "run_ped_scan: non-finite imfp_A at energy_idx=" + std::to_string(ie));
        }
        if (ie < static_cast<int>(tmat.radial_dipole_minus.size()) &&
            (!std::isfinite(tmat.radial_dipole_minus[ie].real()) ||
             !std::isfinite(tmat.radial_dipole_minus[ie].imag()))) {
            throw std::invalid_argument(
                "run_ped_scan: non-finite radial_dipole_minus at energy_idx=" + std::to_string(ie));
        }
        if (ie < static_cast<int>(tmat.radial_dipole_plus.size()) &&
            (!std::isfinite(tmat.radial_dipole_plus[ie].real()) ||
             !std::isfinite(tmat.radial_dipole_plus[ie].imag()))) {
            throw std::invalid_argument(
                "run_ped_scan: non-finite radial_dipole_plus at energy_idx=" + std::to_string(ie));
        }
        for (int t = 0; t < tmat.n_types; ++t) {
            for (int l = 0; l <= tmat.l_max; ++l) {
                const size_t idx =
                    static_cast<size_t>((ie * tmat.n_types + t) * (tmat.l_max + 1) + l);
                if (idx < tmat.t_bare.size()) {
                    const c64 v = tmat.t_bare[idx];
                    if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
                        throw std::invalid_argument(
                            "run_ped_scan: non-finite t_bare entry at energy_idx=" +
                            std::to_string(ie) + ", type=" + std::to_string(t) +
                            ", l=" + std::to_string(l));
                    }
                }
                if (idx < tmat.t_thermal.size()) {
                    const c64 v = tmat.t_thermal[idx];
                    if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
                        throw std::invalid_argument(
                            "run_ped_scan: non-finite t_thermal entry at energy_idx=" +
                            std::to_string(ie) + ", type=" + std::to_string(t) +
                            ", l=" + std::to_string(l));
                    }
                }
            }
        }
    }

    if (use_edgedp) {
        PropagatorConfig pcfg = prop_cfg;
        pcfg.mode = PropagatorMode::EdgeDP;
        for (int ie = 0; ie < nE; ++ie) {
            EdgeDPResult edp =
                use_edgedp_dag
                    ? solve_edgedp_dag_cpu(cluster, init_state, tmat, ie, grid, pcfg, post_cfg,
                                           &solv_cfg)
                    : run_edgedp(cluster, init_state, tmat, ie, grid, pcfg, post_cfg);
            PostResult pr = std::move(edp.post);
            pr.timings = edp.timings;
            if (ie == 0) {
                pr.timings.potential_ms = prep_timings.potential_ms;
                pr.timings.phase_shifts_ms = prep_timings.phase_shifts_ms;
                pr.timings.tmatrix_ms = prep_timings.tmatrix_ms;
            }
            if (pr.timings.method_used.empty()) {
                pr.timings.method_used =
                    use_edgedp_dag ? "EdgeDP_DAG"
                                   : (pcfg.edgedp_wynn_pade ? "EdgeDP_Wynn" : "EdgeDP");
            }
            pr.timings.requested_method = method_to_string(solv_cfg.method);
            pr.timings.device_used = "CPU";
            pr.timings.precision_used = "FP64";
            pr.timings.formulation_used = "Forward";
            pr.timings.propagator_used = use_edgedp_dag ? "EdgeDP_DAG" : "EdgeDP";
            if (pr.timings.simd_isa_used.empty()) {
                pr.timings.simd_isa_used = simd_isa_name(detect_cpu_capabilities().best_isa);
            }
            pr.timings.host_rss_mib = std::max(pr.timings.host_rss_mib, peak_host_rss_mib());
            pr.timings.total_ms =
                pr.timings.potential_ms + pr.timings.phase_shifts_ms + pr.timings.tmatrix_ms +
                pr.timings.propagator_build_ms + pr.timings.preconditioner_ms +
                pr.timings.solve_ms + pr.timings.post_ms;
            for (size_t i = 0; i < pr.intensity.size(); ++i) {
                if (!std::isfinite(pr.intensity[i]) ||
                    (i < pr.intensity_direct.size() && !std::isfinite(pr.intensity_direct[i])) ||
                    (i < pr.chi.size() && !std::isfinite(pr.chi[i]))) {
                    throw std::runtime_error(
                        "run_ped_scan: non-finite post-solve EdgeDP intensity/chi output");
                }
            }
            results[ie] = std::move(pr);
        }
        return results;
    }

    // Dual Forward vs Reciprocity selection
    std::vector<int> emit_indices;
    if (!init_state.coherent_terms.empty()) {
        emit_indices.push_back(init_state.coherent_terms.front().atom_index);
    } else if (!init_state.emitter_indices.empty()) {
        emit_indices = init_state.emitter_indices;
    } else {
        emit_indices.push_back(cluster.emitter_index);
    }
    const int n_emit = static_cast<int>(emit_indices.size());
    std::vector<double> emit_weights(n_emit, 1.0);
    if (init_state.coherent_terms.empty() && !init_state.emitter_weights.empty()) {
        if (static_cast<int>(init_state.emitter_weights.size()) != n_emit) {
            throw std::invalid_argument("run_ped_scan: emitter_weights size mismatch");
        }
        emit_weights = init_state.emitter_weights;
    }

    bool use_reciprocity = false;
    if (solv_cfg.formulation == Formulation::Reciprocity) {
        use_reciprocity = true;
    } else if (solv_cfg.formulation == Formulation::Forward) {
        use_reciprocity = false;
    } else {
        int q_est = dipole_rhs_count(init_state.l_core);
        if (!init_state.coherent_terms.empty()) {
            bool all_inc_m = true;
            for (const auto& t : init_state.coherent_terms) {
                if (!t.include_all_m) {
                    all_inc_m = false;
                    break;
                }
            }
            if (!all_inc_m) q_est = 3;
        }
        int n_fwd_cols = n_emit * q_est;
        // post_cfg.farfield_dw / farfield_dw_correlated are applied only in eval_post_forward
        use_reciprocity = (!post_cfg.farfield_dw && !post_cfg.farfield_dw_correlated) &&
                          (nAng < n_fwd_cols);
    }

    // §4.3 Step 1: Split CPU vs GPU PropagatorMode::Auto FMM crossover.
    bool use_fmm = false;
    if (prop_cfg.mode == PropagatorMode::FmmOctree) {
        use_fmm = true;
    } else if (prop_cfg.mode == PropagatorMode::Auto) {
        const bool gpu_active = (solv_cfg.device != DeviceMode::CPU) && cuda_available();
        const int n_at = cluster.n_atoms();
        if (gpu_active) {
            const double b_vram_bytes = gpu_vram_budget_mib() * 1024.0 * 1024.0;
            const double n_edges_est = static_cast<double>(n_at) * static_cast<double>(n_at);
            const double est_pair_rtr_bytes = n_edges_est * 32.0; // conservative edge descriptor estimate
            use_fmm = (n_at >= 600) || (b_vram_bytes > 0.0 && est_pair_rtr_bytes > 0.25 * b_vram_bytes);
        } else {
            use_fmm = (n_at >= 150);
        }
    }

    StageTimings build_t0{};
    std::shared_ptr<RTRPlan> rtr_plan;
    std::shared_ptr<FmmPlan> fmm_plan;
    if (use_fmm) {
        fmm_plan = build_fmm_plan(cluster, tmat.k_tilde[0], fmm_cfg, prop_cfg, &tmat, 0, &build_t0);
        rtr_plan = (fmm_plan->near_plan != nullptr) ? fmm_plan->near_plan : std::make_shared<RTRPlan>();
    } else {
        rtr_plan = build_rtr_plan(cluster, tmat.k_tilde[0], prop_cfg, &tmat, 0, &build_t0);
    }

    std::vector<c64> prev_C_total;
    std::vector<c64> P_rhs;
    ScanWorkspace scan_ws;

    for (int ie = 0; ie < nE; ++ie) {
        double prop_ms = 0.0;
        double fmm_ms = 0.0;
        if (ie == 0) {
            prop_ms = build_t0.propagator_build_ms;
            fmm_ms = build_t0.fmm_build_ms;
        } else {
            auto t0 = std::chrono::steady_clock::now();
            if (use_fmm) {
                update_fmm_energy(*fmm_plan, cluster, tmat.k_tilde[ie], fmm_cfg, prop_cfg, &tmat, ie);
                fmm_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
            } else {
                update_rtr_energy(*rtr_plan, cluster, tmat.k_tilde[ie], prop_cfg, &tmat, ie);
                prop_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
            }
        }

        AtomLayout lay = resolve_atom_layout(cluster, *rtr_plan);
        if (fmm_plan != nullptr && fmm_plan->n_atoms == lay.n_atoms &&
            static_cast<int>(fmm_plan->atom_offset.size()) == lay.n_atoms + 1) {
            lay.atom_lmax = fmm_plan->atom_lmax;
            lay.atom_offset = fmm_plan->atom_offset;
            lay.n_dim = fmm_plan->n_dim;
        }

        // Plain previous-energy warm-start gate (no e^{i*dk*r} phase factor).
        const bool allow_warm =
            solv_cfg.warm_start && !prev_C_total.empty() && ie > 0 &&
            std::abs(energies_ext_eV[ie] - energies_ext_eV[ie - 1]) <=
                solv_cfg.warm_start_max_dE_eV;
        const std::vector<c64>* warm_ptr = allow_warm ? &prev_C_total : nullptr;

        PostResult pr{};
        StageTimings combined{};
        ErrorCertificate cert{};

        if (use_reciprocity) {
            P_rhs.resize(static_cast<size_t>(lay.n_dim) * nAng);
            build_reciprocity_rhs(cluster, lay.atom_lmax, lay.atom_offset, tmat, ie, grid,
                                  post_cfg, dft_grid, P_rhs.data(), nullptr);
            int anchor = std::clamp(emit_indices.front(), 0, std::max(0, lay.n_atoms - 1));
            SolverOutput sol;
            std::string gpu_fail_reason;
            if (!try_reciprocity_gpu_solve(cluster, lay, *rtr_plan, fmm_plan.get(), tmat, ie,
                                           P_rhs.data(), nAng, anchor, solv_cfg, warm_ptr, sol,
                                           &gpu_fail_reason)) {
                std::vector<c64> t_diag =
                    build_t_diag(cluster, lay, tmat, ie, solv_cfg.thermal_tmatrix);
                sol = dispatch_cpu_solver(cluster, lay, *rtr_plan, fmm_plan.get(), tmat, ie, t_diag,
                                          P_rhs.data(), nAng, anchor, true, solv_cfg, warm_ptr,
                                          &scan_ws, true, gpu_fail_reason);
                if (solv_cfg.compute_dwr_bound) {
                    populate_dwr_certificate(lay, *rtr_plan, fmm_plan.get(), t_diag,
                                             P_rhs.data(), nAng, true, solv_cfg, sol);
                }
            } else if (solv_cfg.compute_dwr_bound) {
                std::vector<c64> t_diag =
                    build_t_diag(cluster, lay, tmat, ie, solv_cfg.thermal_tmatrix);
                populate_dwr_certificate(lay, *rtr_plan, fmm_plan.get(), t_diag,
                                         P_rhs.data(), nAng, true, solv_cfg, sol);
            }

            pr = eval_post_reciprocity(cluster, init_state, lay.atom_lmax, lay.atom_offset, tmat, ie,
                                       sol.C_total.data(), grid, post_cfg, dft_grid);
            combined = sol.timings;
            cert = sol.certificate;
            combined.post_ms = pr.timings.post_ms;
            if (solv_cfg.warm_start) prev_C_total = std::move(sol.C_total);
        } else if (!init_state.coherent_terms.empty() || n_emit == 1) {
            int em = emit_indices.front();
            // Single-center or coherent-orbital Forward solve (GPU FMM / GPU RTR or CPU fallback)
            SolverOutput sol;
            std::string gpu_fail_reason;
            bool did_cuda = try_forward_gpu_solve(cluster, lay, *rtr_plan, fmm_plan.get(),
                                                  init_state, em, tmat, ie, solv_cfg, warm_ptr, sol,
                                                  &gpu_fail_reason);
            if (!did_cuda) {
                std::vector<c64> C0;
                int q_rhs = 0;
                if (!init_state.coherent_terms.empty()) {
                    build_initial_state_rhs(cluster, init_state, lay.atom_lmax, lay.atom_offset,
                                            tmat, ie, C0, q_rhs);
                } else {
                    build_canonical_rhs(cluster, em, init_state.l_core, lay.atom_lmax, lay.atom_offset,
                                        tmat, ie, C0, q_rhs);
                }
                std::vector<c64> t_diag = build_t_diag(cluster, lay, tmat, ie, solv_cfg.thermal_tmatrix);
                sol = dispatch_cpu_solver(cluster, lay, *rtr_plan, fmm_plan.get(), tmat, ie, t_diag,
                                          C0.data(), q_rhs, em, false, solv_cfg, warm_ptr, &scan_ws,
                                          true, gpu_fail_reason);
                if (solv_cfg.compute_dwr_bound) {
                    populate_dwr_certificate(lay, *rtr_plan, fmm_plan.get(), t_diag,
                                             C0.data(), q_rhs, false, solv_cfg, sol);
                }
            } else if (solv_cfg.compute_dwr_bound) {
                std::vector<c64> t_diag = build_t_diag(cluster, lay, tmat, ie, solv_cfg.thermal_tmatrix);
                if (sol.C_direct.size() == static_cast<size_t>(lay.n_dim) * sol.q_rhs) {
                    populate_dwr_certificate(lay, *rtr_plan, fmm_plan.get(), t_diag,
                                             sol.C_direct.data(), sol.q_rhs, false, solv_cfg, sol);
                } else {
                    std::vector<c64> C0;
                    int q_rhs = 0;
                    if (!init_state.coherent_terms.empty()) {
                        build_initial_state_rhs(cluster, init_state, lay.atom_lmax, lay.atom_offset,
                                                tmat, ie, C0, q_rhs);
                    } else {
                        build_canonical_rhs(cluster, em, init_state.l_core, lay.atom_lmax, lay.atom_offset,
                                            tmat, ie, C0, q_rhs);
                    }
                    populate_dwr_certificate(lay, *rtr_plan, fmm_plan.get(), t_diag,
                                             C0.data(), q_rhs, false, solv_cfg, sol);
                }
            }

            const c64* cdir =
                (solv_cfg.compute_I0_direct && !sol.C_direct.empty()) ? sol.C_direct.data() : nullptr;
            InitialStateSpec post_init = init_state;
            if (post_init.coherent_terms.empty() && !post_init.emitter_indices.empty()) {
                // Apply emitter weight if single weighted emitter passed
                double w0 = emit_weights[0];
                pr = eval_post_forward(cluster, post_init, lay.atom_lmax, lay.atom_offset, tmat, ie,
                                       sol.C_total.data(), sol.q_rhs, grid, post_cfg, cdir, dft_grid);
                if (w0 != 1.0) {
                    for (double& v : pr.intensity) v *= w0;
                    for (double& v : pr.intensity_direct) v *= w0;
                }
            } else {
                pr = eval_post_forward(cluster, post_init, lay.atom_lmax, lay.atom_offset, tmat, ie,
                                       sol.C_total.data(), sol.q_rhs, grid, post_cfg, cdir, dft_grid);
            }
            combined = sol.timings;
            cert = sol.certificate;
            combined.post_ms = pr.timings.post_ms;
            if (solv_cfg.warm_start) prev_C_total = std::move(sol.C_total);
        } else {
            // Batched incoherent multi-emitter Forward solve [n_dim x (n_emit * q_single)]
            int q_single = dipole_rhs_count(init_state.l_core);
            int q_batched = n_emit * q_single;
            std::vector<c64> B_all(static_cast<size_t>(lay.n_dim) * q_batched, c64(0.0, 0.0));
            std::vector<c64> C0_e;
            for (int k = 0; k < n_emit; ++k) {
                int q_chk = 0;
                build_canonical_rhs(cluster, emit_indices[k], init_state.l_core, lay.atom_lmax,
                                    lay.atom_offset, tmat, ie, C0_e, q_chk);
                for (int r = 0; r < lay.n_dim; ++r) {
                    std::copy_n(C0_e.data() + static_cast<size_t>(r) * q_single, q_single,
                                B_all.data() + static_cast<size_t>(r) * q_batched + k * q_single);
                }
            }
            std::vector<c64> t_diag = build_t_diag(cluster, lay, tmat, ie, solv_cfg.thermal_tmatrix);
            SolverOutput sol = dispatch_cpu_solver(
                cluster, lay, *rtr_plan, fmm_plan.get(), tmat, ie, t_diag,
                B_all.data(), q_batched, emit_indices.front(), false, solv_cfg, warm_ptr, &scan_ws,
                true, "");
            if (solv_cfg.compute_dwr_bound) {
                populate_dwr_certificate(lay, *rtr_plan, fmm_plan.get(), t_diag,
                                         B_all.data(), q_batched, false, solv_cfg, sol);
            }

            pr.energy_ext_eV = energies_ext_eV[ie];
            pr.intensity.assign(nAng, 0.0);
            pr.intensity_direct.assign(nAng, 0.0);
            pr.chi.assign(nAng, 0.0);
            if (post_cfg.store_per_emitter) {
                pr.per_emitter_intensity.assign(static_cast<size_t>(n_emit) * nAng, 0.0);
            }

            double post_sum_ms = 0.0;
            std::vector<c64> C_tot_k(static_cast<size_t>(lay.n_dim) * q_single);
            std::vector<c64> C_dir_k(static_cast<size_t>(lay.n_dim) * q_single);
            for (int k = 0; k < n_emit; ++k) {
                for (int r = 0; r < lay.n_dim; ++r) {
                    std::copy_n(sol.C_total.data() + static_cast<size_t>(r) * q_batched + k * q_single,
                                q_single, C_tot_k.data() + static_cast<size_t>(r) * q_single);
                    if (solv_cfg.compute_I0_direct) {
                        std::copy_n(sol.C_direct.data() + static_cast<size_t>(r) * q_batched + k * q_single,
                                    q_single, C_dir_k.data() + static_cast<size_t>(r) * q_single);
                    }
                }
                InitialStateSpec single_init = init_state;
                single_init.emitter_indices = {emit_indices[k]};
                single_init.emitter_weights.clear();
                PostResult pr_k = eval_post_forward(
                    cluster, single_init, lay.atom_lmax, lay.atom_offset, tmat, ie,
                    C_tot_k.data(), q_single, grid, post_cfg,
                    solv_cfg.compute_I0_direct ? C_dir_k.data() : nullptr, dft_grid);
                post_sum_ms += pr_k.timings.post_ms;
                double wk = emit_weights[k];
                for (int ia = 0; ia < nAng; ++ia) {
                    pr.intensity[ia] += wk * pr_k.intensity[ia];
                    pr.intensity_direct[ia] += wk * pr_k.intensity_direct[ia];
                    if (post_cfg.store_per_emitter) {
                        pr.per_emitter_intensity[static_cast<size_t>(k) * nAng + ia] = pr_k.intensity[ia];
                    }
                }
            }
            for (int ia = 0; ia < nAng; ++ia) {
                pr.chi[ia] = (pr.intensity_direct[ia] > 1e-30)
                                 ? ((pr.intensity[ia] - pr.intensity_direct[ia]) / pr.intensity_direct[ia])
                                 : 0.0;
            }
            combined = sol.timings;
            cert = sol.certificate;
            combined.post_ms = post_sum_ms;
            if (solv_cfg.warm_start) prev_C_total = std::move(sol.C_total);
        }

        if (ie == 0) {
            combined.potential_ms = prep_timings.potential_ms;
            combined.phase_shifts_ms = prep_timings.phase_shifts_ms;
            combined.tmatrix_ms = prep_timings.tmatrix_ms;
        }
        combined.propagator_build_ms = prop_ms;
        combined.fmm_build_ms = fmm_ms;
        combined.host_rss_mib = std::max({combined.host_rss_mib, pr.timings.host_rss_mib, peak_host_rss_mib()});
        combined.gpu_vram_mib = std::max(combined.gpu_vram_mib, pr.timings.gpu_vram_mib);
        combined.total_ms = combined.potential_ms + combined.phase_shifts_ms + combined.tmatrix_ms +
                            combined.propagator_build_ms + combined.fmm_build_ms +
                            combined.preconditioner_ms + combined.solve_ms + combined.post_ms;
        pr.timings = std::move(combined);
        pr.certificate = cert;
        results[ie] = std::move(pr);
    }

    return results;
}

} // namespace korringa
