/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef KORRINGA_KORRINGA_H
#define KORRINGA_KORRINGA_H

/**
 * @file korringa.h
 * @brief Pure C17/C23 public ABI for the korringa multiple-scattering library.
 *
 * All version-negotiated structs begin with `uint32_t struct_size`, which callers
 * must initialize to `sizeof(struct_type)` before passing them to any API call.
 * Boolean-like flags use `int32_t` (`0` = false, non-zero = true) for strict
 * C17 and C23 compatibility under `-Wpedantic`.
 */

#include <stddef.h>
#include <stdint.h>

#include "korringa/export.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum korringa_status {
    KORRINGA_STATUS_OK = 0,
    KORRINGA_STATUS_INVALID_ARGUMENT = 1,
    KORRINGA_STATUS_NULL_POINTER = 2,
    KORRINGA_STATUS_BAD_STRUCT_SIZE = 3,
    KORRINGA_STATUS_NOT_SUPPORTED = 4,
    KORRINGA_STATUS_RUNTIME_ERROR = 5,
    KORRINGA_STATUS_DEVICE_MISMATCH = 92
} korringa_status_t;

typedef enum korringa_dirty_flag {
    KORRINGA_DIRTY_NONE = 0,
    KORRINGA_DIRTY_POSITIONS = 1u << 0,
    KORRINGA_DIRTY_TMATRIX = 1u << 1,
    KORRINGA_DIRTY_PROPAGATOR = 1u << 2,
    KORRINGA_DIRTY_ALL = 0xFFu
} korringa_dirty_flag_t;

typedef struct korringa_context korringa_context_t;

typedef struct korringa_solver_options {
    uint32_t struct_size;
    int32_t method_id;
    int32_t formulation_id;
    int32_t precision_id;
    int32_t device_id;
    int32_t max_iters;
    double tol;
    int32_t use_dwr_bound;
    int32_t enable_reflection_symmetry;
} korringa_solver_options_t;

typedef struct korringa_cluster_desc {
    uint32_t struct_size;
    size_t n_atoms;
    const double* positions_angstrom;
    const int32_t* atomic_numbers;
    int32_t emitter_index;
    int32_t l_max;
    double v0_eV;
    double temperature_K;
    int32_t core_n0;
    int32_t core_l0;
} korringa_cluster_desc_t;

/**
 * @brief Device-resident T-matrix view matching external DFT/T-matrix device buffers.
 *
 * - `d_k_eff`: `[n_energies]` complex128 device pointer in `Bohr^-1`.
 * - `d_t_plus`, `d_t_minus`: `[n_energies * n_proto * n_lmax_stride]` complex128
 *   device pointers in dimensionless EDAC convention `exp(i*delta)*sin(delta)`.
 * - `d_lmax_used`: optional device int32 array of per-atom or per-(energy,atom) cutoffs.
 * - `d_atom_to_proto`: optional device int32 array `[n_atoms]` mapping atoms to prototypes.
 */
typedef struct korringa_device_tmatrix_view {
    uint32_t struct_size;
    int32_t device_id;
    int32_t n_energies;
    int32_t n_proto;
    int32_t n_lmax_stride;
    const void* d_k_eff;
    const void* d_t_plus;
    const void* d_t_minus;
    const int32_t* d_lmax_used;
    const int32_t* d_atom_to_proto;
    double imfp_A;
    double v0_eV;
} korringa_device_tmatrix_view_t;

typedef struct korringa_scan_result {
    uint32_t struct_size;
    size_t n_points;
    double* intensity;
    int32_t iterations;
    double final_rel_residual;
    int32_t method_used_code;
    int32_t device_used_code;
    double solve_ms;
} korringa_scan_result_t;

KORRINGA_API uint32_t korringa_abi_version(void);
KORRINGA_API const char* korringa_version_string(void);
KORRINGA_API const char* korringa_last_error(void);
KORRINGA_API int32_t korringa_active_device_id(void);
KORRINGA_API void korringa_trim_workspace_pool(void);

KORRINGA_API korringa_status_t korringa_context_create(
    const korringa_cluster_desc_t* desc,
    korringa_context_t** out_ctx);

KORRINGA_API void korringa_context_destroy(korringa_context_t* ctx);

KORRINGA_API korringa_status_t korringa_context_update_positions(
    korringa_context_t* ctx,
    size_t n_atoms,
    const double* xyz_angstrom);

KORRINGA_API uint32_t korringa_context_dirty_mask(const korringa_context_t* ctx);

KORRINGA_API korringa_status_t korringa_context_validate_device_tmat(
    const korringa_context_t* ctx,
    const korringa_device_tmatrix_view_t* view);

KORRINGA_API korringa_status_t korringa_context_run_polar_scan(
    korringa_context_t* ctx,
    double ke_eV,
    size_t n_angles,
    const double* theta_deg,
    const double* phi_deg,
    const korringa_solver_options_t* opts,
    korringa_scan_result_t* out_res);

/**
 * @brief Run a polar scan using caller-supplied device-resident T-matrix buffers.
 *
 * Note (ABI v1): `korringa_device_tmatrix_view_t` does not carry radial dipole
 * matrix elements or core-to-continuum phase factors; ABI v1 therefore sets
 * unit/s-channel radial dipoles (`radial_dipole_minus = radial_dipole_plus = 1`).
 * For `core_l0 >= 1`, the relative `l_c - 1` vs `l_c + 1` dipole ratio and phase
 * are omitted. Use the C++ or Python API with radial dipole tables for full
 * `p`/`d`/`f` core-level amplitudes.
 */
KORRINGA_API korringa_status_t korringa_context_run_device_scan(
    korringa_context_t* ctx,
    const korringa_device_tmatrix_view_t* tmat_view,
    int32_t energy_idx,
    double ke_eV,
    size_t n_angles,
    const double* theta_deg,
    const double* phi_deg,
    const korringa_solver_options_t* opts,
    korringa_scan_result_t* out_res);

KORRINGA_API void korringa_scan_result_free(korringa_scan_result_t* res);

/* 256-bit runtime citation bitmask (bit index maps to canonical BibTeX entry). */
typedef struct korringa_citation_set_t {
    uint64_t bits[4];
} korringa_citation_set_t;

/* Writes BibTeX entries for all set bits into `buf` (returns required byte length
 * excluding NUL terminator; pass buf=NULL, buf_len=0 to query required size). */
KORRINGA_API size_t korringa_citations_bibtex(
    const korringa_citation_set_t* set,
    char* buf,
    size_t buf_len);

#ifdef __cplusplus
}
#endif

#endif /* KORRINGA_KORRINGA_H */
