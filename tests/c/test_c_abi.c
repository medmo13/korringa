/* SPDX-License-Identifier: GPL-3.0-or-later */

/**
 * @file test_c_abi.c
 * @brief Pure C17 / C23 ABI conformance test suite for libkorringa.
 */

#include "korringa/korringa.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

static void test_version_and_globals(void) {
    const uint32_t abi = korringa_abi_version();
    const char* ver = korringa_version_string();
    const int32_t dev = korringa_active_device_id();

    CHECK_TRUE(abi == 1U, "korringa_abi_version() must return 1U");
    CHECK_TRUE(ver != NULL && strlen(ver) > 0, "korringa_version_string() must be non-empty");
    CHECK_TRUE(strcmp(ver, "0.5.0") == 0, "korringa_version_string() must equal 0.5.0");
    CHECK_TRUE(dev >= -1, "korringa_active_device_id() must be >= -1");
    CHECK_TRUE(korringa_last_error() != NULL, "korringa_last_error() must never be NULL");

    korringa_trim_workspace_pool();
    korringa_context_destroy(NULL);
    korringa_scan_result_free(NULL);
    CHECK_TRUE(korringa_context_dirty_mask(NULL) == (uint32_t)KORRINGA_DIRTY_NONE,
               "korringa_context_dirty_mask(NULL) must return KORRINGA_DIRTY_NONE");
}

static void test_struct_size_negotiation(void) {
    const double pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const int32_t z_nums[2] = {29, 29};

    korringa_cluster_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.n_atoms = 2;
    desc.positions_angstrom = pos;
    desc.atomic_numbers = z_nums;
    desc.emitter_index = 0;
    desc.l_max = 4;
    desc.v0_eV = 10.0;
    desc.temperature_K = 0.0;
    desc.core_n0 = 3;
    desc.core_l0 = 1;

    korringa_context_t* ctx = NULL;

    /* struct_size == 0 must fail with KORRINGA_STATUS_BAD_STRUCT_SIZE */
    desc.struct_size = 0U;
    CHECK_TRUE(korringa_context_create(&desc, &ctx) == KORRINGA_STATUS_BAD_STRUCT_SIZE,
               "struct_size == 0 must fail with BAD_STRUCT_SIZE");
    CHECK_TRUE(ctx == NULL, "out_ctx must remain NULL on error");

    /* Oversized struct_size must fail with KORRINGA_STATUS_BAD_STRUCT_SIZE */
    desc.struct_size = (uint32_t)(sizeof(desc) + 8U);
    CHECK_TRUE(korringa_context_create(&desc, &ctx) == KORRINGA_STATUS_BAD_STRUCT_SIZE,
               "oversized struct_size must fail with BAD_STRUCT_SIZE");
    CHECK_TRUE(ctx == NULL, "out_ctx must remain NULL on oversized struct");

    /* Smaller older struct_size (omitting trailing fields) must succeed */
    desc.struct_size = (uint32_t)offsetof(korringa_cluster_desc_t, temperature_K);
    CHECK_TRUE(korringa_context_create(&desc, &ctx) == KORRINGA_STATUS_OK,
               "older smaller korringa_cluster_desc_t struct_size must succeed");
    CHECK_TRUE(ctx != NULL, "ctx must be non-NULL for smaller older struct");
    korringa_context_destroy(ctx);
    ctx = NULL;

    /* NULL inputs */
    CHECK_TRUE(korringa_context_create(NULL, &ctx) == KORRINGA_STATUS_NULL_POINTER,
               "NULL desc must return NULL_POINTER");
    desc.struct_size = (uint32_t)sizeof(desc);
    CHECK_TRUE(korringa_context_create(&desc, NULL) == KORRINGA_STATUS_NULL_POINTER,
               "NULL out_ctx must return NULL_POINTER");
}

static void test_scan_dirty_mask_and_device_mismatch(void) {
    const double pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const double moved_pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.65};
    const int32_t z_nums[2] = {29, 29};

    korringa_cluster_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = (uint32_t)sizeof(desc);
    desc.n_atoms = 2;
    desc.positions_angstrom = pos;
    desc.atomic_numbers = z_nums;
    desc.emitter_index = 0;
    desc.l_max = 4;
    desc.v0_eV = 10.0;
    desc.temperature_K = 0.0;
    desc.core_n0 = 3;
    desc.core_l0 = 1;

    korringa_context_t* ctx = NULL;
    CHECK_TRUE(korringa_context_create(&desc, &ctx) == KORRINGA_STATUS_OK,
               "korringa_context_create must succeed");
    CHECK_TRUE(ctx != NULL, "ctx must be non-NULL");
    CHECK_TRUE(korringa_context_dirty_mask(ctx) == (uint32_t)KORRINGA_DIRTY_ALL,
               "freshly created context must have KORRINGA_DIRTY_ALL");

    const double theta[4] = {0.0, 15.0, 30.0, 45.0};
    const double phi[4] = {0.0, 0.0, 0.0, 0.0};

    /* Check bad struct_size on solver_options and scan_result */
    korringa_scan_result_t bad_res;
    memset(&bad_res, 0, sizeof(bad_res));
    bad_res.struct_size = 0U;
    CHECK_TRUE(korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, NULL, &bad_res) ==
                   KORRINGA_STATUS_BAD_STRUCT_SIZE,
               "out_res struct_size == 0 must return BAD_STRUCT_SIZE");

    korringa_solver_options_t bad_opts;
    memset(&bad_opts, 0, sizeof(bad_opts));
    bad_opts.struct_size = (uint32_t)(sizeof(bad_opts) + 4U);
    korringa_scan_result_t res;
    memset(&res, 0, sizeof(res));
    res.struct_size = (uint32_t)sizeof(res);
    CHECK_TRUE(korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, &bad_opts, &res) ==
                   KORRINGA_STATUS_BAD_STRUCT_SIZE,
               "oversized opts struct_size must return BAD_STRUCT_SIZE");

    /* Valid polar scan with older smaller opts struct */
    korringa_solver_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = (uint32_t)offsetof(korringa_solver_options_t, enable_reflection_symmetry);
    opts.method_id = 0;      /* Auto */
    opts.formulation_id = 0; /* Auto */
    opts.precision_id = 0;   /* FP64 */
    opts.device_id = 1;      /* CPU */
    opts.max_iters = 100;
    opts.tol = 1e-6;

    const korringa_status_t scan_st =
        korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, &opts, &res);
    CHECK_TRUE(scan_st == KORRINGA_STATUS_OK, "korringa_context_run_polar_scan must succeed");
    CHECK_TRUE(res.n_points == 4U, "result n_points must equal 4");
    CHECK_TRUE(res.intensity != NULL, "result intensity must be non-NULL");
    if (res.intensity != NULL) {
        for (size_t i = 0; i < res.n_points; ++i) {
            CHECK_TRUE(isfinite(res.intensity[i]) && res.intensity[i] > 0.0,
                       "intensity entries must be finite and positive");
        }
    }
    CHECK_TRUE(korringa_context_dirty_mask(ctx) == (uint32_t)KORRINGA_DIRTY_NONE,
               "dirty mask must clear after successful polar scan");

    /* Free result and check double-free safety */
    korringa_scan_result_free(&res);
    CHECK_TRUE(res.intensity == NULL && res.n_points == 0U,
               "korringa_scan_result_free must clear intensity and n_points");
    korringa_scan_result_free(&res);

    /* Non-finite position update must fail cleanly */
    const double nan_pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, (double)NAN};
    CHECK_TRUE(korringa_context_update_positions(ctx, 2U, nan_pos) ==
                   KORRINGA_STATUS_INVALID_ARGUMENT,
               "NaN position must fail with INVALID_ARGUMENT");
    CHECK_TRUE(strlen(korringa_last_error()) > 0,
               "korringa_last_error() must describe position validation failure");

    /* Valid position update must set DIRTY_POSITIONS | DIRTY_PROPAGATOR */
    CHECK_TRUE(korringa_context_update_positions(ctx, 2U, moved_pos) == KORRINGA_STATUS_OK,
               "korringa_context_update_positions must succeed");
    const uint32_t expected_dirty =
        (uint32_t)(KORRINGA_DIRTY_POSITIONS | KORRINGA_DIRTY_PROPAGATOR);
    CHECK_TRUE((korringa_context_dirty_mask(ctx) & expected_dirty) == expected_dirty,
               "update_positions must set DIRTY_POSITIONS | DIRTY_PROPAGATOR");

    /* Device ID mismatch must return 92 (KORRINGA_STATUS_DEVICE_MISMATCH) */
    korringa_device_tmatrix_view_t dev_view;
    memset(&dev_view, 0, sizeof(dev_view));
    dev_view.struct_size = (uint32_t)sizeof(dev_view);
    dev_view.device_id = 99;
    dev_view.n_energies = 1;
    dev_view.n_proto = 1;
    dev_view.n_lmax_stride = 5;
    dev_view.imfp_A = 6.0;
    dev_view.v0_eV = 10.0;

    CHECK_TRUE((int)KORRINGA_STATUS_DEVICE_MISMATCH == 92,
               "KORRINGA_STATUS_DEVICE_MISMATCH must equal 92");
    CHECK_TRUE(korringa_context_validate_device_tmat(ctx, &dev_view) ==
                   KORRINGA_STATUS_DEVICE_MISMATCH,
               "mismatched device_id must return KORRINGA_STATUS_DEVICE_MISMATCH (92)");

    korringa_context_destroy(ctx);
}

int main(void) {
    test_version_and_globals();
    test_struct_size_negotiation();
    test_scan_dirty_mask_and_device_mismatch();

    if (g_failures != 0) {
        fprintf(stderr, "test_c_abi FAILED with %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    printf("test_c_abi PASSED (C standard=%ldL)\n", (long)__STDC_VERSION__);
    return EXIT_SUCCESS;
}
