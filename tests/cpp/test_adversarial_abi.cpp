/* SPDX-License-Identifier: GPL-3.0-or-later */

/**
 * @file test_adversarial_abi.cpp
 * @brief Adversarial C ABI boundary, robustness, leak-freedom, and thread-safety
 *        test suite for `libkorringa` (`include/korringa/korringa.h`).
 *
 * Strictly exercises only the exported `korringa_*` C ABI surface (linked
 * against `libkorringa.so` with zero direct CUDA or internal C++ dependencies).
 *
 * Coverage summary:
 *   1. Globals, ABI version, version string, strict RFC 3629 UTF-8 checks on
 *      `korringa_last_error()`, and NULL-handle guards on every `korringa_*`
 *      entry point (including `*_destroy` / `*_free`).
 *   2. `struct_size` negotiation (0, < uint32_t, minimum valid, older truncated
 *      structs with trailing 0xFF/0xA5/0x5A garbage bytes, oversized, UINT32_MAX)
 *      across all 4 version-negotiated structs.
 *   3. Non-finite inputs (NaN, +Inf, -Inf) for coordinates, energies, angles,
 *      tolerances, `imfp_A`, and `v0_eV` (plus state preservation after failure).
 *   4. Zero, negative, out-of-range, and overflow-boundary counts (`n_atoms`,
 *      `emitter_index`, `l_max`, `atomic_numbers`, `core_n0`/`core_l0`,
 *      `n_angles`, `max_iters`, `n_energies`, `n_proto`, `n_lmax_stride`,
 *      `energy_idx`).
 *   5. Invalid enum values on `korringa_solver_options_t` (`method_id`,
 *      `formulation_id`, `precision_id`, `device_id`), plus valid enum sweep.
 *   6. `KORRINGA_STATUS_DEVICE_MISMATCH` (92) on both
 *      `korringa_context_validate_device_tmat` and
 *      `korringa_context_run_device_scan`, plus non-dereferenced host pointers
 *      and NULL device pointers.
 *   7. Overlapping / coincident atoms (`r_ab == 0`) handled cleanly without
 *      crash, UB, or context corruption.
 *   8. Repeated create -> update_positions -> run_polar_scan ->
 *      scan_result_free -> destroy loop (60 iterations) for ASan/LSan
 *      leak-freedom, dirty-mask transitions, and deterministic repeatability.
 *   9. Concurrent thread-safety check across 4 `std::thread`s verifying
 *      thread-local `korringa_last_error()` isolation and deterministic output.
 *
 * Note on v0.4.0 `korringa.h` C ABI scope:
 *   Fields not yet exposed on the v0.4.0 C ABI structs (`abi_flags`,
 *   `KORRINGA_STATUS_ABI_MISMATCH`, `t_convention`, `wave_convention`,
 *   `k_units`, `tmatrix_symmetry`, host `t_matrix`/`k_tilde`/`u2` arrays) are
 *   intentionally not referenced here; they should be added to this suite when
 *   promoted into `include/korringa/korringa.h`.
 */

#include "korringa/korringa.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr int kMaxFatalPerCheck = 64;

std::atomic<int> g_failures{0};

bool is_valid_utf8(const char* s) noexcept {
    if (s == nullptr) {
        return false;
    }
    const auto* p = reinterpret_cast<const unsigned char*>(s);
    while (*p != '\0') {
        const unsigned char b0 = p[0];
        if (b0 <= 0x7FU) {
            ++p;
        } else if (b0 >= 0xC2U && b0 <= 0xDFU) {
            const unsigned char b1 = p[1];
            if ((b1 & 0xC0U) != 0x80U) {
                return false;
            }
            p += 2;
        } else if (b0 >= 0xE0U && b0 <= 0xEFU) {
            const unsigned char b1 = p[1];
            const unsigned char b2 = p[2];
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) {
                return false;
            }
            if (b0 == 0xE0U && b1 < 0xA0U) {
                return false; // Overlong 3-byte sequence.
            }
            if (b0 == 0xEDU && b1 >= 0xA0U) {
                return false; // UTF-16 surrogate code point (U+D800..U+DFFF).
            }
            p += 3;
        } else if (b0 >= 0xF0U && b0 <= 0xF4U) {
            const unsigned char b1 = p[1];
            const unsigned char b2 = p[2];
            const unsigned char b3 = p[3];
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
                return false;
            }
            if (b0 == 0xF0U && b1 < 0x90U) {
                return false; // Overlong 4-byte sequence.
            }
            if (b0 == 0xF4U && b1 > 0x8FU) {
                return false; // Code point > U+10FFFF.
            }
            p += 4;
        } else {
            return false;
        }
    }
    return true;
}

bool is_known_status(korringa_status_t st) noexcept {
    switch (st) {
        case KORRINGA_STATUS_OK:
        case KORRINGA_STATUS_INVALID_ARGUMENT:
        case KORRINGA_STATUS_NULL_POINTER:
        case KORRINGA_STATUS_BAD_STRUCT_SIZE:
        case KORRINGA_STATUS_NOT_SUPPORTED:
        case KORRINGA_STATUS_RUNTIME_ERROR:
        case KORRINGA_STATUS_DEVICE_MISMATCH:
            return true;
    }
    return false;
}

void record_failure(const char* file, int line, const std::string& msg) {
    const int n = g_failures.fetch_add(1, std::memory_order_relaxed);
    if (n < kMaxFatalPerCheck) {
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, msg.c_str());
    }
}

#define CHECK_TRUE(cond, msg)                                  \
    do {                                                       \
        if (!(cond)) {                                         \
            record_failure(__FILE__, __LINE__, (msg));         \
        }                                                      \
    } while (0)

void check_last_error_contract(bool expect_nonempty, const char* context) {
    const char* err = korringa_last_error();
    if (err == nullptr) {
        record_failure(__FILE__, __LINE__, std::string(context) + ": korringa_last_error() returned NULL");
        return;
    }
    if (!is_valid_utf8(err)) {
        record_failure(__FILE__, __LINE__, std::string(context) + ": korringa_last_error() returned invalid UTF-8");
        return;
    }
    if (expect_nonempty && err[0] == '\0') {
        record_failure(__FILE__, __LINE__, std::string(context) + ": expected non-empty korringa_last_error()");
    }
    if (!expect_nonempty && err[0] != '\0') {
        record_failure(__FILE__, __LINE__,
                       std::string(context) + ": expected empty korringa_last_error(), got '" + err + "'");
    }
}

void check_status(korringa_status_t got, korringa_status_t expected, const char* context) {
    if (!is_known_status(got)) {
        record_failure(__FILE__, __LINE__,
                       std::string(context) + ": unknown korringa_status_t=" +
                           std::to_string(static_cast<int>(got)));
    }
    if (got != expected) {
        record_failure(__FILE__, __LINE__,
                       std::string(context) + ": status got=" +
                           std::to_string(static_cast<int>(got)) + " expected=" +
                           std::to_string(static_cast<int>(expected)) + " err='" +
                           (korringa_last_error() != nullptr ? korringa_last_error() : "<NULL>") + "'");
    }
    check_last_error_contract(expected != KORRINGA_STATUS_OK, context);
}

korringa_cluster_desc_t make_dimer_desc(const double* pos6, const int32_t* z2, int32_t l_max = 3) {
    korringa_cluster_desc_t desc{};
    desc.struct_size = static_cast<uint32_t>(sizeof(desc));
    desc.n_atoms = 2U;
    desc.positions_angstrom = pos6;
    desc.atomic_numbers = z2;
    desc.emitter_index = 0;
    desc.l_max = l_max;
    desc.v0_eV = 10.0;
    desc.temperature_K = 0.0;
    desc.core_n0 = 3;
    desc.core_l0 = 1;
    return desc;
}

korringa_solver_options_t make_cpu_opts() {
    korringa_solver_options_t opts{};
    opts.struct_size = static_cast<uint32_t>(sizeof(opts));
    opts.method_id = 0;       // Auto
    opts.formulation_id = 0;  // Auto
    opts.precision_id = 0;    // FP64
    opts.device_id = 1;       // CPU
    opts.max_iters = 100;
    opts.tol = 1e-6;
    opts.use_dwr_bound = 0;
    opts.enable_reflection_symmetry = 0;
    return opts;
}

korringa_scan_result_t make_empty_result() {
    korringa_scan_result_t res{};
    res.struct_size = static_cast<uint32_t>(sizeof(res));
    return res;
}

korringa_device_tmatrix_view_t make_device_view(int32_t device_id) {
    korringa_device_tmatrix_view_t view{};
    view.struct_size = static_cast<uint32_t>(sizeof(view));
    view.device_id = device_id;
    view.n_energies = 1;
    view.n_proto = 1;
    view.n_lmax_stride = 5;
    view.d_k_eff = nullptr;
    view.d_t_plus = nullptr;
    view.d_t_minus = nullptr;
    view.d_lmax_used = nullptr;
    view.d_atom_to_proto = nullptr;
    view.imfp_A = 6.0;
    view.v0_eV = 10.0;
    return view;
}

bool test_globals_version_utf8_and_null_handles() {
    const int fail_before = g_failures.load(std::memory_order_relaxed);

    CHECK_TRUE(korringa_abi_version() == 1U, "korringa_abi_version() must equal 1U");
    CHECK_TRUE(static_cast<int>(KORRINGA_STATUS_DEVICE_MISMATCH) == 92,
               "KORRINGA_STATUS_DEVICE_MISMATCH must equal 92");

    const char* ver = korringa_version_string();
    CHECK_TRUE(ver != nullptr && std::strlen(ver) > 0, "korringa_version_string() must be non-empty");
    CHECK_TRUE(is_valid_utf8(ver), "korringa_version_string() must be valid UTF-8");
    CHECK_TRUE(ver != nullptr && std::strcmp(ver, "0.5.0") == 0,
               "korringa_version_string() must equal '0.5.0'");

    CHECK_TRUE(korringa_active_device_id() >= -1, "korringa_active_device_id() must be >= -1");
    check_last_error_contract(false, "initial korringa_last_error()");

    // Safe no-op calls on NULL / cold pool.
    korringa_trim_workspace_pool();
    korringa_trim_workspace_pool();
    korringa_context_destroy(nullptr);
    korringa_scan_result_free(nullptr);
    CHECK_TRUE(korringa_context_dirty_mask(nullptr) == static_cast<uint32_t>(KORRINGA_DIRTY_NONE),
               "korringa_context_dirty_mask(NULL) must return KORRINGA_DIRTY_NONE");

    const double pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const int32_t z2[2] = {29, 29};
    const double theta[4] = {0.0, 15.0, 30.0, 45.0};
    const double phi[4] = {0.0, 30.0, 60.0, 90.0};
    korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
    korringa_solver_options_t opts = make_cpu_opts();
    korringa_scan_result_t res = make_empty_result();
    korringa_device_tmatrix_view_t view = make_device_view(99);
    korringa_context_t* ctx = nullptr;

    // NULL combinations for korringa_context_create.
    check_status(korringa_context_create(nullptr, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "create(NULL, NULL)");
    check_status(korringa_context_create(nullptr, &ctx),
                 KORRINGA_STATUS_NULL_POINTER, "create(NULL, &ctx)");
    CHECK_TRUE(ctx == nullptr, "ctx must remain NULL after create(NULL, &ctx)");
    check_status(korringa_context_create(&desc, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "create(&desc, NULL)");

    korringa_cluster_desc_t desc_null_pos = desc;
    desc_null_pos.positions_angstrom = nullptr;
    check_status(korringa_context_create(&desc_null_pos, &ctx),
                 KORRINGA_STATUS_NULL_POINTER, "create(positions=NULL)");
    CHECK_TRUE(ctx == nullptr, "ctx must remain NULL after create(positions=NULL)");

    korringa_cluster_desc_t desc_null_z = desc;
    desc_null_z.atomic_numbers = nullptr;
    check_status(korringa_context_create(&desc_null_z, &ctx),
                 KORRINGA_STATUS_NULL_POINTER, "create(atomic_numbers=NULL)");
    CHECK_TRUE(ctx == nullptr, "ctx must remain NULL after create(atomic_numbers=NULL)");

    // NULL combinations for update_positions and validate_device_tmat without ctx.
    check_status(korringa_context_update_positions(nullptr, 2U, pos),
                 KORRINGA_STATUS_NULL_POINTER, "update_positions(NULL, 2, pos)");
    check_status(korringa_context_update_positions(nullptr, 0U, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "update_positions(NULL, 0, NULL)");
    check_status(korringa_context_validate_device_tmat(nullptr, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "validate_device_tmat(NULL, NULL)");
    check_status(korringa_context_validate_device_tmat(nullptr, &view),
                 KORRINGA_STATUS_NULL_POINTER, "validate_device_tmat(NULL, &view)");

    // NULL combinations for run_polar_scan and run_device_scan without ctx.
    check_status(korringa_context_run_polar_scan(nullptr, 100.0, 4U, theta, phi, &opts, &res),
                 KORRINGA_STATUS_NULL_POINTER, "run_polar_scan(ctx=NULL)");
    check_status(korringa_context_run_polar_scan(nullptr, 100.0, 0U, nullptr, nullptr, nullptr, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "run_polar_scan(all NULL)");
    check_status(korringa_context_run_device_scan(nullptr, &view, 0, 100.0, 4U, theta, phi, &opts, &res),
                 KORRINGA_STATUS_NULL_POINTER, "run_device_scan(ctx=NULL)");
    check_status(korringa_context_run_device_scan(nullptr, nullptr, 0, 100.0, 0U, nullptr, nullptr, nullptr, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "run_device_scan(all NULL)");

    // Create valid context and test remaining NULL argument paths.
    check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "create valid ctx");
    CHECK_TRUE(ctx != nullptr, "valid ctx must be non-NULL");
    if (ctx == nullptr) {
        return false;
    }

    check_status(korringa_context_update_positions(ctx, 2U, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "update_positions(ctx, 2, NULL)");
    check_status(korringa_context_validate_device_tmat(ctx, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "validate_device_tmat(ctx, NULL)");
    check_status(korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, &opts, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "run_polar_scan(out_res=NULL)");
    check_status(korringa_context_run_polar_scan(ctx, 100.0, 4U, nullptr, phi, &opts, &res),
                 KORRINGA_STATUS_NULL_POINTER, "run_polar_scan(theta=NULL)");
    check_status(korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, nullptr, &opts, &res),
                 KORRINGA_STATUS_NULL_POINTER, "run_polar_scan(phi=NULL)");
    check_status(korringa_context_run_polar_scan(ctx, 100.0, 4U, nullptr, nullptr, nullptr, &res),
                 KORRINGA_STATUS_NULL_POINTER, "run_polar_scan(theta=NULL, phi=NULL)");
    check_status(korringa_context_run_device_scan(ctx, nullptr, 0, 100.0, 4U, theta, phi, &opts, &res),
                 KORRINGA_STATUS_NULL_POINTER, "run_device_scan(tmat_view=NULL)");
    check_status(korringa_context_run_device_scan(ctx, &view, 0, 100.0, 4U, theta, phi, &opts, nullptr),
                 KORRINGA_STATUS_NULL_POINTER, "run_device_scan(out_res=NULL)");

    korringa_context_destroy(ctx);
    return g_failures.load(std::memory_order_relaxed) == fail_before;
}

bool test_struct_size_and_trailing_garbage() {
    const int fail_before = g_failures.load(std::memory_order_relaxed);

    const double pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const int32_t z2[2] = {29, 29};
    const double theta[2] = {0.0, 30.0};
    const double phi[2] = {0.0, 45.0};
    korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
    korringa_solver_options_t opts = make_cpu_opts();
    korringa_device_tmatrix_view_t view = make_device_view(99);
    korringa_scan_result_t res = make_empty_result();
    korringa_context_t* ctx = nullptr;

    const uint32_t bad_desc_sizes[] = {
        0U,
        1U,
        2U,
        3U,
        static_cast<uint32_t>(sizeof(desc) + 1U),
        static_cast<uint32_t>(sizeof(desc) + 16U),
        std::numeric_limits<uint32_t>::max() - 3U,
        std::numeric_limits<uint32_t>::max(),
    };
    for (uint32_t sz : bad_desc_sizes) {
        desc.struct_size = sz;
        ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx),
                     KORRINGA_STATUS_BAD_STRUCT_SIZE, "cluster_desc bad struct_size");
        CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on bad cluster_desc struct_size");
    }

    // Minimum legal header size (only struct_size): remaining fields must be zeroed -> n_atoms == 0.
    desc = make_dimer_desc(pos, z2);
    desc.struct_size = static_cast<uint32_t>(sizeof(uint32_t));
    check_status(korringa_context_create(&desc, &ctx),
                 KORRINGA_STATUS_INVALID_ARGUMENT, "cluster_desc min struct_size (n_atoms=0)");
    CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on min cluster_desc struct_size");

    // Older smaller cluster_desc with trailing non-zero 0xFF garbage (would be invalid core_n0/l0=-1 if read).
    {
        alignas(korringa_cluster_desc_t) unsigned char buf[sizeof(korringa_cluster_desc_t) + 32];
        std::memset(buf, 0xFF, sizeof(buf));
        desc = make_dimer_desc(pos, z2);
        const uint32_t trunc_sz = static_cast<uint32_t>(offsetof(korringa_cluster_desc_t, core_n0));
        desc.struct_size = trunc_sz;
        std::memcpy(buf, &desc, trunc_sz);
        check_status(korringa_context_create(reinterpret_cast<const korringa_cluster_desc_t*>(buf), &ctx),
                     KORRINGA_STATUS_OK, "cluster_desc truncated core_n0 with trailing 0xFF garbage");
        korringa_context_destroy(ctx);
        ctx = nullptr;
    }

    // Older smaller cluster_desc omitting temperature_K with trailing 0xFF garbage (NaN if read).
    {
        alignas(korringa_cluster_desc_t) unsigned char buf[sizeof(korringa_cluster_desc_t) + 32];
        std::memset(buf, 0xFF, sizeof(buf));
        desc = make_dimer_desc(pos, z2);
        const uint32_t trunc_sz = static_cast<uint32_t>(offsetof(korringa_cluster_desc_t, temperature_K));
        desc.struct_size = trunc_sz;
        std::memcpy(buf, &desc, trunc_sz);
        check_status(korringa_context_create(reinterpret_cast<const korringa_cluster_desc_t*>(buf), &ctx),
                     KORRINGA_STATUS_OK, "cluster_desc truncated temperature_K with trailing 0xFF garbage");
        CHECK_TRUE(ctx != nullptr, "truncated cluster_desc must yield non-NULL ctx");
    }

    if (ctx == nullptr) {
        return false;
    }

    // Bad struct_size on korringa_solver_options_t.
    const uint32_t bad_opt_sizes[] = {
        0U,
        1U,
        2U,
        3U,
        static_cast<uint32_t>(sizeof(opts) + 1U),
        static_cast<uint32_t>(sizeof(opts) + 64U),
        std::numeric_limits<uint32_t>::max(),
    };
    for (uint32_t sz : bad_opt_sizes) {
        korringa_solver_options_t bad_opts = opts;
        bad_opts.struct_size = sz;
        res = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 2U, theta, phi, &bad_opts, &res),
                     KORRINGA_STATUS_BAD_STRUCT_SIZE, "solver_options bad struct_size");
    }

    // Truncated solver_options omitting tol + trailing 0xFF (would be NaN if read).
    {
        alignas(korringa_solver_options_t) unsigned char buf[sizeof(korringa_solver_options_t) + 32];
        std::memset(buf, 0xFF, sizeof(buf));
        korringa_solver_options_t trunc_opts = opts;
        const uint32_t trunc_sz = static_cast<uint32_t>(offsetof(korringa_solver_options_t, tol));
        trunc_opts.struct_size = trunc_sz;
        std::memcpy(buf, &trunc_opts, trunc_sz);
        res = make_empty_result();
        check_status(korringa_context_run_polar_scan(
                         ctx, 100.0, 2U, theta, phi,
                         reinterpret_cast<const korringa_solver_options_t*>(buf), &res),
                     KORRINGA_STATUS_OK, "solver_options truncated tol with trailing 0xFF garbage");
        korringa_scan_result_free(&res);
    }

    // Truncated solver_options omitting enable_reflection_symmetry + trailing 0xA5 garbage.
    {
        alignas(korringa_solver_options_t) unsigned char buf[sizeof(korringa_solver_options_t) + 32];
        std::memset(buf, 0xA5, sizeof(buf));
        korringa_solver_options_t trunc_opts = opts;
        const uint32_t trunc_sz =
            static_cast<uint32_t>(offsetof(korringa_solver_options_t, enable_reflection_symmetry));
        trunc_opts.struct_size = trunc_sz;
        std::memcpy(buf, &trunc_opts, trunc_sz);
        res = make_empty_result();
        check_status(korringa_context_run_polar_scan(
                         ctx, 100.0, 2U, theta, phi,
                         reinterpret_cast<const korringa_solver_options_t*>(buf), &res),
                     KORRINGA_STATUS_OK,
                     "solver_options truncated enable_reflection_symmetry with trailing 0xA5 garbage");
        korringa_scan_result_free(&res);
    }

    // Bad struct_size on korringa_device_tmatrix_view_t.
    const uint32_t bad_view_sizes[] = {
        0U,
        1U,
        3U,
        static_cast<uint32_t>(sizeof(view) + 4U),
        std::numeric_limits<uint32_t>::max(),
    };
    for (uint32_t sz : bad_view_sizes) {
        korringa_device_tmatrix_view_t bad_view = view;
        bad_view.struct_size = sz;
        res = make_empty_result();
        check_status(korringa_context_validate_device_tmat(ctx, &bad_view),
                     KORRINGA_STATUS_BAD_STRUCT_SIZE, "device_view bad struct_size (validate)");
        check_status(korringa_context_run_device_scan(ctx, &bad_view, 0, 100.0, 2U, theta, phi, &opts, &res),
                     KORRINGA_STATUS_BAD_STRUCT_SIZE, "device_view bad struct_size (run_device_scan)");
    }

    // Truncated device_view omitting v0_eV with trailing 0xFF garbage (NaN if read) & mismatched device_id.
    {
        alignas(korringa_device_tmatrix_view_t) unsigned char buf[sizeof(korringa_device_tmatrix_view_t) + 32];
        std::memset(buf, 0xFF, sizeof(buf));
        korringa_device_tmatrix_view_t trunc_view = make_device_view(99);
        const uint32_t trunc_sz = static_cast<uint32_t>(offsetof(korringa_device_tmatrix_view_t, v0_eV));
        trunc_view.struct_size = trunc_sz;
        std::memcpy(buf, &trunc_view, trunc_sz);
        check_status(korringa_context_validate_device_tmat(
                         ctx, reinterpret_cast<const korringa_device_tmatrix_view_t*>(buf)),
                     KORRINGA_STATUS_DEVICE_MISMATCH,
                     "truncated device_view with trailing 0xFF garbage");
    }

    // Bad struct_size on korringa_scan_result_t.
    const uint32_t bad_res_sizes[] = {
        0U,
        1U,
        2U,
        3U,
        static_cast<uint32_t>(sizeof(res) + 4U),
        static_cast<uint32_t>(sizeof(res) + 128U),
        std::numeric_limits<uint32_t>::max(),
    };
    for (uint32_t sz : bad_res_sizes) {
        korringa_scan_result_t bad_res = make_empty_result();
        bad_res.struct_size = sz;
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 2U, theta, phi, &opts, &bad_res),
                     KORRINGA_STATUS_BAD_STRUCT_SIZE, "scan_result bad struct_size (polar)");
        check_status(korringa_context_run_device_scan(ctx, &view, 0, 100.0, 2U, theta, phi, &opts, &bad_res),
                     KORRINGA_STATUS_BAD_STRUCT_SIZE, "scan_result bad struct_size (device)");
    }

    // Truncated korringa_scan_result_t omitting `intensity` with sentinel bytes beyond struct_size.
    {
        alignas(korringa_scan_result_t) unsigned char buf[sizeof(korringa_scan_result_t) + 64];
        std::memset(buf, 0x5A, sizeof(buf));
        const uint32_t trunc_sz = static_cast<uint32_t>(offsetof(korringa_scan_result_t, intensity));
        std::memcpy(buf, &trunc_sz, sizeof(uint32_t));
        check_status(korringa_context_run_polar_scan(
                         ctx, 100.0, 2U, theta, phi, &opts,
                         reinterpret_cast<korringa_scan_result_t*>(buf)),
                     KORRINGA_STATUS_OK, "truncated scan_result omitting intensity");
        bool sentinel_ok = true;
        for (size_t i = trunc_sz; i < sizeof(buf); ++i) {
            if (buf[i] != 0x5AU) {
                sentinel_ok = false;
                break;
            }
        }
        CHECK_TRUE(sentinel_ok, "truncated scan_result must not write past user struct_size");
    }

    // Guarded korringa_scan_result_free edge cases (0, tiny < intensity offset, oversized).
    {
        korringa_scan_result_t zero_res{};
        zero_res.struct_size = 0U;
        korringa_scan_result_free(&zero_res);

        korringa_scan_result_t tiny_res{};
        tiny_res.struct_size = 2U;
        korringa_scan_result_free(&tiny_res);
        CHECK_TRUE(tiny_res.struct_size == 2U, "scan_result_free preserves tiny struct_size");

        alignas(korringa_scan_result_t) unsigned char buf[sizeof(korringa_scan_result_t) + 64];
        std::memset(buf, 0, sizeof(korringa_scan_result_t));
        std::memset(buf + sizeof(korringa_scan_result_t), 0x5A, 64);
        const uint32_t over_sz = static_cast<uint32_t>(sizeof(korringa_scan_result_t) + 64U);
        std::memcpy(buf, &over_sz, sizeof(uint32_t));
        korringa_scan_result_free(reinterpret_cast<korringa_scan_result_t*>(buf));
        bool sentinel_ok = true;
        for (size_t i = sizeof(korringa_scan_result_t); i < sizeof(buf); ++i) {
            if (buf[i] != 0x5AU) {
                sentinel_ok = false;
                break;
            }
        }
        CHECK_TRUE(sentinel_ok, "oversized scan_result_free must cap memset at sizeof(korringa_scan_result_t)");
    }

    korringa_context_destroy(ctx);
    return g_failures.load(std::memory_order_relaxed) == fail_before;
}

bool test_nonfinite_inputs() {
    const int fail_before = g_failures.load(std::memory_order_relaxed);

    const double base_pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const int32_t z2[2] = {29, 29};
    const double base_theta[3] = {0.0, 25.0, 50.0};
    const double base_phi[3] = {0.0, 45.0, 90.0};
    const double bad_nf[3] = {kNaN, kInf, -kInf};
    const korringa_solver_options_t base_opts = make_cpu_opts();
    const int32_t active_dev = korringa_active_device_id();
    const korringa_status_t expected_view_nf_st =
        (active_dev < 0) ? KORRINGA_STATUS_NOT_SUPPORTED : KORRINGA_STATUS_INVALID_ARGUMENT;

    // Non-finite positions, v0_eV, temperature_K on korringa_context_create.
    for (double bv : bad_nf) {
        for (size_t idx = 0; idx < 6; ++idx) {
            double bad_pos[6];
            std::memcpy(bad_pos, base_pos, sizeof(base_pos));
            bad_pos[idx] = bv;
            korringa_cluster_desc_t desc = make_dimer_desc(bad_pos, z2);
            korringa_context_t* ctx = nullptr;
            check_status(korringa_context_create(&desc, &ctx),
                         KORRINGA_STATUS_INVALID_ARGUMENT, "create non-finite position");
            CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on non-finite position");
        }

        korringa_cluster_desc_t desc_v0 = make_dimer_desc(base_pos, z2);
        desc_v0.v0_eV = bv;
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc_v0, &ctx),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "create non-finite v0_eV");
        CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on non-finite v0_eV");

        korringa_cluster_desc_t desc_t = make_dimer_desc(base_pos, z2);
        desc_t.temperature_K = bv;
        check_status(korringa_context_create(&desc_t, &ctx),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "create non-finite temperature_K");
        CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on non-finite temperature_K");
    }

    // Create valid context and capture baseline scan after clearing dirty mask.
    korringa_cluster_desc_t desc = make_dimer_desc(base_pos, z2);
    korringa_context_t* ctx = nullptr;
    check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "nonfinite test ctx create");
    if (ctx == nullptr) {
        return false;
    }

    korringa_scan_result_t ref = make_empty_result();
    check_status(korringa_context_run_polar_scan(ctx, 100.0, 3U, base_theta, base_phi, &base_opts, &ref),
                 KORRINGA_STATUS_OK, "nonfinite baseline scan");
    std::vector<double> ref_intensity;
    if (ref.intensity != nullptr && ref.n_points == 3U) {
        ref_intensity.assign(ref.intensity, ref.intensity + ref.n_points);
    }
    korringa_scan_result_free(&ref);

    // Non-finite update_positions must fail and leave dirty mask & geometry untouched.
    for (double bv : bad_nf) {
        for (size_t idx = 0; idx < 6; ++idx) {
            double bad_pos[6];
            std::memcpy(bad_pos, base_pos, sizeof(base_pos));
            bad_pos[idx] = bv;
            check_status(korringa_context_update_positions(ctx, 2U, bad_pos),
                         KORRINGA_STATUS_INVALID_ARGUMENT, "update_positions non-finite");
            CHECK_TRUE(korringa_context_dirty_mask(ctx) == static_cast<uint32_t>(KORRINGA_DIRTY_NONE),
                       "failed update_positions must not alter dirty mask");
        }
    }

    // Confirm stored geometry was not corrupted by failed updates.
    korringa_scan_result_t after = make_empty_result();
    check_status(korringa_context_run_polar_scan(ctx, 100.0, 3U, base_theta, base_phi, &base_opts, &after),
                 KORRINGA_STATUS_OK, "scan after failed update_positions");
    if (after.intensity != nullptr && after.n_points == ref_intensity.size()) {
        for (size_t i = 0; i < ref_intensity.size(); ++i) {
            const double diff = std::abs(after.intensity[i] - ref_intensity[i]);
            CHECK_TRUE(diff <= 1e-13 * std::max(1.0, std::abs(ref_intensity[i])),
                       "intensity must match baseline after failed update_positions");
        }
    } else {
        CHECK_TRUE(false, "scan result shape mismatch after failed update_positions");
    }
    korringa_scan_result_free(&after);

    // Non-finite ke_eV, theta_deg, phi_deg, tol on korringa_context_run_polar_scan.
    for (double bv : bad_nf) {
        korringa_scan_result_t res = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, bv, 3U, base_theta, base_phi, &base_opts, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "run_polar_scan non-finite ke_eV");

        korringa_solver_options_t bad_opts = base_opts;
        bad_opts.tol = bv;
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 3U, base_theta, base_phi, &bad_opts, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "run_polar_scan non-finite tol");

        for (size_t idx : {size_t{0}, size_t{2}}) {
            double bad_th[3];
            double bad_ph[3];
            std::memcpy(bad_th, base_theta, sizeof(base_theta));
            std::memcpy(bad_ph, base_phi, sizeof(base_phi));
            bad_th[idx] = bv;
            bad_ph[idx] = bv;
            check_status(korringa_context_run_polar_scan(ctx, 100.0, 3U, bad_th, base_phi, &base_opts, &res),
                         KORRINGA_STATUS_INVALID_ARGUMENT, "run_polar_scan non-finite theta_deg");
            check_status(korringa_context_run_polar_scan(ctx, 100.0, 3U, base_theta, bad_ph, &base_opts, &res),
                         KORRINGA_STATUS_INVALID_ARGUMENT, "run_polar_scan non-finite phi_deg");
        }

        // Non-finite imfp_A and v0_eV on device T-matrix view.
        korringa_device_tmatrix_view_t v_imfp = make_device_view(active_dev);
        v_imfp.imfp_A = bv;
        check_status(korringa_context_validate_device_tmat(ctx, &v_imfp),
                     expected_view_nf_st, "validate_device_tmat non-finite imfp_A");
        check_status(korringa_context_run_device_scan(ctx, &v_imfp, 0, 100.0, 3U, base_theta, base_phi, &base_opts, &res),
                     expected_view_nf_st, "run_device_scan non-finite imfp_A");

        korringa_device_tmatrix_view_t v_v0 = make_device_view(active_dev);
        v_v0.v0_eV = bv;
        check_status(korringa_context_validate_device_tmat(ctx, &v_v0),
                     expected_view_nf_st, "validate_device_tmat non-finite v0_eV");
        check_status(korringa_context_run_device_scan(ctx, &v_v0, 0, 100.0, 3U, base_theta, base_phi, &base_opts, &res),
                     expected_view_nf_st, "run_device_scan non-finite v0_eV");
    }

    korringa_context_destroy(ctx);
    return g_failures.load(std::memory_order_relaxed) == fail_before;
}

bool test_zero_negative_and_boundary_counts() {
    const int fail_before = g_failures.load(std::memory_order_relaxed);

    const double pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const int32_t z2[2] = {29, 29};
    const double theta[2] = {0.0, 30.0};
    const double phi[2] = {0.0, 0.0};
    const korringa_solver_options_t base_opts = make_cpu_opts();
    const int32_t active_dev = korringa_active_device_id();
    const korringa_status_t expected_view_bad_st =
        (active_dev < 0) ? KORRINGA_STATUS_NOT_SUPPORTED : KORRINGA_STATUS_INVALID_ARGUMENT;

    // Invalid n_atoms.
    const size_t bad_natoms[] = {
        0U,
        static_cast<size_t>(INT_MAX) + 1ULL,
        std::numeric_limits<size_t>::max(),
    };
    for (size_t na : bad_natoms) {
        korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
        desc.n_atoms = na;
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "create bad n_atoms");
        CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on bad n_atoms");
    }

    // Invalid emitter_index.
    const int32_t bad_emitters[] = {-1, -42, 2, 99, INT32_MIN, INT32_MAX};
    for (int32_t em : bad_emitters) {
        korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
        desc.emitter_index = em;
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "create bad emitter_index");
        CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on bad emitter_index");
    }

    // Invalid l_max.
    const int32_t bad_lmax[] = {-1, -10, 41, 100, INT32_MIN, INT32_MAX};
    for (int32_t lm : bad_lmax) {
        korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
        desc.l_max = lm;
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "create bad l_max");
        CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on bad l_max");
    }

    // Invalid atomic_numbers.
    const int32_t bad_z[] = {0, -1, -29, 93, 118, INT32_MIN, INT32_MAX};
    for (int32_t zb : bad_z) {
        const int32_t z_arr[2] = {29, zb};
        korringa_cluster_desc_t desc = make_dimer_desc(pos, z_arr);
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "create bad atomic_number");
        CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on bad atomic_number");
    }

    // Negative temperature_K.
    for (double t : {-1e-12, -1.0, -300.0}) {
        korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
        desc.temperature_K = t;
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "create negative temperature_K");
        CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on negative temperature_K");
    }

    // Invalid (core_n0, core_l0) quantum numbers.
    const struct {
        int32_t n0;
        int32_t l0;
    } bad_cores[] = {
        {-1, 0},
        {0, 1},
        {1, -1},
        {1, 1},
        {2, 2},
        {3, 5},
        {INT32_MIN, 0},
        {3, INT32_MAX},
    };
    for (const auto& c : bad_cores) {
        korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
        desc.core_n0 = c.n0;
        desc.core_l0 = c.l0;
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "create invalid core_n0/core_l0");
        CHECK_TRUE(ctx == nullptr, "ctx must remain NULL on invalid core_n0/core_l0");
    }

    // Valid context boundary tests.
    korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
    korringa_context_t* ctx = nullptr;
    check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "boundary ctx create");
    if (ctx == nullptr) {
        return false;
    }

    // Mismatched update_positions counts.
    for (size_t bad_n : {size_t{0}, size_t{1}, size_t{3}, std::numeric_limits<size_t>::max()}) {
        check_status(korringa_context_update_positions(ctx, bad_n, pos),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "update_positions bad n_atoms");
    }

    // Zero / negative ke_eV.
    for (double bad_ke : {0.0, -1e-9, -10.0, -1000.0}) {
        korringa_scan_result_t res = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, bad_ke, 2U, theta, phi, &base_opts, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "run_polar_scan bad ke_eV");
    }

    // Zero / overflow n_angles.
    const size_t bad_nangles[] = {
        0U,
        static_cast<size_t>(INT_MAX) + 1ULL,
        std::numeric_limits<size_t>::max(),
    };
    for (size_t na : bad_nangles) {
        korringa_scan_result_t res = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, 100.0, na, theta, phi, &base_opts, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "run_polar_scan bad n_angles");
    }

    // Negative max_iters and tol.
    for (int32_t bad_mi : {-1, -100, INT32_MIN}) {
        korringa_solver_options_t bad_opts = base_opts;
        bad_opts.max_iters = bad_mi;
        korringa_scan_result_t res = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 2U, theta, phi, &bad_opts, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "run_polar_scan negative max_iters");
    }
    for (double bad_tol : {-1e-12, -1.0}) {
        korringa_solver_options_t bad_opts = base_opts;
        bad_opts.tol = bad_tol;
        korringa_scan_result_t res = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 2U, theta, phi, &bad_opts, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "run_polar_scan negative tol");
    }

    // Zero / negative dimensions and imfp_A on korringa_device_tmatrix_view_t.
    for (int32_t bad_d : {0, -1, INT32_MIN}) {
        korringa_device_tmatrix_view_t v1 = make_device_view(active_dev);
        v1.n_energies = bad_d;
        check_status(korringa_context_validate_device_tmat(ctx, &v1),
                     expected_view_bad_st, "validate_device_tmat bad n_energies");

        korringa_device_tmatrix_view_t v2 = make_device_view(active_dev);
        v2.n_proto = bad_d;
        check_status(korringa_context_validate_device_tmat(ctx, &v2),
                     expected_view_bad_st, "validate_device_tmat bad n_proto");

        korringa_device_tmatrix_view_t v3 = make_device_view(active_dev);
        v3.n_lmax_stride = bad_d;
        check_status(korringa_context_validate_device_tmat(ctx, &v3),
                     expected_view_bad_st, "validate_device_tmat bad n_lmax_stride");
    }
    for (double bad_imfp : {0.0, -1e-9, -5.0}) {
        korringa_device_tmatrix_view_t v = make_device_view(active_dev);
        v.imfp_A = bad_imfp;
        check_status(korringa_context_validate_device_tmat(ctx, &v),
                     expected_view_bad_st, "validate_device_tmat bad imfp_A");
    }
    korringa_context_destroy(ctx);

    // Valid minimal boundary: N=1 atom, l_max=0, n_angles=1, core_n0=0/core_l0=0 (defaults to 1s).
    {
        const double single_pos[3] = {0.0, 0.0, 0.0};
        const int32_t single_z[1] = {29};
        korringa_cluster_desc_t sdesc{};
        sdesc.struct_size = static_cast<uint32_t>(sizeof(sdesc));
        sdesc.n_atoms = 1U;
        sdesc.positions_angstrom = single_pos;
        sdesc.atomic_numbers = single_z;
        sdesc.emitter_index = 0;
        sdesc.l_max = 0;
        sdesc.v0_eV = 10.0;
        sdesc.temperature_K = 0.0;
        sdesc.core_n0 = 0;
        sdesc.core_l0 = 0;

        korringa_context_t* sctx = nullptr;
        check_status(korringa_context_create(&sdesc, &sctx), KORRINGA_STATUS_OK, "create N=1 l_max=0 ctx");
        if (sctx != nullptr) {
            korringa_scan_result_t sres = make_empty_result();
            const double th1 = 20.0;
            const double ph1 = 0.0;
            check_status(korringa_context_run_polar_scan(sctx, 100.0, 1U, &th1, &ph1, &base_opts, &sres),
                         KORRINGA_STATUS_OK, "run_polar_scan N=1 l_max=0 n_angles=1");
            CHECK_TRUE(sres.n_points == 1U && sres.intensity != nullptr &&
                           std::isfinite(sres.intensity[0]) && sres.intensity[0] >= 0.0,
                       "minimal boundary scan intensity must be finite and non-negative");
            korringa_scan_result_free(&sres);
            korringa_context_destroy(sctx);
        }
    }

    return g_failures.load(std::memory_order_relaxed) == fail_before;
}

bool test_invalid_enums() {
    const int fail_before = g_failures.load(std::memory_order_relaxed);

    const double pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const int32_t z2[2] = {29, 29};
    const double theta[2] = {0.0, 30.0};
    const double phi[2] = {0.0, 45.0};
    korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
    korringa_context_t* ctx = nullptr;
    check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "enum test ctx create");
    if (ctx == nullptr) {
        return false;
    }

    const korringa_solver_options_t base_opts = make_cpu_opts();
    korringa_scan_result_t res = make_empty_result();

    for (int32_t bad_m : {-1, -100, 20, 21, 99, INT32_MIN, INT32_MAX}) {
        korringa_solver_options_t o = base_opts;
        o.method_id = bad_m;
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 2U, theta, phi, &o, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "invalid method_id");
    }
    for (int32_t bad_f : {-1, -100, 3, 4, 99, INT32_MIN, INT32_MAX}) {
        korringa_solver_options_t o = base_opts;
        o.formulation_id = bad_f;
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 2U, theta, phi, &o, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "invalid formulation_id");
    }
    for (int32_t bad_p : {-1, -100, 4, 5, 99, INT32_MIN, INT32_MAX}) {
        korringa_solver_options_t o = base_opts;
        o.precision_id = bad_p;
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 2U, theta, phi, &o, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "invalid precision_id");
    }
    for (int32_t bad_d : {-1, -100, 3, 92, 99, INT32_MIN, INT32_MAX}) {
        korringa_solver_options_t o = base_opts;
        o.device_id = bad_d;
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 2U, theta, phi, &o, &res),
                     KORRINGA_STATUS_INVALID_ARGUMENT, "invalid device_id");
    }

    // Smoke-check valid formulation_id {0, 1, 2} and method_id {0, 1, 2} on CPU.
    for (int32_t form : {0, 1, 2}) {
        for (int32_t meth : {0, 1, 2}) {
            korringa_solver_options_t o = base_opts;
            o.formulation_id = form;
            o.method_id = meth;
            res = make_empty_result();
            check_status(korringa_context_run_polar_scan(ctx, 100.0, 2U, theta, phi, &o, &res),
                         KORRINGA_STATUS_OK, "valid enum combination");
            CHECK_TRUE(res.n_points == 2U && res.intensity != nullptr &&
                           std::isfinite(res.intensity[0]) && res.intensity[0] > 0.0 &&
                           std::isfinite(res.intensity[1]) && res.intensity[1] > 0.0,
                       "valid enum combination must yield finite positive intensities");
            korringa_scan_result_free(&res);
        }
    }

    korringa_context_destroy(ctx);
    return g_failures.load(std::memory_order_relaxed) == fail_before;
}

bool test_device_mismatch_and_device_scan_guards() {
    const int fail_before = g_failures.load(std::memory_order_relaxed);

    const double pos[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const int32_t z2[2] = {29, 29};
    const double theta[2] = {0.0, 30.0};
    const double phi[2] = {0.0, 0.0};
    korringa_cluster_desc_t desc = make_dimer_desc(pos, z2);
    korringa_context_t* ctx = nullptr;
    check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "device mismatch ctx create");
    if (ctx == nullptr) {
        return false;
    }

    const korringa_solver_options_t opts = make_cpu_opts();
    const int32_t active_dev = korringa_active_device_id();
    const int32_t mismatched_ids[] = {
        92,
        99,
        (active_dev >= 0) ? (active_dev + 1) : 0,
        INT32_MAX,
    };

    for (int32_t dev : mismatched_ids) {
        korringa_device_tmatrix_view_t v = make_device_view(dev);
        korringa_scan_result_t res = make_empty_result();
        check_status(korringa_context_validate_device_tmat(ctx, &v),
                     KORRINGA_STATUS_DEVICE_MISMATCH, "validate_device_tmat mismatched device_id");
        check_status(korringa_context_run_device_scan(ctx, &v, 0, 100.0, 2U, theta, phi, &opts, &res),
                     KORRINGA_STATUS_DEVICE_MISMATCH, "run_device_scan mismatched device_id");
    }

    if (active_dev >= 0) {
        // On CUDA builds, device_id = -1 mismatches active GPU device inside validate_device_tmat_ptrs.
        korringa_device_tmatrix_view_t v_neg = make_device_view(-1);
        korringa_scan_result_t res = make_empty_result();
        check_status(korringa_context_validate_device_tmat(ctx, &v_neg),
                     KORRINGA_STATUS_DEVICE_MISMATCH, "validate_device_tmat device_id=-1 on CUDA");
        check_status(korringa_context_run_device_scan(ctx, &v_neg, 0, 100.0, 2U, theta, phi, &opts, &res),
                     KORRINGA_STATUS_DEVICE_MISMATCH, "run_device_scan device_id=-1 on CUDA");
    }

    // Bogus host stack pointers with matching device_id must never crash or be dereferenced.
    {
        double fake_host_buf[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        korringa_device_tmatrix_view_t v_host = make_device_view(active_dev);
        v_host.d_k_eff = fake_host_buf;
        v_host.d_t_plus = fake_host_buf;
        v_host.d_t_minus = fake_host_buf;
        korringa_scan_result_t res = make_empty_result();
        const korringa_status_t expected_host_st =
            (active_dev < 0) ? KORRINGA_STATUS_NOT_SUPPORTED : KORRINGA_STATUS_INVALID_ARGUMENT;
        check_status(korringa_context_validate_device_tmat(ctx, &v_host),
                     expected_host_st, "validate_device_tmat host pointers");
        check_status(korringa_context_run_device_scan(ctx, &v_host, 0, 100.0, 2U, theta, phi, &opts, &res),
                     expected_host_st, "run_device_scan host pointers");
    }

    // NULL device pointers with matching device_id.
    {
        korringa_device_tmatrix_view_t v_null = make_device_view(active_dev);
        korringa_scan_result_t res = make_empty_result();
        const korringa_status_t expected_null_st =
            (active_dev < 0) ? KORRINGA_STATUS_NOT_SUPPORTED : KORRINGA_STATUS_NULL_POINTER;
        check_status(korringa_context_validate_device_tmat(ctx, &v_null),
                     expected_null_st, "validate_device_tmat NULL device pointers");
        check_status(korringa_context_run_device_scan(ctx, &v_null, 0, 100.0, 2U, theta, phi, &opts, &res),
                     expected_null_st, "run_device_scan NULL device pointers");
    }

    korringa_context_destroy(ctx);
    return g_failures.load(std::memory_order_relaxed) == fail_before;
}

bool test_coincident_overlapping_atoms() {
    const int fail_before = g_failures.load(std::memory_order_relaxed);

    const double theta[3] = {0.0, 25.0, 50.0};
    const double phi[3] = {0.0, 30.0, 60.0};
    const korringa_solver_options_t opts = make_cpu_opts();

    auto check_coincident_result = [&](korringa_status_t st, korringa_scan_result_t& res, const char* label) {
        CHECK_TRUE(is_known_status(st), std::string(label) + ": unknown status");
        check_last_error_contract(st != KORRINGA_STATUS_OK, label);
        if (st == KORRINGA_STATUS_OK) {
            CHECK_TRUE(res.intensity != nullptr && res.n_points == 3U,
                       std::string(label) + ": OK result must populate intensity");
            if (res.intensity != nullptr) {
                for (size_t i = 0; i < res.n_points; ++i) {
                    CHECK_TRUE(std::isfinite(res.intensity[i]) && res.intensity[i] >= 0.0,
                               std::string(label) + ": intensity must be finite and non-negative");
                }
            }
            korringa_scan_result_free(&res);
        } else {
            CHECK_TRUE(st == KORRINGA_STATUS_INVALID_ARGUMENT || st == KORRINGA_STATUS_RUNTIME_ERROR,
                       std::string(label) + ": expected INVALID_ARGUMENT or RUNTIME_ERROR");
        }
    };

    // Case A: 2 Cu atoms exactly coincident at (0, 0, 0).
    {
        const double pos_eq[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const int32_t z2[2] = {29, 29};
        korringa_cluster_desc_t desc = make_dimer_desc(pos_eq, z2);
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "coincident 2-atom create");
        if (ctx != nullptr) {
            korringa_scan_result_t res = make_empty_result();
            const korringa_status_t st =
                korringa_context_run_polar_scan(ctx, 100.0, 3U, theta, phi, &opts, &res);
            check_coincident_result(st, res, "coincident 2-atom scan");
            korringa_context_destroy(ctx);
        }
    }

    // Case B: 3 Cu atoms where atoms 1 and 2 coincide at (0, 0, 2.55).
    {
        const double pos3[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55, 0.0, 0.0, 2.55};
        const int32_t z3[3] = {29, 29, 29};
        korringa_cluster_desc_t desc{};
        desc.struct_size = static_cast<uint32_t>(sizeof(desc));
        desc.n_atoms = 3U;
        desc.positions_angstrom = pos3;
        desc.atomic_numbers = z3;
        desc.emitter_index = 0;
        desc.l_max = 3;
        desc.v0_eV = 10.0;
        desc.temperature_K = 0.0;
        desc.core_n0 = 3;
        desc.core_l0 = 1;

        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "coincident 3-atom create");
        if (ctx != nullptr) {
            korringa_scan_result_t res = make_empty_result();
            const korringa_status_t st =
                korringa_context_run_polar_scan(ctx, 100.0, 3U, theta, phi, &opts, &res);
            check_coincident_result(st, res, "coincident 3-atom scan");
            korringa_context_destroy(ctx);
        }
    }

    // Case C: Valid dimer moved to coincident position, scanned, then restored to valid geometry.
    {
        const double pos_ok[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
        const double pos_eq[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const int32_t z2[2] = {29, 29};
        korringa_cluster_desc_t desc = make_dimer_desc(pos_ok, z2);
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "recovery ctx create");
        if (ctx != nullptr) {
            check_status(korringa_context_update_positions(ctx, 2U, pos_eq),
                         KORRINGA_STATUS_OK, "move to coincident positions");
            korringa_scan_result_t res_eq = make_empty_result();
            const korringa_status_t st_eq =
                korringa_context_run_polar_scan(ctx, 100.0, 3U, theta, phi, &opts, &res_eq);
            check_coincident_result(st_eq, res_eq, "moved coincident scan");

            check_status(korringa_context_update_positions(ctx, 2U, pos_ok),
                         KORRINGA_STATUS_OK, "restore valid positions");
            korringa_scan_result_t res_ok = make_empty_result();
            check_status(korringa_context_run_polar_scan(ctx, 100.0, 3U, theta, phi, &opts, &res_ok),
                         KORRINGA_STATUS_OK, "scan after restoring valid positions");
            CHECK_TRUE(res_ok.intensity != nullptr && res_ok.n_points == 3U &&
                           std::isfinite(res_ok.intensity[0]) && res_ok.intensity[0] > 0.0,
                       "restored context scan must succeed with finite positive intensity");
            korringa_scan_result_free(&res_ok);
            korringa_context_destroy(ctx);
        }
    }

    return g_failures.load(std::memory_order_relaxed) == fail_before;
}

bool test_lifecycle_leak_and_determinism_loop() {
    const int fail_before = g_failures.load(std::memory_order_relaxed);

    constexpr int kIterations = 60;
    const double pos0[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const double pos1[6] = {0.0, 0.0, 0.0, 0.15, -0.05, 2.70};
    const int32_t z2[2] = {29, 29};
    const double theta[4] = {0.0, 15.0, 30.0, 45.0};
    const double phi[4] = {0.0, 30.0, 60.0, 90.0};
    const korringa_solver_options_t opts = make_cpu_opts();
    const uint32_t expected_moved_dirty =
        static_cast<uint32_t>(KORRINGA_DIRTY_POSITIONS | KORRINGA_DIRTY_PROPAGATOR);

    std::vector<double> ref0;
    std::vector<double> ref1;

    for (int iter = 0; iter < kIterations; ++iter) {
        korringa_cluster_desc_t desc = make_dimer_desc(pos0, z2, 3);
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "loop create");
        if (ctx == nullptr) {
            return false;
        }
        CHECK_TRUE(korringa_context_dirty_mask(ctx) == static_cast<uint32_t>(KORRINGA_DIRTY_ALL),
                   "loop fresh ctx must have KORRINGA_DIRTY_ALL");

        korringa_scan_result_t r0 = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, &opts, &r0),
                     KORRINGA_STATUS_OK, "loop run_polar_scan pos0");
        CHECK_TRUE(korringa_context_dirty_mask(ctx) == static_cast<uint32_t>(KORRINGA_DIRTY_NONE),
                   "loop dirty mask must clear after scan pos0");
        CHECK_TRUE(r0.n_points == 4U && r0.intensity != nullptr, "loop r0 shape invalid");

        if (r0.n_points == 4U && r0.intensity != nullptr) {
            if (iter == 0) {
                ref0.assign(r0.intensity, r0.intensity + 4);
            }
            for (size_t i = 0; i < 4U; ++i) {
                const double val = r0.intensity[i];
                CHECK_TRUE(std::isfinite(val) && val > 0.0, "loop r0 intensity finite & positive");
                const double rel = std::abs(val - ref0[i]) / std::max(1.0, std::abs(ref0[i]));
                CHECK_TRUE(rel <= 1e-13, "loop r0 deterministic repeatability violated");
            }
        }
        korringa_scan_result_free(&r0);
        CHECK_TRUE(r0.intensity == nullptr && r0.n_points == 0U, "loop r0 free must clear fields");
        korringa_scan_result_free(&r0); // Double-free safety.

        check_status(korringa_context_update_positions(ctx, 2U, pos1),
                     KORRINGA_STATUS_OK, "loop update_positions pos1");
        CHECK_TRUE((korringa_context_dirty_mask(ctx) & expected_moved_dirty) == expected_moved_dirty,
                   "loop update_positions must set POSITIONS | PROPAGATOR dirty bits");

        korringa_scan_result_t r1 = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, &opts, &r1),
                     KORRINGA_STATUS_OK, "loop run_polar_scan pos1");
        CHECK_TRUE(korringa_context_dirty_mask(ctx) == static_cast<uint32_t>(KORRINGA_DIRTY_NONE),
                   "loop dirty mask must clear after scan pos1");
        CHECK_TRUE(r1.n_points == 4U && r1.intensity != nullptr, "loop r1 shape invalid");

        if (r1.n_points == 4U && r1.intensity != nullptr) {
            if (iter == 0) {
                ref1.assign(r1.intensity, r1.intensity + 4);
            }
            for (size_t i = 0; i < 4U; ++i) {
                const double val = r1.intensity[i];
                CHECK_TRUE(std::isfinite(val) && val > 0.0, "loop r1 intensity finite & positive");
                const double rel = std::abs(val - ref1[i]) / std::max(1.0, std::abs(ref1[i]));
                CHECK_TRUE(rel <= 1e-13, "loop r1 deterministic repeatability violated");
            }
        }
        korringa_scan_result_free(&r1);
        korringa_scan_result_free(&r1); // Double-free safety.
        korringa_context_destroy(ctx);

        if ((iter + 1) % 15 == 0) {
            korringa_trim_workspace_pool();
        }
    }

    // Verify update_positions actually changed the computed intensity profile.
    if (ref0.size() == 4U && ref1.size() == 4U) {
        double max_delta = 0.0;
        for (size_t i = 0; i < 4U; ++i) {
            max_delta = std::max(max_delta, std::abs(ref1[i] - ref0[i]));
        }
        CHECK_TRUE(max_delta > 0.0, "update_positions must invalidate cache and change intensity");
    }

    return g_failures.load(std::memory_order_relaxed) == fail_before;
}

bool test_thread_safety_4_threads() {
    const int fail_before = g_failures.load(std::memory_order_relaxed);

    constexpr int kThreads = 4;
    constexpr int kItersPerThread = 6;
    const double pos0[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 2.55};
    const double pos1[6] = {0.0, 0.0, 0.0, -0.10, 0.12, 2.68};
    const int32_t z2[2] = {29, 29};
    const double theta[4] = {0.0, 20.0, 40.0, 60.0};
    const double phi[4] = {0.0, 45.0, 90.0, 180.0};
    const korringa_solver_options_t opts = make_cpu_opts();

    // Single-threaded deterministic reference.
    std::vector<double> ref0(4, 0.0);
    std::vector<double> ref1(4, 0.0);
    {
        korringa_cluster_desc_t desc = make_dimer_desc(pos0, z2, 3);
        korringa_context_t* ctx = nullptr;
        check_status(korringa_context_create(&desc, &ctx), KORRINGA_STATUS_OK, "thread ref create");
        if (ctx == nullptr) {
            return false;
        }
        korringa_scan_result_t r0 = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, &opts, &r0),
                     KORRINGA_STATUS_OK, "thread ref scan0");
        if (r0.n_points == 4U && r0.intensity != nullptr) {
            ref0.assign(r0.intensity, r0.intensity + 4);
        }
        korringa_scan_result_free(&r0);

        check_status(korringa_context_update_positions(ctx, 2U, pos1),
                     KORRINGA_STATUS_OK, "thread ref update");
        korringa_scan_result_t r1 = make_empty_result();
        check_status(korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, &opts, &r1),
                     KORRINGA_STATUS_OK, "thread ref scan1");
        if (r1.n_points == 4U && r1.intensity != nullptr) {
            ref1.assign(r1.intensity, r1.intensity + 4);
        }
        korringa_scan_result_free(&r1);
        korringa_context_destroy(ctx);
    }

    std::atomic<int> thread_failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&]() {
            for (int iter = 0; iter < kItersPerThread; ++iter) {
                // Verify thread-local error capture does not leak across threads.
                const korringa_status_t err_st = korringa_context_create(nullptr, nullptr);
                const char* err_msg = korringa_last_error();
                if (err_st != KORRINGA_STATUS_NULL_POINTER || err_msg == nullptr ||
                    err_msg[0] == '\0' || !is_valid_utf8(err_msg)) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                }

                korringa_cluster_desc_t desc = make_dimer_desc(pos0, z2, 3);
                korringa_context_t* ctx = nullptr;
                if (korringa_context_create(&desc, &ctx) != KORRINGA_STATUS_OK || ctx == nullptr) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const char* ok_err = korringa_last_error();
                if (ok_err == nullptr || ok_err[0] != '\0' || !is_valid_utf8(ok_err)) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                }

                korringa_scan_result_t r0 = make_empty_result();
                if (korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, &opts, &r0) !=
                        KORRINGA_STATUS_OK ||
                    r0.n_points != 4U || r0.intensity == nullptr) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                    korringa_scan_result_free(&r0);
                    korringa_context_destroy(ctx);
                    continue;
                }
                for (size_t i = 0; i < 4U; ++i) {
                    const double rel = std::abs(r0.intensity[i] - ref0[i]) / std::max(1.0, std::abs(ref0[i]));
                    if (!std::isfinite(r0.intensity[i]) || r0.intensity[i] <= 0.0 || rel > 1e-12) {
                        thread_failures.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                }
                korringa_scan_result_free(&r0);

                if (korringa_context_update_positions(ctx, 2U, pos1) != KORRINGA_STATUS_OK) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                    korringa_context_destroy(ctx);
                    continue;
                }
                korringa_scan_result_t r1 = make_empty_result();
                if (korringa_context_run_polar_scan(ctx, 100.0, 4U, theta, phi, &opts, &r1) !=
                        KORRINGA_STATUS_OK ||
                    r1.n_points != 4U || r1.intensity == nullptr) {
                    thread_failures.fetch_add(1, std::memory_order_relaxed);
                    korringa_scan_result_free(&r1);
                    korringa_context_destroy(ctx);
                    continue;
                }
                for (size_t i = 0; i < 4U; ++i) {
                    const double rel = std::abs(r1.intensity[i] - ref1[i]) / std::max(1.0, std::abs(ref1[i]));
                    if (!std::isfinite(r1.intensity[i]) || r1.intensity[i] <= 0.0 || rel > 1e-12) {
                        thread_failures.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                }
                korringa_scan_result_free(&r1);
                korringa_context_destroy(ctx);
            }
        });
    }
    for (std::thread& w : workers) {
        w.join();
    }
    korringa_trim_workspace_pool();

    CHECK_TRUE(thread_failures.load(std::memory_order_relaxed) == 0,
               "4-thread concurrent create/scan/update/destroy recorded failures");
    return g_failures.load(std::memory_order_relaxed) == fail_before;
}

} // namespace

int main() {
    struct TestCase {
        const char* name;
        bool (*fn)();
    };
    const TestCase cases[] = {
        {"globals_version_utf8_and_null_handles", test_globals_version_utf8_and_null_handles},
        {"struct_size_and_trailing_garbage", test_struct_size_and_trailing_garbage},
        {"nonfinite_inputs", test_nonfinite_inputs},
        {"zero_negative_and_boundary_counts", test_zero_negative_and_boundary_counts},
        {"invalid_enums", test_invalid_enums},
        {"device_mismatch_and_device_scan_guards", test_device_mismatch_and_device_scan_guards},
        {"coincident_overlapping_atoms", test_coincident_overlapping_atoms},
        {"lifecycle_leak_and_determinism_loop", test_lifecycle_leak_and_determinism_loop},
        {"thread_safety_4_threads", test_thread_safety_4_threads},
    };

    int passed = 0;
    const int total = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    for (const TestCase& tc : cases) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = tc.fn();
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[%s] %s (%.1f ms)\n", ok ? "PASS" : "FAIL", tc.name, ms);
        if (ok) {
            ++passed;
        }
    }

    const int total_assert_failures = g_failures.load(std::memory_order_relaxed);
    if (passed != total || total_assert_failures != 0) {
        std::fprintf(stderr, "test_adversarial_abi FAILED (%d/%d cases passed, %d assertion failure(s))\n",
                     passed, total, total_assert_failures);
        return EXIT_FAILURE;
    }
    std::printf("test_adversarial_abi PASSED (%d/%d cases).\n", passed, total);
    return EXIT_SUCCESS;
}
