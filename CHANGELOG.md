# Changelog

All notable changes to `korringa` are documented in this file following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and semantic versioning (promoted from `0.1.x` stabilization, `0.2.x` ABI/interop, and `0.3.x` adjoint/fitting waves to `0.4.0`).

## [0.4.0] - 2026-12-19

### Added
- **Milestone Consolidation (`v0.3.1`–`v0.3.2` Adjoint & Inverse Structure-Fitting Wave):**
  - **Complete Exact Adjoint Physics Engine:** Exact implicit differentiation through `SmoothDFT` surface barrier (`barrier_model="smooth_dft"`), smooth softplus surface-depth regularization (`PostConfig::z_surf_softplus_tau_A`), uncorrelated and correlated far-field Debye-Waller factors (`farfield_dw`, `farfield_dw_correlated`), detector angular-cone transpose pullback `W_cone^T` (`cone_sigma_deg`), C2 taper edge derivative `dw_taper/dR` (`use_c2_taper`), correlated edge derivative `dw_cdw/dR` (`enable_cdw_edges`), `Pm.T` domain-averaging transpose pullback (`domain_rotations`, `domain_average_after`), and scalar optical/thermal parameter sensitivities (`compute_parameter_gradients`: `grad_V0`, `grad_imfp`, `grad_u2`, `grad_s02`).
  - **Analytic Differentiable Loss Objectives:** Pure-NumPy `pendry_rp_with_grad` and `poisson_nll_with_grad` exported at top level in `korringa` alongside `compute_adjoint_gradients(..., loss_mode="pendry_rp"|"poisson_nll")`.
  - **Hybrid Structure-Fitting Engine (`korringa.fit`):** Declarative `FitParameter`/`FitParameterTree`, hybrid `(mu, lambda)` CMA-ES -> projected L-BFGS-B optimization (`run_hybrid_fit`, `fit_structure`) enforcing physical $\lambda_e/4$ spatial step caps (`wavelength_step_cap_A`), Fisher/Hessian covariance, `Corr_ij`, $\kappa(F)$, `pendry_n_idp`, `AIC`/`BIC`, explicit systematic model-bias caveats, `errors.csv`, and `history.info` provenance logs.
  - **Tier-B Experimental Pilot Validation:** Verified `benchmarks/tier_b_pilot.py` on `Sb/Ag(111)` (`hv = 80, 90 eV`) and `h-BN/Ni(111)` (`N 1s` PhD) confirming monotonic `R_P(dV0_opt) <= R_P(dV0=0)` improvement.

### Changed
- **Version Single Source of Truth (`0.4.0`):** Synchronized `0.4.0` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `include/korringa/types.hpp`, `python/korringa/__init__.py`, `python/korringa/config.py` (`"korringa.config/v0.4.0"`, backward-compatible with `v0.1.4`–`v0.3.2`), `README.md`, `tests/cpp/test_oracles.cpp`, `tests/c/test_c_abi.c`, `tests/test_v016_symmetry_cbs.py`, and `CHANGELOG.md`.

## [0.3.2] - 2026-12-19

### Added
- **Differentiable Structure-Fitting Engine (`python/korringa/fit.py`):**
  - **Hierarchical Parameter Tree & Hybrid Optimizer:** Added `korringa.fit` with declarative structural and non-structural parameter tree specifications (bound/coupled atomic coordinates, `V0`, `imfp`, `u2`, `s02`) and a hybrid `CMA-ES -> L-BFGS-B` optimization loop with a physical $\lambda/4$ step-size cap.
  - **Differentiable Objectives & Model Selection:** Integrated exact reverse-mode `poisson_nll` and `pendry_rp` objectives alongside information-theoretic model-selection diagnostics (`AIC`, `BIC`, and Pendry effective degrees of freedom `n_idp`).
  - **Fisher/Hessian Uncertainty & Provenance Artifacts:** Added covariance/uncertainty reporting (`errors.csv`, parameter correlation matrix `Corr_ij`, Fisher condition number $\kappa(F)$ with explicit systematic model-bias caveat) and reproducible `history.info` trajectory logging.
  - **Tier-B Physical Parity Validation:** Validated structural refinement parity on surface-alloy and 2D-overlayer benchmarks `Sb/Ag(111)` and `h-BN/Ni(111)`.

### Changed
- **Version Single Source of Truth (`0.3.2`):** Synchronized `0.3.2` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `include/korringa/types.hpp`, `python/korringa/config.py` (`"korringa.config/v0.3.2"`, backward-compatible with `v0.1.4`–`v0.3.1`), `tests/cpp/test_oracles.cpp`, `tests/c/test_c_abi.c`, and `CHANGELOG.md`.

## [0.3.1] - 2026-12-19

### Added
- **Complete Exact Adjoint Engine (`src/core/adjoint.cpp`, `include/korringa/adjoint.hpp`):**
  - **Smooth surface barrier & far-field thermal gradients:** Added exact adjoint differentiation through `SmoothDFT` barrier transmission/attenuation (`barrier_model="smooth_dft"`), smooth softplus surface height regularization (`PostConfig::z_surf_softplus_tau_A`), and uncorrelated/correlated far-field Debye-Waller damping (`farfield_dw`, `farfield_dw_correlated`).
  - **Detector cone & propagator-edge adjoints:** Added exact transpose angular-cone integration `W_cone^T` (`cone_sigma_deg`), C2 distance-taper edge derivative `dw_taper/dR` (`use_c2_taper`), and correlated Debye-Waller edge derivative `dw_cdw/dR` (`enable_cdw_edges`).
  - **Reciprocity & non-structural parameter sensitivities:** Added exact reciprocity adjoint support alongside `Pm.T` transpose contraction, plus analytic intensity gradients `grad_V0`, `grad_imfp`, `grad_u2`, and `grad_s02`.
- **Differentiable Loss & Objective Functions (`python/korringa/metrics.py`):**
  - Added pure-NumPy `pendry_rp_with_grad(x, intensity_calc, intensity_ref, *, vi=4.0, axis="energy", grid="native")` implementing the exact reverse-mode pullback of `pendry_rp` (uniform/non-uniform 2nd-order `np.gradient` adjoint, linear interpolation pullback, Lorentzian pre-smoothing adjoint, and pole-free $Y$ derivative).
  - Added `poisson_nll_with_grad(intensity_calc, counts_obs, *, exposure=1.0, eps=1e-12, mean=False)` returning exact Poisson negative log-likelihood and gradient.
- **`PostConfig` Softplus Field (`python/korringa/config.py`):** Added `PostConfig.z_surf_softplus_tau_A: float = 0.0` with finite `>= 0.0` validation and updated `KORRINGA_CONFIG_SCHEMA` to `"korringa.config/v0.3.1"` (backward-compatible with `v0.1.4`–`v0.3.0`).

### Changed
- **Version Single Source of Truth (`0.3.1`):** Synchronized `0.3.1` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `python/korringa/config.py`, and `CHANGELOG.md`.

## [0.3.0] - 2026-12-19

### Added
- **Milestone `0.3.0` promotion** consolidating the verified `v0.2.1`–`v0.2.2` release wave:
  - **Stable C17/C23 Public ABI & Cleanroom Linkage (`v0.2.1`):** Opaque-handle `libkorringa.so` (`include/korringa/korringa.h`, `export.h`, `libkorringa.map`, `-fvisibility=hidden`, `copy_struct_from_user` `struct_size` negotiation), `scripts/check_cleanroom.py --audit-libs`, and `Taris v2` zero-copy GPU `device_ptrs` bridge with strict `device_id` mismatch (`status=92`).
  - **Host-RAM LRU Cache & `BasisMeta`/`SingleSiteT` (`v0.2.2`):** Thread-safe `KorringaCache` with deterministic SHA-256 keying, RAM LRU eviction, atomic `.npz`/`.json` persistence, and lazy `h5py` HDF5 spill with `.npz` fallback.
  - **Incremental Dirty-Flag Updates, ASE & Pymatgen (`v0.2.2`):** `DIRTY_*` bitflags and `update_positions()` across `Cluster` and `Propagator` (preserving both `RTRPlan` and `FmmPlan`, plus `apply_g0` support for `FmmPlan`), zero-dependency `KorringaASECalculator` (`intensity`, `energy`, `forces`), and `Cluster`/`Structure` `.as_dict()`/`.from_dict()` (`@module`/`@class`) + lazy `pymatgen` conversion.
  - **Circular Dependency Breaks (`v0.2.1`–`v0.2.2`):** Eliminated `propagator.cpp` -> `solvers_ext.hpp` and `thermal_mc.py` -> `korringa/__init__.py` runtime cycles, enforced continuously by `scripts/check_cleanroom.py --audit-libs`.

### Changed
- **Version Single Source of Truth (`0.3.0`):** Synchronized `0.3.0` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `include/korringa/types.hpp`, `python/korringa/__init__.py`, `python/korringa/config.py` (`"korringa.config/v0.3.0"`, backward-compatible with `v0.1.4`–`v0.2.2`), `README.md`, `tests/cpp/test_oracles.cpp`, `tests/c/test_c_abi.c`, and `CHANGELOG.md`.

## [0.2.2] - 2026-12-19

### Added
- **Host-RAM LRU & Atomic SHA-256 Cache (`python/korringa/cache.py`):** Added `BasisMeta`, `SingleSiteT`, and thread-safe `KorringaCache` featuring deterministic SHA-256 keying, RAM LRU eviction, atomic `.npz`/`.json` persistence, and lazy `h5py` HDF5 spill (`spill_to_hdf5`/`load_from_hdf5`) with transparent `.npz` fallback.
- **Dirty-Flag Incremental Updates (`python/korringa/crystal.py`, `python/korringa/__init__.py`):** Added `DIRTY_NONE`, `DIRTY_POSITIONS`, `DIRTY_TMATRIX`, `DIRTY_PROPAGATOR`, `DIRTY_ALL`, `Cluster.update_positions()`, and `Propagator.update_positions()` (marking `DIRTY_POSITIONS | DIRTY_PROPAGATOR` and automatically rebuilding the underlying C++ `RTRPlan`/`FmmPlan` before the next `apply_g0`/`as_linear_operator`).
- **Zero-Dependency ASE Calculator & Pymatgen Serialization (`python/korringa/ase_calc.py`, `python/korringa/crystal.py`):** Added `KorringaASECalculator` (`implemented_properties = ["intensity", "energy", "forces"]`, `check_state()`, lazy `as_ase_calculator()`), plus `Cluster`/`Structure` `.as_dict()`/`.from_dict()` (`@module`/`@class`) and lazy `.to_pymatgen()`/`.from_pymatgen()` while keeping `import korringa` strictly `numpy`-only.
- **Python `Taris v2` GPU `device_ptrs` Handoff (`python/korringa/io_legacy.py`, `python/korringa/__init__.py`):** Added `from_taris(..., keep_device_ptrs=True)`, `extract_taris_device_view()`, and `simulate(...)` zero-copy GPU `korringa_context_run_device_scan` routing with strict `device_id` mismatch (`status=92`) enforcement.

### Changed
- **`thermal_mc.py` DAG Cycle Break (`python/korringa/thermal_mc.py`, `scripts/check_cleanroom.py`):** Eliminated runtime back-edges from `thermal_mc.py` to `korringa/__init__.py` (enforced via `thermal_mc_dag` in `scripts/check_cleanroom.py`).
- **Version Single Source of Truth (`0.2.2`):** Synchronized `0.2.2` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `include/korringa/types.hpp`, `python/korringa/__init__.py`, `python/korringa/config.py` (`"korringa.config/v0.2.2"`, backward-compatible with `v0.1.4`–`v0.2.1`), `tests/cpp/test_oracles.cpp`, `tests/c/test_c_abi.c`, and `CHANGELOG.md`.

## [0.2.1] - 2026-12-19

### Added
- **Stable C17/C23 Public ABI (`include/korringa/korringa.h`, `include/korringa/export.h`, `libkorringa.so`):** Added opaque-handle C ABI (`korringa_abi_version() == 1`, `korringa_version_string()`, `korringa_context_create`, `korringa_context_destroy`, `korringa_context_update_positions`, `korringa_context_validate_device_tmat`, `korringa_context_run_polar_scan`, `korringa_scan_result_free`) built with `-fvisibility=hidden` and `copy_struct_from_user` `struct_size` validation (`KORRINGA_STATUS_BAD_STRUCT_SIZE == 3`).
- **`Taris` Zero-Copy GPU `device_ptrs` Bridge:** Added device-pointer T-matrix validation and zero-copy GPU handoff returning `KORRINGA_STATUS_DEVICE_MISMATCH = 92` on `device_id` mismatch, plus parity helpers (`_korringa.abi_version()`, `_korringa.DEVICE_MISMATCH_STATUS = 92`).
- **Cleanroom & Library Audit Gate (`scripts/check_cleanroom.py --audit-libs`):** Added automated cleanroom source/header/symbol-visibility audit script and `tests/test_v021_c_abi_cleanroom.py`.

### Changed
- **C++ Header DAG Cycle Break (`src/core/propagator.cpp:38`):** Removed the circular `#include "korringa/solvers_ext.hpp"` dependency from `src/core/propagator.cpp`.
- **`pybind_capi.cpp` Sunsetting Notice:** Marked `src/python/pybind_capi.cpp` with a formal legacy/sunsetting notice (scheduled for removal once `nanobind` is universally present in downstream packaging, while preserving runtime fallback compatibility when `nanobind` is absent) and exposed `_BINDING_BACKEND` (`"nanobind"` vs `"pybind_capi_legacy"`) and `_PYBIND_CAPI_DEPRECATED = True` metadata on `_korringa`.
- **Version Single Source of Truth (`0.2.1`):** Synchronized `0.2.1` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `include/korringa/types.hpp`, `python/korringa/__init__.py`, `python/korringa/config.py` (`"korringa.config/v0.2.1"`, backward-compatible with `v0.1.4`–`v0.2.0`), `tests/cpp/test_oracles.cpp`, and `CHANGELOG.md`.

## [0.2.0] - 2026-12-19

### Added
- **Milestone `0.2.0` promotion** consolidating the verified `v0.1.4`–`v0.1.7` release wave:
  - **ABI, Pool & Numerical Hardening (`v0.1.4`):** Generated `korringa/version.h`, `TMatrixSymmetry`/`MemorySpace` ABI enums, `KORRINGA_USE_MEMORY_POOL` bypass, `-fno-fast-math` strictness, `P_smtx` reciprocity & Bessel-envelope balancing, FP32 `DenseLU` $S_b$ equilibration, variable-block `SymLDL`, `KorringaConfig` schema & `korringa.from_taris()`.
  - **DWR Certificates, Subnormal Scaling & Tiled Post (`v0.1.5`):** Integer-lattice `BondShell` deduplication (`lattice_spacing_A`), Dual-Weighted Residual (`dwr_functional_bound`) certificates, subnormal-safe Krylov scaling (`1e-310`–`1e+150`), and adaptive `8 MiB` tiled CPU far-field projection.
  - **`Reflection2D`, `CBS` Rescue, `COCG` & `FRAME_Q` (`v0.1.6`):** Direct-gather `(±1, ±1)` reflection-sector solver, `CBS` Osnabrugge/`g1opt` complex-shift & `PW` rescue, generalized pencil spectral radius + multi-atom-block `COCG`, and pole-free `FRAME_Q` bond rotation.
  - **Documentation, Fixed-`z_surf` Slab Convergence & Tier-A Parity (`v0.1.7`):** MkDocs Material + MathJax documentation site (`mkdocs.yml`, `docs/`), custom SVG hero banner, `.github` templates, `CONTRIBUTING.md`, fixed-`z_surf` optical slab convergence protocol (`SlabConvergenceStep`, `SlabConvergenceResult`, `check_slab_convergence`), and full Tier-A `Cu`/`Ag`/`MgO` parity suite & archive.

### Changed
- **Version Single Source of Truth (`0.2.0`):** Synchronized `0.2.0` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `include/korringa/types.hpp`, `python/korringa/__init__.py`, `python/korringa/config.py` (`"korringa.config/v0.2.0"`, backward-compatible with `v0.1.4`–`v0.1.7`), `README.md`, `tests/cpp/test_oracles.cpp`, and `CHANGELOG.md`.

## [0.1.7] - 2026-12-19

### Added
- **Fixed-`z_surf` optical slab convergence protocol (`korringa.slab`):** Added `SlabConvergenceStep`, `SlabConvergenceResult`, and `check_slab_convergence(...)` (re-exported at top-level `korringa`) supporting `(radius_A, depth_A, l_max)` convergence sweeps with strictly invariant `z_surf_A`, pole-free `pendry_rp` comparison against both the finest reference and consecutive steps, `max_rel_diff`, and `.summary()` / `.to_dict()` reporting.
- **MkDocs Material documentation & community infrastructure (`mkdocs.yml`, `docs/`, `.github/`, `CONTRIBUTING.md`):** Added MkDocs Material site with MathJax, custom SVG hero banner, contributor guide, and GitHub issue/PR templates.
- **Full Tier-A `Cu`/`Ag`/`MgO` parity suite & archive:** Added comprehensive Tier-A physical parity benchmark suite and reference archive across `Cu(111)`, `Ag(111)`, and `MgO(001)`.

### Changed
- **`Taris v0.1.7`/`v0.1.8` parity polish & `KorringaConfig` `v0.1.7` schema:** Updated `KORRINGA_CONFIG_SCHEMA` to `"korringa.config/v0.1.7"` (backward-compatible with `v0.1.4`–`v0.1.6`) and hardened `KorringaConfig.to_json()` for `pathlib.Path` metadata values.
- **Version Single Source of Truth (`0.1.7`):** Synchronized `0.1.7` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `include/korringa/types.hpp`, `python/korringa/__init__.py`, and `CHANGELOG.md`.

## [0.1.6] - 2026-12-19

### Added
- **Direct-gather 2D `(±1, ±1)` reflection-sector solver (`SolverConfig::enable_reflection_symmetry`, `solve_reflection_sectors_cpu`):** Verifies exact $x \to -x$ / $y \to -y$ mirror symmetry on positions, `atom_lmax`, and `t_diag`, gathers only representative `roots` rows of `I - T G^0` / `I - (G^0)^T T` without full $N \times N$ materialization, projects in `16 MiB` strips onto the 4 parity sectors `((1,1), (1,-1), (-1,1), (-1,-1))`, solves with LAPACK LU (+ FP64 IR), and verifies the unreduced residual (falling back cleanly with `fallback_reason = "no_2d_reflection_symmetry"` if asymmetric).
- **`CBS` Osnabrugge / `g1opt` complex-shift rescue (`SolverConfig::cbs_use_osnabrugge_shift`):** Triggers an `m = 10` Arnoldi Ritz-hull $\omega_{\mathrm{opt}} \in \mathbb{C}$ / restarted GMRES(8) rescue on the `PW` preconditioned residual operator when standard 1-step `CBS` stalls (e.g., 35 eV strong scattering), while preserving the `Auto` solver ban on `CBS` when `est_rho > 0.85`.
- **Symmetric pencil spectral radius & multi-atom-block `COCG` (`estimate_pencil_spectral_radius`, `SolverConfig::cocg_block_atoms`):** Computes the complex-symmetric generalized pencil $(G_t(\omega), M)$ spectral radius, adds subnormal-safe per-column `col_scale` normalization to `solve_renorm_omega_cpu`, and adds multi-atom spatial block symmetric inverse-square-root preconditioning ($F_k^{-1}$ via phase-rotated Denman-Beavers) when `cocg_block_atoms > 1`.
- **`FRAME_Q` pole-free bond-rotation helpers (`frame_q_matrix`, `compute_frame_q_bond_angles`, `apply_g0_via_frame_q_cpu`):** Adds generic-frame $Q = R_z(0.4123) R_x(0.7311) R_z(1.1291)$ bond angles and exact $W(Q)^H G^0(Q R) W(Q)$ verification matching `apply_g0_cpu_f64` to `< 1e-13` even at $\theta = 0, \pi$, alongside `A^{-m} = A^m` read-halving.

### Changed
- **Version Single Source of Truth (`0.1.6`):** Synchronized `0.1.6` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `include/korringa/types.hpp`, and `CHANGELOG.md`.

## [0.1.5] - 2026-12-19

### Added
- **Integer-lattice offset deduplication (`PropagatorConfig::lattice_spacing_A`):** Added opt-in integer lattice quantization (`llround(pos / lattice_spacing_A)` within `shell_gemm_tol_A`, with graceful off-grid fallback) in `build_rtr_plan()` and `build_bond_shells()` so floating-point subtraction noise never splits equivalent crystal `BondShell`s.
- **DWR Dual-Weighted Residual `ErrorCertificate` (`SolverConfig::compute_dwr_bound`, `ErrorCertificate::dwr_functional_bound`):** Added opt-in FP64 adjoint dual solve $A^H z = d$ (`apply_g0_*(..., transpose=!is_reciprocity, conjugate=true)` with `conj(t_diag)`) in `solve_ms_forward()`, `solve_ms_reciprocity()`, and `run_ped_scan()`, populating `dwr_functional_bound` and `total_estimated_bound`.

### Changed
- **Version Single Source of Truth (`0.1.5`):** Synchronized `0.1.5` across `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `include/korringa/types.hpp`, and `CHANGELOG.md`.
- **Subnormal-safe Krylov scaling (`src/core/solver.cpp`):** Added componentwise per-column scaling (`max(|re|, |im|)`) with separate real/imag division and post-solve restoration in `solve_fgmres_batch_typed` so subnormal (`~1e-310`), `1e-200`, and `1e+150` RHS inputs solve accurately without underflow or overflow.
- **Adaptive tiled CPU far-field projection (`src/core/post.cpp`):** Implemented an adaptive `8 MiB` angle-tile buffer in `eval_post_forward()` and reordered the angular spherical-harmonic contraction by `q_rhs` vs `max_n_ch` for cache-local evaluation.

## [0.1.4] - 2026-12-19

### Added
- **Generated version header & ABI enums (`include/korringa/version.h.in`, `include/korringa/types.hpp`):** Added CMake-configured `korringa/version.h` (`KORRINGA_VERSION_*`, `KORRINGA_ABI_SOVERSION=0`, `KORRINGA_DEVICE_PLUGIN_ABI_VERSION=1U`) with optional `__has_include` fallback for `Makefile` builds, plus `TMatrixSymmetry` (`tmatrix_symmetry_t`) and `MemorySpace` (`memory_t`) enums.
- **Formatting, static analysis & benchmark threshold gate (`.clang-format`, `.clang-tidy`, `benchmarks/thresholds.py`):** Added repository formatting/lint configs and automated `global_finite` / Track 1–5 benchmark regression threshold verification.
- **Python `KorringaConfig` & `korringa.from_taris()`:** Added pure-`numpy`/stdlib `KorringaConfig` schema with validation, JSON serialization, and spectroscopy presets (`for_ped`, `for_xpd`, `for_phd`, `for_leed`, `for_arpefs`, `for_haxpes`), top-level `korringa.from_taris()`, CLI `version` / `info --json`, and `SimulationResult.to_npz()` `"korringa.result/v1"` schema metadata.
- **Sprint 2 C++ numerical & oracle tests (`tests/cpp/test_oracles.cpp`):** Added version SSoT, `P_smtx = (-1)^{l+m}` reciprocity, Bessel-envelope conditioning, `S_b = Lambda S Lambda` FP32 `DenseLU` equilibration, variable-block `SymLDL` pivot alignment, `L >= 29` Risbo/Gaunt overflow guard, and `NaN` fail-fast oracles.

### Changed
- **Build SSoT & floating-point hygiene (`CMakeLists.txt`):** Bumped version to `0.1.4`, added `KORRINGA_USE_MEMORY_POOL` option/define (`ON` by default, bypassable for sanitizer runs), and enforced `-fno-fast-math -fno-finite-math-only -fno-associative-math` alongside `-Wall -Wextra -Wpedantic` (`-Xcompiler` on `korringa_cuda`).
- **Core numerics & CUDA pool hardening:** Added `P_smtx` / `norm_mode != 2` validation, opt-in Bessel-envelope balancing (`compute_bessel_balance_weights`), `S_b = Lambda S Lambda` FP32 `DenseLU` IR equilibration, `SymLDL` runtime panel-boundary assertions and `TMatrixSymmetry` enforcement, `I_FREE` / `CSKZ2J` smooth surface-DW support, `trim_workspace_pool()` / `active_device_id()`, and unified `pool.get_stream()` alignment.

## [0.1.3] - 2026-12-19

### Added
- **CMake presets & portable CI:** Added `CMakePresets.json` (`cpu-release`, `cpu-asan-ubsan`, `cuda-release`), `.github/workflows/ci.yml` (CPU-only `ENABLE_CUDA=OFF` builds, `ldd` zero-CUDA linkage check, `ASan/UBSan` CTest, and `pytest`), `README.md`, and MIT `LICENSE`.
- **Standalone C++ oracle test suite (`tests/cpp/test_oracles.cpp`):** Zero-Python, zero-CUDA CTest target verifying CODATA 2018 constant identities, `StageTimings` telemetry defaults, dimer single/double-scattering symmetry and Forward/Reciprocity duality, and analytic Cohen-Fano homonuclear dimer interference (`< 1e-10`).
- **Telemetry & `SimulationResult` façade properties:** Added `StageTimings` fields (`requested_method`, `device_used`, `precision_used`, `fallback_reason`) and exposed read-only `SimulationResult` properties (`.preconditioner_ms`, `.propagator_build_ms`, `.fmm_build_ms`, `.post_ms`, `.final_rel_residual`, `.estimated_spectral_radius`, `.simd_isa_used`, `.requested_method`, `.device_used`, `.precision_used`, `.fallback_reason`) supporting both dict and object timing records.
- **Uniform pole-free Pendry metrics (`korringa.metrics`):** Added `pendry_rp`, `pendry_rp_2d`, and `r_chi` using the pole-free rational $Y$-function while preserving all 13 legacy metric symbols.
- **Adjoint `dft_grid` plumbing:** Wired optional trailing `dft_grid=None` through `python/korringa/__init__.py`, both Python bindings, and `adjoint.hpp`/`adjoint.cpp`, with explicit errors on unimplemented adjoint flags (`farfield_dw*`, `cone_sigma_deg`, `use_c2_taper`, `enable_cdw_edges`).

### Changed
- **Version Single Source of Truth (`0.1.3`):** Centralized authoritative version in `CMakeLists.txt` (`project(korringa VERSION 0.1.3 ...)`), propagated via `-DKORRINGA_VERSION`, parsed dynamically by the portable `Makefile` (`CXX ?= g++`, `python3-config`, dynamic `numpy.get_include()`, `ENABLE_CUDA=0/1`), and synchronized across `pyproject.toml` (`requires-python = ">=3.11"`), `CITATION.cff`, `include/korringa/types.hpp`, and `python/korringa/__init__.py` (`importlib.metadata` fallback, `"Python >=3.11"` docstring).
- **CODATA 2018 physical constants:** Unified `BOHR_A = 0.529177210903`, `RYDBERG_EV = 13.605693122994`, `HARTREE_EV = 27.211386245988`, `HBAR2_2ME = RYDBERG_EV * BOHR_A * BOHR_A`, and `ALPHA_FS = 7.2973525693e-3`.
- **`Taris v0.1.7+` ingestion hardening:** Preserved relativistic `k_tilde_angstrom` and per-energy `v0_snell_ev` (with `v_mt0_eV = 0.0`), rejected ambiguous bare `"kkr"` T-matrix convention, guarded `has_radial` and spin-orbit `l = 0` fallback, and enabled `Cluster.from_taris` / `to_taris_dict` round-trips.
- **Solver & VRAM safety fixes:** Deterministic `SolverMethod::Auto` router and fallback ladder, live `B_vram` admission pre-checks (`R_res = 256 MiB`), honest `DenseLU_FP16` CPU telemetry, `total_ms += preconditioner_ms`, `EdgeDP_DAG` mode count fix, `FGMRES_Sweep` `max_col_iters` fix, and `COCG` warm-start isotropy fix.
- **Build strictness:** Enabled `-Wall -Wextra -Wpedantic` on `korringa_core` and `test_oracles`, added explicit `ENABLE_NANOBIND` CMake option, and documented the `SolverConfig.tol <= 1e-8` requirement for adjoint gradients.
- **Benchmark hygiene:** De-duplicated `benchmarks/metrics.py` and purged legacy `veloxped` references/imports from benchmark scripts.

## [0.1.2] - 2026-12-17

### Added
- **Fixed-crystal polarization frame (`PostConfig.fixed_crystal`):** Added `fixed_crystal: bool = False` across CPU (`post.hpp`), CUDA (`compute_pol_vectors_dev`), C-API/nanobind bindings, and Python (`PostConfig`, `Simulation`, scan helpers) to allow circular, unpolarized, and goniometer linear modes to operate directly in the fixed-crystal / moving-analyzer frame (matching `EDAC`'s `fixed cluster` convention) alongside the default rotating-sample goniometer frame (`rot_to_crystal`).
- **Optional Snell refraction flux Jacobian (`PostConfig.apply_snell_jacobian`):** Added `apply_snell_jacobian: bool = False` across CPU (`eval_post_forward`, `eval_post_reciprocity`), CUDA (`k_gpu_post_forward`), C-API/nanobind bindings, and Python to scale `I` and `I_0` by $J_{\mathrm{Snell}}(\theta_{\mathrm{ext}}) = (\cos\theta_{\mathrm{ext}}/\cos\theta_{\mathrm{int}})\,E_{\mathrm{ext}}/(E_{\mathrm{ext}} + V_{\mathrm{snell}})$ while keeping normalized anisotropy $\chi$ invariant.
- **Native `Taris` interoperability:** Added `Cluster.from_taris`, `Cluster.to_taris`, `Cluster.to_taris_dict`, `load_taris_scattering_inputs`, `taris_cluster_to_korringa`, and `korringa_cluster_to_taris` (supporting both in-memory `TarisResult` objects via duck typing and exported `Taris` directories, including automatic `external_phases=taris_result` handling in `Simulation` and scan helpers).
- **Unified version API:** Synchronized `0.1.2` across CMake, Makefile, `pyproject.toml`, C++ (`korringa::version()`, `KORRINGA_VERSION`), Python (`korringa.__version__`, `korringa.version()`), `CITATION.cff`, and `CHANGELOG.md`.
