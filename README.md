<p align="center">
  <img src="docs/assets/korringa_hero.svg" alt="korringa" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.4.0-0ea5e9.svg" alt="Version 0.4.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C.svg" alt="C++20">
  <img src="https://img.shields.io/badge/CUDA-Optional-76B900.svg" alt="CUDA Optional">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.11%20%7C%20NumPy--only-3776AB.svg" alt="Python >=3.11 | NumPy-only">
</p>

<p align="center">
  <a href="https://medmo13.github.io/korringa/"><strong>Documentation Site</strong></a> &middot;
  <a href="docs/index.md"><strong>Docs Source</strong></a> &middot;
  <a href="docs/quickstart.md"><strong>Quickstart</strong></a> &middot;
  <a href="docs/solvers.md"><strong>Solvers</strong></a> &middot;
  <a href="CONTRIBUTING.md"><strong>Contributing</strong></a> &middot;
  <a href="CITATION.cff"><strong>Citation</strong></a>
</p>

---

# korringa

Cross-platform C++20 / SIMD / optional CUDA multiple-scattering photoelectron diffraction (**PED / XPD / PhD**) engine implementing exact Forward and Helmholtz-Reciprocity formulations, crystal bond-shell BLAS3 propagation, Damped-Helmholtz FMM, Rehr–Albers Edge-DP, exact adjoint position gradients, fixed-`z_surf` slab convergence, and optional lazy `Taris` interoperability.

> **Versioning Policy:** `korringa` promoted from the `0.1.x` stabilization, `0.2.x` ABI/interop, and `0.3.x` adjoint/fitting waves to `0.4.0`. Single source of truth for the version string lives in `CMakeLists.txt` (`project(korringa VERSION 0.4.0 ...)`).

## Key Features

- **Physics & Constants (CODATA 2018):** Unified `BOHR_A`, `RYDBERG_EV`, `HARTREE_EV`, `HBAR2_2ME = RYDBERG_EV * BOHR_A * BOHR_A`, and `ALPHA_FS` across C++ and Python; dimensionless internal T-matrix $t_\ell = \mathrm{i} \mathrm{e}^{\mathrm{i}\delta_\ell} \sin\delta_\ell$; Snell refraction and optional flux Jacobian (`apply_snell_jacobian`); sharp Snell, Jennings–Jones–Jepsen, and planar-averaged `SmoothDFT` barriers; Brouder thermal T-matrix renormalization, Beni–Platzman correlated Debye–Waller edge damping, and frozen-phonon Monte Carlo (`run_mc_frozen_phonon`).
- **Propagators:** Variable-block Pair-RTR (K3/K5 deduplication & pruning), Crystal Bond-Shell batched BLAS3 (`ShellGEMM` with `lattice_spacing_A` integer-lattice offset deduplication), Damped-Helmholtz octree FMM (`FmmOctree`), and Rehr–Albers directed Edge-DP (`EdgeDP`).
- **17 Registered Solvers + `Reflection2D`:** `Auto`, `SingleScattering`, `DenseLU` (FP64/FP32), `DenseLU_FP16`, `FGMRES_P3_Ord2`, `FGMRES_P2_Core`, `CBS` (with Osnabrugge/`g1opt` complex-shift & `PW` `GMRES(32)` rescue, excluded from `Auto`), `EdgeDP`, `SymLDL`, `COCG` (with `cocg_block_atoms`), `BiCGSTAB_Tree`, `FGMRES_Tree`, `FGMRES_PMultigrid`, `OutwardSweep`, `FGMRES_Sweep`, `RenormSeries_Omega`, and `EdgeDP_DAG`, plus opt-in `enable_reflection_symmetry` `(±1, ±1)` `Reflection2D` reduction.
- **Adjoint Gradients & DWR Certificates:** Exact implicit-differentiation atomic-position gradients $\partial \mathcal{L} / \partial \mathbf{R}_a$ via $A^T \lambda = Q$ (with `dft_grid` plumbing) and opt-in `compute_dwr_bound` Dual-Weighted Residual bounds. **Note:** Set `SolverConfig.tol <= 1e-8` for `< 1e-7` finite-difference gradient agreement.
- **Fixed-`z_surf` Slab Convergence:** `check_slab_convergence` sweeps `(radius_A, depth_A, l_max)` while holding `z_surf_A` strictly invariant and evaluating pole-free `pendry_rp` against the finest reference step.
- **Telemetry:** Every solve reports `StageTimings` including `requested_method`, `method_used`, `device_used`, `precision_used`, `fallback_reason`, `preconditioner_ms`, `propagator_build_ms`, `fmm_build_ms`, `post_ms`, `final_rel_residual`, `estimated_spectral_radius`, and `simd_isa_used`.
- **`Taris` Interoperability:** Strictly optional and lazy runtime integration (`korringa.from_taris()`, `Cluster.from_taris`, `Cluster.to_taris_dict`, `load_taris_scattering_inputs`, `taris.korringa_bundle/v1` `.npz`) preserving relativistic `k_tilde_angstrom` and per-energy `v0_snell_ev` (`v_mt0_eV = 0.0`).
- **Metrics & Config:** Pure-NumPy `korringa.metrics` with pole-free Pendry $Y$-function (`pendry_rp`, `pendry_rp_2d`, `r_chi`, `pendry_rp_with_grad`, `poisson_nll_with_grad`) alongside legacy `pendry_r_factor*` / `compare_patterns`, hybrid `korringa.fit` (`fit_structure`, `run_hybrid_fit`), and schema-validated `KorringaConfig` (`korringa.config/v0.4.0`).

## Requirements

- **Python:** `>= 3.11` with `numpy >= 2.0` (runtime dependency strictly stdlib + NumPy; `matplotlib >= 3.8`, `ase >= 3.22`, and `scipy` are optional).
- **C++ Toolchain:** C++20 compiler (`g++` or `clang++`), CMake `>= 3.24`, OpenMP, BLAS, and LAPACK.
- **Optional:** `nanobind >= 2.0` (canonical Python binding; falls back to `src/python/pybind_capi.cpp` when disabled or absent), CUDA Toolkit (`ENABLE_CUDA=ON/OFF/AUTO`).

## Building

### CMake Presets (Recommended)

```bash
# Portable CPU-only Release build + CTest oracles
cmake --preset cpu-release -G Ninja
cmake --build --preset cpu-release -j
ctest --preset cpu-release --output-on-failure

# CPU ASan + UBSan build + CTest oracles
cmake --preset cpu-asan-ubsan -G Ninja
cmake --build --preset cpu-asan-ubsan --target test_oracles -j
ctest --preset cpu-asan-ubsan --output-on-failure

# CUDA Release build
cmake --preset cuda-release -G Ninja
cmake --build --preset cuda-release -j
```

When using multiple Python environments, pass `-DPython_EXECUTABLE="$(which python3)"` at configure time.

### Portable `Makefile` Fallback

```bash
make ENABLE_CUDA=0            # CPU-only (zero CUDA linkage)
make ENABLE_CUDA=1            # CUDA-enabled
make test-oracles             # Build and run standalone C++ oracle executable
```

The `Makefile` reads `VERSION` dynamically from `CMakeLists.txt` and discovers Python/NumPy include paths via `python3-config` and `numpy.get_include()`. Override `CXX`, `PYTHON`, or `CUDA_ARCH` as needed.

### Python Package Install

```bash
pip install .
```

## Quickstart

```python
import numpy as np
import korringa as kp

cluster = kp.cu_111(radius=5.0, emitter_depth_layers=2, l_max=6, core_level="3p")
res = kp.polar_scan(
    cluster,
    ke_eV=150.0,
    theta_deg=np.linspace(0.0, 70.0, 36),
    phi_deg=0.0,
    solver_config=kp.SolverConfig(method="auto"),
)
print(res.method_used, res.device_used, res.precision_used, res.total_ms)

# Adjoint position gradients require tight Krylov tolerance (tol <= 1e-8)
grad = kp.compute_adjoint_gradients(
    cluster,
    energies_eV=150.0,
    theta_deg=[0.0, 30.0],
    phi_deg=[0.0, 0.0],
    solver_config=kp.SolverConfig(method="dense_lu", tol=1e-9),
)
print(grad["grad_R"].shape)

# Fixed-z_surf optical slab convergence sweep
conv = kp.check_slab_convergence("cu_111", radii_A=(4.5, 6.0), depths_A=(4.0, 5.5), l_max_values=(5, 6))
print(conv.summary())
```

## Documentation & Community

- **Documentation Site (MkDocs Material):** [https://medmo13.github.io/korringa/](https://medmo13.github.io/korringa/) (local source in [`docs/`](docs/index.md), configured via [`mkdocs.yml`](mkdocs.yml))
- **Contributing Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Changelog:** [`CHANGELOG.md`](CHANGELOG.md)

## Testing & CI

- **C++ Oracles (`tests/cpp/test_oracles.cpp`):** Zero-Python, zero-CUDA CTest executable verifying CODATA 2018 identities, `StageTimings` telemetry defaults, dimer single/double-scattering symmetry & reciprocity duality, analytic Cohen–Fano homonuclear dimer interference (`< 1e-10`), `Reflection2D`, `FRAME_Q`, `CBS`, `COCG`, `SymLDL`, and `DWR`.
- **Python Suite:**
  ```bash
  PYTHONPATH=python pytest -v \
    tests/test_metrics.py \
    tests/test_korringa.py \
    tests/test_all_solvers.py \
    tests/test_taris_korringa_e2e.py \
    tests/test_v014_hardening.py \
    tests/test_v015_gpu_dwr.py \
    tests/test_v016_symmetry_cbs.py
  ```
- **GitHub Actions (`.github/workflows/ci.yml` & `.github/workflows/docs.yml`):** Portable `ENABLE_CUDA=OFF` builds across Python 3.11–3.13, `ldd` check asserting zero `libcudart|libcublas|libcusolver` linkage, `cpu-asan-ubsan` CTest run, `pytest`, and `mkdocs build --strict`.

## Citation

If you use `korringa` in scientific work, please cite the metadata in [CITATION.cff](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
