<p align="center">
  <img src="docs/assets/korringa_hero.svg" alt="korringa" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.5.0-0ea5e9.svg" alt="Version 0.5.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg" alt="License: GPL-3.0-or-later"></a>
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

> **Versioning Policy:** `korringa` follows incremental semantic versioning with bundled `Taris v0.2.0` (`KORRINGA_BUNDLE_TARIS=ON`). Single source of truth for the version string lives in `CMakeLists.txt` (`project(korringa VERSION 0.5.0 ...)`).

## Key Features

- **Physics & Constants (CODATA 2018):** Unified `BOHR_A`, `RYDBERG_EV`, `HARTREE_EV`, `HBAR2_2ME = RYDBERG_EV * BOHR_A * BOHR_A`, and `ALPHA_FS` across C++ and Python; dimensionless internal T-matrix $t_\ell = \mathrm{i} \mathrm{e}^{\mathrm{i}\delta_\ell} \sin\delta_\ell$; Snell refraction and optional flux Jacobian (`apply_snell_jacobian`); sharp Snell, Jennings–Jones–Jepsen, and planar-averaged `SmoothDFT` barriers; Brouder thermal T-matrix renormalization, Beni–Platzman correlated Debye–Waller edge damping, and frozen-phonon Monte Carlo (`run_mc_frozen_phonon`).
- **Propagators:** Variable-block Pair-RTR (K3/K5 deduplication & pruning), Crystal Bond-Shell batched BLAS3 (`ShellGEMM` with undirected `±R` half-storage & `lattice_spacing_A` integer-lattice offset deduplication), Damped-Helmholtz octree FMM (`FmmOctree`), and Rehr–Albers directed Edge-DP (`EdgeDP`).
- **20 `SolverMethod` Entries (`Auto` + 19 Solvers) & `Reflection2D`:** `Auto`, `SingleScattering`, `DenseLU` (FP64/FP32), `DenseLU_FP16`, `FGMRES_P3_Ord2`, `FGMRES_P2_Core`, `CBS` (with Osnabrugge/`g1opt` complex-shift & `PW` `GMRES(32)` rescue, excluded from `Auto`), `EdgeDP`, `SymLDL`, `COCG` (with `cocg_block_atoms`), `BiCGSTAB_Tree`, `FGMRES_Tree`, `FGMRES_PMultigrid`, `OutwardSweep`, `FGMRES_Sweep`, `RenormSeries_Omega`, `EdgeDP_DAG`, `Block_PCOCR` (`pair2/4`, CPU & CUDA GPU), `Block_PCOCR_StarTree` (LAPACK `zsytrf_`/`zsytrs_` + BLAS3 `zgemm_`), and `Tree_Cheb4_RRE` (Prim MST + 4-node Chebyshev damping + RRE(12)), plus opt-in `enable_reflection_symmetry` `(±1, ±1)` `Reflection2D` reduction and `detect_surface_point_group()`.
- **Workflow & 5-Card Physics Ledger:** Physics-native `Sample` / `Probe` / `Engine` / `Capture` executor (`run_workflow`) emitting structured `KorringaReport` ledgers with optional RAM-to-disk capture of T-matrices, phase shifts, radial integrals, descriptors, HDF5, and NOMAD archives.
- **Fixed-`z_surf` Slab Convergence:** `check_slab_convergence` sweeps `(radius_A, depth_A, l_max)` while holding `z_surf_A` strictly invariant and evaluating pole-free `pendry_rp` against the finest reference step.
- **Telemetry:** Every solve reports `StageTimings` including `requested_method`, `method_used`, `device_used`, `precision_used`, `fallback_reason`, `preconditioner_ms`, `propagator_build_ms`, `fmm_build_ms`, `post_ms`, `final_rel_residual`, `estimated_spectral_radius`, and `simd_isa_used`.
- **Bundled `Taris v0.2.0` Interoperability:** Integrated single-site relativistic potential/T-matrix engine (`extern/taris/`) plus runtime helpers (`korringa.from_taris()`, `Cluster.from_taris`, `Cluster.to_taris_dict`, `load_taris_scattering_inputs`, `taris.korringa_bundle/v1` `.npz`) preserving relativistic `k_tilde_angstrom` and per-energy `v0_snell_ev` (`v_mt0_eV = 0.0`).
- **Metrics, Fitting, BOSS, MLIP, Ecosystem & Config:** Pure-NumPy `korringa.metrics` with pole-free Pendry $Y$-function (`pendry_rp`, `pendry_rp_2d`, `r_chi`), hybrid `korringa.fit` (`fit_structure`, `run_hybrid_fit`, and optional `aalto-boss` Bayesian Optimization Structure Search via `run_boss_fit` / `FitConfig(use_boss=True)` with `verify_cluster()` pre-screening), optional `korringa.mlip` (`MACE-MP-0+D3` joint `BOSS + MLIP` structure recovery and Pareto-front analysis), unified `kg.Job` Python/YAML/CLI DSL (`korringa.dsl`), 3-panel Matplotlib Studio cluster previews (`korringa.viz_studio`), VRAM-admitted `korringa.batch`, `korringa.descriptors`, `korringa.io.{hdf5,nomad}`, `korringa.viz`, unified Textual **Korringa Studio** TUI (`korringa tui`, hosting live Taris `δ_ℓ(E)`, `Re V_MT(r)`, BO empty-sphere traces, and MPSE/GW `Σ(E)` optical poles; `taris.tui` delegates directly), built-in health check (`korringa doctor`), and schema-validated `KorringaConfig` (`korringa.config/v0.5.0`).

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

# Use the physics-native workflow & 5-card KorringaReport ledger
sample = kp.Sample(structure=cluster, emitter_indices=[0], temperature_k=0.0)
probe = kp.Probe(spectroscopy="PED", energies_ev=[150.0], core_level="3p", theta_deg=np.linspace(0.0, 60.0, 13))
engine = kp.Engine(method="Block_PCOCR_StarTree", device="cpu", potential_backend="builtin")
wf_res, ledger = kp.run_workflow(sample, probe, engine, kp.Capture(report_json="ledger.json"))
print(ledger.format_cards())

# Fixed-z_surf optical slab convergence sweep
conv = kp.check_slab_convergence("cu_111", radii_A=(4.5, 6.0), depths_A=(4.0, 5.5), l_max_values=(5, 6))
print(conv.summary())
```

## Experimental XPD Validation & GPU Speedups

Across four real-experiment XPD benchmarks (zero simulation-only entries), `korringa` GPU `FmmOctree` matches freshly compiled local `EDAC` (`r = +0.969` to `+0.980`) at **`51.7×–200.2×`** wall-time speedup and up to **`472.5×`** memory compression relative to dense FP64 matrix inversion:

<p align="center">
  <img src="docs/assets/experimental_xpd_summary.png" alt="Unified Experimental XPD Benchmark Summary" width="100%">
</p>

| Experimental System | Cluster (`N`, `l_max`) | Agreement vs. Exp | Peer Parity / Speedup | Memory vs. Dense MI |
|---|---|---|---|---|
| **h-BN/Rh(111)** 3.2 nm moiré (de Lima 2020) | `1,000` at., `l=9` | `1−R_SI = 0.790` (wire), `0.768` (pore) | `z_pore = 2.212 Å`, `z_wire = 2.927 Å` | `1.86` vs `149.0 GiB` (**`80.0×`**) |
| **Fe₃O₄(001)** `S-2` as-grown (Taskin 2023) | `406` at., `l=12` | **`r = +0.723`** *(Pub `+0.706`)* | `fEDAC` `+0.980` · **`51.7×`** (`93.0→1.80 s`) | `FmmOctree` GPU |
| **Fe₃O₄(001)** `S-4/S-6` PA (Taskin 2023) | `530` at., `l=12` | **`r = +0.721`** *(Pub `+0.701`)* | `fEDAC` `+0.976` · **`115.4×`** (`163.9→1.42 s`) | `FmmOctree` GPU |
| **β-SnSe/Au(111)** `Sn 3d` (Frezza 2023) | `167` at., `l=14` | **`r = +0.711`** *(Pub `+0.709`)* | `fEDAC` `+0.969` · **`200.2×`** (`88.1→0.44 s`) | `FmmOctree` GPU |
| **BLG/SiC(0001)** `C 1s` (Razado-Colambo 2018) | `403→1,514` at. | **`r = +0.932`** *(5-polar)* | `θ=37.5°` `r = +0.917` (`2.0–11.1 s`) | `1.06` vs `500.1 GiB` (**`472.5×`**) |

Reproducible outputs live in `benchmarks/grounded/final_v050/modern_3papers_unified_summary.json` (generated by `benchmarks/grounded/build_modern_3papers_summary.py`).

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

Released under the [GNU General Public License v3.0 or later (GPL-3.0-or-later)](LICENSE).
