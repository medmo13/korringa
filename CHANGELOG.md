# Changelog

All notable changes to `korringa` are documented here following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and Semantic Versioning.

## [0.5.0] - 2026-12-21

### Changed
- **Unified `korringa` + bundled `Taris v0.2.0` (`GPL-3.0-or-later`):** Bundled `Taris v0.2.0` cleanly under `extern/taris/` and wired into a single CMake build (`KORRINGA_BUNDLE_TARIS=ON`), producing `libkorringa.so` + `libtaris.so` together.
- **License updated to `GPL-3.0-or-later`** to match bundled `Taris v0.2.0`.

### Added
- **Symmetry-native `Block_PCOCR` (17) & `Block_PCOCR_StarTree` (18):** Preserves all 19 solvers (`SolverMethod` 0–18); adds `(+m, -m)` mirror-paired short-recurrence `O(1)`-memory PCOCR, `StarRoot(Shell-1)` complex-symmetric `LDL^T` spanning-tree preconditioner, Ramsauer–Townsend `|t_l| < cutoff` decoupling, active-channel pruning, and energy-scan Ritz-subspace recycling.
- **Undirected `±R` half-storage & `|cos θ|` Wigner-`d` parity deduplication:** Exact Theorem 11 `P_tilde G(+R)^T P_tilde` reuse (`~50%` RAM/VRAM savings on CPU FP64/FP32 and GPU grouped table) plus `B_vram` auto-switch (`shell_gemm_max_mb`).
- **Surface Point-Group Detector (`C_6v..C_1`):** `detect_surface_point_group` with exact orbit decomposition.
- **Bundled `Taris` Physics Reductions:** `O(N)` 3D cell-list Mattheiss for `nat > 512`, Wiscombe (1980) Mie `l_eff(E)` truncation, and dipole/quadrupole wavefunction pruning (`l_base <= 5`).
- **Lean 4 Formal Proof Certificate (`proofs/`, 0 `sorry`, 0 custom axioms):** 13+ theorems including `block_pcocr_pair2_det_nonzero`, `star_root_ldlt_preserves_symmetry`, and `star_root_schur_preserves_symmetry`.
- **`korringa`-Native Workflow & 5-Card Physics Ledger:** `Sample`, `Probe`, `Engine`, `Capture`, adaptive Chebyshev-Lobatto energy interpolation, optical-theorem audit, and `KorringaReport`.
- **Auto-extracted docs & CI:** `Doxyfile`, `mkdocs.yml`, `docs/`, `docs/wiki/`, `CITATION.cff`, and `.github/workflows/ci.yml`.
- **Layer-6 Self-Audit Oracles:** Live `1e-15` reciprocity probe, `±R` `ShellGEMM` vs `PairRTR` across all 4 `(transpose, conjugate)` modes, `Block_PCOCR` / `Block_PCOCR_StarTree` low-KE parity, Ramsauer–Townsend `t_1=0`, and point-group checks.

## [0.4.0] - 2026-12-20
- Stabilized CPU/CUDA/ASan+UBSan, added modern ecosystem (`io/nomad.py`, `io/hdf5.py`, `descriptors.py`, `dlpack.py`, `ml/{torch,jax}.py`, `batch.py`, `surface.py`, `viz.py`, `tui/`), and fault-catching suites.
