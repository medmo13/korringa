# korringa Wiki (v0.5.0)

Welcome to the **`korringa v0.5.0`** Wiki mirror — a modern C++20 / SIMD / optional CUDA multiple-scattering photoelectron diffraction (**PED / XPD / PhD / EXAFS**) propagator engine bundled with **`Taris v0.2.0`** under **`GPL-3.0-or-later`**.

## Architecture Overview

`korringa` separates single-site scattering from multiple-scattering propagation using a four-stage pipeline:

1. **Atomic & Muffin-Tin Input:** Built-in or bundled `Taris v0.2.0` (`extern/taris/`) single-site $t_\ell(E)$, radial dipole matrix elements, and relativistic $\tilde{k}$, plus adapters for `EDAC`, `MsSpec/Phagen`, and `FEFF6L`.
2. **Energy-Independent 3-Tier Geometry Graph:** Deduplicated unique distances $\{r_u\}$, $|\cos\theta_v|$ Wigner-$d$ tables, and canonical undirected bond vectors $\{\pm\mathbf{R}_g\}$ with hybrid `ShellGEMM` / `PairRTR` dispatch and damped-Helmholtz `FmmOctree`.
3. **Multi-Solver Core (20 `SolverMethod` Enums: `Auto` + 19 Solvers):**
   - Direct: `SingleScattering`, `DenseLU` (CPU/GPU FP64/FP32), `DenseLU_FP16` (CUDA TensorCore), `SymLDL` (CPU/GPU FP32/`__half2` FP16)
   - Krylov & Tree: `FGMRES_P3_Ord2` (CPU/GPU FP64/FP32/`MixedFP32_FP64`), `FGMRES_P2_Core`, `BiCGSTAB_Tree`, `FGMRES_Tree`, `FGMRES_PMultigrid`, `OutwardSweep`, `FGMRES_Sweep`, `Tree_Cheb4_RRE`
   - Reciprocity-Native Symmetric: `COCG`, `Block_PCOCR` (`pair2/4`, CPU & CUDA GPU), `Block_PCOCR_StarTree` (LAPACK `zsytrf_`/`zsytrs_` + BLAS3 `zgemm_`)
   - Series & Path: `CBS` (Osnabrugge 2016), `RenormSeries_Omega` (MPE/RRE), `EdgeDP`, `EdgeDP_DAG`
4. **Observables, Ecosystem & Workflow:** `Sample` / `Probe` / `Engine` / `Capture` (`run_workflow`), 5-card `KorringaReport`, `detect_surface_point_group()`, VRAM-admitted `korringa.batch`, `korringa.descriptors`, `korringa.io.{hdf5,nomad}`, pure-NumPy `korringa.viz`, and optional Textual `korringa.tui`.

## Navigation

- [Documentation Home & Quickstart](../index.md)
- [Physics, Reciprocity & Thermal Models](../physics.md)
- [Solver Reference](../solvers.md)
- [GPU / CUDA Notes](../gpu.md)
- [Taris Interoperability](../taris.md)
- [API Reference](../api.md)
- [Verification, Testing & Contract Gate](../verification.md)
- [Changelog](https://github.com/medmo13/korringa/blob/main/CHANGELOG.md)

## Verification Gates

```bash
python3 scripts/check_cleanroom.py --audit-libs
python3 scripts/check_contract.py
python3 scripts/check_contract.py --check-host-idle
python3 scripts/run_gate.py --quick
```

Formal algebraic proofs live in `proofs/KorringaProofs/SymmetricReciprocity.lean` (Lean 4.37.0, 0 `sorry`).
