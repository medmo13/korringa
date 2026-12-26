# Korringa v0.5.0 Verification, Physics & Scaling Benchmark Summary

All reproducible JSON, CSV, and NPZ benchmark outputs for **Korringa v0.5.0** (with bundled **Taris v0.2.0**) reside in [`benchmarks/grounded/final_v050/`](grounded/final_v050/).

## 1. Workstation Testbed
- **CPU**: 13th Gen Intel Core i7-13700H (14 cores / 20 threads; scaling sweeps pinned to `OMP_NUM_THREADS=8`, `OPENBLAS_NUM_THREADS=1`)
- **GPU**: NVIDIA RTX A500 Laptop GPU (`4,096 MiB` VRAM, Compute Capability 8.6)
- **Peer Reference Codes**: `EDAC` (exact matrix inversion & recursion order 6), `MsSpec-1.0` (`PHAGEN` + `SPEC` matrix inversion), and `FEFF6L` (`NLEG=2` SS & `NLEG=8` full MS)

## 2. Primary Solver Scaling (`solver_scaling.json` / `solver_scaling.csv`)
- **Configuration**: `Cu(001)` $2p$ at $E_k = 150\text{ eV}$, $\ell_{\max} = 6$ ($49$ spherical-harmonic channels/site), $18$ polar angles, $3$ timed repeats (median + IQR), `62` converged rows across $N_{\mathrm{at}} \in \{18, 40, 75, 135, 225, 369, 600, 1000\}$ ($n = 882 \dots 49{,}000$).
- **Key Milestones**:
  - $N_{\mathrm{at}} = 225$ ($n = 11{,}025$): `CPU DenseLU` `49.31 s` vs. `CPU SymLDL` `8.32 s` ($R_P = 1.19 \times 10^{-29}$), `CPU Block-PCOCR StarTree` `8.28 s` ($R_P = 4.38 \times 10^{-17}$), `CPU FGMRES-P3` `0.82 s` ($R_P = 2.92 \times 10^{-17}$), and `CUDA FGMRES-P3 (FP32)` `81.9 ms` ($R_P = 4.07 \times 10^{-11}$).
  - $N_{\mathrm{at}} = 369$ ($n = 18{,}081$): Exact FP64 `CPU SymLDL` reference (`35.38 s`) certifies `CPU FGMRES-P3` (`2.87 s`, $R_P = 3.33 \times 10^{-17}$) and `CUDA FGMRES-P3 (FP32)` (`224.5 ms`, $R_P = 3.81 \times 10^{-11}$).
  - $N_{\mathrm{at}} = 1{,}000$ ($n = 49{,}000$): `CUDA FGMRES-P3 (FP32)` **`1.82 s`** (IQR `26.8 ms`, $R_P = 5.18 \times 10^{-10}$ vs. `CPU FGMRES-P3` FP64 `22.44 s`; `CUDA FGMRES-P3 (FP64)` `38.65 s`).
  - **24-Job High-Throughput GPU Batch (`ht_batch`)**: `24/24` jobs succeeded in `151.8 ms` (`158.1 jobs/s`, `0` OOM).

## 3. All-Solver Matrix, Low-KE (`35 eV`) Stress & `FmmOctree` (`solver_stress_35eV_and_fmm.json`)
- **Coverage**: `158` rows exercising all `19` non-`Auto` `SolverMethod` implementations (`PairRTR`, `ShellGEMM`, `EdgeDP`, `FmmOctree`) and low-kinetic-energy strong multiple scattering ($E_k = 35\text{ eV}$, $\rho(\mathbf{T}\mathbf{G}_0) > 1$).
- **Low-KE (`35 eV`, $N_{\mathrm{at}} = 40$)**: `CPU FGMRES-P3` ($R_P = 2.63 \times 10^{-17}$), `CPU Block-PCOCR StarTree` ($R_P = 1.61 \times 10^{-17}$), `CUDA Block-PCOCR (mixed FP32/FP64)` (`129.7 ms`, `20` iterations, $R_P = 5.25 \times 10^{-17}$), and `CUDA FGMRES-P3 (mixed)` ($R_P = 1.44 \times 10^{-15}$) all match exact `CPU DenseLU` to machine precision.
- **`FmmOctree` Scaling (`fmm_eps = 1e-4`)**: Verified up to $N_{\mathrm{at}} = 2{,}500$ ($n = 122{,}500$) on CPU (`483.4 s`) and $N_{\mathrm{at}} = 1{,}000$ on the `4 GiB` laptop GPU (`24.1 s`, $R_P = 2.56 \times 10^{-14}$); larger `CUDA FmmOctree` runs ($N_{\mathrm{at}} \ge 2{,}500$) exceed the `4 GiB` laptop VRAM budget (`status: "oom_4gb_vram"`).

## 4. Cross-Code Propagator Parity & Thermal Audit
- **10-Case Layer-1 / Layer-2 Suite (`scorecard.json`)**: Matched-input Layer-1 propagator parity against `EDAC` yields $R_P \in [1.02 \times 10^{-12}, 3.75 \times 10^{-10}]$ across all 10 cases (`C01`–`C10`); standalone `Korringa + Taris` vs. `EDAC` achieves $r \in [0.806, 0.999]$.
- **KKR Optical-Theorem EXAFS Parity (`feff_exafs_parity.json`)**: Against `FEFF6L` `chi.dat`, `Korringa` achieves $r(k^2\chi) = 0.9994$ (`amp = 1.007`, `Cu` dimer SS), $0.9971$ (`amp = 1.012`, 13-atom `Cu` SS), and $0.9855$ (`amp = 1.002`, 13-atom `Cu` full MS).
- **300 K Thermal Damping Audit (`thermal_audit.json`)**: On `Cu(001)` $2p$ ($N_{\mathrm{at}} = 18$, $E_k = 150\text{ eV}$, $T = 300\text{ K}$), correlated Debye edge damping agrees with isotropic Brouder--Pendry $t$-matrix renormalization to $R_P = 0.007135$ ($r = 0.998452$), and 8-configuration frozen-phonon Monte Carlo (`run_mc_frozen_phonon`) yields $R_P = 0.077864$ ($r = 0.980563$).
- **Grounded Experimental & Inverse Refinement Archives**: `experimental_grounded.json` (`16` experimental datasets: `8` solids/2D + `6` gas-phase MFPADs + `ag001_stereo` + `hbn_rh111_delima2020`), `boss_structure_determination.json`, `boss_polar_and_stereo.json`, `boss_extended_suite.json`, `boss_mlip_8systems_master.json`, and `modern_3papers_unified_summary.json`.
