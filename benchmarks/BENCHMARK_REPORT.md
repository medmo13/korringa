> **Fresh `v0.5.0` Grounded Results (Dec 22, 2026):** See [`benchmarks/grounded/final_v050/solver_scaling.json`](grounded/final_v050/solver_scaling.json) (`159` rows covering all `19` non-Auto solvers, `ShellGEMM`, CPU/CUDA `FmmOctree` up to `N=10,000`, low-KE `35 eV`), [`fig_solver_scaling.png`](grounded/final_v050/fig_solver_scaling.png), and [`thermal_audit.json`](grounded/final_v050/thermal_audit.json). The legacy Dec 5 report below is retained for historical reference only.

# korringa Comprehensive Verification, Physics & Scaling Benchmark Report

## 1. Testbed & Baselines
- **CPU**: 13th Gen Intel Core i7-13700H (14 cores / 20 threads, AVX2+FMA runtime dispatch)
- **GPU**: NVIDIA RTX A500 Laptop GPU (4,096 MiB VRAM, CC 8.6)
- **Comparison Baselines**: `veloxped` v1 (post-opt), `MsSpec` (MI/SE + PHAGEN), `EDAC` (Exact/Rec), `MSCD v1.37`

## 2. Tier-1 Cross-Code Parity (Compact Clusters, Polar / Stereo / Energy)

| Target | Scan | Reference | Pendry $R_P$ | NRMSE | Pearson $r$ |
|---|---|---|---:|---:|---:|
| `Cu111_3p` | polar | `korringa_cpu_vs_gpu` | 7.10e-14 | 1.38e-07 | 1.000000 |
| `Cu111_3p` | polar | `veloxped_t1_p3` | 2.22e-14 | 4.23e-08 | 1.000000 |
| `Cu111_3p` | polar | `edac_exact_t1` | 3.19e-05 | 1.41e-03 | 0.999993 |
| `Cu111_3p` | polar | `edac_rec_t1` | 3.19e-05 | 1.41e-03 | 0.999993 |
| `Cu111_3p` | polar | `mscd_t1` | 0.47 | 0.14 | 0.930822 |
| `Cu111_3p` | polar | `t2_vs_veloxped_t2_p3` | 7.63e-14 | 4.50e-08 | 1.000000 |
| `Cu111_3p` | polar | `t2_vs_edac_exact_t2` | 0.01 | 0.10 | 0.993183 |
| `Cu111_3p` | polar | `t2_vs_msspec_mi_t2` | 0.49 | 0.20 | 0.865302 |
| `Cu111_3p` | stereo | `korringa_cpu_vs_gpu` | 1.61e-13 | 1.86e-07 | 1.000000 |
| `Cu111_3p` | stereo | `veloxped_t1_p3` | 8.34e-14 | 9.90e-08 | 1.000000 |
| `Cu111_3p` | stereo | `edac_exact_t1` | 2.25e-05 | 1.18e-03 | 0.999997 |
| `Cu111_3p` | stereo | `edac_rec_t1` | 2.25e-05 | 1.18e-03 | 0.999997 |
| `Cu111_3p` | stereo | `t2_vs_veloxped_t2_p3` | 5.57e-14 | 8.72e-08 | 1.000000 |
| `Cu111_3p` | stereo | `t2_vs_edac_exact_t2` | 0.01 | 0.08 | 0.992330 |
| `Cu111_3p` | energy | `korringa_cpu_vs_gpu` | 1.71e-13 | 1.03e-07 | 1.000000 |
| `Cu111_3p` | energy | `veloxped_t1_p3` | 9.59e-09 | 1.19e-05 | 1.000000 |
| `Cu111_3p` | energy | `edac_rec_t1` | 0.03 | 8.85e-03 | 0.999945 |
| `Cu111_3p` | energy | `t2_vs_veloxped_t2_p3` | 1.01e-08 | 5.41e-05 | 1.000000 |
| `Cu111_3p` | energy | `t2_vs_msspec_mi_t2` | 0.69 | 0.77 | -0.175686 |
| `Cu111_3p` | polar | `tier1_kph_vs_msspec_mi` | 0.34 | 0.10 | 0.960825 |
| `Cu111_2p` | polar | `korringa_cpu_vs_gpu` | 3.43e-14 | 7.57e-08 | 1.000000 |
| `Cu111_2p` | polar | `veloxped_t1_p3` | 4.08e-14 | 5.61e-08 | 1.000000 |
| `Cu111_2p` | polar | `edac_exact_t1` | 3.24e-05 | 1.40e-03 | 0.999993 |
| `Cu111_2p` | polar | `edac_rec_t1` | 3.24e-05 | 1.40e-03 | 0.999993 |
| `Cu111_2p` | polar | `mscd_t1` | 0.45 | 0.14 | 0.937388 |
| `Cu111_2p` | polar | `t2_vs_veloxped_t2_p3` | 4.73e-14 | 4.51e-08 | 1.000000 |
| `Cu111_2p` | polar | `t2_vs_edac_exact_t2` | 0.02 | 0.09 | 0.990749 |
| `Cu111_2p` | polar | `t2_vs_msspec_mi_t2` | 0.19 | 0.08 | 0.981760 |
| `Cu111_2p` | stereo | `korringa_cpu_vs_gpu` | 1.23e-13 | 1.16e-07 | 1.000000 |
| `Cu111_2p` | stereo | `veloxped_t1_p3` | 9.32e-14 | 9.25e-08 | 1.000000 |
| `Cu111_2p` | stereo | `edac_exact_t1` | 2.30e-05 | 1.18e-03 | 0.999997 |
| `Cu111_2p` | stereo | `edac_rec_t1` | 2.30e-05 | 1.18e-03 | 0.999997 |
| `Cu111_2p` | stereo | `t2_vs_veloxped_t2_p3` | 3.99e-14 | 4.92e-08 | 1.000000 |
| `Cu111_2p` | stereo | `t2_vs_edac_exact_t2` | 0.02 | 0.07 | 0.991703 |
| `Cu111_2p` | energy | `korringa_cpu_vs_gpu` | 9.41e-14 | 8.02e-08 | 1.000000 |
| `Cu111_2p` | energy | `veloxped_t1_p3` | 6.12e-09 | 5.79e-06 | 1.000000 |
| `Cu111_2p` | energy | `edac_rec_t1` | 0.09 | 7.49e-03 | 0.999958 |
| `Cu111_2p` | energy | `t2_vs_veloxped_t2_p3` | 2.33e-08 | 2.44e-05 | 1.000000 |
| `Cu111_2p` | polar | `tier1_kph_vs_msspec_mi` | 0.19 | 0.06 | 0.988787 |
| `Si001_2p` | polar | `korringa_cpu_vs_gpu` | 7.81e-14 | 1.20e-07 | 1.000000 |
| `Si001_2p` | polar | `veloxped_t1_p3` | 3.13e-14 | 3.49e-08 | 1.000000 |
| `Si001_2p` | polar | `edac_exact_t1` | 1.33e-04 | 1.87e-03 | 0.999977 |
| `Si001_2p` | polar | `edac_rec_t1` | 1.33e-04 | 1.87e-03 | 0.999977 |
| `Si001_2p` | polar | `mscd_t1` | 0.21 | 0.05 | 0.980744 |
| `Si001_2p` | polar | `t2_vs_veloxped_t2_p3` | 1.06e-14 | 2.63e-08 | 1.000000 |
| `Si001_2p` | polar | `t2_vs_edac_exact_t2` | 6.29e-03 | 0.02 | 0.999093 |
| `Si001_2p` | polar | `t2_vs_msspec_mi_t2` | 0.26 | 0.27 | 0.969041 |
| `Si001_2p` | stereo | `korringa_cpu_vs_gpu` | 1.08e-13 | 1.40e-07 | 1.000000 |
| `Si001_2p` | stereo | `veloxped_t1_p3` | 6.99e-14 | 8.75e-08 | 1.000000 |
| `Si001_2p` | stereo | `edac_exact_t1` | 1.07e-04 | 2.43e-03 | 0.999979 |
| `Si001_2p` | stereo | `edac_rec_t1` | 1.07e-04 | 2.43e-03 | 0.999979 |
| `Si001_2p` | stereo | `t2_vs_veloxped_t2_p3` | 1.97e-14 | 4.59e-08 | 1.000000 |
| `Si001_2p` | stereo | `t2_vs_edac_exact_t2` | 8.39e-03 | 0.06 | 0.994244 |
| `Si001_2p` | energy | `korringa_cpu_vs_gpu` | 1.72e-13 | 2.02e-07 | 1.000000 |
| `Si001_2p` | energy | `veloxped_t1_p3` | 7.28e-08 | 9.31e-05 | 1.000000 |
| `Si001_2p` | energy | `edac_rec_t1` | 4.30e-03 | 0.04 | 0.998997 |
| `Si001_2p` | energy | `t2_vs_veloxped_t2_p3` | 2.97e-08 | 2.39e-05 | 1.000000 |
| `Si001_2p` | polar | `tier1_kph_vs_msspec_mi` | 0.04 | 0.03 | 0.992035 |
| `W110_4f` | polar | `korringa_cpu_vs_gpu` | 4.68e-13 | 1.76e-07 | 1.000000 |
| `W110_4f` | polar | `veloxped_t1_p3` | 3.78e-13 | 7.92e-08 | 1.000000 |
| `W110_4f` | polar | `edac_exact_t1` | 3.00e-06 | 2.58e-04 | 1.000000 |
| `W110_4f` | polar | `edac_rec_t1` | 3.00e-06 | 2.58e-04 | 1.000000 |
| `W110_4f` | polar | `mscd_t1` | 0.16 | 0.06 | 0.985770 |
| `W110_4f` | polar | `t2_vs_veloxped_t2_p3` | 2.59e-13 | 1.32e-07 | 1.000000 |
| `W110_4f` | polar | `t2_vs_edac_exact_t2` | 0.06 | 0.10 | 0.955234 |
| `W110_4f` | polar | `t2_vs_msspec_mi_t2` | 0.11 | 0.15 | 0.927282 |
| `W110_4f` | stereo | `korringa_cpu_vs_gpu` | 1.93e-13 | 1.89e-07 | 1.000000 |
| `W110_4f` | stereo | `veloxped_t1_p3` | 1.83e-13 | 1.55e-07 | 1.000000 |
| `W110_4f` | stereo | `edac_exact_t1` | 6.42e-07 | 2.93e-04 | 1.000000 |
| `W110_4f` | stereo | `edac_rec_t1` | 6.42e-07 | 2.93e-04 | 1.000000 |
| `W110_4f` | stereo | `t2_vs_veloxped_t2_p3` | 9.62e-14 | 1.18e-07 | 1.000000 |
| `W110_4f` | stereo | `t2_vs_edac_exact_t2` | 0.03 | 0.09 | 0.985874 |
| `W110_4f` | energy | `korringa_cpu_vs_gpu` | 1.08e-12 | 2.71e-07 | 1.000000 |
| `W110_4f` | energy | `veloxped_t1_p3` | 1.59e-07 | 4.13e-05 | 1.000000 |
| `W110_4f` | energy | `edac_rec_t1` | 0.01 | 0.14 | 0.989340 |
| `W110_4f` | energy | `t2_vs_veloxped_t2_p3` | 3.77e-07 | 8.71e-05 | 1.000000 |
| `W110_4f` | energy | `t2_vs_msspec_mi_t2` | 0.65 | 0.52 | 0.115124 |
| `W110_4f` | polar | `tier1_kph_vs_msspec_mi` | 0.04 | 0.07 | 0.981673 |
| `MgO001_O1s` | polar | `korringa_cpu_vs_gpu` | 1.10e-13 | 3.83e-08 | 1.000000 |
| `MgO001_O1s` | polar | `veloxped_t1_p3` | 1.90e-13 | 3.21e-08 | 1.000000 |
| `MgO001_O1s` | polar | `edac_exact_t1` | 8.64e-04 | 6.10e-03 | 0.999978 |
| `MgO001_O1s` | polar | `edac_rec_t1` | 8.65e-04 | 6.11e-03 | 0.999978 |
| `MgO001_O1s` | polar | `mscd_t1` | 0.10 | 0.14 | 0.986321 |
| `MgO001_O1s` | polar | `t2_vs_veloxped_t2_p3` | 3.64e-14 | 7.80e-08 | 1.000000 |
| `MgO001_O1s` | polar | `t2_vs_edac_exact_t2` | 0.01 | 0.05 | 0.997564 |
| `MgO001_O1s` | polar | `t2_vs_msspec_mi_t2` | 0.08 | 0.16 | 0.986027 |
| `MgO001_O1s` | stereo | `korringa_cpu_vs_gpu` | 8.41e-14 | 4.77e-08 | 1.000000 |
| `MgO001_O1s` | stereo | `veloxped_t1_p3` | 6.90e-14 | 4.45e-08 | 1.000000 |
| `MgO001_O1s` | stereo | `edac_rec_t1` | 4.04e-04 | 3.66e-03 | 0.999990 |
| `MgO001_O1s` | stereo | `t2_vs_veloxped_t2_p3` | 1.30e-13 | 1.00e-07 | 1.000000 |
| `MgO001_O1s` | energy | `korringa_cpu_vs_gpu` | 6.08e-13 | 1.68e-07 | 1.000000 |
| `MgO001_O1s` | energy | `veloxped_t1_p3` | 4.41e-08 | 6.81e-05 | 1.000000 |
| `MgO001_O1s` | energy | `edac_rec_t1` | 0.14 | 0.09 | 0.990949 |
| `MgO001_O1s` | energy | `t2_vs_veloxped_t2_p3` | 2.22e-08 | 5.90e-05 | 1.000000 |
| `MgO001_O1s` | polar | `tier1_kph_vs_msspec_mi` | 0.02 | 0.08 | 0.994130 |
| `MgO001_Mg2p` | polar | `korringa_cpu_vs_gpu` | 4.64e-14 | 1.32e-07 | 1.000000 |
| `MgO001_Mg2p` | polar | `veloxped_t1_p3` | 2.13e-15 | 4.87e-08 | 1.000000 |
| `MgO001_Mg2p` | polar | `edac_exact_t1` | 1.53e-04 | 0.01 | 0.999700 |
| `MgO001_Mg2p` | polar | `edac_rec_t1` | 1.53e-04 | 0.01 | 0.999700 |
| `MgO001_Mg2p` | polar | `mscd_t1` | 0.14 | 0.23 | 0.851498 |
| `MgO001_Mg2p` | polar | `t2_vs_veloxped_t2_p3` | 7.76e-14 | 7.27e-08 | 1.000000 |
| `MgO001_Mg2p` | polar | `t2_vs_edac_exact_t2` | 0.02 | 0.04 | 0.997616 |
| `MgO001_Mg2p` | polar | `t2_vs_msspec_mi_t2` | 0.20 | 0.40 | 0.624351 |
| `MgO001_Mg2p` | stereo | `korringa_cpu_vs_gpu` | 7.95e-14 | 1.51e-07 | 1.000000 |
| `MgO001_Mg2p` | stereo | `veloxped_t1_p3` | 4.36e-14 | 8.13e-08 | 1.000000 |
| `MgO001_Mg2p` | stereo | `edac_rec_t1` | 2.02e-04 | 0.01 | 0.999794 |
| `MgO001_Mg2p` | stereo | `t2_vs_veloxped_t2_p3` | 4.07e-14 | 7.26e-08 | 1.000000 |
| `MgO001_Mg2p` | energy | `korringa_cpu_vs_gpu` | 6.81e-13 | 3.65e-07 | 1.000000 |
| `MgO001_Mg2p` | energy | `veloxped_t1_p3` | 6.95e-08 | 1.04e-04 | 1.000000 |
| `MgO001_Mg2p` | energy | `edac_rec_t1` | 8.75e-03 | 0.07 | 0.996539 |
| `MgO001_Mg2p` | energy | `t2_vs_veloxped_t2_p3` | 4.39e-08 | 5.17e-05 | 1.000000 |
| `MgO001_Mg2p` | polar | `tier1_kph_vs_msspec_mi` | 8.66e-03 | 0.07 | 0.984460 |

### Tier-1 PHAGEN `tmatrix.tl` Parity vs `MsSpec MI`

| Target | Time | $R_P$ vs `MsSpec MI` | NRMSE | Pearson $r$ | $R_P$ vs `veloxped kph` |
|---|---:|---:|---:|---:|---:|
| `Cu111_3p` | 12.3 ms | 0.34 | 0.10 | 0.96082 | 3.86e-04 |
| `Cu111_2p` | 10.2 ms | 0.19 | 0.06 | 0.98879 | 3.63e-04 |
| `Si001_2p` | 16.4 ms | 0.04 | 0.03 | 0.99203 | 2.29e-04 |
| `W110_4f` | 21.4 ms | 0.04 | 0.07 | 0.98167 | 2.24e-03 |
| `MgO001_O1s` | 68.2 ms | 0.02 | 0.08 | 0.99413 | 2.26e-04 |
| `MgO001_Mg2p` | 55.8 ms | 8.66e-03 | 0.07 | 0.98446 | 1.57e-04 |

> *Convention & legacy baseline note*: `kor__tier1_kph` loads legacy `PHAGEN` `tmatrix.tl` directly (neutral scatterer rows + TPP2M IMFP). `MsSpec MI` applies `RSJ` Debye-Waller attenuation whereas `korringa` applies Brouder DW; `MsSpec SE` (`ms_order=8`) hit the `>45 s` timeout wall in `legacy_results.json`.

### 2.2 Zero-Thermal ($T = 0$ K) Convention Isolation: `korringa` with `MSCD` & `MsSpec`/`PHAGEN` Inputs

| Target | $T=300$ K $R_P$ (vs MSCD) | $T=0$ K $R_P$ (`kor` vs `MSCD RA6`) | Pearson $r$ | $T=0$ K $R_P$ (`kor` vs `EDAC`) | $T=0$ K $R_P$ (`kor` vs `MsSpec MI`) |
|---|---:|---:|---:|---:|---:|
| `Cu111_3p` | 0.47 | 0.02 | 0.99845 | 3.54e-03 | 0.28 |
| `Cu111_2p` | 0.45 | 0.02 | 0.99852 | 3.59e-03 | 0.08 |
| `Si001_2p` | 0.21 | 8.44e-03 | 0.99905 | 7.08e-03 | 7.95e-03 |
| `W110_4f` | 0.16 | 0.10 | 0.98830 | 0.02 | 0.03 |
| `MgO001_O1s` | 0.10 | 0.01 | 0.99975 | 2.70e-03 | 0.03 |
| `MgO001_Mg2p` | 0.14 | 3.95e-03 | 0.99891 | -- | 2.62e-03 |

## 3. Core-Hole Screening & Dynamic Hedin-Lundqvist V0(E) ARPEFS

| Target | Variant | Time | $R_P$ vs PHAGEN+EDAC | Pearson $r$ |
|---|---|---:|---:|---:|
| `Cu111_3p` | `neutral_const` | 421.9 ms | 1.16 | -0.26622 |
| `Cu111_3p` | `z1_hl_dyn` | 455.8 ms | 1.16 | -0.27839 |
| `Cu111_3p` | `slater_hl_dyn` | 413.2 ms | 1.18 | -0.28346 |
| `Si001_2p` | `neutral_const` | 365.7 ms | 0.88 | 0.58188 |
| `Si001_2p` | `z1_hl_dyn` | 408.2 ms | 0.96 | 0.56322 |
| `Si001_2p` | `slater_hl_dyn` | 408.6 ms | 0.95 | 0.58082 |
| `W110_4f` | `neutral_const` | 654.1 ms | 0.41 | 0.68350 |
| `W110_4f` | `z1_hl_dyn` | 644.0 ms | 0.85 | 0.36307 |
| `W110_4f` | `slater_hl_dyn` | 667.5 ms | 0.84 | 0.42000 |
| `MgO001_O1s` | `neutral_const` | 1.30 s | 0.84 | 0.60650 |
| `MgO001_O1s` | `z1_hl_dyn` | 1.27 s | 0.95 | 0.58651 |
| `MgO001_O1s` | `slater_hl_dyn` | 1.30 s | 0.95 | 0.57122 |

## 4. Multi-Depth Slab Helmholtz Reciprocity vs Forward

| Case ID | $N_{\mathrm{emit}}$ | Scan | Device | Forward | Reciprocity | $R_P$ | Speedup (Fwd/Recip) |
|---|---:|---|---|---:|---:|---:|---:|
| `kor__recip__Cu111_slab_N429_ne1__m19__reciprocity__cpu` | 1 | azimuthal | cpu | 2.54 s | 6.56 s | 1.42e-08 | **0.39x** |
| `kor__recip__Cu111_slab_N429_ne1__m19__reciprocity__gpu` | 1 | azimuthal | gpu | 987.9 ms | 3.22 s | 1.41e-08 | **0.31x** |
| `kor__recip__Cu111_slab_N429_ne1__m81__reciprocity__cpu` | 1 | polar | cpu | 2.91 s | 24.88 s | 1.84e-08 | **0.12x** |
| `kor__recip__Cu111_slab_N429_ne1__m81__reciprocity__gpu` | 1 | polar | gpu | 1.01 s | 12.21 s | 1.84e-08 | **0.08x** |
| `kor__recip__Cu111_slab_N429_ne2__m19__reciprocity__cpu` | 2 | azimuthal | cpu | 4.78 s | 7.34 s | 1.39e-08 | **0.65x** |
| `kor__recip__Cu111_slab_N429_ne2__m19__reciprocity__gpu` | 2 | azimuthal | gpu | 2.25 s | 3.22 s | 1.39e-08 | **0.70x** |
| `kor__recip__Cu111_slab_N429_ne2__m81__reciprocity__cpu` | 2 | polar | cpu | 4.24 s | 23.83 s | 2.35e-08 | **0.18x** |
| `kor__recip__Cu111_slab_N429_ne2__m81__reciprocity__gpu` | 2 | polar | gpu | 2.38 s | 12.13 s | 2.35e-08 | **0.20x** |
| `kor__recip__Cu111_slab_N429_ne4__m19__reciprocity__cpu` | 4 | azimuthal | cpu | 7.39 s | 6.78 s | 1.30e-08 | **1.09x** |
| `kor__recip__Cu111_slab_N429_ne4__m19__reciprocity__gpu` | 4 | azimuthal | gpu | 3.93 s | 3.19 s | 1.29e-08 | **1.23x** |
| `kor__recip__Cu111_slab_N429_ne4__m81__reciprocity__cpu` | 4 | polar | cpu | 7.42 s | 24.70 s | 1.49e-08 | **0.30x** |
| `kor__recip__Cu111_slab_N429_ne4__m81__reciprocity__gpu` | 4 | polar | gpu | 4.01 s | 12.12 s | 1.49e-08 | **0.33x** |
| `kor__recip__Cu111_slab_N429_ne6__m19__reciprocity__cpu` | 6 | azimuthal | cpu | 16.73 s | 9.11 s | 1.26e-08 | **1.84x** |
| `kor__recip__Cu111_slab_N429_ne6__m19__reciprocity__gpu` | 6 | azimuthal | gpu | 6.96 s | 3.37 s | 1.27e-08 | **2.07x** |
| `kor__recip__Cu111_slab_N429_ne6__m81__reciprocity__cpu` | 6 | polar | cpu | 17.00 s | 32.84 s | 1.50e-08 | **0.52x** |
| `kor__recip__Cu111_slab_N429_ne6__m81__reciprocity__gpu` | 6 | polar | gpu | 7.59 s | 12.21 s | 1.49e-08 | **0.62x** |

## 5. Adaptive Per-Site $l_{\max}$ Compression & Shell-GEMM CPU Acceleration

| Case | Material | Variant | Device | DOF Compression | Bound | $R_P$ vs Uniform | Time | Speedup |
|---|---|---|---|---:|---:|---:|---:|---:|
| `kor__adapt__CO_Au111_C1s__eps1e3__cpu` | `CO_Au111_C1s` | `eps1e3` | cpu | 1.44x | 1.88e-04 | 9.92e-03 | 61.0 ms | **1.51x** |
| `kor__adapt__CO_Au111_C1s__eps1e3__gpu` | `CO_Au111_C1s` | `eps1e3` | gpu | 1.44x | 1.88e-04 | 9.92e-03 | 317.1 ms | **0.56x** |
| `kor__adapt__CO_Au111_C1s__eps1e4__cpu` | `CO_Au111_C1s` | `eps1e4` | cpu | 1.21x | 2.35e-05 | 3.64e-04 | 77.6 ms | **1.18x** |
| `kor__adapt__CO_Au111_C1s__eps1e4__gpu` | `CO_Au111_C1s` | `eps1e4` | gpu | 1.21x | 2.35e-05 | 3.64e-04 | 208.0 ms | **0.86x** |
| `kor__adapt__CO_Au111_C1s__eps1e5__cpu` | `CO_Au111_C1s` | `eps1e5` | cpu | 1.04x | 8.14e-06 | 3.64e-04 | 82.0 ms | **1.12x** |
| `kor__adapt__CO_Au111_C1s__eps1e5__gpu` | `CO_Au111_C1s` | `eps1e5` | gpu | 1.04x | 8.14e-06 | 3.64e-04 | 238.3 ms | **0.75x** |
| `kor__adapt__CO_Au111_C1s__uniform__cpu` | `CO_Au111_C1s` | `uniform` | cpu | 1.00x | 0.00 | -- | 91.9 ms | -- |
| `kor__adapt__CO_Au111_C1s__uniform__gpu` | `CO_Au111_C1s` | `uniform` | gpu | 1.00x | 0.00 | -- | 178.0 ms | -- |
| `kor__adapt__WO3_001_W4f__eps1e3__cpu` | `WO3_001_W4f` | `eps1e3` | cpu | 2.31x | 4.08e-04 | 3.68e-06 | 195.9 ms | **4.61x** |
| `kor__adapt__WO3_001_W4f__eps1e3__gpu` | `WO3_001_W4f` | `eps1e3` | gpu | 2.31x | 4.08e-04 | 3.68e-06 | 296.8 ms | **1.89x** |
| `kor__adapt__WO3_001_W4f__eps1e4__cpu` | `WO3_001_W4f` | `eps1e4` | cpu | 1.85x | 4.66e-05 | 1.68e-07 | 260.7 ms | **3.47x** |
| `kor__adapt__WO3_001_W4f__eps1e4__gpu` | `WO3_001_W4f` | `eps1e4` | gpu | 1.85x | 4.66e-05 | 1.68e-07 | 295.0 ms | **1.91x** |
| `kor__adapt__WO3_001_W4f__eps1e5__cpu` | `WO3_001_W4f` | `eps1e5` | cpu | 1.52x | 4.46e-06 | 1.53e-09 | 317.3 ms | **2.85x** |
| `kor__adapt__WO3_001_W4f__eps1e5__gpu` | `WO3_001_W4f` | `eps1e5` | gpu | 1.52x | 4.46e-06 | 1.51e-09 | 330.8 ms | **1.70x** |
| `kor__adapt__WO3_001_W4f__uniform__cpu` | `WO3_001_W4f` | `uniform` | cpu | 1.00x | 0.00 | -- | 903.6 ms | -- |
| `kor__adapt__WO3_001_W4f__uniform__gpu` | `WO3_001_W4f` | `uniform` | gpu | 1.00x | 0.00 | -- | 562.4 ms | -- |

### Shell-GEMM vs Pair-RTR CPU (1T / 20T) vs veloxped CPU

| Material | $N_{\mathrm{at}}$ | Threads | Propagator | ISA | korringa | veloxped v1 | Speedup vs veloxped |
|---|---:|---:|---|---|---:|---:|---:|
| `Cu111_3p` | 13 | 1 | `pair_rtr` | `AVX2+FMA` | 53.0 ms | 36.1 ms | **0.68x** |
| `Cu111_3p` | 13 | 20 | `pair_rtr` | `AVX2+FMA` | 30.3 ms | 19.7 ms | **0.65x** |
| `Cu111_3p` | 13 | 1 | `shell_gemm` | `AVX2+FMA` | 50.8 ms | 36.1 ms | **0.71x** |
| `Cu111_3p` | 13 | 20 | `shell_gemm` | `AVX2+FMA` | 30.5 ms | 19.7 ms | **0.65x** |
| `Cu111_3p` | 155 | 1 | `pair_rtr` | `AVX2+FMA` | 1.82 s | 2.94 s | **1.62x** |
| `Cu111_3p` | 155 | 20 | `pair_rtr` | `AVX2+FMA` | 388.1 ms | 438.9 ms | **1.13x** |
| `Cu111_3p` | 155 | 1 | `shell_gemm` | `AVX2+FMA` | 1.43 s | 2.94 s | **2.06x** |
| `Cu111_3p` | 155 | 20 | `shell_gemm` | `AVX2+FMA` | 375.5 ms | 438.9 ms | **1.17x** |
| `Cu111_3p` | 419 | 1 | `pair_rtr` | `AVX2+FMA` | 13.55 s | 22.27 s | **1.64x** |
| `Cu111_3p` | 419 | 20 | `pair_rtr` | `AVX2+FMA` | 2.56 s | 3.04 s | **1.18x** |
| `Cu111_3p` | 419 | 1 | `shell_gemm` | `AVX2+FMA` | 10.53 s | 22.27 s | **2.11x** |
| `Cu111_3p` | 419 | 20 | `shell_gemm` | `AVX2+FMA` | 2.30 s | 3.04 s | **1.32x** |
| `Cu111_3p` | 49 | 1 | `pair_rtr` | `AVX2+FMA` | 176.9 ms | 247.4 ms | **1.40x** |
| `Cu111_3p` | 49 | 20 | `pair_rtr` | `AVX2+FMA` | 61.8 ms | 55.5 ms | **0.90x** |
| `Cu111_3p` | 49 | 1 | `shell_gemm` | `AVX2+FMA` | 166.9 ms | 247.4 ms | **1.48x** |
| `Cu111_3p` | 49 | 20 | `shell_gemm` | `AVX2+FMA` | 63.3 ms | 55.5 ms | **0.88x** |
| `Cu111_3p` | 909 | 1 | `pair_rtr` | `AVX2+FMA` | 71.97 s | -- | -- |
| `Cu111_3p` | 909 | 20 | `pair_rtr` | `AVX2+FMA` | 12.68 s | 16.32 s | **1.29x** |
| `Cu111_3p` | 909 | 1 | `shell_gemm` | `AVX2+FMA` | 58.07 s | -- | -- |
| `Cu111_3p` | 909 | 20 | `shell_gemm` | `AVX2+FMA` | 11.72 s | 16.32 s | **1.39x** |
| `Si001_2p` | 13 | 1 | `pair_rtr` | `AVX2+FMA` | 39.5 ms | 27.0 ms | **0.68x** |
| `Si001_2p` | 13 | 20 | `pair_rtr` | `AVX2+FMA` | 17.4 ms | 11.9 ms | **0.68x** |
| `Si001_2p` | 13 | 1 | `shell_gemm` | `AVX2+FMA` | 33.8 ms | 27.0 ms | **0.80x** |
| `Si001_2p` | 13 | 20 | `shell_gemm` | `AVX2+FMA` | 18.4 ms | 11.9 ms | **0.65x** |
| `Si001_2p` | 152 | 1 | `pair_rtr` | `AVX2+FMA` | 1.89 s | 2.72 s | **1.44x** |
| `Si001_2p` | 152 | 20 | `pair_rtr` | `AVX2+FMA` | 355.8 ms | 406.5 ms | **1.14x** |
| `Si001_2p` | 152 | 1 | `shell_gemm` | `AVX2+FMA` | 1.36 s | 2.72 s | **2.00x** |
| `Si001_2p` | 152 | 20 | `shell_gemm` | `AVX2+FMA` | 342.6 ms | 406.5 ms | **1.19x** |
| `Si001_2p` | 395 | 1 | `pair_rtr` | `AVX2+FMA` | 13.00 s | 21.04 s | **1.62x** |
| `Si001_2p` | 395 | 20 | `pair_rtr` | `AVX2+FMA` | 2.34 s | 2.93 s | **1.25x** |
| `Si001_2p` | 395 | 1 | `shell_gemm` | `AVX2+FMA` | 9.98 s | 21.04 s | **2.11x** |
| `Si001_2p` | 395 | 20 | `shell_gemm` | `AVX2+FMA` | 2.15 s | 2.93 s | **1.36x** |
| `Si001_2p` | 48 | 1 | `pair_rtr` | `AVX2+FMA` | 207.6 ms | 252.1 ms | **1.21x** |
| `Si001_2p` | 48 | 20 | `pair_rtr` | `AVX2+FMA` | 60.1 ms | 51.0 ms | **0.85x** |
| `Si001_2p` | 48 | 1 | `shell_gemm` | `AVX2+FMA` | 178.0 ms | 252.1 ms | **1.42x** |
| `Si001_2p` | 48 | 20 | `shell_gemm` | `AVX2+FMA` | 59.1 ms | 51.0 ms | **0.86x** |
| `Si001_2p` | 870 | 1 | `pair_rtr` | `AVX2+FMA` | 66.75 s | -- | -- |
| `Si001_2p` | 870 | 20 | `pair_rtr` | `AVX2+FMA` | 11.46 s | 14.84 s | **1.30x** |
| `Si001_2p` | 870 | 1 | `shell_gemm` | `AVX2+FMA` | 54.54 s | -- | -- |
| `Si001_2p` | 870 | 20 | `shell_gemm` | `AVX2+FMA` | 10.06 s | 14.84 s | **1.48x** |

## 6. Surface Barrier Models & Cohen-Fano Orbital Interference

| $E_k$ (eV) | Smooth DFT vs Snell ($R_P$ / NRMSE) | Jennings Image vs Snell ($R_P$ / NRMSE) |
|---:|---:|---:|
| 20 | 0.14 / 6.69e-03 | 0.07 / 2.19e-03 |
| 40 | 0.12 / 0.02 | 0.03 / 6.09e-03 |
| 150 | 0.05 / 2.26e-03 | 1.61e-03 / 3.14e-04 |
| 350 | 1.12e-03 / 3.08e-04 | 2.13e-05 / 3.49e-05 |

| Cohen-Fano $N_2$ State | Mean $I$ | Peak $I$ | Fwd vs Recip $R_P$ | Fwd vs Recip NRMSE |
|---|---:|---:|---:|---:|
| `single_atom0` | 1.520e-06 | 3.446e-06 | 4.52e-09 | 1.02e-05 |
| `incoherent_dimer` | 1.797e-06 | 2.755e-06 | 2.85e-08 | 5.98e-06 |
| `sigma_g` | 2.034e-06 | 5.186e-06 | 3.36e-08 | 5.70e-06 |
| `sigma_u` | 1.559e-06 | 4.591e-06 | 3.94e-09 | 8.15e-06 |

## 7. Optimization Progression: v1.0 Pre-Opt -> v1.0 Post-Opt -> v1.1

| Benchmark Case | v1.0 Pre-Opt (it, mem) | v1.0 Post-Opt (it, mem) | v1.1 (it, mem) | Speedup (vs Pre / vs v1.0) |
|---|---:|---:|---:|---:|
| W110_4f GPU Polar (Tier-1) | 780.6 ms (200, 123.0 MiB) | 194.0 ms (10, 123.0 MiB) | 218.0 ms (10, 117.0 MiB) | **3.58x** / **0.89x** |
| W110_4f GPU Polar (Tier-2) | 344.6 ms (54, 123.0 MiB) | 200.9 ms (9, 123.0 MiB) | 245.0 ms (9, 117.0 MiB) | **1.41x** / **0.82x** |
| Cu111 N=419 GPU Pair-RTR | 2.15 s (24, 197.0 MiB) | 1.01 s (10, 197.0 MiB) | 1.04 s (10, 169.0 MiB) | **2.06x** / **0.97x** |
| Cu111 N=909 GPU Pair-RTR | 11.97 s (27, 327.0 MiB) | 4.45 s (12, 327.0 MiB) | 4.14 s (12, 265.0 MiB) | **2.89x** / **1.07x** |
| Cu111 N=909 CPU 20T ShellGEMM | 21.80 s (12, 1.18 GiB) | 9.00 s (12, 494.3 MiB) | 11.72 s (12, 493.2 MiB) | **1.86x** / **0.77x** |
| Slab N=429 ne=6 m=19 CPU Fwd | 22.09 s (11, 1.47 GiB) | 9.78 s (11, 732.0 MiB) | 16.73 s (11, 732.1 MiB) | **1.32x** / **0.58x** |
| Slab N=429 ne=2 m=81 GPU Recip | 17.17 s (10, 1.77 GiB) | 13.09 s (10, 165.0 MiB) | 12.13 s (10, 403.0 MiB) | **1.42x** / **1.08x** |
| Slab N=429 ne=4 m=81 GPU Recip | 14.58 s (10, 165.0 MiB) | 13.09 s (10, 165.0 MiB) | 12.12 s (10, 403.0 MiB) | **1.20x** / **1.08x** |
| Slab N=429 ne=6 m=81 GPU Recip | 14.75 s (10, 165.0 MiB) | 13.83 s (10, 165.0 MiB) | 12.21 s (10, 403.0 MiB) | **1.21x** / **1.13x** |
| Cu111 N=909 GPU FMM | 37.76 s (12, 93.0 MiB) | 11.60 s (12, 145.0 MiB) | 7.00 s (12, 841.0 MiB) | **5.40x** / **1.66x** |
| Si001 N=870 GPU FMM | 51.02 s (12, 93.0 MiB) | 11.29 s (12, 141.0 MiB) | 6.41 s (12, 689.0 MiB) | **7.96x** / **1.76x** |
| Cu111 N=2,536 CPU FMM | TO (240s) (--, --) | 119.82 s (14, 4.20 GiB) | 100.25 s (14, 5.55 GiB) | -- / **1.20x** |
| Cu111 N=2,536 GPU FMM | TO (60s) (--, 93.0 MiB) | 114.52 s (14, 197.0 MiB) | 27.76 s (14, 1.35 GiB) | -- / **4.13x** |
| Cu111 N=10,110 CPU FMM | -- | TO (600s) (--, --) | 756.34 s (17, 4.07 GiB) | -- |
| Cu111 N=10,110 GPU FMM | -- | 425.70 s (17, 507.0 MiB) | 125.45 s (17, 1.86 GiB) | -- / **3.39x** |
| Si001 N=10,553 CPU FMM | -- | TO (600s) (--, --) | 858.41 s (17, 4.78 GiB) | -- |
| Si001 N=10,553 GPU FMM | -- | 593.15 s (17, 557.0 MiB) | 203.91 s (17, 1.56 GiB) | -- / **2.91x** |

## 8. O(N) Damped-Helmholtz FMM Scaling (13 -> 10,553 Atoms)

| Material | $N_{\mathrm{at}}$ | GPU FMM (VRAM) | CPU20 FMM (RSS) | CPU20 ShellGEMM | veloxped GPU P3 | EDAC Rec | MsSpec MI | MSCD | FMM Bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Cu111_3p` | 13 | 254.5 ms (102.9 MiB) | 110.1 ms (264.2 MiB) | 28.4 ms | 166.1 ms | 124.7 ms | 8.20 s | 58.4 ms | 0.00 |
| `Cu111_3p` | 49 | 263.5 ms (106.9 MiB) | 149.3 ms (273.9 MiB) | 62.2 ms | 215.7 ms | 540.4 ms | 54.93 s | 109.7 ms | 0.00 |
| `Cu111_3p` | 155 | 360.7 ms (125.0 MiB) | 798.1 ms (438.2 MiB) | 374.9 ms | 403.6 ms | 4.76 s | TO (120s) | 290.8 ms | 1.55e-03 |
| `Cu111_3p` | 419 | 1.74 s (269.0 MiB) | 4.68 s (1.56 GiB) | 2.31 s | 951.8 ms | 42.02 s | OOM | Cap ($N>300$) | 2.08e-03 |
| `Cu111_3p` | 909 | 7.00 s (841.0 MiB) | 13.29 s (2.26 GiB) | 11.42 s | 4.11 s | TO (90s) | OOM | Cap ($N>300$) | 2.07e-03 |
| `Cu111_3p` | 2536 | 27.76 s (1.35 GiB) | 100.25 s (5.55 GiB) | 104.41 s | -- | -- | -- | -- | 2.05e-03 |
| `Cu111_3p` | 5135 | 56.55 s (1.36 GiB) | 193.81 s (5.51 GiB) | 760.43 s | -- | -- | -- | -- | 2.11e-03 |
| `Cu111_3p` | 10110 | 125.45 s (1.86 GiB) | 756.34 s (4.07 GiB) | TO (1201s) | -- | -- | -- | -- | 2.05e-03 |
| `Si001_2p` | 13 | 222.7 ms (102.9 MiB) | 106.4 ms (264.3 MiB) | 17.1 ms | 158.2 ms | 118.9 ms | 12.92 s | 56.9 ms | 0.00 |
| `Si001_2p` | 48 | 353.2 ms (106.9 MiB) | 192.8 ms (273.4 MiB) | 86.0 ms | 208.5 ms | 533.3 ms | 39.86 s | 129.0 ms | 0.00 |
| `Si001_2p` | 152 | 353.2 ms (125.0 MiB) | 905.3 ms (482.2 MiB) | 620.0 ms | 324.1 ms | 4.78 s | TO (120s) | 741.3 ms | 1.96e-03 |
| `Si001_2p` | 395 | 2.04 s (291.0 MiB) | 5.64 s (1.55 GiB) | 1.64 s | 897.9 ms | 40.33 s | OOM | Cap ($N>300$) | 1.94e-03 |
| `Si001_2p` | 870 | 6.41 s (689.0 MiB) | 17.42 s (2.29 GiB) | 13.68 s | 3.82 s | TO (90s) | OOM | Cap ($N>300$) | 1.99e-03 |
| `Si001_2p` | 2598 | 30.59 s (1.39 GiB) | 127.63 s (5.86 GiB) | 137.17 s | -- | -- | -- | -- | 2.15e-03 |
| `Si001_2p` | 5325 | 66.00 s (1.56 GiB) | 220.76 s (6.59 GiB) | 851.29 s | -- | -- | -- | -- | 2.07e-03 |
| `Si001_2p` | 10553 | 203.91 s (1.56 GiB) | 858.41 s (4.78 GiB) | TO (1201s) | -- | -- | -- | -- | 1.85e-03 |

### Small (`13-155`), Medium (`395-909`), & Max (`2,536-10,553`) Cluster FMM Accuracy ($R_P$)

| Regime | Material | $N_{\mathrm{at}}$ | Dev | vs Pair-RTR | vs ShellGEMM | GPU vs CPU FMM | vs Dense-LU | vs vxp GPU P3 | vs EDAC / MsSpec / MSCD | FMM Bound |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Small (13-155) | `Cu111_3p` | 13 | gpu | 0.00 | 6.74e-14 | 7.68e-14 | 8.19e-10 | 6.86e-14 | 0.35 / 0.49 / 0.26 | 0.00 |
| Small (13-155) | `Cu111_3p` | 49 | gpu | 3.97e-14 | 3.44e-13 | 2.51e-13 | 2.57e-08 | 7.90e-14 | 0.28 / 0.43 / 0.25 | 0.00 |
| Small (13-155) | `Cu111_3p` | 155 | gpu | 1.30e-13 | 4.20e-13 | 3.99e-13 | 4.50e-08 | 4.35e-13 | 0.36 / -- / 0.42 | 0.00 |
| Medium (395-909) | `Cu111_3p` | 419 | gpu | 2.68e-13 | 1.54e-12 | 2.11e-12 | -- | 8.16e-13 | 0.46 / -- / -- | 1.59e-03 |
| Medium (395-909) | `Cu111_3p` | 909 | gpu | 1.83e-12 | 2.08e-12 | 1.68e-12 | -- | 1.55e-12 | -- / -- / -- | 1.91e-03 |
| Max (2,536-10,553) | `Cu111_3p` | 2536 | gpu | 2.12e-12 | 3.48e-12 | 2.77e-12 | -- | -- | -- / -- / -- | 1.66e-03 |
| Max (2,536-10,553) | `Cu111_3p` | 5135 | gpu | 1.61e-11 | 1.50e-11 | 1.50e-11 | -- | -- | -- / -- / -- | 1.46e-03 |
| Max (2,536-10,553) | `Cu111_3p` | 10110 | gpu | 6.01e-11 | -- | 3.99e-11 | -- | -- | -- / -- / -- | 2.02e-03 |
| Small (13-155) | `Si001_2p` | 13 | gpu | 0.00 | 1.11e-14 | 1.40e-14 | 5.85e-09 | 2.20e-15 | 0.30 / 0.26 / 0.22 | 0.00 |
| Small (13-155) | `Si001_2p` | 48 | gpu | 6.68e-15 | 1.27e-14 | 1.41e-14 | 5.99e-09 | 1.14e-14 | 0.14 / 0.27 / 0.11 | 0.00 |
| Small (13-155) | `Si001_2p` | 152 | gpu | 5.31e-14 | 4.38e-14 | 1.00e-13 | 2.34e-08 | 2.01e-14 | 0.34 / -- / 0.24 | 0.00 |
| Medium (395-909) | `Si001_2p` | 395 | gpu | 9.00e-14 | 2.03e-13 | 1.50e-13 | -- | 1.14e-13 | 0.31 / -- / -- | 1.63e-03 |
| Medium (395-909) | `Si001_2p` | 870 | gpu | 4.52e-13 | 5.69e-13 | 6.42e-13 | -- | 5.08e-13 | -- / -- / -- | 1.58e-03 |
| Max (2,536-10,553) | `Si001_2p` | 2598 | gpu | 7.48e-13 | 1.16e-12 | 1.00e-12 | -- | -- | -- / -- / -- | 1.37e-03 |
| Max (2,536-10,553) | `Si001_2p` | 5325 | gpu | 6.28e-12 | 5.66e-12 | 6.15e-12 | -- | -- | -- / -- / -- | 1.33e-03 |
| Max (2,536-10,553) | `Si001_2p` | 10553 | gpu | 1.70e-11 | -- | 9.85e-12 | -- | -- | -- / -- / -- | 1.81e-03 |

## 9. Generated Figures
- `figures/fig1_tier1_parity_vs_veloxped_edac.png`
- `figures/fig2_corehole_v0_arpefs.png`
- `figures/fig3_reciprocity_vs_forward.png`
- `figures/fig4_adaptive_lmax_shellgemm.png`
- `figures/fig5_dft_barrier_cohen_fano.png`
- `figures/fig6_fmm_scaling_10k.png`
- `figures/fig7_t0_convention_isolation.png`
