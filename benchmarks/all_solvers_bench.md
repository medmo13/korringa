# All-Solvers Benchmark (`korringa` v0.4.0 + Live `Taris` Inputs)

- **Timestamp (UTC):** 2026-12-20T00:13:58Z
- **CUDA Available:** True
- **Cold CUDA Init (ms):** 269.801
- **Hardware:** threads=?, SIMD=AVX2+FMA, GPU=none
- **Polar Grid:** 31 points, `theta in [0, 75]` deg, `phi=0` deg
- **Taris Source:** `/home/mohammed/Desktop/REAL-WORK/MsSpec_SE_fast/Taris/python` (live `Calculator(xc='hl', relativity='sr')`)

## Case 1 — Low-KE Strong MS (`25` atoms, `3p`, `35 eV`, `l_max=6`, `N=1225` DOF)

| Solver | Dev | Form | Status | Wall (ms) | Pre (ms) | Solve (ms) | Total (ms) | RSS (MiB) | VRAM (MiB) | Iters | `R_P` vs LU | `NRMSE` vs LU | Prec / Fallback |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| DenseLU FP64 (CPU) | cpu | forward | ok | 80.9 | 0.0 | 79.7 | 80.1 | 1753.9 | 883.6 | 1 | 0.00e+00 | 0.00e+00 | CPU FP64 |
| SingleScattering (CPU) | cpu | forward | ok | 3.4 | 0.0 | 0.6 | 2.8 | 1753.9 | 883.6 | 0 | 8.34e-02 | 7.93e-02 | CPU FP64 |
| DenseLU (CPU) | cpu | forward | ok | 63.9 | 0.0 | 62.5 | 63.1 | 1753.9 | 883.6 | 2 | 3.98e-27 | 2.75e-14 | CPU FP32_IR |
| DenseLU_FP16 (CPU) | cpu | forward | ok | 76.3 | 0.0 | 74.2 | 75.5 | 1753.9 | 883.6 | 2 | 3.98e-27 | 2.75e-14 | CPU FP32_IR fb=no_cpu_fp16_lu |
| SymLDL (CPU) | cpu | forward | ok | 77.5 | 0.0 | 75.7 | 76.7 | 1753.9 | 883.6 | 2 | 5.50e-26 | 1.24e-13 | CPU MixedFP32_FP64 |
| COCG (CPU) | cpu | forward | ok | 7.8 | 0.0 | 6.7 | 7.2 | 1753.9 | 883.6 | 11 | 1.81e-12 | 5.82e-07 | CPU MixedFP32_FP64 |
| COCG block=2 (CPU) | cpu | forward | ok | 27.3 | 17.1 | 9.0 | 26.6 | 1753.9 | 883.6 | 10 | 1.77e-11 | 1.45e-06 | CPU MixedFP32_FP64 |
| FGMRES_P3_Ord2 (CPU) | cpu | forward | ok | 6.0 | 0.0 | 4.9 | 5.3 | 1753.9 | 883.6 | 6 | 1.03e-10 | 5.33e-06 | CPU MixedFP32_FP64 |
| FGMRES_P2_Core (CPU) | cpu | forward | ok | 12.3 | 3.4 | 11.1 | 15.0 | 1753.9 | 883.6 | 9 | 5.79e-10 | 9.54e-06 | CPU MixedFP32_FP64 |
| FGMRES_Tree (CPU) | cpu | forward | ok | 257.6 | 139.7 | 116.9 | 256.9 | 1753.9 | 883.6 | 8 | 1.02e-09 | 1.48e-05 | CPU MixedFP32_FP64 |
| BiCGSTAB_Tree (CPU) | cpu | forward | ok | 184.9 | 73.9 | 109.6 | 184.1 | 1753.9 | 883.6 | 5 | 8.09e-10 | 8.02e-06 | CPU MixedFP32_FP64 |
| FGMRES_PMultigrid (CPU) | cpu | forward | ok | 1057.7 | 942.5 | 112.9 | 1055.8 | 1753.9 | 898.5 | 4 | 1.86e-11 | 1.58e-06 | CPU MixedFP32_FP64 |
| OutwardSweep (CPU) | cpu | forward | ok | 41.6 | 13.3 | 25.8 | 39.9 | 1753.9 | 958.8 | 4 | 3.44e-11 | 2.12e-06 | CPU MixedFP32_FP64 |
| FGMRES_Sweep (CPU) | cpu | forward | ok | 76.4 | 7.7 | 67.5 | 75.6 | 1753.9 | 883.6 | 4 | 1.04e-11 | 8.98e-07 | CPU MixedFP32_FP64 |
| CBS (CPU) | cpu | forward | ok | 160.0 | 0.0 | 158.9 | 159.3 | 1753.9 | 883.6 | 106 | 4.22e-11 | 2.56e-06 | CPU MixedFP32_FP64 |
| RenormSeries_Omega (CPU) | cpu | forward | ok | 10.2 | 3.1 | 5.9 | 9.5 | 1753.9 | 883.6 | 12 | 4.74e-10 | 7.90e-06 | CPU MixedFP32_FP64 |
| EdgeDP raw (CPU) | cpu | forward | ok | 4.2 | 0.0 | 2.5 | 3.6 | 1753.9 | 0.0 | 7 | 1.55e-04 | 3.94e-03 | CPU FP64 |
| EdgeDP MPE (CPU) | cpu | forward | ok | 5.1 | 0.0 | 2.7 | 4.5 | 1753.9 | 0.0 | 7 | 2.07e-05 | 2.13e-03 | CPU FP64 |
| EdgeDP RRE (CPU) | cpu | forward | ok | 4.7 | 0.0 | 2.5 | 4.0 | 1753.9 | 0.0 | 7 | 2.02e-05 | 2.11e-03 | CPU FP64 |
| EdgeDP_DAG ZPlane (CPU) | cpu | forward | ok | 49.8 | 0.0 | 47.4 | 49.2 | 1753.9 | 0.0 | 6 | 1.73e-04 | 4.00e-03 | CPU FP64 |
| FGMRES_P3_Ord2 (Recip CPU) | cpu | reciprocity | ok | 12.9 | 0.0 | 11.6 | 11.8 | 1753.9 | 883.6 | 6 | 1.06e-09 | 8.03e-06 | CPU MixedFP32_FP64 |
| COCG (Recip CPU) | cpu | reciprocity | ok | 24.4 | 0.0 | 23.1 | 23.4 | 1753.9 | 883.6 | 11 | 3.40e-09 | 7.34e-06 | CPU MixedFP32_FP64 fb=gpu_reciprocity_u... |
| BiCGSTAB_Tree (Recip CPU) | cpu | reciprocity | ok | 328.3 | 77.0 | 249.9 | 327.2 | 1753.9 | 883.6 | 5 | 4.95e-09 | 1.66e-05 | CPU MixedFP32_FP64 fb=gpu_reciprocity_u... |
| DenseLU (CUDA) | cuda | forward | ok | 13.7 | 0.0 | 12.2 | 12.8 | 1753.9 | 895.6 | 2 | 1.81e-23 | 2.00e-12 | GPU FP32_IR |
| DenseLU_FP16 (CUDA) | cuda | forward | ok | 19.0 | 0.0 | 17.3 | 17.9 | 1753.9 | 895.6 | 4 | 5.21e-25 | 4.54e-13 | GPU FP16_FP64 |
| SymLDL (CUDA) | cuda | forward | ok | 17.3 | 0.0 | 15.7 | 16.4 | 1753.9 | 897.6 | 2 | 7.83e-27 | 3.67e-14 | GPU FP32_IR |
| FGMRES_P3_Ord2 (CUDA) | cuda | forward | ok | 4.1 | 0.0 | 2.9 | 3.3 | 1753.9 | 889.6 | 6 | 1.05e-10 | 5.39e-06 | GPU MixedFP32_FP64 |
| FGMRES_P2_Core (CUDA) | cuda | forward | ok | 11.0 | 2.5 | 9.7 | 12.7 | 1753.9 | 893.6 | 9 | 4.68e-10 | 8.26e-06 | GPU MixedFP32_FP64 |
| CBS (CUDA) | cuda | forward | ok | 455.4 | 0.0 | 454.1 | 454.6 | 1753.9 | 889.6 | 106 | 4.22e-11 | 2.56e-06 | GPU FP64 |
| EDAC (exact) | cpu | edac | ok | 3664.5 | — | — | — | 27.6 | 0.0 | — | 1.05e+00 | 4.21e-01 | EDAC_exact |
| EDAC (recursion) | cpu | edac | ok | 34.9 | — | — | — | 5.1 | 0.0 | — | 1.05e+00 | 4.21e-01 | EDAC_recursion |
| MsSpec (phd_mi) | cpu | msspec | ok | 2513.3 | — | — | — | 229.6 | 0.0 | — | 7.75e-01 | 2.38e-01 | MsSpec_phd_mi |
| MsSpec (phd_se) | cpu | msspec | timeout | 90110.2 | — | — | — | 573.6 | 0.0 | — | — | — | 'NoneType' object has no attribute 'upp... |

> **COCG vs FGMRES_P3_Ord2 (Forward CPU):** COCG iters=11 (1 full matvec/iter, ~11 matvecs) vs FGMRES_P3_Ord2 iters=6 (1 full + 2 near matvecs/iter, ~18 matvec ops).

## Case 1B — Symmetric Cu(001) 2D Reflection & COCG (`53` atoms, `2p`, `150 eV`, `l_max=8`, `N=4293` DOF)

| Solver | Dev | Form | Status | Wall (ms) | Pre (ms) | Solve (ms) | Total (ms) | RSS (MiB) | VRAM (MiB) | Iters | `R_P` vs LU | `NRMSE` vs LU | Prec / Fallback |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| DenseLU FP64 (CPU) | cpu | forward | ok | 1933.9 | 0.0 | 1908.5 | 1910.0 | 1753.9 | 889.6 | 1 | 0.00e+00 | 0.00e+00 | CPU FP64 |
| Reflection2D (CPU) | cpu | forward | ok | 275.8 | 0.0 | 252.6 | 255.2 | 1753.9 | 889.6 | 2 | 7.98e-27 | 4.31e-14 | CPU FP32_IR |
| Reflection2D (Recip CPU) | cpu | reciprocity | ok | 341.0 | 0.0 | 332.4 | 333.6 | 1753.9 | 889.6 | 2 | 4.95e-26 | 5.58e-14 | CPU FP32_IR |
| COCG (CPU) | cpu | forward | ok | 58.4 | 0.0 | 55.8 | 57.4 | 1753.9 | 889.6 | 15 | 4.29e-10 | 6.16e-06 | CPU MixedFP32_FP64 |
| COCG block=2 (CPU) | cpu | forward | ok | 212.3 | 142.1 | 67.6 | 211.2 | 1753.9 | 889.6 | 16 | 1.76e-09 | 4.94e-06 | CPU MixedFP32_FP64 |
| FGMRES_P3_Ord2 (CPU) | cpu | forward | ok | 44.8 | 0.0 | 42.6 | 43.8 | 1753.9 | 889.6 | 10 | 2.67e-11 | 1.22e-06 | CPU MixedFP32_FP64 |
| SymLDL (CPU) | cpu | forward | ok | 827.2 | 0.0 | 808.3 | 809.5 | 1753.9 | 889.6 | 2 | 7.98e-27 | 7.44e-14 | CPU MixedFP32_FP64 |
| Reflection2D (CUDA) | cuda | forward | ok | 114.4 | 0.0 | 111.9 | 113.4 | 1753.9 | 889.6 | 2 | 1.91e-24 | 7.41e-13 | GPU FP32_IR |
| DenseLU (CUDA) | cuda | forward | ok | 148.8 | 0.0 | 144.7 | 146.2 | 1753.9 | 1033.6 | 3 | 2.90e-30 | 5.69e-16 | GPU FP32_IR |
| FGMRES_P3_Ord2 (CUDA) | cuda | forward | ok | 15.5 | 0.0 | 12.7 | 14.0 | 1753.9 | 897.6 | 10 | 2.80e-11 | 1.28e-06 | GPU MixedFP32_FP64 |

> **COCG vs FGMRES_P3_Ord2 (Forward CPU):** COCG iters=15 (1 full matvec/iter, ~15 matvecs) vs FGMRES_P3_Ord2 iters=10 (1 full + 2 near matvecs/iter, ~30 matvec ops).

## Case 2A — Mid-KE Standard (`55` atoms, `2p`, `150 eV`, `l_max=8`, `N=4455` DOF)

| Solver | Dev | Form | Status | Wall (ms) | Pre (ms) | Solve (ms) | Total (ms) | RSS (MiB) | VRAM (MiB) | Iters | `R_P` vs LU | `NRMSE` vs LU | Prec / Fallback |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| DenseLU FP64 (CPU) | cpu | forward | ok | 2202.2 | 0.0 | 2179.4 | 2180.7 | 1753.9 | 1020.8 | 1 | 0.00e+00 | 0.00e+00 | CPU FP64 |
| SingleScattering (CPU) | cpu | forward | ok | 6.4 | 0.0 | 4.1 | 5.5 | 1753.9 | 1020.8 | 0 | 2.33e-01 | 5.79e-02 | CPU FP64 |
| DenseLU (CPU) | cpu | forward | ok | 2517.2 | 0.0 | 2513.9 | 2516.3 | 1753.9 | 1020.8 | 2 | 2.80e-26 | 3.20e-14 | CPU FP32_IR |
| DenseLU_FP16 (CPU) | cpu | forward | ok | 2439.3 | 0.0 | 2435.9 | 2438.2 | 1753.9 | 1020.8 | 2 | 2.80e-26 | 3.20e-14 | CPU FP32_IR fb=no_cpu_fp16_lu |
| SymLDL (CPU) | cpu | forward | ok | 1027.0 | 0.0 | 1008.8 | 1010.6 | 1753.9 | 1020.8 | 2 | 7.20e-26 | 4.61e-14 | CPU MixedFP32_FP64 |
| COCG (CPU) | cpu | forward | ok | 72.4 | 0.0 | 70.1 | 71.4 | 1753.9 | 1020.8 | 15 | 6.47e-10 | 7.64e-06 | CPU MixedFP32_FP64 |
| COCG block=2 (CPU) | cpu | forward | ok | 279.6 | 190.8 | 76.8 | 278.5 | 1753.9 | 1020.8 | 15 | 1.87e-09 | 5.15e-06 | CPU MixedFP32_FP64 |
| FGMRES_P3_Ord2 (CPU) | cpu | forward | ok | 49.3 | 0.0 | 45.9 | 47.4 | 1753.9 | 1020.8 | 9 | 5.28e-11 | 2.08e-06 | CPU MixedFP32_FP64 |
| FGMRES_P2_Core (CPU) | cpu | forward | ok | 122.6 | 41.7 | 119.6 | 163.3 | 1753.9 | 1020.8 | 12 | 3.94e-10 | 4.38e-06 | CPU MixedFP32_FP64 |
| FGMRES_Tree (CPU) | cpu | forward | ok | 1304.9 | 805.9 | 496.3 | 1303.7 | 1753.9 | 1020.8 | 13 | 6.69e-10 | 3.63e-06 | CPU MixedFP32_FP64 |
| BiCGSTAB_Tree (CPU) | cpu | forward | ok | 1231.4 | 753.5 | 474.8 | 1230.1 | 1753.9 | 1020.8 | 8 | 2.99e-10 | 2.71e-06 | CPU MixedFP32_FP64 |
| FGMRES_PMultigrid (CPU) | cpu | forward | ok | 8131.5 | 7735.4 | 388.9 | 8126.2 | 1753.9 | 1020.8 | 5 | 5.54e-11 | 1.63e-06 | CPU MixedFP32_FP64 |
| OutwardSweep (CPU) | cpu | forward | ok | 833.5 | 473.1 | 350.4 | 825.5 | 1753.9 | 1020.8 | 5 | 5.66e-11 | 8.88e-07 | CPU MixedFP32_FP64 |
| FGMRES_Sweep (CPU) | cpu | forward | ok | 1191.9 | 336.4 | 847.7 | 1185.6 | 1753.9 | 1020.8 | 5 | 6.12e-10 | 2.51e-06 | CPU MixedFP32_FP64 |
| CBS (CPU) | cpu | forward | ok | 484.1 | 0.0 | 472.3 | 481.1 | 1753.9 | 1020.8 | 100 | 2.18e-10 | 2.85e-06 | CPU MixedFP32_FP64 |
| RenormSeries_Omega (CPU) | cpu | forward | ok | 100.4 | 24.7 | 72.1 | 98.8 | 1753.9 | 1020.8 | 16 | 2.16e-10 | 4.65e-06 | CPU MixedFP32_FP64 |
| EdgeDP raw (CPU) | cpu | forward | ok | 25.7 | 0.0 | 20.4 | 25.0 | 1753.9 | 0.0 | 7 | 9.16e-04 | 5.66e-03 | CPU FP64 |
| EdgeDP MPE (CPU) | cpu | forward | ok | 24.3 | 0.0 | 19.7 | 23.6 | 1753.9 | 0.0 | 7 | 5.72e-04 | 4.99e-03 | CPU FP64 |
| EdgeDP RRE (CPU) | cpu | forward | ok | 27.1 | 0.0 | 19.8 | 26.3 | 1753.9 | 0.0 | 7 | 8.42e-04 | 5.81e-03 | CPU FP64 |
| EdgeDP_DAG ZPlane (CPU) | cpu | forward | ok | 346.3 | 0.0 | 341.2 | 345.7 | 1753.9 | 0.0 | 7 | 6.54e-04 | 5.68e-03 | CPU FP64 |
| FGMRES_P3_Ord2 (Recip CPU) | cpu | reciprocity | ok | 110.3 | 0.0 | 107.1 | 108.2 | 1753.9 | 1020.8 | 10 | 1.04e-10 | 1.99e-06 | CPU MixedFP32_FP64 |
| COCG (Recip CPU) | cpu | reciprocity | ok | 304.7 | 0.0 | 301.0 | 302.5 | 1753.9 | 1020.8 | 18 | 6.87e-10 | 5.89e-06 | CPU MixedFP32_FP64 fb=gpu_reciprocity_u... |
| BiCGSTAB_Tree (Recip CPU) | cpu | reciprocity | ok | 5505.2 | 926.5 | 4574.5 | 5503.1 | 1753.9 | 1024.8 | 8 | 1.20e-09 | 5.25e-06 | CPU MixedFP32_FP64 fb=gpu_reciprocity_u... |
| DenseLU (CUDA) | cuda | forward | ok | 161.9 | 0.0 | 158.8 | 160.3 | 1753.9 | 1176.8 | 3 | 1.11e-29 | 8.40e-16 | GPU FP32_IR |
| DenseLU_FP16 (CUDA) | cuda | forward | ok | 153.5 | 0.0 | 149.7 | 151.4 | 1753.9 | 1118.8 | 4 | 7.71e-25 | 1.36e-13 | GPU FP16_FP64 |
| SymLDL (CUDA) | cuda | forward | ok | 137.1 | 0.0 | 133.5 | 135.1 | 1753.9 | 1114.8 | 2 | 3.72e-25 | 9.85e-14 | GPU FP32_IR |
| FGMRES_P3_Ord2 (CUDA) | cuda | forward | ok | 17.4 | 0.0 | 11.7 | 15.9 | 1753.9 | 1024.8 | 9 | 5.19e-11 | 2.01e-06 | GPU MixedFP32_FP64 |
| FGMRES_P2_Core (CUDA) | cuda | forward | ok | 49.6 | 15.2 | 46.3 | 63.1 | 1753.9 | 1048.8 | 12 | 3.37e-10 | 3.92e-06 | GPU MixedFP32_FP64 |
| CBS (CUDA) | cuda | forward | ok | 639.5 | 0.0 | 635.6 | 637.6 | 1753.9 | 1024.8 | 100 | 2.18e-10 | 2.85e-06 | GPU FP64 |
| EDAC (exact) | cpu | edac | timeout | 120075.1 | — | — | — | 1186.3 | 0.0 | — | — | — | EDAC_exact |
| EDAC (recursion) | cpu | edac | ok | 337.2 | — | — | — | 5.3 | 0.0 | — | 5.94e-01 | 2.80e-01 | EDAC_recursion |
| MsSpec (phd_mi) | cpu | msspec | ok | 15225.5 | — | — | — | 532.4 | 0.0 | — | 9.25e-01 | 3.72e-01 | MsSpec_phd_mi |
| MsSpec (phd_se) | cpu | msspec | timeout | 120122.2 | — | — | — | 1186.3 | 0.0 | — | — | — | 'NoneType' object has no attribute 'upp... |

> **COCG vs FGMRES_P3_Ord2 (Forward CPU):** COCG iters=15 (1 full matvec/iter, ~15 matvecs) vs FGMRES_P3_Ord2 iters=9 (1 full + 2 near matvecs/iter, ~27 matvec ops).

## Case 3 — High-KE High l_max (`37` atoms, `2p`, `500 eV`, `l_max=12`, `N=6253` DOF)

| Solver | Dev | Form | Status | Wall (ms) | Pre (ms) | Solve (ms) | Total (ms) | RSS (MiB) | VRAM (MiB) | Iters | `R_P` vs LU | `NRMSE` vs LU | Prec / Fallback |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| DenseLU FP64 (CPU) | cpu | forward | ok | 5528.0 | 0.0 | 5491.3 | 5493.0 | 1753.9 | 897.6 | 1 | 0.00e+00 | 0.00e+00 | CPU FP64 |
| SingleScattering (CPU) | cpu | forward | ok | 6.7 | 0.0 | 4.6 | 5.9 | 1753.9 | 897.6 | 0 | 7.20e-03 | 2.30e-02 | CPU FP64 |
| DenseLU (CPU) | cpu | forward | ok | 3330.9 | 0.0 | 3328.0 | 3330.1 | 1753.9 | 897.6 | 2 | 2.83e-26 | 2.89e-14 | CPU FP32_IR |
| DenseLU_FP16 (CPU) | cpu | forward | ok | 3251.5 | 0.0 | 3248.8 | 3250.4 | 1753.9 | 897.6 | 2 | 2.83e-26 | 2.89e-14 | CPU FP32_IR fb=no_cpu_fp16_lu |
| SymLDL (CPU) | cpu | forward | ok | 1814.5 | 0.0 | 1780.6 | 1781.9 | 1753.9 | 897.6 | 2 | 1.13e-25 | 7.43e-14 | CPU MixedFP32_FP64 |
| COCG (CPU) | cpu | forward | ok | 42.3 | 0.0 | 39.5 | 41.2 | 1753.9 | 897.6 | 10 | 4.10e-11 | 2.04e-06 | CPU MixedFP32_FP64 |
| COCG block=2 (CPU) | cpu | forward | ok | 622.7 | 556.6 | 63.2 | 621.6 | 1753.9 | 897.6 | 10 | 1.28e-11 | 9.47e-07 | CPU MixedFP32_FP64 |
| FGMRES_P3_Ord2 (CPU) | cpu | forward | ok | 35.4 | 0.0 | 32.7 | 34.4 | 1753.9 | 897.6 | 6 | 6.33e-12 | 8.80e-07 | CPU MixedFP32_FP64 |
| FGMRES_P2_Core (CPU) | cpu | forward | ok | 199.5 | 134.1 | 197.4 | 332.6 | 1753.9 | 897.6 | 8 | 1.39e-11 | 7.01e-07 | CPU MixedFP32_FP64 |
| FGMRES_Tree (CPU) | cpu | forward | ok | 11011.6 | 10638.3 | 371.1 | 11010.5 | 1753.9 | 897.6 | 8 | 6.02e-10 | 2.06e-06 | CPU MixedFP32_FP64 |
| BiCGSTAB_Tree (CPU) | cpu | forward | ok | 10756.0 | 10345.2 | 408.1 | 10755.0 | 1753.9 | 897.6 | 5 | 1.56e-10 | 2.31e-06 | CPU MixedFP32_FP64 |
| FGMRES_PMultigrid (CPU) | cpu | forward | ok | 3191.3 | 2825.4 | 357.8 | 3184.7 | 1753.9 | 897.6 | 5 | 3.24e-11 | 9.66e-07 | CPU MixedFP32_FP64 |
| OutwardSweep (CPU) | cpu | forward | ok | 906.5 | 619.6 | 268.3 | 889.5 | 1753.9 | 897.6 | 3 | 1.61e-10 | 1.73e-06 | CPU MixedFP32_FP64 |
| FGMRES_Sweep (CPU) | cpu | forward | ok | 1201.8 | 626.7 | 559.7 | 1188.9 | 1753.9 | 897.6 | 3 | 1.17e-10 | 1.53e-06 | CPU MixedFP32_FP64 |
| CBS (CPU) | cpu | forward | ok | 268.0 | 0.0 | 265.1 | 267.1 | 1753.9 | 897.6 | 60 | 6.28e-10 | 4.61e-06 | CPU MixedFP32_FP64 |
| RenormSeries_Omega (CPU) | cpu | forward | ok | 67.6 | 24.4 | 39.9 | 66.3 | 1753.9 | 897.6 | 9 | 1.09e-10 | 1.44e-06 | CPU MixedFP32_FP64 |
| EdgeDP raw (CPU) | cpu | forward | ok | 22.3 | 0.0 | 17.6 | 21.5 | 1753.9 | 0.0 | 7 | 4.45e-05 | 1.72e-03 | CPU FP64 |
| EdgeDP MPE (CPU) | cpu | forward | ok | 21.5 | 0.0 | 16.9 | 20.8 | 1753.9 | 0.0 | 7 | 4.50e-05 | 1.75e-03 | CPU FP64 |
| EdgeDP RRE (CPU) | cpu | forward | ok | 21.9 | 0.0 | 16.2 | 21.3 | 1753.9 | 0.0 | 7 | 4.51e-05 | 1.76e-03 | CPU FP64 |
| EdgeDP_DAG ZPlane (CPU) | cpu | forward | ok | 190.0 | 0.0 | 184.9 | 189.4 | 1753.9 | 0.0 | 5 | 4.71e-03 | 2.59e-02 | CPU FP64 |
| FGMRES_P3_Ord2 (Recip CPU) | cpu | reciprocity | ok | 78.7 | 0.0 | 75.8 | 76.8 | 1753.9 | 897.6 | 7 | 5.61e-11 | 1.74e-06 | CPU MixedFP32_FP64 |
| COCG (Recip CPU) | cpu | reciprocity | ok | 193.0 | 0.0 | 190.0 | 190.9 | 1753.9 | 897.6 | 10 | 4.09e-10 | 4.06e-06 | CPU MixedFP32_FP64 fb=gpu_reciprocity_u... |
| BiCGSTAB_Tree (Recip CPU) | cpu | reciprocity | ok | 10206.8 | 8644.2 | 1559.3 | 10204.6 | 1753.9 | 897.6 | 5 | 1.41e-10 | 2.23e-06 | CPU MixedFP32_FP64 fb=gpu_reciprocity_u... |
| DenseLU (CUDA) | cuda | forward | ok | 386.3 | 0.0 | 381.2 | 382.8 | 1753.9 | 1199.6 | 3 | 5.92e-30 | 5.57e-16 | GPU FP32_IR |
| DenseLU_FP16 (CUDA) | cuda | forward | ok | 295.1 | 0.0 | 289.1 | 291.0 | 1753.9 | 1075.6 | 4 | 5.99e-25 | 1.48e-13 | GPU FP16_FP64 |
| SymLDL (CUDA) | cuda | forward | ok | 301.2 | 0.0 | 296.7 | 298.3 | 1753.9 | 1063.6 | 2 | 4.62e-26 | 4.00e-14 | GPU FP32_IR |
| FGMRES_P3_Ord2 (CUDA) | cuda | forward | ok | 15.1 | 0.0 | 11.9 | 13.8 | 1753.9 | 899.6 | 6 | 6.91e-12 | 9.18e-07 | GPU MixedFP32_FP64 |
| FGMRES_P2_Core (CUDA) | cuda | forward | ok | 70.3 | 30.9 | 67.0 | 99.7 | 1753.9 | 953.6 | 8 | 9.15e-12 | 7.79e-07 | GPU MixedFP32_FP64 |
| CBS (CUDA) | cuda | forward | ok | 374.4 | 0.0 | 371.7 | 373.2 | 1753.9 | 899.6 | 60 | 6.28e-10 | 4.61e-06 | GPU FP64 |
| EDAC (exact) | cpu | edac | timeout | 120130.4 | — | — | — | 1729.3 | 0.0 | — | — | — | EDAC_exact |
| EDAC (recursion) | cpu | edac | ok | 252.5 | — | — | — | 5.9 | 0.0 | — | 1.74e-01 | 5.96e-02 | EDAC_recursion |

> **COCG vs FGMRES_P3_Ord2 (Forward CPU):** COCG iters=10 (1 full matvec/iter, ~10 matvecs) vs FGMRES_P3_Ord2 iters=6 (1 full + 2 near matvecs/iter, ~18 matvec ops).

## Case 2B — Mid-KE Large Cluster (`151` atoms, `2p`, `150 eV`, `l_max=6`, `N=7399` DOF)

| Solver | Dev | Form | Status | Wall (ms) | Pre (ms) | Solve (ms) | Total (ms) | RSS (MiB) | VRAM (MiB) | Iters | `R_P` vs LU | `NRMSE` vs LU | Prec / Fallback |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| DenseLU FP64 (CUDA) | cuda | forward | ok | 10565.3 | 0.0 | 10559.7 | 10563.2 | 1753.9 | 1739.6 | 1 | 0.00e+00 | 0.00e+00 | GPU FP64 |
| SingleScattering (CPU) | cpu | forward | ok | 19.9 | 0.0 | 12.4 | 18.4 | 1753.9 | 899.6 | 0 | 1.71e-01 | 1.09e-01 | CPU FP64 |
| COCG (CPU) | cpu | forward | ok | 302.9 | 0.0 | 295.0 | 301.4 | 1753.9 | 899.6 | 20 | 8.13e-10 | 3.87e-06 | CPU MixedFP32_FP64 |
| FGMRES_P3_Ord2 (CPU) | cpu | forward | ok | 151.4 | 0.0 | 144.1 | 150.0 | 1753.9 | 899.6 | 12 | 1.65e-10 | 1.94e-06 | CPU MixedFP32_FP64 |
| FGMRES_P2_Core (CPU) | cpu | forward | ok | 229.8 | 16.1 | 223.0 | 244.5 | 1753.9 | 899.6 | 16 | 9.92e-11 | 1.21e-06 | CPU MixedFP32_FP64 |
| BiCGSTAB_Tree (CPU) | cpu | forward | ok | 988.9 | 24.7 | 957.3 | 987.4 | 1753.9 | 899.6 | 11 | 3.09e-10 | 4.49e-06 | CPU MixedFP32_FP64 |
| FGMRES_Tree (CPU) | cpu | forward | ok | 934.2 | 15.8 | 913.6 | 933.0 | 1753.9 | 899.6 | 18 | 4.24e-10 | 6.36e-06 | CPU MixedFP32_FP64 |
| FGMRES_PMultigrid (CPU) | cpu | forward | ok | 844.6 | 0.0 | 839.9 | 843.5 | 1753.9 | 899.6 | 19 | 2.56e-10 | 5.78e-06 | CPU MixedFP32_FP64 |
| FGMRES_Sweep (CPU) | cpu | forward | ok | 2949.7 | 273.9 | 2661.2 | 2939.2 | 1753.9 | 899.6 | 5 | 2.64e-10 | 2.77e-06 | CPU MixedFP32_FP64 |
| CBS (CPU) | cpu | forward | ok | 1342.5 | 0.0 | 1335.1 | 1341.4 | 1753.9 | 899.6 | 110 | 3.89e-10 | 5.39e-06 | CPU MixedFP32_FP64 |
| FGMRES_P3_Ord2 (FMM CPU) | cpu | forward | ok | 83.1 | 0.0 | 77.6 | 82.2 | 1753.9 | 899.6 | 12 | 1.56e-10 | 1.96e-06 | CPU MixedFP32_FP64 |
| DenseLU (CUDA) | cuda | forward | ok | 608.9 | 0.0 | 601.7 | 605.6 | 1753.9 | 1321.6 | 3 | 4.69e-28 | 3.28e-15 | GPU FP32_IR |
| DenseLU_FP16 (CUDA) | cuda | forward | ok | 473.7 | 0.0 | 466.1 | 469.7 | 1753.9 | 1143.6 | 4 | 4.30e-24 | 5.61e-13 | GPU FP16_FP64 |
| SymLDL (CUDA) | cuda | forward | ok | 465.1 | 0.0 | 457.5 | 461.5 | 1753.9 | 1133.6 | 2 | 5.32e-25 | 1.01e-13 | GPU FP32_IR |
| FGMRES_P3_Ord2 (CUDA) | cuda | forward | ok | 44.5 | 0.0 | 40.1 | 43.3 | 1753.9 | 901.6 | 12 | 1.55e-10 | 2.04e-06 | GPU MixedFP32_FP64 |
| FGMRES_P2_Core (CUDA) | cuda | forward | ok | 98.1 | 25.8 | 92.3 | 122.4 | 1753.9 | 925.6 | 16 | 1.90e-10 | 1.60e-06 | GPU MixedFP32_FP64 |
| CBS (CUDA) | cuda | forward | ok | 2452.0 | 0.0 | 2446.4 | 2450.3 | 1753.9 | 901.6 | 110 | 3.89e-10 | 5.39e-06 | GPU FP64 |

> **COCG vs FGMRES_P3_Ord2 (Forward CPU):** COCG iters=20 (1 full matvec/iter, ~20 matvecs) vs FGMRES_P3_Ord2 iters=12 (1 full + 2 near matvecs/iter, ~36 matvec ops).

