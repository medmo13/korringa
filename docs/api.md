# API Reference & Full 19-Solver Roster

## All 19 Solvers (`SolverMethod` 0–18)

| ID | Name | Family | CPU | GPU |
|---:| :--- | :--- | :---: | :---: |
| 0 | `Auto` | Physics-adaptive dispatcher | ✓ | ✓ |
| 1 | `SingleScattering` | Born 1st-order | ✓ | ✓ |
| 2 | `DenseLU` | Exact direct LU | ✓ | ✓ |
| 3 | `DenseLU_FP16` | Tensor-Core FP16 + FP64 IR | ✓ | ✓ |
| 4 | `FGMRES_P3_Ord2` | Near-neighbor polynomial FGMRES | ✓ | ✓ |
| 5 | `FGMRES_P2_Core` | Coupled core-block FGMRES | ✓ | ✓ |
| 6 | `CBS` | Optical-theorem Convergent Born Series | ✓ | – |
| 7 | `EdgeDP` | Rehr–Albers Edge-State DP | ✓ | – |
| 8 | `SymLDL` | Complex-symmetric pivoted `LDL^T` | ✓ | ✓ |
| 9 | `COCG` | Split Conjugate Orthogonal CG | ✓ | – |
| 10 | `BiCGSTAB_Tree` | Prim MST Tree BiCGSTAB | ✓ | – |
| 11 | `FGMRES_Tree` | Prim MST Tree FGMRES | ✓ | – |
| 12 | `FGMRES_PMultigrid` | Resonance-aware `p`-Multigrid FGMRES | ✓ | – |
| 13 | `OutwardSweep` | Outward domain-block GS/SSOR | ✓ | – |
| 14 | `FGMRES_Sweep` | Domain-sweep FGMRES | ✓ | – |
| 15 | `RenormSeries_Omega` | Ritz-hull `ω_opt` series | ✓ | – |
| 16 | `EdgeDP_DAG` | 3D DAG nilpotent Edge-DP | ✓ | – |
| 17 | `Block_PCOCR` | `P̃`-native `(+m,-m)` pair2/4 PCOCR | ✓ | – |
| 18 | `Block_PCOCR_StarTree` | `StarRoot(Shell-1)` `LDL^T` + `Block_PCOCR` | ✓ | – |

## Auto-Extracted Python API

::: korringa.workflow
::: korringa.report
::: korringa.batch
::: korringa.descriptors
::: korringa.io.nomad
::: korringa.io.hdf5
