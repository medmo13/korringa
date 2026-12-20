# korringa

![korringa hero banner](assets/korringa_hero.svg)

**korringa** is a cross-platform C++20, SIMD, and optional NVIDIA CUDA multiple-scattering photoelectron diffraction (**PED / XPD / PhD**) engine. It solves both the **Forward** scattering equation $(I - T G^0) C = C^0$ and the exact algebraic **Helmholtz Reciprocity** equation $(I - (G^0)^T T) W = P$ with variable-block angular momentum truncation, crystal bond-shell BLAS3 propagation, Damped-Helmholtz Fast Multipole acceleration, Rehr–Albers directed edge dynamic programming, and exact implicit-differentiation atomic-position gradients.

## Key Capabilities

| Component | Physical & Numerical Features |
|---|---|
| **Constants & Scattering Gauge** | CODATA 2018 constants (`BOHR_A`, `RYDBERG_EV`, `HARTREE_EV`, `HBAR2_2ME`, `ALPHA_FS`) shared across C++ and Python; dimensionless single-site $t_\ell = \mathrm{i}\mathrm{e}^{\mathrm{i}\delta_\ell}\sin\delta_\ell$ |
| **Formulations** | Automatic `Forward` / `Reciprocity` selection (`Auto`), Snell refraction with optional flux Jacobian (`apply_snell_jacobian`), sharp Snell / Jennings–Jones–Jepsen / planar-averaged `SmoothDFT` surface barriers, coherent multi-center LCAO/Wannier initial states (`MolecularOrbital`) |
| **Thermal Physics** | Brouder Debye/Einstein/surface-softened thermal $T$-matrix renormalization (with zero-point motion), Beni–Platzman correlated Debye–Waller (`CDW`) propagator damping, and pure-NumPy frozen-phonon Monte Carlo (`run_mc_frozen_phonon`) |
| **Propagators** | Deduplicated Rotate–Translate–Rotate (`PairRTR`, K3/K5), Crystal Bond-Shell batched BLAS3 (`ShellGEMM` with `lattice_spacing_A` integer dedup), Damped-Helmholtz octree `FmmOctree`, and Rehr–Albers `EdgeDP` |
| **Solvers** | 17 registered solvers (`Auto`, `SingleScattering`, `DenseLU`, `DenseLU_FP16`, `FGMRES_P3_Ord2`, `FGMRES_P2_Core`, `CBS` with Osnabrugge shift + `PW` `GMRES(32)` rescue, `EdgeDP`, `SymLDL`, `COCG`, `BiCGSTAB_Tree`, `FGMRES_Tree`, `FGMRES_PMultigrid`, `OutwardSweep`, `FGMRES_Sweep`, `RenormSeries_Omega`, `EdgeDP_DAG`) plus `Reflection2D` `(±1, ±1)` parity reduction |
| **Adjoint & Uncertainty** | Implicit-differentiation gradients $\partial \mathcal{L}/\partial \mathbf{R}_a$ (`compute_adjoint_gradients`), Dual-Weighted Residual (`compute_dwr_bound`) functional bounds, and `ErrorCertificate` telemetry |
| **Optional CUDA & `Taris`** | Zero-CUDA CPU builds (`ENABLE_CUDA=OFF`) or optional `nvcc` acceleration with `B_vram` budget gating and workspace pooling; lazy runtime `Taris` interoperability (`korringa.from_taris()`, `taris.korringa_bundle/v1`) |
| **Metrics & Config** | Pure-NumPy `korringa.metrics` with pole-free Pendry $Y$-function (`pendry_rp`, `pendry_rp_2d`, `r_chi`) and schema-validated `KorringaConfig` spectroscopy presets |

## License & Dependency Boundary

- **`korringa` License:** Released under the permissive **MIT License**.
- **Minimal Runtime Dependencies:** `import korringa` requires only Python `>= 3.11` stdlib and `numpy >= 2.0`. Optional integrations (`matplotlib`, `ase`, `scipy`, `taris`) are imported lazily only when their dedicated helpers are called.
- **Strict GPL Isolation:** Optional interoperability with [`Taris`](https://github.com/medmo13/Taris) (`GPL-3.0-or-later`) is strictly runtime-lazy and duck-typed or file-mediated (`taris.korringa_bundle/v1` `.npz` archives and export directories); `korringa` contains zero GPL-licensed source or linked binaries.
