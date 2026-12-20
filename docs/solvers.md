# Multiple-Scattering Solvers & Propagators

## Propagator Backends (`PropagatorConfig.mode`)

`korringa` decouples the free-space KKR Green's function $G^0$ from the linear solver so every matrix-free operator supports $G^0$, $(G^0)^T$ (algebraic transpose for Helmholtz Reciprocity), and $(G^0)^H$ (Hermitian adjoint for Dual-Weighted Residual bounds):

- **`pair_rtr` (`PairRTR`):** Exact variable-block Rotate–Translate–Rotate propagator with K3 $(r_{ab}, \cos\theta_{ab})$ table deduplication and optional K5 IMFP pruning (`enable_k5_prune`, `prune_tau`) and Born $\ell_{\mathrm{eff}}(r)$ truncation (`enable_k5_ltrunc`).
- **`shell_gemm` (`ShellGEMM`):** Groups crystal pairs sharing a displacement vector $\mathbf{R}_a - \mathbf{R}_b$ into `BondShell` batches evaluated via stacked BLAS3 GEMM (`shell_min_batch`). Setting `lattice_spacing_A > 0` enables integer-lattice offset deduplication (`llround(pos / lattice_spacing_A)`) within `shell_gemm_tol_A`, preventing floating-point noise from splitting equivalent crystal shells.
- **`fmm` (`FmmOctree`):** Damped-Helmholtz $\mathcal{O}(N \log N)$ octree FMM combining exact near-field RTR/ShellGEMM on U-list colleagues with Rokhlin high-frequency plane-wave $S^2$ quadrature (`P2M`/`M2M`/`M2L`/`L2L`/`L2P`), low-frequency spherical RTR shifts, exponential IMFP culling (`imfp_prune_tau`), and an exact un-conjugated algebraic transpose $(G^0)^T$ for Reciprocity.
- **`edgedp` (`EdgeDP`):** Rehr–Albers (1990) separable order-$\nu$ (`ra_nu`, $N_\lambda = (\nu+1)(\nu+2)/2$) directed edge-state dynamic programming up to `max_scattering_order`, with optional scalar Wynn-$\varepsilon$, vector MPE, or vector RRE sequence extrapolation (`edgedp_extrap_mode`).

## Registered Solvers (`korringa.list_solvers()`)

| ID | Method String | Category | Regime & Mechanism |
|---:|---|---|---|
| `0` | `auto` | Dispatcher | Selects `DenseLU` for small/high-RHS dense regimes (`auto_dense_lu_max_n`), else `FGMRES_P3_Ord2` or `FGMRES_P2_Core` (never selects `CBS`) |
| `1` | `single_scattering` (`ss`) | Approximation | 0-iteration Born baseline ($C = C^0$) |
| `2` | `dense_lu` (`lu`) | Direct | Dense LU (`FP64` or `FP32` + iterative refinement) with $S_b$ diagonal balancing |
| `3` | `dense_lu_fp16` (`fp16`) | Direct Mixed | GPU half2 storage + FP32 panel LU + FP16 Tensor-Core trailing updates + FP64 IR (falls back cleanly to `DenseLU` on CPU) |
| `4` | `fgmres_p3_ord2` (`p3`) | Krylov | Restarted FGMRES + batched CGS2 with order-`p3_order` near-neighbor Neumann polynomial preconditioner ($\hat{\rho} < 0.92$) |
| `5` | `fgmres_p2_core` (`p2`) | Krylov | Restarted FGMRES with exact coupled `p2_core_atoms` core-block inverse around the emitter ($\hat{\rho} \ge 0.92$) |
| `6` | `cbs` (`born`) | Stationary / Hybrid | Optical-Theorem Convergent Born Series + Osnabrugge/`g1opt` complex-shift and `PW` `GMRES(32)` rescue |
| `7` | `edgedp` | Path DP | Rehr–Albers separable directed edge-state DP returning detector amplitudes directly |
| `8` | `sym_ldl` (`ldl`) | Direct Symmetric | Atom-block pivoted complex-symmetric $LDL^T$ on $S_b = \Lambda S \Lambda$ + FP64 IR |
| `9` | `cocg` | Krylov Symmetric | Complex-symmetric short-recurrence COCG on $F^{-1} S_b F^{-1}$ (1 matvec/iter, `cocg_block_atoms >= 1`) |
| `10` | `bicgstab_tree` | Krylov Tree | Prim minimum-spanning-tree block preconditioner + BiCGSTAB |
| `11` | `fgmres_tree` | Krylov Tree | Prim minimum-spanning-tree block preconditioner + restarted FGMRES |
| `12` | `fgmres_pmultigrid` (`pmg`) | Krylov Multigrid | Resonance-aware coarse-$\ell_{\max}$ (`pmg_l_coarse`, `pmg_t_thresh`) DSA / $p$-Multigrid FGMRES |
| `13` | `outward_sweep` (`sweep`) | Stationary Sweep | Outward geometry-grouped domain-block GS/SSOR sweep |
| `14` | `fgmres_sweep` | Krylov Sweep | Outward domain-block sweep preconditioned restarted FGMRES |
| `15` | `renorm_series_omega` | Series Renorm | Arnoldi Ritz-hull optimal relaxation $\omega_{\mathrm{opt}}$ renormalized series (`estimate_pencil_spectral_radius`) |
| `16` | `edgedp_dag` (`dag`) | Path DP | 3D DAG nilpotent Edge-DP splitting (`dag_ordering`, `dag_symmetric_sgs`) |

## Key Solver Features

### `Reflection2D` Direct-Gather `(±1, ±1)` Symmetry Reduction

Enable `SolverConfig(enable_reflection_symmetry=True)` on slabs with exact $x \to -x$ and $y \to -y$ mirror symmetry (such as `cu_001`):

- Verifies exact $(x, y)$ mirror symmetry across atom positions, `atom_lmax`, and `t_diag`.
- Gathers only representative root rows without materializing the full $N \times N$ matrix, projects in $16\;\mathrm{MiB}$ strips onto the 4 parity sectors `((+1,+1), (+1,-1), (-1,+1), (-1,-1))`, solves via LAPACK LU + FP64 iterative refinement, and checks the unreduced residual (`method_used = "Reflection2D"`).
- On asymmetric clusters (such as `cu_111`), falls back transparently to the selected solver with `fallback_reason = "no_2d_reflection_symmetry"`.

### `CBS`: Osnabrugge / `g1opt` Shift, `PW` `GMRES(32)` Rescue & `Auto` Policy

In `SolverConfig(method="cbs")`:

- When standard 1-step `CBS` stalls (e.g., strong low-energy scattering at $35\;\mathrm{eV}$ where $\rho(T G^0) > 1$) and `cbs_use_osnabrugge_shift=True` (default), `solve_cbs_core` builds an $m = 10$ Arnoldi Ritz hull (`omega_arnoldi_m`) on the preconditioned residual operator `PW` to find $\omega_{\mathrm{opt}} \in \mathbb{C}$.
- If $\rho_{\mathrm{opt}} < 0.88$, it executes a complex-shifted `g1opt` series, and if further acceleration is needed, switches seamlessly to minimal-residual restarted **`GMRES(32)`** directly on `PW`.
- `SolverMethod::Auto` intentionally **excludes `CBS`** (and checks `auto_rho_crossover = 0.85` / `0.92` for `FGMRES_P3_Ord2` vs `FGMRES_P2_Core`), preventing automatic runs from stalling or over-allocating FP64 stationary buffers.

### `COCG` Multi-Atom Block (`cocg_block_atoms`) & `SymLDL`

Using the complex-symmetric gauge $\tilde{P}_{lm, l'm'} = (-1)^m \delta_{ll'}\delta_{m,-m'}$, non-magnetic reciprocal $T$-matrices yield $S = A \tilde{P} T = S^T$ and balanced $S_b = T^{-1/2} S T^{-1/2} = S_b^T$.

- **`SymLDL`** enforces `TMatrixSymmetry` (`ReciprocalOrbital` allowed; `ReciprocalKramers` or `None` rejected cleanly), preserves variable-block atom pivot boundaries, and applies FP64 iterative refinement.
- **`COCG`** runs a 4-vector short recurrence (1 matvec per iteration). With `cocg_block_atoms = 1` (default), the exact single-atom unitary square root $F_a$ ($F_a^2 = \tilde{P}_a$) maps diagonal blocks to $I$; with `cocg_block_atoms > 1`, `korringa` constructs spatial multi-atom block symmetric inverse-square-root preconditioners $F_k^{-1}$ via phase-rotated Denman–Beavers iteration.

### Dual-Weighted Residual (`DWR`) Functional Bounds

Set `SolverConfig(compute_dwr_bound=True)` to run an opt-in FP64 adjoint dual solve $A^H z = d$ (using `apply_g0_*(..., transpose=!is_reciprocity, conjugate=True)` with $\overline{t_{\mathrm{diag}}}$). This populates `ErrorCertificate.dwr_functional_bound` ($|z^* r|$) and incorporates it into `total_estimated_bound`.
