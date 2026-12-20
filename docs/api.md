# Python & CLI Reference

## Package Metadata & Diagnostics (`korringa`)

- `korringa.__version__` / `korringa.version() -> str` — Version string (`"0.1.7"`, queried from compiled `_korringa` when loaded).
- `korringa.is_compiled() -> bool` — Returns `True` if `_korringa` C++/CUDA extension is loaded.
- `korringa.cpu_info() -> dict` — OpenMP threads and runtime SIMD ISA (`AVX2+FMA`, `AVX-512`, `SSE4.2`).
- `korringa.gpu_info() -> dict` — CUDA compilation/availability status and VRAM free/used/total in MiB.
- `korringa.backend_info() -> dict` — Combined CPU, GPU, and host RSS telemetry.
- `korringa.trim_workspace_pool() -> None` — Frees cached GPU/pinned workspace slabs (no-op on CPU builds).
- `korringa.selftest()` / `korringa.math_special_selftest()` — Runs C++ special-functions self-test ($Y_{\ell m}$, $h_\ell^{(1)}$, Wigner-$d$, Gaunt).

## Cluster, Structure & Slab Builders

- `Cluster(...)`, `Species(...)`, `Emitter(...)`, `EmitterGroup(...)`, `Structure(...)` (`python/korringa/crystal.py`)
  - I/O & bridges: `Cluster.from_xyz`, `Cluster.from_poscar`, `Cluster.from_cif`, `Cluster.from_ase`, `Cluster.to_ase`, `Cluster.from_taris`, `Cluster.to_taris_dict`, `Cluster.to_taris`.
  - Surface presets: `cu_111`, `cu_001`, `ag_111`, `w_110`, `si_001`, `mgo_001`, and general `build_surface_cluster(...)`.
- Slab carving, IMFP & convergence (`python/korringa/slab.py`):
  - `tpp2m_imfp_A(kinetic_energy_eV, ...)` — TPP-2M empirical IMFP in $\mathrm{\AA}$.
  - `recommend_cluster_dimensions(...) -> SlabDimensions`, `discover_depth_emitters(...)`, `SlabCarver`, `carve_slab(...)`.
  - `check_slab_convergence(...) -> SlabConvergenceResult` (`SlabConvergenceStep`, fixed `z_surf_A`, pole-free `pendry_rp`).
  - Domain symmetry matrices: `domain_matrices(symmetry)` (`"C3v"`, `"C4v"`, `"C2v"`, `"Si(001)-2x1"`), `symmetry_rotations_c3v`, `symmetry_rotations_c4v`, `symmetry_rotations_c2v`, `symmetry_rotations_si001_2x1`, `apply_domain_average_python`.
- DFT & LCAO helpers:
  - `DftGrid`, `read_cube`, `read_vasp_locpot`, `build_synthetic_dft_slab`, `write_cube_file` (`dft_io.py`).
  - `OrbitalTerm`, `MolecularOrbital` (`sigma_dimer`, `pi_orbital`, `from_lcao`) (`orbitals.py`).
- Frozen-phonon thermal MC: `MonteCarloThermalConfig`, `MonteCarloThermalResult`, `sample_atomic_displacements`, `run_mc_frozen_phonon` (`thermal_mc.py`).

## Configuration & Simulation (`korringa.config`, `korringa`)

- `KorringaConfig` (`schema_version = "korringa.config/v0.1.7"`, backward-compatible with `v0.1.4`–`v0.1.6`):
  - Nested dataclasses: `PotentialConfig`, `PropagatorConfig`, `FmmConfig`, `SolverConfig`, `PostConfig`.
  - Methods: `.validate()`, `.as_dict()`, `.from_dict()`, `.to_json(path=None)` (`pathlib.Path`-safe), `.from_json(source)`.
  - Presets: `for_ped`, `for_xpd`, `for_phd`, `for_leed`, `for_arpefs`, `for_haxpes`.
- Simulation drivers & propagator handle:
  - `Simulation(cluster, ...)` with `.run(...)`, `.polar_scan(...)`, `.stereographic_scan(...)`, `.energy_scan(...)`, `.build_propagator(...)`.
  - Functional wrappers: `simulate(...)`, `polar_scan(...)`, `stereographic_scan(...)`, `energy_scan(...)`.
  - `Propagator` & `build_propagator(...)` — matrix-free `.apply_g0(...)`, `.t_diag(...)`, and lazy SciPy `.as_linear_operator(...)`.
  - `list_solvers()` / `SOLVER_CATALOG` — metadata for all 17 solvers (`0..16`).
  - `compute_adjoint_gradients(...)` — exact $\partial\mathcal{L}/\partial \mathbf{R}_a$ (requires `SolverConfig.tol <= 1e-8`).
- `SimulationResult` & `ErrorCertificate`:
  - Arrays: `energies_eV`, `theta_deg`, `phi_deg`, `intensity`, `intensity_direct`, `chi`, `per_emitter_intensity`, `detector_amps`.
  - Telemetry properties: `requested_method`, `method_used`, `device_used`, `precision_used`, `fallback_reason`, `formulation_used`, `propagator_used`, `simd_isa_used`, `preconditioner_ms`, `propagator_build_ms`, `fmm_build_ms`, `solve_ms`, `post_ms`, `total_ms`, `iterations`, `final_rel_residual`, `estimated_spectral_radius`, `host_rss_mib`, `gpu_vram_mib`, `certificate`, `dwr_functional_bound`.
  - Exporters: `.to_json()`, `.to_csv()`, `.to_npz()` (`schema_version = "korringa.result/v1"`), `.save()`, `.plot()` (lazy `matplotlib`).

## Legacy & Taris I/O (`korringa.io_legacy`)

- `from_taris(...)`, `load_taris_bundle(...)`, `load_taris_scattering_inputs(...)`, `taris_cluster_to_korringa`, `korringa_cluster_to_taris`.
- Legacy converters & loaders: `tmatrix_to_delta_l`, `delta_l_to_tmatrix`, `build_phase_table_from_tmatrix`, `load_phagen_scattering_inputs`, `load_edac_scattering_inputs`, `load_mscd_scattering_inputs`, plus `generate_*` / `parse_*` / `write_*` helpers for MsSpec/PHAGEN, EDAC, and MSCD.

## Accuracy & Analytic Metrics (`korringa.metrics`)

- Pole-free Pendry metrics: `pendry_rp`, `pendry_rp_2d`, `r_chi`.
- Standard metrics & normalizers: `normalize_intensity`, `compute_chi`, `pendry_r_factor`, `pendry_r_factor_2d`, `r1_factor`, `r2_factor`, `nrmse`, `pearson_r`, `compare_patterns`.

## CLI (`korringa` / `python3 -m korringa`)

| Command | Flags & Purpose |
|---|---|
| `korringa version` | Print version (`--json` for `{ "version", "compiled" }`) |
| `korringa info` | Show compiled extension, SIMD ISA, threads, and CUDA VRAM (`--json` default, `--text` for plain summary) |
| `korringa selftest` | Run C++/CUDA special-functions self-test |
| `korringa template` | Print or write (`-o config.json`) a starter JSON config |
| `korringa run <config.json>` | Execute a JSON config (`--device`, `--formulation`, `--propagator`, `--method`, `-o/--output`, `-q/--quiet`) |
