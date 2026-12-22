# Taris Interoperability

`korringa` integrates optionally at runtime with [`Taris`](https://github.com/medmo13/Taris) for Dirac–Fock–Slater relativistic single-site $t$-matrices, Hedin–Lundqvist optical self-energies, and $E1$ core-to-continuum radial matrix elements.

## Licensing & Clean Runtime Boundary (`GPL-3.0-or-later`)

- Since `v0.5.0`, both `korringa` and bundled `Taris v0.2.0` (`extern/taris/`, `KORRINGA_BUNDLE_TARIS=ON`) are licensed under **GPL-3.0-or-later**.
- `import korringa` **never** eagerly imports `taris` (staying strictly NumPy-only at import time).
- Interoperability occurs cleanly through duck-typed object inspection, `Cluster.to_taris_dict()`, `taris.korringa_bundle/v1` `.npz` archives, or exported `Taris` directories.

## Loading `Taris` Inputs (`korringa.from_taris()`)

`korringa.from_taris(source, ...)` returns a `(Cluster, PhaseShiftTable)` pair and supports all four `Taris` handoff paths:

=== "In-Memory `TarisResult`"

    ```python
    import korringa as kp
    import taris  # optional GPL-3.0-or-later runtime dependency

    tc = taris.make_fcc_cluster("Cu", lattice_a=3.615, radius_angstrom=5.0, core_hole_label="2p")
    calc = taris.Calculator(spectroscopy="PED", xc="hl", relativity="sr")
    t_res = calc.calculate(tc, kinetic_energy=[150.0, 300.0], level="2p")

    # Option 1: from TarisResult directly (uses t_res.cluster when present)
    cluster, phases = kp.from_taris(t_res)

    # Option 2: explicit (TarisCluster, TarisResult) tuple
    cluster, phases = kp.from_taris((tc, t_res))

    res = kp.polar_scan(cluster, ke_eV=150.0, external_phases=phases)
    ```

=== "`.npz` Bundle (`taris.korringa_bundle/v1`)"

    ```python
    import korringa as kp

    # Exported in Taris via: t_res.export_korringa("cu_bundle.npz")
    cluster, phases = kp.from_taris("cu_bundle.npz")
    res = kp.polar_scan(cluster, ke_eV=150.0, external_phases=phases)
    ```

=== "Exported Directory"

    ```python
    import korringa as kp

    cluster = kp.cu_111(radius=5.0, core_level="2p")
    # Exported in Taris via t_res.export_edac("out_edac/") or t_res.export_msspec("out_msspec/")
    cluster, phases = kp.from_taris("out_edac/", cluster=cluster)
    ```

You can also pass a `TarisResult` directly to `Simulation(..., external_phases=t_res)` or `polar_scan(..., external_phases=t_res)`; `korringa` converts and energy-matches it automatically.

## `Cluster.from_taris()` and `Cluster.to_taris_dict()`

- `Cluster.from_taris(taris_cluster, ...)` builds a `korringa.Cluster` from any duck-typed `taris.Cluster`, round-tripping `z_surf_angstrom`, `temperature_K`, `debye_temp_K`, `r_mt_angstrom`, `core_hole_labels`, and `metadata`.
- `Cluster.to_taris_dict()` serializes a `korringa.Cluster` into `taris.Cluster(...)` keyword arguments with zero `taris` import.
- `Cluster.to_taris()` lazily imports `taris` to construct a `taris.Cluster`.

## Convention, Gauge & Unit Contract

`load_taris_bundle()` and `load_taris_scattering_inputs()` enforce strict physical and numerical invariants:

1. **Bundle Validation (`allow_pickle=False`):** Validates `schema_version == "taris.korringa_bundle/v1"`, `wave_convention == "exp(+i*k*r)"`, finite required scalars, `NaN`-only optional scalars (rejecting `±inf`), and exact array shapes.
2. **T-Matrix Convention Guard (`t_convention`):** Accepts `"korringa"`, `"edac"`, `"taris_kkr"`, or `"kkr"` **only when accompanied by `t_units == "Angstrom"`**. Ambiguous bare `"kkr"` without explicit units is rejected with `ValueError`.
3. **Relativistic $\tilde{k}$ & Inner Potential:** Preserves `Taris`'s relativistic complex `k_tilde_angstrom` ($\mathrm{\AA}^{-1}$) and per-energy `v0_snell_ev` directly, setting `v_mt0_eV = 0.0` so `V_MT0` is never double-subtracted (the raw `v_mt0_ev` is preserved in `metadata["v_mt0_ev_raw"]`).
4. **Dipole Radial Integrals (`e1`, `e1_so`):** Both `e1` and spin–orbit `e1_so` are ingested in $\mathrm{Bohr}^{5/2}$ (`e1[:, 0]` $\to \ell_0 - 1$ as `radial_dipole_minus`, `e1[:, 1]` $\to \ell_0 + 1$ as `radial_dipole_plus`), propagating `has_radial` (`False` disables `EdgeDP` cleanly with a clear error).
5. **Spin–Orbit Channels (`spin_channel`):** Selecting `spin_channel="minus"` uses `delta_minus` / `t_minus` and `e1_so`, automatically falling back to scalar `plus` for the $s$-wave ($\ell = 0$) channel when needed and warning if `e1_so[:, 0] == 0` for $2p \to s$.
6. **Symmetry Metadata:** Propagates `tmatrix_symmetry` (`Auto = -1`, `None = 0`, `ReciprocalOrbital = 1`, `ReciprocalKramers = 2`) into `TMatrixTable`, preventing invalid `SymLDL` / `COCG` application on Kramers or non-reciprocal tables.
