"""NOMAD Metainfo schema, archive builder, multi-format parser, bundle packager, and REST client.

Runtime invariant: importing this module stays strictly stdlib + NumPy only.
`h5py` and `urllib.*` are imported lazily inside functions.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping
import zipfile

import numpy as np

from .hdf5 import (
    _extract_certificates,
    _extract_timings,
    _json_safe,
    _korringa_version,
    _require_h5py,
    _result_get,
    _summarize_telemetry,
    _to_mapping,
    load_result_hdf5,
)

NOMAD_SCHEMA_VERSION = "korringa.nomad/v1"
NOMAD_SCHEMA_FILENAME = "korringa.schema.archive.yaml"
NOMAD_PROD_API = "https://nomad-lab.eu/prod/v1/api/v1"
NOMAD_TEST_API = "https://nomad-lab.eu/prod/v1/test/api/v1"
DEFAULT_SCHEMA_REF = f"../upload/raw/{NOMAD_SCHEMA_FILENAME}#KorringaCalculation"

_REPRODUCIBLE_ZIP_DT = (2020, 1, 1, 0, 0, 0)

_SCHEMA_YAML = """definitions:
  name: 'Korringa KKR Multiple-Scattering Photoelectron Diffraction Schema'
  description: >
    NOMAD Metainfo schema for Korringa photoelectron diffraction (PED/XPD/PhD)
    calculations, including cluster geometry, emitter configuration, potential
    and phase-shift provenance (including Taris bundle metadata and t-matrix
    convention), propagator/solver/barrier execution settings, diffraction
    observables (I, I0, chi), Pendry/R-factor validation metrics, and stage
    timings and GPU VRAM telemetry.
  sections:
    KorringaCluster:
      description: 'Cluster atomic geometry, species metadata, and photoemitter definition.'
      quantities:
        formula:
          type: str
          description: 'Cluster chemical stoichiometry.'
        n_atoms:
          type: int
          description: 'Total number of atomic sites in the cluster.'
        symbols:
          type: str
          shape: ['*']
          description: 'Chemical symbol for each cluster site.'
        species:
          type: str
          shape: ['*']
          description: 'Unique species descriptors serialized as JSON strings.'
        atomic_numbers:
          type: np.int32
          shape: ['*']
          description: 'Atomic number Z per cluster site when available.'
        positions_angstrom:
          type: np.float64
          shape: ['*', 3]
          unit: angstrom
          description: 'Cartesian coordinates of cluster atoms.'
        emitter_index:
          type: int
          description: 'Zero-based primary emitting atom index.'
        emitter_indices:
          type: int
          shape: ['*']
          description: 'Zero-based indices for multi-emitter incoherent sums.'
        emitter_weights:
          type: np.float64
          shape: ['*']
          description: 'Relative weights for multi-emitter incoherent sums.'
        core_n:
          type: int
          description: 'Principal quantum number n of the emitting core level.'
        core_l:
          type: int
          description: 'Orbital quantum number l of the emitting core level.'
        core_j:
          type: np.float64
          description: 'Total angular momentum j of the emitting core level.'
        screening:
          type: str
          description: 'Core-hole screening model (neutral, z_plus_1, slater_transition).'
        z_surf_angstrom:
          type: np.float64
          unit: angstrom
          description: 'Surface plane z coordinate.'
        V0_eV:
          type: np.float64
          unit: eV
          description: 'Inner potential step V0.'
        temperature_K:
          type: np.float64
          unit: K
          description: 'Sample temperature.'
        debye_temp_K:
          type: np.float64
          unit: K
          description: 'Debye temperature for thermal scattering damping.'
        l_max:
          type: int
          description: 'Maximum orbital angular momentum cutoff.'
        cluster_json:
          type: str
          description: 'Complete serialized Korringa cluster dictionary.'

    KorringaPotentialProvenance:
      description: 'Muffin-tin potential and scattering phase-shift provenance.'
      quantities:
        potential_source:
          type: str
          description: 'Origin of potentials/phase shifts (builtin, taris, external_file).'
        taris_bundle_id:
          type: str
          description: 'Optional Taris potential/phase-shift bundle identifier.'
        taris_version:
          type: str
          description: 'Optional Taris release version used to generate single-site data.'
        taris_schema:
          type: str
          description: 'Optional Taris schema version string.'
        taris_hdf5_sha256:
          type: str
          description: 'Optional SHA-256 digest of the source Taris HDF5 bundle.'
        xc_model:
          type: str
          description: 'Exchange-correlation / optical potential model.'
        mt_rule:
          type: str
          description: 'Muffin-tin sphere radius determination rule.'
        imfp_model:
          type: str
          description: 'Inelastic mean free path damping model.'
        v0_model:
          type: str
          description: 'Inner-potential energy-dependence model.'
        emitter_screening:
          type: str
          description: 'Core-hole screening approximation applied to the emitter.'
        t_convention:
          type: str
          description: 'Single-site t-matrix sign and normalization convention.'
        scalar_relativistic:
          type: bool
          description: 'Whether scalar-relativistic radial equations were used.'
        thermal_model:
          type: str
          description: 'Thermal/Debye-Waller damping model.'
        provenance_json:
          type: str
          description: 'Full serialized provenance metadata dictionary.'

    KorringaRunSettings:
      description: 'Propagator, multiple-scattering solver, barrier, precision, and device settings.'
      quantities:
        propagator_mode:
          type: str
          description: 'Green-function propagator kernel (auto, pair_rtr, shell_gemm, fmm_octree, edge_dp).'
        propagator_precision:
          type: str
          description: 'Arithmetic precision tier for propagator construction.'
        propagator_device:
          type: str
          description: 'Target compute device for propagator construction.'
        solver_formulation:
          type: str
          description: 'Multiple-scattering formulation (auto, forward, reciprocity).'
        solver_method:
          type: str
          description: 'Linear solver backend (auto, dense_lu, fgmres_p3_ord2, cbs, etc.).'
        solver_device:
          type: str
          description: 'Target compute device for solver execution.'
        solver_precision:
          type: str
          description: 'Arithmetic precision tier for solver execution.'
        solver_tol:
          type: np.float64
          description: 'Target relative residual tolerance.'
        gmres_restart:
          type: int
          description: 'Krylov restart dimension.'
        max_iters:
          type: int
          description: 'Maximum solver iteration count.'
        barrier_model:
          type: str
          description: 'Surface potential barrier transmission model.'
        pol_mode:
          type: str
          description: 'Photon polarization geometry mode.'
        fixed_crystal:
          type: bool
          description: 'Whether crystal orientation is fixed in the lab frame.'
        apply_snell_jacobian:
          type: bool
          description: 'Whether Snell solid-angle refraction Jacobian is applied.'
        cone_sigma_deg:
          type: np.float64
          description: 'Detector acceptance cone Gaussian width in degrees.'
        fmm_leaf_max_atoms:
          type: int
          description: 'Maximum atoms per FMM octree leaf node.'
        fmm_multipole_order:
          type: int
          description: 'FMM multipole expansion truncation order.'
        fmm_mac_theta:
          type: np.float64
          description: 'FMM multipole acceptance criterion threshold.'
        config_json:
          type: str
          description: 'Complete serialized KorringaConfig JSON snapshot.'

    KorringaScanData:
      description: 'Scan coordinate axes and photoelectron diffraction observables (I, I0, chi).'
      quantities:
        scan_type:
          type: str
          description: 'Scan geometry type (polar, azimuthal, energy, stereographic, custom).'
        grid_shape:
          type: int
          shape: ['*']
          description: 'Shape of the diffraction observable grid.'
        energies_eV:
          type: np.float64
          shape: ['*']
          unit: eV
          description: 'Kinetic energy scan axis.'
        theta_deg:
          type: np.float64
          description: 'Polar emission angle coordinates in degrees (JSON array string if multidimensional).'
        phi_deg:
          type: np.float64
          description: 'Azimuthal emission angle coordinates in degrees (JSON array string if multidimensional).'
        intensity_json:
          type: str
          description: 'Total photoelectron diffraction intensity I encoded as JSON array.'
        i0_json:
          type: str
          description: 'Direct (unscattered) intensity I0 encoded as JSON array.'
        chi_json:
          type: str
          description: 'Normalized modulation function chi = (I - I0) / I0 encoded as JSON array.'
        intensity_1d:
          type: np.float64
          shape: ['*']
          description: 'Flattened total intensity I for quick plotting.'
        i0_1d:
          type: np.float64
          shape: ['*']
          description: 'Flattened direct intensity I0 for quick plotting.'
        chi_1d:
          type: np.float64
          shape: ['*']
          description: 'Flattened modulation function chi for quick plotting.'

    KorringaValidationMetrics:
      description: 'R-factor and statistical agreement metrics against reference or experiment.'
      quantities:
        pendry_rp:
          type: np.float64
          description: 'Pendry reliability factor R_P.'
        RR:
          type: np.float64
          description: 'Pendry statistical error bar / variance ratio RR.'
        r1:
          type: np.float64
          description: 'Normalized L1 residual factor R_1.'
        r2:
          type: np.float64
          description: 'Normalized L2 residual factor R_2.'
        nrmse:
          type: np.float64
          description: 'Normalized root-mean-square error.'
        pearson_r:
          type: np.float64
          description: 'Pearson correlation coefficient.'
        r_chi:
          type: np.float64
          description: 'Modulation-function reliability factor R_chi.'
        max_rel_diff:
          type: np.float64
          description: 'Maximum normalized pointwise difference.'
        vi_eV:
          type: np.float64
          unit: eV
          description: 'Imaginary inner potential broadening V_0i used in Pendry R_P.'
        reference_source:
          type: str
          description: 'Identifier for the reference calculation or experimental dataset.'
        metrics_json:
          type: str
          description: 'Full serialized validation metrics dictionary.'

    KorringaTelemetry:
      description: 'Per-stage runtime timings, convergence stats, and host/GPU memory telemetry.'
      quantities:
        total_ms:
          type: np.float64
          description: 'Total wall-clock runtime across energy points (ms).'
        solve_ms:
          type: np.float64
          description: 'Linear solve stage runtime (ms).'
        propagator_build_ms:
          type: np.float64
          description: 'Propagator G^0 construction runtime (ms).'
        fmm_build_ms:
          type: np.float64
          description: 'FMM octree and translation build runtime (ms).'
        preconditioner_ms:
          type: np.float64
          description: 'Preconditioner setup runtime (ms).'
        post_ms:
          type: np.float64
          description: 'Detector projection and barrier post-processing runtime (ms).'
        host_rss_mib:
          type: np.float64
          description: 'Peak host process resident set size (MiB).'
        gpu_vram_mib:
          type: np.float64
          description: 'Peak GPU VRAM usage (MiB).'
        iterations:
          type: int
          description: 'Total solver iteration count.'
        device_used:
          type: str
          description: 'Actual compute device executed.'
        precision_used:
          type: str
          description: 'Actual precision tier executed.'
        method_used:
          type: str
          description: 'Actual solver method executed.'
        propagator_used:
          type: str
          description: 'Actual propagator kernel executed.'
        formulation_used:
          type: str
          description: 'Actual scattering formulation executed.'
        simd_isa_used:
          type: str
          description: 'CPU SIMD instruction set used.'
        final_rel_residual:
          type: np.float64
          description: 'Final relative Krylov/linear residual.'
        estimated_spectral_radius:
          type: np.float64
          description: 'Estimated spectral radius of the scattering operator.'
        dwr_functional_bound:
          type: np.float64
          description: 'Dual-weighted residual (DWR) functional error bound.'
        fallback_reason:
          type: str
          description: 'Reason for any automatic solver/device fallback.'
        timings_json:
          type: str
          description: 'Full per-energy timing records serialized as JSON.'
        certificates_json:
          type: str
          description: 'Full per-energy error certificates serialized as JSON.'

    KorringaCalculation:
      base_sections:
        - nomad.datamodel.data.EntryData
        - nomad.datamodel.metainfo.plot.PlotSection
      description: 'Complete FAIR Korringa multiple-scattering PED calculation entry.'
      quantities:
        schema_version:
          type: str
          default: 'korringa.nomad/v1'
        program_name:
          type: str
          default: 'korringa'
        program_version:
          type: str
          description: 'Korringa version string.'
        created_utc:
          type: str
          description: 'ISO-8601 UTC timestamp of archive export.'
        entry_name:
          type: str
          description: 'Identifier for this calculation entry.'
        hdf5_file:
          type: str
          description: 'Relative path to companion NeXus-style HDF5 archive.'
          m_annotations:
            eln:
              component: FileEditQuantity
            browser:
              adaptor: RawFileAdaptor
        metadata_json:
          type: str
          description: 'Additional free-form metadata serialized as JSON.'
      sub_sections:
        cluster:
          section: KorringaCluster
        potential_provenance:
          section: KorringaPotentialProvenance
        settings:
          section: KorringaRunSettings
        scan_data:
          section: KorringaScanData
        validation:
          section: KorringaValidationMetrics
        telemetry:
          section: KorringaTelemetry
      m_annotations:
        plotly_graph_object:
          - data:
              - y: '#scan_data/chi_1d'
                type: scatter
                mode: lines
                name: 'chi'
            layout:
              title:
                text: 'Photoelectron Diffraction Modulation chi'
              xaxis:
                title:
                  text: 'Scan Point Index'
              yaxis:
                title:
                  text: 'chi = (I - I0) / I0'
            label: 'Diffraction modulation chi'
            index: 0
            open: true
          - data:
              - y: '#scan_data/intensity_1d'
                type: scatter
                mode: lines
                name: 'I'
              - y: '#scan_data/i0_1d'
                type: scatter
                mode: lines
                name: 'I0'
            layout:
              title:
                text: 'Photoelectron Diffraction Intensity I and Direct I0'
              xaxis:
                title:
                  text: 'Scan Point Index'
              yaxis:
                title:
                  text: 'Intensity (arb. units)'
            label: 'Intensity I / I0'
            index: 1
            open: false
"""


def generate_nomad_schema_yaml(path: str | Path | None = None) -> str:
    """Return the NOMAD Metainfo YAML schema (`korringa.schema.archive.yaml`).

    When ``path`` is supplied, writes the schema to disk atomically (creating
    parent directories if needed) and returns the YAML text.
    """
    text = _SCHEMA_YAML
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def _strict_json_sanitize(obj: Any) -> Any:
    """Convert any JSON-like value so `json.dumps(..., allow_nan=False)` succeeds."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (complex, np.complexfloating)):
        re_val, im_val = float(obj.real), float(obj.imag)
        return {
            "real": re_val if np.isfinite(re_val) else None,
            "imag": im_val if np.isfinite(im_val) else None,
        }
    if isinstance(obj, np.ndarray):
        return _strict_json_sanitize(_json_safe(obj))
    if isinstance(obj, Mapping):
        return {str(k): _strict_json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strict_json_sanitize(v) for v in obj]
    return _strict_json_sanitize(_json_safe(obj))


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _clean_1d(arr: np.ndarray) -> list[float | None]:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    return [float(x) if np.isfinite(x) else None for x in flat]


def _cluster_formula(symbols: Iterable[str]) -> str:
    counts = Counter(str(s) for s in symbols)
    return "".join(f"{sym}{n}" if n > 1 else sym for sym, n in sorted(counts.items()))


def _build_cluster_section(cluster_dict: Mapping[str, Any] | None) -> dict[str, Any]:
    if not cluster_dict:
        return {"n_atoms": 0, "symbols": [], "cluster_json": "null"}

    symbols = [str(s) for s in (cluster_dict.get("symbols") or [])]
    pos_raw = cluster_dict.get("positions", cluster_dict.get("positions_angstrom"))
    pos_list: list[list[float | None]] = []
    if pos_raw is not None:
        pos_arr = np.asarray(pos_raw, dtype=np.float64)
        if pos_arr.ndim == 2 and pos_arr.shape[1] == 3:
            pos_list = _strict_json_sanitize(pos_arr.tolist())
    n_atoms = len(symbols) if symbols else len(pos_list)

    sec: dict[str, Any] = {
        "formula": _cluster_formula(symbols) if symbols else "",
        "n_atoms": int(n_atoms),
        "symbols": symbols,
        "cluster_json": json.dumps(
            _strict_json_sanitize(dict(cluster_dict)), sort_keys=True, allow_nan=False
        ),
    }
    if pos_list:
        sec["positions_angstrom"] = pos_list

    species = cluster_dict.get("species")
    if isinstance(species, (list, tuple)):
        sec["species"] = [
            json.dumps(_strict_json_sanitize(sp), sort_keys=True, allow_nan=False) for sp in species
        ]
    z_raw = cluster_dict.get("atomic_numbers")
    if z_raw is not None:
        sec["atomic_numbers"] = [int(z) for z in z_raw]

    if "emitter_index" in cluster_dict and cluster_dict["emitter_index"] is not None:
        sec["emitter_index"] = int(cluster_dict["emitter_index"])

    emitter = cluster_dict.get("emitter")
    if isinstance(emitter, Mapping):
        if "emitter_index" not in sec and emitter.get("atom_index") is not None:
            sec["emitter_index"] = int(emitter["atom_index"])
        if emitter.get("emitter_indices") is not None:
            sec["emitter_indices"] = [int(i) for i in emitter["emitter_indices"]]
        if emitter.get("emitter_weights") is not None:
            sec["emitter_weights"] = [_clean_float(w) for w in emitter["emitter_weights"]]
        if emitter.get("n_core") is not None:
            sec["core_n"] = int(emitter["n_core"])
        if emitter.get("l_core") is not None:
            sec["core_l"] = int(emitter["l_core"])
        if emitter.get("j_core") is not None:
            sec["core_j"] = _clean_float(emitter["j_core"])
        if emitter.get("screening") is not None:
            sec["screening"] = str(emitter["screening"])

    for src_key, dst_key in (
        ("z_surf", "z_surf_angstrom"),
        ("z_surf_angstrom", "z_surf_angstrom"),
        ("V0_eV", "V0_eV"),
        ("temperature_K", "temperature_K"),
        ("debye_temp_K", "debye_temp_K"),
    ):
        if src_key in cluster_dict and cluster_dict[src_key] is not None:
            val = _clean_float(cluster_dict[src_key])
            if val is not None:
                sec[dst_key] = val

    if cluster_dict.get("l_max") is not None:
        sec["l_max"] = int(cluster_dict["l_max"])

    return sec


def _build_provenance_section(
    cfg_dict: Mapping[str, Any] | None,
    cluster_dict: Mapping[str, Any] | None,
    merged_meta: Mapping[str, Any],
) -> dict[str, Any]:
    pot = cfg_dict.get("potential", {}) if isinstance(cfg_dict, Mapping) else {}
    if not isinstance(pot, Mapping):
        pot = {}
    cfg_meta = cfg_dict.get("metadata", {}) if isinstance(cfg_dict, Mapping) else {}
    if not isinstance(cfg_meta, Mapping):
        cfg_meta = {}
    cl_meta = cluster_dict.get("metadata", {}) if isinstance(cluster_dict, Mapping) else {}
    if not isinstance(cl_meta, Mapping):
        cl_meta = {}

    def _lookup(*keys: str) -> Any:
        for src in (merged_meta, cfg_meta, cl_meta, pot):
            for key in keys:
                if key in src and src[key] is not None:
                    return src[key]
        return None

    taris_raw = _lookup("taris_bundle", "taris", "taris_provenance")
    taris_dict = taris_raw if isinstance(taris_raw, Mapping) else {}

    sec: dict[str, Any] = {}
    pot_source = _lookup("potential_source", "phase_source")
    if pot_source is None and taris_dict:
        pot_source = "taris"
    if pot_source is not None:
        sec["potential_source"] = str(pot_source)

    taris_bundle_id = _lookup("taris_bundle_id") or taris_dict.get("bundle_id") or taris_dict.get("name")
    if taris_bundle_id is not None:
        sec["taris_bundle_id"] = str(taris_bundle_id)
    taris_ver = _lookup("taris_version") or taris_dict.get("version") or taris_dict.get("taris_version")
    if taris_ver is not None:
        sec["taris_version"] = str(taris_ver)
    taris_schema = _lookup("taris_schema") or taris_dict.get("schema") or taris_dict.get("schema_version")
    if taris_schema is not None:
        sec["taris_schema"] = str(taris_schema)
    taris_sha = _lookup("taris_hdf5_sha256") or taris_dict.get("sha256") or taris_dict.get("hdf5_sha256")
    if taris_sha is not None:
        sec["taris_hdf5_sha256"] = str(taris_sha)

    for key in ("xc_model", "mt_rule", "imfp_model", "v0_model", "emitter_screening", "thermal_model"):
        val = _lookup(key)
        if val is not None:
            sec[key] = str(val)

    sr = _lookup("scalar_relativistic")
    if sr is not None:
        sec["scalar_relativistic"] = bool(sr)

    t_conv = _lookup("t_convention", "tmat_convention") or taris_dict.get("t_convention")
    if t_conv is not None:
        sec["t_convention"] = str(t_conv)

    prov_payload: dict[str, Any] = {k: v for k, v in sec.items()}
    if taris_dict:
        prov_payload["taris_bundle"] = _strict_json_sanitize(dict(taris_dict))
    sec["provenance_json"] = json.dumps(_strict_json_sanitize(prov_payload), sort_keys=True, allow_nan=False)
    return sec


def _build_settings_section(cfg_dict: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(cfg_dict, Mapping):
        return {"config_json": "null"}

    prop_raw = cfg_dict.get("propagator")
    prop: Mapping[str, Any] = prop_raw if isinstance(prop_raw, Mapping) else {}
    solv_raw = cfg_dict.get("solver")
    solv: Mapping[str, Any] = solv_raw if isinstance(solv_raw, Mapping) else {}
    post_raw = cfg_dict.get("post")
    post: Mapping[str, Any] = post_raw if isinstance(post_raw, Mapping) else {}
    fmm_raw = cfg_dict.get("fmm")
    fmm: Mapping[str, Any] = fmm_raw if isinstance(fmm_raw, Mapping) else {}

    sec: dict[str, Any] = {
        "config_json": json.dumps(_strict_json_sanitize(dict(cfg_dict)), sort_keys=True, allow_nan=False),
    }
    str_map = [
        (prop, "mode", "propagator_mode"),
        (prop, "precision", "propagator_precision"),
        (prop, "device", "propagator_device"),
        (solv, "formulation", "solver_formulation"),
        (solv, "method", "solver_method"),
        (solv, "device", "solver_device"),
        (solv, "precision", "solver_precision"),
        (post, "barrier_model", "barrier_model"),
        (post, "pol_mode", "pol_mode"),
    ]
    for src, skey, dkey in str_map:
        if skey in src and src[skey] is not None:
            sec[dkey] = str(src[skey])

    num_map = [
        (solv, "tol", "solver_tol", float),
        (solv, "gmres_restart", "gmres_restart", int),
        (solv, "max_iters", "max_iters", int),
        (post, "cone_sigma_deg", "cone_sigma_deg", float),
        (fmm, "leaf_max_atoms", "fmm_leaf_max_atoms", int),
        (fmm, "multipole_order", "fmm_multipole_order", int),
        (fmm, "mac_theta", "fmm_mac_theta", float),
    ]
    for src, skey, dkey, cast in num_map:
        if skey in src and src[skey] is not None:
            val = int(src[skey]) if cast is int else _clean_float(src[skey])
            if val is not None:
                sec[dkey] = val

    for skey, dkey in (("fixed_crystal", "fixed_crystal"), ("apply_snell_jacobian", "apply_snell_jacobian")):
        if skey in post and post[skey] is not None:
            sec[dkey] = bool(post[skey])

    return sec


def _build_validation_section(r_factors: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not r_factors:
        return None
    rf = _strict_json_sanitize(dict(r_factors))
    sec: dict[str, Any] = {
        "metrics_json": json.dumps(rf, sort_keys=True, allow_nan=False),
    }

    aliases: list[tuple[tuple[str, ...], str]] = [
        (("pendry_rp", "r_pendry", "R_P", "rp"), "pendry_rp"),
        (("RR", "rr", "rr_factor", "pendry_rr"), "RR"),
        (("r1", "R1"), "r1"),
        (("r2", "R2"), "r2"),
        (("nrmse",), "nrmse"),
        (("pearson_r",), "pearson_r"),
        (("r_chi",), "r_chi"),
        (("max_rel_diff",), "max_rel_diff"),
        (("vi_eV", "vi"), "vi_eV"),
    ]
    for src_keys, dst_key in aliases:
        for sk in src_keys:
            if sk in rf and rf[sk] is not None:
                val = _clean_float(rf[sk])
                if val is not None:
                    sec[dst_key] = val
                    break

    ref_src = rf.get("reference_source") or rf.get("reference")
    if ref_src is not None:
        sec["reference_source"] = str(ref_src)
    return sec


def build_nomad_archive(
    result: Any,
    *,
    cluster: Any = None,
    config: Any = None,
    metadata: Mapping[str, Any] | None = None,
    r_factors: Mapping[str, Any] | None = None,
    entry_name: str = "entry",
    schema_ref: str = DEFAULT_SCHEMA_REF,
    hdf5_filename: str | None = None,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Build a strict RFC 8259 JSON-serializable NOMAD archive dict for a `korringa` run."""
    energies_eV = np.asarray(_result_get(result, "energies_eV"), dtype=np.float64).ravel()
    theta_deg = np.asarray(_result_get(result, "theta_deg"), dtype=np.float64)
    phi_deg = np.asarray(_result_get(result, "phi_deg"), dtype=np.float64)
    intensity = np.asarray(_result_get(result, "intensity"), dtype=np.float64)

    i0_raw = _result_get(result, "intensity_direct", None)
    if i0_raw is None:
        i0_raw = _result_get(result, "i0", None)
    if i0_raw is None:
        raise ValueError("Result must provide `intensity_direct` or `i0`.")
    i0 = np.asarray(i0_raw, dtype=np.float64)

    chi_raw = _result_get(result, "chi", None)
    if chi_raw is None:
        valid = np.isfinite(i0) & (np.abs(i0) > 1e-30)
        chi = np.zeros_like(intensity, dtype=np.float64)
        np.divide(intensity - i0, i0, out=chi, where=valid)
    else:
        chi = np.asarray(chi_raw, dtype=np.float64)

    scan_type = str(_result_get(result, "scan_type", "unknown"))
    grid_shape_raw = _result_get(result, "grid_shape", None)
    grid_shape = [int(s) for s in (grid_shape_raw if grid_shape_raw is not None else intensity.shape)]

    if cluster is None and isinstance(result, Mapping):
        cluster = result.get("cluster")
    if config is None and isinstance(result, Mapping):
        config = result.get("config")
    if r_factors is None and isinstance(result, Mapping) and isinstance(result.get("r_factors"), Mapping):
        r_factors = result["r_factors"]

    cluster_dict = _to_mapping(cluster)
    cfg_dict = _to_mapping(config)

    res_meta = _result_get(result, "metadata", None)
    merged_meta: dict[str, Any] = {}
    if isinstance(res_meta, Mapping):
        merged_meta.update(_strict_json_sanitize(dict(res_meta)))
    if metadata is not None:
        merged_meta.update(_strict_json_sanitize(dict(metadata)))
    if r_factors is None and isinstance(merged_meta.get("r_factors"), Mapping):
        r_factors = merged_meta["r_factors"]

    timings = _strict_json_sanitize(_extract_timings(result))
    certificates = _strict_json_sanitize(_extract_certificates(result))
    tel_summary = _strict_json_sanitize(_summarize_telemetry(timings, certificates))
    tel_summary["timings_json"] = json.dumps(timings, sort_keys=True, allow_nan=False)
    tel_summary["certificates_json"] = json.dumps(certificates, sort_keys=True, allow_nan=False)
    if tel_summary.get("dwr_functional_bound") is None:
        tel_summary.pop("dwr_functional_bound", None)

    scan_sec: dict[str, Any] = {
        "scan_type": scan_type,
        "grid_shape": grid_shape,
        "energies_eV": _clean_1d(energies_eV),
        "theta_deg": _strict_json_sanitize(theta_deg.tolist()),
        "phi_deg": _strict_json_sanitize(phi_deg.tolist()),
        "intensity_json": json.dumps(_strict_json_sanitize(intensity.tolist()), allow_nan=False),
        "i0_json": json.dumps(_strict_json_sanitize(i0.tolist()), allow_nan=False),
        "chi_json": json.dumps(_strict_json_sanitize(chi.tolist()), allow_nan=False),
        "intensity_1d": _clean_1d(intensity),
        "i0_1d": _clean_1d(i0),
        "chi_1d": _clean_1d(chi),
    }

    data: dict[str, Any] = {
        "m_def": schema_ref,
        "schema_version": NOMAD_SCHEMA_VERSION,
        "program_name": "korringa",
        "program_version": _korringa_version(),
        "created_utc": str(created_utc) if created_utc else datetime.now(timezone.utc).isoformat(),
        "entry_name": str(entry_name),
        "metadata_json": json.dumps(merged_meta, sort_keys=True, allow_nan=False),
        "cluster": _build_cluster_section(cluster_dict),
        "potential_provenance": _build_provenance_section(cfg_dict, cluster_dict, merged_meta),
        "settings": _build_settings_section(cfg_dict),
        "scan_data": scan_sec,
        "telemetry": tel_summary,
    }
    if hdf5_filename is not None:
        data["hdf5_file"] = str(hdf5_filename)

    val_sec = _build_validation_section(r_factors)
    if val_sec is not None:
        data["validation"] = val_sec

    return {"data": data}


def _decode_npz_scalar_str(arr: Any) -> str:
    if isinstance(arr, np.ndarray):
        val = arr.item() if arr.ndim == 0 else arr.ravel()[0]
    else:
        val = arr
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    return str(val)


def _load_npz_as_result_dict(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as npz:
        keys = set(npz.files)
        if "energies_eV" not in keys or "intensity" not in keys:
            raise ValueError(
                f"NPZ file {path} is missing required korringa arrays (`energies_eV`, `intensity`)."
            )
        i0_key = "intensity_direct" if "intensity_direct" in keys else ("i0" if "i0" in keys else None)
        if i0_key is None:
            raise ValueError(f"NPZ file {path} is missing `intensity_direct` / `i0`.")

        meta_blob: dict[str, Any] = {}
        if "metadata_json" in keys:
            parsed_blob = json.loads(_decode_npz_scalar_str(npz["metadata_json"]))
            if isinstance(parsed_blob, dict):
                meta_blob = parsed_blob

        timings = meta_blob.get("timings", [])
        certificates = meta_blob.get("certificates", [])
        inner_meta = meta_blob.get("metadata", {})
        if not isinstance(inner_meta, dict):
            inner_meta = {}
        scan_type = str(meta_blob.get("scan_type", "unknown"))
        cfg = meta_blob.get("config") if isinstance(meta_blob.get("config"), dict) else None
        cl = meta_blob.get("cluster") if isinstance(meta_blob.get("cluster"), dict) else None
        r_factors = meta_blob.get("r_factors") if isinstance(meta_blob.get("r_factors"), dict) else None

        intensity = np.asarray(npz["intensity"], dtype=np.float64)
        i0 = np.asarray(npz[i0_key], dtype=np.float64)
        chi = np.asarray(npz["chi"], dtype=np.float64) if "chi" in keys else None
        return {
            "scan_type": scan_type,
            "energies_eV": np.asarray(npz["energies_eV"], dtype=np.float64),
            "theta_deg": np.asarray(npz["theta_deg"], dtype=np.float64)
            if "theta_deg" in keys
            else np.zeros(1),
            "phi_deg": np.asarray(npz["phi_deg"], dtype=np.float64) if "phi_deg" in keys else np.zeros(1),
            "intensity": intensity,
            "intensity_direct": i0,
            "i0": i0,
            "chi": chi,
            "timings": timings,
            "certificates": certificates,
            "config": cfg,
            "cluster": cl,
            "metadata": inner_meta,
            "r_factors": r_factors,
        }


class KorringaNomadParser:
    """NOMAD `MatchingParser`-compatible parser for `.h5`, `.npz`, and `.json` korringa outputs."""

    name = "parsers/korringa"
    code_name = "korringa"
    mainfile_name_re = r".*\.(h5|hdf5|npz|json)$"

    def is_mainfile(
        self,
        filename: str | Path,
        mime: str | None = None,
        buffer: bytes | None = None,
        **kwargs: Any,
    ) -> bool:
        p = Path(filename)
        if not p.is_file():
            return False
        suf = p.suffix.lower()
        try:
            if suf in (".h5", ".hdf5"):
                h5py = _require_h5py()
                with h5py.File(p, "r") as f:
                    nx_class = str(f.attrs.get("NX_class", ""))
                    schema = str(f.attrs.get("schema_version", ""))
                    return nx_class == "NXroot" and schema.startswith("korringa.hdf5/")
            if suf == ".npz":
                with np.load(p, allow_pickle=False) as npz:
                    keys = set(npz.files)
                    if "schema_version" in keys:
                        sv = _decode_npz_scalar_str(npz["schema_version"])
                        if sv.startswith("korringa."):
                            return True
                    return {"energies_eV", "intensity", "chi"}.issubset(keys) and (
                        "intensity_direct" in keys or "i0" in keys
                    )
            if suf == ".json":
                obj = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(obj, dict):
                    return False
                if isinstance(obj.get("data"), dict):
                    sv = str(obj["data"].get("schema_version", ""))
                    if sv.startswith("korringa.nomad/"):
                        return True
                sv = str(obj.get("schema_version", ""))
                if sv.startswith("korringa."):
                    return True
                return {"energies_eV", "intensity"}.issubset(obj.keys()) and (
                    "intensity_direct" in obj or "i0" in obj
                )
        except Exception:
            return False
        return False

    def parse(
        self,
        mainfile: str | Path,
        archive: Any = None,
        logger: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        p = Path(mainfile)
        if not p.is_file():
            raise FileNotFoundError(f"Mainfile not found: {p}")
        suf = p.suffix.lower()
        if suf in (".h5", ".hdf5"):
            res = load_result_hdf5(p)
            parsed = build_nomad_archive(
                res,
                cluster=res.get("cluster"),
                config=res.get("config"),
                metadata=res.get("metadata"),
                entry_name=p.stem,
                hdf5_filename=p.name,
                created_utc=res.get("created_utc") or None,
            )
        elif suf == ".npz":
            res = _load_npz_as_result_dict(p)
            mtime_utc = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat()
            parsed = build_nomad_archive(
                res,
                cluster=res.get("cluster"),
                config=res.get("config"),
                metadata=res.get("metadata"),
                r_factors=res.get("r_factors"),
                entry_name=p.stem,
                created_utc=str(res.get("created_utc") or mtime_utc),
            )
        elif suf == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("data"), dict)
                and str(obj["data"].get("schema_version", "")).startswith("korringa.nomad/")
            ):
                parsed = _strict_json_sanitize(obj)
            else:
                mtime_utc = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat()
                parsed = build_nomad_archive(
                    obj,
                    entry_name=p.stem,
                    created_utc=str(obj.get("created_utc") or mtime_utc)
                    if isinstance(obj, Mapping)
                    else mtime_utc,
                )
        else:
            raise ValueError(
                f"Unsupported korringa output extension {suf!r}; expected .h5, .hdf5, .npz, or .json"
            )

        if archive is not None:
            if hasattr(archive, "m_update_from_dict"):
                archive.m_update_from_dict(parsed)
            elif isinstance(archive, dict):
                archive.clear()
                archive.update(parsed)
        return parsed


def _is_nomad_archive_dict(obj: Any) -> bool:
    return (
        isinstance(obj, Mapping)
        and isinstance(obj.get("data"), Mapping)
        and str(obj["data"].get("schema_version", "")).startswith("korringa.nomad/")
    )


def _zip_writestr_reproducible(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    info = zipfile.ZipInfo(filename=arcname, date_time=_REPRODUCIBLE_ZIP_DT)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def bundle_nomad_zip(
    entries_or_paths: Mapping[str, Any] | Iterable[Any],
    output_zip: str | Path,
    *,
    include_schema: bool = True,
    bundle_title: str = "Korringa PED Archive",
) -> Path:
    """Package one or more `korringa` runs/files/archives into a reproducible `.zip` bundle.

    Contains:
      - ``korringa.schema.archive.yaml`` (when ``include_schema=True``)
      - ``<entry>.archive.json`` for each entry (sorted, canonical JSON)
      - Companion raw files when file paths are provided
      - ``manifest.json`` with SHA-256 checksums and byte sizes for all other files
    """
    parser = KorringaNomadParser()
    normalized: list[tuple[str, Any]] = []

    if isinstance(entries_or_paths, Mapping):
        for name in sorted(entries_or_paths.keys()):
            normalized.append((str(name), entries_or_paths[name]))
    else:
        for idx, item in enumerate(entries_or_paths):
            if isinstance(item, tuple) and len(item) == 2:
                normalized.append((str(item[0]), item[1]))
            elif isinstance(item, (str, Path)):
                normalized.append((Path(item).stem, item))
            elif isinstance(item, Mapping) and _is_nomad_archive_dict(item):
                ename = str(item["data"].get("entry_name") or f"entry_{idx:04d}")
                normalized.append((ename, item))
            else:
                normalized.append((f"entry_{idx:04d}", item))

    if not normalized:
        raise ValueError("bundle_nomad_zip requires at least one entry.")

    seen_names: set[str] = set()
    for name, _ in normalized:
        if name in seen_names:
            raise ValueError(f"Duplicate entry name {name!r} in NOMAD bundle.")
        seen_names.add(name)

    out_path = Path(output_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    file_blobs: dict[str, bytes] = {}
    entry_summaries: list[dict[str, Any]] = []

    if include_schema:
        file_blobs[NOMAD_SCHEMA_FILENAME] = generate_nomad_schema_yaml().encode("utf-8")

    for name, item in sorted(normalized, key=lambda kv: kv[0]):
        if isinstance(item, (str, Path)):
            p = Path(item)
            arc = parser.parse(p)
            arc["data"]["entry_name"] = name
            raw_arcname = f"{name}{p.suffix.lower()}"
            file_blobs[raw_arcname] = p.read_bytes()
            if p.suffix.lower() in (".h5", ".hdf5"):
                arc["data"]["hdf5_file"] = raw_arcname
        elif _is_nomad_archive_dict(item):
            arc = _strict_json_sanitize(dict(item))
            arc["data"]["entry_name"] = name
        else:
            arc = build_nomad_archive(
                item,
                entry_name=name,
                created_utc=datetime(*_REPRODUCIBLE_ZIP_DT, tzinfo=timezone.utc).isoformat(),
            )

        arc_name = f"{name}.archive.json"
        arc_bytes = (json.dumps(arc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        file_blobs[arc_name] = arc_bytes
        d = arc["data"]
        entry_summaries.append(
            {
                "name": name,
                "archive_json": arc_name,
                "formula": str(d.get("cluster", {}).get("formula", "")),
                "scan_type": str(d.get("scan_data", {}).get("scan_type", "unknown")),
                "n_energies": len(d.get("scan_data", {}).get("energies_eV", [])),
                "schema_version": str(d.get("schema_version", NOMAD_SCHEMA_VERSION)),
            }
        )

    checksums: dict[str, dict[str, Any]] = {}
    for fname in sorted(file_blobs.keys()):
        blob = file_blobs[fname]
        checksums[fname] = {
            "sha256": hashlib.sha256(blob).hexdigest(),
            "bytes": len(blob),
        }

    manifest = {
        "schema_version": NOMAD_SCHEMA_VERSION,
        "korringa_version": _korringa_version(),
        "bundle_title": str(bundle_title),
        "include_schema": bool(include_schema),
        "schema_file": NOMAD_SCHEMA_FILENAME if include_schema else None,
        "n_entries": len(entry_summaries),
        "entries": entry_summaries,
        "sha256": {fname: meta["sha256"] for fname, meta in checksums.items()},
        "files": checksums,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for fname in sorted(file_blobs.keys()):
                _zip_writestr_reproducible(zf, fname, file_blobs[fname])
            _zip_writestr_reproducible(zf, "manifest.json", manifest_bytes)
        with open(tmp_path, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return out_path


def _http_json_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Perform a JSON HTTP request using Python stdlib `urllib` (lazy import)."""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"NOMAD API HTTP {exc.code} at {url}: {detail}") from exc


def upload_nomad_bundle(
    zip_path: str | Path,
    *,
    api_url: str = NOMAD_PROD_API,
    token: str | None = None,
    publish: bool = False,
    dry_run: bool = False,
    timeout: float = 60.0,
    upload_name: str | None = None,
) -> dict[str, Any]:
    """Upload a NOMAD `.zip` bundle via REST API v1 using stdlib `urllib.request`.

    - Token resolution: explicit ``token`` argument, then ``NOMAD_API_TOKEN`` env var.
    - Tokens are never printed, logged, or included in returned dicts or exceptions.
    - With ``dry_run=True``, no network requests are made and no token is required.
    """
    import urllib.parse

    p = Path(zip_path)
    if not p.is_file():
        raise FileNotFoundError(f"NOMAD bundle zip not found: {p}")

    tok = token if token is not None else os.environ.get("NOMAD_API_TOKEN")
    api = api_url.rstrip("/")
    query = urllib.parse.urlencode({"upload_name": upload_name}) if upload_name else ""
    url = f"{api}/uploads" + (f"?{query}" if query else "")
    payload = p.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()

    if dry_run:
        return {
            "dry_run": True,
            "method": "POST",
            "url": url,
            "api_url": api,
            "zip_path": str(p),
            "size_bytes": len(payload),
            "sha256": digest,
            "publish": bool(publish),
            "timeout": float(timeout),
            "token_configured": bool(tok),
            "headers_preview": {
                "Accept": "application/json",
                "Content-Type": "application/zip",
                "Authorization": "Bearer <redacted>" if tok else "<missing>",
            },
        }

    if not tok:
        raise ValueError("Missing NOMAD authentication token. Pass `token=...` or set NOMAD_API_TOKEN.")

    headers = {
        "Authorization": f"Bearer {tok}",
        "Accept": "application/json",
        "Content-Type": "application/zip",
    }
    resp = _http_json_request(url, method="POST", headers=headers, data=payload, timeout=timeout)
    upload_id = resp.get("upload_id") or (resp.get("data") or {}).get("upload_id")
    if not upload_id:
        raise RuntimeError("NOMAD upload response missing `upload_id`.")

    pub_resp: dict[str, Any] | None = None
    if publish:
        pub_headers = {
            "Authorization": f"Bearer {tok}",
            "Accept": "application/json",
        }
        pub_resp = _http_json_request(
            f"{api}/uploads/{upload_id}/action/publish",
            method="POST",
            headers=pub_headers,
            data=b"",
            timeout=timeout,
        )

    info = resp.get("data", resp)
    return {
        "dry_run": False,
        "upload_id": str(upload_id),
        "api_url": api,
        "zip_path": str(p),
        "size_bytes": len(payload),
        "sha256": digest,
        "process_status": info.get("process_status"),
        "published": bool(publish and pub_resp is not None),
        "response": resp,
        "publish_response": pub_resp,
    }


__all__ = [
    "DEFAULT_SCHEMA_REF",
    "NOMAD_PROD_API",
    "NOMAD_SCHEMA_FILENAME",
    "NOMAD_SCHEMA_VERSION",
    "NOMAD_TEST_API",
    "KorringaNomadParser",
    "build_nomad_archive",
    "bundle_nomad_zip",
    "generate_nomad_schema_yaml",
    "upload_nomad_bundle",
]
