"""NOMAD Metainfo schema, HDF5 parser, upload bundle packager, and REST API v1 client."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import os
import pathlib
import time
from typing import Any, Iterable, Mapping
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np

from .._lib import version as taris_version
from ..constants import RY_TO_EV
from ..descriptors import extract_descriptors
from .hdf5 import _require_h5py, load_hdf5, save_hdf5

NOMAD_SCHEMA_FILENAME = "taris.schema.archive.yaml"
NOMAD_PROD_API = "https://nomad-lab.eu/prod/v1/api/v1"
NOMAD_TEST_API = "https://nomad-lab.eu/prod/v1/test/api/v1"
DEFAULT_SCHEMA_REF = f"../upload/raw/{NOMAD_SCHEMA_FILENAME}#TarisCalculation"


def render_nomad_schema_yaml() -> str:
    """Return the complete NOMAD Metainfo YAML schema (`.archive.yaml`) for Taris calculations."""
    return """definitions:
  name: 'Taris Single-Site Scattering & Spectroscopy Schema'
  description: >
    NOMAD Metainfo schema for Taris relativistic single-site scattering t-matrices,
    Mattheiss-Lowdin muffin-tin potentials (including Z=0 empty spheres), complex
    optical self-energies, dipole/quadrupole radial matrix elements, and
    SO(3)-invariant machine-learning descriptors.
  sections:
    TarisInputsAndParameters:
      description: 'Run configuration and physical model parameters for a Taris calculation.'
      quantities:
        spectroscopy:
          type: str
          description: 'Spectroscopy channel (PED, XAS, LEED, AED, EXAFS).'
        core_level:
          type: str
          description: 'Initial core level label (e.g., 1s, 2p, 3d, 4f).'
        relativity:
          type: str
          description: 'Relativistic equation level (nr, sr, so).'
        xc_functional:
          type: str
          description: 'Exchange-correlation / optical self-energy model (hl, dh_complex, dh_real, hl_real, xalpha).'
        lmax_mode:
          type: str
          description: 'Angular-momentum cutoff mode (TRUE_KE or IMPOSED).'
        mt_mode:
          type: str
          description: 'Muffin-tin radius determination rule (norman, touching, voronoi, custom).'
        radius_overlapping:
          type: np.float64
          description: 'Global muffin-tin sphere overlap factor.'
        core_hole_fraction:
          type: np.float64
          description: 'Fractional core-hole occupancy q_ch in [0, 1].'
        core_hole_relaxed:
          type: bool
          description: 'Whether self-consistent core-hole screening relaxation is enabled.'
        v0_shift_ev:
          type: np.float64
          unit: eV
          description: 'Rigid inner-potential shift Delta V_0.'
        gamma_ev:
          type: np.float64
          unit: eV
          description: 'Additional phenomenological Lorentzian half-width broadening.'
        s02:
          type: np.float64
          description: 'Many-body amplitude reduction factor S_0^2.'
        imfp_mode:
          type: str
          description: 'Inelastic mean free path damping mode (self-energy, tpp2m, or custom).'
        real_phases_only:
          type: bool
          description: 'Whether phase shifts are exported as real parts only.'
        backend:
          type: str
          description: 'Compute backend (cpu, gpu, auto).'
        precision:
          type: str
          description: 'Arithmetic tier (fp64, fp32, mixed, tensor_fp16).'
        config_json:
          type: str
          description: 'Full serialized TarisConfig JSON snapshot.'

    TarisCrystalStructure:
      description: 'Cluster atomic geometry, absorber identity, and optional Z=0 empty spheres.'
      quantities:
        formula:
          type: str
          description: 'Cluster stoichiometry (X denotes Z=0 empty spheres).'
        n_atoms:
          type: int
          description: 'Total number of sites (real atoms plus empty spheres).'
        n_real_atoms:
          type: int
          description: 'Number of nuclear sites with Z > 0.'
        n_empty_spheres:
          type: int
          description: 'Number of Z=0 interstitial empty spheres.'
        absorber_index:
          type: int
          description: 'Zero-based index of the absorbing atom.'
        absorber_symbol:
          type: str
          description: 'Chemical symbol of the absorbing atom.'
        chemical_symbols:
          type: str
          shape: ['*']
          description: 'Chemical symbol per site (X for Z=0 empty spheres).'
        atomic_numbers:
          type: np.int32
          shape: ['*']
          description: 'Atomic number Z per site (0 for empty spheres).'
        positions_angstrom:
          type: np.float64
          shape: ['*', 3]
          unit: angstrom
          description: 'Cartesian coordinates of all cluster sites.'
        ionicity:
          type: np.float64
          shape: ['*']
          description: 'Optional nominal ionic charge per site.'
        r_mt_angstrom:
          type: np.float64
          shape: ['*']
          unit: angstrom
          description: 'Optional per-site muffin-tin radius override.'
        z_surf_angstrom:
          type: np.float64
          unit: angstrom
          description: 'Optional surface-plane z coordinate relative to the cluster origin.'
        temperature_K:
          type: np.float64
          unit: K
          description: 'Optional sample temperature for thermal/Debye-Waller modeling.'
        debye_temp_K:
          type: np.float64
          unit: K
          description: 'Optional Debye temperature for thermal damping.'
        structure_extxyz_file:
          type: str
          description: 'Relative path to the lossless Extended XYZ structure file.'
          m_annotations:
            eln:
              component: FileEditQuantity
            browser:
              adaptor: RawFileAdaptor

    TarisMuffinTinPotential:
      description: 'Overlapped Mattheiss-Lowdin muffin-tin metadata and absorber radial potential.'
      quantities:
        n_prototypes:
          type: int
          description: 'Number of symmetry-compressed inequivalent sphere prototypes.'
        v_cons_ry:
          type: np.float64
          unit: rydberg
          description: 'Constant interstitial muffin-tin potential V_cons.'
        rho_int:
          type: np.float64
          description: 'Mean interstitial electron density (a.u.^-3).'
        rs_int_bohr:
          type: np.float64
          unit: bohr
          description: 'Interstitial Wigner-Seitz radius r_s.'
        ef_tr_ry:
          type: np.float64
          unit: rydberg
          description: 'Truncated interstitial Fermi energy E_F.'
        atom_to_proto:
          type: np.int64
          shape: ['*']
          description: 'Mapping from cluster atom index to prototype index.'
        proto_symbols:
          type: str
          shape: ['*']
          description: 'Chemical symbol of each prototype sphere.'
        proto_z:
          type: np.int32
          shape: ['*']
          description: 'Atomic number Z of each prototype sphere.'
        proto_r_mt_bohr:
          type: np.float64
          shape: ['*']
          unit: bohr
          description: 'Muffin-tin radius R_MT of each prototype sphere.'
        proto_r_ws_bohr:
          type: np.float64
          shape: ['*']
          unit: bohr
          description: 'Wigner-Seitz radius R_WS of each prototype sphere.'
        absorber_r_bohr:
          type: np.float64
          shape: ['*']
          unit: bohr
          description: 'Logarithmic radial grid inside the absorber muffin-tin.'
        absorber_v_coul_ry:
          type: np.float64
          shape: ['*']
          unit: rydberg
          description: 'Electrostatic Coulomb potential V_C(r) of the absorber prototype.'
        absorber_rho_rad:
          type: np.float64
          shape: ['*']
          description: 'Radial electron density 4*pi*r^2*rho(r) of the absorber prototype.'

    TarisTMatrixData:
      description: 'Energy-dependent optical self-energy, IMFP, phase shifts, and partial-wave t-matrices.'
      quantities:
        n_energies:
          type: int
          description: 'Number of kinetic energy grid points.'
        n_prototypes:
          type: int
          description: 'Number of prototype scattering sites.'
        max_l_global:
          type: int
          description: 'Global maximum orbital angular momentum l_max.'
        energies_ev:
          type: np.float64
          shape: ['*']
          unit: eV
          description: 'Continuum electron kinetic energy grid.'
        energies_ry:
          type: np.float64
          shape: ['*']
          unit: rydberg
          description: 'Continuum electron kinetic energy grid in Rydberg.'
        k_eff_real:
          type: np.float64
          shape: ['*']
          description: 'Real part of complex interstitial wavevector k_eff (bohr^-1).'
        k_eff_imag:
          type: np.float64
          shape: ['*']
          description: 'Imaginary part of complex interstitial wavevector k_eff (bohr^-1).'
        v0_real_ev:
          type: np.float64
          shape: ['*']
          unit: eV
          description: 'Real part of inner optical potential Re V_0(E).'
        v0_imag_ev:
          type: np.float64
          shape: ['*']
          unit: eV
          description: 'Imaginary part of inner optical potential Im V_0(E).'
        imfp_angstrom:
          type: np.float64
          shape: ['*']
          unit: angstrom
          description: 'Inelastic mean free path lambda(E) = (2 Im k)^-1.'
        lmax_used:
          type: np.int32
          shape: ['*', '*']
          description: 'Per-(energy, prototype) angular-momentum cutoff l_max.'
        absorber_abs_t_l0:
          type: np.float64
          shape: ['*']
          description: 'Absorber partial-wave scattering magnitude |t_0(E)|.'
        absorber_abs_t_l1:
          type: np.float64
          shape: ['*']
          description: 'Absorber partial-wave scattering magnitude |t_1(E)|.'
        absorber_abs_t_l2:
          type: np.float64
          shape: ['*']
          description: 'Absorber partial-wave scattering magnitude |t_2(E)|.'
        absorber_abs_t_l3:
          type: np.float64
          shape: ['*']
          description: 'Absorber partial-wave scattering magnitude |t_3(E)|.'
        t_real:
          type: np.float64
          shape: ['*', '*', '*']
          description: 'Real part of dimensionless partial-wave t_l(E) [energy, proto, l].'
        t_imag:
          type: np.float64
          shape: ['*', '*', '*']
          description: 'Imaginary part of dimensionless partial-wave t_l(E) [energy, proto, l].'
        t_minus_real:
          type: np.float64
          shape: ['*', '*', '*']
          description: 'Real part of spin-orbit j=l-1/2 partial-wave t_l^-(E).'
        t_minus_imag:
          type: np.float64
          shape: ['*', '*', '*']
          description: 'Imaginary part of spin-orbit j=l-1/2 partial-wave t_l^-(E).'
        delta_real:
          type: np.float64
          shape: ['*', '*', '*']
          description: 'Real part of complex partial-wave phase shift delta_l(E) (rad).'
        delta_imag:
          type: np.float64
          shape: ['*', '*', '*']
          description: 'Imaginary part of complex partial-wave phase shift delta_l(E) (rad).'
        delta_minus_real:
          type: np.float64
          shape: ['*', '*', '*']
          description: 'Real part of spin-orbit j=l-1/2 phase shift delta_l^-(E) (rad).'
        delta_minus_imag:
          type: np.float64
          shape: ['*', '*', '*']
          description: 'Imaginary part of spin-orbit j=l-1/2 phase shift delta_l^-(E) (rad).'

    TarisRadialIntegrals:
      description: 'Dipole (E1) and quadrupole (E2) core-to-continuum radial transition matrix elements.'
      quantities:
        spectroscopy:
          type: str
          description: 'Spectroscopy normalization mode for radial integrals.'
        level_label:
          type: str
          description: 'Core-level label (e.g., 1s, 2p, 3d).'
        proto_idx:
          type: int
          description: 'Prototype index of the emitting absorber.'
        n0:
          type: int
          description: 'Principal quantum number of the core state.'
        l0:
          type: int
          description: 'Orbital quantum number of the core state.'
        s02:
          type: np.float64
          description: 'Applied many-body reduction factor S_0^2.'
        e1_abs_lplus:
          type: np.float64
          shape: ['*']
          description: 'Magnitude |R^{(1)}_{l0 -> l0+1}(E)|.'
        e1_abs_lminus:
          type: np.float64
          shape: ['*']
          description: 'Magnitude |R^{(1)}_{l0 -> l0-1}(E)| (zero when l0=0).'
        e1_real:
          type: np.float64
          shape: ['*', '*']
          description: 'Real part of dipole radial integrals E1 [energy, channel].'
        e1_imag:
          type: np.float64
          shape: ['*', '*']
          description: 'Imaginary part of dipole radial integrals E1 [energy, channel].'
        e2_real:
          type: np.float64
          shape: ['*', '*']
          description: 'Real part of quadrupole radial integrals E2 [energy, channel].'
        e2_imag:
          type: np.float64
          shape: ['*', '*']
          description: 'Imaginary part of quadrupole radial integrals E2 [energy, channel].'
        e1_so_real:
          type: np.float64
          shape: ['*', '*']
          description: 'Real part of spin-orbit-split E1 radial integrals.'
        e1_so_imag:
          type: np.float64
          shape: ['*', '*']
          description: 'Imaginary part of spin-orbit-split E1 radial integrals.'
        e2_so_real:
          type: np.float64
          shape: ['*', '*']
          description: 'Real part of spin-orbit-split E2 radial integrals.'
        e2_so_imag:
          type: np.float64
          shape: ['*', '*']
          description: 'Imaginary part of spin-orbit-split E2 radial integrals.'

    TarisMLDescriptors:
      description: 'On-the-fly SO(3)-invariant structural, electronic, and scattering descriptors.'
      quantities:
        n_features:
          type: int
          description: 'Total length of the descriptor feature vector.'
        feature_names:
          type: str
          shape: ['*']
          description: 'Ordered descriptor names matching feature_vector.'
        feature_vector:
          type: np.float64
          shape: ['*']
          description: 'Fixed-length SO(3)-invariant feature vector for ML workflows.'
        abs_z:
          type: np.float64
          description: 'Absorber atomic number Z.'
        cn_shell1:
          type: np.float64
          description: 'First-shell coordination number.'
        d_nn1_angstrom:
          type: np.float64
          unit: angstrom
          description: 'Nearest-neighbor bond distance around the absorber.'
        steinhardt_q4:
          type: np.float64
          description: 'SO(3)-invariant Steinhardt bond-orientational order parameter q_4.'
        steinhardt_q6:
          type: np.float64
          description: 'SO(3)-invariant Steinhardt bond-orientational order parameter q_6.'
        z_exposure:
          type: np.float64
          description: 'Upper-hemisphere surface exposure metric.'
        descriptors_json:
          type: str
          description: 'Complete name-to-value descriptor dictionary encoded as JSON.'

    TarisCalculation:
      base_sections:
        - nomad.datamodel.data.EntryData
        - nomad.datamodel.metainfo.plot.PlotSection
      description: 'Complete FAIR Taris single-site scattering calculation entry.'
      quantities:
        program_name:
          type: str
          default: 'Taris'
        program_version:
          type: str
          description: 'Taris release version string.'
        created_utc:
          type: str
          description: 'ISO-8601 UTC timestamp of archive export.'
        entry_name:
          type: str
          description: 'Unique identifier for this calculation entry.'
        description:
          type: str
          description: 'Human-readable summary of the system and physical setup.'
        hdf5_file:
          type: str
          description: 'Relative path to the companion compressed NeXus/HDF5 archive.'
          m_annotations:
            eln:
              component: FileEditQuantity
            browser:
              adaptor: RawFileAdaptor
        telemetry_json:
          type: str
          description: 'Runtime backend, promotion count, and timing telemetry JSON.'
      sub_sections:
        inputs:
          section: TarisInputsAndParameters
        structure:
          section: TarisCrystalStructure
        muffintin:
          section: TarisMuffinTinPotential
        t_matrix:
          section: TarisTMatrixData
        radial_integrals:
          section: TarisRadialIntegrals
        ml_descriptors:
          section: TarisMLDescriptors
      m_annotations:
        plotly_graph_object:
          - data:
              - x: '#t_matrix/energies_ev'
                y: '#t_matrix/absorber_abs_t_l0'
                type: scatter
                mode: lines
                name: 'l = 0'
              - x: '#t_matrix/energies_ev'
                y: '#t_matrix/absorber_abs_t_l1'
                type: scatter
                mode: lines
                name: 'l = 1'
              - x: '#t_matrix/energies_ev'
                y: '#t_matrix/absorber_abs_t_l2'
                type: scatter
                mode: lines
                name: 'l = 2'
              - x: '#t_matrix/energies_ev'
                y: '#t_matrix/absorber_abs_t_l3'
                type: scatter
                mode: lines
                name: 'l = 3'
            layout:
              title:
                text: 'Absorber Partial-Wave Scattering |t_l(E)|'
              xaxis:
                title:
                  text: 'Kinetic Energy (eV)'
              yaxis:
                title:
                  text: '|t_l(E)| (dimensionless)'
            label: 'T-matrix |t_l(E)|'
            index: 0
            open: true
          - data:
              - x: '#t_matrix/energies_ev'
                y: '#t_matrix/imfp_angstrom'
                type: scatter
                mode: lines
                name: 'IMFP'
            layout:
              title:
                text: 'Inelastic Mean Free Path lambda(E)'
              xaxis:
                title:
                  text: 'Kinetic Energy (eV)'
              yaxis:
                title:
                  text: 'IMFP (angstrom)'
            label: 'Optical IMFP'
            index: 1
            open: false
          - data:
              - x: '#muffintin/absorber_r_bohr'
                y: '#muffintin/absorber_v_coul_ry'
                type: scatter
                mode: lines
                name: 'V_C(r)'
            layout:
              title:
                text: 'Absorber Muffin-Tin Coulomb Potential V_C(r)'
              xaxis:
                title:
                  text: 'Radius r (bohr)'
                type: log
              yaxis:
                title:
                  text: 'V_C(r) (Rydberg)'
            label: 'Muffin-tin potential'
            index: 2
            open: false
"""


def write_nomad_schema(path: str | pathlib.Path = NOMAD_SCHEMA_FILENAME) -> pathlib.Path:
    """Write `taris.schema.archive.yaml` to `path`."""
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_nomad_schema_yaml(), encoding="utf-8")
    return out


def _clean_float(val: float) -> float | None:
    f = float(val)
    return f if np.isfinite(f) else None


def _clean_1d(arr: np.ndarray, *, ndigits: int | None = None) -> list[float | None]:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if ndigits is not None:
        return [round(float(x), ndigits) if np.isfinite(x) else None for x in flat]
    return [float(x) if np.isfinite(x) else None for x in flat]


def _clean_nested(arr: np.ndarray) -> list[Any]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return _clean_float(float(a))  # type: ignore[return-value]
    if a.ndim == 1:
        return _clean_1d(a)
    return [_clean_nested(sub) for sub in a]


def _cluster_formula(symbols: Iterable[str]) -> str:
    counts = Counter(symbols)
    parts: list[str] = []
    for sym in sorted(counts.keys()):
        n = counts[sym]
        parts.append(f"{sym}{n}" if n > 1 else sym)
    return "".join(parts)


def _write_extxyz_fallback(cluster, path: pathlib.Path) -> pathlib.Path:
    """Write lossless Extended XYZ even if optional `ase` is not installed."""
    lines = [str(int(cluster.n_atoms))]
    lines.append(f"absorber_index={int(cluster.absorber_index)} Properties=species:S:1:pos:R:3:Z:I:1")
    pos = np.asarray(cluster.positions_angstrom, dtype=np.float64)
    zs = np.asarray(cluster.atomic_numbers, dtype=np.int32)
    for sym, xyz, z in zip(cluster.symbols, pos, zs):
        lines.append(f"{sym} {xyz[0]:.10f} {xyz[1]:.10f} {xyz[2]:.10f} {int(z)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _save_extxyz(cluster, path: pathlib.Path) -> pathlib.Path:
    try:
        cluster.save(path)
        return path
    except Exception:
        return _write_extxyz_fallback(cluster, path)


def result_to_nomad_archive(
    result,
    *,
    entry_name: str = "entry",
    schema_ref: str = DEFAULT_SCHEMA_REF,
    hdf5_filename: str | None = None,
    extxyz_filename: str | None = None,
    include_full_tensors: bool = True,
    description: str | None = None,
) -> dict[str, Any]:
    """Convert a `TarisResult` into a NOMAD `.archive.json` dictionary referencing `TarisCalculation`."""
    cl = result.cluster
    mt = result.muffintin
    tm = result.tmatrix
    cfg = getattr(result, "config", None)
    cfg_dict = cfg.to_dict() if (cfg is not None and hasattr(cfg, "to_dict")) else {}
    desc = extract_descriptors(result)
    by_name = desc["by_name"]

    abs_idx = int(cl.absorber_index)
    abs_proto = int(mt.atom_to_proto[abs_idx])
    abs_p = mt.prototypes[abs_proto]
    z_arr = np.asarray(cl.atomic_numbers, dtype=np.int32)

    n_e, n_p, nl = tm.n_energies, tm.n_prototypes, tm.max_l_global + 1
    lmax_mat = np.zeros((n_e, n_p), dtype=np.int32)
    t_arr = np.zeros((n_e, n_p, nl), dtype=np.complex128)
    tm_arr = np.zeros((n_e, n_p, nl), dtype=np.complex128)
    d_arr = np.zeros((n_e, n_p, nl), dtype=np.complex128)
    dm_arr = np.zeros((n_e, n_p, nl), dtype=np.complex128)
    for ie in range(n_e):
        for ip in range(n_p):
            ent = tm.table[ie][ip]
            lu = ent.lmax_used + 1
            lmax_mat[ie, ip] = ent.lmax_used
            t_arr[ie, ip, :lu] = ent.t
            tm_arr[ie, ip, :lu] = ent.t_minus
            d_arr[ie, ip, :lu] = ent.delta
            dm_arr[ie, ip, :lu] = ent.delta_minus if ent.delta_minus is not None else ent.delta

    def _abs_t_channel(l_idx: int) -> list[float | None]:
        if l_idx < nl:
            return _clean_1d(np.abs(t_arr[:, abs_proto, l_idx]))
        return [0.0] * n_e

    pot_cfg = cfg_dict.get("potential", {})
    ch_cfg = cfg_dict.get("core_hole", {})
    opt_cfg = cfg_dict.get("optical", {})
    cont_cfg = cfg_dict.get("continuum", {})
    exec_cfg = cfg_dict.get("execution", {})

    tel = dict(getattr(result, "telemetry", {}) or {})
    imfp_raw = opt_cfg.get("imfp")
    if imfp_raw is None:
        imfp_mode = "self-energy"
    elif isinstance(imfp_raw, str):
        imfp_mode = imfp_raw
    else:
        imfp_mode = "custom"

    inputs_sec: dict[str, Any] = {
        "spectroscopy": str(result.spectroscopy),
        "core_level": "" if result.level is None else str(result.level),
        "relativity": str(result.relativity),
        "xc_functional": str(result.xc),
        "lmax_mode": str(tm.lmax_mode.name),
        "mt_mode": str(pot_cfg.get("mt_mode", "norman")),
        "radius_overlapping": float(pot_cfg.get("radius_overlapping", 0.0)),
        "core_hole_fraction": float(
            cl.core_hole_fraction[abs_idx]
            if cl.core_hole_fraction is not None
            else ch_cfg.get("fraction", 1.0 if result.level else 0.0)
        ),
        "core_hole_relaxed": bool(
            cl.charge_relaxation[abs_idx] if cl.charge_relaxation is not None else ch_cfg.get("relaxed", True)
        ),
        "v0_shift_ev": float(opt_cfg.get("v0_shift_ev", 0.0)),
        "gamma_ev": float(opt_cfg.get("gamma_ev", 0.0)),
        "s02": float(cont_cfg.get("s02", 1.0)),
        "imfp_mode": imfp_mode,
        "real_phases_only": bool(cont_cfg.get("real_phases_only", False)),
        "backend": str(exec_cfg.get("backend", tel.get("backend_used", "cpu"))),
        "precision": str(exec_cfg.get("precision", tel.get("precision_used", "fp64"))),
        "config_json": cfg.to_json()
        if (cfg is not None and hasattr(cfg, "to_json"))
        else json.dumps(cfg_dict),
    }

    structure_sec: dict[str, Any] = {
        "formula": _cluster_formula(cl.symbols),
        "n_atoms": int(cl.n_atoms),
        "n_real_atoms": int(np.sum(z_arr > 0)),
        "n_empty_spheres": int(np.sum(z_arr == 0)),
        "absorber_index": abs_idx,
        "absorber_symbol": str(cl.symbols[abs_idx]),
        "chemical_symbols": [str(s) for s in cl.symbols],
        "atomic_numbers": [int(z) for z in z_arr],
        "positions_angstrom": np.round(np.asarray(cl.positions_angstrom, dtype=np.float64), 8).tolist(),
    }
    if cl.ionicity is not None:
        structure_sec["ionicity"] = _clean_1d(cl.ionicity)
    if cl.r_mt_angstrom is not None:
        structure_sec["r_mt_angstrom"] = _clean_1d(cl.r_mt_angstrom)
    if cl.z_surf_angstrom is not None:
        structure_sec["z_surf_angstrom"] = _clean_float(cl.z_surf_angstrom)
    if cl.temperature_K is not None:
        structure_sec["temperature_K"] = _clean_float(cl.temperature_K)
    if cl.debye_temp_K is not None:
        structure_sec["debye_temp_K"] = _clean_float(cl.debye_temp_K)
    if extxyz_filename is not None:
        structure_sec["structure_extxyz_file"] = str(extxyz_filename)

    muffintin_sec: dict[str, Any] = {
        "n_prototypes": int(mt.n_prototypes),
        "v_cons_ry": float(mt.v_cons_ry),
        "rho_int": float(mt.rho_int),
        "rs_int_bohr": float(mt.rs_int),
        "ef_tr_ry": float(mt.ef_tr_ry),
        "atom_to_proto": [int(i) for i in mt.atom_to_proto],
        "proto_symbols": [str(p.symbol) for p in mt.prototypes],
        "proto_z": [int(p.z) for p in mt.prototypes],
        "proto_r_mt_bohr": [float(p.r_mt_bohr) for p in mt.prototypes],
        "proto_r_ws_bohr": [float(p.r_ws_bohr) for p in mt.prototypes],
    }
    if abs_p.r_bohr.size > 0:
        muffintin_sec["absorber_r_bohr"] = _clean_1d(abs_p.r_bohr)
        muffintin_sec["absorber_v_coul_ry"] = _clean_1d(abs_p.v_coul_ry)
        muffintin_sec["absorber_rho_rad"] = _clean_1d(abs_p.rho_rad)

    tmatrix_sec: dict[str, Any] = {
        "n_energies": int(n_e),
        "n_prototypes": int(n_p),
        "max_l_global": int(tm.max_l_global),
        "energies_ev": _clean_1d(tm.energies_ev),
        "energies_ry": _clean_1d(tm.energies_ry),
        "k_eff_real": _clean_1d(np.real(tm.k_eff)),
        "k_eff_imag": _clean_1d(np.imag(tm.k_eff)),
        "v0_real_ev": _clean_1d(np.real(tm.v0_ry) * RY_TO_EV),
        "v0_imag_ev": _clean_1d(np.imag(tm.v0_ry) * RY_TO_EV),
        "imfp_angstrom": _clean_1d(tm.imfp_angstrom),
        "lmax_used": lmax_mat.tolist(),
        "absorber_abs_t_l0": _abs_t_channel(0),
        "absorber_abs_t_l1": _abs_t_channel(1),
        "absorber_abs_t_l2": _abs_t_channel(2),
        "absorber_abs_t_l3": _abs_t_channel(3),
    }
    if include_full_tensors:
        tmatrix_sec["t_real"] = _clean_nested(np.real(t_arr))
        tmatrix_sec["t_imag"] = _clean_nested(np.imag(t_arr))
        tmatrix_sec["t_minus_real"] = _clean_nested(np.real(tm_arr))
        tmatrix_sec["t_minus_imag"] = _clean_nested(np.imag(tm_arr))
        tmatrix_sec["delta_real"] = _clean_nested(np.real(d_arr))
        tmatrix_sec["delta_imag"] = _clean_nested(np.imag(d_arr))
        tmatrix_sec["delta_minus_real"] = _clean_nested(np.real(dm_arr))
        tmatrix_sec["delta_minus_imag"] = _clean_nested(np.imag(dm_arr))

    data: dict[str, Any] = {
        "m_def": schema_ref,
        "program_name": "Taris",
        "program_version": str(taris_version()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entry_name": str(entry_name),
        "description": description
        or f"{structure_sec['formula']} {result.spectroscopy} ({result.level or 'none'}, {result.xc})",
        "telemetry_json": json.dumps(tel, sort_keys=True),
        "inputs": inputs_sec,
        "structure": structure_sec,
        "muffintin": muffintin_sec,
        "t_matrix": tmatrix_sec,
        "ml_descriptors": {
            "n_features": int(len(desc["feature_vector"])),
            "feature_names": list(desc["feature_names"]),
            "feature_vector": _clean_1d(desc["feature_vector"]),
            "abs_z": float(by_name.get("abs_z", float(z_arr[abs_idx]))),
            "cn_shell1": float(by_name.get("cn_shell1", 0.0)),
            "d_nn1_angstrom": float(by_name.get("d_nn1_angs", 0.0)),
            "steinhardt_q4": float(by_name.get("steinhardt_q4", 0.0)),
            "steinhardt_q6": float(by_name.get("steinhardt_q6", 0.0)),
            "z_exposure": float(by_name.get("surface_exposure", 1.0)),
            "descriptors_json": json.dumps(by_name, sort_keys=True),
        },
    }
    if hdf5_filename is not None:
        data["hdf5_file"] = str(hdf5_filename)

    if result.radial is not None:
        rad = result.radial
        e1 = np.asarray(rad.e1, dtype=np.complex128)
        e2 = np.asarray(rad.e2, dtype=np.complex128)
        e1_so = np.asarray(rad.e1_so, dtype=np.complex128)
        e2_so = np.asarray(rad.e2_so, dtype=np.complex128)
        # Convention in Taris (radial.py, calculator.py, io/edac.py): col 0 is l0 -> l0-1, col 1 is l0 -> l0+1
        e1_minus = np.abs(e1[:, 0]) if e1.ndim == 2 and e1.shape[1] >= 1 else np.zeros(n_e, dtype=np.float64)
        e1_plus = np.abs(e1[:, 1]) if e1.ndim == 2 and e1.shape[1] >= 2 else np.abs(e1.ravel())
        rad_sec: dict[str, Any] = {
            "spectroscopy": str(rad.spectroscopy.name),
            "level_label": str(rad.level_label),
            "proto_idx": int(rad.proto_idx),
            "n0": int(rad.n0),
            "l0": int(rad.l0),
            "s02": float(getattr(rad, "s02", 1.0)),
            "e1_abs_lplus": _clean_1d(e1_plus),
            "e1_abs_lminus": _clean_1d(e1_minus),
        }
        if include_full_tensors:
            rad_sec["e1_real"] = _clean_nested(np.real(e1))
            rad_sec["e1_imag"] = _clean_nested(np.imag(e1))
            rad_sec["e2_real"] = _clean_nested(np.real(e2))
            rad_sec["e2_imag"] = _clean_nested(np.imag(e2))
            rad_sec["e1_so_real"] = _clean_nested(np.real(e1_so))
            rad_sec["e1_so_imag"] = _clean_nested(np.imag(e1_so))
            rad_sec["e2_so_real"] = _clean_nested(np.real(e2_so))
            rad_sec["e2_so_imag"] = _clean_nested(np.imag(e2_so))
        data["radial_integrals"] = rad_sec

    return {"data": data}


def parse_taris_hdf5_to_nomad_archive(
    h5_path: str | pathlib.Path,
    *,
    entry_name: str = "entry",
    schema_ref: str = DEFAULT_SCHEMA_REF,
    extxyz_filename: str | None = None,
    include_full_tensors: bool = True,
    description: str | None = None,
) -> dict[str, Any]:
    """Parse a compressed Taris NeXus/HDF5 file into a NOMAD `.archive.json` dictionary."""
    p = pathlib.Path(h5_path)
    res = load_hdf5(p, entry_name=entry_name)
    return result_to_nomad_archive(
        res,
        entry_name=p.stem if entry_name == "entry" else entry_name,
        schema_ref=schema_ref,
        hdf5_filename=p.name,
        extxyz_filename=extxyz_filename,
        include_full_tensors=include_full_tensors,
        description=description,
    )


class TarisNomadParser:
    """NOMAD `MatchingParser`-compatible parser turning Taris `.h5` files into `TarisCalculation` archives."""

    name = "parsers/taris"
    code_name = "Taris"
    mainfile_name_re = r".*\.h5$"

    def is_mainfile(
        self, filename: str | pathlib.Path, mime: str | None = None, buffer: bytes | None = None, **kwargs
    ) -> bool:
        """Return True iff `filename` is a Taris NeXus/HDF5 calculation archive."""
        p = pathlib.Path(filename)
        if not p.is_file():
            return False
        try:
            h5py = _require_h5py()
            with h5py.File(p, "r") as f:
                nx_class = str(f.attrs.get("NX_class", ""))
                schema = str(f.attrs.get("schema", ""))
                return nx_class == "NXroot" and schema.startswith("taris.")
        except Exception:
            return False

    def parse(
        self, mainfile: str | pathlib.Path, archive: Any = None, logger: Any = None, **kwargs
    ) -> dict[str, Any]:
        """Parse `mainfile` and optionally populate a NOMAD `EntryArchive` or mutable dict."""
        parsed = parse_taris_hdf5_to_nomad_archive(mainfile)
        if archive is not None:
            if hasattr(archive, "m_update_from_dict"):
                archive.m_update_from_dict(parsed)
            elif isinstance(archive, dict):
                archive.clear()
                archive.update(parsed)
        return parsed


def export_nomad_entry(
    result,
    out_dir: str | pathlib.Path,
    name: str,
    *,
    include_full_tensors: bool = True,
    include_potentials: bool = True,
    description: str | None = None,
) -> dict[str, pathlib.Path]:
    """Export one `TarisResult` as `<name>.h5`, `<name>.extxyz`, and `<name>.archive.json`."""
    d = pathlib.Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    h5_path = d / f"{name}.h5"
    xyz_path = d / f"{name}.extxyz"
    arc_path = d / f"{name}.archive.json"

    save_hdf5(
        result, h5_path, include_descriptors=True, include_potentials=include_potentials, notes=description
    )
    _save_extxyz(result.cluster, xyz_path)
    archive = result_to_nomad_archive(
        result,
        entry_name=name,
        hdf5_filename=h5_path.name,
        extxyz_filename=xyz_path.name,
        include_full_tensors=include_full_tensors,
        description=description,
    )
    arc_path.write_text(json.dumps(archive, indent=2) + "\n", encoding="utf-8")
    return {"h5": h5_path, "extxyz": xyz_path, "archive_json": arc_path}


def _render_bundle_readme(bundle_title: str, entry_rows: list[dict[str, Any]]) -> str:
    lines = [
        f"# {bundle_title}",
        "",
        f"Generated with **Taris v{taris_version()}** (`taris.io.nomad`).",
        "",
        "## Bundle Contents",
        "",
        f"- `{NOMAD_SCHEMA_FILENAME}` — NOMAD Metainfo schema defining `TarisCalculation` (`EntryData` + `PlotSection`).",
        "- `<entry>.archive.json` — Complete structured entry (inputs, parameters, geometry, muffin-tin potentials, complex `t_l(E)` / `delta_l(E)`, `E1`/`E2` radial integrals, ML descriptors, and interactive Plotly plots).",
        "- `<entry>.h5` — Compressed NeXus-style HDF5 archive (round-trippable via `taris.io.hdf5.load_hdf5` and `TarisNomadParser`).",
        "- `<entry>.extxyz` — Lossless Extended XYZ structure with absorber and `Z=0` empty-sphere metadata.",
        "",
        "## Entries",
        "",
        "| Entry | Formula | Spectroscopy | Level | Energies | Sites (ES) | ML Features |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    for row in entry_rows:
        lines.append(
            f"| `{row['name']}` | `{row['formula']}` | {row['spectroscopy']} | {row['level']} | "
            f"{row['n_energies']} | {row['n_atoms']} ({row['n_empty_spheres']}) | {row['n_features']} |"
        )
    lines.extend(
        [
            "",
            "## Upload to NOMAD",
            "",
            "1. Drag and drop this `.zip` archive into **NOMAD** (`https://nomad-lab.eu/prod/v1/gui/user/uploads`) or **NOMAD Test** (`https://nomad-lab.eu/prod/v1/test/gui/user/uploads`), **or**",
            "2. Run from the terminal:",
            "   ```bash",
            f'   NOMAD_TOKEN=... taris nomad upload <bundle.zip> --name "{bundle_title}"',
            "   ```",
            "",
        ]
    )
    return "\n".join(lines)


def build_nomad_upload_bundle(
    entries: Mapping[str, Any] | Iterable[tuple[str, Any, str | None]],
    zip_path: str | pathlib.Path,
    *,
    bundle_title: str = "Taris Spectroscopy Reference Dataset",
    include_full_tensors: bool = True,
    include_potentials: bool = True,
) -> dict[str, Any]:
    """Package one or more `TarisResult` objects or `.h5` files into a NOMAD upload `.zip` archive."""
    normalized: list[tuple[str, Any, str | None]] = []
    if isinstance(entries, Mapping):
        for name, item in entries.items():
            normalized.append((str(name), item, None))
    else:
        for tup in entries:
            if len(tup) == 2:
                normalized.append((str(tup[0]), tup[1], None))
            else:
                normalized.append((str(tup[0]), tup[1], tup[2]))

    if not normalized:
        raise ValueError("build_nomad_upload_bundle requires at least one entry.")

    out_zip = pathlib.Path(zip_path)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    entry_rows: list[dict[str, Any]] = []
    files_written: list[str] = []

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(NOMAD_SCHEMA_FILENAME, render_nomad_schema_yaml())
        files_written.append(NOMAD_SCHEMA_FILENAME)

        import tempfile

        with tempfile.TemporaryDirectory(prefix="taris_nomad_") as td:
            td_path = pathlib.Path(td)
            for name, item, desc in normalized:
                if isinstance(item, (str, pathlib.Path)):
                    res = load_hdf5(item)
                else:
                    res = item
                paths = export_nomad_entry(
                    res,
                    td_path,
                    name,
                    include_full_tensors=include_full_tensors,
                    include_potentials=include_potentials,
                    description=desc,
                )
                for key in ("archive_json", "h5", "extxyz"):
                    p = paths[key]
                    zf.write(p, arcname=p.name)
                    files_written.append(p.name)

                arc = json.loads(paths["archive_json"].read_text(encoding="utf-8"))
                d = arc["data"]
                entry_rows.append(
                    {
                        "name": name,
                        "formula": d["structure"]["formula"],
                        "spectroscopy": d["inputs"]["spectroscopy"],
                        "level": d["inputs"]["core_level"] or "-",
                        "n_energies": int(d["t_matrix"]["n_energies"]),
                        "n_atoms": int(d["structure"]["n_atoms"]),
                        "n_empty_spheres": int(d["structure"]["n_empty_spheres"]),
                        "n_features": int(d["ml_descriptors"]["n_features"]),
                        "h5_bytes": int(paths["h5"].stat().st_size),
                        "archive_json_bytes": int(paths["archive_json"].stat().st_size),
                        "extxyz_bytes": int(paths["extxyz"].stat().st_size),
                    }
                )

        readme_text = _render_bundle_readme(bundle_title, entry_rows)
        zf.writestr("README_NOMAD.md", readme_text)
        files_written.append("README_NOMAD.md")

    return {
        "bundle_title": bundle_title,
        "zip_path": str(out_zip),
        "zip_bytes": int(out_zip.stat().st_size),
        "schema_file": NOMAD_SCHEMA_FILENAME,
        "n_entries": len(entry_rows),
        "entries": entry_rows,
        "files": files_written,
        "taris_version": str(taris_version()),
    }


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"NOMAD API HTTP {exc.code} at {url}: {detail}") from exc


def upload_to_nomad(
    zip_path: str | pathlib.Path,
    *,
    token: str | None = None,
    base_url: str = NOMAD_PROD_API,
    upload_name: str | None = None,
    publish: bool = False,
    wait: bool = True,
    poll_interval_s: float = 2.0,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Upload a `.zip` bundle to NOMAD via REST API v1 using pure Python stdlib."""
    tok = token or os.environ.get("NOMAD_TOKEN")
    if not tok:
        raise ValueError("Missing NOMAD authentication token. Pass token=... or set NOMAD_TOKEN env var.")

    p = pathlib.Path(zip_path)
    if not p.is_file():
        raise FileNotFoundError(f"Upload archive not found: {p}")

    api = base_url.rstrip("/")
    query = urllib.parse.urlencode({"upload_name": upload_name}) if upload_name else ""
    url = f"{api}/uploads" + (f"?{query}" if query else "")
    payload = p.read_bytes()
    headers = {
        "Authorization": f"Bearer {tok}",
        "Accept": "application/json",
        "Content-Type": "application/zip",
    }
    resp = _http_json(url, method="POST", headers=headers, data=payload, timeout_s=max(30.0, timeout_s))
    upload_id = resp.get("upload_id") or (resp.get("data") or {}).get("upload_id")
    if not upload_id:
        raise RuntimeError(f"NOMAD upload response missing upload_id: {resp}")

    status_resp = resp
    if wait:
        deadline = time.monotonic() + float(timeout_s)
        poll_headers = {"Authorization": f"Bearer {tok}", "Accept": "application/json"}
        while time.monotonic() < deadline:
            status_resp = _http_json(
                f"{api}/uploads/{upload_id}", method="GET", headers=poll_headers, timeout_s=30.0
            )
            info = status_resp.get("data", status_resp)
            if not info.get("process_running", False):
                break
            time.sleep(max(0.05, float(poll_interval_s)))

    info = status_resp.get("data", status_resp)
    if wait and info.get("process_running", False):
        raise TimeoutError(f"NOMAD upload {upload_id} is still processing after timeout_s={timeout_s}")

    pub_resp: dict[str, Any] | None = None
    if publish:
        pub_headers = {"Authorization": f"Bearer {tok}", "Accept": "application/json"}
        pub_resp = _http_json(
            f"{api}/uploads/{upload_id}/action/publish",
            method="POST",
            headers=pub_headers,
            data=b"",
            timeout_s=60.0,
        )

    info = status_resp.get("data", status_resp)
    return {
        "upload_id": upload_id,
        "base_url": api,
        "process_status": info.get("process_status"),
        "process_running": info.get("process_running"),
        "published": bool(publish and pub_resp is not None),
        "raw_upload": resp,
        "raw_status": status_resp,
        "raw_publish": pub_resp,
    }
