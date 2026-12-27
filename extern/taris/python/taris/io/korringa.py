"""Korringa (0.1.2) native `.npz` bundle exporter and loader (`taris.korringa_bundle/v1`)."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

from .._lib import version as taris_version

KORRINGA_BUNDLE_SCHEMA = "taris.korringa_bundle/v1"
E1_INCLUDES_PHASE_FACTOR = True
E1_PHASE_NOTE = (
    "Continuum radial wavefunctions are normalized at R_MT as "
    "P_l(R_MT)/R_MT = j_l(k*R_MT) + i*t_l*h_l^+(k*R_MT) = "
    "exp(i*delta_l)*[cos(delta_l)*j_l(k*R_MT) - sin(delta_l)*y_l(k*R_MT)]. "
    "Therefore exp(i*delta_{l_f}) IS already included in e1, e1_so, e2, and e2_so "
    "(and scaled by sqrt(S0^2) when s02 != 1.0). Units: e1/e1_so in Bohr, e2/e2_so in Bohr^2."
)
V0_SNELL_NOTE = (
    "v0_snell_ev = (ef_tr_ry - Re(v0_ry)) * RY_TO_EV, satisfying "
    "E_int = Re(E_tot - V0) = energies_ext_ev + v0_snell_ev."
)


def _normalize_npz_path(path: str | pathlib.Path) -> pathlib.Path:
    out_path = pathlib.Path(path)
    if out_path.suffix.lower() != ".npz":
        out_path = out_path.with_suffix(out_path.suffix + ".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def export_korringa(
    result,
    path: str | pathlib.Path,
    *,
    t_convention: str = "edac",
    compressed: bool = True,
) -> pathlib.Path:
    """Export a `TarisResult` to a self-describing `.npz` bundle for `korringa (0.1.2)`.

    Parameters
    ----------
    result : TarisResult
        Completed Taris single-site calculation.
    path : str | pathlib.Path
        Destination file path (`.npz` is appended if absent).
    t_convention : {"edac", "kkr"}, default "edac"
        - ``"edac"``: dimensionless ``t_l = exp(i*delta_l) * sin(delta_l)``.
        - ``"kkr"``: ``t_l^{KKR} = -exp(i*delta_l) * sin(delta_l) / k_tilde_angstrom`` (Angstrom).
    compressed : bool, default True
        Use `numpy.savez_compressed` when True, `numpy.savez` otherwise.
    """
    conv = str(t_convention).strip().lower()
    if conv not in ("edac", "kkr"):
        raise ValueError(f"Unsupported t_convention={t_convention!r}; expected 'edac' or 'kkr'.")

    out_path = _normalize_npz_path(path)
    cl = result.cluster
    mt = result.muffintin
    tm = result.tmatrix
    n_e = int(tm.n_energies)

    k_tilde = tm.k_tilde_angstrom
    t_raw = tm.t_all
    tm_raw = tm.t_minus_all
    d_raw = tm.delta_all
    dm_raw = tm.delta_minus_all

    if conv == "kkr":
        k_bcast = k_tilde[:, None, None]
        t_out = np.ascontiguousarray(-t_raw / k_bcast, dtype=np.complex128)
        tm_out = np.ascontiguousarray(-tm_raw / k_bcast, dtype=np.complex128)
        t_units = "Angstrom"
        t_formula = "-exp(i*delta_l)*sin(delta_l) / k_tilde_angstrom"
    else:
        t_out = np.ascontiguousarray(t_raw, dtype=np.complex128)
        tm_out = np.ascontiguousarray(tm_raw, dtype=np.complex128)
        t_units = "dimensionless"
        t_formula = "exp(i*delta_l)*sin(delta_l)"

    rad = result.radial
    has_radial = rad is not None
    if rad is not None:
        e1 = np.ascontiguousarray(rad.e1, dtype=np.complex128)
        e1_so = np.ascontiguousarray(rad.e1_so, dtype=np.complex128)
        e2 = np.ascontiguousarray(rad.e2, dtype=np.complex128)
        e2_so = np.ascontiguousarray(rad.e2_so, dtype=np.complex128)
        rad_n0 = int(rad.n0)
        rad_l0 = int(rad.l0)
        rad_proto_idx = int(rad.proto_idx)
        rad_s02 = float(getattr(rad, "s02", 1.0))
    else:
        e1 = np.zeros((n_e, 0), dtype=np.complex128)
        e1_so = np.zeros((n_e, 0), dtype=np.complex128)
        e2 = np.zeros((n_e, 0), dtype=np.complex128)
        e2_so = np.zeros((n_e, 0), dtype=np.complex128)
        rad_n0 = -1
        rad_l0 = -1
        rad_proto_idx = -1
        rad_s02 = 1.0

    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray(KORRINGA_BUNDLE_SCHEMA),
        "taris_version": np.asarray(str(taris_version())),
        "spectroscopy": np.asarray(str(result.spectroscopy)),
        "relativity": np.asarray(str(result.relativity)),
        "xc": np.asarray(str(result.xc)),
        "level": np.asarray("" if result.level is None else str(result.level)),
        "energies_ext_ev": np.ascontiguousarray(tm.energies_ev, dtype=np.float64),
        "k_tilde_angstrom": np.ascontiguousarray(k_tilde, dtype=np.complex128),
        "imfp_angstrom": np.ascontiguousarray(tm.imfp_angstrom, dtype=np.float64),
        "v0_snell_ev": np.ascontiguousarray(tm.v0_snell_ev, dtype=np.float64),
        "v_mt0_ev": np.asarray(float(tm.v_mt0_ev), dtype=np.float64),
        "v0_ev": np.ascontiguousarray(tm.v0_ev, dtype=np.complex128),
        "ef_tr_ev": np.asarray(float(tm.ef_tr_ev), dtype=np.float64),
        "v0_snell_note": np.asarray(V0_SNELL_NOTE),
        "atom_to_proto": np.ascontiguousarray(mt.atom_to_proto, dtype=np.int32),
        "lmax_used": np.ascontiguousarray(tm.lmax_used, dtype=np.int32),
        "delta": np.ascontiguousarray(d_raw, dtype=np.complex128),
        "delta_minus": np.ascontiguousarray(dm_raw, dtype=np.complex128),
        "t": t_out,
        "t_minus": tm_out,
        "t_convention": np.asarray(conv),
        "t_units": np.asarray(t_units),
        "t_formula": np.asarray(t_formula),
        "wave_convention": np.asarray("exp(+i*k*r)"),
        "has_radial": np.asarray(bool(has_radial), dtype=np.bool_),
        "e1": e1,
        "e1_so": e1_so,
        "e2": e2,
        "e2_so": e2_so,
        "e1_units": np.asarray("Bohr"),
        "e2_units": np.asarray("Bohr^2"),
        "e1_includes_phase_factor": np.asarray(E1_INCLUDES_PHASE_FACTOR, dtype=np.bool_),
        "e1_phase_note": np.asarray(E1_PHASE_NOTE),
        "radial_n0": np.asarray(rad_n0, dtype=np.int32),
        "radial_l0": np.asarray(rad_l0, dtype=np.int32),
        "radial_proto_idx": np.asarray(rad_proto_idx, dtype=np.int32),
        "radial_s02": np.asarray(rad_s02, dtype=np.float64),
        "positions_angstrom": np.ascontiguousarray(cl.positions_angstrom, dtype=np.float64),
        "symbols": np.asarray(list(cl.symbols), dtype=str),
        "atomic_numbers": np.ascontiguousarray(cl.atomic_numbers, dtype=np.int32),
        "absorber_index": np.asarray(int(cl.absorber_index), dtype=np.int32),
        "z_surf_angstrom": np.asarray(
            np.nan if cl.z_surf_angstrom is None else float(cl.z_surf_angstrom), dtype=np.float64
        ),
        "temperature_K": np.asarray(
            np.nan if cl.temperature_K is None else float(cl.temperature_K), dtype=np.float64
        ),
        "debye_temp_K": np.asarray(
            np.nan if cl.debye_temp_K is None else float(cl.debye_temp_K), dtype=np.float64
        ),
        "metadata_json": np.asarray(json.dumps(cl.metadata or {}, sort_keys=True)),
    }

    saver = np.savez_compressed if compressed else np.savez
    saver(str(out_path), **payload)
    return out_path


def load_korringa(path: str | pathlib.Path) -> dict[str, Any]:
    """Load a `taris.korringa_bundle/v1` `.npz` archive into a plain Python dictionary."""
    str_keys = {
        "schema_version",
        "taris_version",
        "spectroscopy",
        "relativity",
        "xc",
        "level",
        "v0_snell_note",
        "t_convention",
        "t_units",
        "t_formula",
        "wave_convention",
        "e1_units",
        "e2_units",
        "e1_phase_note",
        "metadata_json",
    }
    bool_keys = {"has_radial", "e1_includes_phase_factor"}
    int_keys = {"radial_n0", "radial_l0", "radial_proto_idx", "absorber_index"}
    float_keys = {"v_mt0_ev", "ef_tr_ev", "radial_s02"}
    opt_float_keys = {"z_surf_angstrom", "temperature_K", "debye_temp_K"}

    out: dict[str, Any] = {}
    with np.load(str(path), allow_pickle=False) as data:
        for key in data.files:
            val = data[key]
            if key in str_keys:
                out[key] = str(val.item())
            elif key in bool_keys:
                out[key] = bool(val.item())
            elif key in int_keys:
                out[key] = int(val.item())
            elif key in float_keys:
                out[key] = float(val.item())
            elif key in opt_float_keys:
                fv = float(val.item())
                out[key] = fv if np.isfinite(fv) else None
            elif key == "symbols":
                out[key] = [str(s) for s in val.tolist()]
            else:
                out[key] = np.asarray(val)
    if "level" in out and out["level"] == "":
        out["level"] = None
    out["metadata"] = json.loads(out["metadata_json"]) if "metadata_json" in out else {}
    return out
