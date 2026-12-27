"""NeXus-style compressed HDF5 persistence for `korringa` simulation results.

Schema: ``korringa.hdf5/v1``
Groups:
  - ``/entry/instrument``
  - ``/entry/sample``
  - ``/entry/config``
  - ``/entry/results``
  - ``/entry/telemetry``
  - ``/entry/ml``

All `h5py` imports are strictly lazy so importing this module requires only
Python stdlib and NumPy.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path, PurePath
import sys
import tempfile
from typing import Any, Mapping

import numpy as np

HDF5_SCHEMA_VERSION = "korringa.hdf5/v1"


def is_hdf5_available() -> bool:
    """Return True if optional `h5py` is importable without importing it into `sys.modules`."""
    try:
        return importlib.util.find_spec("h5py") is not None
    except (ImportError, ValueError):
        return False


def _require_h5py() -> Any:
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("HDF5 I/O requires the optional `h5py` package (`pip install h5py`).") from exc
    if h5py is None:
        raise ImportError("HDF5 I/O requires the optional `h5py` package (`pip install h5py`).")
    return h5py


def _korringa_version() -> str:
    mod = sys.modules.get("korringa")
    if mod is not None and hasattr(mod, "version"):
        try:
            return str(mod.version())
        except Exception:
            pass
    try:
        return importlib.metadata.version("korringa")
    except importlib.metadata.PackageNotFoundError:
        return "0.5.0"


def _json_safe(obj: Any) -> Any:
    """Recursively convert Python/NumPy/korringa objects into JSON-serializable values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            return {"real": obj.real.tolist(), "imag": obj.imag.tolist()}
        return obj.tolist()
    if isinstance(obj, PurePath):
        return str(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "as_dict") and callable(obj.as_dict):
        return _json_safe(obj.as_dict())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _json_safe(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(asdict(obj))
    return str(obj)


def _to_mapping(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if hasattr(obj, "as_dict") and callable(obj.as_dict):
        return _json_safe(obj.as_dict())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _json_safe(obj.to_dict())
    if hasattr(obj, "to_json") and callable(obj.to_json):
        return json.loads(str(obj.to_json()))
    raise TypeError(f"Expected mapping or serializable object, got {type(obj).__name__}")


def _result_get(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _create_dataset(
    group: Any,
    name: str,
    data: Any,
    *,
    compression: str | None = "gzip",
    compression_opts: int | None = 4,
    dtype: Any = None,
) -> Any:
    arr = np.asarray(data, dtype=dtype) if dtype is not None else np.asarray(data)
    kwargs: dict[str, Any] = {}
    if compression is not None and arr.ndim >= 1 and arr.size > 0:
        kwargs["compression"] = compression
        if compression == "gzip" and compression_opts is not None:
            kwargs["compression_opts"] = int(compression_opts)
    return group.create_dataset(name, data=arr, **kwargs)


def _write_str_dataset(group: Any, name: str, text: str, str_dtype: Any) -> Any:
    return group.create_dataset(name, data=text, dtype=str_dtype)


def _read_str_dataset(ds: Any) -> str:
    raw = ds.asstr()[()] if hasattr(ds, "asstr") else ds[()]
    if isinstance(raw, np.ndarray):
        raw = raw.item()
    if isinstance(raw, (bytes, np.bytes_)):
        return raw.decode("utf-8")
    return str(raw)


def _read_str_list(ds: Any) -> list[str]:
    vals = ds[...]
    return [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in vals]


def _extract_scalar_attr(value: Any) -> str | int | float | bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, str):
        return value
    return None


def _extract_timings(result: Any) -> list[dict[str, Any]]:
    raw = _result_get(result, "timings", None) or []
    out: list[dict[str, Any]] = []
    for entry in raw:
        if isinstance(entry, Mapping):
            out.append({str(k): _json_safe(v) for k, v in entry.items()})
        elif hasattr(entry, "as_dict"):
            out.append(_json_safe(entry.as_dict()))
        elif is_dataclass(entry) and not isinstance(entry, type):
            out.append(_json_safe(asdict(entry)))
        else:
            # Handle simple attribute-bearing timing objects
            d: dict[str, Any] = {}
            for key in (
                "total_ms",
                "solve_ms",
                "propagator_build_ms",
                "fmm_build_ms",
                "preconditioner_ms",
                "post_ms",
                "host_rss_mib",
                "gpu_vram_mib",
                "iterations",
                "device_used",
                "precision_used",
                "method_used",
                "requested_method",
                "propagator_used",
                "formulation_used",
                "simd_isa_used",
                "final_rel_residual",
                "estimated_spectral_radius",
                "fallback_reason",
            ):
                if hasattr(entry, key):
                    d[key] = _json_safe(getattr(entry, key))
            if d:
                out.append(d)
    return out


def _extract_certificates(result: Any) -> list[dict[str, Any]]:
    raw = _result_get(result, "certificates", None) or []
    out: list[dict[str, Any]] = []
    for cert in raw:
        if isinstance(cert, Mapping):
            out.append({str(k): _json_safe(v) for k, v in cert.items()})
        elif is_dataclass(cert) and not isinstance(cert, type):
            out.append(_json_safe(asdict(cert)))
        else:
            as_dict_fn = getattr(cert, "as_dict", None)
            if callable(as_dict_fn):
                out.append(_json_safe(as_dict_fn()))
    return out


def _summarize_telemetry(
    timings: list[dict[str, Any]],
    certificates: list[dict[str, Any]],
) -> dict[str, Any]:
    def _num(entry: Mapping[str, Any], key: str, default: float = 0.0) -> float:
        val = entry.get(key, default)
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    def _str(entry: Mapping[str, Any], key: str, default: str = "unknown") -> str:
        val = entry.get(key, default)
        return default if val is None else str(val)

    first = timings[0] if timings else {}
    dwr_bound: float | None = None
    if certificates:
        dwr_bound = max(_num(c, "dwr_functional_bound", 0.0) for c in certificates)

    return {
        "total_ms": float(sum(_num(t, "total_ms") for t in timings)),
        "solve_ms": float(sum(_num(t, "solve_ms") for t in timings)),
        "propagator_build_ms": float(sum(_num(t, "propagator_build_ms") for t in timings)),
        "fmm_build_ms": float(sum(_num(t, "fmm_build_ms") for t in timings)),
        "preconditioner_ms": float(sum(_num(t, "preconditioner_ms") for t in timings)),
        "post_ms": float(sum(_num(t, "post_ms") for t in timings)),
        "host_rss_mib": max((_num(t, "host_rss_mib") for t in timings), default=0.0),
        "gpu_vram_mib": max((_num(t, "gpu_vram_mib") for t in timings), default=0.0),
        "iterations": int(sum(int(_num(t, "iterations")) for t in timings)),
        "device_used": _str(first, "device_used"),
        "precision_used": _str(first, "precision_used"),
        "method_used": _str(first, "method_used"),
        "requested_method": _str(first, "requested_method"),
        "propagator_used": _str(first, "propagator_used"),
        "formulation_used": _str(first, "formulation_used"),
        "simd_isa_used": _str(first, "simd_isa_used"),
        "final_rel_residual": _num(first, "final_rel_residual"),
        "estimated_spectral_radius": _num(first, "estimated_spectral_radius"),
        "fallback_reason": _str(first, "fallback_reason", ""),
        "dwr_functional_bound": dwr_bound,
    }


def save_result_hdf5(
    result: Any,
    path: str | Path,
    *,
    cluster: Any = None,
    config: Any = None,
    metadata: Mapping[str, Any] | None = None,
    ml_descriptors: Mapping[str, Any] | None = None,
    compression: str | None = "gzip",
    compression_opts: int | None = 4,
) -> Path:
    """Save a `SimulationResult` (or result dict) to a NeXus-style HDF5 file atomically.

    Writes to a temporary file in the destination directory and atomically replaces
    ``path`` via :func:`os.replace` so readers never observe partial files.
    """
    h5py = _require_h5py()
    str_dtype = h5py.string_dtype(encoding="utf-8")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    per_emitter = _result_get(result, "per_emitter_intensity", None)
    detector_amps = _result_get(result, "detector_amps", None)
    scan_type = str(_result_get(result, "scan_type", "unknown"))
    grid_shape_raw = _result_get(result, "grid_shape", None)
    grid_shape = tuple(int(s) for s in (grid_shape_raw if grid_shape_raw is not None else intensity.shape))

    timings = _extract_timings(result)
    certificates = _extract_certificates(result)
    telemetry_summary = _summarize_telemetry(timings, certificates)

    res_meta_raw = _result_get(result, "metadata", None)
    merged_meta: dict[str, Any] = {}
    if isinstance(res_meta_raw, Mapping):
        merged_meta.update({str(k): _json_safe(v) for k, v in res_meta_raw.items()})
    if metadata is not None:
        merged_meta.update({str(k): _json_safe(v) for k, v in metadata.items()})

    cfg_dict = _to_mapping(config)
    cluster_dict = _to_mapping(cluster)
    ml_dict = _to_mapping(ml_descriptors)
    k_ver = _korringa_version()
    created_utc = datetime.now(timezone.utc).isoformat()

    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with h5py.File(tmp_path, "w") as f:
            f.attrs["NX_class"] = "NXroot"
            f.attrs["default"] = "entry"
            f.attrs["schema_version"] = HDF5_SCHEMA_VERSION
            f.attrs["korringa_version"] = k_ver
            f.attrs["created_utc"] = created_utc

            entry = f.create_group("entry")
            entry.attrs["NX_class"] = "NXentry"
            entry.attrs["definition"] = "NXspectroscopy"
            entry.attrs["scan_type"] = scan_type
            entry.attrs["grid_shape"] = np.asarray(grid_shape, dtype=np.int64)
            entry.attrs["default"] = "results"

            # /entry/instrument
            inst = entry.create_group("instrument")
            inst.attrs["NX_class"] = "NXinstrument"
            inst.attrs["program_name"] = "korringa"
            inst.attrs["program_version"] = k_ver
            inst.attrs["device_used"] = telemetry_summary["device_used"]
            inst.attrs["precision_used"] = telemetry_summary["precision_used"]
            inst.attrs["propagator_used"] = telemetry_summary["propagator_used"]
            inst.attrs["method_used"] = telemetry_summary["method_used"]
            inst.attrs["formulation_used"] = telemetry_summary["formulation_used"]
            inst.attrs["simd_isa_used"] = telemetry_summary["simd_isa_used"]
            if cfg_dict is not None:
                pot = cfg_dict.get("potential")
                post = cfg_dict.get("post")
                if isinstance(pot, Mapping):
                    for key in ("xc_model", "mt_rule", "imfp_model", "v0_model", "emitter_screening"):
                        val = _extract_scalar_attr(pot.get(key))
                        if val is not None:
                            inst.attrs[key] = val
                if isinstance(post, Mapping):
                    for key in ("barrier_model", "pol_mode"):
                        val = _extract_scalar_attr(post.get(key))
                        if val is not None:
                            inst.attrs[key] = val
            t_conv = merged_meta.get("t_convention")
            if t_conv is None and isinstance(cfg_dict, Mapping):
                t_conv = (
                    cfg_dict.get("metadata", {}).get("t_convention")
                    if isinstance(cfg_dict.get("metadata"), Mapping)
                    else None
                )
            if t_conv is not None:
                inst.attrs["t_convention"] = str(t_conv)

            # /entry/sample
            sample = entry.create_group("sample")
            sample.attrs["NX_class"] = "NXsample"
            if cluster_dict is not None:
                sample.attrs["present"] = True
                if "symbols" in cluster_dict and cluster_dict["symbols"] is not None:
                    syms = [str(s) for s in cluster_dict["symbols"]]
                    sample.create_dataset(
                        "symbols",
                        data=np.array(syms, dtype=object),
                        dtype=str_dtype,
                    )
                    sample.attrs["n_atoms"] = int(len(syms))
                pos_raw = cluster_dict.get("positions", cluster_dict.get("positions_angstrom"))
                if pos_raw is not None:
                    pos_arr = np.asarray(pos_raw, dtype=np.float64)
                    _create_dataset(
                        sample,
                        "positions_angstrom",
                        pos_arr,
                        compression=compression,
                        compression_opts=compression_opts,
                    )
                    sample.attrs["n_atoms"] = int(pos_arr.shape[0])
                for key in ("emitter_index", "z_surf", "V0_eV", "temperature_K", "debye_temp_K", "l_max"):
                    val = _extract_scalar_attr(cluster_dict.get(key))
                    if val is not None:
                        sample.attrs[key] = val
                _write_str_dataset(
                    sample,
                    "cluster_json",
                    json.dumps(cluster_dict, sort_keys=True),
                    str_dtype,
                )
            else:
                sample.attrs["present"] = False
                _write_str_dataset(sample, "cluster_json", "null", str_dtype)

            # /entry/config
            cfg_grp = entry.create_group("config")
            cfg_grp.attrs["NX_class"] = "NXparameters"
            if cfg_dict is not None:
                cfg_grp.attrs["present"] = True
                _write_str_dataset(
                    cfg_grp,
                    "config_json",
                    json.dumps(cfg_dict, sort_keys=True),
                    str_dtype,
                )
                for sec_name, field_name, attr_name in (
                    ("propagator", "mode", "propagator_mode"),
                    ("propagator", "precision", "propagator_precision"),
                    ("propagator", "device", "propagator_device"),
                    ("solver", "method", "solver_method"),
                    ("solver", "formulation", "solver_formulation"),
                    ("solver", "precision", "solver_precision"),
                    ("solver", "device", "solver_device"),
                    ("post", "barrier_model", "barrier_model"),
                    ("potential", "xc_model", "xc_model"),
                ):
                    sec = cfg_dict.get(sec_name)
                    if isinstance(sec, Mapping):
                        val = _extract_scalar_attr(sec.get(field_name))
                        if val is not None:
                            cfg_grp.attrs[attr_name] = val
            else:
                cfg_grp.attrs["present"] = False
                _write_str_dataset(cfg_grp, "config_json", "null", str_dtype)

            # /entry/results
            res_grp = entry.create_group("results")
            res_grp.attrs["NX_class"] = "NXdata"
            res_grp.attrs["signal"] = "intensity"
            res_grp.attrs["scan_type"] = scan_type
            _create_dataset(
                res_grp,
                "energies_eV",
                energies_eV,
                compression=compression,
                compression_opts=compression_opts,
            )
            _create_dataset(
                res_grp, "theta_deg", theta_deg, compression=compression, compression_opts=compression_opts
            )
            _create_dataset(
                res_grp, "phi_deg", phi_deg, compression=compression, compression_opts=compression_opts
            )
            _create_dataset(
                res_grp, "intensity", intensity, compression=compression, compression_opts=compression_opts
            )
            _create_dataset(res_grp, "i0", i0, compression=compression, compression_opts=compression_opts)
            _create_dataset(res_grp, "chi", chi, compression=compression, compression_opts=compression_opts)
            if per_emitter is not None:
                _create_dataset(
                    res_grp,
                    "per_emitter_intensity",
                    np.asarray(per_emitter, dtype=np.float64),
                    compression=compression,
                    compression_opts=compression_opts,
                )
            if detector_amps is not None:
                _create_dataset(
                    res_grp,
                    "detector_amps",
                    np.asarray(detector_amps, dtype=np.complex128),
                    compression=compression,
                    compression_opts=compression_opts,
                )

            # /entry/telemetry
            tel_grp = entry.create_group("telemetry")
            tel_grp.attrs["NX_class"] = "NXnote"
            _write_str_dataset(tel_grp, "timings_json", json.dumps(timings, sort_keys=True), str_dtype)
            _write_str_dataset(
                tel_grp, "certificates_json", json.dumps(certificates, sort_keys=True), str_dtype
            )
            _write_str_dataset(tel_grp, "metadata_json", json.dumps(merged_meta, sort_keys=True), str_dtype)
            for key, val in telemetry_summary.items():
                if val is not None:
                    tel_grp.attrs[key] = val

            # /entry/ml
            ml_grp = entry.create_group("ml")
            ml_grp.attrs["NX_class"] = "NXcollection"
            if ml_dict is not None:
                ml_grp.attrs["present"] = True
                _write_str_dataset(
                    ml_grp,
                    "descriptors_json",
                    json.dumps(ml_dict, sort_keys=True),
                    str_dtype,
                )
                fv = ml_dict.get("feature_vector")
                if fv is not None:
                    _create_dataset(
                        ml_grp,
                        "feature_vector",
                        np.asarray(fv, dtype=np.float64),
                        compression=compression,
                        compression_opts=compression_opts,
                    )
                fn = ml_dict.get("feature_names")
                if fn is not None:
                    ml_grp.create_dataset(
                        "feature_names",
                        data=np.array([str(x) for x in fn], dtype=object),
                        dtype=str_dtype,
                    )
            else:
                ml_grp.attrs["present"] = False
                _write_str_dataset(ml_grp, "descriptors_json", "null", str_dtype)

            f.flush()

        # Ensure file data reaches disk before atomic rename.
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


def load_result_hdf5(path: str | Path) -> dict[str, Any]:
    """Load a `korringa.hdf5/v1` archive into a plain Python/NumPy dictionary."""
    h5py = _require_h5py()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"HDF5 archive not found: {p}")

    with h5py.File(p, "r") as f:
        schema_version = str(f.attrs.get("schema_version", ""))
        if not schema_version.startswith("korringa.hdf5/"):
            raise ValueError(f"Unsupported or missing HDF5 schema_version={schema_version!r} in {p}")
        if "entry" not in f:
            raise ValueError(f"Missing `/entry` group in korringa HDF5 file {p}")

        korringa_version = str(f.attrs.get("korringa_version", "unknown"))
        created_utc = str(f.attrs.get("created_utc", ""))

        entry = f["entry"]
        scan_type = str(entry.attrs.get("scan_type", "unknown"))
        grid_shape = tuple(int(s) for s in entry.attrs.get("grid_shape", ()))

        res_grp = entry["results"]
        energies_eV = np.asarray(res_grp["energies_eV"], dtype=np.float64)
        theta_deg = np.asarray(res_grp["theta_deg"], dtype=np.float64)
        phi_deg = np.asarray(res_grp["phi_deg"], dtype=np.float64)
        intensity = np.asarray(res_grp["intensity"], dtype=np.float64)
        i0 = np.asarray(res_grp["i0"], dtype=np.float64)
        chi = np.asarray(res_grp["chi"], dtype=np.float64)
        per_emitter = (
            np.asarray(res_grp["per_emitter_intensity"], dtype=np.float64)
            if "per_emitter_intensity" in res_grp
            else None
        )
        detector_amps = (
            np.asarray(res_grp["detector_amps"], dtype=np.complex128) if "detector_amps" in res_grp else None
        )

        # Config
        cfg_json = "null"
        cfg_obj: dict[str, Any] | None = None
        if "config" in entry and "config_json" in entry["config"]:
            cfg_json = _read_str_dataset(entry["config"]["config_json"])
            loaded_cfg = json.loads(cfg_json)
            cfg_obj = loaded_cfg if isinstance(loaded_cfg, dict) else None

        # Cluster
        cluster_json = "null"
        cluster_obj: dict[str, Any] | None = None
        if "sample" in entry and "cluster_json" in entry["sample"]:
            cluster_json = _read_str_dataset(entry["sample"]["cluster_json"])
            loaded_cl = json.loads(cluster_json)
            cluster_obj = loaded_cl if isinstance(loaded_cl, dict) else None
        if cluster_obj is None and "sample" in entry and bool(entry["sample"].attrs.get("present", False)):
            sgrp = entry["sample"]
            cluster_obj = {}
            if "symbols" in sgrp:
                cluster_obj["symbols"] = _read_str_list(sgrp["symbols"])
            if "positions_angstrom" in sgrp:
                cluster_obj["positions"] = np.asarray(sgrp["positions_angstrom"], dtype=np.float64).tolist()

        # Telemetry & metadata
        tel_grp = entry["telemetry"]
        timings = json.loads(_read_str_dataset(tel_grp["timings_json"])) if "timings_json" in tel_grp else []
        certificates = (
            json.loads(_read_str_dataset(tel_grp["certificates_json"]))
            if "certificates_json" in tel_grp
            else []
        )
        metadata = (
            json.loads(_read_str_dataset(tel_grp["metadata_json"])) if "metadata_json" in tel_grp else {}
        )
        telemetry: dict[str, Any] = {}
        for k, v in tel_grp.attrs.items():
            if k == "NX_class":
                continue
            telemetry[str(k)] = _json_safe(v)

        # ML descriptors
        ml_descriptors: dict[str, Any] | None = None
        if "ml" in entry and "descriptors_json" in entry["ml"]:
            raw_ml = json.loads(_read_str_dataset(entry["ml"]["descriptors_json"]))
            ml_descriptors = raw_ml if isinstance(raw_ml, dict) else None
            if ml_descriptors is None and bool(entry["ml"].attrs.get("present", False)):
                ml_descriptors = {}
            if ml_descriptors is not None:
                if "feature_vector" in entry["ml"] and "feature_vector" not in ml_descriptors:
                    ml_descriptors["feature_vector"] = np.asarray(
                        entry["ml"]["feature_vector"], dtype=np.float64
                    ).tolist()
                if "feature_names" in entry["ml"] and "feature_names" not in ml_descriptors:
                    ml_descriptors["feature_names"] = _read_str_list(entry["ml"]["feature_names"])

    return {
        "schema_version": schema_version,
        "korringa_version": korringa_version,
        "created_utc": created_utc,
        "scan_type": scan_type,
        "grid_shape": grid_shape or tuple(int(s) for s in intensity.shape),
        "energies_eV": energies_eV,
        "theta_deg": theta_deg,
        "phi_deg": phi_deg,
        "intensity": intensity,
        "i0": i0,
        "intensity_direct": i0,
        "chi": chi,
        "per_emitter_intensity": per_emitter,
        "detector_amps": detector_amps,
        "timings": timings,
        "certificates": certificates,
        "telemetry": telemetry,
        "config": cfg_obj,
        "config_json": cfg_json,
        "cluster": cluster_obj,
        "cluster_json": cluster_json,
        "metadata": metadata,
        "ml_descriptors": ml_descriptors,
    }


__all__ = [
    "HDF5_SCHEMA_VERSION",
    "is_hdf5_available",
    "load_result_hdf5",
    "save_result_hdf5",
]
