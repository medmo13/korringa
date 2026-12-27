"""NOMAD / NeXus compressed HDF5 reader, writer, JSON archive exporter, and ML DatasetWriter."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import pathlib
from typing import Any

import numpy as np

from .._lib import version as taris_version
from ..continuum import LmaxMode, PrototypeTMatrix, RelativisticMode, TMatrixResult
from ..descriptors import extract_descriptors
from ..muffintin import Cluster, MuffinTinResult, PrototypePotential, XcType
from ..radial import RadialIntegralsResult, SpectroscopyType


def _require_h5py():
    try:
        import h5py

        return h5py
    except ImportError as exc:
        raise ImportError("HDF5 export requires h5py (`pip install h5py`).") from exc


def _write_result_to_group(
    grp,
    result,
    *,
    compression: str = "gzip",
    compression_opts: int = 4,
    include_descriptors: bool = True,
    include_potentials: bool = True,
    notes: str | None = None,
) -> dict[str, Any] | None:
    h5py = _require_h5py()
    str_dtype = h5py.string_dtype(encoding="utf-8")

    grp.attrs["NX_class"] = "NXentry"
    grp.attrs["definition"] = "NXspectroscopy"
    grp.attrs["taris_version"] = str(taris_version())
    grp.attrs["relativity"] = str(result.relativity)
    grp.attrs["spectroscopy"] = str(result.spectroscopy)
    grp.attrs["xc"] = str(result.xc)
    grp.attrs["level"] = "" if result.level is None else str(result.level)
    grp.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    if notes is not None:
        grp.attrs["notes"] = str(notes)

    cfg = getattr(result, "config", None)
    if cfg is not None and hasattr(cfg, "to_json"):
        grp.create_dataset("config_json", data=cfg.to_json(), dtype=str_dtype)
    grp.create_dataset("telemetry_json", data=json.dumps(result.telemetry, sort_keys=True), dtype=str_dtype)

    # Sample geometry & site configuration
    cl = result.cluster
    sgrp = grp.create_group("sample")
    sgrp.attrs["NX_class"] = "NXsample"
    sgrp.attrs["absorber_index"] = int(cl.absorber_index)
    sgrp.attrs["n_atoms"] = int(cl.n_atoms)
    sgrp.create_dataset("symbols", data=np.array(cl.symbols, dtype=object), dtype=str_dtype)
    sgrp.create_dataset(
        "positions_angstrom",
        data=np.asarray(cl.positions_angstrom, dtype=np.float64),
        compression=compression,
        compression_opts=compression_opts,
    )
    sgrp.create_dataset("atomic_numbers", data=cl.atomic_numbers, dtype=np.int32)
    if cl.ionicity is not None:
        sgrp.create_dataset("ionicity", data=np.asarray(cl.ionicity, dtype=np.float64))
    if cl.charge_relaxation is not None:
        sgrp.create_dataset("charge_relaxation", data=np.asarray(cl.charge_relaxation, dtype=np.int32))
    if cl.core_hole_labels is not None:
        holes = ["" if h is None else str(h) for h in cl.core_hole_labels]
        sgrp.create_dataset("core_hole_labels", data=np.array(holes, dtype=object), dtype=str_dtype)
    if cl.core_hole_fraction is not None:
        sgrp.create_dataset("core_hole_fraction", data=np.asarray(cl.core_hole_fraction, dtype=np.float64))
    if cl.r_mt_angstrom is not None:
        sgrp.create_dataset("r_mt_angstrom", data=np.asarray(cl.r_mt_angstrom, dtype=np.float64))
    if cl.overlap_override is not None:
        sgrp.create_dataset("overlap_override", data=np.asarray(cl.overlap_override, dtype=np.float64))
    if cl.z_surf_angstrom is not None:
        sgrp.attrs["z_surf_angstrom"] = float(cl.z_surf_angstrom)
    if cl.temperature_K is not None:
        sgrp.attrs["temperature_K"] = float(cl.temperature_K)
    if cl.debye_temp_K is not None:
        sgrp.attrs["debye_temp_K"] = float(cl.debye_temp_K)
    if cl.metadata:
        sgrp.attrs["metadata_json"] = json.dumps(cl.metadata, sort_keys=True)

    # Muffin-tin potential metadata + optional compressed radial arrays
    mt = result.muffintin
    mgrp = grp.create_group("muffintin")
    mgrp.attrs["NX_class"] = "NXprocess"
    mgrp.attrs["n_atoms"] = int(mt.n_atoms)
    mgrp.attrs["n_prototypes"] = int(mt.n_prototypes)
    mgrp.attrs["v_cons_ry"] = float(mt.v_cons_ry)
    mgrp.attrs["rho_int"] = float(mt.rho_int)
    mgrp.attrs["rs_int"] = float(mt.rs_int)
    mgrp.attrs["ef_tr_ry"] = float(mt.ef_tr_ry)
    mgrp.attrs["xc_mode"] = int(mt.xc_mode)
    mgrp.create_dataset("atom_to_proto", data=np.asarray(mt.atom_to_proto, dtype=np.int64))
    pgrp = mgrp.create_group("prototypes")
    for ip, p in enumerate(mt.prototypes):
        pg = pgrp.create_group(f"proto_{ip}")
        pg.attrs["proto_index"] = int(p.proto_index)
        pg.attrs["z"] = int(p.z)
        pg.attrs["symbol"] = str(p.symbol)
        pg.attrs["r_mt_bohr"] = float(p.r_mt_bohr)
        pg.attrs["r_ws_bohr"] = float(p.r_ws_bohr)
        if include_potentials:
            pg.create_dataset(
                "r_bohr", data=p.r_bohr, compression=compression, compression_opts=compression_opts
            )
            pg.create_dataset(
                "rho_rad", data=p.rho_rad, compression=compression, compression_opts=compression_opts
            )
            pg.create_dataset(
                "v_coul_ry", data=p.v_coul_ry, compression=compression, compression_opts=compression_opts
            )

    # Continuum T-matrix NeXus NXdata group
    tm = result.tmatrix
    lmax_mat = tm.lmax_used
    t_arr = tm.t_all
    tm_arr = tm.t_minus_all
    d_arr = tm.delta_all
    dm_arr = tm.delta_minus_all

    dgrp = grp.create_group("data")
    dgrp.attrs["NX_class"] = "NXdata"
    dgrp.attrs["signal"] = "t_real"
    dgrp.attrs["axes"] = ["energies_ev"]
    dgrp.attrs["rel_mode"] = int(tm.rel_mode)
    dgrp.attrs["lmax_mode"] = int(tm.lmax_mode)
    dgrp.attrs["max_l_global"] = int(tm.max_l_global)
    dgrp.create_dataset("energies_ev", data=tm.energies_ev)
    dgrp.create_dataset("energies_ry", data=tm.energies_ry)
    dgrp.create_dataset("k_eff_real", data=np.real(tm.k_eff))
    dgrp.create_dataset("k_eff_imag", data=np.imag(tm.k_eff))
    dgrp.create_dataset("v0_real_ry", data=np.real(tm.v0_ry))
    dgrp.create_dataset("v0_imag_ry", data=np.imag(tm.v0_ry))
    dgrp.create_dataset("imfp_angstrom", data=tm.imfp_angstrom)
    dgrp.create_dataset("lmax_used", data=lmax_mat)
    for name, arr in (
        ("t_real", np.real(t_arr)),
        ("t_imag", np.imag(t_arr)),
        ("t_minus_real", np.real(tm_arr)),
        ("t_minus_imag", np.imag(tm_arr)),
        ("delta_real", np.real(d_arr)),
        ("delta_imag", np.imag(d_arr)),
        ("delta_minus_real", np.real(dm_arr)),
        ("delta_minus_imag", np.imag(dm_arr)),
    ):
        dgrp.create_dataset(name, data=arr, compression=compression, compression_opts=compression_opts)

    if result.radial is not None:
        rad = result.radial
        rgrp = grp.create_group("radial")
        rgrp.attrs["NX_class"] = "NXdata"
        rgrp.attrs["spectroscopy"] = int(rad.spectroscopy)
        rgrp.attrs["level_label"] = str(rad.level_label)
        rgrp.attrs["proto_idx"] = int(rad.proto_idx)
        rgrp.attrs["n0"] = int(rad.n0)
        rgrp.attrs["l0"] = int(rad.l0)
        rgrp.attrs["s02"] = float(getattr(rad, "s02", 1.0))
        for name, arr in (
            ("e1_real", np.real(rad.e1)),
            ("e1_imag", np.imag(rad.e1)),
            ("e2_real", np.real(rad.e2)),
            ("e2_imag", np.imag(rad.e2)),
            ("e1_so_real", np.real(rad.e1_so)),
            ("e1_so_imag", np.imag(rad.e1_so)),
            ("e2_so_real", np.real(rad.e2_so)),
            ("e2_so_imag", np.imag(rad.e2_so)),
        ):
            rgrp.create_dataset(name, data=arr, compression=compression, compression_opts=compression_opts)

    desc = None
    if include_descriptors:
        desc = extract_descriptors(result)
        mlgrp = grp.create_group("descriptors")
        mlgrp.create_dataset("feature_vector", data=desc["feature_vector"])
        mlgrp.create_dataset(
            "feature_names", data=np.array(desc["feature_names"], dtype=object), dtype=str_dtype
        )
    return desc


def save_hdf5(
    result,
    path: str | pathlib.Path,
    *,
    compression: str = "gzip",
    compression_opts: int = 4,
    include_descriptors: bool = True,
    include_potentials: bool = True,
    notes: str | None = None,
) -> pathlib.Path:
    """Save a `TarisResult` into a compressed NOMAD/NeXus-compliant HDF5 file."""
    h5py = _require_h5py()
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.attrs["NX_class"] = "NXroot"
        f.attrs["default"] = "entry"
        f.attrs["schema"] = "taris.nexus/v0.2.0"
        f.attrs["taris_version"] = str(taris_version())
        entry = f.create_group("entry")
        _write_result_to_group(
            entry,
            result,
            compression=compression,
            compression_opts=compression_opts,
            include_descriptors=include_descriptors,
            include_potentials=include_potentials,
            notes=notes,
        )
    return out_path


def _read_str_array(ds) -> list[str]:
    vals = ds[...]
    return [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in vals]


def load_hdf5(path: str | pathlib.Path, entry_name: str = "entry"):
    """Load a `TarisResult` (with optional `.descriptors`) from a Taris HDF5 file."""
    from ..calculator import TarisResult

    h5py = _require_h5py()
    p = pathlib.Path(path)
    with h5py.File(p, "r") as f:
        grp = f[entry_name]
        sgrp = grp["sample"]
        holes_raw = _read_str_array(sgrp["core_hole_labels"]) if "core_hole_labels" in sgrp else None
        holes = [None if s == "" else s for s in holes_raw] if holes_raw is not None else None
        cl = Cluster(
            symbols=_read_str_array(sgrp["symbols"]),
            positions_angstrom=np.asarray(sgrp["positions_angstrom"], dtype=np.float64),
            absorber_index=int(sgrp.attrs["absorber_index"]),
            ionicity=np.asarray(sgrp["ionicity"], dtype=np.float64) if "ionicity" in sgrp else None,
            charge_relaxation=np.asarray(sgrp["charge_relaxation"], dtype=np.int32)
            if "charge_relaxation" in sgrp
            else None,
            core_hole_labels=holes,
            r_mt_angstrom=np.asarray(sgrp["r_mt_angstrom"], dtype=np.float64)
            if "r_mt_angstrom" in sgrp
            else None,
            core_hole_fraction=np.asarray(sgrp["core_hole_fraction"], dtype=np.float64)
            if "core_hole_fraction" in sgrp
            else None,
            overlap_override=np.asarray(sgrp["overlap_override"], dtype=np.float64)
            if "overlap_override" in sgrp
            else None,
            z_surf_angstrom=float(sgrp.attrs["z_surf_angstrom"]) if "z_surf_angstrom" in sgrp.attrs else None,
            temperature_K=float(sgrp.attrs["temperature_K"]) if "temperature_K" in sgrp.attrs else None,
            debye_temp_K=float(sgrp.attrs["debye_temp_K"]) if "debye_temp_K" in sgrp.attrs else None,
            metadata=json.loads(str(sgrp.attrs["metadata_json"])) if "metadata_json" in sgrp.attrs else {},
        )

        mgrp = grp["muffintin"]
        n_proto = int(mgrp.attrs["n_prototypes"])
        mt = MuffinTinResult(
            n_atoms=int(mgrp.attrs["n_atoms"]),
            n_prototypes=n_proto,
            atom_to_proto=np.asarray(mgrp["atom_to_proto"], dtype=np.int64),
            v_cons_ry=float(mgrp.attrs["v_cons_ry"]),
            rho_int=float(mgrp.attrs["rho_int"]),
            rs_int=float(mgrp.attrs["rs_int"]),
            ef_tr_ry=float(mgrp.attrs["ef_tr_ry"]),
            xc_mode=XcType(int(mgrp.attrs["xc_mode"])),
            prototypes=[],
            _handle=0,
            telemetry={},
        )
        pgrp = mgrp["prototypes"]
        for ip in range(n_proto):
            pg = pgrp[f"proto_{ip}"]
            mt.prototypes.append(
                PrototypePotential(
                    proto_index=int(pg.attrs["proto_index"]),
                    z=int(pg.attrs["z"]),
                    symbol=str(pg.attrs["symbol"]),
                    r_mt_bohr=float(pg.attrs["r_mt_bohr"]),
                    r_ws_bohr=float(pg.attrs["r_ws_bohr"]),
                    r_bohr=np.asarray(pg["r_bohr"], dtype=np.float64)
                    if "r_bohr" in pg
                    else np.empty(0, dtype=np.float64),
                    rho_rad=np.asarray(pg["rho_rad"], dtype=np.float64)
                    if "rho_rad" in pg
                    else np.empty(0, dtype=np.float64),
                    v_coul_ry=np.asarray(pg["v_coul_ry"], dtype=np.float64)
                    if "v_coul_ry" in pg
                    else np.empty(0, dtype=np.float64),
                    _parent=mt,
                )
            )

        dgrp = grp["data"]
        e_ev = np.asarray(dgrp["energies_ev"], dtype=np.float64)
        e_ry = np.asarray(dgrp["energies_ry"], dtype=np.float64)
        k_eff = np.asarray(dgrp["k_eff_real"], dtype=np.float64) + 1j * np.asarray(
            dgrp["k_eff_imag"], dtype=np.float64
        )
        v0_ry = np.asarray(dgrp["v0_real_ry"], dtype=np.float64) + 1j * np.asarray(
            dgrp["v0_imag_ry"], dtype=np.float64
        )
        lmax_mat = np.asarray(dgrp["lmax_used"], dtype=np.int32)
        t_arr = np.asarray(dgrp["t_real"], dtype=np.float64) + 1j * np.asarray(
            dgrp["t_imag"], dtype=np.float64
        )
        tm_arr = np.asarray(dgrp["t_minus_real"], dtype=np.float64) + 1j * np.asarray(
            dgrp["t_minus_imag"], dtype=np.float64
        )
        d_arr = np.asarray(dgrp["delta_real"], dtype=np.float64) + 1j * np.asarray(
            dgrp["delta_imag"], dtype=np.float64
        )
        if "delta_minus_real" in dgrp and "delta_minus_imag" in dgrp:
            dm_arr = np.asarray(dgrp["delta_minus_real"], dtype=np.float64) + 1j * np.asarray(
                dgrp["delta_minus_imag"], dtype=np.float64
            )
        else:
            dm_arr = d_arr

        n_e, n_p = lmax_mat.shape
        table: list[list[PrototypeTMatrix]] = []
        for ie in range(n_e):
            row: list[PrototypeTMatrix] = []
            for ip in range(n_p):
                lu = int(lmax_mat[ie, ip])
                row.append(
                    PrototypeTMatrix(
                        energy_idx=ie,
                        proto_idx=ip,
                        lmax_used=lu,
                        t=t_arr[ie, ip, : lu + 1],
                        t_minus=tm_arr[ie, ip, : lu + 1],
                        delta=d_arr[ie, ip, : lu + 1],
                        delta_minus=dm_arr[ie, ip, : lu + 1],
                    )
                )
            table.append(row)

        tm = TMatrixResult(
            energies_ev=e_ev,
            energies_ry=e_ry,
            rel_mode=RelativisticMode(int(dgrp.attrs["rel_mode"])),
            lmax_mode=LmaxMode(int(dgrp.attrs["lmax_mode"])),
            max_l_global=int(dgrp.attrs["max_l_global"]),
            n_energies=n_e,
            n_prototypes=n_p,
            k_eff=k_eff,
            v0_ry=v0_ry,
            table=table,
            _handle=0,
            telemetry={},
            ef_tr_ry=float(mt.ef_tr_ry),
            v_cons_ry=float(mt.v_cons_ry),
            _lmax_used_all=np.ascontiguousarray(lmax_mat, dtype=np.int32),
            _t_all=np.ascontiguousarray(t_arr, dtype=np.complex128),
            _t_minus_all=np.ascontiguousarray(tm_arr, dtype=np.complex128),
            _delta_all=np.ascontiguousarray(d_arr, dtype=np.complex128),
            _delta_minus_all=np.ascontiguousarray(dm_arr, dtype=np.complex128),
        )

        rad = None
        if "radial" in grp:
            rgrp = grp["radial"]
            rad = RadialIntegralsResult(
                spectroscopy=SpectroscopyType(int(rgrp.attrs["spectroscopy"])),
                level_label=str(rgrp.attrs["level_label"]),
                proto_idx=int(rgrp.attrs["proto_idx"]),
                n0=int(rgrp.attrs["n0"]),
                l0=int(rgrp.attrs["l0"]),
                n_energies=n_e,
                e1=np.asarray(rgrp["e1_real"], dtype=np.float64)
                + 1j * np.asarray(rgrp["e1_imag"], dtype=np.float64),
                e2=np.asarray(rgrp["e2_real"], dtype=np.float64)
                + 1j * np.asarray(rgrp["e2_imag"], dtype=np.float64),
                e1_so=np.asarray(rgrp["e1_so_real"], dtype=np.float64)
                + 1j * np.asarray(rgrp["e1_so_imag"], dtype=np.float64),
                e2_so=np.asarray(rgrp["e2_so_real"], dtype=np.float64)
                + 1j * np.asarray(rgrp["e2_so_imag"], dtype=np.float64),
                s02=float(rgrp.attrs.get("s02", 1.0)),
            )

        tel_raw = (
            grp["telemetry_json"].asstr()[()]
            if hasattr(grp["telemetry_json"], "asstr")
            else grp["telemetry_json"][()]
        )
        if isinstance(tel_raw, np.ndarray):
            tel_raw = tel_raw.item()
        tel = json.loads(tel_raw.decode("utf-8") if isinstance(tel_raw, (bytes, np.bytes_)) else str(tel_raw))
        cfg = None
        if "config_json" in grp:
            from ..config import TarisConfig

            cfg_raw = (
                grp["config_json"].asstr()[()]
                if hasattr(grp["config_json"], "asstr")
                else grp["config_json"][()]
            )
            if isinstance(cfg_raw, np.ndarray):
                cfg_raw = cfg_raw.item()
            cfg = TarisConfig.from_json(
                cfg_raw.decode("utf-8") if isinstance(cfg_raw, (bytes, np.bytes_)) else str(cfg_raw)
            )
        lvl_str = str(grp.attrs["level"])
        return TarisResult(
            cluster=cl,
            muffintin=mt,
            tmatrix=tm,
            radial=rad,
            relativity=str(grp.attrs["relativity"]),
            spectroscopy=str(grp.attrs["spectroscopy"]),
            xc=str(grp.attrs["xc"]),
            level=lvl_str if lvl_str else None,
            telemetry=tel,
            config=cfg,
        )


def export_nomad_archive_json(result, path: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Generate a NOMAD Metainfo-aligned JSON dictionary (optionally saving to `path`)."""
    desc = extract_descriptors(result)
    cl = result.cluster
    mt = result.muffintin
    tm = result.tmatrix
    cfg = getattr(result, "config", None)
    archive: dict[str, Any] = {
        "schema": "nomad.metainfo.archive/v1",
        "metadata": {
            "program_name": "Taris",
            "program_version": str(taris_version()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "spectroscopy": str(result.spectroscopy),
            "core_level": result.level,
        },
        "method": {
            "relativity": str(result.relativity),
            "xc_functional": str(result.xc),
            "lmax_mode": str(tm.lmax_mode.name),
            "n_prototypes": int(mt.n_prototypes),
            "config": cfg.to_dict() if (cfg is not None and hasattr(cfg, "to_dict")) else {},
        },
        "system": {
            "n_atoms": int(cl.n_atoms),
            "absorber_index": int(cl.absorber_index),
            "absorber_symbol": cl.symbols[cl.absorber_index],
            "chemical_symbols": list(cl.symbols),
            "positions_angstrom": np.round(cl.positions_angstrom, 6).tolist(),
        },
        "calculation": {
            "energies_ev": np.round(tm.energies_ev, 6).tolist(),
            "v_cons_ry": float(mt.v_cons_ry),
            "ef_tr_ry": float(mt.ef_tr_ry),
            "rs_int_bohr": float(mt.rs_int),
            "imfp_angstrom": [None if not np.isfinite(x) else round(float(x), 6) for x in tm.imfp_angstrom],
            "max_l_global": int(tm.max_l_global),
            "telemetry": result.telemetry,
        },
        "ml_descriptors": desc["by_name"],
    }
    if path is not None:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(archive, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return archive


class DatasetWriter:
    """Streaming compressed HDF5 writer for high-throughput & ML Taris campaigns."""

    def __init__(
        self,
        path: str | pathlib.Path,
        *,
        compression: str = "gzip",
        compression_opts: int = 4,
    ) -> None:
        self._h5py = _require_h5py()
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.compression = compression
        self.compression_opts = compression_opts
        self._file = self._h5py.File(self.path, "w")
        self._file.attrs["NX_class"] = "NXroot"
        self._file.attrs["schema"] = "taris.dataset/v0.2.0"
        self._file.attrs["taris_version"] = str(taris_version())
        self._runs = self._file.create_group("runs")
        self._vectors: list[np.ndarray] = []
        self._names: list[str] | None = None
        self._count = 0

    def append(self, result, *, include_potentials: bool = False, notes: str | None = None) -> str:
        run_id = f"run_{self._count:05d}"
        grp = self._runs.create_group(run_id)
        desc = _write_result_to_group(
            grp,
            result,
            compression=self.compression,
            compression_opts=self.compression_opts,
            include_descriptors=True,
            include_potentials=include_potentials,
            notes=notes,
        )
        if desc is not None:
            if self._names is None:
                self._names = list(desc["feature_names"])
            if len(desc["feature_names"]) == len(self._names):
                self._vectors.append(desc["feature_vector"])
        self._count += 1
        return run_id

    def close(self) -> None:
        if self._file is not None:
            if self._vectors and self._names is not None:
                mlgrp = self._file.create_group("ml")
                str_dtype = self._h5py.string_dtype(encoding="utf-8")
                mlgrp.create_dataset(
                    "feature_matrix",
                    data=np.vstack(self._vectors),
                    compression=self.compression,
                    compression_opts=self.compression_opts,
                )
                mlgrp.create_dataset(
                    "feature_names",
                    data=np.array(self._names, dtype=object),
                    dtype=str_dtype,
                )
            self._file.attrs["n_runs"] = int(self._count)
            self._file.close()
            self._file = None

    def __enter__(self) -> "DatasetWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
