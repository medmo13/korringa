"""Cluster construction, exchange-correlation self-energy, and Mattheiss muffin-tin models."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from enum import IntEnum
import json
import pathlib
from typing import Any, Mapping

import numpy as np

from ._lib import C_TarisTelemetry, get_lib
from .atomic import atomic_symbol_from_z, atomic_z_from_symbol
from .config import MtMode, parse_mt_mode
from .constants import ANGSTROM_TO_BOHR


class BackendMode(IntEnum):
    CPU = 0
    GPU = 1
    AUTO = 2


class PrecisionMode(IntEnum):
    FP64 = 0
    FP32 = 1
    MIXED = 2
    TENSOR_FP16 = 3


def parse_backend(backend: str | int | BackendMode) -> BackendMode:
    if isinstance(backend, BackendMode):
        return backend
    if isinstance(backend, int):
        return BackendMode(backend)
    key = backend.strip().lower().replace("-", "_")
    mapping = {"cpu": BackendMode.CPU, "gpu": BackendMode.GPU, "auto": BackendMode.AUTO}
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown backend: {backend!r}")


def parse_precision(precision: str | int | PrecisionMode) -> PrecisionMode:
    if isinstance(precision, PrecisionMode):
        return precision
    if isinstance(precision, int):
        return PrecisionMode(precision)
    key = precision.strip().lower().replace("-", "_")
    mapping = {
        "fp64": PrecisionMode.FP64,
        "double": PrecisionMode.FP64,
        "fp32": PrecisionMode.FP32,
        "single": PrecisionMode.FP32,
        "float": PrecisionMode.FP32,
        "mixed": PrecisionMode.MIXED,
        "tf32": PrecisionMode.MIXED,
        "tensor_fp16": PrecisionMode.TENSOR_FP16,
        "fp16": PrecisionMode.TENSOR_FP16,
        "tensor": PrecisionMode.TENSOR_FP16,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown precision: {precision!r}")


class XcType(IntEnum):
    XALPHA_REAL = 0
    DIRAC_HARA_REAL = 1
    HEDIN_LUNDQVIST_REAL = 2
    DIRAC_HARA_COMPLEX = 3
    HEDIN_LUNDQVIST_COMPLEX = 4
    MPSE_COMPLEX = 5
    MPSE_REAL = 6
    PENN_COMPLEX = 7


_XC_ALIASES: dict[str, XcType] = {
    "xalpha": XcType.XALPHA_REAL,
    "xalpha_real": XcType.XALPHA_REAL,
    "slater": XcType.XALPHA_REAL,
    "dh_real": XcType.DIRAC_HARA_REAL,
    "dirac_hara_real": XcType.DIRAC_HARA_REAL,
    "dirac_hara": XcType.DIRAC_HARA_REAL,
    "hl_real": XcType.HEDIN_LUNDQVIST_REAL,
    "hedin_lundqvist_real": XcType.HEDIN_LUNDQVIST_REAL,
    "real_hl": XcType.HEDIN_LUNDQVIST_REAL,
    "dh_complex": XcType.DIRAC_HARA_COMPLEX,
    "dirac_hara_complex": XcType.DIRAC_HARA_COMPLEX,
    "hl": XcType.HEDIN_LUNDQVIST_COMPLEX,
    "hl_complex": XcType.HEDIN_LUNDQVIST_COMPLEX,
    "hedin_lundqvist": XcType.HEDIN_LUNDQVIST_COMPLEX,
    "hedin_lundqvist_complex": XcType.HEDIN_LUNDQVIST_COMPLEX,
    "complex_hl": XcType.HEDIN_LUNDQVIST_COMPLEX,
    "mpse": XcType.MPSE_COMPLEX,
    "mpse_complex": XcType.MPSE_COMPLEX,
    "many_pole": XcType.MPSE_COMPLEX,
    "mpse_real": XcType.MPSE_REAL,
    "penn": XcType.PENN_COMPLEX,
    "penn_complex": XcType.PENN_COMPLEX,
    "fpa": XcType.PENN_COMPLEX,
    "full_penn": XcType.PENN_COMPLEX,
}


def parse_xc_mode(xc: str | int | XcType) -> XcType:
    if isinstance(xc, XcType):
        return xc
    if isinstance(xc, int):
        return XcType(xc)
    key = xc.strip().lower().replace("-", "_").replace(" ", "_")
    if key in _XC_ALIASES:
        return _XC_ALIASES[key]
    raise ValueError(f"Unknown exchange-correlation mode: {xc!r}")


@dataclass
class Cluster:
    """Atomic cluster geometry and site-level electronic configuration."""

    symbols: list[str]
    positions_angstrom: np.ndarray
    absorber_index: int = 0
    ionicity: np.ndarray | None = None
    charge_relaxation: np.ndarray | None = None
    core_hole_labels: list[str | None] | None = None
    r_mt_angstrom: np.ndarray | None = None
    core_hole_fraction: np.ndarray | None = None
    overlap_override: np.ndarray | None = None
    z_surf_angstrom: float | None = None
    temperature_K: float | None = None
    debye_temp_K: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.symbols = [str(s) for s in self.symbols]
        self.positions_angstrom = np.ascontiguousarray(self.positions_angstrom, dtype=np.float64)
        n = len(self.symbols)
        if n == 0:
            raise ValueError("Cluster must contain at least one atom.")
        if self.positions_angstrom.shape != (n, 3):
            raise ValueError(f"Expected positions shape ({n}, 3), got {self.positions_angstrom.shape}")
        if not np.all(np.isfinite(self.positions_angstrom)):
            raise ValueError("Cluster atomic positions must be finite.")
        if n >= 2 and np.unique(np.round(self.positions_angstrom, 5), axis=0).shape[0] < n:
            raise ValueError("Duplicate or overlapping atomic positions detected.")
        if not (0 <= self.absorber_index < n):
            raise ValueError(f"absorber_index={self.absorber_index} out of bounds for n={n}")
        for attr in (
            "ionicity",
            "charge_relaxation",
            "core_hole_labels",
            "r_mt_angstrom",
            "core_hole_fraction",
            "overlap_override",
        ):
            val = getattr(self, attr)
            if val is None:
                continue
            if attr == "core_hole_labels":
                if len(val) != n:
                    raise ValueError(f"Expected {attr} length {n}, got {len(val)}")
            else:
                arr = np.asarray(val)
                if arr.shape != (n,):
                    raise ValueError(f"Expected {attr} shape ({n},), got {arr.shape}")
        if self.z_surf_angstrom is not None:
            zf = float(self.z_surf_angstrom)
            if not np.isfinite(zf):
                raise ValueError(f"z_surf_angstrom must be finite, got {self.z_surf_angstrom!r}")
            self.z_surf_angstrom = zf
        if self.temperature_K is not None:
            tf = float(self.temperature_K)
            if not np.isfinite(tf) or tf < 0.0:
                raise ValueError(f"temperature_K must be finite and >= 0, got {self.temperature_K!r}")
            self.temperature_K = tf
        if self.debye_temp_K is not None:
            df = float(self.debye_temp_K)
            if not np.isfinite(df) or df <= 0.0:
                raise ValueError(f"debye_temp_K must be finite and > 0, got {self.debye_temp_K!r}")
            self.debye_temp_K = df
        self.metadata = {} if self.metadata is None else dict(self.metadata)

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def atomic_numbers(self) -> np.ndarray:
        return np.array([atomic_z_from_symbol(s) for s in self.symbols], dtype=np.int32)

    @property
    def positions_bohr(self) -> np.ndarray:
        return self.positions_angstrom * ANGSTROM_TO_BOHR

    @classmethod
    def from_ase(
        cls,
        atoms,
        absorber_index: int | None = None,
        core_hole_label: str | None = None,
        charge_relaxation: bool | None = None,
        core_hole_fraction: float | None = None,
    ) -> "Cluster":
        """Build a Cluster from an ASE Atoms object (duck-typed, reading `atoms.info` / `atoms.arrays`)."""
        symbols = list(atoms.get_chemical_symbols())
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        n = len(symbols)
        info = getattr(atoms, "info", {}) or {}
        arrays = getattr(atoms, "arrays", {}) or {}

        abs_idx = int(info.get("taris_absorber_index", 0)) if absorber_index is None else int(absorber_index)
        hole = info.get("taris_core_hole", None) if core_hole_label is None else core_hole_label
        crelax_flag = (
            bool(info.get("taris_charge_relaxation", True))
            if charge_relaxation is None
            else bool(charge_relaxation)
        )
        frac_val = (
            float(info.get("taris_core_hole_fraction", 1.0))
            if core_hole_fraction is None
            else float(core_hole_fraction)
        )

        holes: list[str | None] | None = None
        if hole is not None:
            holes = [None] * n
            holes[abs_idx] = hole
        crelax = (
            np.ascontiguousarray(arrays["taris_charge_relaxation"], dtype=np.int32)
            if "taris_charge_relaxation" in arrays
            else (np.ones(n, dtype=np.int32) if crelax_flag else np.zeros(n, dtype=np.int32))
        )
        ion = (
            np.ascontiguousarray(arrays["taris_ionicity"], dtype=np.float64)
            if "taris_ionicity" in arrays
            else None
        )
        rmt = (
            np.ascontiguousarray(arrays["taris_r_mt_angstrom"], dtype=np.float64)
            if "taris_r_mt_angstrom" in arrays
            else None
        )
        ov = (
            np.ascontiguousarray(arrays["taris_overlap_override"], dtype=np.float64)
            if "taris_overlap_override" in arrays
            else None
        )
        if core_hole_fraction is not None or (
            "taris_core_hole_fraction" not in arrays and "taris_core_hole_fraction" in info
        ):
            chf = (
                np.array(arrays["taris_core_hole_fraction"], dtype=np.float64, copy=True)
                if "taris_core_hole_fraction" in arrays
                else np.ones(n, dtype=np.float64)
            )
            chf[abs_idx] = frac_val
        elif "taris_core_hole_fraction" in arrays:
            chf = np.ascontiguousarray(arrays["taris_core_hole_fraction"], dtype=np.float64)
        else:
            chf = None
        z_surf = info.get("taris_z_surf_angstrom", None)
        temp_k = info.get("taris_temperature_K", None)
        debye_k = info.get("taris_debye_temp_K", None)
        meta_raw = info.get("taris_metadata", None)
        if isinstance(meta_raw, str):
            meta_dict: dict[str, Any] = dict(json.loads(meta_raw))
        elif isinstance(meta_raw, Mapping):
            meta_dict = dict(meta_raw)
        else:
            meta_dict = {}
        for k_src, k_dst in (
            ("taris_cut_shape", "cut_shape"),
            ("taris_cut_radius_angstrom", "cut_radius_angstrom"),
        ):
            if k_src in info and k_dst not in meta_dict:
                meta_dict[k_dst] = info[k_src]
        return cls(
            symbols=symbols,
            positions_angstrom=pos,
            absorber_index=abs_idx,
            ionicity=ion,
            charge_relaxation=crelax,
            core_hole_labels=holes,
            r_mt_angstrom=rmt,
            core_hole_fraction=chf,
            overlap_override=ov,
            z_surf_angstrom=float(z_surf) if z_surf is not None else None,
            temperature_K=float(temp_k) if temp_k is not None else None,
            debye_temp_K=float(debye_k) if debye_k is not None else None,
            metadata=meta_dict,
        )

    @classmethod
    def from_structure(
        cls,
        structure,
        *,
        absorber_index: int | None = None,
        core_hole_label: str | None = None,
        charge_relaxation: bool | None = None,
        core_hole_fraction: float | None = None,
    ) -> "Cluster":
        """Coerce `Cluster`, `ase.Atoms`, or `pymatgen.Structure`/`Molecule` into a `Cluster`."""
        if isinstance(structure, cls):
            if (
                absorber_index is None
                and core_hole_label is None
                and charge_relaxation is None
                and core_hole_fraction is None
            ):
                return structure
            abs_idx = structure.absorber_index if absorber_index is None else int(absorber_index)
            holes = list(structure.core_hole_labels) if structure.core_hole_labels is not None else None
            if core_hole_label is not None:
                if holes is None:
                    holes = [None] * structure.n_atoms
                holes[abs_idx] = core_hole_label
            crelax = structure.charge_relaxation
            if charge_relaxation is not None:
                crelax = (
                    np.array(crelax, dtype=np.int32, copy=True)
                    if crelax is not None
                    else np.ones(structure.n_atoms, dtype=np.int32)
                )
                crelax[abs_idx] = 1 if charge_relaxation else 0
            chf = structure.core_hole_fraction
            if core_hole_fraction is not None:
                chf = (
                    np.array(chf, dtype=np.float64, copy=True)
                    if chf is not None
                    else np.ones(structure.n_atoms, dtype=np.float64)
                )
                chf[abs_idx] = float(core_hole_fraction)
            return cls(
                symbols=list(structure.symbols),
                positions_angstrom=np.array(structure.positions_angstrom, dtype=np.float64, copy=True),
                absorber_index=abs_idx,
                ionicity=structure.ionicity,
                charge_relaxation=crelax,
                core_hole_labels=holes,
                r_mt_angstrom=structure.r_mt_angstrom,
                core_hole_fraction=chf,
                overlap_override=structure.overlap_override,
                z_surf_angstrom=structure.z_surf_angstrom,
                temperature_K=structure.temperature_K,
                debye_temp_K=structure.debye_temp_K,
                metadata=dict(structure.metadata),
            )
        if hasattr(structure, "get_chemical_symbols") and hasattr(structure, "get_positions"):
            return cls.from_ase(
                structure,
                absorber_index=absorber_index,
                core_hole_label=core_hole_label,
                charge_relaxation=charge_relaxation,
                core_hole_fraction=core_hole_fraction,
            )
        if hasattr(structure, "species") and hasattr(structure, "cart_coords"):
            symbols = [getattr(sp, "symbol", str(sp)) for sp in structure.species]
            pos = np.asarray(structure.cart_coords, dtype=np.float64)
            n = len(symbols)
            abs_idx = 0 if absorber_index is None else int(absorber_index)
            holes = None
            if core_hole_label is not None:
                holes = [None] * n
                holes[abs_idx] = core_hole_label
            crelax = (
                np.ones(n, dtype=np.int32)
                if (charge_relaxation is None or charge_relaxation)
                else np.zeros(n, dtype=np.int32)
            )
            chf = (
                np.full(n, float(core_hole_fraction), dtype=np.float64)
                if core_hole_fraction is not None and float(core_hole_fraction) != 1.0
                else None
            )
            return cls(
                symbols=symbols,
                positions_angstrom=pos,
                absorber_index=abs_idx,
                charge_relaxation=crelax,
                core_hole_labels=holes,
                core_hole_fraction=chf,
            )
        raise TypeError(f"Unsupported structure type: {type(structure)!r}")

    def to_ase(self):
        """Convert this Cluster (including Z=0 'X' sites and Taris arrays) to `ase.Atoms`."""
        from .surface import cluster_to_ase

        return cluster_to_ase(self)

    def save(self, path: str | pathlib.Path, *, format: str | None = None) -> pathlib.Path:
        """Save this Cluster to `.json`, `.extxyz`, `.xyz`, `.cif`, `.vasp`, or any ASE format."""
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fmt = format.lower() if format is not None else out.suffix.lower().lstrip(".")
        if fmt == "json":
            payload: dict[str, Any] = {
                "schema_version": "taris.cluster/v0.2.0",
                "symbols": list(self.symbols),
                "positions_angstrom": self.positions_angstrom.tolist(),
                "absorber_index": int(self.absorber_index),
                "ionicity": self.ionicity.tolist() if self.ionicity is not None else None,
                "charge_relaxation": self.charge_relaxation.tolist()
                if self.charge_relaxation is not None
                else None,
                "core_hole_labels": list(self.core_hole_labels)
                if self.core_hole_labels is not None
                else None,
                "r_mt_angstrom": self.r_mt_angstrom.tolist() if self.r_mt_angstrom is not None else None,
                "core_hole_fraction": self.core_hole_fraction.tolist()
                if self.core_hole_fraction is not None
                else None,
                "overlap_override": self.overlap_override.tolist()
                if self.overlap_override is not None
                else None,
                "z_surf_angstrom": self.z_surf_angstrom,
                "temperature_K": self.temperature_K,
                "debye_temp_K": self.debye_temp_K,
                "metadata": dict(self.metadata),
            }
            out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return out
        from ase.io import write as ase_write

        ase_write(str(out), self.to_ase(), format=format)
        return out

    @classmethod
    def from_file(
        cls,
        path: str | pathlib.Path,
        *,
        format: str | None = None,
        absorber_index: int | None = None,
        core_hole_label: str | None = None,
    ) -> "Cluster":
        """Load a Cluster from `.json`, `.extxyz`, `.xyz`, `.cif`, `.vasp`, or any ASE format."""
        src = pathlib.Path(path)
        fmt = format.lower() if format is not None else src.suffix.lower().lstrip(".")
        if fmt == "json":
            data = json.loads(src.read_text(encoding="utf-8"))
            abs_idx = int(data.get("absorber_index", 0)) if absorber_index is None else int(absorber_index)
            holes = data.get("core_hole_labels")
            if core_hole_label is not None:
                holes = [None] * len(data["symbols"]) if holes is None else list(holes)
                holes[abs_idx] = core_hole_label
            return cls(
                symbols=list(data["symbols"]),
                positions_angstrom=np.asarray(data["positions_angstrom"], dtype=np.float64),
                absorber_index=abs_idx,
                ionicity=np.asarray(data["ionicity"], dtype=np.float64)
                if data.get("ionicity") is not None
                else None,
                charge_relaxation=np.asarray(data["charge_relaxation"], dtype=np.int32)
                if data.get("charge_relaxation") is not None
                else None,
                core_hole_labels=holes,
                r_mt_angstrom=np.asarray(data["r_mt_angstrom"], dtype=np.float64)
                if data.get("r_mt_angstrom") is not None
                else None,
                core_hole_fraction=np.asarray(data["core_hole_fraction"], dtype=np.float64)
                if data.get("core_hole_fraction") is not None
                else None,
                overlap_override=np.asarray(data["overlap_override"], dtype=np.float64)
                if data.get("overlap_override") is not None
                else None,
                z_surf_angstrom=float(data["z_surf_angstrom"])
                if data.get("z_surf_angstrom") is not None
                else None,
                temperature_K=float(data["temperature_K"]) if data.get("temperature_K") is not None else None,
                debye_temp_K=float(data["debye_temp_K"]) if data.get("debye_temp_K") is not None else None,
                metadata=dict(data.get("metadata") or {}),
            )
        from ase.io import read as ase_read

        atoms = ase_read(str(src), format=format)
        return cls.from_ase(atoms, absorber_index=absorber_index, core_hole_label=core_hole_label)

    def summary(self) -> str:
        """Return a concise human-readable summary of geometry, empty spheres, and absorber."""
        z_nums = self.atomic_numbers
        n_es = int(np.sum(z_nums == 0))
        n_real = self.n_atoms - n_es
        counts: dict[str, int] = {}
        for s in self.symbols:
            counts[s] = counts.get(s, 0) + 1
        comp = " ".join(f"{k}:{v}" for k, v in counts.items())
        pos = self.positions_angstrom
        r_abs = pos[self.absorber_index]
        dists = np.linalg.norm(pos - r_abs[None, :], axis=1)
        r_bound = float(np.max(dists)) if self.n_atoms > 1 else 0.0
        real_idx = np.where(z_nums > 0)[0]
        if real_idx.size >= 2:
            pr = pos[real_idx]
            dm = np.linalg.norm(pr[:, None, :] - pr[None, :, :], axis=-1)
            np.fill_diagonal(dm, np.inf)
            nn_min = f"{float(np.min(dm)):.3f} Å"
        else:
            nn_min = "n/a"
        hole = self.core_hole_labels[self.absorber_index] if self.core_hole_labels is not None else None
        out = (
            f"Taris Cluster: {n_real} real atoms + {n_es} empty spheres ({comp})\n"
            f"  Absorber : #{self.absorber_index} {self.symbols[self.absorber_index]} "
            f"at ({r_abs[0]:.3f}, {r_abs[1]:.3f}, {r_abs[2]:.3f}) Å | core_hole={hole}\n"
            f"  Extent   : R_max={r_bound:.3f} Å | min real NN={nn_min}"
        )
        parts: list[str] = []
        if self.z_surf_angstrom is not None:
            parts.append(f"z_surf={self.z_surf_angstrom:.3f} Å")
        if self.temperature_K is not None:
            parts.append(f"T={self.temperature_K:.1f} K")
        if self.debye_temp_K is not None:
            parts.append(f"theta_D={self.debye_temp_K:.1f} K")
        if parts:
            out += "\n  Surface/T: " + " | ".join(parts)
        return out

    def plot(self, **kwargs: Any):
        """Plot a static multi-view (top, side, 3D) cluster figure (`taris.viz.plot_cluster`)."""
        from .viz import plot_cluster

        return plot_cluster(self, **kwargs)

    def view(self, **kwargs: Any):
        """Open an interactive 3D pop-up viewer (`taris.viz.view_cluster`)."""
        from .viz import view_cluster

        return view_cluster(self, **kwargs)

    def export_povray(self, path: str | pathlib.Path, **kwargs: Any) -> pathlib.Path:
        """Export a POV-Ray `.pov` ray-tracing scene (`taris.viz.export_povray`)."""
        from .viz import export_povray

        return export_povray(self, path, **kwargs)


def make_fcc_cluster(
    symbol: str,
    lattice_constant_angstrom: float,
    radius_angstrom: float,
    core_hole_label: str | None = "2p",
    charge_relaxation: bool = True,
) -> Cluster:
    """Generate a spherical FCC cluster centered on the absorber at (0, 0, 0)."""
    a = float(lattice_constant_angstrom)
    max_h = int(np.ceil(radius_angstrom / (0.5 * a))) + 1
    pts: list[tuple[float, float, float]] = []
    basis = ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))
    r2_max = (radius_angstrom + 1e-9) ** 2
    for i in range(-max_h, max_h + 1):
        for j in range(-max_h, max_h + 1):
            for k in range(-max_h, max_h + 1):
                for bx, by, bz in basis:
                    x = (i + bx) * a
                    y = (j + by) * a
                    z = (k + bz) * a
                    r2 = x * x + y * y + z * z
                    if r2 <= r2_max:
                        pts.append((r2, x, y, z))
    pts.sort(key=lambda t: t[0])
    coords = np.array([(x, y, z) for _, x, y, z in pts], dtype=np.float64)
    n = len(coords)
    holes: list[str | None] | None = None
    if core_hole_label is not None:
        holes = [None] * n
        holes[0] = core_hole_label
    crelax = np.ones(n, dtype=np.int32) if charge_relaxation else np.zeros(n, dtype=np.int32)
    return Cluster(
        symbols=[symbol] * n,
        positions_angstrom=coords,
        absorber_index=0,
        charge_relaxation=crelax,
        core_hole_labels=holes,
    )


def eval_exchange_correlation(
    xc: str | int | XcType,
    rs_bohr: float,
    e_above_ef_ry: float,
    alpha_xalpha: float = 2.0 / 3.0,
) -> tuple[float, float]:
    """Evaluate exchange-correlation self-energy (V_re_Ry, |V_im|_Ry) at given (rs, E - Ef)."""
    lib = get_lib()
    mode = int(parse_xc_mode(xc))
    re = ctypes.c_double(0.0)
    im = ctypes.c_double(0.0)
    lib.taris_eval_xc(
        mode,
        float(rs_bohr),
        float(e_above_ef_ry),
        float(alpha_xalpha),
        ctypes.byref(re),
        ctypes.byref(im),
    )
    return float(re.value), float(im.value)


def lowdin_average(
    r_src: np.ndarray,
    f_src: np.ndarray,
    distance_bohr: float,
    r_dst: np.ndarray | None = None,
    is_rho_rad: bool = False,
) -> np.ndarray:
    """Compute exact Lowdin alpha_0 spherical average on a logarithmic radial grid."""
    lib = get_lib()
    r_s = np.ascontiguousarray(r_src, dtype=np.float64)
    f_s = np.ascontiguousarray(f_src, dtype=np.float64)
    r_d = r_s if r_dst is None else np.ascontiguousarray(r_dst, dtype=np.float64)
    out = np.zeros_like(r_d)
    lib.taris_lowdin_average(
        r_s.size,
        r_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(distance_bohr),
        r_d.size,
        r_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1 if is_rho_rad else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


@dataclass
class PrototypePotential:
    """Symmetry-unique site muffin-tin data on its stretched logarithmic grid."""

    proto_index: int
    z: int
    symbol: str
    r_mt_bohr: float
    r_ws_bohr: float
    r_bohr: np.ndarray
    rho_rad: np.ndarray
    v_coul_ry: np.ndarray
    _parent: "MuffinTinResult" = field(repr=False)

    def eval_potential(
        self, e_kin_ry: float, gamma_ry: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Evaluate total muffin-tin potential (V_re, |V_im|, V0_re, |V0_im|) at E_kin [Ry]."""
        return self._parent.eval_prototype_potential(self.proto_index, e_kin_ry, gamma_ry)


@dataclass
class MuffinTinResult:
    """Complete cluster muffin-tin potential model (FP64)."""

    n_atoms: int
    n_prototypes: int
    atom_to_proto: np.ndarray
    v_cons_ry: float
    rho_int: float
    rs_int: float
    ef_tr_ry: float
    xc_mode: XcType
    prototypes: list[PrototypePotential]
    _handle: int = field(repr=False)
    telemetry: dict[str, int | float | str] = field(default_factory=dict)

    def eval_prototype_potential(
        self, proto_idx: int, e_kin_ry: float, gamma_ry: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        if not self._handle:
            raise RuntimeError("MuffinTinResult C handle has already been freed.")
        if not (0 <= proto_idx < self.n_prototypes):
            raise IndexError(f"proto_idx={proto_idx} out of range [0, {self.n_prototypes})")
        lib = get_lib()
        nr = self.prototypes[proto_idx].r_bohr.size
        v_re = np.empty(nr, dtype=np.float64)
        v_im = np.empty(nr, dtype=np.float64)
        v0_re = ctypes.c_double(0.0)
        v0_im = ctypes.c_double(0.0)
        rc = lib.taris_mt_eval_proto_potential(
            ctypes.c_void_p(self._handle),
            proto_idx,
            float(e_kin_ry),
            float(gamma_ry),
            v_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            v_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(v0_re),
            ctypes.byref(v0_im),
        )
        if rc != 0:
            raise RuntimeError(f"taris_mt_eval_proto_potential failed with code {rc}")
        return v_re, v_im, float(v0_re.value), float(v0_im.value)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            try:
                get_lib().taris_free_muffintin(ctypes.c_void_p(handle))
            except Exception:
                pass
            self._handle = 0


_MT_BULK_CACHE: dict[int, tuple[object, object] | None] = {}
_SIZE_T_DTYPE = np.dtype(f"u{ctypes.sizeof(ctypes.c_size_t)}")


def _get_mt_bulk_fns(lib: ctypes.CDLL):
    key = id(lib)
    if key in _MT_BULK_CACHE:
        return _MT_BULK_CACHE[key]
    total_fn = getattr(lib, "taris_mt_total_proto_nr", None)
    unpack_fn = getattr(lib, "taris_mt_unpack_bulk", None)
    if total_fn is not None and unpack_fn is not None:
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_sz_p = ctypes.POINTER(ctypes.c_size_t)
        total_fn.argtypes = [ctypes.c_void_p]
        total_fn.restype = ctypes.c_size_t
        unpack_fn.argtypes = [
            ctypes.c_void_p,
            c_i64_p,
            c_int_p,
            c_dbl_p,
            c_dbl_p,
            c_sz_p,
            c_sz_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        unpack_fn.restype = ctypes.c_int
        pair: tuple[object, object] | None = (total_fn, unpack_fn)
    else:
        pair = None
    _MT_BULK_CACHE[key] = pair
    return pair


def build_muffintin(
    cluster: Cluster,
    xc: str | int | XcType = "hl",
    radius_overlapping: float = 0.0,
    hydrogen_radius_bohr: float = 0.9 * ANGSTROM_TO_BOHR,
    alpha_xalpha: float = 2.0 / 3.0,
    backend: str | int | BackendMode = "cpu",
    precision: str | int | PrecisionMode = "fp64",
    *,
    mt_mode: str | int | MtMode = "norman",
    use_prototypes: bool = True,
    proto_tol_bohr: float = 1e-4,
    element_overlaps: Mapping[str, float] | None = None,
    r_mt_overrides: Mapping[str, float] | None = None,
) -> MuffinTinResult:
    """Build Mattheiss overlapped muffin-tin potential for a Cluster (CPU OpenMP or CUDA sm_86 GPU)."""
    lib = get_lib()
    n = cluster.n_atoms
    z_cache: dict[str, int] = {}
    z_vals = []
    for s in cluster.symbols:
        zv = z_cache.get(s)
        if zv is None:
            zv = atomic_z_from_symbol(s)
            z_cache[s] = zv
        z_vals.append(zv)
    z_arr = np.array(z_vals, dtype=np.int32)
    pos_b = np.ascontiguousarray(cluster.positions_bohr, dtype=np.float64)
    x_b = np.ascontiguousarray(pos_b[:, 0])
    y_b = np.ascontiguousarray(pos_b[:, 1])
    z_b = np.ascontiguousarray(pos_b[:, 2])

    is_abs = np.zeros(n, dtype=np.int32)
    is_abs[cluster.absorber_index] = 1

    ion_arr = (
        np.zeros(n, dtype=np.float64)
        if cluster.ionicity is None
        else np.ascontiguousarray(cluster.ionicity, dtype=np.float64)
    )
    crelax_arr = (
        np.ones(n, dtype=np.int32)
        if cluster.charge_relaxation is None
        else np.ascontiguousarray(cluster.charge_relaxation, dtype=np.int32)
    )

    holes_ptr = None
    c_holes = None
    if cluster.core_hole_labels is not None:
        c_holes = (ctypes.c_char_p * n)()
        for i, h in enumerate(cluster.core_hole_labels):
            c_holes[i] = None if h is None else h.encode("ascii")
        holes_ptr = c_holes

    ch_frac_ptr = ctypes.POINTER(ctypes.c_double)()
    ch_frac_arr = None
    if cluster.core_hole_fraction is not None:
        ch_frac_arr = np.ascontiguousarray(cluster.core_hole_fraction, dtype=np.float64)
        ch_frac_ptr = ch_frac_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    r_mt_arr = None
    r_mt_ptr = ctypes.POINTER(ctypes.c_double)()
    if cluster.r_mt_angstrom is not None:
        r_mt_arr = np.ascontiguousarray(
            np.asarray(cluster.r_mt_angstrom, dtype=np.float64) * ANGSTROM_TO_BOHR
        )
        r_mt_ptr = r_mt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    elif r_mt_overrides:
        r_mt_arr = np.array(
            [float(r_mt_overrides.get(sym, 0.0)) * ANGSTROM_TO_BOHR for sym in cluster.symbols],
            dtype=np.float64,
        )
        r_mt_ptr = r_mt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    ov_arr = None
    ov_ptr = ctypes.POINTER(ctypes.c_double)()
    if cluster.overlap_override is not None:
        ov_arr = np.ascontiguousarray(cluster.overlap_override, dtype=np.float64)
        ov_ptr = ov_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    elif element_overlaps:
        ov_arr = np.array(
            [float(element_overlaps.get(sym, -1.0)) for sym in cluster.symbols], dtype=np.float64
        )
        ov_ptr = ov_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    xc_enum = parse_xc_mode(xc)
    mt_mode_enum = parse_mt_mode(mt_mode)
    be_enum = parse_backend(backend)
    prec_enum = parse_precision(precision)
    tel = C_TarisTelemetry()
    err = ctypes.c_int(0)
    handle = lib.taris_build_muffintin_v2(
        n,
        z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        x_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        y_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        z_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        is_abs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ion_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        crelax_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        holes_ptr if holes_ptr is not None else ctypes.POINTER(ctypes.c_char_p)(),
        ch_frac_ptr,
        r_mt_ptr,
        ov_ptr,
        int(xc_enum),
        int(mt_mode_enum),
        float(radius_overlapping),
        float(hydrogen_radius_bohr),
        float(alpha_xalpha),
        1 if use_prototypes else 0,
        float(proto_tol_bohr),
        int(be_enum),
        int(prec_enum),
        ctypes.byref(tel),
        ctypes.byref(err),
    )
    if err.value != 0 or not handle:
        raise RuntimeError(f"taris_build_muffintin_v2 failed with code {err.value}")

    try:
        n_atoms_out = int(lib.taris_mt_n_atoms(ctypes.c_void_p(handle)))
        n_proto = int(lib.taris_mt_n_prototypes(ctypes.c_void_p(handle)))
        bulk_fns = _get_mt_bulk_fns(lib)
        if bulk_fns is not None:
            total_fn, unpack_fn = bulk_fns
            c_dbl_p = ctypes.POINTER(ctypes.c_double)
            c_int_p = ctypes.POINTER(ctypes.c_int)
            c_i64_p = ctypes.POINTER(ctypes.c_int64)
            c_sz_p = ctypes.POINTER(ctypes.c_size_t)
            total_nr = int(total_fn(ctypes.c_void_p(handle)))
            a2p = np.empty(n_atoms_out, dtype=np.int64)
            proto_z = np.empty(n_proto, dtype=np.int32)
            proto_r_mt = np.empty(n_proto, dtype=np.float64)
            proto_r_ws = np.empty(n_proto, dtype=np.float64)
            proto_offsets = np.empty(n_proto + 1, dtype=_SIZE_T_DTYPE)
            r_all = np.empty(total_nr, dtype=np.float64)
            rho_all = np.empty(total_nr, dtype=np.float64)
            v_all = np.empty(total_nr, dtype=np.float64)
            rc = unpack_fn(
                ctypes.c_void_p(handle),
                a2p.ctypes.data_as(c_i64_p),
                proto_z.ctypes.data_as(c_int_p),
                proto_r_mt.ctypes.data_as(c_dbl_p),
                proto_r_ws.ctypes.data_as(c_dbl_p),
                c_sz_p(),
                proto_offsets.ctypes.data_as(c_sz_p),
                r_all.ctypes.data_as(c_dbl_p) if total_nr > 0 else c_dbl_p(),
                rho_all.ctypes.data_as(c_dbl_p) if total_nr > 0 else c_dbl_p(),
                v_all.ctypes.data_as(c_dbl_p) if total_nr > 0 else c_dbl_p(),
            )
            if rc != 0:
                raise RuntimeError(f"taris_mt_unpack_bulk failed with code {rc}")
            res = MuffinTinResult(
                n_atoms=n_atoms_out,
                n_prototypes=n_proto,
                atom_to_proto=a2p,
                v_cons_ry=float(lib.taris_mt_v_cons_ry(ctypes.c_void_p(handle))),
                rho_int=float(lib.taris_mt_rho_int(ctypes.c_void_p(handle))),
                rs_int=float(lib.taris_mt_rs_int(ctypes.c_void_p(handle))),
                ef_tr_ry=float(lib.taris_mt_ef_tr_ry(ctypes.c_void_p(handle))),
                xc_mode=xc_enum,
                prototypes=[],
                _handle=int(handle),
                telemetry=tel.to_dict(),
            )
            sym_cache: dict[int, str] = {}
            z_list = proto_z.tolist()
            rmt_list = proto_r_mt.tolist()
            rws_list = proto_r_ws.tolist()
            off_list = proto_offsets.tolist()
            protos: list[PrototypePotential] = []
            for p in range(n_proto):
                z_val = z_list[p]
                sym = sym_cache.get(z_val)
                if sym is None:
                    sym = atomic_symbol_from_z(z_val)
                    sym_cache[z_val] = sym
                s0 = off_list[p]
                s1 = off_list[p + 1]
                protos.append(
                    PrototypePotential(
                        proto_index=p,
                        z=z_val,
                        symbol=sym,
                        r_mt_bohr=rmt_list[p],
                        r_ws_bohr=rws_list[p],
                        r_bohr=r_all[s0:s1],
                        rho_rad=rho_all[s0:s1],
                        v_coul_ry=v_all[s0:s1],
                        _parent=res,
                    )
                )
            res.prototypes = protos
            return res
    except Exception:
        lib.taris_free_muffintin(ctypes.c_void_p(handle))
        raise

    a2p = np.array(
        [int(lib.taris_mt_atom_to_proto(ctypes.c_void_p(handle), i)) for i in range(n)],
        dtype=np.int64,
    )

    res = MuffinTinResult(
        n_atoms=n_atoms_out,
        n_prototypes=n_proto,
        atom_to_proto=a2p,
        v_cons_ry=float(lib.taris_mt_v_cons_ry(ctypes.c_void_p(handle))),
        rho_int=float(lib.taris_mt_rho_int(ctypes.c_void_p(handle))),
        rs_int=float(lib.taris_mt_rs_int(ctypes.c_void_p(handle))),
        ef_tr_ry=float(lib.taris_mt_ef_tr_ry(ctypes.c_void_p(handle))),
        xc_mode=xc_enum,
        prototypes=[],
        _handle=int(handle),
        telemetry=tel.to_dict(),
    )

    for p in range(n_proto):
        nr = int(lib.taris_mt_proto_nr(ctypes.c_void_p(handle), p))
        z_val = int(lib.taris_mt_proto_z(ctypes.c_void_p(handle), p))
        r_ptr = lib.taris_mt_proto_r_ptr(ctypes.c_void_p(handle), p)
        rho_ptr = lib.taris_mt_proto_rho_rad_ptr(ctypes.c_void_p(handle), p)
        v_ptr = lib.taris_mt_proto_v_coul_ry_ptr(ctypes.c_void_p(handle), p)
        res.prototypes.append(
            PrototypePotential(
                proto_index=p,
                z=z_val,
                symbol=atomic_symbol_from_z(z_val),
                r_mt_bohr=float(lib.taris_mt_proto_r_mt(ctypes.c_void_p(handle), p)),
                r_ws_bohr=float(lib.taris_mt_proto_r_ws(ctypes.c_void_p(handle), p)),
                r_bohr=np.ctypeslib.as_array(r_ptr, shape=(nr,)).copy(),
                rho_rad=np.ctypeslib.as_array(rho_ptr, shape=(nr,)).copy(),
                v_coul_ry=np.ctypeslib.as_array(v_ptr, shape=(nr,)).copy(),
                _parent=res,
            )
        )

    return res
