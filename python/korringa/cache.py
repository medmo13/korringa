"""Host-RAM LRU, atomic SHA-256 disk cache, and canonical single-site T-matrix container.

Runtime dependencies: strictly Python >=3.11 stdlib + NumPy at module top level.
Optional HDF5 spill via ``h5py`` is imported lazily inside ``spill_to_hdf5`` /
``load_from_hdf5`` and transparently falls back to atomic ``.npz`` archives when
``h5py`` is unavailable or ``enable_hdf5_spill`` is False.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, fields, is_dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePath
import re
import sys
import tempfile
import threading
from typing import Any, Dict, Mapping, Optional, Tuple, Union
import numpy as np


_ALLOWED_WAVE_CONVENTIONS = frozenset({"exp(+i*k*r)", "exp(-i*k*r)"})
_ALLOWED_T_CONVENTIONS = frozenset(
    {
        "korringa",
        "kkr",
        "edac",
        "msspec",
        "phagen",
        "phagen_conj",
        "taris_kkr",
    }
)
_ALLOWED_T_UNITS = frozenset({"dimensionless", "angstrom", "bohr", "au", "a.u."})
_ALLOWED_ANGULAR_ORDERINGS = frozenset(
    {
        "l=l*(l+1)+m",
        "l*(l+1)+m",
        "l=l^2+l+m",
        "(l,m)",
        "kappa_mu",
    }
)
_ALLOWED_RELATIVISTIC_MODES = frozenset(
    {
        "nr",
        "sr",
        "so",
        "dirac",
        "non_relativistic",
        "scalar_relativistic",
        "spin_orbit",
    }
)
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _require_nonempty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty str, got {val!r}")
    return val.strip()


def _encode_array_json_safe(arr: np.ndarray) -> Any:
    if np.iscomplexobj(arr):
        return {"real": np.real(arr).tolist(), "imag": np.imag(arr).tolist()}
    return arr.tolist()


def _decode_complex_array(raw: Any, ndim_hint: Optional[int] = None) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        arr = np.ascontiguousarray(raw, dtype=np.complex128)
    elif isinstance(raw, Mapping) and "real" in raw and "imag" in raw:
        re_arr = np.asarray(raw["real"], dtype=np.float64)
        im_arr = np.asarray(raw["imag"], dtype=np.float64)
        if re_arr.shape != im_arr.shape:
            raise ValueError(f"Complex array real shape {re_arr.shape} != imag shape {im_arr.shape}")
        arr = np.ascontiguousarray(re_arr + 1.0j * im_arr, dtype=np.complex128)
    else:
        arr = np.ascontiguousarray(raw, dtype=np.complex128)
    if ndim_hint is not None and arr.ndim != ndim_hint:
        if ndim_hint == 1:
            arr = arr.ravel()
    return arr


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return _encode_array_json_safe(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.complexfloating, complex)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, PurePath):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        if hasattr(obj, "as_dict"):
            return obj.as_dict()  # type: ignore[no-any-return]
        return {f.name: _json_safe(getattr(obj, f.name)) for f in fields(obj)}
    return obj


@dataclass
class BasisMeta:
    """Angular-momentum basis, wave convention, and T-matrix normalization metadata."""

    l_max: int
    l_max_per_atom: Optional[Tuple[int, ...]] = None
    wave_convention: str = "exp(+i*k*r)"
    t_convention: str = "korringa"
    t_units: str = "dimensionless"
    angular_ordering: str = "L=l*(l+1)+m"
    relativistic_mode: str = "sr"

    def __post_init__(self) -> None:
        if not _is_strict_int(self.l_max):
            raise ValueError(
                f"BasisMeta.l_max must be an int, got {type(self.l_max).__name__} ({self.l_max!r})"
            )
        self.l_max = int(self.l_max)
        if self.l_max < 0:
            raise ValueError(f"BasisMeta.l_max must be >= 0, got {self.l_max}")

        if self.l_max_per_atom is not None:
            if isinstance(self.l_max_per_atom, (str, bytes)):
                raise ValueError(
                    f"BasisMeta.l_max_per_atom must be a sequence of ints, got {self.l_max_per_atom!r}"
                )
            raw_seq = list(self.l_max_per_atom)
            if not raw_seq:
                raise ValueError("BasisMeta.l_max_per_atom cannot be empty when provided")
            norm_lpa = []
            for idx, v in enumerate(raw_seq):
                if not _is_strict_int(v):
                    raise ValueError(
                        f"BasisMeta.l_max_per_atom[{idx}] must be an int, got {type(v).__name__} ({v!r})"
                    )
                iv = int(v)
                if iv < 0 or iv > self.l_max:
                    raise ValueError(
                        f"BasisMeta.l_max_per_atom[{idx}]={iv} must satisfy 0 <= l <= l_max={self.l_max}"
                    )
                norm_lpa.append(iv)
            self.l_max_per_atom = tuple(norm_lpa)

        self.wave_convention = _require_nonempty_str(self.wave_convention, "BasisMeta.wave_convention")
        if self.wave_convention.lower() not in _ALLOWED_WAVE_CONVENTIONS:
            raise ValueError(
                f"Unsupported BasisMeta.wave_convention={self.wave_convention!r}; "
                f"expected one of {sorted(_ALLOWED_WAVE_CONVENTIONS)}"
            )

        self.t_convention = _require_nonempty_str(self.t_convention, "BasisMeta.t_convention")
        t_conv_norm = self.t_convention.lower().replace("-", "_")
        if t_conv_norm not in _ALLOWED_T_CONVENTIONS:
            raise ValueError(
                f"Unsupported BasisMeta.t_convention={self.t_convention!r}; "
                f"expected one of {sorted(_ALLOWED_T_CONVENTIONS)}"
            )

        self.t_units = _require_nonempty_str(self.t_units, "BasisMeta.t_units")
        t_units_norm = self.t_units.lower()
        if t_units_norm not in _ALLOWED_T_UNITS:
            raise ValueError(
                f"Unsupported BasisMeta.t_units={self.t_units!r}; expected one of {sorted(_ALLOWED_T_UNITS)}"
            )

        if t_conv_norm == "taris_kkr" and t_units_norm == "dimensionless":
            raise ValueError("BasisMeta.t_convention='taris_kkr' requires length t_units (e.g. 'Angstrom').")

        self.angular_ordering = _require_nonempty_str(self.angular_ordering, "BasisMeta.angular_ordering")
        if self.angular_ordering.lower().replace(" ", "") not in _ALLOWED_ANGULAR_ORDERINGS:
            raise ValueError(
                f"Unsupported BasisMeta.angular_ordering={self.angular_ordering!r}; "
                f"expected one of {sorted(_ALLOWED_ANGULAR_ORDERINGS)}"
            )

        self.relativistic_mode = _require_nonempty_str(self.relativistic_mode, "BasisMeta.relativistic_mode")
        if self.relativistic_mode.lower().replace("-", "_") not in _ALLOWED_RELATIVISTIC_MODES:
            raise ValueError(
                f"Unsupported BasisMeta.relativistic_mode={self.relativistic_mode!r}; "
                f"expected one of {sorted(_ALLOWED_RELATIVISTIC_MODES)}"
            )

    @property
    def n_channels_max(self) -> int:
        return (self.l_max + 1) ** 2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "l_max": int(self.l_max),
            "l_max_per_atom": None if self.l_max_per_atom is None else [int(x) for x in self.l_max_per_atom],
            "wave_convention": str(self.wave_convention),
            "t_convention": str(self.t_convention),
            "t_units": str(self.t_units),
            "angular_ordering": str(self.angular_ordering),
            "relativistic_mode": str(self.relativistic_mode),
        }

    def as_dict(self) -> Dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BasisMeta":
        if not isinstance(d, Mapping):
            raise ValueError(f"BasisMeta.from_dict expected a mapping, got {type(d).__name__}")
        if "l_max" not in d:
            raise ValueError("BasisMeta.from_dict missing required field 'l_max'")
        lpa_raw = d.get("l_max_per_atom")
        lpa = None if lpa_raw is None else tuple(int(x) for x in lpa_raw)
        return cls(
            l_max=int(d["l_max"]),
            l_max_per_atom=lpa,
            wave_convention=str(d.get("wave_convention", "exp(+i*k*r)")),
            t_convention=str(d.get("t_convention", "korringa")),
            t_units=str(d.get("t_units", "dimensionless")),
            angular_ordering=str(d.get("angular_ordering", "L=l*(l+1)+m")),
            relativistic_mode=str(d.get("relativistic_mode", "sr")),
        )


def _hash_array(hasher: "hashlib._Hash", arr: np.ndarray) -> None:
    hasher.update(f"ndarray:{arr.ndim}:".encode("utf-8"))
    for dim in arr.shape:
        hasher.update(f"{int(dim)},".encode("utf-8"))
    if arr.dtype == object:
        hasher.update(b"object:")
        for item in arr.flat:
            _hash_any(hasher, item)
        return
    if np.issubdtype(arr.dtype, np.str_) or np.issubdtype(arr.dtype, np.bytes_):
        hasher.update(f"{arr.dtype.kind}:".encode("utf-8"))
        for item in arr.flat:
            _hash_any(hasher, item.item() if hasattr(item, "item") else item)
        return
    norm_dtype = arr.dtype.newbyteorder("<")
    canon = np.ascontiguousarray(arr, dtype=norm_dtype)
    hasher.update(f"{norm_dtype.str}:".encode("utf-8"))
    hasher.update(canon.tobytes(order="C"))


def _hash_any(hasher: "hashlib._Hash", obj: Any) -> None:
    if obj is None:
        hasher.update(b"none;")
        return
    if isinstance(obj, (bool, np.bool_)):
        hasher.update(b"bool:1;" if bool(obj) else b"bool:0;")
        return
    if isinstance(obj, (int, np.integer)):
        hasher.update(f"int:{int(obj)};".encode("utf-8"))
        return
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if math.isnan(fv):
            hasher.update(b"float:nan;")
        elif fv == 0.0:
            hasher.update(b"float:0.0;")
        else:
            hasher.update(f"float:{fv.hex()};".encode("utf-8"))
        return
    if isinstance(obj, (complex, np.complexfloating)):
        hasher.update(b"complex:")
        _hash_any(hasher, float(obj.real))
        _hash_any(hasher, float(obj.imag))
        return
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        hasher.update(f"str:{len(b)}:".encode("utf-8"))
        hasher.update(b)
        hasher.update(b";")
        return
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        hasher.update(f"bytes:{len(raw)}:".encode("utf-8"))
        hasher.update(raw)
        hasher.update(b";")
        return
    if isinstance(obj, PurePath):
        _hash_any(hasher, ("PurePath", str(obj)))
        return
    if isinstance(obj, np.ndarray):
        _hash_array(hasher, obj)
        return
    if isinstance(obj, SingleSiteT):
        hasher.update(f"SingleSiteT:{obj.fingerprint()};".encode("utf-8"))
        return
    if isinstance(obj, BasisMeta):
        hasher.update(b"BasisMeta:")
        _hash_any(hasher, obj.to_dict())
        return
    if hasattr(obj, "to_c_dict") and callable(obj.to_c_dict):
        hasher.update(f"cdict:{type(obj).__qualname__}:".encode("utf-8"))
        _hash_any(hasher, obj.to_c_dict())
        if hasattr(obj, "emitter") and hasattr(obj.emitter, "to_c_dict"):
            hasher.update(b"emitter:")
            _hash_any(hasher, obj.emitter.to_c_dict())
        if hasattr(obj, "debye_temp_K"):
            hasher.update(b"debye_temp_K:")
            _hash_any(hasher, obj.debye_temp_K)
        if hasattr(obj, "metadata") and isinstance(obj.metadata, Mapping):
            hasher.update(b"metadata:")
            _hash_any(hasher, obj.metadata)
        return
    if hasattr(obj, "as_dict") and callable(obj.as_dict):
        hasher.update(f"asdict:{type(obj).__qualname__}:".encode("utf-8"))
        _hash_any(hasher, obj.as_dict())
        return
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        hasher.update(f"todict:{type(obj).__qualname__}:".encode("utf-8"))
        _hash_any(hasher, obj.to_dict())
        return
    if is_dataclass(obj) and not isinstance(obj, type):
        hasher.update(f"dc:{type(obj).__qualname__}:".encode("utf-8"))
        for f in fields(obj):
            _hash_any(hasher, f.name)
            _hash_any(hasher, getattr(obj, f.name))
        return
    if isinstance(obj, Mapping):
        hasher.update(f"map:{len(obj)}:".encode("utf-8"))
        for k in sorted(obj.keys(), key=lambda x: (type(x).__name__, str(x))):
            _hash_any(hasher, k)
            _hash_any(hasher, obj[k])
        return
    if isinstance(obj, (list, tuple)):
        tag = "list" if isinstance(obj, list) else "tuple"
        hasher.update(f"{tag}:{len(obj)}:".encode("utf-8"))
        for item in obj:
            _hash_any(hasher, item)
        return
    if isinstance(obj, (set, frozenset)):
        tag = "set" if isinstance(obj, set) else "frozenset"
        elem_digests = sorted(KorringaCache.compute_key(item) for item in obj)
        hasher.update(f"{tag}:{len(elem_digests)}:".encode("utf-8"))
        for dig in elem_digests:
            hasher.update(dig.encode("ascii"))
        return
    hasher.update(f"repr:{type(obj).__qualname__}:{repr(obj)};".encode("utf-8"))


@dataclass
class SingleSiteT:
    """Canonical energy-dependent single-site scattering table with basis metadata."""

    energies_ext_eV: np.ndarray
    k_tilde_angstrom: np.ndarray
    delta_l: np.ndarray
    t_matrix: np.ndarray
    atom_to_type: np.ndarray
    basis_meta: BasisMeta
    v0_per_energy_eV: Optional[np.ndarray] = None
    radial_e1: Optional[np.ndarray] = None
    radial_e1_so: Optional[np.ndarray] = None
    has_radial: bool = True
    device_id: int = -1
    device_ptrs: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.basis_meta, Mapping):
            self.basis_meta = BasisMeta.from_dict(self.basis_meta)
        elif not isinstance(self.basis_meta, BasisMeta):
            raise ValueError(
                f"SingleSiteT.basis_meta must be BasisMeta, got {type(self.basis_meta).__name__}"
            )

        self.energies_ext_eV = np.ascontiguousarray(self.energies_ext_eV, dtype=np.float64).ravel()
        if self.energies_ext_eV.size == 0 or not np.all(np.isfinite(self.energies_ext_eV)):
            raise ValueError("SingleSiteT.energies_ext_eV must be non-empty and finite")
        n_e = int(self.energies_ext_eV.size)

        self.k_tilde_angstrom = np.ascontiguousarray(self.k_tilde_angstrom, dtype=np.complex128).ravel()
        if self.k_tilde_angstrom.shape != (n_e,) or not np.all(np.isfinite(self.k_tilde_angstrom)):
            raise ValueError(
                f"SingleSiteT.k_tilde_angstrom must be finite with shape ({n_e},), "
                f"got {self.k_tilde_angstrom.shape}"
            )

        dl = np.ascontiguousarray(self.delta_l, dtype=np.complex128)
        if dl.ndim == 2:
            dl = np.ascontiguousarray(dl[:, None, :], dtype=np.complex128)
        if dl.ndim != 3:
            raise ValueError(f"SingleSiteT.delta_l must be 2D or 3D, got shape {dl.shape}")
        if dl.shape[0] != n_e:
            raise ValueError(f"SingleSiteT.delta_l energy axis {dl.shape[0]} != {n_e}")
        if dl.shape[1] <= 0:
            raise ValueError(f"SingleSiteT.delta_l must have n_types >= 1, got {dl.shape}")
        if dl.shape[2] != self.basis_meta.l_max + 1:
            raise ValueError(
                f"SingleSiteT.delta_l l-axis {dl.shape[2]} != basis_meta.l_max + 1 ({self.basis_meta.l_max + 1})"
            )
        if not np.all(np.isfinite(dl)):
            raise ValueError("SingleSiteT.delta_l contains non-finite values")
        self.delta_l = dl

        tm = np.ascontiguousarray(self.t_matrix, dtype=np.complex128)
        if tm.ndim == 2:
            tm = np.ascontiguousarray(tm[:, None, :], dtype=np.complex128)
        if tm.shape != dl.shape or not np.all(np.isfinite(tm)):
            raise ValueError(f"SingleSiteT.t_matrix must be finite with shape {dl.shape}, got {tm.shape}")
        self.t_matrix = tm

        a2t = np.ascontiguousarray(self.atom_to_type, dtype=np.int32).ravel()
        n_types = int(dl.shape[1])
        if a2t.size == 0 or np.any(a2t < 0) or np.any(a2t >= n_types):
            raise ValueError(
                f"SingleSiteT.atom_to_type must be non-empty with indices in [0, {n_types}), "
                f"got shape {a2t.shape}"
            )
        self.atom_to_type = a2t

        if self.basis_meta.l_max_per_atom is not None and len(self.basis_meta.l_max_per_atom) != a2t.size:
            raise ValueError(
                f"basis_meta.l_max_per_atom length {len(self.basis_meta.l_max_per_atom)} "
                f"!= atom_to_type size {a2t.size}"
            )

        if self.v0_per_energy_eV is not None:
            v0 = np.ascontiguousarray(self.v0_per_energy_eV, dtype=np.float64).ravel()
            if v0.shape != (n_e,) or not np.all(np.isfinite(v0)):
                raise ValueError(
                    f"SingleSiteT.v0_per_energy_eV must be finite with shape ({n_e},), got {v0.shape}"
                )
            self.v0_per_energy_eV = v0

        if self.radial_e1 is not None:
            re1 = np.ascontiguousarray(self.radial_e1, dtype=np.complex128)
            if re1.ndim not in (1, 2) or re1.shape[0] != n_e or not np.all(np.isfinite(re1)):
                raise ValueError(
                    f"SingleSiteT.radial_e1 must be finite 1D/2D with leading dim {n_e}, got {re1.shape}"
                )
            self.radial_e1 = re1

        if self.radial_e1_so is not None:
            re1_so = np.ascontiguousarray(self.radial_e1_so, dtype=np.complex128)
            if re1_so.ndim not in (1, 2) or re1_so.shape[0] != n_e or not np.all(np.isfinite(re1_so)):
                raise ValueError(
                    f"SingleSiteT.radial_e1_so must be finite 1D/2D with leading dim {n_e}, got {re1_so.shape}"
                )
            self.radial_e1_so = re1_so

        self.has_radial = bool(self.has_radial)
        if not _is_strict_int(self.device_id):
            raise ValueError(f"SingleSiteT.device_id must be int, got {self.device_id!r}")
        self.device_id = int(self.device_id)
        self.device_ptrs = None if self.device_ptrs is None else dict(self.device_ptrs)
        self.metadata = dict(self.metadata)

    @classmethod
    def from_phase_table(cls, pt: Mapping[str, Any]) -> "SingleSiteT":
        """Construct a ``SingleSiteT`` from a ``korringa`` PhaseShiftTable mapping."""
        if not isinstance(pt, Mapping):
            raise TypeError(f"from_phase_table expected a mapping, got {type(pt).__name__}")
        if "energies_ext_eV" not in pt:
            raise ValueError("PhaseShiftTable missing required key 'energies_ext_eV'")
        if "delta_l" not in pt:
            raise ValueError("PhaseShiftTable missing required key 'delta_l'")

        e_ext = np.ascontiguousarray(pt["energies_ext_eV"], dtype=np.float64).ravel()
        n_e = int(e_ext.size)

        dl = np.ascontiguousarray(pt["delta_l"], dtype=np.complex128)
        if dl.ndim == 2:
            dl = np.ascontiguousarray(dl[:, None, :], dtype=np.complex128)
        if dl.ndim != 3:
            raise ValueError(f"PhaseShiftTable delta_l must be 2D or 3D, got {dl.shape}")

        l_max = int(pt.get("l_max", dl.shape[-1] - 1))

        kt_raw = pt.get("k_tilde", pt.get("k_tilde_angstrom"))
        if kt_raw is not None:
            k_tilde = np.ascontiguousarray(kt_raw, dtype=np.complex128).ravel()
        else:
            v0_val = float(pt.get("v0_eV", 10.0))
            v_mt0 = float(pt.get("v_mt0_eV", 0.0))
            imfp = np.ascontiguousarray(pt.get("imfp_A", np.full(n_e, 8.0)), dtype=np.float64).ravel()
            hbar2_2me = 3.809982116140719
            k_re = np.sqrt(np.maximum(e_ext + v0_val - v_mt0, 1e-4) / hbar2_2me)
            k_im = np.where(imfp > 1e-12, 0.5 / np.maximum(imfp, 1e-12), 0.0)
            k_tilde = np.ascontiguousarray(k_re + 1.0j * k_im, dtype=np.complex128)

        if "t_matrix" in pt and pt["t_matrix"] is not None:
            t_mat = np.ascontiguousarray(pt["t_matrix"], dtype=np.complex128)
            t_conv = str(pt.get("t_convention", "korringa"))
            t_units = str(pt.get("t_units", "dimensionless"))
        elif "t_bare" in pt and pt["t_bare"] is not None:
            t_mat = np.ascontiguousarray(pt["t_bare"], dtype=np.complex128)
            t_conv = "korringa"
            t_units = "dimensionless"
        else:
            t_mat = np.ascontiguousarray(0.5 * (np.exp(2.0j * dl) - 1.0), dtype=np.complex128)
            t_conv = "korringa"
            t_units = "dimensionless"

        a2t_raw = pt.get("atom_to_type")
        if a2t_raw is None:
            atom_to_type = np.arange(dl.shape[1], dtype=np.int32)
        else:
            atom_to_type = np.ascontiguousarray(a2t_raw, dtype=np.int32).ravel()

        if "basis_meta" in pt and pt["basis_meta"] is not None:
            bm_raw = pt["basis_meta"]
            if not isinstance(bm_raw, BasisMeta):
                if not isinstance(bm_raw, Mapping):
                    raise ValueError("SingleSiteT.from_dict missing valid 'basis_meta' mapping")
                basis_meta = BasisMeta.from_dict(bm_raw)
            else:
                basis_meta = bm_raw
        else:
            rel_raw = str(pt.get("relativistic_mode", pt.get("relativity", "sr")))
            lpa_raw = pt.get("l_max_per_atom")
            basis_meta = BasisMeta(
                l_max=l_max,
                l_max_per_atom=None if lpa_raw is None else tuple(int(x) for x in lpa_raw),
                wave_convention=str(pt.get("wave_convention", "exp(+i*k*r)")),
                t_convention=t_conv,
                t_units=t_units,
                angular_ordering=str(pt.get("angular_ordering", "L=l*(l+1)+m")),
                relativistic_mode=rel_raw,
            )

        v0_pe: Optional[np.ndarray] = None
        if pt.get("v0_per_energy_eV") is not None:
            v0_pe = np.ascontiguousarray(pt["v0_per_energy_eV"], dtype=np.float64).ravel()
        elif "v0_eV" in pt and pt["v0_eV"] is not None:
            v0_pe = np.full(n_e, float(pt["v0_eV"]), dtype=np.float64)

        has_rad = bool(pt.get("has_radial", True))
        rad_e1: Optional[np.ndarray] = None
        if pt.get("radial_e1") is not None:
            rad_e1 = np.ascontiguousarray(pt["radial_e1"], dtype=np.complex128)
        elif "radial_dipole_minus" in pt or "radial_dipole_plus" in pt:
            rad_m = np.ascontiguousarray(
                pt.get("radial_dipole_minus", np.zeros(n_e, dtype=np.complex128)),
                dtype=np.complex128,
            ).ravel()
            default_p = np.ones(n_e, dtype=np.complex128) if has_rad else np.zeros(n_e, dtype=np.complex128)
            rad_p = np.ascontiguousarray(pt.get("radial_dipole_plus", default_p), dtype=np.complex128).ravel()
            rad_e1 = np.ascontiguousarray(np.column_stack([rad_m, rad_p]), dtype=np.complex128)

        rad_e1_so = (
            None
            if pt.get("radial_e1_so") is None
            else np.ascontiguousarray(pt["radial_e1_so"], dtype=np.complex128)
        )

        meta = dict(pt.get("metadata", {})) if isinstance(pt.get("metadata"), Mapping) else {}
        if "v_mt0_eV" in pt and pt["v_mt0_eV"] is not None:
            meta.setdefault("v_mt0_eV", float(pt["v_mt0_eV"]))
        if "imfp_A" in pt and pt["imfp_A"] is not None:
            meta.setdefault("imfp_A", np.asarray(pt["imfp_A"], dtype=np.float64).ravel().tolist())
        if "tmatrix_symmetry" in pt and pt["tmatrix_symmetry"] is not None:
            meta.setdefault("tmatrix_symmetry", int(pt["tmatrix_symmetry"]))
        if "spin_channel" in pt and pt["spin_channel"] is not None:
            meta.setdefault("spin_channel", str(pt["spin_channel"]))
        if "t_convention" in pt and pt["t_convention"] is not None and "t_matrix" not in pt:
            meta.setdefault("source_t_convention", str(pt["t_convention"]))

        return cls(
            energies_ext_eV=e_ext,
            k_tilde_angstrom=k_tilde,
            delta_l=dl,
            t_matrix=t_mat,
            atom_to_type=atom_to_type,
            basis_meta=basis_meta,
            v0_per_energy_eV=v0_pe,
            radial_e1=rad_e1,
            radial_e1_so=rad_e1_so,
            has_radial=has_rad,
            device_id=int(pt.get("device_id", -1)),
            device_ptrs=pt.get("device_ptrs"),
            metadata=meta,
        )

    def to_phase_table(self) -> Dict[str, Any]:
        """Convert back to a ``korringa::PhaseShiftTable`` C-API dictionary."""
        n_e = int(self.energies_ext_eV.size)
        if self.v0_per_energy_eV is not None:
            v0_pe = np.ascontiguousarray(self.v0_per_energy_eV, dtype=np.float64)
            v0_scalar = float(v0_pe[0])
        else:
            v0_scalar = 10.0
            v0_pe = np.full(n_e, v0_scalar, dtype=np.float64)

        if "imfp_A" in self.metadata:
            imfp_arr = np.ascontiguousarray(self.metadata["imfp_A"], dtype=np.float64).ravel()
            if imfp_arr.size != n_e:
                k_im = np.imag(self.k_tilde_angstrom)
                imfp_arr = np.where(
                    np.abs(k_im) > 1e-12,
                    0.5 / np.maximum(k_im, 1e-12),
                    1e30,
                )
        else:
            k_im = np.imag(self.k_tilde_angstrom)
            imfp_arr = np.where(
                np.abs(k_im) > 1e-12,
                0.5 / np.maximum(k_im, 1e-12),
                1e30,
            )

        if self.radial_e1 is not None:
            if self.radial_e1.ndim == 2 and self.radial_e1.shape[1] >= 2:
                rad_m = np.ascontiguousarray(self.radial_e1[:, 0], dtype=np.complex128)
                rad_p = np.ascontiguousarray(self.radial_e1[:, 1], dtype=np.complex128)
            else:
                rad_p = np.ascontiguousarray(self.radial_e1.ravel(), dtype=np.complex128)
                rad_m = np.zeros(n_e, dtype=np.complex128)
        else:
            rad_m = np.zeros(n_e, dtype=np.complex128)
            rad_p = (
                np.ones(n_e, dtype=np.complex128) if self.has_radial else np.zeros(n_e, dtype=np.complex128)
            )

        out: Dict[str, Any] = {
            "energies_ext_eV": np.ascontiguousarray(self.energies_ext_eV, dtype=np.float64),
            "v0_per_energy_eV": v0_pe,
            "k_tilde": np.ascontiguousarray(self.k_tilde_angstrom, dtype=np.complex128),
            "imfp_A": np.ascontiguousarray(imfp_arr, dtype=np.float64),
            "delta_l": np.ascontiguousarray(self.delta_l, dtype=np.complex128),
            "radial_dipole_minus": rad_m,
            "radial_dipole_plus": rad_p,
            "v_mt0_eV": float(self.metadata.get("v_mt0_eV", 0.0)),
            "v0_eV": v0_scalar,
            "atom_to_type": np.ascontiguousarray(self.atom_to_type, dtype=np.int32),
            "l_max": int(self.basis_meta.l_max),
            "n_types": int(self.delta_l.shape[1]),
            "has_radial": bool(self.has_radial),
            "wave_convention": self.basis_meta.wave_convention,
            "relativistic_mode": self.basis_meta.relativistic_mode,
        }
        if "tmatrix_symmetry" in self.metadata:
            out["tmatrix_symmetry"] = int(self.metadata["tmatrix_symmetry"])
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    def as_dict(self) -> Dict[str, Any]:
        """Serialize into a JSON-safe dictionary."""
        return {
            "energies_ext_eV": _encode_array_json_safe(self.energies_ext_eV),
            "k_tilde_angstrom": _encode_array_json_safe(self.k_tilde_angstrom),
            "delta_l": _encode_array_json_safe(self.delta_l),
            "t_matrix": _encode_array_json_safe(self.t_matrix),
            "atom_to_type": _encode_array_json_safe(self.atom_to_type),
            "basis_meta": self.basis_meta.to_dict(),
            "v0_per_energy_eV": (
                None if self.v0_per_energy_eV is None else _encode_array_json_safe(self.v0_per_energy_eV)
            ),
            "radial_e1": None if self.radial_e1 is None else _encode_array_json_safe(self.radial_e1),
            "radial_e1_so": None if self.radial_e1_so is None else _encode_array_json_safe(self.radial_e1_so),
            "has_radial": bool(self.has_radial),
            "device_id": int(self.device_id),
            "device_ptrs": None,
            "metadata": _json_safe(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SingleSiteT":
        """Reconstruct a ``SingleSiteT`` from a serialized dictionary."""
        if not isinstance(d, Mapping):
            raise ValueError(f"SingleSiteT.from_dict expected a mapping, got {type(d).__name__}")
        bm_raw = d.get("basis_meta")
        if not isinstance(bm_raw, BasisMeta):
            if not isinstance(bm_raw, Mapping):
                raise ValueError("SingleSiteT.from_dict missing valid 'basis_meta' mapping")
            basis_meta = BasisMeta.from_dict(bm_raw)
        else:
            basis_meta = bm_raw
        return cls(
            energies_ext_eV=np.asarray(d["energies_ext_eV"], dtype=np.float64),
            k_tilde_angstrom=_decode_complex_array(d["k_tilde_angstrom"], ndim_hint=1),
            delta_l=_decode_complex_array(d["delta_l"]),
            t_matrix=_decode_complex_array(d["t_matrix"]),
            atom_to_type=np.asarray(d["atom_to_type"], dtype=np.int32),
            basis_meta=basis_meta,
            v0_per_energy_eV=(
                None
                if d.get("v0_per_energy_eV") is None
                else np.asarray(d["v0_per_energy_eV"], dtype=np.float64)
            ),
            radial_e1=None if d.get("radial_e1") is None else _decode_complex_array(d["radial_e1"]),
            radial_e1_so=None if d.get("radial_e1_so") is None else _decode_complex_array(d["radial_e1_so"]),
            has_radial=bool(d.get("has_radial", True)),
            device_id=int(d.get("device_id", -1)),
            device_ptrs=None if d.get("device_ptrs") is None else dict(d["device_ptrs"]),
            metadata={} if d.get("metadata") is None else dict(d["metadata"]),
        )

    def fingerprint(self) -> str:
        """Compute deterministic 64-character SHA-256 hex digest of scattering data & basis."""
        h = hashlib.sha256()
        h.update(b"SingleSiteT:v1:")
        _hash_array(h, self.energies_ext_eV)
        _hash_array(h, self.k_tilde_angstrom)
        _hash_array(h, self.delta_l)
        _hash_array(h, self.t_matrix)
        _hash_array(h, self.atom_to_type)
        _hash_any(h, self.basis_meta.to_dict())
        _hash_any(h, self.v0_per_energy_eV)
        _hash_any(h, self.radial_e1)
        _hash_any(h, self.radial_e1_so)
        _hash_any(h, self.has_radial)
        return h.hexdigest()


def _estimate_nbytes(value: Any) -> int:
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, SingleSiteT):
        total = (
            value.energies_ext_eV.nbytes
            + value.k_tilde_angstrom.nbytes
            + value.delta_l.nbytes
            + value.t_matrix.nbytes
            + value.atom_to_type.nbytes
            + 256
        )
        if value.v0_per_energy_eV is not None:
            total += value.v0_per_energy_eV.nbytes
        if value.radial_e1 is not None:
            total += value.radial_e1.nbytes
        if value.radial_e1_so is not None:
            total += value.radial_e1_so.nbytes
        return int(total)
    if isinstance(value, Mapping):
        return 64 * len(value) + sum(_estimate_nbytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return 64 + sum(_estimate_nbytes(v) for v in value)
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    return int(sys.getsizeof(value))


def _pack_payload(value: Any, arrays: Dict[str, np.ndarray]) -> Any:
    if isinstance(value, np.ndarray):
        name = f"arr_{len(arrays)}"
        arrays[name] = np.ascontiguousarray(value)
        return {"__korringa_type__": "ndarray", "ref": name}
    if isinstance(value, SingleSiteT):
        meta: Dict[str, Any] = {
            "__korringa_type__": "SingleSiteT",
            "basis_meta": value.basis_meta.to_dict(),
            "has_radial": bool(value.has_radial),
            "device_id": int(value.device_id),
            "metadata": _json_safe(value.metadata),
            "energies_ext_eV": _pack_payload(value.energies_ext_eV, arrays),
            "k_tilde_angstrom": _pack_payload(value.k_tilde_angstrom, arrays),
            "delta_l": _pack_payload(value.delta_l, arrays),
            "t_matrix": _pack_payload(value.t_matrix, arrays),
            "atom_to_type": _pack_payload(value.atom_to_type, arrays),
            "v0_per_energy_eV": (
                None if value.v0_per_energy_eV is None else _pack_payload(value.v0_per_energy_eV, arrays)
            ),
            "radial_e1": None if value.radial_e1 is None else _pack_payload(value.radial_e1, arrays),
            "radial_e1_so": (
                None if value.radial_e1_so is None else _pack_payload(value.radial_e1_so, arrays)
            ),
        }
        return meta
    if isinstance(value, BasisMeta):
        return {"__korringa_type__": "BasisMeta", "data": value.to_dict()}
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.complexfloating, complex)):
        return {"__korringa_type__": "complex", "real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, tuple):
        return {"__korringa_type__": "tuple", "items": [_pack_payload(v, arrays) for v in value]}
    if isinstance(value, list):
        return [_pack_payload(v, arrays) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _pack_payload(v, arrays) for k, v in value.items()}
    if isinstance(value, PurePath):
        return str(value)
    if value is None or isinstance(value, str):
        return value
    return _json_safe(value)


def _unpack_payload(node: Any, arrays: Mapping[str, np.ndarray]) -> Any:
    if isinstance(node, list):
        return [_unpack_payload(v, arrays) for v in node]
    if isinstance(node, Mapping):
        ktype = node.get("__korringa_type__")
        if ktype == "ndarray":
            return np.ascontiguousarray(arrays[str(node["ref"])])
        if ktype == "complex":
            return complex(float(node["real"]), float(node["imag"]))
        if ktype == "tuple":
            return tuple(_unpack_payload(v, arrays) for v in node["items"])
        if ktype == "BasisMeta":
            return BasisMeta.from_dict(node["data"])
        if ktype == "SingleSiteT":
            return SingleSiteT(
                energies_ext_eV=_unpack_payload(node["energies_ext_eV"], arrays),
                k_tilde_angstrom=_unpack_payload(node["k_tilde_angstrom"], arrays),
                delta_l=_unpack_payload(node["delta_l"], arrays),
                t_matrix=_unpack_payload(node["t_matrix"], arrays),
                atom_to_type=_unpack_payload(node["atom_to_type"], arrays),
                basis_meta=BasisMeta.from_dict(node["basis_meta"]),
                v0_per_energy_eV=(
                    None
                    if node.get("v0_per_energy_eV") is None
                    else _unpack_payload(node["v0_per_energy_eV"], arrays)
                ),
                radial_e1=(
                    None if node.get("radial_e1") is None else _unpack_payload(node["radial_e1"], arrays)
                ),
                radial_e1_so=(
                    None
                    if node.get("radial_e1_so") is None
                    else _unpack_payload(node["radial_e1_so"], arrays)
                ),
                has_radial=bool(node.get("has_radial", True)),
                device_id=int(node.get("device_id", -1)),
                device_ptrs=None,
                metadata={} if node.get("metadata") is None else dict(node["metadata"]),
            )
        return {str(k): _unpack_payload(v, arrays) for k, v in node.items()}
    return node


def _atomic_write_bytes(target_path: Path, writer_fn: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target_path.parent),
            prefix=f".{target_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            writer_fn(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


class KorringaCache:
    """Thread-safe host-RAM LRU + optional atomic SHA-256 disk / lazy HDF5 spill cache."""

    def __init__(
        self,
        max_ram_entries: int = 32,
        max_ram_bytes: int = 256 * 1024 * 1024,
        cache_dir: Optional[Union[str, Path]] = None,
        enable_hdf5_spill: bool = False,
    ) -> None:
        if not _is_strict_int(max_ram_entries) or int(max_ram_entries) < 0:
            raise ValueError(f"max_ram_entries must be >= 0, got {max_ram_entries!r}")
        if not _is_strict_int(max_ram_bytes) or int(max_ram_bytes) < 0:
            raise ValueError(f"max_ram_bytes must be >= 0, got {max_ram_bytes!r}")

        self.max_ram_entries = int(max_ram_entries)
        self.max_ram_bytes = int(max_ram_bytes)
        self.cache_dir: Optional[Path] = None if cache_dir is None else Path(cache_dir)
        self.enable_hdf5_spill = bool(enable_hdf5_spill)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._ram: "OrderedDict[str, Tuple[Any, int]]" = OrderedDict()
        self._ram_bytes = 0
        self._hits = 0
        self._misses = 0
        self._hdf5_spills = 0

    @staticmethod
    def compute_key(obj: Any) -> str:
        """Compute deterministic 64-char SHA-256 hex digest for arbitrary configs/clusters/arrays."""
        h = hashlib.sha256()
        _hash_any(h, obj)
        return h.hexdigest()

    @staticmethod
    def _disk_stem(key: str) -> str:
        if isinstance(key, str) and _HEX64_RE.match(key):
            return key.lower()
        return hashlib.sha256(str(key).encode("utf-8")).hexdigest()

    def _disk_paths(self, key: str) -> Tuple[Path, Path, Path]:
        assert self.cache_dir is not None
        stem = self._disk_stem(key)
        return (
            self.cache_dir / f"{stem}.npz",
            self.cache_dir / f"{stem}.json",
            self.cache_dir / f"{stem}.h5",
        )

    def _ram_put_locked(self, key: str, value: Any) -> None:
        if key in self._ram:
            _, old_bytes = self._ram.pop(key)
            self._ram_bytes -= old_bytes

        nbytes = _estimate_nbytes(value)
        if self.max_ram_entries == 0 or nbytes > self.max_ram_bytes:
            return

        while self._ram and (
            len(self._ram) >= self.max_ram_entries or (self._ram_bytes + nbytes) > self.max_ram_bytes
        ):
            _, (_, evicted_bytes) = self._ram.popitem(last=False)
            self._ram_bytes -= evicted_bytes

        self._ram[key] = (value, nbytes)
        self._ram_bytes += nbytes

    def _write_disk_npz(self, npz_path: Path, arrays: Dict[str, np.ndarray], tree: Any) -> None:
        meta_json = json.dumps({"schema": "korringa.cache/v1", "tree": tree}, separators=(",", ":"))
        payload = {"__korringa_cache_meta__": np.array(meta_json)}
        payload.update(arrays)
        _atomic_write_bytes(npz_path, lambda fh: np.savez(fh, **payload))  # type: ignore[arg-type]

    def _write_disk_json(self, json_path: Path, tree: Any) -> None:
        text = json.dumps({"schema": "korringa.cache/v1", "tree": tree}, separators=(",", ":")).encode(
            "utf-8"
        )
        _atomic_write_bytes(json_path, lambda fh: fh.write(text))

    def _read_disk_npz(self, npz_path: Path) -> Any:
        with np.load(str(npz_path), allow_pickle=False) as data:
            meta = json.loads(str(data["__korringa_cache_meta__"].item()))
            arrays = {k: np.asarray(data[k]) for k in data.files if k != "__korringa_cache_meta__"}
            return _unpack_payload(meta["tree"], arrays)

    def _read_disk_json(self, json_path: Path) -> Any:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        return _unpack_payload(meta["tree"], {})

    def spill_to_hdf5(self, key: str, payload: Any) -> Path:
        """Spill ``payload`` to HDF5 (lazy ``h5py`` import), falling back to atomic ``.npz`` if absent."""
        if self.cache_dir is None:
            raise ValueError("KorringaCache.spill_to_hdf5 requires cache_dir to be configured")

        arrays: Dict[str, np.ndarray] = {}
        tree = _pack_payload(payload, arrays)
        npz_path, _, h5_path = self._disk_paths(key)

        if not self.enable_hdf5_spill:
            self._write_disk_npz(npz_path, arrays, tree)
            return npz_path

        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError:
            self._write_disk_npz(npz_path, arrays, tree)
            return npz_path

        meta_json = json.dumps({"schema": "korringa.cache/v1", "tree": tree}, separators=(",", ":"))
        h5_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(h5_path.parent),
                prefix=f".{h5_path.stem}.",
                suffix=".h5.tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
            with h5py.File(str(tmp_path), "w") as h5f:
                h5f.attrs["__korringa_cache_meta__"] = meta_json
                for arr_name, arr in arrays.items():
                    h5f.create_dataset(arr_name, data=np.ascontiguousarray(arr))
                h5f.flush()
            os.replace(tmp_path, h5_path)
            with self._lock:
                self._hdf5_spills += 1
            return h5_path
        except BaseException:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def load_from_hdf5(self, key: str, default: Any = None) -> Any:
        """Load a spilled entry from HDF5 (lazy ``h5py`` import), falling back to ``.npz``."""
        if self.cache_dir is None:
            return default
        npz_path, json_path, h5_path = self._disk_paths(key)
        if h5_path.is_file():
            try:
                import h5py  # type: ignore[import-not-found]

                with h5py.File(str(h5_path), "r") as h5f:
                    meta_raw = h5f.attrs["__korringa_cache_meta__"]
                    if isinstance(meta_raw, bytes):
                        meta_raw = meta_raw.decode("utf-8")
                    meta = json.loads(str(meta_raw))
                    arrays = {str(k): np.asarray(h5f[k]) for k in h5f.keys()}
                return _unpack_payload(meta["tree"], arrays)
            except ImportError:
                pass
        if npz_path.is_file():
            return self._read_disk_npz(npz_path)
        if json_path.is_file():
            return self._read_disk_json(json_path)
        return default

    def put(self, key: str, value: Any) -> None:
        """Store ``value`` under ``key`` in RAM LRU and (when configured) atomically on disk."""
        k_str = str(key)
        with self._lock:
            self._ram_put_locked(k_str, value)

        if self.cache_dir is not None:
            arrays: Dict[str, np.ndarray] = {}
            tree = _pack_payload(value, arrays)
            npz_path, json_path, _ = self._disk_paths(k_str)
            if arrays or isinstance(value, (SingleSiteT, np.ndarray)):
                self._write_disk_npz(npz_path, arrays, tree)
                if json_path.is_file():
                    try:
                        json_path.unlink()
                    except OSError:
                        pass
            else:
                self._write_disk_json(json_path, tree)
                if npz_path.is_file():
                    try:
                        npz_path.unlink()
                    except OSError:
                        pass

    def get(self, key: str, default: Any = None) -> Any:
        """Fetch ``key`` from RAM LRU or disk cache, updating LRU order and hit/miss counters."""
        k_str = str(key)
        with self._lock:
            if k_str in self._ram:
                val, _ = self._ram[k_str]
                self._ram.move_to_end(k_str)
                self._hits += 1
                return val

        loaded: Any = default
        found = False
        if self.cache_dir is not None:
            npz_path, json_path, h5_path = self._disk_paths(k_str)
            if npz_path.is_file():
                loaded = self._read_disk_npz(npz_path)
                found = True
            elif json_path.is_file():
                loaded = self._read_disk_json(json_path)
                found = True
            elif h5_path.is_file():
                sentinel = object()
                res = self.load_from_hdf5(k_str, default=sentinel)
                if res is not sentinel:
                    loaded = res
                    found = True

        with self._lock:
            if found:
                self._ram_put_locked(k_str, loaded)
                self._hits += 1
                return loaded
            self._misses += 1
            return default

    def contains(self, key: str) -> bool:
        """Return True if ``key`` exists in RAM or on disk."""
        k_str = str(key)
        with self._lock:
            if k_str in self._ram:
                return True
        if self.cache_dir is not None:
            npz_path, json_path, h5_path = self._disk_paths(k_str)
            if npz_path.is_file() or json_path.is_file() or h5_path.is_file():
                return True
        return False

    def evict(self, key: str) -> bool:
        """Remove ``key`` from RAM and disk if present; return True if anything was removed."""
        k_str = str(key)
        removed = False
        with self._lock:
            if k_str in self._ram:
                _, old_bytes = self._ram.pop(k_str)
                self._ram_bytes -= old_bytes
                removed = True
        if self.cache_dir is not None:
            for path in self._disk_paths(k_str):
                if path.is_file():
                    path.unlink()
                    removed = True
        return removed

    def clear(self) -> None:
        """Clear all RAM entries and managed disk cache files in ``cache_dir``."""
        with self._lock:
            self._ram.clear()
            self._ram_bytes = 0
        if self.cache_dir is not None and self.cache_dir.is_dir():
            for ext in ("*.npz", "*.json", "*.h5"):
                for p in self.cache_dir.glob(ext):
                    if p.is_file():
                        p.unlink()

    def stats(self) -> Dict[str, int]:
        """Return cache telemetry counters and occupancy statistics."""
        disk_entries = 0
        if self.cache_dir is not None and self.cache_dir.is_dir():
            stems = set()
            for ext in ("*.npz", "*.json", "*.h5"):
                for p in self.cache_dir.glob(ext):
                    if p.is_file():
                        stems.add(p.stem)
            disk_entries = len(stems)
        with self._lock:
            return {
                "hits": int(self._hits),
                "misses": int(self._misses),
                "ram_entries": int(len(self._ram)),
                "ram_bytes": int(self._ram_bytes),
                "disk_entries": int(disk_entries),
                "hdf5_spills": int(self._hdf5_spills),
            }


__all__ = [
    "BasisMeta",
    "SingleSiteT",
    "KorringaCache",
]
