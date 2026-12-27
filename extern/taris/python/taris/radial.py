"""Electric dipole (E1) and quadrupole (E2) radial transition integrals."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from ._lib import get_lib
from .continuum import TMatrixResult
from .muffintin import MuffinTinResult


class SpectroscopyType(IntEnum):
    PED = 0
    XAS = 1
    LEED = 2
    AED = 3
    EIG = 4


def parse_spectroscopy(spec: str | int | SpectroscopyType) -> SpectroscopyType:
    if isinstance(spec, SpectroscopyType):
        return spec
    if isinstance(spec, int):
        return SpectroscopyType(spec)
    key = spec.strip().upper()
    mapping = {
        "PED": SpectroscopyType.PED,
        "XPD": SpectroscopyType.PED,
        "XAS": SpectroscopyType.XAS,
        "LEED": SpectroscopyType.LEED,
        "LED": SpectroscopyType.LEED,
        "AED": SpectroscopyType.AED,
        "EIG": SpectroscopyType.EIG,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown spectroscopy mode: {spec!r}")


@dataclass
class RadialIntegralsResult:
    """Canonical complex radial E1/E2 matrix elements over an energy grid."""

    spectroscopy: SpectroscopyType
    level_label: str
    proto_idx: int
    n0: int
    l0: int
    n_energies: int
    e1: np.ndarray  # complex128 (n_energies, 2): [l0-1, l0+1]
    e2: np.ndarray  # complex128 (n_energies, 3): [l0-2, l0, l0+2]
    e1_so: np.ndarray  # complex128 (n_energies, 2): SO companion branch
    e2_so: np.ndarray  # complex128 (n_energies, 3): SO companion branch
    s02: float = 1.0


def compute_radial_integrals(
    mt: MuffinTinResult,
    tm: TMatrixResult,
    level: str = "1s",
    spectroscopy: str | int | SpectroscopyType = "PED",
    absorber_proto_idx: int = 0,
    *,
    s02: float = 1.0,
) -> RadialIntegralsResult:
    """Compute canonical complex E1 and E2 radial integrals in Bohr / Bohr^2."""
    if not mt._handle or not tm._handle:
        raise RuntimeError("MuffinTinResult or TMatrixResult C handle has been freed.")
    lib = get_lib()
    spec_enum = parse_spectroscopy(spectroscopy)
    err = ctypes.c_int(0)
    handle = lib.taris_compute_radial_integrals(
        ctypes.c_void_p(mt._handle),
        ctypes.c_void_p(tm._handle),
        int(absorber_proto_idx),
        level.encode("ascii"),
        int(spec_enum),
        ctypes.byref(err),
    )
    if err.value != 0 or not handle:
        raise RuntimeError(f"taris_compute_radial_integrals failed with code {err.value}")

    try:
        n_e = int(lib.taris_rad_n_energies(ctypes.c_void_p(handle)))
        n0 = int(lib.taris_rad_n0(ctypes.c_void_p(handle)))
        l0 = int(lib.taris_rad_l0(ctypes.c_void_p(handle)))

        e1 = np.zeros((n_e, 2), dtype=np.complex128)
        e2 = np.zeros((n_e, 3), dtype=np.complex128)
        e1_so = np.zeros((n_e, 2), dtype=np.complex128)
        e2_so = np.zeros((n_e, 3), dtype=np.complex128)

        d_re, d_im = np.empty(2, dtype=np.float64), np.empty(2, dtype=np.float64)
        q_re, q_im = np.empty(3, dtype=np.float64), np.empty(3, dtype=np.float64)

        for ie in range(n_e):
            rc = lib.taris_rad_get_energy(
                ctypes.c_void_p(handle),
                ie,
                0,
                d_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                d_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                q_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                q_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc != 0:
                raise RuntimeError(f"taris_rad_get_energy(ie={ie}, so=0) failed with code {rc}")
            e1[ie] = d_re + 1j * d_im
            e2[ie] = q_re + 1j * q_im

            rc = lib.taris_rad_get_energy(
                ctypes.c_void_p(handle),
                ie,
                1,
                d_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                d_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                q_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                q_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc != 0:
                raise RuntimeError(f"taris_rad_get_energy(ie={ie}, so=1) failed with code {rc}")
            e1_so[ie] = d_re + 1j * d_im
            e2_so[ie] = q_re + 1j * q_im
    finally:
        lib.taris_free_radial_integrals(ctypes.c_void_p(handle))

    s02_val = float(s02)
    if not (0.0 < s02_val <= 2.0):
        raise ValueError(f"s02 must be in (0, 2.0], got {s02}")
    if s02_val != 1.0:
        scale = float(np.sqrt(s02_val))
        e1 = e1 * scale
        e2 = e2 * scale
        e1_so = e1_so * scale
        e2_so = e2_so * scale

    return RadialIntegralsResult(
        spectroscopy=spec_enum,
        level_label=level,
        proto_idx=int(absorber_proto_idx),
        n0=n0,
        l0=l0,
        n_energies=n_e,
        e1=e1,
        e2=e2,
        e1_so=e1_so,
        e2_so=e2_so,
        s02=s02_val,
    )
