"""Self-consistent isolated-atom Dirac-Slater / Hartree-Fock-Slater solver (Z = 1..103)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import numpy as np

from ._lib import get_lib
from .constants import RY_TO_EV


@dataclass
class OrbitalResult:
    """Normalized bound relativistic or non-relativistic radial atomic orbital."""

    n: int
    l: int
    kappa: int
    occupation: float
    eigenvalue_ry: float
    p: np.ndarray
    q: np.ndarray

    @property
    def eigenvalue_ev(self) -> float:
        return self.eigenvalue_ry * RY_TO_EV


@dataclass
class AtomResult:
    """Self-consistent isolated-atom potential, charge density, and bound orbitals."""

    z: int
    symbol: str
    relativistic: bool
    converged: bool
    iterations: int
    max_dv_residual: float
    total_electrons: float
    r: np.ndarray
    rho_rad: np.ndarray
    v_coul_ry: np.ndarray
    v_total_ry: np.ndarray
    orbitals: list[OrbitalResult]


def atomic_z_from_symbol(symbol: str) -> int:
    z = int(get_lib().taris_atomic_z_from_symbol(symbol.encode("ascii")))
    if z < 0:
        raise ValueError(f"Unknown chemical symbol: {symbol!r}")
    return z


def atomic_symbol_from_z(z: int) -> str:
    sym = get_lib().taris_atomic_symbol_from_z(int(z)).decode("ascii")
    if not sym:
        raise ValueError(f"Invalid atomic number Z={z}")
    return sym


def solve_atom(
    element: int | str,
    *,
    core_hole: str | None = None,
    core_hole_fraction: float = 1.0,
    charge_relaxation: bool = True,
    ionicity: float = 0.0,
    relativistic: bool = True,
    alpha_xalpha: float = 2.0 / 3.0,
    cache: object | None = None,
) -> AtomResult:
    """Solve the self-consistent radial Dirac-Slater (or NR) atom in FP64."""
    lib = get_lib()
    z = atomic_z_from_symbol(element) if isinstance(element, str) else int(element)
    sym = atomic_symbol_from_z(z)
    frac = float(core_hole_fraction)

    if cache is not None and hasattr(cache, "get_atom"):
        ckey = (
            z,
            core_hole,
            round(frac, 6),
            bool(charge_relaxation),
            round(float(ionicity), 6),
            bool(relativistic),
            round(float(alpha_xalpha), 8),
        )
        cached = cache.get_atom(ckey)
        if cached is not None:
            return cached

    hole_bytes = core_hole.encode("ascii") if core_hole else None
    err = ctypes.c_int(0)
    handle = lib.taris_solve_atom_ex(
        z,
        hole_bytes,
        frac,
        1 if charge_relaxation else 0,
        float(ionicity),
        1 if relativistic else 0,
        float(alpha_xalpha),
        ctypes.byref(err),
    )
    if not handle or err.value != 0:
        raise RuntimeError(f"taris_solve_atom_ex failed for Z={z} ({sym}) with error code {err.value}")

    try:
        nr = int(lib.taris_atom_nr(handle))
        r = np.ctypeslib.as_array(lib.taris_atom_r_ptr(handle), shape=(nr,)).copy()
        rho_rad = np.ctypeslib.as_array(lib.taris_atom_rho_rad_ptr(handle), shape=(nr,)).copy()
        v_coul_ry = np.ctypeslib.as_array(lib.taris_atom_v_coul_ry_ptr(handle), shape=(nr,)).copy()
        v_total_ry = np.ctypeslib.as_array(lib.taris_atom_v_total_ry_ptr(handle), shape=(nr,)).copy()

        norb = int(lib.taris_atom_n_orbitals(handle))
        orbitals: list[OrbitalResult] = []
        n_c = ctypes.c_int()
        l_c = ctypes.c_int()
        k_c = ctypes.c_int()
        occ_c = ctypes.c_double()
        eig_c = ctypes.c_double()

        for io in range(norb):
            rc = lib.taris_atom_orbital_meta(
                handle,
                io,
                ctypes.byref(n_c),
                ctypes.byref(l_c),
                ctypes.byref(k_c),
                ctypes.byref(occ_c),
                ctypes.byref(eig_c),
            )
            if rc != 0:
                raise RuntimeError(f"taris_atom_orbital_meta failed at index {io}")
            p = np.ctypeslib.as_array(lib.taris_atom_orbital_p_ptr(handle, io), shape=(nr,)).copy()
            q = np.ctypeslib.as_array(lib.taris_atom_orbital_q_ptr(handle, io), shape=(nr,)).copy()
            orbitals.append(
                OrbitalResult(
                    n=n_c.value,
                    l=l_c.value,
                    kappa=k_c.value,
                    occupation=occ_c.value,
                    eigenvalue_ry=eig_c.value,
                    p=p,
                    q=q,
                )
            )

        res = AtomResult(
            z=z,
            symbol=sym,
            relativistic=bool(relativistic),
            converged=bool(lib.taris_atom_converged(handle)),
            iterations=int(lib.taris_atom_iterations(handle)),
            max_dv_residual=float(lib.taris_atom_residual(handle)),
            total_electrons=float(lib.taris_atom_total_electrons(handle)),
            r=r,
            rho_rad=rho_rad,
            v_coul_ry=v_coul_ry,
            v_total_ry=v_total_ry,
            orbitals=orbitals,
        )
        if cache is not None and hasattr(cache, "put_atom"):
            cache.put_atom(ckey, res)
        return res
    finally:
        lib.taris_free_atom(handle)
