"""Empirical electron inelastic mean free path (IMFP) models (Tanuma-Powell-Penn TPP-2M)."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# Curated Tanuma-Powell-Penn (1994) material parameters:
# (rho_g_cm3, n_valence, molar_mass_g_mol, band_gap_ev)
TPP2M_MATERIALS: dict[str, tuple[float, float, float, float]] = {
    "Cu": (8.96, 11.0, 63.546, 0.0),
    "Ag": (10.50, 11.0, 107.8682, 0.0),
    "Au": (19.32, 11.0, 196.96657, 0.0),
    "Al": (2.70, 3.0, 26.98154, 0.0),
    "Si": (2.33, 4.0, 28.0855, 1.12),
    "Ni": (8.90, 10.0, 58.6934, 0.0),
    "Fe": (7.87, 8.0, 55.845, 0.0),
    "W": (19.25, 6.0, 183.84, 0.0),
    "Pt": (21.45, 10.0, 195.084, 0.0),
    "Pd": (12.02, 10.0, 106.42, 0.0),
    "Cr": (7.19, 6.0, 51.9961, 0.0),
    "Co": (8.90, 9.0, 58.93319, 0.0),
    "C": (2.26, 4.0, 12.011, 0.0),
    "MgO": (3.58, 8.0, 40.304, 7.8),
    "TiO2": (4.23, 16.0, 79.866, 3.2),
    "SiO2": (2.20, 16.0, 60.084, 9.0),
}

_ELEMENT_SET_TO_MAT: dict[frozenset[str], str] = {
    frozenset({"Mg", "O"}): "MgO",
    frozenset({"Ti", "O"}): "TiO2",
    frozenset({"Si", "O"}): "SiO2",
}


def tpp2m_imfp_angstrom(
    energies_ev: float | Sequence[float] | np.ndarray,
    *,
    rho_g_cm3: float,
    n_valence: float,
    molar_mass: float,
    band_gap_ev: float = 0.0,
) -> np.ndarray:
    """Evaluate Tanuma-Powell-Penn (TPP-2M, 1994) IMFP in Angstroms vs kinetic energy (eV)."""
    e = np.atleast_1d(np.asarray(energies_ev, dtype=np.float64))
    if e.size == 0 or not np.all(np.isfinite(e)) or np.any(e <= 0.0):
        raise ValueError("TPP-2M energies_ev must contain finite strictly positive values in eV.")
    rho = float(rho_g_cm3)
    nv = float(n_valence)
    mol_wt = float(molar_mass)
    eg = float(band_gap_ev)
    ep = 28.816 * math.sqrt(nv * rho / mol_wt)
    if rho <= 0.0:
        raise ValueError(f"TPP-2M density rho_g_cm3 must be positive, got {rho}")
    beta = -0.10 + 0.944 / math.sqrt(ep * ep + eg * eg) + 0.069 * (rho ** 0.1)
    gamma = 0.191 / math.sqrt(rho)
    u = (ep * ep) / 829.4
    c = 1.97 - 0.91 * u
    d = 53.4 - 20.8 * u
    denom = (ep * ep) * (beta * np.log(np.maximum(gamma * e, 1.05)) - c / e + d / (e * e))
    return e / np.maximum(denom, 1e-12)


def infer_tpp2m_material(symbols: Sequence[str]) -> str | None:
    uniq = {s.strip() for s in symbols if s.strip() and s.strip().lower() != "x"}
    if not uniq:
        return None
    if len(uniq) == 1:
        sym = next(iter(uniq))
        return sym if sym in TPP2M_MATERIALS else None
    return _ELEMENT_SET_TO_MAT.get(frozenset(uniq))


def resolve_imfp_angstrom(
    imfp: str | float | Sequence[float] | Callable[[np.ndarray], np.ndarray] | None,
    energies_ev: np.ndarray,
    symbols: Sequence[str],
    imfp_params: Mapping[str, Any] | None = None,
) -> np.ndarray | None:
    """Resolve `Calculator(imfp=...)` specification into per-energy IMFP array (Angstroms) or None."""
    if imfp is None:
        return None
    if isinstance(imfp, str):
        key = imfp.strip().lower().replace("-", "_")
        if key in ("none", "native", "xc", ""):
            return None
        if key == "tpp2m":
            if imfp_params:
                if "material" in imfp_params:
                    mat_key = str(imfp_params["material"])
                    if mat_key not in TPP2M_MATERIALS:
                        raise ValueError(f"Unknown TPP-2M material: {mat_key!r}")
                    rho, nv, mw, eg = TPP2M_MATERIALS[mat_key]
                else:
                    rho = float(imfp_params["rho_g_cm3"])
                    nv = float(imfp_params["n_valence"])
                    mw = float(imfp_params["molar_mass"])
                    eg = float(imfp_params.get("band_gap_ev", 0.0))
            else:
                mat_key = infer_tpp2m_material(symbols)
                if mat_key is None:
                    raise ValueError(
                        f"Cannot auto-infer TPP-2M parameters for composition {sorted(set(symbols))}; "
                        "pass imfp_params={'rho_g_cm3': ..., 'n_valence': ..., 'molar_mass': ...}."
                    )
                rho, nv, mw, eg = TPP2M_MATERIALS[mat_key]
            return tpp2m_imfp_angstrom(
                energies_ev, rho_g_cm3=rho, n_valence=nv, molar_mass=mw, band_gap_ev=eg
            )
        raise ValueError(f"Unknown IMFP specification: {imfp!r}")

    if callable(imfp):
        vals = np.asarray(imfp(energies_ev), dtype=np.float64)
        if vals.ndim == 0:
            vals = np.full(energies_ev.shape, float(vals), dtype=np.float64)
    elif np.ndim(imfp) == 0:
        vals = np.full(energies_ev.shape, float(imfp), dtype=np.float64)
    else:
        vals = np.asarray(imfp, dtype=np.float64)

    if vals.shape != energies_ev.shape:
        raise ValueError(f"IMFP shape {vals.shape} must match energies shape {energies_ev.shape}")
    if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
        raise ValueError("Custom IMFP values must be finite and strictly positive (in Angstroms).")
    return vals
