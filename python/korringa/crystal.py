"""Crystal structures, parametric surface builders, XYZ/POSCAR/CIF I/O, and symmetry domains for korringa.

Pure Python >=3.11 stdlib + NumPy implementation with zero scratch files and zero
required third-party dependencies (optional `ase` converters import lazily only if called).

References:
  - C. S. Fadley, Synchrotron Radiation Research: Advances in Surface Science, Vol. 1 (1992) [escape-cone clusters]
  - S. R. Hall, F. H. Allen, and I. D. Brown, Acta Cryst. A47, 655 (1991) [CIF specification]
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path, PurePath
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np


# Dirty-state bitflags matching include/korringa/korringa.h (korringa_dirty_flag_t)
DIRTY_NONE: int = 0
DIRTY_POSITIONS: int = 1 << 0
DIRTY_TMATRIX: int = 1 << 1
DIRTY_PROPAGATOR: int = 1 << 2
DIRTY_ALL: int = 0xFF


def _json_safe_crystal(obj: Any) -> Any:
    """Recursively convert NumPy/Path/tuple objects to pure JSON-serializable types."""
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            return {"real": obj.real.tolist(), "imag": obj.imag.tolist()}
        return obj.tolist()
    if isinstance(obj, np.bool_):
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
        return {str(k): _json_safe_crystal(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe_crystal(v) for v in obj]
    return obj


# Complete Z=1..92 element metadata:
# Z -> (symbol, mass_amu, debye_temp_K, density_g_cm3, n_valence)
# Note: Light covalent/compound non-metals (N, O, S) use 500 K solid-state defaults
# (suitable for h-BN, oxides, and TMDs) instead of 100 K molecular-gas fallbacks, which
# over-damp room-temperature slabs by 6x-16x in <u^2>. For physisorbed layers (e.g.,
# h-BN/Rh(111) wire, ~248 K) or molecular solids, pass explicit `debye_temp_K` values.
_ELEMENT_TABLE: Dict[int, Tuple[str, float, float, float, float]] = {
    0: ("X", 0.0, 100.0, 0.0, 0.0),  # Voronoi empty sphere
    1: ("H", 1.008, 120.0, 0.089, 1.0),
    2: ("He", 4.0026, 50.0, 0.145, 2.0),
    3: ("Li", 6.94, 344.0, 0.534, 1.0),
    4: ("Be", 9.0122, 1440.0, 1.85, 2.0),
    5: ("B", 10.81, 1480.0, 2.34, 3.0),
    6: ("C", 12.011, 2230.0, 2.267, 4.0),
    7: ("N", 14.007, 500.0, 1.026, 5.0),
    8: ("O", 15.999, 500.0, 1.429, 6.0),
    9: ("F", 18.998, 100.0, 1.505, 7.0),
    10: ("Ne", 20.180, 75.0, 1.44, 8.0),
    11: ("Na", 22.990, 158.0, 0.968, 1.0),
    12: ("Mg", 24.305, 400.0, 1.738, 2.0),
    13: ("Al", 26.982, 428.0, 2.70, 3.0),
    14: ("Si", 28.085, 645.0, 2.33, 4.0),
    15: ("P", 30.974, 300.0, 1.823, 5.0),
    16: ("S", 32.06, 500.0, 2.07, 6.0),
    17: ("Cl", 35.45, 115.0, 1.56, 7.0),
    18: ("Ar", 39.948, 92.0, 1.40, 8.0),
    19: ("K", 39.098, 91.0, 0.862, 1.0),
    20: ("Ca", 40.078, 230.0, 1.55, 2.0),
    21: ("Sc", 44.956, 360.0, 2.985, 3.0),
    22: ("Ti", 47.867, 420.0, 4.506, 4.0),
    23: ("V", 50.942, 380.0, 6.11, 5.0),
    24: ("Cr", 51.996, 630.0, 7.19, 6.0),
    25: ("Mn", 54.938, 410.0, 7.21, 7.0),
    26: ("Fe", 55.845, 470.0, 7.874, 8.0),
    27: ("Co", 58.933, 445.0, 8.90, 9.0),
    28: ("Ni", 58.693, 450.0, 8.908, 10.0),
    29: ("Cu", 63.546, 343.0, 8.96, 11.0),
    30: ("Zn", 65.38, 327.0, 7.14, 12.0),
    31: ("Ga", 69.723, 320.0, 5.91, 3.0),
    32: ("Ge", 72.630, 374.0, 5.323, 4.0),
    33: ("As", 74.922, 282.0, 5.727, 5.0),
    34: ("Se", 78.971, 90.0, 4.81, 6.0),
    35: ("Br", 79.904, 100.0, 3.102, 7.0),
    36: ("Kr", 83.798, 72.0, 2.413, 8.0),
    37: ("Rb", 85.468, 56.0, 1.532, 1.0),
    38: ("Sr", 87.62, 147.0, 2.64, 2.0),
    39: ("Y", 88.906, 280.0, 4.472, 3.0),
    40: ("Zr", 91.224, 291.0, 6.52, 4.0),
    41: ("Nb", 92.906, 275.0, 8.57, 5.0),
    42: ("Mo", 95.95, 450.0, 10.28, 6.0),
    43: ("Tc", 98.0, 400.0, 11.5, 7.0),
    44: ("Ru", 101.07, 600.0, 12.45, 8.0),
    45: ("Rh", 102.91, 480.0, 12.41, 9.0),
    46: ("Pd", 106.42, 274.0, 12.023, 10.0),
    47: ("Ag", 107.87, 225.0, 10.49, 11.0),
    48: ("Cd", 112.41, 209.0, 8.65, 12.0),
    49: ("In", 114.82, 108.0, 7.31, 3.0),
    50: ("Sn", 118.71, 200.0, 7.265, 4.0),
    51: ("Sb", 121.76, 211.0, 6.697, 5.0),
    52: ("Te", 127.60, 153.0, 6.24, 6.0),
    53: ("I", 126.90, 106.0, 4.933, 7.0),
    54: ("Xe", 131.29, 64.0, 3.057, 8.0),
    55: ("Cs", 132.91, 38.0, 1.93, 1.0),
    56: ("Ba", 137.33, 110.0, 3.51, 2.0),
    57: ("La", 138.91, 142.0, 6.162, 3.0),
    58: ("Ce", 140.12, 179.0, 6.77, 4.0),
    59: ("Pr", 140.91, 152.0, 6.77, 4.0),
    60: ("Nd", 144.24, 163.0, 7.01, 4.0),
    61: ("Pm", 145.0, 160.0, 7.26, 4.0),
    62: ("Sm", 150.36, 169.0, 7.52, 4.0),
    63: ("Eu", 151.96, 118.0, 5.244, 3.0),
    64: ("Gd", 157.25, 200.0, 7.90, 4.0),
    65: ("Tb", 158.93, 177.0, 8.23, 4.0),
    66: ("Dy", 162.50, 210.0, 8.54, 4.0),
    67: ("Ho", 164.93, 190.0, 8.79, 4.0),
    68: ("Er", 167.26, 188.0, 9.066, 4.0),
    69: ("Tm", 168.93, 200.0, 9.32, 4.0),
    70: ("Yb", 173.05, 120.0, 6.90, 3.0),
    71: ("Lu", 174.97, 210.0, 9.841, 3.0),
    72: ("Hf", 178.49, 252.0, 13.31, 4.0),
    73: ("Ta", 180.95, 240.0, 16.69, 5.0),
    74: ("W", 183.84, 400.0, 19.25, 6.0),
    75: ("Re", 186.21, 430.0, 21.02, 7.0),
    76: ("Os", 190.23, 500.0, 22.59, 8.0),
    77: ("Ir", 192.22, 420.0, 22.56, 9.0),
    78: ("Pt", 195.08, 240.0, 21.45, 10.0),
    79: ("Au", 196.97, 165.0, 19.30, 11.0),
    80: ("Hg", 200.59, 72.0, 13.534, 12.0),
    81: ("Tl", 204.38, 78.5, 11.85, 3.0),
    82: ("Pb", 207.2, 105.0, 11.34, 4.0),
    83: ("Bi", 208.98, 119.0, 9.78, 5.0),
    84: ("Po", 209.0, 100.0, 9.196, 6.0),
    85: ("At", 210.0, 100.0, 7.0, 7.0),
    86: ("Rn", 222.0, 60.0, 4.4, 8.0),
    87: ("Fr", 223.0, 40.0, 1.87, 1.0),
    88: ("Ra", 226.0, 100.0, 5.5, 2.0),
    89: ("Ac", 227.0, 124.0, 10.0, 3.0),
    90: ("Th", 232.04, 163.0, 11.72, 4.0),
    91: ("Pa", 231.04, 180.0, 15.37, 5.0),
    92: ("U", 238.03, 207.0, 19.1, 6.0),
}

_SYMBOL_TO_Z: Dict[str, int] = {vals[0]: z for z, vals in _ELEMENT_TABLE.items()}

_DEFAULT_LATTICE_A: Dict[Tuple[str, str], float] = {
    ("fcc", "Cu"): 3.615,
    ("fcc", "Ag"): 4.085,
    ("fcc", "Au"): 4.078,
    ("fcc", "Ni"): 3.524,
    ("fcc", "Al"): 4.050,
    ("fcc", "Pt"): 3.924,
    ("fcc", "Pd"): 3.891,
    ("fcc", "Ir"): 3.839,
    ("fcc", "Rh"): 3.803,
    ("bcc", "W"): 3.165,
    ("bcc", "Fe"): 2.866,
    ("bcc", "Mo"): 3.147,
    ("bcc", "Cr"): 2.910,
    ("bcc", "Ta"): 3.301,
    ("diamond", "Si"): 5.431,
    ("diamond", "Ge"): 5.658,
    ("diamond", "C"): 3.567,
    ("rocksalt", "MgO"): 4.212,
    ("rocksalt", "NaCl"): 5.640,
    ("rocksalt", "NiO"): 4.177,
}


def element_info(symbol_or_z: Union[str, int]) -> Tuple[int, str, float, float, float, float]:
    """Return (z_atomic, symbol, mass_amu, debye_temp_K, density_g_cm3, n_valence)."""
    if isinstance(symbol_or_z, (int, np.integer)):
        z = int(symbol_or_z)
        if z not in _ELEMENT_TABLE:
            raise ValueError(f"Unsupported atomic number Z={z}; valid range 0..92")
        sym, mass, debye, dens, val = _ELEMENT_TABLE[z]
        return z, sym, mass, debye, dens, val
    raw = str(symbol_or_z).strip()
    # Strip CIF oxidation/label suffixes like "O2-", "Cu1", "Mg2+"
    m = re.match(r"^([A-Za-z]{1,2})", raw)
    if not m:
        raise ValueError(f"Unknown chemical symbol: {symbol_or_z!r}")
    sym_clean = m.group(1).capitalize()
    if sym_clean not in _SYMBOL_TO_Z:
        raise ValueError(f"Unknown chemical symbol: {symbol_or_z!r}")
    z = _SYMBOL_TO_Z[sym_clean]
    sym, mass, debye, dens, val = _ELEMENT_TABLE[z]
    return z, sym, mass, debye, dens, val


def parse_core_level(core_level: str) -> Tuple[int, int]:
    """Parse core-level label (e.g. '1s', '2p', '3d', '4f') -> (n_core, l_core)."""
    m = re.match(r"^\s*(\d+)\s*([spdfgSPDFG])", str(core_level))
    if not m:
        raise ValueError(f"Cannot parse core_level {core_level!r}")
    n = int(m.group(1))
    l = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}[m.group(2).lower()]
    if n <= l:
        raise ValueError(f"Invalid core level {core_level!r}: n={n} <= l={l}")
    return n, l


@dataclass
class Species:
    """Chemical species specification matching korringa::SpeciesSpec."""

    symbol: str
    z_atomic: int = 0
    mass_amu: float = -1.0
    debye_temp_K: float = -1.0
    u2_3d_A2: float = -1.0
    r_mt_A: float = -1.0
    density_g_cm3: float = -1.0
    n_valence: float = -1.0
    bandgap_eV: float = 0.0
    l_max: int = -1

    def __post_init__(self) -> None:
        z, sym, mass, debye, dens, val = element_info(self.z_atomic if self.z_atomic > 0 else self.symbol)
        self.z_atomic = z
        self.symbol = sym
        if self.mass_amu <= 0.0:
            self.mass_amu = mass
        if self.debye_temp_K < 0.0:
            self.debye_temp_K = debye
        if self.density_g_cm3 <= 0.0:
            self.density_g_cm3 = dens
        if self.n_valence <= 0.0:
            self.n_valence = val

    def to_c_dict(self) -> Dict[str, Any]:
        return {
            "z_atomic": int(self.z_atomic),
            "symbol": str(self.symbol),
            "mass_amu": float(self.mass_amu),
            "debye_temp_K": float(self.debye_temp_K),
            "u2_3d_A2": float(self.u2_3d_A2),
            "r_mt_A": float(self.r_mt_A),
            "density_g_cm3": float(self.density_g_cm3),
            "n_valence": float(self.n_valence),
            "bandgap_eV": float(self.bandgap_eV),
            "l_max": int(self.l_max),
        }


@dataclass
class Emitter:
    """Initial-state emitter specification matching korringa::InitialStateSpec."""

    atom_index: int = 0
    n_core: int = 3
    l_core: int = 1
    j_core: float = 0.0
    screening: str = "neutral"
    emitter_indices: Optional[List[int]] = None
    emitter_weights: Optional[List[float]] = None

    @classmethod
    def from_core_level(
        cls,
        core_level: str,
        atom_index: int = 0,
        j_core: float = 0.0,
        screening: str = "neutral",
        emitter_indices: Optional[Sequence[int]] = None,
        emitter_weights: Optional[Sequence[float]] = None,
    ) -> "Emitter":
        n_c, l_c = parse_core_level(core_level)
        return cls(
            atom_index=int(atom_index),
            n_core=n_c,
            l_core=l_c,
            j_core=float(j_core),
            screening=str(screening),
            emitter_indices=None if emitter_indices is None else [int(i) for i in emitter_indices],
            emitter_weights=None if emitter_weights is None else [float(w) for w in emitter_weights],
        )

    @property
    def core_level(self) -> str:
        shells = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}
        return f"{self.n_core}{shells.get(self.l_core, str(self.l_core))}"

    @property
    def q_rhs(self) -> int:
        return 3 if self.l_core == 0 else (4 * self.l_core + 2)

    def to_c_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "atom_index": int(self.atom_index),
            "n_core": int(self.n_core),
            "l_core": int(self.l_core),
            "j_core": float(self.j_core),
            "screening": str(self.screening),
        }
        if self.emitter_indices is not None:
            d["emitter_indices"] = np.asarray(self.emitter_indices, dtype=np.int32)
        if self.emitter_weights is not None:
            d["emitter_weights"] = np.asarray(self.emitter_weights, dtype=np.float64)
        return d


@dataclass
class EmitterGroup:
    """Equivalence group of candidate emitter atoms sharing an atomic layer z coordinate."""

    layer_index: int
    z_A: float
    representative_index: int
    atom_indices: np.ndarray
    weight: float
    symbol: str


def _rotation_align_z(normal: Sequence[float], inplane_deg: float = 0.0) -> np.ndarray:
    """Return 3x3 orthonormal rotation R such that R @ normal_hat == [0, 0, 1]."""
    n = np.asarray(normal, dtype=np.float64)
    norm_n = float(np.linalg.norm(n))
    if norm_n < 1e-12:
        raise ValueError("Surface normal (h, k, l) cannot be zero")
    n = n / norm_n
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if np.allclose(n, z_axis, atol=1e-12):
        rot = np.eye(3, dtype=np.float64)
    elif np.allclose(n, -z_axis, atol=1e-12):
        rot = np.diag([1.0, -1.0, -1.0])
    else:
        v = np.cross(n, z_axis)
        s = float(np.linalg.norm(v))
        c = float(np.dot(n, z_axis))
        vx = np.array(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
            dtype=np.float64,
        )
        rot = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
    if abs(inplane_deg) > 1e-12:
        rad = math.radians(inplane_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rot = rz @ rot
    return rot


def _group_indices_by_z(
    positions: np.ndarray,
    indices: np.ndarray,
    symbols: List[str],
    z_tol: float = 0.05,
    reference_xy: Tuple[float, float] = (0.0, 0.0),
) -> List[EmitterGroup]:
    """Group candidate atom indices by z-plane from topmost surface downward."""
    if indices.size == 0:
        return []
    z_vals = positions[indices, 2]
    order = np.argsort(-z_vals)
    sorted_idx = indices[order]
    sorted_z = z_vals[order]

    layers: List[List[int]] = []
    layer_z_means: List[float] = []
    for idx_atom, zv in zip(sorted_idx, sorted_z):
        if not layers or abs(float(zv) - layer_z_means[-1]) > z_tol:
            layers.append([int(idx_atom)])
            layer_z_means.append(float(zv))
        else:
            layers[-1].append(int(idx_atom))
            layer_z_means[-1] = float(np.mean(positions[layers[-1], 2]))

    groups: List[EmitterGroup] = []
    rx, ry = float(reference_xy[0]), float(reference_xy[1])
    for li, grp_idx in enumerate(layers):
        arr = np.asarray(grp_idx, dtype=np.int32)
        xy_dist = np.hypot(positions[arr, 0] - rx, positions[arr, 1] - ry)
        rep = int(arr[int(np.argmin(xy_dist))])
        groups.append(
            EmitterGroup(
                layer_index=li,
                z_A=float(np.mean(positions[arr, 2])),
                representative_index=rep,
                atom_indices=arr,
                weight=float(len(grp_idx)),
                symbol=symbols[rep],
            )
        )
    return groups


def _carve_mask(
    positions: np.ndarray,
    emitter_pos: np.ndarray,
    z_surf: float,
    shape: str,
    radius: float,
    depth: Optional[float],
    paraboloid_curvature: float,
    z_tol: float,
) -> np.ndarray:
    """Compute boolean keep mask for hemisphere or paraboloid escape-cone carving."""
    rel = positions - emitter_pos[None, :]
    r_norm = np.linalg.norm(rel, axis=1)
    z_rel = positions[:, 2]
    shape_l = shape.lower().strip()

    if shape_l == "hemisphere":
        keep = (r_norm <= radius + 1e-6) & (z_rel <= z_surf + z_tol)
        if depth is not None:
            keep &= (z_surf - z_rel) <= float(depth) + z_tol
        return keep
    if shape_l == "paraboloid":
        depth_eff = float(radius if depth is None else depth)
        rho2 = rel[:, 0] ** 2 + rel[:, 1] ** 2
        dz_surf = np.maximum(z_surf - z_rel, 0.0)
        allowed_rho2 = (float(radius) ** 2) * (
            1.0 - float(paraboloid_curvature) * dz_surf / max(depth_eff, 1e-9)
        )
        return (z_rel <= z_surf + z_tol) & (dz_surf <= depth_eff + z_tol) & (rho2 <= allowed_rho2 + 1e-6)
    raise ValueError(f"Unknown carving shape {shape!r}; expected 'hemisphere' or 'paraboloid'")


def _canonical_atom_order(positions: np.ndarray, emitter_idx: int) -> np.ndarray:
    em_pos = positions[emitter_idx]
    dist = np.linalg.norm(positions - em_pos[None, :], axis=1)
    order = sorted(
        range(positions.shape[0]),
        key=lambda i: (
            0 if i == emitter_idx else 1,
            -round(float(positions[i, 2]), 4),
            round(float(dist[i]), 5),
            round(float(positions[i, 0]), 5),
            round(float(positions[i, 1]), 5),
        ),
    )
    return np.asarray(order, dtype=np.int32)


class Cluster:
    """Self-contained finite cluster ready for Korringa forward/reciprocity/FMM solvers."""

    def __init__(
        self,
        positions: np.ndarray,
        symbols: Sequence[Union[str, int]],
        emitter_index: int = 0,
        l_max: int = 10,
        z_surf: Optional[float] = None,
        V0_eV: float = 10.0,
        temperature_K: float = 300.0,
        species: Optional[Sequence[Species]] = None,
        species_ids: Optional[Union[Sequence[int], np.ndarray]] = None,
        emitter: Optional[Emitter] = None,
        core_level: str = "3p",
        atom_l_max: Optional[Union[Sequence[int], np.ndarray]] = None,
        atom_u2_3d_A2: Optional[Union[Sequence[float], np.ndarray]] = None,
        atom_r_mt_A: Optional[Union[Sequence[float], np.ndarray]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        debye_temp_K: Optional[float] = None,
    ) -> None:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"positions must have shape (N_at, 3), got {pos.shape}")
        n_at = pos.shape[0]
        if n_at == 0:
            raise ValueError("Cluster cannot be empty")
        if not (0 <= int(emitter_index) < n_at):
            raise IndexError(f"emitter_index={emitter_index} out of range for N_at={n_at}")

        sym_list: List[str] = []
        z_list: List[int] = []
        for s in symbols:
            z, sym, *_ = element_info(s)
            sym_list.append(sym)
            z_list.append(z)
        if len(sym_list) != n_at:
            raise ValueError(f"Expected {n_at} symbols, got {len(sym_list)}")

        self.positions = np.ascontiguousarray(pos, dtype=np.float64)
        self.symbols = sym_list
        self.z_atomic = np.asarray(z_list, dtype=np.int32)
        self.emitter_index = int(emitter_index)
        self.l_max = int(l_max)
        self.z_surf = float(np.max(self.positions[:, 2]) if z_surf is None else z_surf)
        self.V0_eV = float(V0_eV)
        self.temperature_K = float(temperature_K)
        # Optional cluster-level Debye temperature (e.g. from Taris v0.1.7 metadata).
        self.debye_temp_K: Optional[float] = None if debye_temp_K is None else float(debye_temp_K)
        self.metadata = dict(metadata or {})

        if species is not None and species_ids is not None:
            self.species = list(species)
            self.species_ids = np.asarray(species_ids, dtype=np.int32)
        elif species is not None:
            sym_to_sid = {sp.symbol: i for i, sp in enumerate(species)}
            self.species = list(species)
            for sym in sym_list:
                if sym not in sym_to_sid:
                    sym_to_sid[sym] = len(self.species)
                    self.species.append(Species(sym))
            self.species_ids = np.asarray([sym_to_sid[s] for s in sym_list], dtype=np.int32)
        else:
            unique_syms: List[str] = []
            sym_to_sid = {}
            for sym in sym_list:
                if sym not in sym_to_sid:
                    sym_to_sid[sym] = len(unique_syms)
                    unique_syms.append(sym)
            self.species = [Species(s) for s in unique_syms]
            self.species_ids = np.asarray([sym_to_sid[s] for s in sym_list], dtype=np.int32)

        if emitter is not None:
            self.emitter = Emitter(
                atom_index=self.emitter_index,
                n_core=emitter.n_core,
                l_core=emitter.l_core,
                j_core=emitter.j_core,
                screening=emitter.screening,
                emitter_indices=None if emitter.emitter_indices is None else list(emitter.emitter_indices),
                emitter_weights=None if emitter.emitter_weights is None else list(emitter.emitter_weights),
            )
        else:
            self.emitter = Emitter.from_core_level(core_level, atom_index=self.emitter_index)

        self.atom_l_max = None if atom_l_max is None else np.asarray(atom_l_max, dtype=np.int32)
        self.atom_u2_3d_A2 = None if atom_u2_3d_A2 is None else np.asarray(atom_u2_3d_A2, dtype=np.float64)
        self.atom_r_mt_A = None if atom_r_mt_A is None else np.asarray(atom_r_mt_A, dtype=np.float64)
        self._dirty_mask: int = DIRTY_NONE

    @property
    def dirty_mask(self) -> int:
        return int(self._dirty_mask)

    def clear_dirty(self, mask: int = DIRTY_ALL) -> int:
        self._dirty_mask &= (~int(mask)) & DIRTY_ALL
        return int(self._dirty_mask)

    def update_positions(
        self,
        positions: Union[Sequence[Sequence[float]], np.ndarray],
        *,
        z_surf: Optional[float] = None,
    ) -> int:
        """Update atomic Cartesian coordinates in-place and set dirty bitflags.

        Validates that ``positions`` is a finite ``(n_atoms, 3)`` float64 array.
        If coordinates or ``z_surf`` changed, updates them and sets
        ``DIRTY_POSITIONS | DIRTY_PROPAGATOR`` in ``dirty_mask``.
        """
        new_pos = np.asarray(positions, dtype=np.float64)
        if new_pos.shape != (self.n_atoms, 3):
            raise ValueError(f"positions must have shape ({self.n_atoms}, 3), got {new_pos.shape}")
        if not np.all(np.isfinite(new_pos)):
            raise ValueError("positions must contain only finite coordinates (no NaN or Inf)")

        pos_changed = bool(np.any(new_pos != self.positions))
        z_changed = False
        new_z: Optional[float] = None
        if z_surf is not None:
            new_z = float(z_surf)
            if not math.isfinite(new_z):
                raise ValueError(f"z_surf must be finite, got {z_surf!r}")
            z_changed = new_z != self.z_surf

        if pos_changed:
            self.positions = np.ascontiguousarray(new_pos, dtype=np.float64)
        if new_z is not None:
            self.z_surf = new_z

        if pos_changed or z_changed:
            self._dirty_mask |= DIRTY_POSITIONS | DIRTY_PROPAGATOR
        return int(self._dirty_mask)

    @property
    def core_level(self) -> str:
        return self.emitter.core_level

    @core_level.setter
    def core_level(self, value: str) -> None:
        self.emitter = Emitter.from_core_level(
            value,
            atom_index=self.emitter.atom_index,
            screening=self.emitter.screening,
            emitter_indices=self.emitter.emitter_indices,
            emitter_weights=self.emitter.emitter_weights,
        )
        self._dirty_mask |= DIRTY_TMATRIX

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_unknowns(self) -> int:
        if self.atom_l_max is None:
            return self.n_atoms * (self.l_max + 1) ** 2
        return sum(((int(lm) if lm >= 0 else self.l_max) + 1) ** 2 for lm in self.atom_l_max)

    def copy(self) -> "Cluster":
        return Cluster(
            positions=self.positions.copy(),
            symbols=list(self.symbols),
            emitter_index=self.emitter_index,
            l_max=self.l_max,
            z_surf=self.z_surf,
            V0_eV=self.V0_eV,
            temperature_K=self.temperature_K,
            species=[Species(**sp.to_c_dict()) for sp in self.species],
            species_ids=self.species_ids.copy(),
            emitter=Emitter(
                atom_index=self.emitter.atom_index,
                n_core=self.emitter.n_core,
                l_core=self.emitter.l_core,
                j_core=self.emitter.j_core,
                screening=self.emitter.screening,
                emitter_indices=None
                if self.emitter.emitter_indices is None
                else list(self.emitter.emitter_indices),
                emitter_weights=None
                if self.emitter.emitter_weights is None
                else list(self.emitter.emitter_weights),
            ),
            atom_l_max=None if self.atom_l_max is None else self.atom_l_max.copy(),
            atom_u2_3d_A2=None if self.atom_u2_3d_A2 is None else self.atom_u2_3d_A2.copy(),
            atom_r_mt_A=None if self.atom_r_mt_A is None else self.atom_r_mt_A.copy(),
            metadata=dict(self.metadata),
            debye_temp_K=self.debye_temp_K,
        )

    def with_emitter(
        self,
        emitter_index: int,
        core_level: Optional[str] = None,
        recenter: bool = False,
    ) -> "Cluster":
        cl = self.copy()
        idx = int(emitter_index)
        if not (0 <= idx < cl.n_atoms):
            raise IndexError(f"emitter_index={idx} out of range for N_at={cl.n_atoms}")
        if recenter:
            shift = cl.positions[idx].copy()
            cl.positions -= shift[None, :]
            cl.z_surf -= float(shift[2])
        cl.emitter_index = idx
        if core_level is not None:
            cl.emitter = Emitter.from_core_level(core_level, atom_index=idx, screening=cl.emitter.screening)
        else:
            cl.emitter.atom_index = idx
        return cl

    def rattle(self, sigma_A: float, seed: Optional[int] = None) -> "Cluster":
        cl = self.copy()
        rng = np.random.default_rng(seed)
        cl.positions = cl.positions + rng.normal(0.0, float(sigma_A), size=cl.positions.shape)
        return cl

    def select_emitters(
        self,
        symbol: Optional[str] = None,
        z_atomic: Optional[int] = None,
        depth_layers: Optional[int] = None,
        z_range: Optional[Tuple[float, float]] = None,
        z_tol: float = 0.05,
    ) -> np.ndarray:
        mask = np.ones(self.n_atoms, dtype=bool)
        if symbol is not None:
            sym_t = element_info(symbol)[1]
            mask &= np.asarray([s == sym_t for s in self.symbols], dtype=bool)
        if z_atomic is not None:
            mask &= self.z_atomic == int(z_atomic)
        if z_range is not None:
            mask &= (self.positions[:, 2] >= float(z_range[0])) & (self.positions[:, 2] <= float(z_range[1]))
        cand = np.where(mask)[0].astype(np.int32)
        if depth_layers is not None and cand.size > 0:
            groups = _group_indices_by_z(self.positions, cand, self.symbols, z_tol=z_tol)
            idx_l = min(max(int(depth_layers), 0), len(groups) - 1)
            return groups[idx_l].atom_indices
        return cand

    def group_emitters_by_layer(
        self,
        symbol: Optional[str] = None,
        z_atomic: Optional[int] = None,
        max_depth_layers: Optional[int] = None,
        z_tol: float = 0.05,
    ) -> List[EmitterGroup]:
        cand = self.select_emitters(symbol=symbol, z_atomic=z_atomic)
        groups = _group_indices_by_z(self.positions, cand, self.symbols, z_tol=z_tol)
        if max_depth_layers is not None:
            groups = groups[: int(max_depth_layers)]
        return groups

    def to_c_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "positions": np.ascontiguousarray(self.positions, dtype=np.float64),
            "z_atomic": np.ascontiguousarray(self.z_atomic, dtype=np.int32),
            "species_id": np.ascontiguousarray(self.species_ids, dtype=np.int32),
            "species": [sp.to_c_dict() for sp in self.species],
            "emitter_index": int(self.emitter_index),
            "l_max": int(self.l_max),
            "z_surf": float(self.z_surf),
            "V0_eV": float(self.V0_eV),
            "temperature_K": float(self.temperature_K),
        }
        if self.atom_l_max is not None:
            d["atom_l_max"] = np.ascontiguousarray(self.atom_l_max, dtype=np.int32)
        if self.atom_u2_3d_A2 is not None:
            d["atom_u2_3d_A2"] = np.ascontiguousarray(self.atom_u2_3d_A2, dtype=np.float64)
        if self.atom_r_mt_A is not None:
            d["atom_r_mt_A"] = np.ascontiguousarray(self.atom_r_mt_A, dtype=np.float64)
        return d

    def to_xyz(self, path: Optional[Union[str, Path]] = None, comment: str = "") -> str:
        hdr = comment or f"korringa cluster N={self.n_atoms} emitter={self.emitter_index}"
        lines = [str(self.n_atoms), hdr]
        for sym, (x, y, z) in zip(self.symbols, self.positions):
            lines.append(f"{sym:3s} {x:16.10f} {y:16.10f} {z:16.10f}")
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text)
        return text

    @classmethod
    def from_xyz(cls, source: Union[str, Path], **kwargs: Any) -> "Cluster":
        return Structure.from_xyz(source).to_cluster(**kwargs)

    @classmethod
    def from_poscar(cls, source: Union[str, Path], **kwargs: Any) -> "Cluster":
        return Structure.from_poscar(source).to_cluster(**kwargs)

    @classmethod
    def from_cif(cls, source: Union[str, Path], **kwargs: Any) -> "Cluster":
        return Structure.from_cif(source).to_cluster(**kwargs)

    @classmethod
    def from_ase(cls, atoms: Any, **kwargs: Any) -> "Cluster":
        return Structure.from_ase(atoms).to_cluster(**kwargs)

    def to_ase(self) -> Any:
        from ase import Atoms

        atoms = Atoms(symbols=self.symbols, positions=self.positions, pbc=False)
        atoms.info["emitter_index"] = self.emitter_index
        atoms.info["z_surf"] = self.z_surf
        return atoms

    def as_dict(self) -> Dict[str, Any]:
        """Serialize into a pymatgen/monty-compatible JSON-serializable dictionary."""
        em_dict: Dict[str, Any] = {
            "atom_index": int(self.emitter.atom_index),
            "n_core": int(self.emitter.n_core),
            "l_core": int(self.emitter.l_core),
            "j_core": float(self.emitter.j_core),
            "screening": str(self.emitter.screening),
            "emitter_indices": (
                None
                if self.emitter.emitter_indices is None
                else [int(i) for i in self.emitter.emitter_indices]
            ),
            "emitter_weights": (
                None
                if self.emitter.emitter_weights is None
                else [float(w) for w in self.emitter.emitter_weights]
            ),
        }
        return {
            "@module": "korringa.crystal",
            "@class": self.__class__.__name__,
            "positions": self.positions.tolist(),
            "symbols": list(self.symbols),
            "emitter_index": int(self.emitter_index),
            "l_max": int(self.l_max),
            "z_surf": float(self.z_surf),
            "V0_eV": float(self.V0_eV),
            "temperature_K": float(self.temperature_K),
            "debye_temp_K": None if self.debye_temp_K is None else float(self.debye_temp_K),
            "species": [sp.to_c_dict() for sp in self.species],
            "species_ids": [int(x) for x in self.species_ids.tolist()],
            "emitter": em_dict,
            "atom_l_max": None if self.atom_l_max is None else [int(x) for x in self.atom_l_max.tolist()],
            "atom_u2_3d_A2": (
                None if self.atom_u2_3d_A2 is None else [float(x) for x in self.atom_u2_3d_A2.tolist()]
            ),
            "atom_r_mt_A": None
            if self.atom_r_mt_A is None
            else [float(x) for x in self.atom_r_mt_A.tolist()],
            "metadata": _json_safe_crystal(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Cluster":
        """Reconstruct a ``Cluster`` from a pymatgen/monty-compatible dictionary."""
        if not isinstance(d, Mapping):
            raise TypeError(f"Expected mapping for {cls.__name__}.from_dict, got {type(d).__name__}")
        if "@class" in d and d["@class"] != cls.__name__:
            raise ValueError(f"Mismatched @class={d['@class']!r}; expected {cls.__name__!r}")
        sp_raw = d.get("species")
        species = [Species(**dict(sp)) for sp in sp_raw] if sp_raw is not None else None
        em_raw = d.get("emitter")
        emitter = None
        if isinstance(em_raw, Mapping):
            emitter = Emitter(
                atom_index=int(em_raw.get("atom_index", d.get("emitter_index", 0))),
                n_core=int(em_raw.get("n_core", 3)),
                l_core=int(em_raw.get("l_core", 1)),
                j_core=float(em_raw.get("j_core", 0.0)),
                screening=str(em_raw.get("screening", "neutral")),
                emitter_indices=(
                    None
                    if em_raw.get("emitter_indices") is None
                    else [int(i) for i in em_raw["emitter_indices"]]
                ),
                emitter_weights=(
                    None
                    if em_raw.get("emitter_weights") is None
                    else [float(w) for w in em_raw["emitter_weights"]]
                ),
            )
        return cls(
            positions=np.asarray(d["positions"], dtype=np.float64),
            symbols=list(d["symbols"]),
            emitter_index=int(d.get("emitter_index", 0)),
            l_max=int(d.get("l_max", 10)),
            z_surf=d.get("z_surf"),
            V0_eV=float(d.get("V0_eV", 10.0)),
            temperature_K=float(d.get("temperature_K", 300.0)),
            species=species,
            species_ids=d.get("species_ids"),
            emitter=emitter,
            core_level=str(d.get("core_level", "3p")),
            atom_l_max=d.get("atom_l_max"),
            atom_u2_3d_A2=d.get("atom_u2_3d_A2"),
            atom_r_mt_A=d.get("atom_r_mt_A"),
            metadata=dict(d.get("metadata") or {}),
            debye_temp_K=d.get("debye_temp_K"),
        )

    def to_pymatgen(self) -> Any:
        """Convert to a ``pymatgen.core.Molecule`` (lazily imports ``pymatgen.core``)."""
        try:
            from pymatgen.core import Molecule  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Cluster.to_pymatgen() requires `pymatgen` (`pip install pymatgen`); "
                "use `Cluster.as_dict()` for zero-dependency monty/JSON serialization."
            ) from exc
        site_props: Dict[str, List[Any]] = {}
        if self.atom_l_max is not None:
            site_props["atom_l_max"] = [int(x) for x in self.atom_l_max.tolist()]
        if self.atom_r_mt_A is not None:
            site_props["atom_r_mt_A"] = [float(x) for x in self.atom_r_mt_A.tolist()]
        if self.atom_u2_3d_A2 is not None:
            site_props["atom_u2_3d_A2"] = [float(x) for x in self.atom_u2_3d_A2.tolist()]
        mol = Molecule(
            species=list(self.symbols),
            coords=self.positions.copy(),
            site_properties=site_props or None,
        )
        mol.properties = {
            "emitter_index": int(self.emitter_index),
            "z_surf": float(self.z_surf),
            "V0_eV": float(self.V0_eV),
            "temperature_K": float(self.temperature_K),
            "core_level": self.emitter.core_level,
            "l_max": int(self.l_max),
        }
        return mol

    @classmethod
    def from_pymatgen(cls, pm_struct: Any, **kwargs: Any) -> "Cluster":
        """Build a ``Cluster`` from a ``pymatgen.core.Structure`` or ``Molecule``."""
        try:
            import pymatgen.core  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Cluster.from_pymatgen() requires `pymatgen` (`pip install pymatgen`); "
                "use `Cluster.from_dict()` for zero-dependency monty/JSON deserialization."
            ) from exc
        props = getattr(pm_struct, "properties", None)
        if isinstance(props, Mapping):
            for key in ("emitter_index", "z_surf", "V0_eV", "temperature_K", "core_level", "l_max"):
                if key not in kwargs and key in props and props[key] is not None:
                    kwargs[key] = props[key]
        cl = Structure.from_pymatgen(pm_struct).to_cluster(**kwargs)
        site_props = getattr(pm_struct, "site_properties", None)
        if isinstance(site_props, Mapping):
            if "atom_l_max" in site_props and len(site_props["atom_l_max"]) == cl.n_atoms:
                cl.atom_l_max = np.asarray(site_props["atom_l_max"], dtype=np.int32)
            if "atom_r_mt_A" in site_props and len(site_props["atom_r_mt_A"]) == cl.n_atoms:
                cl.atom_r_mt_A = np.asarray(site_props["atom_r_mt_A"], dtype=np.float64)
            if "atom_u2_3d_A2" in site_props and len(site_props["atom_u2_3d_A2"]) == cl.n_atoms:
                cl.atom_u2_3d_A2 = np.asarray(site_props["atom_u2_3d_A2"], dtype=np.float64)
        return cl

    @classmethod
    def from_taris(
        cls,
        taris_cluster: Any,
        *,
        core_level: Optional[str] = None,
        l_max: int = 10,
        V0_eV: float = 10.0,
        temperature_K: Optional[float] = None,
        z_surf: Optional[float] = None,
        debye_temp_K: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "Cluster":
        """Build a korringa Cluster from a duck-typed ``taris.Cluster`` object.

        Round-trips Taris v0.1.7 metadata fields (``z_surf_angstrom``, ``temperature_K``,
        ``debye_temp_K``, and ``metadata``) when present while staying backward-compatible
        with minimal duck-typed objects that omit those attributes.
        """
        symbols = list(taris_cluster.symbols)
        pos = np.asarray(taris_cluster.positions_angstrom, dtype=np.float64)
        em_idx = int(getattr(taris_cluster, "absorber_index", 0))
        if core_level is None:
            holes = getattr(taris_cluster, "core_hole_labels", None)
            if holes is not None and 0 <= em_idx < len(holes) and holes[em_idx]:
                resolved_core = str(holes[em_idx])
            else:
                resolved_core = "1s"
        else:
            resolved_core = str(core_level)

        r_mt_raw = getattr(taris_cluster, "r_mt_angstrom", None)
        atom_r_mt = None
        if r_mt_raw is not None:
            r_arr = np.asarray(r_mt_raw, dtype=np.float64).ravel()
            if r_arr.size == pos.shape[0]:
                atom_r_mt = r_arr

        if z_surf is not None:
            z_top = float(z_surf)
        else:
            raw_z_surf = getattr(taris_cluster, "z_surf_angstrom", None)
            if raw_z_surf is not None and math.isfinite(float(raw_z_surf)):
                z_top = float(raw_z_surf)
            else:
                z_top = float(np.max(pos[:, 2]))

        if temperature_K is not None:
            temp_val = float(temperature_K)
        else:
            raw_temp = getattr(taris_cluster, "temperature_K", None)
            temp_val = float(raw_temp) if (raw_temp is not None and math.isfinite(float(raw_temp))) else 0.0

        if debye_temp_K is not None:
            debye_val: Optional[float] = float(debye_temp_K)
        else:
            raw_debye = getattr(taris_cluster, "debye_temp_K", None)
            debye_val = (
                float(raw_debye)
                if (raw_debye is not None and math.isfinite(float(raw_debye)) and float(raw_debye) > 0.0)
                else None
            )

        raw_meta = getattr(taris_cluster, "metadata", None)
        merged_meta: Dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        if metadata is not None:
            merged_meta.update(metadata)

        return cls(
            positions=pos,
            symbols=symbols,
            emitter_index=em_idx,
            l_max=int(l_max),
            z_surf=z_top,
            V0_eV=float(V0_eV),
            temperature_K=temp_val,
            core_level=resolved_core,
            atom_r_mt_A=atom_r_mt,
            metadata=merged_meta,
            debye_temp_K=debye_val,
        )

    def to_taris_dict(
        self,
        *,
        core_hole: bool = True,
        charge_relaxation: bool = True,
        include_r_mt: bool = False,
    ) -> Dict[str, Any]:
        """Serialize this cluster into ``taris.Cluster`` keyword arguments (no import required).

        Includes Taris v0.1.7 metadata (``z_surf_angstrom``, ``temperature_K``,
        ``debye_temp_K``, and ``metadata``).
        """
        n = self.n_atoms
        holes: Optional[List[Optional[str]]] = None
        if core_hole:
            hole_list: List[Optional[str]] = [None] * n
            hole_list[self.emitter_index] = self.emitter.core_level
            holes = hole_list
        crelax = np.ones(n, dtype=np.int32) if charge_relaxation else np.zeros(n, dtype=np.int32)
        debye_out: Optional[float] = None
        if self.debye_temp_K is not None and math.isfinite(self.debye_temp_K) and self.debye_temp_K > 0.0:
            debye_out = float(self.debye_temp_K)
        payload: Dict[str, Any] = {
            "symbols": list(self.symbols),
            "positions_angstrom": np.ascontiguousarray(self.positions, dtype=np.float64).copy(),
            "absorber_index": int(self.emitter_index),
            "charge_relaxation": crelax,
            "core_hole_labels": holes,
            "z_surf_angstrom": float(self.z_surf),
            "temperature_K": float(self.temperature_K),
            "debye_temp_K": debye_out,
            "metadata": dict(self.metadata),
        }
        if include_r_mt and self.atom_r_mt_A is not None and np.all(self.atom_r_mt_A > 0.0):
            payload["r_mt_angstrom"] = np.ascontiguousarray(self.atom_r_mt_A, dtype=np.float64).copy()
        return payload

    def to_taris(
        self,
        *,
        core_hole: bool = True,
        charge_relaxation: bool = True,
        include_r_mt: bool = False,
    ) -> Any:
        """Convert to a ``taris.Cluster`` instance (lazily imports ``taris``)."""
        try:
            from taris import Cluster as TarisCluster  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Cluster.to_taris() requires the `taris` package on PYTHONPATH; "
                "use `Cluster.to_taris_dict()` for zero-import serialization."
            ) from exc
        return TarisCluster(
            **self.to_taris_dict(
                core_hole=core_hole,
                charge_relaxation=charge_relaxation,
                include_r_mt=include_r_mt,
            )
        )

    @classmethod
    def dimer(
        cls,
        bond_vec: Sequence[float] = (0.0, 0.0, 2.55),
        emitter: Union[str, int] = "Cu",
        scatterer: Optional[Union[str, int]] = None,
        core_level: str = "1s",
        l_max: int = 8,
        V0_eV: float = 10.0,
        temperature_K: float = 0.0,
        z_surf: Optional[float] = None,
    ) -> "Cluster":
        sc = emitter if scatterer is None else scatterer
        pos = np.array([[0.0, 0.0, 0.0], list(bond_vec)], dtype=np.float64)
        z_top = float(max(0.0, pos[1, 2])) if z_surf is None else float(z_surf)
        return cls(
            positions=pos,
            symbols=[emitter, sc],
            emitter_index=0,
            l_max=l_max,
            z_surf=z_top,
            V0_eV=V0_eV,
            temperature_K=temperature_K,
            core_level=core_level,
        )


def _cell_from_lengths_angles(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> np.ndarray:
    """Convert crystallographic (a, b, c, alpha, beta, gamma) to 3x3 Cartesian cell rows (A)."""
    ar, br, gr = math.radians(alpha_deg), math.radians(beta_deg), math.radians(gamma_deg)
    ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
    sg = math.sin(gr)
    va = [a, 0.0, 0.0]
    vb = [b * cg, b * sg, 0.0]
    cx = c * cb
    cy = c * (ca - cb * cg) / max(sg, 1e-12)
    cz = math.sqrt(max(0.0, c * c - cx * cx - cy * cy))
    vc = [cx, cy, cz]
    return np.array([va, vb, vc], dtype=np.float64)


def _eval_cif_symop_expr(expr: str, x: float, y: float, z: float) -> float:
    """Safely evaluate one affine CIF symmetry coordinate expression (e.g. '-x+1/2')."""
    s = expr.replace(" ", "").lower()
    if s.startswith("+"):
        s = s[1:]
    val = 0.0
    for term in re.findall(r"[+-]?[^+-]+", s):
        sign = 1.0
        if term[0] == "+":
            term = term[1:]
        elif term[0] == "-":
            sign = -1.0
            term = term[1:]
        if term == "x":
            val += sign * x
        elif term == "y":
            val += sign * y
        elif term == "z":
            val += sign * z
        elif "/" in term:
            num, den = term.split("/", 1)
            val += sign * (float(num) / float(den))
        else:
            val += sign * float(term)
    return val % 1.0


class Structure:
    """Extended periodic crystal/slab or molecular structure with XYZ/POSCAR/CIF I/O."""

    def __init__(
        self,
        positions: np.ndarray,
        symbols: Sequence[Union[str, int]],
        cell: Optional[np.ndarray] = None,
        pbc: Tuple[bool, bool, bool] = (False, False, False),
        species_overrides: Optional[Dict[str, Species]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")
        self.positions = np.ascontiguousarray(pos, dtype=np.float64)
        self.symbols: List[str] = []
        z_vals: List[int] = []
        for s in symbols:
            z, sym, *_ = element_info(s)
            self.symbols.append(sym)
            z_vals.append(z)
        if len(self.symbols) != self.positions.shape[0]:
            raise ValueError("Length of symbols must match positions")
        self.z_atomic = np.asarray(z_vals, dtype=np.int32)
        self.cell = None if cell is None else np.asarray(cell, dtype=np.float64).reshape(3, 3)
        self.pbc = tuple(bool(x) for x in pbc)
        self.species_overrides = dict(species_overrides or {})
        self.metadata = dict(metadata or {})

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[0])

    @staticmethod
    def _load_text(source: Union[str, Path]) -> str:
        if isinstance(source, Path):
            return source.read_text()
        if "\n" not in source and len(source) < 512 and Path(source).is_file():
            return Path(source).read_text()
        return str(source)

    @classmethod
    def from_xyz(cls, source: Union[str, Path]) -> "Structure":
        lines = [ln for ln in cls._load_text(source).splitlines() if ln.strip() != ""]
        if len(lines) < 3:
            raise ValueError("XYZ input has fewer than 3 lines")
        n_at = int(lines[0].strip().split()[0])
        comment = lines[1]
        cell = None
        pbc = (False, False, False)
        lat_m = re.search(r'Lattice\s*=\s*"([^"]+)"', comment)
        if lat_m:
            vals = [float(x) for x in lat_m.group(1).split()]
            if len(vals) == 9:
                cell = np.asarray(vals, dtype=np.float64).reshape(3, 3)
                pbc = (True, True, False)
        if len(lines) < 2 + n_at:
            raise ValueError(f"XYZ header expects {n_at} atoms, found {len(lines) - 2}")
        syms: List[str] = []
        coords = np.zeros((n_at, 3), dtype=np.float64)
        for i in range(n_at):
            toks = lines[2 + i].split()
            sym_tok: Union[str, int] = int(toks[0]) if toks[0].isdigit() else toks[0]
            _, sym, *_ = element_info(sym_tok)
            syms.append(sym)
            coords[i] = [float(toks[1]), float(toks[2]), float(toks[3])]
        return cls(coords, syms, cell=cell, pbc=pbc, metadata={"comment": comment.strip()})

    def to_xyz(self, path: Optional[Union[str, Path]] = None, comment: str = "") -> str:
        hdr = comment
        if not hdr:
            if self.cell is not None:
                flat = " ".join(f"{v:.10f}" for v in self.cell.ravel())
                hdr = f'Lattice="{flat}" Properties=species:S:1:pos:R:3'
            else:
                hdr = f"korringa structure N={self.n_atoms}"
        lines = [str(self.n_atoms), hdr]
        for sym, (x, y, z) in zip(self.symbols, self.positions):
            lines.append(f"{sym:3s} {x:16.10f} {y:16.10f} {z:16.10f}")
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text)
        return text

    @classmethod
    def from_poscar(cls, source: Union[str, Path], symbols: Optional[Sequence[str]] = None) -> "Structure":
        raw_lines = cls._load_text(source).splitlines()
        if len(raw_lines) < 8:
            raise ValueError("POSCAR input has fewer than 8 lines")
        comment = raw_lines[0].strip()
        scale_raw = float(raw_lines[1].strip().split()[0])
        cell = np.array(
            [[float(x) for x in raw_lines[2 + i].split()[:3]] for i in range(3)],
            dtype=np.float64,
        )
        scale = (
            ((-scale_raw / abs(float(np.linalg.det(cell)))) ** (1.0 / 3.0)) if scale_raw < 0.0 else scale_raw
        )
        cell = cell * scale

        line5_toks = raw_lines[5].split()
        idx = 6
        if all(t.lstrip("+-").isdigit() for t in line5_toks):
            counts = [int(t) for t in line5_toks]
            sp_names = list(symbols) if symbols is not None else comment.split()[: len(counts)]
        else:
            sp_names = line5_toks
            counts = [int(t) for t in raw_lines[6].split()]
            idx = 7
        if raw_lines[idx].strip().lower().startswith("s"):
            idx += 1
        coord_mode = raw_lines[idx].strip().lower()
        idx += 1
        is_direct = coord_mode.startswith("d")
        n_tot = sum(counts)
        coords = np.array(
            [[float(x) for x in raw_lines[idx + i].split()[:3]] for i in range(n_tot)],
            dtype=np.float64,
        )
        cart = (coords @ cell) if is_direct else (coords * scale)
        atom_syms: List[str] = []
        for sp, cnt in zip(sp_names, counts):
            atom_syms.extend([element_info(sp)[1]] * cnt)
        return cls(cart, atom_syms, cell=cell, pbc=(True, True, True), metadata={"comment": comment})

    def to_poscar(
        self,
        path: Optional[Union[str, Path]] = None,
        direct: bool = True,
        comment: str = "korringa",
    ) -> str:
        if self.cell is None:
            span = np.ptp(self.positions, axis=0) + 12.0
            cell = np.diag(np.maximum(span, 10.0))
            pos = self.positions - np.min(self.positions, axis=0)[None, :] + 2.0
        else:
            cell = self.cell
            pos = self.positions

        ordered_syms: List[str] = []
        grouped_idx: Dict[str, List[int]] = {}
        for i, sym in enumerate(self.symbols):
            if sym not in grouped_idx:
                ordered_syms.append(sym)
                grouped_idx[sym] = []
            grouped_idx[sym].append(i)
        perm = [i for sym in ordered_syms for i in grouped_idx[sym]]
        pos_perm = pos[perm]
        counts = [len(grouped_idx[sym]) for sym in ordered_syms]
        coords = pos_perm @ np.linalg.inv(cell) if direct else pos_perm

        lines = [comment, "1.0"] + [f"  {r[0]:16.10f}  {r[1]:16.10f}  {r[2]:16.10f}" for r in cell]
        lines += [
            " ".join(ordered_syms),
            " ".join(str(c) for c in counts),
            "Direct" if direct else "Cartesian",
        ]
        lines += [f"  {r[0]:16.10f}  {r[1]:16.10f}  {r[2]:16.10f}" for r in coords]
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text)
        return text

    @classmethod
    def from_cif(cls, source: Union[str, Path]) -> "Structure":
        """Parse standard Crystallographic Information File (.cif) into a periodic Structure."""
        raw_lines = cls._load_text(source).splitlines()

        def _strip_uncert(tok: str) -> float:
            return float(re.sub(r"\([^)]*\)", "", tok))

        scalars: Dict[str, str] = {}
        sym_ops: List[str] = []
        atom_rows: List[Tuple[str, float, float, float]] = []

        i = 0
        while i < len(raw_lines):
            ln = raw_lines[i].strip()
            if not ln or ln.startswith("#"):
                i += 1
                continue
            if ln.lower().startswith("loop_"):
                i += 1
                tags: List[str] = []
                while i < len(raw_lines) and raw_lines[i].strip().startswith("_"):
                    tags.append(raw_lines[i].strip().lower())
                    i += 1
                is_sym = any("symop_operation_xyz" in t or "equiv_pos_as_xyz" in t for t in tags)
                is_atom = "_atom_site_fract_x" in tags
                while i < len(raw_lines):
                    row = raw_lines[i].strip()
                    if not row or row.startswith("#"):
                        i += 1
                        continue
                    if (
                        row.lower().startswith("loop_")
                        or row.startswith("_")
                        or row.lower().startswith("data_")
                    ):
                        break
                    if is_sym:
                        cleaned = row.strip("'\" ")
                        # Extract first quoted string or full xyz triple
                        qm = re.search(r"['\"]([^'\"]+)['\"]", row)
                        sym_ops.append(qm.group(1) if qm else cleaned)
                    elif is_atom:
                        toks = re.findall(r"'[^']*'|\"[^\"]*\"|\S+", row)
                        toks = [t.strip("'\"") for t in toks]
                        if len(toks) >= len(tags):
                            sym_col = (
                                tags.index("_atom_site_type_symbol")
                                if "_atom_site_type_symbol" in tags
                                else tags.index("_atom_site_label")
                            )
                            fx = _strip_uncert(toks[tags.index("_atom_site_fract_x")])
                            fy = _strip_uncert(toks[tags.index("_atom_site_fract_y")])
                            fz = _strip_uncert(toks[tags.index("_atom_site_fract_z")])
                            atom_rows.append((toks[sym_col], fx, fy, fz))
                    i += 1
                continue

            if ln.startswith("_"):
                toks = ln.split(None, 1)
                if len(toks) == 2:
                    scalars[toks[0].lower()] = toks[1].strip("'\" ")
            i += 1

        a = _strip_uncert(scalars["_cell_length_a"])
        b = _strip_uncert(scalars["_cell_length_b"])
        c = _strip_uncert(scalars["_cell_length_c"])
        alpha = _strip_uncert(scalars.get("_cell_angle_alpha", "90.0"))
        beta = _strip_uncert(scalars.get("_cell_angle_beta", "90.0"))
        gamma = _strip_uncert(scalars.get("_cell_angle_gamma", "90.0"))
        cell = _cell_from_lengths_angles(a, b, c, alpha, beta, gamma)

        if not sym_ops:
            sym_ops = ["x, y, z"]

        frac_all: List[np.ndarray] = []
        syms_all: List[str] = []
        for raw_sym, fx, fy, fz in atom_rows:
            _, sym, *_ = element_info(raw_sym)
            for op in sym_ops:
                parts = [p.strip() for p in op.split(",")]
                if len(parts) != 3:
                    continue
                cand = np.array(
                    [
                        _eval_cif_symop_expr(parts[0], fx, fy, fz),
                        _eval_cif_symop_expr(parts[1], fx, fy, fz),
                        _eval_cif_symop_expr(parts[2], fx, fy, fz),
                    ],
                    dtype=np.float64,
                )
                dup = False
                for prev in frac_all:
                    diff = np.abs(cand - prev)
                    diff = np.minimum(diff, 1.0 - diff)
                    if np.all(diff < 1e-4):
                        dup = True
                        break
                if not dup:
                    frac_all.append(cand)
                    syms_all.append(sym)

        if not frac_all:
            raise ValueError("No atomic sites parsed from CIF input")
        cart = np.vstack(frac_all) @ cell
        return cls(cart, syms_all, cell=cell, pbc=(True, True, True), metadata={"source": "cif"})

    @classmethod
    def from_ase(cls, atoms: Any) -> "Structure":
        cell = np.asarray(atoms.get_cell(), dtype=np.float64)
        has_cell = bool(np.any(np.abs(cell) > 1e-10))
        pbc_raw = tuple(bool(x) for x in atoms.get_pbc())
        pbc_3: Tuple[bool, bool, bool] = (pbc_raw[0], pbc_raw[1], pbc_raw[2])
        return cls(
            positions=np.asarray(atoms.get_positions(), dtype=np.float64),
            symbols=list(atoms.get_chemical_symbols()),
            cell=cell if has_cell else None,
            pbc=pbc_3,
        )

    def to_ase(self) -> Any:
        from ase import Atoms

        return Atoms(
            symbols=self.symbols,
            positions=self.positions,
            cell=self.cell if self.cell is not None else np.zeros((3, 3)),
            pbc=self.pbc,
        )

    def as_dict(self) -> Dict[str, Any]:
        """Serialize into a pymatgen/monty-compatible JSON-serializable dictionary."""
        return {
            "@module": "korringa.crystal",
            "@class": self.__class__.__name__,
            "positions": self.positions.tolist(),
            "symbols": list(self.symbols),
            "cell": None if self.cell is None else self.cell.tolist(),
            "pbc": [bool(x) for x in self.pbc],
            "species_overrides": {str(k): sp.to_c_dict() for k, sp in self.species_overrides.items()},
            "metadata": _json_safe_crystal(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Structure":
        """Reconstruct a ``Structure`` from a pymatgen/monty-compatible dictionary."""
        if not isinstance(d, Mapping):
            raise TypeError(f"Expected mapping for {cls.__name__}.from_dict, got {type(d).__name__}")
        if "@class" in d and d["@class"] != cls.__name__:
            raise ValueError(f"Mismatched @class={d['@class']!r}; expected {cls.__name__!r}")
        pbc_raw = d.get("pbc", (False, False, False))
        pbc_tuple = (bool(pbc_raw[0]), bool(pbc_raw[1]), bool(pbc_raw[2]))
        ov_raw = d.get("species_overrides") or {}
        overrides = {str(k): Species(**dict(v)) for k, v in ov_raw.items()}
        cell_raw = d.get("cell")
        return cls(
            positions=np.asarray(d["positions"], dtype=np.float64),
            symbols=list(d["symbols"]),
            cell=None if cell_raw is None else np.asarray(cell_raw, dtype=np.float64),
            pbc=pbc_tuple,
            species_overrides=overrides,
            metadata=dict(d.get("metadata") or {}),
        )

    def to_pymatgen(self) -> Any:
        """Convert to ``pymatgen.core.Structure`` (if periodic/celled) or ``Molecule``."""
        try:
            from pymatgen.core import (  # type: ignore[import-not-found]
                Lattice,
                Molecule,
                Structure as PMGStructure,
            )
        except ImportError as exc:
            raise ImportError(
                "Structure.to_pymatgen() requires `pymatgen` (`pip install pymatgen`); "
                "use `Structure.as_dict()` for zero-dependency monty/JSON serialization."
            ) from exc
        if self.cell is not None:
            pbc_3: tuple[bool, bool, bool] = (bool(self.pbc[0]), bool(self.pbc[1]), bool(self.pbc[2]))
            return PMGStructure(
                Lattice(self.cell, pbc=pbc_3),
                list(self.symbols),
                self.positions.copy(),
                coords_are_cartesian=True,
            )
        return Molecule(list(self.symbols), self.positions.copy())

    @classmethod
    def from_pymatgen(cls, pm_struct: Any) -> "Structure":
        """Build a ``Structure`` from a ``pymatgen.core.Structure`` or ``Molecule``."""
        try:
            import pymatgen.core  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Structure.from_pymatgen() requires `pymatgen` (`pip install pymatgen`); "
                "use `Structure.from_dict()` for zero-dependency monty/JSON deserialization."
            ) from exc
        coords = np.asarray(pm_struct.cart_coords, dtype=np.float64)
        syms: List[str] = []
        for sp in pm_struct.species:
            if hasattr(sp, "symbol"):
                syms.append(element_info(str(sp.symbol))[1])
            elif hasattr(sp, "element") and hasattr(sp.element, "symbol"):
                syms.append(element_info(str(sp.element.symbol))[1])
            else:
                syms.append(element_info(str(sp))[1])
        lat = getattr(pm_struct, "lattice", None)
        if lat is not None:
            cell = np.asarray(lat.matrix, dtype=np.float64)
            pbc_raw = getattr(pm_struct, "pbc", getattr(lat, "pbc", (True, True, True)))
            pbc = (bool(pbc_raw[0]), bool(pbc_raw[1]), bool(pbc_raw[2]))
        else:
            cell = None
            pbc = (False, False, False)
        meta = dict(getattr(pm_struct, "properties", {}) or {})
        return cls(positions=coords, symbols=syms, cell=cell, pbc=pbc, metadata=meta)

    def repeat_periodic(self, radius_A: float, depth_A: float) -> "Structure":
        """Tile periodic Structure laterally and along -z cleanly for cluster carving."""
        if self.cell is None:
            return self
        norms = np.linalg.norm(self.cell, axis=1)
        nx = max(1, int(math.ceil((radius_A + 4.0) / max(float(norms[0]), 1.0))))
        ny = max(1, int(math.ceil((radius_A + 4.0) / max(float(norms[1]), 1.0))))
        nz = max(1, int(math.ceil((depth_A + 4.0) / max(float(norms[2]), 1.0))))
        rx = np.arange(-nx, nx + 1) if self.pbc[0] else np.array([0])
        ry = np.arange(-ny, ny + 1) if self.pbc[1] else np.array([0])
        rz = np.arange(-nz, 1) if self.pbc[2] else np.array([0])
        gx, gy, gz = np.meshgrid(rx, ry, rz, indexing="ij")
        ijk = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        shifts = ijk @ self.cell
        pos = (shifts[:, None, :] + self.positions[None, :, :]).reshape(-1, 3)
        syms = self.symbols * len(shifts)
        return Structure(
            pos,
            syms,
            cell=None,
            pbc=(False, False, False),
            species_overrides=self.species_overrides,
            metadata=self.metadata,
        )

    def select_emitters(
        self,
        symbol: Optional[str] = None,
        z_atomic: Optional[int] = None,
        depth_layers: Optional[int] = None,
        z_range: Optional[Tuple[float, float]] = None,
        z_tol: float = 0.05,
    ) -> np.ndarray:
        mask = np.ones(self.n_atoms, dtype=bool)
        if symbol is not None:
            sym_t = element_info(symbol)[1]
            mask &= np.asarray([s == sym_t for s in self.symbols], dtype=bool)
        if z_atomic is not None:
            mask &= self.z_atomic == int(z_atomic)
        if z_range is not None:
            mask &= (self.positions[:, 2] >= float(z_range[0])) & (self.positions[:, 2] <= float(z_range[1]))
        cand = np.where(mask)[0].astype(np.int32)
        if depth_layers is not None and cand.size > 0:
            groups = _group_indices_by_z(self.positions, cand, self.symbols, z_tol=z_tol)
            idx_l = min(max(int(depth_layers), 0), len(groups) - 1)
            return groups[idx_l].atom_indices
        return cand

    def group_emitters_by_layer(
        self,
        symbol: Optional[str] = None,
        z_atomic: Optional[int] = None,
        max_depth_layers: Optional[int] = None,
        z_tol: float = 0.05,
    ) -> List[EmitterGroup]:
        cand = self.select_emitters(symbol=symbol, z_atomic=z_atomic)
        groups = _group_indices_by_z(self.positions, cand, self.symbols, z_tol=z_tol)
        if max_depth_layers is not None:
            groups = groups[: int(max_depth_layers)]
        return groups

    def _resolve_species_list(self, symbols: Sequence[str]) -> Tuple[List[Species], np.ndarray]:
        sp_list: List[Species] = []
        sym_to_sid: Dict[str, int] = {}
        for s in symbols:
            if s not in sym_to_sid:
                sym_to_sid[s] = len(sp_list)
                if s in self.species_overrides:
                    sp_list.append(Species(**self.species_overrides[s].to_c_dict()))
                else:
                    sp_list.append(Species(s))
        return sp_list, np.asarray([sym_to_sid[s] for s in symbols], dtype=np.int32)

    def to_cluster(
        self,
        emitter_index: Optional[int] = None,
        emitter_symbol: Optional[str] = None,
        emitter_depth_layers: int = 0,
        l_max: int = 10,
        z_surf: Optional[float] = None,
        V0_eV: float = 10.0,
        temperature_K: float = 300.0,
        core_level: str = "3p",
        recenter: bool = False,
        canonical_order: bool = False,
    ) -> Cluster:
        pos = self.positions.copy()
        syms = list(self.symbols)
        if emitter_index is None:
            groups = self.group_emitters_by_layer(symbol=emitter_symbol)
            if not groups:
                raise ValueError(f"No emitters found matching symbol={emitter_symbol!r}")
            idx_l = min(max(int(emitter_depth_layers), 0), len(groups) - 1)
            em_idx = groups[idx_l].representative_index
        else:
            em_idx = int(emitter_index)

        z_s = float(np.max(pos[:, 2]) if z_surf is None else z_surf)
        if recenter:
            shift = pos[em_idx].copy()
            pos -= shift[None, :]
            z_s -= float(shift[2])
        if canonical_order:
            order = _canonical_atom_order(pos, em_idx)
            pos = pos[order]
            syms = [syms[int(i)] for i in order]
            em_idx = 0
        sp_list, sids = self._resolve_species_list(syms)
        return Cluster(
            positions=pos,
            symbols=syms,
            emitter_index=em_idx,
            l_max=l_max,
            z_surf=z_s,
            V0_eV=V0_eV,
            temperature_K=temperature_K,
            species=sp_list,
            species_ids=sids,
            core_level=core_level,
            metadata=dict(self.metadata),
        )

    def carve_cluster(
        self,
        emitter_index: Optional[int] = None,
        emitter_symbol: Optional[str] = None,
        emitter_depth_layers: int = 1,
        shape: str = "hemisphere",
        radius: float = 6.5,
        depth: Optional[float] = None,
        paraboloid_curvature: float = 1.0,
        z_surf: Optional[float] = None,
        z_tol: float = 0.02,
        l_max: int = 10,
        V0_eV: Optional[float] = None,
        temperature_K: float = 300.0,
        core_level: str = "3p",
        recenter: bool = True,
    ) -> Cluster:
        depth_eff = float(radius if depth is None else depth)
        st = self.repeat_periodic(radius, depth_eff) if self.cell is not None and any(self.pbc) else self
        if emitter_index is None:
            groups = st.group_emitters_by_layer(symbol=emitter_symbol, z_tol=0.05)
            if not groups:
                raise ValueError(f"No emitter candidates found for symbol={emitter_symbol!r}")
            idx_l = min(max(int(emitter_depth_layers), 0), len(groups) - 1)
            em_idx = groups[idx_l].representative_index
        else:
            em_idx = int(emitter_index)

        z_top = float(np.max(st.positions[:, 2]) if z_surf is None else z_surf)
        em_pos = st.positions[em_idx].copy()
        keep = _carve_mask(
            st.positions,
            em_pos,
            z_top,
            shape=shape,
            radius=float(radius),
            depth=depth,
            paraboloid_curvature=float(paraboloid_curvature),
            z_tol=float(z_tol),
        )
        keep[em_idx] = True
        kept_indices = np.where(keep)[0]
        pos_kept = st.positions[kept_indices].copy()
        syms_kept = [st.symbols[int(i)] for i in kept_indices]
        new_em_idx = int(np.where(kept_indices == em_idx)[0][0])

        if recenter:
            pos_kept -= em_pos[None, :]
            z_top -= float(em_pos[2])

        order = _canonical_atom_order(pos_kept, new_em_idx)
        pos_kept = pos_kept[order]
        syms_kept = [syms_kept[int(i)] for i in order]
        sp_list, sids = st._resolve_species_list(syms_kept)
        v0 = float(st.metadata.get("V0_eV", 10.0) if V0_eV is None else V0_eV)
        return Cluster(
            positions=pos_kept,
            symbols=syms_kept,
            emitter_index=0,
            l_max=l_max,
            z_surf=max(z_top, float(np.max(pos_kept[:, 2]))),
            V0_eV=v0,
            temperature_K=temperature_K,
            species=sp_list,
            species_ids=sids,
            core_level=core_level,
            metadata={
                **st.metadata,
                "carve_shape": shape,
                "radius_A": float(radius),
                "depth_A": depth_eff,
                "paraboloid_curvature": float(paraboloid_curvature),
            },
        )


def _bulk_unit_cell(structure_type: str, symbols: Sequence[str], a_A: float) -> Tuple[np.ndarray, List[str]]:
    st = structure_type.lower().strip()
    if st == "fcc":
        pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
        return pts * a_A, [symbols[0]] * 4
    if st == "bcc":
        pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
        return pts * a_A, [symbols[0]] * 2
    if st == "diamond":
        fcc = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
        pts = np.vstack([fcc, (fcc + 0.25) % 1.0])
        return pts * a_A, [symbols[0]] * 8
    if st == "rocksalt":
        fcc = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
        pts = np.vstack([fcc, (fcc + np.array([0.5, 0.0, 0.0])) % 1.0])
        return pts * a_A, [symbols[0]] * 4 + [symbols[1]] * 4
    raise ValueError(f"Unsupported bulk structure_type {structure_type!r}")


def build_surface_cluster(
    structure_type: str,
    species: Union[str, Sequence[str]],
    hkl: Tuple[int, int, int] = (1, 1, 1),
    a: Optional[float] = None,
    radius: float = 6.5,
    depth: Optional[float] = None,
    shape: str = "hemisphere",
    paraboloid_curvature: float = 1.0,
    emitter_symbol: Optional[str] = None,
    emitter_depth_layers: int = 1,
    core_level: str = "3p",
    l_max: int = 10,
    V0_eV: float = 10.0,
    temperature_K: float = 300.0,
    inplane_angle_deg: float = 0.0,
    species_overrides: Optional[Dict[str, Species]] = None,
    z_tol: float = 0.02,
) -> Cluster:
    """Parametric crystal surface generator + hemisphere/paraboloid escape-cone carving."""
    sp_syms = (
        [element_info(species)[1]] if isinstance(species, str) else [element_info(s)[1] for s in species]
    )
    key_name = "".join(sp_syms)
    if a is None:
        key = (structure_type.lower().strip(), key_name)
        if key not in _DEFAULT_LATTICE_A:
            raise ValueError(f"Please supply lattice constant `a` for {key}")
        a_A = _DEFAULT_LATTICE_A[key]
    else:
        a_A = float(a)

    basis_pos, basis_sym = _bulk_unit_cell(structure_type, sp_syms, a_A)
    depth_eff = float(radius if depth is None else depth)
    reach = max(float(radius), depth_eff) + 3.0 * a_A + 3.0
    n_rep = int(math.ceil(reach / a_A)) + 1
    rng = np.arange(-n_rep, n_rep + 1)
    gx, gy, gz = np.meshgrid(rng, rng, rng, indexing="ij")
    shifts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) * a_A

    all_pos = (shifts[:, None, :] + basis_pos[None, :, :]).reshape(-1, 3)
    all_sym = basis_sym * len(shifts)
    rot = _rotation_align_z(hkl, inplane_deg=inplane_angle_deg)
    all_pos = all_pos @ rot.T

    win = np.hypot(all_pos[:, 0], all_pos[:, 1]) < max(2.0 * a_A, 0.5 * reach)
    near_z = all_pos[win & (np.abs(all_pos[:, 2]) < 2.0 * a_A), 2]
    levels = np.unique(np.round(near_z, 3))[::-1]
    surface_z = float(levels[int(np.argmin(np.abs(levels)))])

    em_sym = sp_syms[0] if emitter_symbol is None else element_info(emitter_symbol)[1]
    sym_arr = np.asarray(all_sym)
    below_levels = [float(lv) for lv in levels if lv <= surface_z + 1e-4]
    emit_levels = [
        lv for lv in below_levels if np.any((np.abs(all_pos[:, 2] - lv) < 0.02) & (sym_arr == em_sym) & win)
    ]
    if not emit_levels:
        raise ValueError(f"Could not find emitter plane for {em_sym} near surface")
    idx_lvl = min(max(int(emitter_depth_layers), 0), len(emit_levels) - 1)
    emit_z = emit_levels[idx_lvl]

    cands = np.where((np.abs(all_pos[:, 2] - emit_z) < 0.02) & (sym_arr == em_sym))[0]
    em_global = int(cands[int(np.argmin(np.hypot(all_pos[cands, 0], all_pos[cands, 1])))])
    all_pos = all_pos - all_pos[em_global][None, :]
    z_surf = surface_z - emit_z

    keep = _carve_mask(
        all_pos,
        np.zeros(3, dtype=np.float64),
        z_surf,
        shape=shape,
        radius=float(radius),
        depth=depth,
        paraboloid_curvature=float(paraboloid_curvature),
        z_tol=float(z_tol),
    )
    keep[em_global] = True

    kept_idx = np.where(keep)[0]
    pos_kept = all_pos[kept_idx]
    syms_kept = [all_sym[int(i)] for i in kept_idx]
    em_local = int(np.where(kept_idx == em_global)[0][0])
    order = _canonical_atom_order(pos_kept, em_local)
    pos_kept = pos_kept[order]
    syms_kept = [syms_kept[int(i)] for i in order]

    sp_list: List[Species] = []
    sym_to_sid: Dict[str, int] = {}
    for sym in syms_kept:
        if sym not in sym_to_sid:
            sym_to_sid[sym] = len(sp_list)
            sp_list.append(
                Species(**species_overrides[sym].to_c_dict())
                if (species_overrides and sym in species_overrides)
                else Species(sym)
            )
    sids = np.asarray([sym_to_sid[s] for s in syms_kept], dtype=np.int32)

    return Cluster(
        positions=pos_kept,
        symbols=syms_kept,
        emitter_index=0,
        l_max=l_max,
        z_surf=max(z_surf, float(np.max(pos_kept[:, 2]))),
        V0_eV=V0_eV,
        temperature_K=temperature_K,
        species=sp_list,
        species_ids=sids,
        core_level=core_level,
        metadata={
            "structure": structure_type,
            "hkl": tuple(hkl),
            "a_A": a_A,
            "carve_shape": shape,
            "radius_A": float(radius),
            "depth_A": depth_eff,
            "paraboloid_curvature": float(paraboloid_curvature),
        },
    )


def cu_111(
    radius: float = 6.2,
    core_level: str = "3p",
    emitter_depth_layers: int = 1,
    shape: str = "hemisphere",
    depth: Optional[float] = None,
    paraboloid_curvature: float = 1.0,
    l_max: int = 10,
    V0_eV: float = 10.5,
    temperature_K: float = 300.0,
    a: float = 3.615,
) -> Cluster:
    return build_surface_cluster(
        "fcc",
        "Cu",
        (1, 1, 1),
        a=a,
        radius=radius,
        depth=depth,
        shape=shape,
        paraboloid_curvature=paraboloid_curvature,
        emitter_depth_layers=emitter_depth_layers,
        core_level=core_level,
        l_max=l_max,
        V0_eV=V0_eV,
        temperature_K=temperature_K,
    )


def cu_001(
    radius: float = 6.2,
    core_level: str = "3p",
    emitter_depth_layers: int = 1,
    shape: str = "hemisphere",
    depth: Optional[float] = None,
    paraboloid_curvature: float = 1.0,
    l_max: int = 10,
    V0_eV: float = 10.5,
    temperature_K: float = 300.0,
    a: float = 3.615,
) -> Cluster:
    return build_surface_cluster(
        "fcc",
        "Cu",
        (0, 0, 1),
        a=a,
        radius=radius,
        depth=depth,
        shape=shape,
        paraboloid_curvature=paraboloid_curvature,
        emitter_depth_layers=emitter_depth_layers,
        core_level=core_level,
        l_max=l_max,
        V0_eV=V0_eV,
        temperature_K=temperature_K,
    )


def ag_111(
    radius: float = 6.8,
    core_level: str = "3d",
    emitter_depth_layers: int = 1,
    shape: str = "hemisphere",
    depth: Optional[float] = None,
    paraboloid_curvature: float = 1.0,
    l_max: int = 10,
    V0_eV: float = 10.5,
    temperature_K: float = 300.0,
    a: float = 4.085,
) -> Cluster:
    return build_surface_cluster(
        "fcc",
        "Ag",
        (1, 1, 1),
        a=a,
        radius=radius,
        depth=depth,
        shape=shape,
        paraboloid_curvature=paraboloid_curvature,
        emitter_depth_layers=emitter_depth_layers,
        core_level=core_level,
        l_max=l_max,
        V0_eV=V0_eV,
        temperature_K=temperature_K,
    )


def w_110(
    radius: float = 6.2,
    core_level: str = "4f",
    emitter_depth_layers: int = 1,
    shape: str = "hemisphere",
    depth: Optional[float] = None,
    paraboloid_curvature: float = 1.0,
    l_max: int = 10,
    V0_eV: float = 12.0,
    temperature_K: float = 300.0,
    a: float = 3.165,
) -> Cluster:
    return build_surface_cluster(
        "bcc",
        "W",
        (1, 1, 0),
        a=a,
        radius=radius,
        depth=depth,
        shape=shape,
        paraboloid_curvature=paraboloid_curvature,
        emitter_depth_layers=emitter_depth_layers,
        core_level=core_level,
        l_max=l_max,
        V0_eV=V0_eV,
        temperature_K=temperature_K,
    )


def si_001(
    radius: float = 8.2,
    core_level: str = "2p",
    emitter_depth_layers: int = 1,
    shape: str = "hemisphere",
    depth: Optional[float] = None,
    paraboloid_curvature: float = 1.0,
    l_max: int = 10,
    V0_eV: float = 10.0,
    temperature_K: float = 300.0,
    a: float = 5.431,
) -> Cluster:
    return build_surface_cluster(
        "diamond",
        "Si",
        (0, 0, 1),
        a=a,
        radius=radius,
        depth=depth,
        shape=shape,
        paraboloid_curvature=paraboloid_curvature,
        emitter_depth_layers=emitter_depth_layers,
        core_level=core_level,
        l_max=l_max,
        V0_eV=V0_eV,
        temperature_K=temperature_K,
        species_overrides={"Si": Species("Si", bandgap_eV=1.12)},
    )


def mgo_001(
    radius: float = 6.0,
    emitter_symbol: str = "O",
    core_level: Optional[str] = None,
    emitter_depth_layers: int = 1,
    shape: str = "hemisphere",
    depth: Optional[float] = None,
    paraboloid_curvature: float = 1.0,
    l_max: int = 10,
    V0_eV: float = 11.0,
    temperature_K: float = 300.0,
    a: float = 4.212,
) -> Cluster:
    em_sym = element_info(emitter_symbol)[1]
    if core_level is None:
        core_level = "1s" if em_sym == "O" else "2p"
    overrides = {
        "Mg": Species("Mg", debye_temp_K=750.0, density_g_cm3=3.58, n_valence=8.0, bandgap_eV=7.8),
        "O": Species("O", debye_temp_K=750.0, density_g_cm3=3.58, n_valence=8.0, bandgap_eV=7.8),
    }
    return build_surface_cluster(
        "rocksalt",
        ["Mg", "O"],
        (0, 0, 1),
        a=a,
        radius=radius,
        depth=depth,
        shape=shape,
        paraboloid_curvature=paraboloid_curvature,
        emitter_symbol=em_sym,
        emitter_depth_layers=emitter_depth_layers,
        core_level=core_level,
        l_max=l_max,
        V0_eV=V0_eV,
        temperature_K=temperature_K,
        species_overrides=overrides,
    )


def _domain_transform_list(
    rotations_deg: Sequence[float],
    mirrors_deg: Sequence[float],
) -> List[Tuple[float, bool, float]]:
    rots = list(rotations_deg) if rotations_deg else [0.0]
    ops: List[Tuple[float, bool, float]] = [(float(r), False, 0.0) for r in rots]
    for m_phi in mirrors_deg:
        for r in rots:
            ops.append((float(r), True, float(m_phi)))
    return ops


def expand_domain_angles(
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    rotations_deg: Sequence[float] = (0.0,),
    mirrors_deg: Sequence[float] = (),
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Expand detector angles across rotational & mirror surface symmetry domains."""
    th = np.asarray(theta_deg, dtype=np.float64).ravel()
    ph = np.asarray(phi_deg, dtype=np.float64).ravel()
    if th.shape != ph.shape:
        raise ValueError("theta_deg and phi_deg must have identical shapes")
    ops = _domain_transform_list(rotations_deg, mirrors_deg)
    th_all, ph_all = [], []
    for rot, is_mir, m_phi in ops:
        ph_t = (ph - rot) % 360.0
        if is_mir:
            ph_t = (2.0 * m_phi - ph_t) % 360.0
        th_all.append(th)
        ph_all.append(ph_t)
    return np.concatenate(th_all), np.concatenate(ph_all), len(ops)


def average_domains(
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    intensity: np.ndarray,
    rotations_deg: Sequence[float] = (0.0,),
    mirrors_deg: Sequence[float] = (),
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Incoherently average angle-space intensity over rotational & mirror surface domains."""
    th = np.asarray(theta_deg, dtype=np.float64)
    ph = np.asarray(phi_deg, dtype=np.float64)
    inten = np.asarray(intensity, dtype=np.float64)
    orig_shape = inten.shape
    th_f, ph_f, i_f = th.ravel(), ph.ravel() % 360.0, inten.ravel()
    if not (th_f.size == ph_f.size == i_f.size):
        raise ValueError("theta_deg, phi_deg, and intensity must have equal element count")

    ops = _domain_transform_list(rotations_deg, mirrors_deg)
    if weights is None:
        w = np.full(len(ops), 1.0 / len(ops), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        w = w_arr / np.sum(w_arr)

    th_keys = np.round(th_f, 5)
    out = np.zeros_like(i_f)
    for tk in np.unique(th_keys):
        idx_ring = np.where(th_keys == tk)[0]
        if abs(float(tk)) <= 1e-4:
            out[idx_ring] = i_f[idx_ring]
            continue
        if idx_ring.size == 1:
            if len(ops) == 1 and not ops[0][1] and abs(ops[0][0] % 360.0) < 1e-9:
                out[idx_ring] = i_f[idx_ring]
                continue
            raise ValueError(f"Cannot average domains at theta={tk} deg with only 1 phi point")

        phi_r = ph_f[idx_ring]
        val_r = i_f[idx_ring]
        order = np.argsort(phi_r)
        phi_s, val_s = phi_r[order], val_r[order]
        uniq_mask = np.concatenate([[True], np.diff(phi_s) > 1e-7])
        phi_s, val_s = phi_s[uniq_mask], val_s[uniq_mask]
        phi_ext = np.concatenate([[phi_s[-1] - 360.0], phi_s, [phi_s[0] + 360.0]])
        val_ext = np.concatenate([[val_s[-1]], val_s, [val_s[0]]])

        acc = np.zeros(idx_ring.size, dtype=np.float64)
        for wt, (rot, is_mir, m_phi) in zip(w, ops):
            phi_q = (phi_r - rot) % 360.0
            if is_mir:
                phi_q = (2.0 * m_phi - phi_q) % 360.0
            acc += wt * np.interp(phi_q, phi_ext, val_ext)
        out[idx_ring] = acc

    return out.reshape(orig_shape)


__all__ = [
    "DIRTY_NONE",
    "DIRTY_POSITIONS",
    "DIRTY_TMATRIX",
    "DIRTY_PROPAGATOR",
    "DIRTY_ALL",
    "Species",
    "Emitter",
    "EmitterGroup",
    "Cluster",
    "Structure",
    "element_info",
    "parse_core_level",
    "build_surface_cluster",
    "cu_111",
    "cu_001",
    "ag_111",
    "w_110",
    "si_001",
    "mgo_001",
    "expand_domain_angles",
    "average_domains",
]
