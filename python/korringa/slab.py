"""Physics-aware slab carving, IMFP cluster sizing, multi-depth emitters, and domain symmetries.

Provides automated escape-cone cluster generation and multi-depth emitter discovery for
photoelectron diffraction (PED / XPD / PhD) in `korringa`:
  - TPP-2M universal inelastic mean free path lambda_IMFP(E_k) sizing:
      S. Tanuma, C. J. Powell, and D. R. Penn, Surf. Interface Anal. 21, 165 (1994).
  - Paraboloid & hemispherical escape-cone carving parameterized by kinetic energy,
    maximum emission angle theta_max, IMFP depth cutoff (~3 lambda_IMFP), and curvature:
      F. J. Garcia de Abajo, M. A. Van Hove, and C. S. Fadley, Phys. Rev. B 63, 075404 (2001).
  - Automatic multi-depth emitter selection with exponential IMFP attenuation weights
    for single-pass Lorentz-reciprocity PED calculations:
      A. P. Kaduwela, H. Xiao, S. Thevuthasan, C. S. Fadley, and M. A. Van Hove (EDAC / MSCD).
  - Exact 3x3 orthogonal surface-symmetry domain matrix generators (C3v, C4v, Si(001)-(2x1))
    matching `korringa::apply_symmetry_domain_average`.

Runtime dependencies: strictly Python 3.14 stdlib + NumPy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import inspect
import itertools
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .config import FmmConfig, PostConfig, PotentialConfig, PropagatorConfig, SolverConfig
from .crystal import (
    Cluster,
    Emitter,
    EmitterGroup,
    Structure,
    _carve_mask,
    build_surface_cluster,
    element_info,
)
from .dft_io import DftGrid, read_cube, read_vasp_locpot
from . import metrics


# Common solid parameters (rho in g/cm^3, M in g/mol, N_v valence e- / formula, E_g in eV)
# for TPP-2M IMFP estimates (Tanuma, Powell, Penn, Surf. Interface Anal. 21, 165 (1994)).
_TPP2M_TABLE: Dict[str, Tuple[float, float, float, float]] = {
    "C": (2.267, 12.011, 4.0, 0.0),
    "Si": (2.329, 28.085, 4.0, 1.12),
    "Al": (2.700, 26.982, 3.0, 0.0),
    "Fe": (7.874, 55.845, 8.0, 0.0),
    "Ni": (8.908, 58.693, 10.0, 0.0),
    "Cu": (8.960, 63.546, 11.0, 0.0),
    "Ag": (10.490, 107.868, 11.0, 0.0),
    "Au": (19.300, 196.967, 11.0, 0.0),
    "Pt": (21.450, 195.084, 10.0, 0.0),
    "W": (19.250, 183.840, 6.0, 0.0),
    "Mo": (10.280, 95.950, 6.0, 0.0),
    "Ti": (4.506, 47.867, 4.0, 0.0),
    "MgO": (3.580, 40.304, 8.0, 7.8),
    "Al2O3": (3.987, 101.961, 24.0, 8.8),
    "GaAs": (5.317, 144.645, 8.0, 1.42),
    "SiO2": (2.648, 60.084, 16.0, 9.0),
    "TiO2": (4.230, 79.866, 16.0, 3.05),
    "NaCl": (2.165, 58.443, 8.0, 8.5),
}


def tpp2m_imfp_A(
    kinetic_energy_eV: float,
    rho_g_cm3: Optional[float] = None,
    molar_mass: Optional[float] = None,
    n_valence: Optional[float] = None,
    band_gap_eV: float = 0.0,
    material: Union[str, Sequence[str]] = "Cu",
) -> float:
    """Estimate electron inelastic mean free path lambda(E) [Angstrom] via TPP-2M (1994).

    Implements Tanuma-Powell-Penn (TPP-2M) equations (valid smoothly from ~50 eV to 2000 eV,
    with low-energy universal-curve safeguard below 50 eV):
        E_p = 28.816 * sqrt(N_v * rho / M)  [eV]
        lambda = E / [E_p^2 * (beta * ln(gamma * E) - C / E + D / E^2)]
    """
    E = float(kinetic_energy_eV)
    if E <= 0.0:
        raise ValueError(f"kinetic_energy_eV must be > 0, got {E}")

    key = material if isinstance(material, str) else "".join(str(x) for x in material)
    if key in _TPP2M_TABLE and (rho_g_cm3 is None or molar_mass is None or n_valence is None):
        t_rho, t_M, t_Nv, t_Eg = _TPP2M_TABLE[key]
        rho = t_rho if rho_g_cm3 is None else float(rho_g_cm3)
        M = t_M if molar_mass is None else float(molar_mass)
        Nv = t_Nv if n_valence is None else float(n_valence)
        Eg = t_Eg if band_gap_eV == 0.0 else float(band_gap_eV)
    else:
        syms = [material] if isinstance(material, str) else list(material)
        masses = []
        vols = []
        nvs = []
        for sym in syms:
            z, _, mass_amu, r_cov, _, _ = element_info(sym)
            masses.append(mass_amu)
            vols.append((4.0 / 3.0) * math.pi * max(r_cov, 0.8) ** 3)
            # Valence count heuristic for arbitrary elements
            if z <= 2:
                nv = float(z)
            elif z <= 10:
                nv = float(z - 2)
            elif z <= 18:
                nv = float(z - 10)
            else:
                nv = float(min(12, max(2, z % 18)))
            nvs.append(nv)
        M = float(sum(masses) if molar_mass is None else molar_mass)
        # Convert average atomic volume [A^3] -> g/cm^3 (~1.66054 * sum(M)/sum(V))
        rho_est = 1.660539 * M / max(sum(vols), 1.0)
        rho = rho_est if rho_g_cm3 is None else float(rho_g_cm3)
        Nv = float(sum(nvs) if n_valence is None else n_valence)
        Eg = float(band_gap_eV)

    U = Nv * rho / max(M, 1e-6)
    Ep = 28.816 * math.sqrt(max(U, 1e-6))
    beta = -0.10 + 0.944 / math.sqrt(Ep * Ep + Eg * Eg) + 0.069 * (rho**0.1)
    gamma = 0.191 * (rho**-0.50)
    C = 1.97 - 0.91 * U
    D = 53.4 - 20.8 * U

    # Standard TPP-2M holds for E >= ~50 eV; at very low E, Seah-Dench / Bethe minimum rises gently.
    def _eval_tpp2m(en: float) -> float:
        denom = (Ep * Ep) * (beta * math.log(max(gamma * en, 1.05)) - C / en + D / (en * en))
        return max(en / max(denom, 1e-3), 3.0)

    if E >= 45.0:
        return float(_eval_tpp2m(E))
    lam_45 = _eval_tpp2m(45.0)
    return float(max(lam_45, lam_45 * math.sqrt(45.0 / max(E, 5.0))))


@dataclass
class SlabDimensions:
    """Recommended physical escape-cone dimensions for parabolic or hemispherical slab carving."""

    kinetic_energy_eV: float
    imfp_A: float
    depth_A: float
    radius_A: float
    shape: str = "paraboloid"
    paraboloid_curvature: float = 1.0
    theta_max_deg: float = 75.0
    n_imfp_depth: float = 3.0


def recommend_cluster_dimensions(
    kinetic_energy_eV: float,
    theta_max_deg: float = 75.0,
    n_imfp_depth: float = 3.0,
    n_imfp_lateral: float = 1.25,
    shape: str = "paraboloid",
    paraboloid_curvature: float = 1.0,
    material: Union[str, Sequence[str]] = "Cu",
    min_radius_A: float = 6.0,
    min_depth_A: float = 4.5,
    max_radius_A: float = 30.0,
    max_depth_A: float = 22.0,
) -> SlabDimensions:
    """Compute physical cluster depth & lateral radius from kinetic energy E_k and theta_max.

    Depth cutoff scales with n_imfp_depth * lambda_IMFP(E_k) (default 3*lambda where exp(-3) ~ 5%).
    Lateral escape-cone radius satisfies:
        R >= D * tan(min(theta_max, 80 deg)) + n_imfp_lateral * lambda_IMFP(E_k)
    clamped safely to [min_radius_A, max_radius_A] so finite clusters capture multiple-scattering
    chains along grazing exit directions without exploding in volume.
    """
    lam = tpp2m_imfp_A(kinetic_energy_eV, material=material)
    depth = min(max(float(n_imfp_depth) * lam, float(min_depth_A)), float(max_depth_A))
    th_eff = math.radians(min(max(float(theta_max_deg), 0.0), 80.0))
    # Lateral reach for near-surface forward-focusing chains + deeper exit cones
    raw_rad = max(
        0.55 * depth * math.tan(th_eff) + float(n_imfp_lateral) * lam,
        2.2 * lam,
    )
    radius = min(max(raw_rad, float(min_radius_A)), float(max_radius_A))
    return SlabDimensions(
        kinetic_energy_eV=float(kinetic_energy_eV),
        imfp_A=float(lam),
        depth_A=float(depth),
        radius_A=float(radius),
        shape=str(shape),
        paraboloid_curvature=float(paraboloid_curvature),
        theta_max_deg=float(theta_max_deg),
        n_imfp_depth=float(n_imfp_depth),
    )


_PRESET_REGEX = re.compile(r"^([A-Za-z0-9]+)\((\d),(\d),(\d)\)$|^([A-Za-z0-9]+)\((\d)(\d)(\d)\)$")


def _load_structure_or_dft(
    source: Union[
        Structure, DftGrid, Cluster, str, Path, Tuple[str, Union[str, Sequence[str]], Tuple[int, int, int]]
    ],
    dft: Optional[DftGrid] = None,
) -> Tuple[Structure, Optional[DftGrid], Dict[str, Any]]:
    """Normalize arbitrary slab input (Structure, DftGrid, POSCAR/CONTCAR/CIF/XYZ/.cube, preset) into Structure."""
    meta: Dict[str, Any] = {}
    if isinstance(source, DftGrid):
        if source.positions_A is None or source.z_atomic is None:
            raise ValueError(
                "DftGrid has no embedded atomic coordinates; pass `Structure` or load via read_cube/read_vasp_locpot"
            )
        syms = [element_info(int(z))[1] for z in source.z_atomic]
        pbc = (True, True, False)
        st = Structure(
            source.positions_A,
            syms,
            cell=source.cell_A,
            pbc=pbc,
            metadata={"V0_eV": float(source.v0_eV or 10.0)},
        )
        return st, source, meta

    if isinstance(source, Cluster):
        st = Structure(source.positions, source.symbols, metadata={**source.metadata, "V0_eV": source.V0_eV})
        return st, dft, meta

    if isinstance(source, Structure):
        return source, dft, meta

    if isinstance(source, tuple) and len(source) == 3:
        st_type, sp, hkl = source
        meta["preset"] = (st_type, sp, tuple(int(x) for x in hkl))
        # Build oversized slab Structure via build_surface_cluster as seed when preset tuple is passed
        return Structure(np.zeros((0, 3)), []), dft, meta

    if isinstance(source, (str, Path)):
        s = str(source).strip()
        # Preset string such as "Cu(111)", "W(110)", "MgO(001)"
        m = _PRESET_REGEX.match(s)
        if m and not Path(s).exists():
            if m.group(1) is not None:
                mat = m.group(1)
                hkl = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
            else:
                mat = m.group(5)
                hkl = (int(m.group(6)), int(m.group(7)), int(m.group(8)))
            preset_map = {
                "Cu": ("fcc", "Cu"),
                "Ag": ("fcc", "Ag"),
                "Au": ("fcc", "Au"),
                "Ni": ("fcc", "Ni"),
                "Al": ("fcc", "Al"),
                "Pt": ("fcc", "Pt"),
                "W": ("bcc", "W"),
                "Fe": ("bcc", "Fe"),
                "Mo": ("bcc", "Mo"),
                "Si": ("diamond", "Si"),
                "Ge": ("diamond", "Ge"),
                "MgO": ("rocksalt", ("Mg", "O")),
                "NaCl": ("rocksalt", ("Na", "Cl")),
            }
            if mat not in preset_map:
                raise ValueError(f"Unknown crystal surface preset {s!r}")
            st_type, sp = preset_map[mat]
            meta["preset"] = (st_type, sp, hkl)
            return Structure(np.zeros((0, 3)), []), dft, meta

        p = Path(s)
        name_u = p.name.upper()
        suf = p.suffix.lower()
        if suf in (".cube", ".cub"):
            g = read_cube(p)
            return _load_structure_or_dft(g, dft=g)
        if "LOCPOT" in name_u or "CHGCAR" in name_u:
            g = read_vasp_locpot(p)
            return _load_structure_or_dft(g, dft=g)
        if suf == ".cif":
            return Structure.from_cif(p), dft, meta
        if suf in (".xyz", ".extxyz"):
            return Structure.from_xyz(p), dft, meta
        if "POSCAR" in name_u or "CONTCAR" in name_u or suf == ".vasp":
            return Structure.from_poscar(p), dft, meta
        # Try text dispatch when raw contents are passed directly
        if "\n" in s:
            if "_cell_length_a" in s:
                return Structure.from_cif(s), dft, meta
            first = s.lstrip().splitlines()[0].strip()
            if first.isdigit():
                return Structure.from_xyz(s), dft, meta
            return Structure.from_poscar(s), dft, meta
        raise ValueError(f"Cannot infer structure file format for {source!r}")

    raise TypeError(f"Unsupported slab source type {type(source).__name__}")


def discover_depth_emitters(
    cluster: Cluster,
    emitter_symbol: Optional[str] = None,
    core_level: str = "3p",
    imfp_A: Optional[float] = None,
    kinetic_energy_eV: float = 500.0,
    max_depth_imfp: float = 3.0,
    theta_attenuation_deg: float = 0.0,
    mode: str = "layer_representatives",
    lateral_aperture_A: Optional[float] = None,
    z_tol: float = 0.08,
    screening: str = "neutral",
) -> Tuple[Emitter, List[EmitterGroup]]:
    """Automatically discover sub-surface emitter atoms down to 3*lambda_IMFP with IMFP weights.

    Parameters
    ----------
    cluster : Cluster
        Finite carved cluster oriented with outward surface normal +z.
    emitter_symbol : str, optional
        Chemical symbol of emitting element; defaults to cluster emitter's symbol.
    imfp_A : float, optional
        Override IMFP [Angstrom]; if None, estimated via TPP-2M at `kinetic_energy_eV`.
    max_depth_imfp : float
        Maximum emitter depth measured in multiples of `imfp_A` below `cluster.z_surf`.
    theta_attenuation_deg : float
        Nominal polar angle for Beer-Lambert escape factor exp(-depth / (lambda * cos(theta))).
    mode : {"layer_representatives", "all_within_depth"}
        - "layer_representatives": picks the central (smallest x^2+y^2 relative to cluster top center)
          atom in each distinct z-layer down to max_depth_imfp * lambda_IMFP; ideal for clean
          periodic slabs where in-plane translation invariance makes layer atoms equivalent.
        - "all_within_depth": selects every matching atom down to max_depth_imfp * lambda_IMFP
          (optionally inside `lateral_aperture_A`), weighted individually by exp(-depth / lambda_eff).

    Returns
    -------
    (Emitter, List[EmitterGroup])
        Populated `Emitter` with `emitter_indices` & normalized `emitter_weights` ready for
        single-pass Lorentz-reciprocity (`Formulation.Reciprocity`), plus grouped layer metadata.
    """
    sym = (
        cluster.symbols[cluster.emitter_index] if emitter_symbol is None else element_info(emitter_symbol)[1]
    )
    lam = float(tpp2m_imfp_A(kinetic_energy_eV, material=sym) if imfp_A is None else imfp_A)
    max_depth_A = max(0.5, float(max_depth_imfp) * lam)
    lam_eff = lam * max(math.cos(math.radians(float(theta_attenuation_deg))), 0.15)

    groups = cluster.group_emitters_by_layer(symbol=sym, z_tol=z_tol)
    if not groups:
        raise ValueError(f"No candidate emitters found for symbol={sym!r}")

    z_surf = float(cluster.z_surf)
    selected_groups = [g for g in groups if (z_surf - g.z_A) <= max_depth_A + z_tol]
    if not selected_groups:
        selected_groups = [groups[0]]

    # Use top emitter/cluster XY center as lateral reference so representatives sit deep inside the cone
    ref_xy = cluster.positions[cluster.emitter_index, :2]

    indices: List[int] = []
    raw_weights: List[float] = []
    updated_groups: List[EmitterGroup] = []

    mode_l = mode.lower().strip()
    if mode_l == "layer_representatives":
        for g in selected_groups:
            xy_dist = np.hypot(
                cluster.positions[g.atom_indices, 0] - ref_xy[0],
                cluster.positions[g.atom_indices, 1] - ref_xy[1],
            )
            rep_local = int(np.argmin(xy_dist))
            rep_idx = int(g.atom_indices[rep_local])
            depth_i = max(0.0, z_surf - float(cluster.positions[rep_idx, 2]))
            w_i = math.exp(-depth_i / max(lam_eff, 1e-6))
            indices.append(rep_idx)
            raw_weights.append(w_i)
            updated_groups.append(
                EmitterGroup(
                    layer_index=g.layer_index,
                    z_A=g.z_A,
                    representative_index=rep_idx,
                    atom_indices=g.atom_indices,
                    weight=w_i,
                    symbol=g.symbol,
                )
            )
    elif mode_l == "all_within_depth":
        for g in selected_groups:
            g_indices: List[int] = []
            for idx in g.atom_indices:
                idx_i = int(idx)
                if lateral_aperture_A is not None:
                    r_xy = float(np.hypot(*(cluster.positions[idx_i, :2] - ref_xy)))
                    if r_xy > float(lateral_aperture_A) + 1e-6:
                        continue
                depth_i = max(0.0, z_surf - float(cluster.positions[idx_i, 2]))
                w_i = math.exp(-depth_i / max(lam_eff, 1e-6))
                indices.append(idx_i)
                raw_weights.append(w_i)
                g_indices.append(idx_i)
            if g_indices:
                updated_groups.append(
                    EmitterGroup(
                        layer_index=g.layer_index,
                        z_A=g.z_A,
                        representative_index=g_indices[0],
                        atom_indices=np.asarray(g_indices, dtype=np.int32),
                        weight=float(
                            sum(
                                math.exp(-max(0.0, z_surf - cluster.positions[i, 2]) / max(lam_eff, 1e-6))
                                for i in g_indices
                            )
                        ),
                        symbol=g.symbol,
                    )
                )
    else:
        raise ValueError(f"Unknown emitter discovery mode {mode!r}")

    if not indices:
        raise ValueError("No emitter indices remained after depth/aperture filtering")

    w_sum = sum(raw_weights)
    norm_weights = [float(w / w_sum) for w in raw_weights]
    for g in updated_groups:
        g.weight = float(g.weight / w_sum)

    em = Emitter.from_core_level(
        core_level=core_level,
        atom_index=indices[0],
        screening=screening,
        emitter_indices=indices,
        emitter_weights=norm_weights,
    )
    return em, updated_groups


class SlabCarver:
    """Physics-aware slab builder/carver supporting DFT grids, POSCAR/CIF/XYZ, and crystal presets."""

    def __init__(
        self,
        kinetic_energy_eV: float = 500.0,
        theta_max_deg: float = 75.0,
        shape: str = "paraboloid",
        paraboloid_curvature: float = 1.0,
        n_imfp_depth: float = 3.0,
        radius_A: Optional[float] = None,
        depth_A: Optional[float] = None,
        l_max: int = 10,
        temperature_K: float = 300.0,
        emitter_mode: str = "layer_representatives",
        z_tol: float = 0.08,
        z_surf: Optional[float] = None,
    ) -> None:
        self.kinetic_energy_eV = float(kinetic_energy_eV)
        self.theta_max_deg = float(theta_max_deg)
        self.shape = str(shape)
        self.paraboloid_curvature = float(paraboloid_curvature)
        self.n_imfp_depth = float(n_imfp_depth)
        self.radius_A = None if radius_A is None else float(radius_A)
        self.depth_A = None if depth_A is None else float(depth_A)
        self.l_max = int(l_max)
        self.temperature_K = float(temperature_K)
        self.emitter_mode = str(emitter_mode)
        self.z_tol = float(z_tol)
        self.z_surf = None if z_surf is None else float(z_surf)
        self.last_dimensions: Optional[SlabDimensions] = None
        self.last_emitter_groups: List[EmitterGroup] = []

    def carve(
        self,
        source: Union[Structure, DftGrid, Cluster, str, Path, Tuple[str, Any, Tuple[int, int, int]]],
        emitter_symbol: Optional[str] = None,
        core_level: str = "3p",
        emitter_depth_layers: int = 0,
        screening: str = "neutral",
        dft: Optional[DftGrid] = None,
        V0_eV: Optional[float] = None,
        z_surf: Optional[float] = None,
    ) -> Cluster:
        """Carve a finite parabolic or hemispherical cluster with automatic multi-depth emitters."""
        struct, dft_loaded, meta = _load_structure_or_dft(source, dft=dft)
        z_surf_use = self.z_surf if z_surf is None else float(z_surf)
        mat_key: Union[str, Sequence[str]]
        if "preset" in meta:
            _, sp, _ = meta["preset"]
            mat_key = sp
        else:
            mat_key = emitter_symbol or (struct.symbols[0] if struct.symbols else "Cu")

        dims = recommend_cluster_dimensions(
            self.kinetic_energy_eV,
            theta_max_deg=self.theta_max_deg,
            n_imfp_depth=self.n_imfp_depth,
            shape=self.shape,
            paraboloid_curvature=self.paraboloid_curvature,
            material=mat_key,
        )
        if self.radius_A is not None:
            dims.radius_A = float(self.radius_A)
        if self.depth_A is not None:
            dims.depth_A = float(self.depth_A)
        self.last_dimensions = dims

        if "preset" in meta:
            st_type, sp, hkl = meta["preset"]
            cluster = build_surface_cluster(
                structure_type=st_type,
                species=sp,
                hkl=hkl,
                radius=dims.radius_A,
                depth=dims.depth_A,
                shape=dims.shape,
                paraboloid_curvature=dims.paraboloid_curvature,
                emitter_symbol=emitter_symbol,
                emitter_depth_layers=emitter_depth_layers,
                core_level=core_level,
                l_max=self.l_max,
                V0_eV=10.0 if V0_eV is None else float(V0_eV),
                temperature_K=self.temperature_K,
            )
        else:
            # Repeat laterally if periodic slab cell is attached, then carve around chosen emitter layer
            v0_use = (
                float(V0_eV)
                if V0_eV is not None
                else float(
                    dft_loaded.v0_eV
                    if (dft_loaded is not None and dft_loaded.v0_eV is not None)
                    else struct.metadata.get("V0_eV", 10.0)
                )
            )
            cluster = struct.carve_cluster(
                emitter_symbol=emitter_symbol,
                emitter_depth_layers=emitter_depth_layers,
                shape=dims.shape,
                radius=dims.radius_A,
                depth=dims.depth_A,
                paraboloid_curvature=dims.paraboloid_curvature,
                z_surf=z_surf_use,
                l_max=self.l_max,
                V0_eV=v0_use,
                temperature_K=self.temperature_K,
                core_level=core_level,
                recenter=False,
            )
        if z_surf_use is not None:
            cluster.z_surf = float(z_surf_use)

        # Populate multi-depth emitters down to 3 * lambda_IMFP
        em, groups = discover_depth_emitters(
            cluster,
            emitter_symbol=emitter_symbol,
            core_level=core_level,
            imfp_A=dims.imfp_A,
            kinetic_energy_eV=self.kinetic_energy_eV,
            max_depth_imfp=self.n_imfp_depth,
            mode=self.emitter_mode,
            z_tol=self.z_tol,
            screening=screening,
        )
        cluster.emitter = em
        cluster.emitter_index = em.atom_index
        self.last_emitter_groups = groups
        cluster.metadata["slab_dimensions"] = {
            "imfp_A": dims.imfp_A,
            "depth_A": dims.depth_A,
            "radius_A": dims.radius_A,
            "shape": dims.shape,
            "paraboloid_curvature": dims.paraboloid_curvature,
        }
        cluster.metadata["emitter_depths_A"] = [
            float(cluster.z_surf - cluster.positions[i, 2]) for i in (em.emitter_indices or [em.atom_index])
        ]
        if dft_loaded is not None:
            cluster.metadata["dft_v0_eV"] = float(dft_loaded.v0_eV or cluster.V0_eV)
        return cluster


def carve_slab(
    source: Union[Structure, DftGrid, Cluster, str, Path, Tuple[str, Any, Tuple[int, int, int]]],
    kinetic_energy_eV: float = 500.0,
    emitter_symbol: Optional[str] = None,
    core_level: str = "3p",
    shape: str = "paraboloid",
    radius_A: Optional[float] = None,
    depth_A: Optional[float] = None,
    paraboloid_curvature: float = 1.0,
    theta_max_deg: float = 75.0,
    n_imfp_depth: float = 3.0,
    l_max: int = 10,
    temperature_K: float = 300.0,
    emitter_mode: str = "layer_representatives",
    screening: str = "neutral",
    V0_eV: Optional[float] = None,
    z_surf: Optional[float] = None,
) -> Cluster:
    """One-shot functional helper carving a slab with IMFP sizing and multi-depth emitters."""
    return SlabCarver(
        kinetic_energy_eV=kinetic_energy_eV,
        theta_max_deg=theta_max_deg,
        shape=shape,
        paraboloid_curvature=paraboloid_curvature,
        n_imfp_depth=n_imfp_depth,
        radius_A=radius_A,
        depth_A=depth_A,
        l_max=l_max,
        temperature_K=temperature_K,
        emitter_mode=emitter_mode,
        z_surf=z_surf,
    ).carve(
        source=source,
        emitter_symbol=emitter_symbol,
        core_level=core_level,
        screening=screening,
        V0_eV=V0_eV,
        z_surf=z_surf,
    )


# ---------------------------------------------------------------------------
# 3x3 Orthogonal Surface-Symmetry Domain Matrix Generators (matching C++ post.hpp)
# ---------------------------------------------------------------------------


def _rot_z_3x3(deg: float) -> np.ndarray:
    c = math.cos(math.radians(deg))
    s = math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mirror_azimuth_3x3(alpha_deg: float) -> np.ndarray:
    """In-plane reflection across line at azimuth alpha_deg from +x (leaving z fixed)."""
    c2 = math.cos(2.0 * math.radians(alpha_deg))
    s2 = math.sin(2.0 * math.radians(alpha_deg))
    return np.array([[c2, s2, 0.0], [s2, -c2, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def symmetry_rotations_from_rotations_mirrors(
    rotations_deg: Union[Sequence[float], np.ndarray] = (0.0,),
    mirrors_deg: Union[Sequence[float], np.ndarray] = (),
) -> np.ndarray:
    """Convert angle-space rotation & mirror list to shape (N_dom, 3, 3) orthogonal matrices."""
    mats: List[np.ndarray] = []
    rot_seq = rotations_deg if len(rotations_deg) > 0 else (0.0,)
    for rot in rot_seq:
        mats.append(_rot_z_3x3(float(rot)))
    for m_phi in mirrors_deg:
        mir = _mirror_azimuth_3x3(float(m_phi))
        for rot in rotations_deg or (0.0,):
            mats.append(mir @ _rot_z_3x3(-float(rot)))
    return np.ascontiguousarray(np.stack(mats, axis=0), dtype=np.float64)


def symmetry_rotations_c3v(offset_deg: float = 0.0, include_twin: bool = False) -> np.ndarray:
    """Generate 3x3 O(3) domain matrices for C3v (6 ops; 12 ops if FCC(111) 180-deg twin enabled)."""
    rots = [offset_deg + 120.0 * k for k in range(3)]
    if include_twin:
        rots += [offset_deg + 60.0 + 120.0 * k for k in range(3)]
    mats = [_rot_z_3x3(r) for r in rots]
    # Include the three C3v mirror planes (sigma_v) generated by mirror(offset) * R_z(rot)
    m0 = _mirror_azimuth_3x3(offset_deg)
    for r in rots:
        mats.append(m0 @ _rot_z_3x3(r))
    return np.ascontiguousarray(np.stack(mats, axis=0), dtype=np.float64)


def symmetry_rotations_c4v(offset_deg: float = 0.0) -> np.ndarray:
    """Generate the 8 3x3 O(3) domain matrices of point group C4v (FCC/BCC(001))."""
    rots = [offset_deg + 90.0 * k for k in range(4)]
    mats = [_rot_z_3x3(r) for r in rots]
    m0 = _mirror_azimuth_3x3(offset_deg)
    for r in rots:
        mats.append(m0 @ _rot_z_3x3(r))
    return np.ascontiguousarray(np.stack(mats, axis=0), dtype=np.float64)


def symmetry_rotations_c2v(offset_deg: float = 0.0) -> np.ndarray:
    """Generate the 4 3x3 O(3) domain matrices of point group C2v (e.g. BCC(110))."""
    rots = [offset_deg, offset_deg + 180.0]
    mats = [_rot_z_3x3(r) for r in rots]
    m0 = _mirror_azimuth_3x3(offset_deg)
    for r in rots:
        mats.append(m0 @ _rot_z_3x3(r))
    return np.ascontiguousarray(np.stack(mats, axis=0), dtype=np.float64)


def symmetry_rotations_si001_2x1(terrace_mode: str = "two_domain", offset_deg: float = 0.0) -> np.ndarray:
    """Generate Si(001)-(2x1)/(1x2) orthogonal terrace domain matrices.

    Modes:
      - "two_domain": 2 pure 90-degree rotational terrace domains {R_z(0), R_z(90)}.
      - "c2v_twinned": all 8 matrices combining C2v mirror symmetry within each 90-deg terrace (= C4v).
    """
    m = terrace_mode.lower().strip()
    if m == "two_domain":
        return np.ascontiguousarray(
            np.stack([_rot_z_3x3(offset_deg), _rot_z_3x3(offset_deg + 90.0)], axis=0),
            dtype=np.float64,
        )
    if m == "c2v_twinned":
        return symmetry_rotations_c4v(offset_deg=offset_deg)
    raise ValueError(f"Unknown Si(001) terrace_mode {terrace_mode!r}")


def domain_matrices(symmetry: str, offset_deg: float = 0.0, **kwargs: Any) -> np.ndarray:
    """Look up 3x3 domain matrix stack by symmetry label ('C3v', 'C4v', 'C2v', 'Si(001)-2x1')."""
    s = symmetry.lower().strip().replace(" ", "").replace("_", "-")
    if s in ("c3v", "fcc111"):
        return symmetry_rotations_c3v(offset_deg=offset_deg, **kwargs)
    if s in ("c3v-twin", "c6v", "fcc111-twin"):
        return symmetry_rotations_c3v(offset_deg=offset_deg, include_twin=True)
    if s in ("c4v", "fcc001", "rocksalt001"):
        return symmetry_rotations_c4v(offset_deg=offset_deg)
    if s in ("c2v", "bcc110"):
        return symmetry_rotations_c2v(offset_deg=offset_deg)
    if s in ("si001-2x1", "si(001)-2x1", "si001", "2x1"):
        return symmetry_rotations_si001_2x1(offset_deg=offset_deg, **kwargs)
    raise ValueError(f"Unknown surface symmetry preset {symmetry!r}")


def apply_domain_average_python(
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    intensity: np.ndarray,
    domain_rotations: np.ndarray,
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Incoherent pure-Python/NumPy domain average over arbitrary 3x3 O(3) domain matrices.

    Maps each detector wavevector direction k_hat(theta, phi) via D @ k_hat for every
    orthogonal 3x3 matrix D in `domain_rotations`, linearly interpolating on periodic azimuth rings
    (consistent with C++ `korringa::apply_symmetry_domain_average`).
    """
    th = np.asarray(theta_deg, dtype=np.float64)
    ph = np.asarray(phi_deg, dtype=np.float64)
    inten = np.asarray(intensity, dtype=np.float64)
    mats = np.asarray(domain_rotations, dtype=np.float64).reshape(-1, 3, 3)
    if mats.shape[0] == 0:
        return inten.copy()

    w = (
        np.full(mats.shape[0], 1.0 / mats.shape[0], dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    w = w / np.sum(w)

    # Validate orthogonality strictly so invalid matrices fail loudly
    for d in range(mats.shape[0]):
        if np.max(np.abs(mats[d].T @ mats[d] - np.eye(3))) > 1e-6:
            raise ValueError(f"domain_rotations[{d}] is not an orthogonal 3x3 matrix")

    if weights is None and len(mats) == 1 and np.allclose(mats[0], np.eye(3), atol=1e-6):
        return inten.copy()

    orig_shape = inten.shape
    th_f, ph_f, i_f = th.ravel(), ph.ravel() % 360.0, inten.ravel()
    th_keys = np.round(th_f, 5)
    out = np.zeros_like(i_f)
    sin_th = np.sin(np.radians(th_f))
    cos_th = np.cos(np.radians(th_f))
    phi_r = np.radians(ph_f)
    k_vecs = np.column_stack([sin_th * np.cos(phi_r), sin_th * np.sin(phi_r), cos_th])

    for tk in np.unique(th_keys):
        idx_ring = np.where(th_keys == tk)[0]
        if abs(float(tk)) <= 1e-4:
            out[idx_ring] = i_f[idx_ring]
            continue
        if idx_ring.size == 1:
            if mats.shape[0] == 1 and np.allclose(mats[0], np.eye(3), atol=1e-6):
                out[idx_ring] = i_f[idx_ring]
                continue
            raise ValueError(f"Cannot average domains at theta={tk} deg with only 1 phi point")

        phi_ring = ph_f[idx_ring]
        val_ring = i_f[idx_ring]
        order = np.argsort(phi_ring)
        phi_s, val_s = phi_ring[order], val_ring[order]
        uniq = np.concatenate([[True], np.diff(phi_s) > 1e-7])
        phi_s, val_s = phi_s[uniq], val_s[uniq]
        phi_ext = np.concatenate([[phi_s[-1] - 360.0], phi_s, [phi_s[0] + 360.0]])
        val_ext = np.concatenate([[val_s[-1]], val_s, [val_s[0]]])

        acc = np.zeros(idx_ring.size, dtype=np.float64)
        k_ring = k_vecs[idx_ring]
        for d in range(mats.shape[0]):
            k_rot = k_ring @ mats[d].T
            ph_q = np.degrees(np.arctan2(k_rot[:, 1], k_rot[:, 0])) % 360.0
            acc += w[d] * np.interp(ph_q, phi_ext, val_ext)
        out[idx_ring] = acc

    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Fixed-z_surf Optical Slab Convergence Protocol
# ---------------------------------------------------------------------------

_SNAKE_SURFACE_PRESETS: Dict[str, Tuple[str, Union[str, Sequence[str]], Tuple[int, int, int], str, float]] = {
    "cu_111": ("fcc", "Cu", (1, 1, 1), "3p", 10.5),
    "cu_001": ("fcc", "Cu", (0, 0, 1), "3p", 10.5),
    "ag_111": ("fcc", "Ag", (1, 1, 1), "3d", 10.5),
    "w_110": ("bcc", "W", (1, 1, 0), "4f", 12.0),
    "si_001": ("diamond", "Si", (0, 0, 1), "2p", 10.0),
    "mgo_001": ("rocksalt", ("Mg", "O"), (0, 0, 1), "1s", 11.0),
}


@dataclass
class SlabConvergenceStep:
    """Single step in a fixed-``z_surf`` optical slab convergence sweep."""

    radius_A: float
    depth_A: float
    l_max: int
    n_atoms: int
    z_surf_A: float
    rp_vs_ref: float
    rp_vs_prev: Optional[float]
    max_rel_diff: float
    max_rel_diff_vs_prev: Optional[float]
    converged: bool
    intensity: np.ndarray = field(repr=False)
    chi: Optional[np.ndarray] = field(default=None, repr=False)
    solve_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self, include_arrays: bool = False) -> Dict[str, Any]:
        """Serialize this step to a JSON-safe dictionary."""
        d: Dict[str, Any] = {
            "radius_A": float(self.radius_A),
            "depth_A": float(self.depth_A),
            "l_max": int(self.l_max),
            "n_atoms": int(self.n_atoms),
            "z_surf_A": float(self.z_surf_A),
            "rp_vs_ref": float(self.rp_vs_ref),
            "rp_vs_prev": None if self.rp_vs_prev is None else float(self.rp_vs_prev),
            "max_rel_diff": float(self.max_rel_diff),
            "max_rel_diff_vs_prev": (
                None if self.max_rel_diff_vs_prev is None else float(self.max_rel_diff_vs_prev)
            ),
            "converged": bool(self.converged),
            "solve_ms": float(self.solve_ms),
            "total_ms": float(self.total_ms),
        }
        if include_arrays:
            d["intensity"] = np.asarray(self.intensity, dtype=np.float64).tolist()
            if self.chi is not None:
                d["chi"] = np.asarray(self.chi, dtype=np.float64).tolist()
        return d


@dataclass
class SlabConvergenceResult:
    """Result container for a fixed-``z_surf`` optical slab convergence study."""

    steps: List[SlabConvergenceStep]
    z_surf_A: float
    ke_eV: float
    theta_deg: np.ndarray
    phi_deg: np.ndarray
    r_factor_vi: float
    tol_rp: float
    converged: bool
    reference_step: SlabConvergenceStep
    recommended_step: SlabConvergenceStep

    def summary(self) -> str:
        """Return a formatted human-readable convergence table."""
        lines = [
            (
                f"Slab Convergence (fixed z_surf_A={self.z_surf_A:.6f} A, "
                f"ke_eV={self.ke_eV:.2f}, V_i={self.r_factor_vi:.2f}, "
                f"tol_rp={self.tol_rp:.4f}, converged={self.converged})"
            ),
            (
                f"Reference: r={self.reference_step.radius_A:.2f} A, "
                f"d={self.reference_step.depth_A:.2f} A, l_max={self.reference_step.l_max} "
                f"(N_at={self.reference_step.n_atoms})"
            ),
            (
                f"Recommended: r={self.recommended_step.radius_A:.2f} A, "
                f"d={self.recommended_step.depth_A:.2f} A, l_max={self.recommended_step.l_max} "
                f"(N_at={self.recommended_step.n_atoms}, R_P={self.recommended_step.rp_vs_ref:.5f})"
            ),
            "  r_A     d_A   l_max  n_at    z_surf_A    rp_vs_ref   rp_vs_prev  max_rel_diff  conv",
        ]
        for s in self.steps:
            prev_str = "       -  " if s.rp_vs_prev is None else f"{s.rp_vs_prev:10.6f}"
            lines.append(
                f"{s.radius_A:6.2f}  {s.depth_A:6.2f}  {s.l_max:5d}  {s.n_atoms:4d}  "
                f"{s.z_surf_A:10.6f}  {s.rp_vs_ref:10.6f}  {prev_str}  "
                f"{s.max_rel_diff:12.6e}  {str(s.converged):<5s}"
            )
        return "\n".join(lines)

    def to_dict(self, include_arrays: bool = False) -> Dict[str, Any]:
        """Serialize the convergence report to a JSON-safe dictionary."""
        d: Dict[str, Any] = {
            "z_surf_A": float(self.z_surf_A),
            "ke_eV": float(self.ke_eV),
            "r_factor_vi": float(self.r_factor_vi),
            "tol_rp": float(self.tol_rp),
            "converged": bool(self.converged),
            "n_steps": len(self.steps),
            "reference_step": self.reference_step.to_dict(include_arrays=include_arrays),
            "recommended_step": self.recommended_step.to_dict(include_arrays=include_arrays),
            "steps": [s.to_dict(include_arrays=include_arrays) for s in self.steps],
        }
        if include_arrays:
            d["theta_deg"] = np.asarray(self.theta_deg, dtype=np.float64).tolist()
            d["phi_deg"] = np.asarray(self.phi_deg, dtype=np.float64).tolist()
        return d


def _validate_positive_float_seq(seq: Sequence[float], name: str) -> List[float]:
    if isinstance(seq, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of positive finite floats, got {seq!r}")
    vals = list(seq)
    if not vals:
        raise ValueError(f"{name} cannot be empty")
    out: List[float] = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} entries must be real numbers, got {v!r}")
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"{name} entries must be finite and > 0, got {v!r}")
        out.append(fv)
    return sorted(set(out))


def _validate_nonneg_int_seq(seq: Sequence[int], name: str) -> List[int]:
    if isinstance(seq, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of non-negative ints, got {seq!r}")
    vals = list(seq)
    if not vals:
        raise ValueError(f"{name} cannot be empty")
    out: List[int] = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} entries must be integers, got {v!r}")
        iv = int(v)
        if iv < 0:
            raise ValueError(f"{name} entries must be >= 0, got {iv}")
        out.append(iv)
    return sorted(set(out))


def _call_surface_builder(
    builder: Callable[..., Cluster],
    radius_A: float,
    depth_A: float,
    l_max: int,
    z_surf_A: Optional[float],
) -> Cluster:
    """Invoke a custom ``surface_builder`` supporting common parameter conventions."""
    sig = inspect.signature(builder)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw: Dict[str, Any] = {}
    used_kw = False

    if "radius_A" in params:
        kw["radius_A"] = float(radius_A)
        used_kw = True
    elif "radius" in params:
        kw["radius"] = float(radius_A)
        used_kw = True

    if "depth_A" in params:
        kw["depth_A"] = float(depth_A)
        used_kw = True
    elif "depth" in params:
        kw["depth"] = float(depth_A)
        used_kw = True

    if "l_max" in params:
        kw["l_max"] = int(l_max)
        used_kw = True

    if z_surf_A is not None:
        if "z_surf_A" in params:
            kw["z_surf_A"] = float(z_surf_A)
        elif "z_surf" in params:
            kw["z_surf"] = float(z_surf_A)

    if used_kw or has_var_kw:
        if not kw and has_var_kw:
            kw = {"radius_A": float(radius_A), "depth_A": float(depth_A), "l_max": int(l_max)}
        cl = builder(**kw)
    else:
        pos_params = [
            p
            for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos_params) >= 3:
            cl = builder(float(radius_A), float(depth_A), int(l_max))
        elif len(pos_params) == 2:
            cl = builder(float(radius_A), float(depth_A))
        elif len(pos_params) == 1:
            cl = builder(float(radius_A))
        else:
            cl = builder()

    if not isinstance(cl, Cluster):
        raise TypeError(f"surface_builder must return a Cluster, got {type(cl).__name__}")
    return cl


def _carve_from_cluster_fixed_z(
    base_cluster: Cluster,
    radius_A: float,
    depth_A: float,
    l_max: int,
    fixed_z_surf: float,
    *,
    shape: str,
    paraboloid_curvature: float,
    temperature_K: Optional[float],
    V0_eV: Optional[float],
    multi_depth_emitters: bool,
    kinetic_energy_eV: float,
) -> Cluster:
    """Carve a sub-cluster around ``base_cluster``'s emitter while holding ``z_surf`` fixed."""
    em_idx = int(base_cluster.emitter_index)
    em_pos = base_cluster.positions[em_idx].copy()
    keep = _carve_mask(
        base_cluster.positions,
        em_pos,
        fixed_z_surf,
        shape=shape,
        radius=float(radius_A),
        depth=float(depth_A),
        paraboloid_curvature=float(paraboloid_curvature),
        z_tol=0.02,
    )
    keep[em_idx] = True
    kept_idx = np.where(keep)[0]
    pos_kept = base_cluster.positions[kept_idx].copy()
    syms_kept = [base_cluster.symbols[int(i)] for i in kept_idx]
    new_em_idx = int(np.where(kept_idx == em_idx)[0][0])

    # Map preserved emitter_indices when base_cluster uses multi-emitter ensemble
    old_to_new = {int(old_i): new_i for new_i, old_i in enumerate(kept_idx)}
    base_em = base_cluster.emitter
    em_indices = None
    em_weights = None
    if base_em.emitter_indices is not None:
        pairs: List[Tuple[int, float]] = []
        raw_w = base_em.emitter_weights or [1.0] * len(base_em.emitter_indices)
        for old_i, w_i in zip(base_em.emitter_indices, raw_w):
            if int(old_i) in old_to_new:
                pairs.append((old_to_new[int(old_i)], float(w_i)))
        if pairs:
            w_tot = sum(w for _, w in pairs)
            em_indices = [idx for idx, _ in pairs]
            em_weights = [w / w_tot for _, w in pairs] if w_tot > 0.0 else [1.0 / len(pairs)] * len(pairs)

    emitter_obj = Emitter(
        atom_index=new_em_idx,
        n_core=base_em.n_core,
        l_core=base_em.l_core,
        j_core=base_em.j_core,
        screening=base_em.screening,
        emitter_indices=em_indices,
        emitter_weights=em_weights,
    )
    cl = Cluster(
        positions=pos_kept,
        symbols=syms_kept,
        emitter_index=new_em_idx,
        l_max=int(l_max),
        z_surf=float(fixed_z_surf),
        V0_eV=float(base_cluster.V0_eV if V0_eV is None else V0_eV),
        temperature_K=float(base_cluster.temperature_K if temperature_K is None else temperature_K),
        species=base_cluster.species,
        species_ids=base_cluster.species_ids[kept_idx].copy(),
        emitter=emitter_obj,
        atom_u2_3d_A2=None
        if base_cluster.atom_u2_3d_A2 is None
        else base_cluster.atom_u2_3d_A2[kept_idx].copy(),
        atom_r_mt_A=None if base_cluster.atom_r_mt_A is None else base_cluster.atom_r_mt_A[kept_idx].copy(),
        metadata={
            **base_cluster.metadata,
            "carve_shape": shape,
            "radius_A": float(radius_A),
            "depth_A": float(depth_A),
            "fixed_z_surf_A": float(fixed_z_surf),
        },
        debye_temp_K=base_cluster.debye_temp_K,
    )
    if multi_depth_emitters:
        em, _ = discover_depth_emitters(
            cl,
            emitter_symbol=base_cluster.symbols[em_idx],
            core_level=base_em.core_level,
            kinetic_energy_eV=kinetic_energy_eV,
            screening=base_em.screening,
        )
        cl.emitter = em
        cl.emitter_index = em.atom_index
    return cl


def _max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    a_n = metrics.normalize_intensity(np.asarray(a, dtype=np.float64).ravel(), "mean")
    b_n = metrics.normalize_intensity(np.asarray(b, dtype=np.float64).ravel(), "mean")
    if a_n.size == 0:
        return 0.0
    return float(np.max(np.abs(a_n - b_n)))


def _eval_pendry_rp(
    theta_arr: np.ndarray,
    phi_arr: np.ndarray,
    is_polar_1d: bool,
    is_2d_grid: bool,
    calc_inten: np.ndarray,
    ref_inten: np.ndarray,
    vi: float,
) -> float:
    if is_polar_1d:
        rp_val = metrics.pendry_rp(
            theta_arr.ravel(),
            calc_inten.ravel(),
            ref_inten.ravel(),
            axis="angle",
            vi=vi,
        )
        return float(rp_val[0] if isinstance(rp_val, tuple) else rp_val)
    if is_2d_grid:
        th_1d = theta_arr[:, 0]
        ph_1d = phi_arr[0, :]
        rp_val = metrics.pendry_rp_2d(
            th_1d,
            ph_1d,
            calc_inten.reshape(theta_arr.shape),
            ref_inten.reshape(theta_arr.shape),
            axis="angle",
            vi=vi,
        )
        return float(rp_val[0] if isinstance(rp_val, tuple) else rp_val)
    th_f = theta_arr.ravel()
    ph_f = phi_arr.ravel()
    if np.ptp(th_f) <= 1e-9 and np.unique(np.round(ph_f, 9)).size == ph_f.size:
        rp_val = metrics.pendry_rp(ph_f, calc_inten.ravel(), ref_inten.ravel(), axis="angle", vi=vi)
        return float(rp_val[0] if isinstance(rp_val, tuple) else rp_val)
    if np.unique(np.round(th_f, 9)).size == th_f.size:
        rp_val = metrics.pendry_rp(th_f, calc_inten.ravel(), ref_inten.ravel(), axis="angle", vi=vi)
        return float(rp_val[0] if isinstance(rp_val, tuple) else rp_val)
    idx_axis = np.arange(th_f.size, dtype=np.float64)
    rp_val = metrics.pendry_rp(
        idx_axis,
        calc_inten.ravel(),
        ref_inten.ravel(),
        axis="angle",
        grid="native",
        vi=vi,
    )
    return float(rp_val[0] if isinstance(rp_val, tuple) else rp_val)


def check_slab_convergence(
    cluster_or_structure: Optional[
        Union[
            Cluster,
            Structure,
            DftGrid,
            str,
            Path,
            Tuple[str, Any, Tuple[int, int, int]],
            Callable[..., Cluster],
        ]
    ] = None,
    *,
    surface_builder: Optional[Callable[..., Cluster]] = None,
    radii_A: Sequence[float] = (6.0, 8.0, 10.0),
    depths_A: Sequence[float] = (5.0, 7.5, 10.0),
    l_max_values: Sequence[int] = (6, 8, 10),
    z_surf_A: Optional[float] = None,
    ke_eV: float = 300.0,
    theta_deg: Optional[Sequence[float]] = None,
    phi_deg: Union[float, Sequence[float]] = 0.0,
    shape: str = "paraboloid",
    paraboloid_curvature: float = 1.0,
    emitter_symbol: Optional[str] = None,
    emitter_depth_layers: int = 1,
    core_level: Optional[str] = None,
    temperature_K: Optional[float] = None,
    V0_eV: Optional[float] = None,
    multi_depth_emitters: bool = False,
    potential_config: Optional[Any] = None,
    propagator_config: Optional[Any] = None,
    solver_config: Optional[Any] = None,
    post_config: Optional[Any] = None,
    external_phases: Optional[Any] = None,
    r_factor_vi: Optional[float] = None,
    tol_rp: float = 0.05,
) -> SlabConvergenceResult:
    """Run a fixed-``z_surf_A`` optical slab convergence sweep over ``(radius_A, depth_A, l_max)``.

    The vacuum/surface plane ``z_surf_A`` is either supplied explicitly or inferred once from the
    initial cluster/slab and held strictly invariant across every carved ``(radius_A, depth_A,
    l_max)`` step so adding deeper substrate layers or lateral radius never shifts ``z_surf_A``.
    Each step is evaluated against the finest ``(max(radii_A), max(depths_A), max(l_max_values))``
    reference via the pole-free Pendry R-factor ``pendry_rp``, as well as consecutive step deltas.
    """
    from . import (
        PotentialConfig,
        polar_scan,
        simulate,
    )

    if cluster_or_structure is None and surface_builder is None:
        raise ValueError("Provide either `cluster_or_structure` or `surface_builder`.")

    radii_list = _validate_positive_float_seq(radii_A, "radii_A")
    depths_list = _validate_positive_float_seq(depths_A, "depths_A")
    lmax_list = _validate_nonneg_int_seq(l_max_values, "l_max_values")

    if isinstance(ke_eV, bool) or not math.isfinite(float(ke_eV)) or float(ke_eV) <= 0.0:
        raise ValueError(f"ke_eV must be positive and finite, got {ke_eV!r}")
    ke_val = float(ke_eV)

    if isinstance(tol_rp, bool) or not math.isfinite(float(tol_rp)) or float(tol_rp) < 0.0:
        raise ValueError(f"tol_rp must be non-negative and finite, got {tol_rp!r}")
    tol_val = float(tol_rp)

    vi_val = 10.0 if r_factor_vi is None else float(r_factor_vi)
    if isinstance(r_factor_vi, bool) or not math.isfinite(vi_val) or vi_val <= 0.0:
        raise ValueError(f"r_factor_vi must be positive and finite, got {r_factor_vi!r}")

    fixed_z_surf: Optional[float] = None
    if z_surf_A is not None:
        if isinstance(z_surf_A, bool) or not isinstance(z_surf_A, (int, float, np.integer, np.floating)):
            raise ValueError(f"z_surf_A must be a finite real number or None, got {z_surf_A!r}")
        fixed_z_surf = float(z_surf_A)
        if not math.isfinite(fixed_z_surf):
            raise ValueError(f"z_surf_A must be finite, got {z_surf_A!r}")

    if theta_deg is None:
        th_arr = np.arange(0.0, 76.0, 3.0, dtype=np.float64)
    else:
        th_arr = np.asarray(theta_deg, dtype=np.float64)
    if th_arr.size < 3:
        raise ValueError(f"At least 3 angular points are required for Pendry R_P, got {th_arr.size}")

    is_2d_grid = False
    if isinstance(phi_deg, (int, float, np.integer, np.floating)) and not isinstance(phi_deg, bool):
        ph_arr = np.full_like(th_arr, float(phi_deg), dtype=np.float64)
        is_polar_1d = th_arr.ndim == 1
    else:
        ph_raw = np.asarray(phi_deg, dtype=np.float64)
        if ph_raw.size == 1 and th_arr.size > 1:
            ph_arr = np.full_like(th_arr, float(ph_raw.ravel()[0]), dtype=np.float64)
            is_polar_1d = th_arr.ndim == 1
        elif th_arr.ndim == 2 and ph_raw.shape == th_arr.shape:
            ph_arr = ph_raw
            is_polar_1d = False
            is_2d_grid = True
        elif ph_raw.ravel().shape == th_arr.ravel().shape:
            ph_arr = ph_raw.reshape(th_arr.shape)
            is_polar_1d = th_arr.ndim == 1 and float(np.ptp(ph_arr)) <= 1e-12
        else:
            raise ValueError(
                f"theta_deg shape {th_arr.shape} and phi_deg shape {ph_raw.shape} are incompatible"
            )

    # Resolve source strategy once so emitter origin & z_surf_A remain strictly consistent
    builder_fn: Optional[Callable[..., Cluster]] = surface_builder
    if builder_fn is None and callable(cluster_or_structure):
        builder_fn = cluster_or_structure

    base_cluster: Optional[Cluster] = None
    base_struct: Optional[Structure] = None
    preset_info: Optional[Tuple[str, Any, Tuple[int, int, int]]] = None
    preset_default_core = "3p"
    preset_default_v0 = 10.0

    if builder_fn is None:
        src = cluster_or_structure
        if isinstance(src, Cluster):
            base_cluster = src
            if fixed_z_surf is None:
                fixed_z_surf = float(src.z_surf)
        else:
            if isinstance(src, str) and src.strip().lower() in _SNAKE_SURFACE_PRESETS:
                st_type, sp, hkl, def_core, def_v0 = _SNAKE_SURFACE_PRESETS[src.strip().lower()]
                preset_info = (st_type, sp, hkl)
                preset_default_core = def_core
                preset_default_v0 = def_v0
            else:
                struct_loaded, dft_loaded, meta = _load_structure_or_dft(src)  # type: ignore[arg-type]
                raw_preset = meta.get("preset")
                if raw_preset is not None:
                    preset_info = raw_preset
                    _, sp, _ = raw_preset
                    sp_key = "".join(sp) if isinstance(sp, (list, tuple)) else str(sp)
                    if sp_key == "Ag":
                        preset_default_core, preset_default_v0 = "3d", 10.5
                    elif sp_key == "W":
                        preset_default_core, preset_default_v0 = "4f", 12.0
                    elif sp_key == "Si":
                        preset_default_core, preset_default_v0 = "2p", 10.0
                    elif sp_key in ("MgO", "O"):
                        preset_default_core, preset_default_v0 = "1s", 11.0
                    else:
                        preset_default_core, preset_default_v0 = "3p", 10.5
                else:
                    base_struct = struct_loaded
                    if V0_eV is None and dft_loaded is not None and dft_loaded.v0_eV is not None:
                        preset_default_v0 = float(dft_loaded.v0_eV)
                    elif V0_eV is None:
                        preset_default_v0 = float(base_struct.metadata.get("V0_eV", 10.0))
                    if fixed_z_surf is None:
                        if base_struct.n_atoms == 0:
                            raise ValueError("Structure has zero atoms")
                        fixed_z_surf = float(np.max(base_struct.positions[:, 2]))

    if fixed_z_surf is not None and not math.isfinite(fixed_z_surf):
        raise ValueError(f"Inferred z_surf_A is non-finite: {fixed_z_surf!r}")

    base_em_pos: Optional[np.ndarray] = None
    base_em_sym: Optional[str] = None
    if base_struct is not None:
        groups = base_struct.group_emitters_by_layer(symbol=emitter_symbol, z_tol=0.05)
        if not groups:
            raise ValueError(f"No emitter candidates found for symbol={emitter_symbol!r}")
        idx_l = min(max(int(emitter_depth_layers), 0), len(groups) - 1)
        em_idx_0 = int(groups[idx_l].representative_index)
        base_em_pos = base_struct.positions[em_idx_0].copy()
        base_em_sym = base_struct.symbols[em_idx_0]

    def _build_step_cluster(r_val: float, d_val: float, l_val: int) -> Cluster:
        nonlocal fixed_z_surf
        if builder_fn is not None:
            cl = _call_surface_builder(builder_fn, r_val, d_val, l_val, fixed_z_surf)
            if fixed_z_surf is None:
                fixed_z_surf = float(cl.z_surf)
                if not math.isfinite(fixed_z_surf):
                    raise ValueError(f"Initial z_surf_A from surface_builder is non-finite: {fixed_z_surf!r}")
            cl.z_surf = float(fixed_z_surf)
            cl.l_max = int(l_val)
            if V0_eV is not None:
                cl.V0_eV = float(V0_eV)
            if temperature_K is not None:
                cl.temperature_K = float(temperature_K)
            return cl

        if base_cluster is not None:
            assert fixed_z_surf is not None
            return _carve_from_cluster_fixed_z(
                base_cluster,
                r_val,
                d_val,
                l_val,
                fixed_z_surf,
                shape=shape,
                paraboloid_curvature=paraboloid_curvature,
                temperature_K=temperature_K,
                V0_eV=V0_eV,
                multi_depth_emitters=multi_depth_emitters,
                kinetic_energy_eV=ke_val,
            )

        if preset_info is not None:
            st_type, sp, hkl = preset_info
            eff_core = core_level or preset_default_core
            eff_v0 = preset_default_v0 if V0_eV is None else float(V0_eV)
            eff_temp = 300.0 if temperature_K is None else float(temperature_K)
            cl = build_surface_cluster(
                structure_type=st_type,
                species=sp,
                hkl=hkl,
                radius=float(r_val),
                depth=float(d_val),
                shape=shape,
                paraboloid_curvature=float(paraboloid_curvature),
                emitter_symbol=emitter_symbol,
                emitter_depth_layers=int(emitter_depth_layers),
                core_level=eff_core,
                l_max=int(l_val),
                V0_eV=eff_v0,
                temperature_K=eff_temp,
            )
            if fixed_z_surf is None:
                fixed_z_surf = float(cl.z_surf)
                if not math.isfinite(fixed_z_surf):
                    raise ValueError(f"Inferred z_surf_A is non-finite: {fixed_z_surf!r}")
            cl.z_surf = float(fixed_z_surf)
            if multi_depth_emitters:
                em, _ = discover_depth_emitters(
                    cl,
                    emitter_symbol=emitter_symbol,
                    core_level=eff_core,
                    kinetic_energy_eV=ke_val,
                )
                cl.emitter = em
                cl.emitter_index = em.atom_index
            return cl

        assert base_struct is not None and base_em_pos is not None and fixed_z_surf is not None
        st = (
            base_struct.repeat_periodic(float(r_val), float(d_val))
            if (base_struct.cell is not None and any(base_struct.pbc))
            else base_struct
        )
        em_idx = int(np.argmin(np.linalg.norm(st.positions - base_em_pos[None, :], axis=1)))
        eff_core = core_level or "3p"
        eff_v0 = preset_default_v0 if V0_eV is None else float(V0_eV)
        eff_temp = 300.0 if temperature_K is None else float(temperature_K)
        cl = st.carve_cluster(
            emitter_index=em_idx,
            emitter_symbol=base_em_sym,
            shape=shape,
            radius=float(r_val),
            depth=float(d_val),
            paraboloid_curvature=float(paraboloid_curvature),
            z_surf=float(fixed_z_surf),
            l_max=int(l_val),
            V0_eV=eff_v0,
            temperature_K=eff_temp,
            core_level=eff_core,
            recenter=False,
        )
        cl.z_surf = float(fixed_z_surf)
        if multi_depth_emitters:
            em, _ = discover_depth_emitters(
                cl,
                emitter_symbol=base_em_sym,
                core_level=eff_core,
                kinetic_energy_eV=ke_val,
            )
            cl.emitter = em
            cl.emitter_index = em.atom_index
        return cl

    combos = list(itertools.product(radii_list, depths_list, lmax_list))
    raw_runs: List[Tuple[float, float, int, Cluster, Any]] = []

    for r_val, d_val, l_val in combos:
        cl = _build_step_cluster(r_val, d_val, l_val)
        assert fixed_z_surf is not None
        if not math.isfinite(cl.z_surf) or abs(float(cl.z_surf) - fixed_z_surf) > 1e-12:
            raise ValueError(
                f"z_surf_A invariance violated at (r={r_val}, d={d_val}, l_max={l_val}): "
                f"expected {fixed_z_surf:.12g}, got {cl.z_surf:.12g}"
            )

        if potential_config is None:
            pot_step = PotentialConfig(l_max=int(l_val))
        else:
            pot_step = PotentialConfig(**asdict(potential_config))
            pot_step.l_max = int(l_val)

        sim_kw: Dict[str, Any] = {
            "potential_config": pot_step,
            "propagator_config": propagator_config,
            "solver_config": solver_config,
            "post_config": post_config,
            "external_phases": external_phases,
        }
        if is_polar_1d:
            res = polar_scan(
                cl,
                ke_eV=ke_val,
                theta_deg=th_arr.ravel(),
                phi_deg=float(ph_arr.ravel()[0]),
                **sim_kw,
            )
        else:
            res = simulate(
                cl,
                [ke_val],
                th_arr.ravel(),
                ph_arr.ravel(),
                scan_type="stereographic" if is_2d_grid else "custom",
                grid_shape=th_arr.shape if is_2d_grid else (th_arr.size,),
                **sim_kw,
            )
        raw_runs.append((r_val, d_val, l_val, cl, res))

    assert fixed_z_surf is not None
    ref_r, ref_d, ref_l = max(radii_list), max(depths_list), max(lmax_list)
    ref_tuple = next(item for item in raw_runs if item[0] == ref_r and item[1] == ref_d and item[2] == ref_l)
    ref_inten = np.asarray(ref_tuple[4].intensity, dtype=np.float64)

    steps: List[SlabConvergenceStep] = []
    step_by_key: Dict[Tuple[float, float, int], SlabConvergenceStep] = {}
    for idx, (r_val, d_val, l_val, cl, res) in enumerate(raw_runs):
        inten = np.asarray(res.intensity, dtype=np.float64)
        chi_arr = np.asarray(res.chi, dtype=np.float64)
        is_ref = r_val == ref_r and d_val == ref_d and l_val == ref_l
        rp_ref = (
            0.0
            if is_ref
            else _eval_pendry_rp(th_arr, ph_arr, is_polar_1d, is_2d_grid, inten, ref_inten, vi_val)
        )
        mrd_ref = 0.0 if is_ref else _max_rel_diff(inten, ref_inten)

        if idx == 0:
            rp_prev = None
            mrd_prev = None
        else:
            prev_inten = steps[-1].intensity
            rp_prev = _eval_pendry_rp(th_arr, ph_arr, is_polar_1d, is_2d_grid, inten, prev_inten, vi_val)
            mrd_prev = _max_rel_diff(inten, prev_inten)

        step = SlabConvergenceStep(
            radius_A=float(r_val),
            depth_A=float(d_val),
            l_max=int(l_val),
            n_atoms=int(cl.n_atoms),
            z_surf_A=float(cl.z_surf),
            rp_vs_ref=float(rp_ref),
            rp_vs_prev=None if rp_prev is None else float(rp_prev),
            max_rel_diff=float(mrd_ref),
            max_rel_diff_vs_prev=None if mrd_prev is None else float(mrd_prev),
            converged=bool(math.isfinite(rp_ref) and rp_ref <= tol_val),
            intensity=inten,
            chi=chi_arr,
            solve_ms=float(getattr(res, "solve_ms", 0.0)),
            total_ms=float(getattr(res, "total_ms", 0.0)),
        )
        steps.append(step)
        step_by_key[(r_val, d_val, l_val)] = step

    ref_step = step_by_key[(ref_r, ref_d, ref_l)]

    # Overall convergence: every varied axis must converge within tol_rp at its penultimate step
    if len(steps) == 1:
        overall_conv = True
    else:
        axis_preds: List[SlabConvergenceStep] = []
        if len(radii_list) > 1:
            axis_preds.append(step_by_key[(radii_list[-2], ref_d, ref_l)])
        if len(depths_list) > 1:
            axis_preds.append(step_by_key[(ref_r, depths_list[-2], ref_l)])
        if len(lmax_list) > 1:
            axis_preds.append(step_by_key[(ref_r, ref_d, lmax_list[-2])])
        overall_conv = all(p.converged for p in axis_preds) if axis_preds else True

    converged_candidates = [s for s in steps if s.converged]
    if converged_candidates:
        recommended_step = min(
            converged_candidates,
            key=lambda s: (s.n_atoms * (s.l_max + 1) ** 2, s.n_atoms, s.l_max, s.radius_A, s.depth_A),
        )
    else:
        recommended_step = ref_step

    return SlabConvergenceResult(
        steps=steps,
        z_surf_A=float(fixed_z_surf),
        ke_eV=ke_val,
        theta_deg=th_arr,
        phi_deg=ph_arr,
        r_factor_vi=vi_val,
        tol_rp=tol_val,
        converged=bool(overall_conv),
        reference_step=ref_step,
        recommended_step=recommended_step,
    )


def run_multilayer_slab(
    plane_clusters: Sequence[Cluster],
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    *,
    plane_weights: Optional[Sequence[float]] = None,
    potential_config: Optional[PotentialConfig] = None,
    propagator_config: Optional[PropagatorConfig] = None,
    fmm_config: Optional[FmmConfig] = None,
    solver_config: Optional[SolverConfig] = None,
    post_config: Optional[PostConfig] = None,
    external_phases: Optional[Any] = None,
    **run_kwargs: Any,
) -> np.ndarray:
    """Run depth-resolved slab plane clusters and sum intensities **without** double IMFP attenuation.

    ``korringa`` (like ``EDAC``) already applies ``exp(-(z_surf - z_a) / imfp)`` internally
    to each emitter plane via ``cluster.z_surf``. Multiplying plane results by an external
    ``exp(-depth / imfp)`` factor double-counts damping and suppresses deep forward-focusing peaks.
    Use ``plane_weights`` only for non-IMFP stoichiometry or site-occupancy weights.
    """
    from . import Simulation

    planes = list(plane_clusters)
    if not planes:
        raise ValueError("run_multilayer_slab requires at least one plane cluster")
    if plane_weights is None:
        weights = [1.0] * len(planes)
    else:
        weights = [float(w) for w in plane_weights]
        if len(weights) != len(planes):
            raise ValueError(f"plane_weights length {len(weights)} != len(plane_clusters) {len(planes)}")

    total: Optional[np.ndarray] = None
    for cl, w in zip(planes, weights):
        if w == 0.0:
            continue
        sim = Simulation(
            cl,
            potential_config=potential_config,
            propagator_config=propagator_config,
            fmm_config=fmm_config,
            solver_config=solver_config,
            post_config=post_config,
            external_phases=external_phases,
        )
        res = sim.run(energies_eV, theta_deg, phi_deg, **run_kwargs)
        intens = np.asarray(res.intensity, dtype=np.float64)
        total = (w * intens) if total is None else (total + w * intens)
    assert total is not None
    return total


def run_molecule_mfpad(
    cluster: Cluster,
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    *,
    potential_config: Optional[PotentialConfig] = None,
    propagator_config: Optional[PropagatorConfig] = None,
    fmm_config: Optional[FmmConfig] = None,
    solver_config: Optional[SolverConfig] = None,
    post_config: Optional[PostConfig] = None,
    external_phases: Optional[Any] = None,
    equator_eps_deg: float = 0.15,
    **run_kwargs: Any,
) -> np.ndarray:
    """Evaluate a gas-phase MFPAD over the full ``[0, 180]`` deg polar sphere via exact ``R_y(pi)`` splitting.

    Because the compiled C++ slab propagator enforces ``theta_ext_deg in [0, 90] deg`` to
    prevent grazing-angle surface refraction singularities, this helper evaluates the upper
    hemisphere (``theta <= 90``) directly and evaluates the lower hemisphere (``theta > 90``)
    on an exact ``R_y(pi)``-rotated copy of ``cluster`` at ``theta' = 180 - theta``,
    ``phi' = 180 - phi``, clamping angles within ``equator_eps_deg`` of ``90 deg``.
    """
    from . import Simulation

    e_arr = np.asarray(energies_eV, dtype=np.float64).ravel()
    th_arr = np.asarray(theta_deg, dtype=np.float64)
    ph_arr = np.asarray(phi_deg, dtype=np.float64)
    if th_arr.size != ph_arr.size:
        raise ValueError(f"theta_deg and phi_deg must have equal size, got {th_arr.size} vs {ph_arr.size}")
    th_flat = th_arr.ravel()
    ph_flat = ph_arr.ravel()
    if np.any(~np.isfinite(th_flat)) or np.any(th_flat < 0.0) or np.any(th_flat > 180.0):
        raise ValueError("run_molecule_mfpad: theta_deg must be finite and within [0, 180] deg")

    eps = max(float(equator_eps_deg), 1e-4)
    upper_mask = th_flat <= 90.0
    lower_mask = ~upper_mask

    out = np.empty((e_arr.size, th_flat.size), dtype=np.float64)
    if np.any(upper_mask):
        th_u = np.minimum(th_flat[upper_mask], 90.0 - eps)
        ph_u = ph_flat[upper_mask]
        sim_u = Simulation(
            cluster,
            potential_config=potential_config,
            propagator_config=propagator_config,
            fmm_config=fmm_config,
            solver_config=solver_config,
            post_config=post_config,
            external_phases=external_phases,
        )
        res_u = sim_u.run(e_arr, th_u, ph_u, **run_kwargs)
        out[:, upper_mask] = np.asarray(res_u.intensity, dtype=np.float64).reshape(e_arr.size, -1)

    if np.any(lower_mask):
        # Exact R_y(pi): (x, y, z) -> (-x, y, -z); direction (th, ph) -> (180 - th, 180 - ph)
        pos_r = cluster.positions.copy()
        pos_r[:, 0] = -pos_r[:, 0]
        pos_r[:, 2] = -pos_r[:, 2]
        cl_r = Cluster(
            pos_r,
            list(cluster.symbols),
            emitter_index=int(cluster.emitter_index),
            l_max=int(cluster.l_max),
            z_surf=float(cluster.z_surf),
            V0_eV=float(cluster.V0_eV),
            temperature_K=float(cluster.temperature_K),
            core_level=str(cluster.emitter.core_level),
        )
        for sp_src, sp_dst in zip(cluster.species, cl_r.species):
            sp_dst.debye_temp_K = float(sp_src.debye_temp_K)
        th_l = np.minimum(180.0 - th_flat[lower_mask], 90.0 - eps)
        ph_l = (180.0 - ph_flat[lower_mask]) % 360.0
        post_l = post_config
        if post_config is not None and post_config.use_pol_vec:
            pv = post_config.pol_vec
            post_l = PostConfig(
                **{
                    **post_config.__dict__,
                    "pol_vec": (-complex(pv[0]), complex(pv[1]), -complex(pv[2])),
                }
            )
        sim_l = Simulation(
            cl_r,
            potential_config=potential_config,
            propagator_config=propagator_config,
            fmm_config=fmm_config,
            solver_config=solver_config,
            post_config=post_l,
            external_phases=external_phases,
        )
        res_l = sim_l.run(e_arr, th_l, ph_l, **run_kwargs)
        out[:, lower_mask] = np.asarray(res_l.intensity, dtype=np.float64).reshape(e_arr.size, -1)

    return out


__all__ = [
    "SlabDimensions",
    "SlabConvergenceStep",
    "SlabConvergenceResult",
    "tpp2m_imfp_A",
    "recommend_cluster_dimensions",
    "discover_depth_emitters",
    "SlabCarver",
    "carve_slab",
    "check_slab_convergence",
    "run_multilayer_slab",
    "run_molecule_mfpad",
    "symmetry_rotations_from_rotations_mirrors",
    "symmetry_rotations_c3v",
    "symmetry_rotations_c4v",
    "symmetry_rotations_c2v",
    "symmetry_rotations_si001_2x1",
    "domain_matrices",
    "apply_domain_average_python",
]
