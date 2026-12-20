"""Unified crystal geometries, extended 10,000+ atom FMM scaling ladders,
multi-depth slabs, adaptive-lmax asymmetric targets, Cohen-Fano dimers, and
synthetic 3D Gaussian .cube DFT builders for korringa benchmarks.

Maintains canonical benchmark coordinates on
Cu111_3p, Cu111_2p, Si001_2p, W110_4f, MgO001_O1s, and MgO001_Mg2p so cached
MsSpec, EDAC, and MSCD references remain strictly comparable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


TARGET_MATERIALS = [
    "Cu111_3p",
    "Cu111_2p",
    "Si001_2p",
    "W110_4f",
    "MgO001_O1s",
    "MgO001_Mg2p",
]

COMPACT_RADII: Dict[str, float] = {
    "Cu111_3p": 3.0,
    "Cu111_2p": 3.0,
    "Si001_2p": 4.2,
    "W110_4f": 3.6,
    "MgO001_O1s": 3.8,
    "MgO001_Mg2p": 3.8,
}


@dataclass
class MaterialSpec:
    name: str
    label: str
    structure: str          # "fcc", "bcc", "diamond", "rocksalt", "reo3"
    a_A: float
    hkl: Tuple[int, int, int]
    species_symbols: List[str]
    species_z: List[int]
    species_mass_amu: List[float]
    species_debye_K: List[float]
    species_density_g_cm3: List[float]
    species_valence: List[float]
    species_bandgap_eV: List[float]
    emitter_symbol: str
    core_level: str
    core_n: int
    core_l: int
    e_bind_eV: float
    v0_eV: float
    temperature_K: float = 300.0
    default_radius_A: float = 6.5
    l_max_default: int = 10


MATERIALS: Dict[str, MaterialSpec] = {
    "Cu111_3p": MaterialSpec(
        name="Cu111_3p", label="Cu(111) Cu 3p", structure="fcc", a_A=3.615, hkl=(1, 1, 1),
        species_symbols=["Cu"], species_z=[29], species_mass_amu=[63.546],
        species_debye_K=[343.0], species_density_g_cm3=[8.96], species_valence=[11.0],
        species_bandgap_eV=[0.0], emitter_symbol="Cu", core_level="3p",
        core_n=3, core_l=1, e_bind_eV=75.1, v0_eV=10.5, default_radius_A=6.2, l_max_default=10,
    ),
    "Cu111_2p": MaterialSpec(
        name="Cu111_2p", label="Cu(111) Cu 2p", structure="fcc", a_A=3.615, hkl=(1, 1, 1),
        species_symbols=["Cu"], species_z=[29], species_mass_amu=[63.546],
        species_debye_K=[343.0], species_density_g_cm3=[8.96], species_valence=[11.0],
        species_bandgap_eV=[0.0], emitter_symbol="Cu", core_level="2p",
        core_n=2, core_l=1, e_bind_eV=932.7, v0_eV=10.5, default_radius_A=6.2, l_max_default=10,
    ),
    "Si001_2p": MaterialSpec(
        name="Si001_2p", label="Si(001) Si 2p", structure="diamond", a_A=5.431, hkl=(0, 0, 1),
        species_symbols=["Si"], species_z=[14], species_mass_amu=[28.085],
        species_debye_K=[645.0], species_density_g_cm3=[2.33], species_valence=[4.0],
        species_bandgap_eV=[1.12], emitter_symbol="Si", core_level="2p",
        core_n=2, core_l=1, e_bind_eV=99.4, v0_eV=10.0, default_radius_A=8.2, l_max_default=10,
    ),
    "W110_4f": MaterialSpec(
        name="W110_4f", label="W(110) W 4f", structure="bcc", a_A=3.165, hkl=(1, 1, 0),
        species_symbols=["W"], species_z=[74], species_mass_amu=[183.84],
        species_debye_K=[400.0], species_density_g_cm3=[19.25], species_valence=[6.0],
        species_bandgap_eV=[0.0], emitter_symbol="W", core_level="4f",
        core_n=4, core_l=3, e_bind_eV=31.4, v0_eV=12.0, default_radius_A=6.2, l_max_default=10,
    ),
    "MgO001_O1s": MaterialSpec(
        name="MgO001_O1s", label="MgO(001) O 1s", structure="rocksalt", a_A=4.212, hkl=(0, 0, 1),
        species_symbols=["Mg", "O"], species_z=[12, 8], species_mass_amu=[24.305, 15.999],
        species_debye_K=[750.0, 750.0], species_density_g_cm3=[3.58, 3.58],
        species_valence=[8.0, 8.0], species_bandgap_eV=[7.8, 7.8], emitter_symbol="O", core_level="1s",
        core_n=1, core_l=0, e_bind_eV=530.0, v0_eV=11.0, default_radius_A=6.0, l_max_default=10,
    ),
    "MgO001_Mg2p": MaterialSpec(
        name="MgO001_Mg2p", label="MgO(001) Mg 2p", structure="rocksalt", a_A=4.212, hkl=(0, 0, 1),
        species_symbols=["Mg", "O"], species_z=[12, 8], species_mass_amu=[24.305, 15.999],
        species_debye_K=[750.0, 750.0], species_density_g_cm3=[3.58, 3.58],
        species_valence=[8.0, 8.0], species_bandgap_eV=[7.8, 7.8], emitter_symbol="Mg", core_level="2p",
        core_n=2, core_l=1, e_bind_eV=50.0, v0_eV=11.0, default_radius_A=6.0, l_max_default=10,
    ),
    "WO3_001_W4f": MaterialSpec(
        name="WO3_001_W4f", label="WO3(001) W 4f", structure="reo3", a_A=3.770, hkl=(0, 0, 1),
        species_symbols=["W", "O"], species_z=[74, 8], species_mass_amu=[183.84, 15.999],
        species_debye_K=[400.0, 650.0], species_density_g_cm3=[7.16, 7.16],
        species_valence=[6.0, 6.0], species_bandgap_eV=[2.6, 2.6], emitter_symbol="W", core_level="4f",
        core_n=4, core_l=3, e_bind_eV=35.5, v0_eV=11.5, default_radius_A=6.8, l_max_default=12,
    ),
}


@dataclass
class ClusterGeometry:
    material: MaterialSpec
    positions_A: np.ndarray      # (N_at, 3) float64
    symbols: List[str]
    z_atomic: np.ndarray         # (N_at,) int32
    species_ids: np.ndarray      # (N_at,) int32
    emitter_index: int
    z_surf_A: float
    radius_A: float
    emitter_indices: List[int] = field(default_factory=list)

    @property
    def n_atoms(self) -> int:
        return int(self.positions_A.shape[0])


def _unit_cell_basis(structure: str, species: List[str], a: float) -> Tuple[np.ndarray, List[str]]:
    if structure == "fcc":
        pts = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64)
        syms = [species[0]] * 4
    elif structure == "bcc":
        pts = np.array([[0, 0, 0], [0.5, 0.5, 0.5]], dtype=np.float64)
        syms = [species[0]] * 2
    elif structure == "diamond":
        fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64)
        pts = np.vstack([fcc, (fcc + 0.25) % 1.0])
        syms = [species[0]] * 8
    elif structure == "rocksalt":
        fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64)
        pts = np.vstack([fcc, (fcc + np.array([0.5, 0.0, 0.0])) % 1.0])
        syms = [species[0]] * 4 + [species[1]] * 4
    elif structure == "reo3":
        pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]], dtype=np.float64)
        syms = [species[0], species[1], species[1], species[1]]
    else:
        raise ValueError(f"Unsupported structure: {structure}")
    return pts * a, syms


def _rotation_align_z(normal: np.ndarray) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64)
    n /= np.linalg.norm(n)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if np.allclose(n, z_axis, atol=1e-12):
        return np.eye(3, dtype=np.float64)
    if np.allclose(n, -z_axis, atol=1e-12):
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(n, z_axis)
    s = np.linalg.norm(v)
    c = float(np.dot(n, z_axis))
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _atomic_density_approx(mat: MaterialSpec) -> float:
    pos, _ = _unit_cell_basis(mat.structure, mat.species_symbols, mat.a_A)
    return len(pos) / (mat.a_A ** 3)


def build_cluster(
    mat: MaterialSpec,
    radius_A: Optional[float] = None,
    emitter_depth_layers: int = 1,
    carve: str = "hemisphere",
    z_cut_tol: float = 0.02,
) -> ClusterGeometry:
    """Carve a hemispherical or parabolic surface cluster with emitter at (0,0,0)."""
    r_cut = float(mat.default_radius_A if radius_A is None else radius_A)
    a = mat.a_A
    basis_pos, basis_sym = _unit_cell_basis(mat.structure, mat.species_symbols, a)
    reach = r_cut + 3.0 * a + 3.0
    n_rep = int(math.ceil(reach / a)) + 1
    rng = np.arange(-n_rep, n_rep + 1)
    gx, gy, gz = np.meshgrid(rng, rng, rng, indexing="ij")
    shifts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) * a

    all_pos = (shifts[:, None, :] + basis_pos[None, :, :]).reshape(-1, 3)
    all_sym = basis_sym * len(shifts)

    rot = _rotation_align_z(np.asarray(mat.hkl, dtype=np.float64))
    all_pos = all_pos @ rot.T

    win = np.hypot(all_pos[:, 0], all_pos[:, 1]) < max(2.0 * a, 0.5 * reach)
    near_z = all_pos[win & (np.abs(all_pos[:, 2]) < 2.0 * a), 2]
    levels = np.unique(np.round(near_z, 3))[::-1]
    surface_z = levels[int(np.argmin(np.abs(levels)))]

    sym_arr = np.asarray(all_sym)
    below_levels = [lv for lv in levels if lv <= surface_z + 1e-4]
    emit_levels = [
        lv for lv in below_levels
        if np.any((np.abs(all_pos[:, 2] - lv) < 0.02) & (sym_arr == mat.emitter_symbol) & win)
    ]
    idx_lvl = min(emitter_depth_layers, len(emit_levels) - 1)
    emit_z = emit_levels[idx_lvl]

    cands = np.where((np.abs(all_pos[:, 2] - emit_z) < 0.02) & (sym_arr == mat.emitter_symbol))[0]
    em_idx_global = int(cands[int(np.argmin(np.hypot(all_pos[cands, 0], all_pos[cands, 1])))])
    all_pos = all_pos - all_pos[em_idx_global]
    z_surf = float(surface_z - emit_z)

    r_norm = np.linalg.norm(all_pos, axis=1)
    if carve == "hemisphere":
        keep = (r_norm <= r_cut + 1e-6) & (all_pos[:, 2] <= z_surf + z_cut_tol)
    elif carve == "paraboloid":
        rho2 = all_pos[:, 0] ** 2 + all_pos[:, 1] ** 2
        depth = np.maximum(z_surf - all_pos[:, 2], 0.0)
        keep = (all_pos[:, 2] <= z_surf + z_cut_tol) & (depth <= r_cut + 1e-6) & (
            rho2 <= (r_cut ** 2) * (1.0 - 0.5 * depth / max(r_cut, 1e-6)) + 1e-6
        )
    else:
        raise ValueError(f"Unknown carve mode: {carve}")

    pos = all_pos[keep]
    syms = [all_sym[i] for i in np.where(keep)[0]]

    dist_origin = np.linalg.norm(pos, axis=1)
    is_em = (dist_origin < 1e-6).astype(int)
    if len(syms) <= 1500:
        order = sorted(
            range(len(syms)),
            key=lambda i: (-is_em[i], -round(float(pos[i, 2]), 4), round(float(dist_origin[i]), 5),
                           round(float(pos[i, 0]), 5), round(float(pos[i, 1]), 5)),
        )
    else:
        order = np.lexsort((pos[:, 1], pos[:, 0], dist_origin, -pos[:, 2], -is_em)).tolist()
    pos = pos[order]
    syms = [syms[i] for i in order]

    sym_to_sid = {s: i for i, s in enumerate(mat.species_symbols)}
    sids = np.array([sym_to_sid[s] for s in syms], dtype=np.int32)
    z_arr = np.array([mat.species_z[sid] for sid in sids], dtype=np.int32)

    return ClusterGeometry(
        material=mat,
        positions_A=np.ascontiguousarray(pos, dtype=np.float64),
        symbols=syms,
        z_atomic=z_arr,
        species_ids=sids,
        emitter_index=0,
        z_surf_A=max(z_surf, float(np.max(pos[:, 2]))),
        radius_A=r_cut,
        emitter_indices=[0],
    )


def get_geometry(mat_key: str, size_tag: str) -> ClusterGeometry:
    mat = MATERIALS[mat_key]
    if size_tag == "compact":
        return build_cluster(mat, radius_A=COMPACT_RADII[mat_key], emitter_depth_layers=1)
    if size_tag == "full":
        return build_cluster(mat, radius_A=None, emitter_depth_layers=1)
    raise ValueError(f"Unknown size_tag: {size_tag}")


def build_scaling_ladder(
    material_key: str = "Cu111_3p",
    include_fmm_large: bool = True,
) -> List[Tuple[str, ClusterGeometry]]:
    """Build standard scaling rungs (~13, ~49, ~155, ~419, ~909) plus O(N) FMM
    rungs (~2,500, ~5,000, ~10,000+) atoms.
    """
    mat = MATERIALS[material_key]
    small_targets = [14, 50, 150, 405, 860]
    radii_probe = np.linspace(3.5, 22.0, 371)
    probe_clusters: Dict[int, ClusterGeometry] = {}
    for r in radii_probe:
        cl = build_cluster(mat, radius_A=float(r), emitter_depth_layers=1)
        probe_clusters[cl.n_atoms] = cl

    ladder: List[Tuple[str, ClusterGeometry]] = []
    used = set()
    for tgt in small_targets:
        min_frac = 0.99 if tgt >= 850 else 0.92
        best_n = min(
            (n for n in probe_clusters if n not in used and (n >= tgt * min_frac or tgt <= 15)),
            key=lambda n: abs(n - tgt),
        )
        used.add(best_n)
        cl = probe_clusters[best_n]
        ladder.append((f"{material_key}_N{cl.n_atoms}", cl))

    if include_fmm_large:
        rho_at = _atomic_density_approx(mat)
        for tgt in (2500, 5200, 10500):
            # Hemisphere volume ~ (2/3)*pi*R^3 + extra top slab layer
            r_est = ((3.0 * tgt) / (2.0 * math.pi * rho_at)) ** (1.0 / 3.0)
            best_cl = None
            best_diff = 1 << 30
            for mult in (0.95, 0.98, 1.0, 1.03, 1.06):
                cand = build_cluster(mat, radius_A=float(r_est * mult), emitter_depth_layers=1)
                if cand.n_atoms not in used and cand.n_atoms >= int(tgt * 0.96):
                    d = abs(cand.n_atoms - tgt)
                    if d < best_diff:
                        best_diff = d
                        best_cl = cand
            if best_cl is None:
                best_cl = build_cluster(mat, radius_A=float(r_est * 1.08), emitter_depth_layers=1)
            used.add(best_cl.n_atoms)
            ladder.append((f"{material_key}_N{best_cl.n_atoms}", best_cl))
    return ladder


def build_co_au111_cluster(radius_A: float = 6.2) -> ClusterGeometry:
    """Au(111) cluster (Z=79 substrate) + upright CO molecule (C at z=+1.95 A above top Au,
    O at z=+3.10 A) for adaptive-lmax & multi-element core-hole contrast benchmarks."""
    au_spec = MaterialSpec(
        name="CO_Au111_C1s", label="CO/Au(111) C 1s", structure="fcc", a_A=4.078, hkl=(1, 1, 1),
        species_symbols=["Au", "C", "O"], species_z=[79, 6, 8],
        species_mass_amu=[196.967, 12.011, 15.999],
        species_debye_K=[165.0, 900.0, 900.0],
        species_density_g_cm3=[19.32, 2.0, 2.0],
        species_valence=[11.0, 4.0, 6.0], species_bandgap_eV=[0.0, 0.0, 0.0],
        emitter_symbol="C", core_level="1s", core_n=1, core_l=0,
        e_bind_eV=285.0, v0_eV=10.5, default_radius_A=radius_A, l_max_default=12,
    )
    au_only = MaterialSpec(
        name="Au111", label="Au(111)", structure="fcc", a_A=4.078, hkl=(1, 1, 1),
        species_symbols=["Au"], species_z=[79], species_mass_amu=[196.967],
        species_debye_K=[165.0], species_density_g_cm3=[19.32],
        species_valence=[11.0], species_bandgap_eV=[0.0], emitter_symbol="Au",
        core_level="4f", core_n=4, core_l=3, e_bind_eV=84.0, v0_eV=10.5,
        default_radius_A=radius_A, l_max_default=12,
    )
    sub = build_cluster(au_only, radius_A=radius_A, emitter_depth_layers=0)
    z_top = float(np.max(sub.positions_A[:, 2]))
    c_pos = np.array([[0.0, 0.0, z_top + 1.95]])
    o_pos = np.array([[0.0, 0.0, z_top + 3.10]])
    pos = np.vstack([c_pos, o_pos, sub.positions_A])
    syms = ["C", "O"] + list(sub.symbols)
    sids = np.array([1, 2] + [0] * sub.n_atoms, dtype=np.int32)
    z_arr = np.array([6, 8] + [79] * sub.n_atoms, dtype=np.int32)
    return ClusterGeometry(
        material=au_spec, positions_A=np.ascontiguousarray(pos, dtype=np.float64),
        symbols=syms, z_atomic=z_arr, species_ids=sids,
        emitter_index=0, z_surf_A=float(o_pos[0, 2] + 0.5), radius_A=radius_A,
        emitter_indices=[0],
    )


def build_multidepth_slab(
    material_key: str = "Cu111_3p",
    radius_A: float = 12.8,
    n_emitter_layers: int = 6,
) -> ClusterGeometry:
    """Build a multi-layer slab selecting 1 central emitter per top atomic layer down to ~3*lambda_IMFP."""
    mat = MATERIALS[material_key]
    cl = build_cluster(mat, radius_A=radius_A, emitter_depth_layers=0)
    pos = cl.positions_A
    sym_arr = np.asarray(cl.symbols)
    z_vals = np.unique(np.round(pos[sym_arr == mat.emitter_symbol, 2], 3))[::-1]
    emit_indices: List[int] = []
    for lv in z_vals[:n_emitter_layers]:
        cands = np.where((np.abs(pos[:, 2] - lv) < 0.05) & (sym_arr == mat.emitter_symbol))[0]
        if cands.size > 0:
            best = int(cands[int(np.argmin(np.hypot(pos[cands, 0], pos[cands, 1])))])
            emit_indices.append(best)
    cl.emitter_indices = emit_indices
    cl.emitter_index = emit_indices[0] if emit_indices else 0
    return cl


def build_cohen_fano_dimer(bond_A: float = 1.10, l_max: int = 8) -> ClusterGeometry:
    """Homonuclear N2-like dimer aligned along x-axis for Cohen-Fano (1966) two-center interference."""
    mat = MaterialSpec(
        name="N2_dimer", label="N2 1s Cohen-Fano Dimer", structure="fcc", a_A=4.0, hkl=(0, 0, 1),
        species_symbols=["N"], species_z=[7], species_mass_amu=[14.007],
        species_debye_K=[500.0], species_density_g_cm3=[1.25], species_valence=[5.0],
        species_bandgap_eV=[0.0], emitter_symbol="N", core_level="1s",
        core_n=1, core_l=0, e_bind_eV=409.9, v0_eV=0.0, temperature_K=0.0,
        default_radius_A=2.0, l_max_default=l_max,
    )
    pos = np.array([[-0.5 * bond_A, 0.0, 0.0], [0.5 * bond_A, 0.0, 0.0]], dtype=np.float64)
    return ClusterGeometry(
        material=mat, positions_A=pos, symbols=["N", "N"],
        z_atomic=np.array([7, 7], dtype=np.int32),
        species_ids=np.array([0, 0], dtype=np.int32),
        emitter_index=0, z_surf_A=1.0, radius_A=bond_A, emitter_indices=[0, 1],
    )


def write_synthetic_dft_cube(
    out_path: Path,
    cl: ClusterGeometry,
    v_mt0_eV: float = -10.5,
    v_vac_eV: float = 0.0,
    barrier_width_A: float = 1.1,
    grid_n: Tuple[int, int, int] = (24, 24, 36),
) -> Path:
    """Write a synthetic Gaussian .cube KS potential file encoding a smooth planar surface
    barrier (v_mt0_eV -> v_vac_eV across z_surf_A) plus screened atomic muffin-tin wells."""
    BOHR_A = 0.529177210903
    HARTREE_EV = 27.211386245988
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = grid_n
    pos = cl.positions_A
    min_xy = float(np.min(pos[:, :2])) - 3.0
    max_xy = float(np.max(pos[:, :2])) + 3.0
    z_min = float(np.min(pos[:, 2])) - 3.0
    z_max = float(cl.z_surf_A + 6.5)

    lx = max_xy - min_xy
    ly = max_xy - min_xy
    lz = z_max - z_min
    dx, dy, dz = lx / nx, ly / ny, lz / nz

    xs = min_xy + np.arange(nx) * dx
    ys = min_xy + np.arange(ny) * dy
    zs = z_min + np.arange(nz) * dz
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # Smooth surface step from bulk v_mt0_eV (z < z_surf) to vacuum v_vac_eV (z > z_surf)
    step = 0.5 * (1.0 + np.tanh((Z - (cl.z_surf_A + 0.5)) / barrier_width_A))
    v_eV = v_mt0_eV + (v_vac_eV - v_mt0_eV) * step

    # Add short-range Gaussian atomic wells (Thomas-Fermi screened) inside bulk
    for p, zv in zip(pos, cl.z_atomic):
        r2 = (X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - p[2]) ** 2
        v_eV -= min(25.0, 0.8 * float(zv)) * np.exp(-r2 / (0.65 ** 2))

    v_ha = v_eV / HARTREE_EV
    lines = [
        "korringa synthetic KS potential cube",
        "Smooth surface barrier + screened atomic wells (units: Bohr / Hartree)",
        f"{cl.n_atoms:5d} {min_xy / BOHR_A:12.6f} {min_xy / BOHR_A:12.6f} {z_min / BOHR_A:12.6f}",
        f"{nx:5d} {dx / BOHR_A:12.6f} {0.0:12.6f} {0.0:12.6f}",
        f"{ny:5d} {0.0:12.6f} {dy / BOHR_A:12.6f} {0.0:12.6f}",
        f"{nz:5d} {0.0:12.6f} {0.0:12.6f} {dz / BOHR_A:12.6f}",
    ]
    for p, zv in zip(pos, cl.z_atomic):
        lines.append(f"{int(zv):5d} {float(zv):12.6f} {p[0] / BOHR_A:12.6f} {p[1] / BOHR_A:12.6f} {p[2] / BOHR_A:12.6f}")
    flat = v_ha.reshape(nx * ny, nz)
    for row in flat:
        for i in range(0, nz, 6):
            lines.append(" ".join(f"{val:13.5E}" for val in row[i:i + 6]))
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def polar_scan_grid(theta_max_deg: float = 80.0, step_deg: float = 1.0, phi_deg: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    n_th = int(round(theta_max_deg / step_deg)) + 1
    th = np.linspace(0.0, theta_max_deg, n_th, dtype=np.float64)
    ph = np.full_like(th, phi_deg, dtype=np.float64)
    return th, ph


def stereographic_scan_grid(
    n_theta: int = 50,
    theta_max_deg: float = 88.2,
    n_phi: int = 90,
    phi_max_deg: float = 356.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    th_1d = np.linspace(0.0, theta_max_deg, n_theta, dtype=np.float64)
    ph_1d = np.linspace(0.0, phi_max_deg, n_phi, dtype=np.float64)
    tt, pp = np.meshgrid(th_1d, ph_1d, indexing="ij")
    return tt.ravel(), pp.ravel(), th_1d, ph_1d


def osterwalder_stereographic_grid(n_theta: int = 46, theta_max_deg: float = 88.0) -> Tuple[np.ndarray, np.ndarray]:
    thetas, phis = [], []
    th_vals = np.linspace(0.0, theta_max_deg, n_theta)
    dth = th_vals[1] - th_vals[0]
    for th in th_vals:
        if th < 1e-6:
            thetas.append(0.0)
            phis.append(0.0)
        else:
            n_az = max(4, int(round(360.0 * math.sin(math.radians(th)) / dth)))
            for ip in range(n_az):
                thetas.append(float(th))
                phis.append(float(ip * (360.0 / n_az)))
    return np.asarray(thetas, dtype=np.float64), np.asarray(phis, dtype=np.float64)


def energy_scan_grid(e_min: float = 25.0, e_max: float = 400.0, step_eV: float = 5.0) -> np.ndarray:
    n_e = int(round((e_max - e_min) / step_eV)) + 1
    return np.linspace(e_min, e_max, n_e, dtype=np.float64)
