"""Pure-NumPy headless 3D cluster and stereographic diffraction visualization for ``korringa``.

Provides zero-external-renderer visualizations using strictly NumPy and the Python
standard library (no ``matplotlib``, ``Pillow``, ``scipy``, or OpenGL dependency):

- ``render_cluster_rgb``: Analytical sphere ray-caster and z-buffer with CPK-inspired
  colors, dual-colored bond cylinders, Phong studio lighting, depth cueing, and a
  highlighted emitter ring.
- ``render_stereographic_rgb``: NaN-safe 2D stereographic projection renderer for
  PED / XPD diffraction maps with built-in perceptually inspired colormaps.
- ``save_png``: Pure-stdlib PNG writer using ``struct`` and ``zlib``.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence, Tuple, Union
import zlib

import numpy as np

# CPK / studio-calibrated RGB palette (0..255 sRGB)
_ELEMENT_COLORS: dict[str, tuple[int, int, int]] = {
    "X": (34, 184, 207),
    "H": (240, 244, 248),
    "He": (209, 250, 229),
    "Li": (168, 127, 214),
    "Be": (101, 196, 102),
    "B": (232, 153, 115),
    "C": (118, 126, 138),
    "N": (75, 116, 196),
    "O": (220, 68, 64),
    "F": (102, 194, 150),
    "Na": (142, 112, 201),
    "Mg": (94, 186, 90),
    "Al": (162, 173, 186),
    "Si": (96, 134, 188),
    "P": (217, 123, 59),
    "S": (226, 194, 62),
    "Cl": (77, 168, 98),
    "K": (143, 64, 212),
    "Ca": (100, 175, 100),
    "Sc": (210, 218, 224),
    "Ti": (148, 162, 178),
    "V": (140, 148, 164),
    "Cr": (122, 142, 178),
    "Mn": (152, 122, 178),
    "Fe": (196, 112, 62),
    "Co": (204, 98, 132),
    "Ni": (78, 168, 126),
    "Cu": (204, 122, 76),
    "Zn": (124, 140, 168),
    "Ga": (166, 128, 188),
    "Ge": (110, 146, 124),
    "As": (132, 102, 186),
    "Se": (222, 133, 63),
    "Br": (166, 41, 41),
    "Sr": (64, 196, 64),
    "Y": (148, 224, 224),
    "Zr": (148, 208, 214),
    "Nb": (115, 194, 201),
    "Mo": (84, 181, 181),
    "Ru": (36, 143, 143),
    "Rh": (10, 125, 140),
    "Pd": (82, 138, 156),
    "Ag": (196, 206, 218),
    "In": (154, 122, 118),
    "Sn": (126, 144, 144),
    "Sb": (152, 116, 176),
    "Te": (212, 122, 24),
    "I": (148, 64, 148),
    "Cs": (112, 48, 160),
    "Ba": (48, 184, 48),
    "Hf": (77, 194, 226),
    "Ta": (96, 148, 192),
    "W": (78, 138, 186),
    "Re": (58, 125, 171),
    "Os": (52, 108, 150),
    "Ir": (74, 122, 156),
    "Pt": (162, 170, 182),
    "Au": (224, 174, 62),
    "Pb": (138, 142, 154),
    "Bi": (158, 79, 181),
}

_FALLBACK_PALETTE: tuple[tuple[int, int, int], ...] = (
    (75, 116, 196),
    (71, 158, 130),
    (217, 123, 59),
    (142, 108, 184),
    (201, 91, 122),
    (90, 143, 158),
    (110, 158, 82),
)

_EMITTER_GOLD = np.array([250.0, 204.0, 56.0], dtype=np.float64) / 255.0
_EMITTER_RING = np.array([255.0, 212.0, 64.0], dtype=np.float64) / 255.0

# Compact control-point LUTs for pure-NumPy perceptually inspired colormaps
_COLORMAP_STOPS: dict[str, list[tuple[float, tuple[float, float, float]]]] = {
    "inferno": [
        (0.00, (0.001, 0.000, 0.014)),
        (0.15, (0.140, 0.047, 0.302)),
        (0.35, (0.415, 0.088, 0.431)),
        (0.55, (0.686, 0.193, 0.356)),
        (0.75, (0.916, 0.388, 0.165)),
        (0.90, (0.988, 0.698, 0.114)),
        (1.00, (0.988, 0.998, 0.645)),
    ],
    "viridis": [
        (0.00, (0.267, 0.005, 0.329)),
        (0.20, (0.254, 0.265, 0.530)),
        (0.40, (0.164, 0.471, 0.558)),
        (0.60, (0.135, 0.659, 0.518)),
        (0.80, (0.478, 0.821, 0.318)),
        (1.00, (0.993, 0.906, 0.144)),
    ],
    "plasma": [
        (0.00, (0.050, 0.030, 0.528)),
        (0.25, (0.417, 0.001, 0.658)),
        (0.50, (0.693, 0.165, 0.565)),
        (0.75, (0.881, 0.393, 0.383)),
        (0.90, (0.988, 0.652, 0.211)),
        (1.00, (0.940, 0.975, 0.131)),
    ],
    "magma": [
        (0.00, (0.001, 0.000, 0.014)),
        (0.25, (0.232, 0.059, 0.437)),
        (0.50, (0.550, 0.161, 0.506)),
        (0.75, (0.871, 0.289, 0.408)),
        (0.90, (0.996, 0.625, 0.427)),
        (1.00, (0.987, 0.991, 0.750)),
    ],
    "cividis": [
        (0.00, (0.000, 0.135, 0.305)),
        (0.25, (0.205, 0.273, 0.427)),
        (0.50, (0.487, 0.482, 0.471)),
        (0.75, (0.742, 0.690, 0.425)),
        (1.00, (0.996, 0.916, 0.218)),
    ],
    "coolwarm": [
        (0.00, (0.230, 0.299, 0.754)),
        (0.25, (0.471, 0.608, 0.965)),
        (0.50, (0.865, 0.865, 0.865)),
        (0.75, (0.957, 0.604, 0.482)),
        (1.00, (0.706, 0.016, 0.150)),
    ],
    "gray": [
        (0.00, (0.05, 0.05, 0.05)),
        (1.00, (0.98, 0.98, 0.98)),
    ],
}


def _extract_cluster_arrays(
    cluster: Any,
) -> tuple[np.ndarray, list[str], np.ndarray, int, np.ndarray | None]:
    """Extract ``(positions_A, symbols, z_atomic, emitter_index, r_mt_A)`` from a Cluster or mapping."""
    if isinstance(cluster, Mapping):
        pos = np.asarray(cluster.get("positions", cluster.get("positions_A", [])), dtype=np.float64)
        syms_raw = cluster.get("symbols", [])
        z_raw = cluster.get("z_atomic", cluster.get("atomic_numbers", None))
        em_idx = int(cluster.get("emitter_index", 0))
        rmt_raw = cluster.get("atom_r_mt_A", None)
    else:
        pos_attr = getattr(cluster, "positions", None)
        if pos_attr is None:
            pos_attr = getattr(cluster, "positions_A", None)
        if pos_attr is None:
            pos_attr = getattr(cluster, "positions_angstrom", [])
        pos = np.asarray(pos_attr, dtype=np.float64)
        syms_raw = getattr(cluster, "symbols", [])
        z_raw = getattr(cluster, "z_atomic", None)
        if z_raw is None:
            z_raw = getattr(cluster, "atomic_numbers", None)
        em_idx = int(getattr(cluster, "emitter_index", 0))
        rmt_raw = getattr(cluster, "atom_r_mt_A", None)

    if pos.size == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            [],
            np.zeros((0,), dtype=np.int32),
            0,
            None,
        )
    pos_shape: tuple[int, ...] = pos.shape
    if len(pos_shape) != 2 or pos_shape[1] != 3:
        raise ValueError(f"Expected cluster positions with shape (N, 3), got {pos_shape}")

    n = pos.shape[0]
    symbols = [str(s) for s in syms_raw]
    if len(symbols) != n:
        symbols = ["Cu"] * n

    if z_raw is None:
        z_arr = np.full(n, 29, dtype=np.int32)
    else:
        z_arr = np.asarray(z_raw, dtype=np.int32).ravel()
        if z_arr.size != n:
            z_arr = np.full(n, 29, dtype=np.int32)

    em_idx = max(0, min(n - 1, em_idx))
    rmt = None
    if rmt_raw is not None:
        r_tmp = np.asarray(rmt_raw, dtype=np.float64).ravel()
        if r_tmp.size == n and np.all(np.isfinite(r_tmp)) and np.all(r_tmp > 0.0):
            rmt = r_tmp
    if not np.all(np.isfinite(pos)):
        fin = np.all(np.isfinite(pos), axis=1)
        pos = pos[fin]
        symbols = [symbols[i] for i, ok in enumerate(fin) if ok]
        z_arr = z_arr[fin]
        if rmt is not None:
            rmt = rmt[fin]
        if pos.shape[0] == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                [],
                np.zeros((0,), dtype=np.int32),
                0,
                None,
            )
        em_idx = 0
    em_idx = max(0, min(pos.shape[0] - 1, em_idx))
    return pos, symbols, z_arr, em_idx, rmt


def _site_color01(symbol: str, z: int) -> np.ndarray:
    sym = symbol.strip()
    if z == 0 or sym.upper() in ("X", "ES", "EMPTY"):
        rgb = _ELEMENT_COLORS["X"]
    elif sym in _ELEMENT_COLORS:
        rgb = _ELEMENT_COLORS[sym]
    else:
        rgb = _FALLBACK_PALETTE[abs(int(z)) % len(_FALLBACK_PALETTE)]
    return np.asarray(rgb, dtype=np.float64) / 255.0


def _camera_basis(elev_deg: float, azim_deg: float) -> np.ndarray:
    """Build right-handed camera basis columns ``[u_right, w_up, v_cam]``."""
    el = math.radians(float(elev_deg))
    az = math.radians(float(azim_deg))
    v_cam = np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float64,
    )
    v_cam /= max(float(np.linalg.norm(v_cam)), 1e-12)
    world_up = (
        np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(v_cam[2]) > 0.999
        else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )
    u_right = np.cross(world_up, v_cam)
    u_right /= max(float(np.linalg.norm(u_right)), 1e-12)
    w_up = np.cross(v_cam, u_right)
    w_up /= max(float(np.linalg.norm(w_up)), 1e-12)
    return np.column_stack([u_right, w_up, v_cam])


_COV_RADII_VIZ: dict[str, float] = {
    "H": 0.31,
    "He": 0.28,
    "Li": 1.28,
    "Be": 0.96,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Na": 1.66,
    "Mg": 1.41,
    "Al": 1.21,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "K": 2.03,
    "Ca": 1.76,
    "Sc": 1.70,
    "Ti": 1.60,
    "V": 1.53,
    "Cr": 1.39,
    "Mn": 1.39,
    "Fe": 1.32,
    "Co": 1.26,
    "Ni": 1.24,
    "Cu": 1.32,
    "Zn": 1.22,
    "Ga": 1.22,
    "Ge": 1.20,
    "As": 1.19,
    "Se": 1.20,
    "Br": 1.20,
    "Sr": 1.95,
    "Y": 1.90,
    "Zr": 1.75,
    "Nb": 1.64,
    "Mo": 1.54,
    "Ru": 1.46,
    "Rh": 1.42,
    "Pd": 1.39,
    "Ag": 1.45,
    "In": 1.42,
    "Sn": 1.39,
    "Sb": 1.39,
    "Te": 1.38,
    "I": 1.39,
    "Cs": 2.44,
    "Ba": 2.15,
    "Hf": 1.75,
    "Ta": 1.70,
    "W": 1.62,
    "Re": 1.51,
    "Os": 1.44,
    "Ir": 1.41,
    "Pt": 1.36,
    "Au": 1.36,
    "Pb": 1.46,
    "Bi": 1.48,
}


def _detect_surface_and_bulk(
    pos: np.ndarray,
    symbols: list[str],
    z_arr: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Identify the top crystal surface plane, surface vs. bulk masks, and bounding circle.

    Returns ``(z_surf_plane, surface_mask, bulk_mask, surf_center_xy, surf_radius)``.
    """
    n = pos.shape[0]
    if n == 0:
        return 0.0, np.zeros(0, dtype=bool), np.zeros(0, dtype=bool), np.zeros(2, dtype=np.float64), 1.0
    real = z_arr > 0
    if not np.any(real):
        return 0.0, np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(2, dtype=np.float64), 1.0

    real_idx = np.where(real)[0]
    sym_counts: dict[str, int] = {}
    for i in real_idx:
        s = symbols[int(i)].strip()
        sym_counts[s] = sym_counts.get(s, 0) + 1
    sub_sym = max(sym_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    sub_mask = real & np.array([s.strip() == sub_sym for s in symbols], dtype=bool)
    z_real_max = float(pos[real, 2].max())
    z_sub_max = float(pos[sub_mask, 2].max())

    if int(np.sum(sub_mask)) >= max(3, int(0.4 * int(np.sum(real)))) and z_sub_max < z_real_max - 0.5:
        # Adsorbate-on-substrate (e.g. CO/Ni(100), CO/Fe(001))
        z_surf_plane = z_sub_max
        surface_mask = sub_mask & (np.abs(pos[:, 2] - z_surf_plane) <= 0.35)
        bulk_mask = sub_mask & (pos[:, 2] < z_surf_plane - 0.35)
    else:
        # Bare metal / adatom-on-surface / 2D layered sheet
        z_surf_plane = z_real_max
        surface_mask = real & (np.abs(pos[:, 2] - z_surf_plane) <= 0.35)
        if int(np.sum(surface_mask)) < 3:
            # Step down past sparse adatom(s) to the top dense substrate plane
            below = real & (pos[:, 2] < z_surf_plane - 0.35)
            if np.any(below):
                z_next = float(pos[below, 2].max())
                cand = below & (np.abs(pos[:, 2] - z_next) <= 0.35)
                if int(np.sum(cand)) >= 3:
                    z_surf_plane = z_next
                    surface_mask = cand
        surf_syms = {symbols[int(i)].strip() for i in np.where(surface_mask)[0]}
        bulk_mask = (
            real
            & (pos[:, 2] < z_surf_plane - 0.35)
            & np.array([s.strip() in surf_syms for s in symbols], dtype=bool)
        )

    ring_mask = surface_mask if int(np.sum(surface_mask)) >= 3 else real
    xy_ring = pos[ring_mask, :2]
    surf_center_xy = xy_ring.mean(axis=0)
    surf_radius = float(np.max(np.linalg.norm(xy_ring - surf_center_xy[None, :], axis=1))) + 0.45
    return z_surf_plane, surface_mask, bulk_mask, surf_center_xy, surf_radius


def _compute_bonds(
    pos: np.ndarray,
    z_arr: np.ndarray,
    symbols: list[str] | None = None,
    max_atoms: int = 1200,
    *,
    bond_mode: str = "all",
    surface_mask: np.ndarray | None = None,
    bulk_mask: np.ndarray | None = None,
    em_idx: int = 0,
) -> list[tuple[int, int]]:
    """Compute chemically aware bonds via per-pair covalent radii + spatial cell hash."""
    real = np.where(z_arr > 0)[0]
    if real.size < 2 or real.size > max_atoms:
        return []
    pr = pos[real]
    if symbols is not None and len(symbols) == pos.shape[0]:
        cr = np.array([_COV_RADII_VIZ.get(symbols[int(idx)].strip(), 1.30) for idx in real], dtype=np.float64)
    else:
        cr = np.where(z_arr[real] <= 10, 0.76, 1.38)
    cell_size = 3.45
    cells: dict[tuple[int, int, int], list[int]] = {}
    keys = np.floor(pr / cell_size).astype(np.int64)
    for loc_i in range(real.size):
        k = (int(keys[loc_i, 0]), int(keys[loc_i, 1]), int(keys[loc_i, 2]))
        cells.setdefault(k, []).append(loc_i)
    bonds: list[tuple[int, int]] = []
    for (cx, cy, cz), bucket in cells.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nb = cells.get((cx + dx, cy + dy, cz + dz))
                    if not nb:
                        continue
                    for a in bucket:
                        for b in nb:
                            if b <= a:
                                continue
                            d = float(np.linalg.norm(pr[a] - pr[b]))
                            rcut = min(3.40, 1.18 * (float(cr[a]) + float(cr[b])))
                            if 0.4 < d <= rcut:
                                bonds.append((int(real[a]), int(real[b])))

    if str(bond_mode).strip().lower() != "selective" or not bonds:
        return bonds

    if surface_mask is None or bulk_mask is None:
        syms_use = (
            symbols if (symbols is not None and len(symbols) == pos.shape[0]) else ["Cu"] * pos.shape[0]
        )
        _, surface_mask, bulk_mask, _, _ = _detect_surface_and_bulk(pos, syms_use, z_arr)
    syms_use = symbols if (symbols is not None and len(symbols) == pos.shape[0]) else ["Cu"] * pos.shape[0]

    surf_dists = [
        float(np.linalg.norm(pos[a] - pos[b])) for a, b in bonds if surface_mask[a] and surface_mask[b]
    ]
    d_min_surf = min(surf_dists) if surf_dists else float("inf")
    filtered: list[tuple[int, int]] = []
    for a, b in bonds:
        if a == em_idx or b == em_idx:
            filtered.append((a, b))
            continue
        same_sym = syms_use[a].strip() == syms_use[b].strip()
        if same_sym and (bulk_mask[a] or bulk_mask[b]):
            # Omit subsurface bulk-to-bulk and interlayer same-species spaghetti bonds
            continue
        if surface_mask[a] and surface_mask[b]:
            if float(np.linalg.norm(pos[a] - pos[b])) <= 1.08 * d_min_surf:
                filtered.append((a, b))
            continue
        filtered.append((a, b))
    return filtered


def _radii_for_style(
    z_arr: np.ndarray,
    symbols: list[str],
    rmt: np.ndarray | None,
    style: str,
    atom_radius_scale: float,
) -> np.ndarray:
    if str(style).strip().lower() == "vesta":
        r_cov = np.array(
            [
                0.32 if int(z_arr[i]) == 0 else _COV_RADII_VIZ.get(symbols[i].strip(), 1.30)
                for i in range(z_arr.size)
            ],
            dtype=np.float64,
        )
        radii = np.where(z_arr == 0, 0.24, np.clip(0.42 * r_cov, 0.28, 0.66))
    elif rmt is not None:
        radii = np.clip(0.46 * rmt, 0.32, 0.72)
    else:
        radii = np.where(
            z_arr == 0,
            0.34,
            np.clip(0.32 + 0.0046 * np.clip(z_arr, 1, 92), 0.36, 0.62),
        )
    return radii * max(0.1, float(atom_radius_scale))


def compute_camera_frame(
    cluster: Any,
    *,
    elev_deg: float = 22.0,
    azim_deg: float = 35.0,
    width: int = 640,
    height: int = 480,
    style: str = "vesta",
    atom_radius_scale: float = 1.0,
    show_emitter: bool = True,
    center: Sequence[float] | None = None,
    half_extent: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Compute ``(center_A, half_y_A, px_per_ang)`` for locked camera framing and scale bars."""
    w = max(1, int(width))
    h = max(1, int(height))
    aspect = float(w) / float(h)
    pos, symbols, z_arr, em_idx, rmt = _extract_cluster_arrays(cluster)
    if pos.shape[0] == 0:
        c = (
            np.zeros(3, dtype=np.float64)
            if center is None
            else np.asarray(center, dtype=np.float64).reshape(3)
        )
        hy = 2.0 if half_extent is None else float(half_extent)
        return c, hy, 0.5 * h / max(hy, 1e-6)
    radii = _radii_for_style(z_arr, symbols, rmt, style, atom_radius_scale)
    if show_emitter:
        radii = radii.copy()
        radii[em_idx] *= 1.08 if str(style).strip().lower() == "vesta" else 1.14
    R_cam = _camera_basis(elev_deg, azim_deg)
    c_arr = (
        0.5 * (pos.min(axis=0) + pos.max(axis=0))
        if center is None
        else np.asarray(center, dtype=np.float64).reshape(3)
    )
    if half_extent is not None:
        hy = max(0.5, float(half_extent))
    else:
        pos_cam = (pos - c_arr[None, :]) @ R_cam
        ext_x = float(np.max(np.abs(pos_cam[:, 0]) + radii))
        ext_y = float(np.max(np.abs(pos_cam[:, 1]) + radii))
        pad_r = float(np.max(radii)) * 0.65 + 0.55
        hy = max(ext_y, ext_x / max(aspect, 1e-6), 1.6) + pad_r
    hx = hy * aspect
    px_per_ang = 0.5 * w / max(hx, 1e-6)
    return c_arr, hy, px_per_ang


def _build_polyhedron_faces(
    center_pos: np.ndarray,
    ligand_positions: np.ndarray,
) -> tuple[list[tuple[int, int, int, np.ndarray]], list[tuple[int, int]]]:
    """Build outward convex-hull triangles (no coplanar double-count) and crisp silhouette edges."""
    m = ligand_positions.shape[0]
    if m < 4 or m > 14:
        return [], []
    pts = ligand_positions
    centroid = pts.mean(axis=0)
    planes: list[tuple[np.ndarray, float]] = []
    # Deduplicate supporting half-space planes so coplanar quads (e.g. trigonal prism sides) share one plane
    for i in range(m - 2):
        for j in range(i + 1, m - 1):
            for k in range(j + 1, m):
                n = np.cross(pts[j] - pts[i], pts[k] - pts[i])
                nlen = float(np.linalg.norm(n))
                if nlen < 1e-6:
                    continue
                n = n / nlen
                d_val = float(np.dot(n, pts[i]))
                if float(np.dot(n, centroid)) - d_val > 0.0:
                    n = -n
                    d_val = -d_val
                dists = pts @ n - d_val
                if float(np.max(dists)) > 1e-3:
                    continue
                if float(np.dot(n, center_pos) - d_val) > 1e-3:
                    continue
                is_dup = False
                for pn, pd in planes:
                    if abs(float(np.dot(n, pn)) - 1.0) < 1e-3 and abs(d_val - pd) < 1e-2:
                        is_dup = True
                        break
                if not is_dup:
                    planes.append((n, d_val))

    triangles: list[tuple[int, int, int, np.ndarray]] = []
    edge_planes: dict[tuple[int, int], list[np.ndarray]] = {}
    for n, d_val in planes:
        on_plane = np.where(np.abs(pts @ n - d_val) <= 2e-2)[0]
        if on_plane.size < 3:
            continue
        # Order coplanar face vertices CCW around normal n
        fpts = pts[on_plane]
        fc = fpts.mean(axis=0)
        ref = fpts[0] - fc
        ref_n = float(np.linalg.norm(ref))
        if ref_n < 1e-8:
            continue
        u = ref / ref_n
        v = np.cross(n, u)
        ang = np.arctan2((fpts - fc) @ v, (fpts - fc) @ u)
        ord_idx = on_plane[np.argsort(ang)]
        # Fan triangulate (exact single cover -> zero coplanar double-alpha)
        v0 = int(ord_idx[0])
        for t in range(1, ord_idx.size - 1):
            triangles.append((v0, int(ord_idx[t]), int(ord_idx[t + 1]), n))
        # Record true polygon boundary edges
        for t in range(ord_idx.size):
            ea = int(ord_idx[t])
            eb = int(ord_idx[(t + 1) % ord_idx.size])
            key = (ea, eb) if ea < eb else (eb, ea)
            edge_planes.setdefault(key, []).append(n)

    edges = [k for k, ns in edge_planes.items() if len(ns) < 2 or float(np.dot(ns[0], ns[1])) < 0.995]
    return triangles, edges


def _rasterize_segment_2d(
    img: np.ndarray,
    z_buf: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    half_x: float,
    half_y: float,
    px_per_ang: float,
    pa: np.ndarray,
    pb: np.ndarray,
    color: np.ndarray,
    alpha: float,
    thickness_px: float,
) -> None:
    """Anti-aliased depth-tested 3D line segment in camera space."""
    h, w = z_buf.shape
    pad = (thickness_px + 1.5) / max(px_per_ang, 1e-6)
    ix0 = max(0, int(math.floor((min(pa[0], pb[0]) - pad + half_x) * px_per_ang)))
    ix1 = min(w, int(math.ceil((max(pa[0], pb[0]) + pad + half_x) * px_per_ang)) + 1)
    iy0 = max(0, int(math.floor((half_y - (max(pa[1], pb[1]) + pad)) * px_per_ang)))
    iy1 = min(h, int(math.ceil((half_y - (min(pa[1], pb[1]) - pad)) * px_per_ang)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    dx_ab = float(pb[0] - pa[0])
    dy_ab = float(pb[1] - pa[1])
    len2 = dx_ab * dx_ab + dy_ab * dy_ab
    if len2 < 1e-12:
        return
    px_g, py_g = np.broadcast_arrays(xs[ix0:ix1][None, :], ys[iy0:iy1][:, None])
    t = np.clip(((px_g - pa[0]) * dx_ab + (py_g - pa[1]) * dy_ab) / len2, 0.0, 1.0)
    cx = pa[0] + t * dx_ab
    cy = pa[1] + t * dy_ab
    dist_px = np.sqrt((px_g - cx) ** 2 + (py_g - cy) ** 2) * px_per_ang
    mask = dist_px <= thickness_px + 0.65
    if not np.any(mask):
        return
    z_seg = pa[2] + t * float(pb[2] - pa[2])
    vis = mask & (z_seg >= z_buf[iy0:iy1, ix0:ix1] - 0.04)
    if not np.any(vis):
        return
    cov = np.clip(thickness_px + 0.65 - dist_px[vis], 0.0, 1.0) * alpha
    sub = img[iy0:iy1, ix0:ix1]
    sub[vis] = sub[vis] * (1.0 - cov[:, None]) + color[None, :] * cov[:, None]


def render_cluster_rgb(
    cluster: Any,
    *,
    width: int = 640,
    height: int = 480,
    elev_deg: float = 22.0,
    azim_deg: float = 35.0,
    show_emitter: bool = True,
    show_bonds: bool = True,
    background: Tuple[int, int, int] | None = None,
    style: str = "studio_dark",
    supersample: int = 1,
    center: Sequence[float] | None = None,
    half_extent: float | None = None,
    show_polyhedra: bool = False,
    polyhedra_centers: Sequence[str] | None = None,
    polyhedra_alpha: float = 0.28,
    atom_radius_scale: float = 1.0,
    bond_radius_scale: float = 1.0,
    atom_colors: np.ndarray | None = None,
    bond_mode: str = "all",
    highlight_surface_layer: bool = False,
    show_surface_plane: bool = False,
    highlight_emitter_color: bool = False,
    emitter_color: Tuple[float, float, float] = (0.88, 0.11, 0.28),
) -> np.ndarray:
    """Render an analytical ray-cast 3D image of a ``korringa`` cluster.

    Parameters
    ----------
    cluster:
        A ``korringa.Cluster`` (or compatible object/dict with ``positions``,
        ``symbols``, ``z_atomic``, and ``emitter_index``).
    width, height:
        Output image dimensions in pixels.
    elev_deg, azim_deg:
        Camera elevation and azimuth angles in degrees.
    show_emitter:
        If True, highlight the photoemitter with a crisp halo ring.
    show_bonds:
        If True, render dual-colored analytical cylinders between nearest neighbors.
    background:
        Background RGB color tuple in ``0..255``. Defaults to ``(15, 19, 28)`` in
        ``"studio_dark"`` mode and ``(255, 255, 255)`` in ``"vesta"`` mode.
    style:
        ``"studio_dark"`` (default, backward compatible) or ``"vesta"`` (white
        publication background, covalent-radius spheres, crisp silhouette outlines,
        bright studio lighting, and non-destructive crimson emitter ring).
    supersample:
        Integer anti-aliasing factor (e.g. ``2`` renders at ``2x`` and box-averages).
    center, half_extent:
        Optional locked camera framing ``(center_A, half_y_A)`` across before/after pairs.
    show_polyhedra:
        If True, render translucent VESTA-style coordination polyhedra with crisp edges.
    polyhedra_centers:
        Optional list of element symbols to build polyhedra around (defaults to
        bonded centers with ``4 <= CN <= 12`` excluding light H/C/N/O/S/Se/Te/F/Cl).
    polyhedra_alpha:
        Face opacity for coordination polyhedra (``0..1``).
    atom_radius_scale, bond_radius_scale:
        Multiplicative scaling factors for sphere and bond cylinder radii.
    atom_colors:
        Optional ``(N, 3)`` array of RGB albedos in ``0..1`` overriding default
        element colors (useful for height/property coloring in VESTA mode).

    Returns
    -------
    np.ndarray
        Contiguous ``(height, width, 3)`` ``uint8`` RGB array.
    """
    style_tok = str(style).strip().lower()
    is_vesta = style_tok == "vesta"
    ss = max(1, min(3, int(supersample)))
    w_out = max(1, int(width))
    h_out = max(1, int(height))
    w = w_out * ss
    h = h_out * ss
    if background is None:
        bg_rgb = (255, 255, 255) if is_vesta else (15, 19, 28)
    else:
        bg_rgb = background
    bg = np.clip(np.asarray(bg_rgb, dtype=np.float64).reshape(3), 0.0, 255.0) / 255.0

    img = np.empty((h, w, 3), dtype=np.float64)
    img[:, :, :] = bg[None, None, :]

    pos, symbols, z_arr, em_idx, rmt = _extract_cluster_arrays(cluster)
    n = pos.shape[0]
    if n == 0:
        return np.ascontiguousarray(np.round(img[:h_out, :w_out] * 255.0).astype(np.uint8))

    if not is_vesta:
        # Subtle vertical studio gradient on dark background for visual depth
        gy = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None, None]
        img[:, :, :] = np.clip(bg[None, None, :] * (1.18 - 0.30 * gy), 0.0, 1.0)

    # Surface / bulk classification (for selective bonds, layer shading, and surface ring)
    z_surf_plane, surface_mask, bulk_mask, surf_center_xy, surf_radius = _detect_surface_and_bulk(
        pos, symbols, z_arr
    )

    # Per-atom colors and radii
    if atom_colors is not None:
        ac = np.asarray(atom_colors, dtype=np.float64)
        if ac.shape != (n, 3):
            raise ValueError(f"atom_colors must have shape ({n}, 3), got {ac.shape}")
        albedos = np.clip(ac, 0.0, 1.0)
    else:
        albedos = np.vstack([_site_color01(symbols[i], int(z_arr[i])) for i in range(n)])
    if highlight_surface_layer and np.any(bulk_mask):
        fade_tgt = np.array([0.82, 0.85, 0.89]) if is_vesta else np.array([0.18, 0.22, 0.28])
        fade_w = 0.42 if is_vesta else 0.45
        albedos[bulk_mask] = (1.0 - fade_w) * albedos[bulk_mask] + fade_w * fade_tgt[None, :]
    radii = _radii_for_style(z_arr, symbols, rmt, style_tok, atom_radius_scale)
    if show_emitter:
        if highlight_emitter_color:
            albedos[em_idx] = np.clip(np.asarray(emitter_color, dtype=np.float64).reshape(3), 0.0, 1.0)
            radii[em_idx] *= 1.08 if is_vesta else 1.14
        elif is_vesta:
            # Preserve true element color (VESTA style) with crisp crimson halo
            radii[em_idx] *= 1.08
        else:
            albedos[em_idx] = 0.22 * albedos[em_idx] + 0.78 * _EMITTER_GOLD
            radii[em_idx] *= 1.14

    R_cam = _camera_basis(elev_deg, azim_deg)
    c_arr, half_y, px_per_ang = compute_camera_frame(
        cluster,
        elev_deg=elev_deg,
        azim_deg=azim_deg,
        width=w,
        height=h,
        style=style_tok,
        atom_radius_scale=atom_radius_scale,
        show_emitter=show_emitter,
        center=center,
        half_extent=half_extent,
    )
    pos_cam = (pos - c_arr[None, :]) @ R_cam

    aspect = float(w) / float(h)
    half_x = half_y * aspect

    xs = np.linspace(-half_x, half_x, w, dtype=np.float64)
    ys = np.linspace(half_y, -half_y, h, dtype=np.float64)  # top row = +y_up

    z_buf = np.full((h, w), -1e12, dtype=np.float64)
    n_buf = np.zeros((h, w, 3), dtype=np.float64)
    c_buf = np.zeros((h, w, 3), dtype=np.float64)
    sp_buf = np.full((h, w), 42.0, dtype=np.float64)
    ss_buf = np.full((h, w), 0.36, dtype=np.float64)
    hit_mask = np.zeros((h, w), dtype=bool)
    is_bond_buf = np.zeros((h, w), dtype=bool)

    # 1. Exact analytical ray-sphere intersection
    for i in range(n):
        cx, cy, cz = float(pos_cam[i, 0]), float(pos_cam[i, 1]), float(pos_cam[i, 2])
        r = float(radii[i])
        r2 = r * r
        ix0 = max(0, int(math.floor((cx - r + half_x) * px_per_ang)) - 1)
        ix1 = min(w, int(math.ceil((cx + r + half_x) * px_per_ang)) + 1)
        iy0 = max(0, int(math.floor((half_y - (cy + r)) * px_per_ang)) - 1)
        iy1 = min(h, int(math.ceil((half_y - (cy - r)) * px_per_ang)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        dx, dy = np.broadcast_arrays(xs[ix0:ix1][None, :] - cx, ys[iy0:iy1][:, None] - cy)
        d2 = dx * dx + dy * dy
        inside = d2 <= r2
        if not np.any(inside):
            continue
        dz = np.sqrt(np.maximum(0.0, r2 - np.where(inside, d2, r2)))
        z_hit = cz + dz

        sub_z = z_buf[iy0:iy1, ix0:ix1]
        upd = inside & (z_hit > sub_z)
        if not np.any(upd):
            continue

        sub_z[upd] = z_hit[upd]
        hit_mask[iy0:iy1, ix0:ix1][upd] = True
        is_bond_buf[iy0:iy1, ix0:ix1][upd] = False
        c_buf[iy0:iy1, ix0:ix1][upd] = albedos[i]
        is_em = show_emitter and (i == em_idx)
        if is_vesta:
            sp_buf[iy0:iy1, ix0:ix1][upd] = 88.0 if is_em else 78.0
            ss_buf[iy0:iy1, ix0:ix1][upd] = 0.34 if is_em else 0.28
        else:
            sp_buf[iy0:iy1, ix0:ix1][upd] = 64.0 if is_em else 40.0
            ss_buf[iy0:iy1, ix0:ix1][upd] = 0.42 if is_em else 0.26

        n_sub = n_buf[iy0:iy1, ix0:ix1]
        n_sub[upd, 0] = dx[upd] / r
        n_sub[upd, 1] = dy[upd] / r
        n_sub[upd, 2] = dz[upd] / r

    bonds = (
        _compute_bonds(
            pos,
            z_arr,
            symbols=symbols,
            bond_mode=bond_mode,
            surface_mask=surface_mask,
            bulk_mask=bulk_mask,
            em_idx=em_idx,
        )
        if ((show_bonds or show_polyhedra) and n >= 2)
        else []
    )

    # 2. Analytical ray-cylinder intersection for dual-colored nearest-neighbor bonds
    if show_bonds and bonds:
        r_bond = (0.105 if is_vesta else 0.115) * max(0.1, float(bond_radius_scale))
        rb2 = r_bond * r_bond
        for a, b in bonds:
            pa = pos_cam[a]
            pb = pos_cam[b]
            ab = pb - pa
            blen = float(np.linalg.norm(ab))
            if blen < 1e-6:
                continue
            ax_u = ab / blen
            vx = -ax_u[2] * ax_u[0]
            vy = -ax_u[2] * ax_u[1]
            vz = 1.0 - ax_u[2] * ax_u[2]
            v_dot_v = vx * vx + vy * vy + vz * vz
            if v_dot_v < 1e-9:
                continue

            min_x = min(pa[0], pb[0]) - r_bond
            max_x = max(pa[0], pb[0]) + r_bond
            min_y = min(pa[1], pb[1]) - r_bond
            max_y = max(pa[1], pb[1]) + r_bond
            ix0 = max(0, int(math.floor((min_x + half_x) * px_per_ang)) - 1)
            ix1 = min(w, int(math.ceil((max_x + half_x) * px_per_ang)) + 1)
            iy0 = max(0, int(math.floor((half_y - max_y) * px_per_ang)) - 1)
            iy1 = min(h, int(math.ceil((half_y - min_y) * px_per_ang)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            rx, ry = np.broadcast_arrays(xs[ix0:ix1][None, :] - pa[0], ys[iy0:iy1][:, None] - pa[1])
            rz = -pa[2]
            rdot = rx * ax_u[0] + ry * ax_u[1] + rz * ax_u[2]
            ux = rx - rdot * ax_u[0]
            uy = ry - rdot * ax_u[1]
            uz = rz - rdot * ax_u[2]

            q1 = ux * vx + uy * vy + uz * vz
            q0 = ux * ux + uy * uy + uz * uz - rb2
            disc = q1 * q1 - v_dot_v * q0
            hit_c = disc >= 0.0
            if not np.any(hit_c):
                continue

            t_hit = (-q1 + np.sqrt(np.maximum(0.0, disc))) / v_dot_v
            s_proj = rx * ax_u[0] + ry * ax_u[1] + (t_hit - pa[2]) * ax_u[2]
            valid = hit_c & (s_proj >= 0.0) & (s_proj <= blen)
            if not np.any(valid):
                continue

            sub_z = z_buf[iy0:iy1, ix0:ix1]
            upd = valid & (t_hit > sub_z)
            if not np.any(upd):
                continue

            sub_z[upd] = t_hit[upd]
            hit_mask[iy0:iy1, ix0:ix1][upd] = True
            is_bond_buf[iy0:iy1, ix0:ix1][upd] = True
            s_u = s_proj[upd]
            first_half = (s_u <= 0.5 * blen)[:, None]
            c_hit = np.where(first_half, albedos[a][None, :], albedos[b][None, :]) * (
                0.90 if is_vesta else 0.88
            )
            c_buf[iy0:iy1, ix0:ix1][upd] = c_hit
            sp_buf[iy0:iy1, ix0:ix1][upd] = 52.0 if is_vesta else 24.0
            ss_buf[iy0:iy1, ix0:ix1][upd] = 0.16 if is_vesta else 0.22

            qx = rx[upd] - s_u * ax_u[0]
            qy = ry[upd] - s_u * ax_u[1]
            qz = (t_hit[upd] - pa[2]) - s_u * ax_u[2]
            qn = np.sqrt(np.maximum(qx * qx + qy * qy + qz * qz, 1e-18))
            n_sub = n_buf[iy0:iy1, ix0:ix1]
            n_sub[upd, 0] = qx / qn
            n_sub[upd, 1] = qy / qn
            n_sub[upd, 2] = qz / qn

    # 3. Three-point Phong shading + subtle atmospheric depth cue (+ crisp VESTA silhouette outlines)
    L_key = np.array([-0.46, 0.62, 0.64], dtype=np.float64)
    L_key /= np.linalg.norm(L_key)
    L_fill = np.array([0.70, 0.18, 0.48], dtype=np.float64)
    L_fill /= np.linalg.norm(L_fill)
    V_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if np.any(hit_mask):
        hy, hx = np.where(hit_mask)
        pz = z_buf[hy, hx]
        N = n_buf[hy, hx]
        albedo = c_buf[hy, hx]
        spow = sp_buf[hy, hx]
        sstr = ss_buf[hy, hx]

        H_key = (L_key + V_dir) / np.linalg.norm(L_key + V_dir)
        H_fill = (L_fill + V_dir) / np.linalg.norm(L_fill + V_dir)

        diff_key = np.maximum(0.0, N @ L_key)
        diff_fill = np.maximum(0.0, N @ L_fill)
        spec_key = (np.maximum(0.0, N @ H_key) ** spow) * sstr
        spec_fill = (np.maximum(0.0, N @ H_fill) ** (0.5 * spow)) * (0.30 * sstr)

        if is_vesta:
            lit = (
                albedo * (0.28 + 0.56 * diff_key[:, None] + 0.16 * diff_fill[:, None])
                + spec_key[:, None] * np.array([1.0, 1.0, 1.0])
                + spec_fill[:, None] * np.array([0.92, 0.96, 1.0])
            )
            # Crisp dark VESTA-style Fresnel silhouette outline on spheres & bond cylinders
            nz = np.maximum(0.0, N[:, 2])
            is_b = is_bond_buf[hy, hx]
            edge_thr = np.where(is_b, 0.34, 0.42)
            edge_t = np.clip((edge_thr - nz) / 0.16, 0.0, 1.0)
            outline_col = np.array([0.08, 0.11, 0.16], dtype=np.float64)
            edge_mix = np.where(is_b, 0.62, 0.78) * edge_t
            lit = lit * (1.0 - edge_mix[:, None]) + outline_col[None, :] * edge_mix[:, None]
            fog_max = 0.10
        else:
            rim = (np.maximum(0.0, 1.0 - np.abs(N @ V_dir)) ** 2.4) * 0.24
            lit = (
                albedo * (0.24 + 0.78 * diff_key[:, None] + 0.24 * diff_fill[:, None])
                + spec_key[:, None] * np.array([1.0, 0.98, 0.94])
                + spec_fill[:, None] * np.array([0.82, 0.90, 1.0])
                + rim[:, None] * (0.35 + 0.65 * albedo)
            )
            fog_max = 0.28

        z_min = float(pos_cam[:, 2].min())
        z_max = float(pos_cam[:, 2].max())
        depth_t = np.clip((z_max - pz) / max(z_max - z_min, 1.0), 0.0, 1.0)
        fog = fog_max * depth_t[:, None]
        lit = lit * (1.0 - fog) + bg[None, :] * fog
        img[hy, hx] = np.clip(lit, 0.0, 1.0)

    # 3b. Optional translucent VESTA-style coordination polyhedra (respects z_buf)
    if show_polyhedra and bonds and polyhedra_alpha > 1e-3:
        adj: list[list[int]] = [[] for _ in range(n)]
        for a, b in bonds:
            adj[a].append(b)
            adj[b].append(a)
        non_centers = {"H", "B", "C", "N", "O", "F", "S", "Cl", "Se", "Br", "Te", "I", "X"}
        allow_set = None if polyhedra_centers is None else {str(s).strip() for s in polyhedra_centers}
        tri_items: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        edge_items: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        p_alpha = max(0.0, min(0.85, float(polyhedra_alpha)))
        for idx in range(n):
            sym = symbols[idx].strip()
            if allow_set is not None:
                if sym not in allow_set:
                    continue
            elif sym in non_centers or int(z_arr[idx]) <= 0:
                continue
            nbs = adj[idx]
            if len(nbs) < 4 or len(nbs) > 12:
                continue
            lig_cam = pos_cam[nbs]
            tris, edges = _build_polyhedron_faces(pos_cam[idx], lig_cam)
            if not tris:
                continue
            base_c = albedos[idx]
            edge_c = np.clip(base_c * 0.48, 0.0, 1.0)
            for i0, i1, i2, n_f in tris:
                v0, v1, v2 = lig_cam[i0], lig_cam[i1], lig_cam[i2]
                # Orient normal toward viewer for double-sided translucent shading
                nf_use = n_f if n_f[2] >= 0.0 else -n_f
                shade = (
                    0.45
                    + 0.50 * max(0.0, float(np.dot(nf_use, L_key)))
                    + 0.16 * max(0.0, float(np.dot(nf_use, L_fill)))
                )
                col_f = np.clip(base_c * shade * 1.12, 0.0, 1.0)
                zc = float((v0[2] + v1[2] + v2[2]) / 3.0)
                tri_items.append((zc, v0, v1, v2, col_f, nf_use))
            for ea, eb in edges:
                edge_items.append((lig_cam[ea], lig_cam[eb], edge_c))

        # Back-to-front painter order respecting solid sphere/bond z_buf
        tri_items.sort(key=lambda item: item[0])
        for _, v0, v1, v2, col_f, _ in tri_items:
            ix0 = max(0, int(math.floor((min(v0[0], v1[0], v2[0]) + half_x) * px_per_ang)))
            ix1 = min(w, int(math.ceil((max(v0[0], v1[0], v2[0]) + half_x) * px_per_ang)) + 1)
            iy0 = max(0, int(math.floor((half_y - max(v0[1], v1[1], v2[1])) * px_per_ang)))
            iy1 = min(h, int(math.ceil((half_y - min(v0[1], v1[1], v2[1])) * px_per_ang)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            denom = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
            if abs(float(denom)) < 1e-10:
                continue
            px_g, py_g = np.broadcast_arrays(xs[ix0:ix1][None, :], ys[iy0:iy1][:, None])
            l0 = ((v1[1] - v2[1]) * (px_g - v2[0]) + (v2[0] - v1[0]) * (py_g - v2[1])) / denom
            l1 = ((v2[1] - v0[1]) * (px_g - v2[0]) + (v0[0] - v2[0]) * (py_g - v2[1])) / denom
            l2 = 1.0 - l0 - l1
            inside_t = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
            if not np.any(inside_t):
                continue
            zt = l0 * v0[2] + l1 * v1[2] + l2 * v2[2]
            vis = inside_t & (zt > z_buf[iy0:iy1, ix0:ix1])
            if not np.any(vis):
                continue
            sub = img[iy0:iy1, ix0:ix1]
            sub[vis] = sub[vis] * (1.0 - p_alpha) + col_f[None, :] * p_alpha

        # Crisp polyhedron edges
        ethick = 0.85 * ss
        for ea, eb, ec in edge_items:
            _rasterize_segment_2d(img, z_buf, xs, ys, half_x, half_y, px_per_ang, ea, eb, ec, 0.78, ethick)

    # 3c. Optional dashed 3D surface-plane ring ("round on the surface")
    if show_surface_plane and int(np.sum(surface_mask)) >= 3:
        n_seg = 96
        th_ring = np.linspace(0.0, 2.0 * math.pi, n_seg + 1, dtype=np.float64)
        ring_w = np.column_stack(
            [
                surf_center_xy[0] + surf_radius * np.cos(th_ring),
                surf_center_xy[1] + surf_radius * np.sin(th_ring),
                np.full(n_seg + 1, z_surf_plane, dtype=np.float64),
            ]
        )
        ring_cam = (ring_w - c_arr[None, :]) @ R_cam
        ring_col = np.array([0.15, 0.45, 0.82]) if is_vesta else np.array([0.22, 0.65, 0.96])
        rthick = 1.6 * ss
        for k_seg in range(n_seg):
            if k_seg % 2 == 0:
                _rasterize_segment_2d(
                    img,
                    z_buf,
                    xs,
                    ys,
                    half_x,
                    half_y,
                    px_per_ang,
                    ring_cam[k_seg],
                    ring_cam[k_seg + 1],
                    ring_col,
                    0.85,
                    rthick,
                )

    # 4. Highlighted emitter halo ring (always visible so emitter identity is clear)
    if show_emitter:
        ex, ey = float(pos_cam[em_idx, 0]), float(pos_cam[em_idx, 1])
        r_em = float(radii[em_idx])
        ring_col = np.array([225.0, 29.0, 72.0], dtype=np.float64) / 255.0 if is_vesta else _EMITTER_RING
        r_inner = r_em * (1.16 if is_vesta else 1.30)
        r_outer = r_em * (1.42 if is_vesta else 1.62)
        r_glow = r_em * (1.72 if is_vesta else 2.05)
        ix0 = max(0, int(math.floor((ex - r_glow + half_x) * px_per_ang)) - 2)
        ix1 = min(w, int(math.ceil((ex + r_glow + half_x) * px_per_ang)) + 2)
        iy0 = max(0, int(math.floor((half_y - (ey + r_glow)) * px_per_ang)) - 2)
        iy1 = min(h, int(math.ceil((half_y - (ey - r_glow)) * px_per_ang)) + 2)
        if ix1 > ix0 and iy1 > iy0:
            dx, dy = np.broadcast_arrays(xs[ix0:ix1][None, :] - ex, ys[iy0:iy1][:, None] - ey)
            dist = np.sqrt(dx * dx + dy * dy)
            r_mid = 0.5 * (r_inner + r_outer)
            half_band = min(0.32 * r_mid, max(0.5 * (r_outer - r_inner), (1.8 * ss) / max(px_per_ang, 1.0)))
            ring_alpha = np.clip(1.0 - np.abs(dist - r_mid) / half_band, 0.0, 1.0) ** 1.4
            glow_alpha = (0.16 if is_vesta else 0.30) * np.exp(
                -(((dist - r_mid) / max(0.28 * r_em, 1e-6)) ** 2)
            )
            alpha = np.clip(np.maximum(ring_alpha * 0.94, glow_alpha), 0.0, 0.95)
            sub = img[iy0:iy1, ix0:ix1]
            sub[:, :, :] = sub * (1.0 - alpha[:, :, None]) + ring_col[None, None, :] * alpha[:, :, None]

    if ss > 1:
        img = img.reshape(h_out, ss, w_out, ss, 3).mean(axis=(1, 3))
    return np.ascontiguousarray(np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8))


def _apply_colormap(t: np.ndarray, colormap: str) -> np.ndarray:
    """Map normalized array ``t`` in ``[0, 1]`` to RGB float array ``(..., 3)``."""
    name = str(colormap).strip().lower()
    stops = _COLORMAP_STOPS.get(name, _COLORMAP_STOPS["inferno"])
    xp = np.array([p[0] for p in stops], dtype=np.float64)
    fp = np.array([p[1] for p in stops], dtype=np.float64)
    tc = np.clip(t, 0.0, 1.0)
    out = np.empty(tc.shape + (3,), dtype=np.float64)
    for ch in range(3):
        out[..., ch] = np.interp(tc, xp, fp[:, ch])
    return out


def render_stereographic_rgb(
    theta_deg: Any,
    phi_deg: Any,
    values: Any,
    *,
    size: int = 400,
    colormap: str = "inferno",
    normalize: bool = True,
) -> np.ndarray:
    """Render a NaN-safe 2D stereographic projection RGB image for PED / XPD data.

    Supports both 2D meshgrid arrays ``(n_theta, n_phi)`` and scattered 1D arrays
    ``(M,)``. Non-finite values (``NaN``, ``+/-inf``) are safely excluded from
    normalization and shaded as dark neutral mask pixels inside the disk.

    Returns
    -------
    np.ndarray
        Contiguous ``(size, size, 3)`` ``uint8`` RGB array.
    """
    n_px = max(16, int(size))
    th = np.asarray(theta_deg, dtype=np.float64)
    ph = np.asarray(phi_deg, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)

    bg_col = np.array([15.0, 19.0, 28.0], dtype=np.float64) / 255.0
    nan_col = np.array([34.0, 41.0, 56.0], dtype=np.float64) / 255.0
    rim_col = np.array([100.0, 116.0, 139.0], dtype=np.float64) / 255.0
    grid_col = np.array([148.0, 163.0, 184.0], dtype=np.float64) / 255.0

    img = np.empty((n_px, n_px, 3), dtype=np.float64)
    img[:, :, :] = bg_col[None, None, :]

    if vals.size == 0 or th.size == 0 or ph.size == 0:
        return np.ascontiguousarray(np.round(img * 255.0).astype(np.uint8))

    # Build stereographic pixel coordinates in [-1, 1] x [-1, 1] (y up)
    lin = np.linspace(-1.08, 1.08, n_px, dtype=np.float64)
    gx, gy = np.meshgrid(lin, -lin)
    rho = np.sqrt(gx * gx + gy * gy)
    inside_disk = rho <= 1.0

    finite_th = th[np.isfinite(th)]
    theta_max = float(np.max(finite_th)) if finite_th.size > 0 else 80.0
    theta_max = max(1.0, min(89.5, theta_max))
    r_max = math.tan(0.5 * math.radians(theta_max))

    # Inverse stereographic projection for each pixel inside the disk
    theta_px = np.degrees(2.0 * np.arctan(np.clip(rho * r_max, 0.0, 1e6)))
    phi_px = np.mod(np.degrees(np.arctan2(gy, gx)), 360.0)

    sampled = np.full((n_px, n_px), np.nan, dtype=np.float64)

    # Handle 1D theta + 1D phi + 2D values cleanly
    if vals.ndim == 2 and th.ndim == 1 and ph.ndim == 1:
        if vals.shape == (th.size, ph.size):
            th, ph = np.meshgrid(th, ph, indexing="ij")
        elif vals.shape == (ph.size, th.size):
            th, ph = np.meshgrid(th, ph, indexing="xy")

    if vals.ndim == 2 and th.shape == vals.shape and ph.shape == vals.shape:
        # Auto-detect transposed indexing="xy" meshgrid
        if vals.shape[0] >= 2 and vals.shape[1] >= 2 and np.ptp(th[:, 0]) < 1e-9 and np.ptp(th[0, :]) > 1e-6:
            th = th.T
            ph = ph.T
            vals = vals.T
        # Regular polar grid -> fast vectorized bilinear interpolation with periodic phi
        th_1d = th[:, 0]
        ph_1d = np.mod(ph[0, :], 360.0)
        # Ensure ascending theta & phi ordering
        th_ord = np.argsort(th_1d)
        ph_ord = np.argsort(ph_1d)
        th_s = th_1d[th_ord]
        ph_s = ph_1d[ph_ord]
        v_s = vals[np.ix_(th_ord, ph_ord)]

        n_th, n_ph = v_s.shape
        if n_th >= 2 and n_ph >= 2:
            th_q = theta_px[inside_disk]
            ph_q = phi_px[inside_disk]

            # Theta fractional index + unmeasured pole mask
            ti = np.interp(th_q, th_s, np.arange(n_th, dtype=np.float64))
            i0 = np.clip(np.floor(ti).astype(np.int32), 0, n_th - 2)
            i1 = i0 + 1
            wt = np.clip(ti - i0, 0.0, 1.0)
            in_th = (th_q >= th_s[0] - 0.5) & (th_q <= th_s[-1] + 0.5)

            # Periodic phi fractional index (only wrap if coverage spans >= 330 deg)
            ph_span = float(ph_s[-1] - ph_s[0])
            if ph_span >= 330.0:
                ph_ext = np.concatenate([ph_s, [ph_s[0] + 360.0]])
                ph_q_wrap = np.where(ph_q < ph_s[0], ph_q + 360.0, ph_q)
                pi_f = np.interp(ph_q_wrap, ph_ext, np.arange(n_ph + 1, dtype=np.float64))
                j0 = np.floor(pi_f).astype(np.int32) % n_ph
                j1 = (j0 + 1) % n_ph
                wp = np.clip(pi_f - np.floor(pi_f), 0.0, 1.0)
                in_ph = np.ones_like(in_th)
            else:
                pi_f = np.interp(ph_q, ph_s, np.arange(n_ph, dtype=np.float64))
                j0 = np.clip(np.floor(pi_f).astype(np.int32), 0, n_ph - 2)
                j1 = j0 + 1
                wp = np.clip(pi_f - j0, 0.0, 1.0)
                in_ph = (ph_q >= ph_s[0] - 1.0) & (ph_q <= ph_s[-1] + 1.0)

            v00 = v_s[i0, j0]
            v01 = v_s[i0, j1]
            v10 = v_s[i1, j0]
            v11 = v_s[i1, j1]

            # NaN-aware weighted bilinear blend
            w00 = (1.0 - wt) * (1.0 - wp) * np.isfinite(v00)
            w01 = (1.0 - wt) * wp * np.isfinite(v01)
            w10 = wt * (1.0 - wp) * np.isfinite(v10)
            w11 = wt * wp * np.isfinite(v11)
            wsum = w00 + w01 + w10 + w11
            acc = (
                w00 * np.where(np.isfinite(v00), v00, 0.0)
                + w01 * np.where(np.isfinite(v01), v01, 0.0)
                + w10 * np.where(np.isfinite(v10), v10, 0.0)
                + w11 * np.where(np.isfinite(v11), v11, 0.0)
            )
            out_q = np.where((wsum > 1e-12) & in_th & in_ph, acc / np.maximum(wsum, 1e-12), np.nan)
            sampled[inside_disk] = out_q
        elif n_th == 1 and n_ph >= 1:
            ph_q = phi_px[inside_disk]
            j = np.argmin(np.abs(np.mod(ph_q[:, None] - ph_s[None, :] + 180.0, 360.0) - 180.0), axis=1)
            sampled[inside_disk] = v_s[0, j]
    else:
        # Scattered 1D points -> nearest-neighbor projection preserving NaN holes
        th_f = th.ravel()
        ph_f = ph.ravel()
        v_f = vals.ravel()
        m = min(th_f.size, ph_f.size, v_f.size)
        th_f, ph_f, v_f = th_f[:m], ph_f[:m], v_f[:m]
        ok_coord = np.isfinite(th_f) & np.isfinite(ph_f)
        if np.any(ok_coord):
            rr = np.tan(0.5 * np.radians(th_f[ok_coord])) / r_max
            pr = np.radians(ph_f[ok_coord])
            sx = rr * np.cos(pr)
            sy = rr * np.sin(pr)
            sv = v_f[ok_coord]

            qy = gy[inside_disk]
            qx = gx[inside_disk]
            # Chunked nearest-neighbor search to keep memory bounded
            out_q = np.empty(qx.size, dtype=np.float64)
            chunk = 4096
            for start in range(0, qx.size, chunk):
                stop = min(qx.size, start + chunk)
                dx = qx[start:stop, None] - sx[None, :]
                dy = qy[start:stop, None] - sy[None, :]
                idx = np.argmin(dx * dx + dy * dy, axis=1)
                out_q[start:stop] = sv[idx]
            sampled[inside_disk] = out_q

    # Shade finite values inside disk
    img[inside_disk] = nan_col
    fin_mask = inside_disk & np.isfinite(sampled)
    if np.any(fin_mask):
        fv = sampled[fin_mask]
        if normalize:
            vmin = float(np.min(fv))
            vmax = float(np.max(fv))
            if vmax - vmin > 1e-15:
                norm_v = (fv - vmin) / (vmax - vmin)
            else:
                norm_v = np.full_like(fv, 0.5)
        else:
            norm_v = np.clip(fv, 0.0, 1.0)
        img[fin_mask] = _apply_colormap(norm_v, colormap)

    # Subtle polar guide rings (e.g., 30 deg, 60 deg) and outer rim border
    px_step = 2.16 / max(n_px - 1, 1)
    for ring_deg in (30.0, 60.0):
        if ring_deg < theta_max - 2.0:
            r_ring = math.tan(0.5 * math.radians(ring_deg)) / r_max
            rmask = np.abs(rho - r_ring) <= 0.75 * px_step
            img[rmask] = 0.72 * img[rmask] + 0.28 * grid_col

    rim_mask = np.abs(rho - 1.0) <= 1.25 * px_step
    img[rim_mask] = rim_col

    return np.ascontiguousarray(np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8))


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def save_png(rgb: np.ndarray, path: Union[str, Path]) -> Path:
    """Write a ``uint8`` RGB ``(H, W, 3)`` or RGBA ``(H, W, 4)`` array as a PNG file.

    Uses strictly Python stdlib ``struct`` and ``zlib`` (zero image library dependency).
    """
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected image array with shape (H, W, 3) or (H, W, 4), got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)

    arr = np.ascontiguousarray(arr)
    height, width, channels = arr.shape
    color_type = 2 if channels == 3 else 6

    # Prepend PNG filter byte 0 (None) to each scanline
    filter_col = np.zeros((height, 1), dtype=np.uint8)
    raw = np.hstack([filter_col, arr.reshape(height, width * channels)]).tobytes()
    compressed = zlib.compress(raw, level=6)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png_bytes)
    return out_path


__all__ = [
    "compute_camera_frame",
    "render_cluster_rgb",
    "render_stereographic_rgb",
    "save_png",
]
