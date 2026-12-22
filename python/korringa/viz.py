"""Pure-NumPy headless 3D cluster and stereographic diffraction visualization for ``korringa``.

Provides zero-external-renderer visualizations using strictly NumPy and the Python
standard library (no ``matplotlib``, ``Pillow``, ``scipy``, or OpenGL dependency):

- ``render_cluster_rgb``: Analytical sphere ray-caster and z-buffer with CPK-inspired
  colors, dual-colored bond cylinders, Phong studio lighting, depth cueing, and a
  highlighted emitter ring.
- ``render_stereographic_rgb``: NaN-safe 2D stereographic projection renderer for
  PED / XPD diffraction maps with built-in perceptually inspired colormaps.
- ``save_png``: Pure-stdlib PNG writer using ``struct`` and ``zlib``.

SPDX-License-Identifier: MIT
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
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"Expected cluster positions with shape (N, 3), got {pos.shape}")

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
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "K": 2.03, "Ca": 1.76,
    "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32,
    "Zn": 1.22, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75,
    "Nb": 1.64, "Mo": 1.54, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "In": 1.42, "Sn": 1.39, "Sb": 1.39,
    "Te": 1.38, "I": 1.39, "Cs": 2.44, "Ba": 2.15, "Hf": 1.75, "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44,
    "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Pb": 1.46, "Bi": 1.48,
}


def _compute_bonds(
    pos: np.ndarray,
    z_arr: np.ndarray,
    symbols: list[str] | None = None,
    max_atoms: int = 1200,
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
    return bonds


def render_cluster_rgb(
    cluster: Any,
    *,
    width: int = 640,
    height: int = 480,
    elev_deg: float = 22.0,
    azim_deg: float = 35.0,
    show_emitter: bool = True,
    show_bonds: bool = True,
    background: Tuple[int, int, int] = (15, 19, 28),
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
        If True, highlight the photoemitter with a warm gold tint and crisp halo ring.
    show_bonds:
        If True, render dual-colored analytical cylinders between nearest neighbors.
    background:
        Background RGB color tuple in ``0..255``.

    Returns
    -------
    np.ndarray
        Contiguous ``(height, width, 3)`` ``uint8`` RGB array.
    """
    w = max(1, int(width))
    h = max(1, int(height))
    bg = np.clip(np.asarray(background, dtype=np.float64).reshape(3), 0.0, 255.0) / 255.0

    img = np.empty((h, w, 3), dtype=np.float64)
    img[:, :, :] = bg[None, None, :]

    pos, symbols, z_arr, em_idx, rmt = _extract_cluster_arrays(cluster)
    n = pos.shape[0]
    if n == 0:
        return np.ascontiguousarray(np.round(img * 255.0).astype(np.uint8))

    # Subtle vertical studio gradient on background for visual depth
    gy = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None, None]
    grad = np.clip(bg[None, None, :] * (1.18 - 0.30 * gy), 0.0, 1.0)
    img[:, :, :] = grad

    # Per-atom colors and radii
    albedos = np.vstack([_site_color01(symbols[i], int(z_arr[i])) for i in range(n)])
    if rmt is not None:
        radii = np.clip(0.46 * rmt, 0.32, 0.72)
    else:
        radii = np.where(
            z_arr == 0,
            0.34,
            np.clip(0.32 + 0.0046 * np.clip(z_arr, 1, 92), 0.36, 0.62),
        )
    if show_emitter:
        albedos[em_idx] = 0.22 * albedos[em_idx] + 0.78 * _EMITTER_GOLD
        radii[em_idx] *= 1.14

    R_cam = _camera_basis(elev_deg, azim_deg)
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    pos_cam = (pos - center[None, :]) @ R_cam

    # Framing scaled so cluster fits comfortably in both dimensions
    aspect = float(w) / float(h)
    ext_x = float(np.max(np.abs(pos_cam[:, 0]) + radii))
    ext_y = float(np.max(np.abs(pos_cam[:, 1]) + radii))
    pad_r = float(np.max(radii)) * 0.65 + 0.55
    half_y = max(ext_y, ext_x / max(aspect, 1e-6), 1.6) + pad_r
    half_x = half_y * aspect
    px_per_ang = 0.5 * w / half_x

    xs = np.linspace(-half_x, half_x, w, dtype=np.float64)
    ys = np.linspace(half_y, -half_y, h, dtype=np.float64)  # top row = +y_up

    z_buf = np.full((h, w), -1e12, dtype=np.float64)
    n_buf = np.zeros((h, w, 3), dtype=np.float64)
    c_buf = np.zeros((h, w, 3), dtype=np.float64)
    sp_buf = np.full((h, w), 42.0, dtype=np.float64)
    ss_buf = np.full((h, w), 0.36, dtype=np.float64)
    hit_mask = np.zeros((h, w), dtype=bool)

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
        c_buf[iy0:iy1, ix0:ix1][upd] = albedos[i]
        is_em = show_emitter and (i == em_idx)
        sp_buf[iy0:iy1, ix0:ix1][upd] = 64.0 if is_em else 40.0
        ss_buf[iy0:iy1, ix0:ix1][upd] = 0.62 if is_em else 0.34

        n_sub = n_buf[iy0:iy1, ix0:ix1]
        n_sub[upd, 0] = dx[upd] / r
        n_sub[upd, 1] = dy[upd] / r
        n_sub[upd, 2] = dz[upd] / r

    # 2. Analytical ray-cylinder intersection for dual-colored nearest-neighbor bonds
    if show_bonds and n >= 2:
        bonds = _compute_bonds(pos, z_arr, symbols=symbols)
        r_bond = 0.115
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
            s_u = s_proj[upd]
            first_half = (s_u <= 0.5 * blen)[:, None]
            c_hit = np.where(first_half, albedos[a][None, :], albedos[b][None, :]) * 0.88
            c_buf[iy0:iy1, ix0:ix1][upd] = c_hit
            sp_buf[iy0:iy1, ix0:ix1][upd] = 24.0
            ss_buf[iy0:iy1, ix0:ix1][upd] = 0.22

            qx = rx[upd] - s_u * ax_u[0]
            qy = ry[upd] - s_u * ax_u[1]
            qz = (t_hit[upd] - pa[2]) - s_u * ax_u[2]
            qn = np.sqrt(np.maximum(qx * qx + qy * qy + qz * qz, 1e-18))
            n_sub = n_buf[iy0:iy1, ix0:ix1]
            n_sub[upd, 0] = qx / qn
            n_sub[upd, 1] = qy / qn
            n_sub[upd, 2] = qz / qn

    # 3. Three-point Phong shading + subtle atmospheric depth cue
    if np.any(hit_mask):
        hy, hx = np.where(hit_mask)
        pz = z_buf[hy, hx]
        N = n_buf[hy, hx]
        albedo = c_buf[hy, hx]
        spow = sp_buf[hy, hx]
        sstr = ss_buf[hy, hx]

        L_key = np.array([-0.46, 0.62, 0.64], dtype=np.float64)
        L_key /= np.linalg.norm(L_key)
        L_fill = np.array([0.70, 0.18, 0.48], dtype=np.float64)
        L_fill /= np.linalg.norm(L_fill)
        V_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        H_key = (L_key + V_dir) / np.linalg.norm(L_key + V_dir)
        H_fill = (L_fill + V_dir) / np.linalg.norm(L_fill)

        diff_key = np.maximum(0.0, N @ L_key)
        diff_fill = np.maximum(0.0, N @ L_fill)
        spec_key = (np.maximum(0.0, N @ H_key) ** spow) * sstr
        spec_fill = (np.maximum(0.0, N @ H_fill) ** (0.5 * spow)) * (0.30 * sstr)
        rim = (np.maximum(0.0, 1.0 - np.abs(N @ V_dir)) ** 2.4) * 0.24

        lit = (
            albedo * (0.24 + 0.78 * diff_key[:, None] + 0.24 * diff_fill[:, None])
            + spec_key[:, None] * np.array([1.0, 0.98, 0.94])
            + spec_fill[:, None] * np.array([0.82, 0.90, 1.0])
            + rim[:, None] * (0.35 + 0.65 * albedo)
        )

        # Depth cue fades far atoms gently toward background
        z_min = float(pos_cam[:, 2].min())
        z_max = float(pos_cam[:, 2].max())
        depth_t = np.clip((z_max - pz) / max(z_max - z_min, 1.0), 0.0, 1.0)
        fog = 0.28 * depth_t[:, None]
        lit = lit * (1.0 - fog) + bg[None, :] * fog
        img[hy, hx] = np.clip(lit, 0.0, 1.0)

    # 4. Highlighted emitter halo ring (always visible so emitter identity is clear)
    if show_emitter:
        ex, ey = float(pos_cam[em_idx, 0]), float(pos_cam[em_idx, 1])
        r_em = float(radii[em_idx])
        r_inner = r_em * 1.30
        r_outer = r_em * 1.62
        r_glow = r_em * 2.05
        ix0 = max(0, int(math.floor((ex - r_glow + half_x) * px_per_ang)) - 2)
        ix1 = min(w, int(math.ceil((ex + r_glow + half_x) * px_per_ang)) + 2)
        iy0 = max(0, int(math.floor((half_y - (ey + r_glow)) * px_per_ang)) - 2)
        iy1 = min(h, int(math.ceil((half_y - (ey - r_glow)) * px_per_ang)) + 2)
        if ix1 > ix0 and iy1 > iy0:
            dx, dy = np.broadcast_arrays(xs[ix0:ix1][None, :] - ex, ys[iy0:iy1][:, None] - ey)
            dist = np.sqrt(dx * dx + dy * dy)
            r_mid = 0.5 * (r_inner + r_outer)
            half_band = min(0.32 * r_mid, max(0.5 * (r_outer - r_inner), 1.6 / max(px_per_ang, 1.0)))
            ring_alpha = np.clip(1.0 - np.abs(dist - r_mid) / half_band, 0.0, 1.0) ** 1.4
            glow_alpha = 0.30 * np.exp(-((dist - r_mid) / max(0.32 * r_em, 1e-6)) ** 2)
            alpha = np.clip(np.maximum(ring_alpha * 0.92, glow_alpha), 0.0, 0.95)
            sub = img[iy0:iy1, ix0:ix1]
            sub[:, :, :] = sub * (1.0 - alpha[:, :, None]) + _EMITTER_RING[None, None, :] * alpha[:, :, None]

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
    "render_cluster_rgb",
    "render_stereographic_rgb",
    "save_png",
]
