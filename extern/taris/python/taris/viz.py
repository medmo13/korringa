"""Publication-quality ray-traced cluster visualization, interactive 3D viewer, and quick diagnostic plots.

Implements a zero-external-renderer analytical 3D ray tracer (NumPy + Pillow 2x SSAA)
producing VESTA / OVITO-style crystal renders with three-point studio lighting, exact
analytic ambient occlusion, ray-traced cast shadows, dual-colored bond cylinders,
translucent coordination polyhedra, and Fresnel glass spheres for Z=0 empty spheres.
Includes interactive 3D viewing (`matplotlib` with live orbit/toggles, `ase gui`,
and offline Phong-shaded HTML5), POV-Ray `.pov` scene export, one-line result plots,
and full global/context/environment enable-disable controls for HPC batch workflows.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import webbrowser
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from .constants import BOHR_TO_ANGSTROM, RY_TO_EV

_VIZ_OVERRIDE: bool | None = None

# Desaturated studio/VESTA-calibrated element palette (normalized sRGB hex)
_VESTA_COLORS: dict[str, str] = {
    "X": "#22B8CF",
    "H": "#F1F5F9",
    "He": "#D1FAE5",
    "Li": "#A87FD6",
    "Be": "#65C466",
    "B": "#E89973",
    "C": "#4A515B",
    "N": "#4B74C4",
    "O": "#D64541",
    "F": "#66C296",
    "Na": "#8E70C9",
    "Mg": "#63B85B",
    "Al": "#9AA5B4",
    "Si": "#3E70B3",
    "P": "#D97B3B",
    "S": "#D9B93B",
    "Cl": "#4DA862",
    "Ti": "#8E9BAA",
    "Fe": "#B86E3B",
    "Co": "#C95B7A",
    "Ni": "#499B78",
    "Cu": "#C4754B",
    "Zn": "#72829A",
    "Ga": "#9E77B8",
    "Ge": "#6D8C78",
    "As": "#7B61B3",
    "Se": "#DE853F",
    "Ag": "#BCC6D2",
    "Pt": "#758090",
    "Au": "#D9A438",
    "W": "#4B86B4",
}

_LAYER_PALETTE = [
    "#3E70B3",
    "#479E82",
    "#C86446",
    "#8E6CB8",
    "#C99B3B",
    "#5A8F9E",
    "#5C6776",
]

_FALLBACK_PALETTE = [
    "#4B74C4",
    "#479E82",
    "#D97B3B",
    "#8E6CB8",
    "#C95B7A",
    "#5A8F9E",
    "#6E9E52",
]

_ABSORBER_GOLD = "#DF9F2B"


def _hex_to_rgb01(hx: str) -> np.ndarray:
    s = hx.lstrip("#")
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float64) / 255.0


def _parse_env_bool(val: str) -> bool | None:
    s = val.strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    return None


def enable() -> None:
    """Globally enable interactive Taris visualization pop-ups."""
    global _VIZ_OVERRIDE
    _VIZ_OVERRIDE = True


def disable() -> None:
    """Globally disable interactive Taris visualization pop-ups (HPC/batch safe)."""
    global _VIZ_OVERRIDE
    _VIZ_OVERRIDE = False


def set_enabled(flag: bool) -> None:
    """Set global visualization state explicitly."""
    global _VIZ_OVERRIDE
    _VIZ_OVERRIDE = bool(flag)


def reset() -> None:
    """Clear explicit global override so environment variables control defaults."""
    global _VIZ_OVERRIDE
    _VIZ_OVERRIDE = None


def is_enabled() -> bool:
    """Return True if interactive visualization pop-ups are currently enabled."""
    if _VIZ_OVERRIDE is not None:
        return _VIZ_OVERRIDE
    no_viz = os.environ.get("TARIS_NO_VIZ")
    if no_viz is not None:
        parsed = _parse_env_bool(no_viz)
        if parsed is True:
            return False
    viz = os.environ.get("TARIS_VIZ")
    if viz is not None:
        parsed = _parse_env_bool(viz)
        if parsed is not None:
            return parsed
    return True


@contextlib.contextmanager
def disabled() -> Iterator[None]:
    """Context manager that temporarily disables interactive Taris pop-ups."""
    global _VIZ_OVERRIDE
    prev = _VIZ_OVERRIDE
    _VIZ_OVERRIDE = False
    try:
        yield
    finally:
        _VIZ_OVERRIDE = prev


@contextlib.contextmanager
def enabled() -> Iterator[None]:
    """Context manager that temporarily enables interactive Taris pop-ups."""
    global _VIZ_OVERRIDE
    prev = _VIZ_OVERRIDE
    _VIZ_OVERRIDE = True
    try:
        yield
    finally:
        _VIZ_OVERRIDE = prev


def has_display() -> bool:
    """Return True if a GUI display server is available for interactive pop-ups."""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def _effective_show(explicit: bool | None) -> bool:
    flag = is_enabled() if explicit is None else bool(explicit)
    return flag and has_display()


def _coerce_cluster(cluster_or_obj: Any):
    from .muffintin import Cluster

    if isinstance(cluster_or_obj, Cluster):
        return cluster_or_obj
    return Cluster.from_structure(cluster_or_obj)


def _element_color(sym: str, z: int) -> str:
    if z == 0 or sym == "X":
        return _VESTA_COLORS["X"]
    if sym in _VESTA_COLORS:
        return _VESTA_COLORS[sym]
    return _FALLBACK_PALETTE[abs(int(z)) % len(_FALLBACK_PALETTE)]


def _assign_layers(z_coords: np.ndarray, is_es: np.ndarray, tol: float = 0.35) -> np.ndarray:
    """Group real atoms into surface-to-bulk z-layers (index 0 = topmost layer)."""
    real_idx = np.where(~is_es)[0]
    layers = np.full(z_coords.shape[0], -1, dtype=np.int32)
    if real_idx.size == 0:
        return layers
    order = real_idx[np.argsort(-z_coords[real_idx])]
    layer_id = 0
    ref_z = float(z_coords[order[0]])
    for i in order:
        zi = float(z_coords[i])
        if abs(zi - ref_z) > tol:
            layer_id += 1
            ref_z = zi
        layers[i] = layer_id
    return layers


def _compute_bonds(
    pos: np.ndarray,
    is_es: np.ndarray,
    cutoff: float | None = None,
    z_nums: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Return nearest-neighbor bond pairs among real atoms (Z > 0) using element covalent radii."""
    real = np.where(~is_es)[0]
    if real.size < 2:
        return []
    pr = pos[real]
    diff = pr[:, None, :] - pr[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dmat, np.inf)

    pairs: list[tuple[int, int]] = []
    if cutoff is None and z_nums is not None:
        from ase.data import covalent_radii

        zr = np.asarray(z_nums[real], dtype=np.int32)
        rcov = np.array(
            [covalent_radii[min(max(int(z), 1), len(covalent_radii) - 1)] for z in zr], dtype=np.float64
        )
        cut_mat = 1.18 * (rcov[:, None] + rcov[None, :])
        for a in range(real.size):
            for b in range(a + 1, real.size):
                if dmat[a, b] <= cut_mat[a, b]:
                    pairs.append((int(real[a]), int(real[b])))
        return pairs

    nn_min = float(np.min(dmat))
    rcut = cutoff if cutoff is not None else min(3.35, 1.24 * nn_min)
    for a in range(real.size):
        for b in range(a + 1, real.size):
            if dmat[a, b] <= rcut:
                pairs.append((int(real[a]), int(real[b])))
    return pairs


def _resolve_colors_and_sizes(
    cl,
    color_by: str,
    muffintin: Any | None,
    *,
    highlight_absorber: bool = True,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    z_nums = cl.atomic_numbers
    is_es = z_nums == 0
    pos = cl.positions_angstrom
    layers = _assign_layers(pos[:, 2], is_es)
    proto_ids = np.asarray(muffintin.atom_to_proto, dtype=np.int32) if muffintin is not None else None

    mode = str(color_by).strip().lower()
    if mode not in {"element", "layer", "prototype"}:
        raise ValueError(f"Unsupported color_by='{color_by}'. Expected 'element', 'layer', or 'prototype'.")

    colors: list[str] = []
    for i, (sym, z) in enumerate(zip(cl.symbols, z_nums)):
        if is_es[i]:
            colors.append(_VESTA_COLORS["X"])
        elif highlight_absorber and i == cl.absorber_index:
            colors.append(_ABSORBER_GOLD)
        elif mode == "layer":
            colors.append(_LAYER_PALETTE[int(layers[i]) % len(_LAYER_PALETTE)])
        elif mode == "prototype" and proto_ids is not None:
            colors.append(_FALLBACK_PALETTE[int(proto_ids[i]) % len(_FALLBACK_PALETTE)])
        else:
            colors.append(_element_color(sym, int(z)))

    sizes = np.where(is_es, 115.0, 145.0 + np.clip(z_nums, 1, 90) * 2.1)
    sizes[cl.absorber_index] *= 1.25
    return colors, sizes, is_es, layers


def _estimate_mt_radii_ang(cl, muffintin: Any | None) -> np.ndarray:
    if muffintin is not None:
        a2p = np.asarray(muffintin.atom_to_proto, dtype=np.int32)
        return np.array(
            [muffintin.prototypes[int(p)].r_mt_bohr * BOHR_TO_ANGSTROM for p in a2p], dtype=np.float64
        )
    if cl.r_mt_angstrom is not None:
        return np.asarray(cl.r_mt_angstrom, dtype=np.float64)
    pos = cl.positions_angstrom
    z_nums = cl.atomic_numbers
    n = cl.n_atoms
    radii = np.full(n, 1.15, dtype=np.float64)
    if n >= 2:
        diff = pos[:, None, :] - pos[None, :, :]
        dmat = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dmat, np.inf)
        for i in range(n):
            radii[i] = max(0.35, 0.48 * float(np.min(dmat[i])))
    radii[z_nums == 0] *= 0.85
    return radii


def _ball_radii_ang(cl, muffintin: Any | None, style: str) -> np.ndarray:
    """Calibrated atomic/ES radii in Angstrom for 'ball_and_stick' or 'space_filling'."""
    st = str(style).strip().lower()
    z_nums = cl.atomic_numbers
    is_es = z_nums == 0
    mt = _estimate_mt_radii_ang(cl, muffintin)
    if st == "space_filling":
        return mt
    if st != "ball_and_stick":
        raise ValueError(f"Unsupported style='{style}'. Expected 'ball_and_stick' or 'space_filling'.")
    # VESTA ball-and-stick proportions: compact covalent spheres (~0.36-0.54 A) + generous glass ES (~0.62*r_MT)
    r = np.where(
        is_es,
        np.clip(0.62 * mt, 0.42, 0.82),
        np.clip(0.31 + 0.0052 * np.clip(z_nums, 1, 90), 0.34, 0.56),
    )
    r[cl.absorber_index] *= 1.10
    return r


def _camera_basis(
    view: str | None = None, *, elev: float | None = None, azim: float | None = None
) -> tuple[np.ndarray, float, float]:
    """Return 3x3 column matrix [u_right, w_up, v_cam] and (elev_deg, azim_deg)."""
    if view is not None and elev is None and azim is None:
        vn = view.strip().lower()
        if vn == "top":
            el_d, az_d = 89.9, -90.0
        elif vn == "side":
            el_d, az_d = 0.0, -90.0
        elif vn == "3d":
            el_d, az_d = 20.0, 34.0
        else:
            raise ValueError(f"Unsupported view='{view}'. Expected 'top', 'side', or '3d'.")
    else:
        el_d = 20.0 if elev is None else float(elev)
        az_d = 34.0 if azim is None else float(azim)

    el = np.deg2rad(el_d)
    az = np.deg2rad(az_d)
    v_cam = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    v_cam /= np.linalg.norm(v_cam)
    world_up = (
        np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(v_cam[2]) > 0.999
        else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )
    u_right = np.cross(world_up, v_cam)
    u_right /= np.linalg.norm(u_right)
    w_up = np.cross(v_cam, u_right)
    w_up /= np.linalg.norm(w_up)
    return np.column_stack([u_right, w_up, v_cam]), el_d, az_d


def _absorber_nn_polyhedron_faces(cl) -> list[tuple[int, int, int]]:
    """Build triangular hull faces around the absorber's first nearest-neighbor real shell."""
    pos = cl.positions_angstrom
    z_nums = cl.atomic_numbers
    abs_idx = int(cl.absorber_index)
    real_other = np.where((z_nums > 0) & (np.arange(cl.n_atoms) != abs_idx))[0]
    if real_other.size < 4:
        return []
    dists = np.linalg.norm(pos[real_other] - pos[abs_idx][None, :], axis=1)
    d_min = float(np.min(dists))
    shell = real_other[dists <= d_min * 1.24]
    if shell.size < 4:
        return []
    pts = pos[shell]
    # Check 3D non-coplanarity cleanly via singular values
    centered = pts - pts.mean(axis=0)
    svals = np.linalg.svd(centered, compute_uv=False)
    if svals.size < 3 or svals[2] < 0.12:
        return []
    try:
        hull = ConvexHull(pts)
        return [(int(shell[a]), int(shell[b]), int(shell[c])) for a, b, c in hull.simplices]
    except Exception:
        return []


def _get_pil_font(px_size: int):
    from PIL import ImageFont

    try:
        from matplotlib import font_manager

        font_path = font_manager.findfont("DejaVu Sans")
        return ImageFont.truetype(font_path, max(11, int(px_size)))
    except Exception:
        return ImageFont.load_default()


def _draw_triad_and_scalebar(
    img: Image.Image,
    R_cam: np.ndarray,
    px_per_ang: float,
    *,
    draw_triad: bool = True,
    draw_scalebar: bool = True,
) -> Image.Image:
    """Draw a clean VESTA-style XYZ orientation triad and crisp physical scale bar."""
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    font = _get_pil_font(max(12, w // 42))

    if draw_triad:
        cx, cy = int(0.095 * w), int(0.885 * h)
        axis_len = max(24, int(0.058 * min(w, h)))
        axis_specs = [
            ("x", np.array([1.0, 0.0, 0.0]), (195, 52, 52, 245)),
            ("y", np.array([0.0, 1.0, 0.0]), (42, 145, 92, 245)),
            ("z", np.array([0.0, 0.0, 1.0]), (45, 102, 184, 245)),
        ]
        items = []
        for lbl, vec, col in axis_specs:
            proj = vec @ R_cam  # (u, w, v_cam)
            items.append((float(proj[2]), lbl, float(proj[0]), float(proj[1]), col))
        items.sort(key=lambda t: t[0])  # draw back-to-front
        for _, lbl, dx, dy, col in items:
            ex = int(round(cx + dx * axis_len))
            ey = int(round(cy - dy * axis_len))
            draw.line([(cx, cy), (ex, ey)], fill=col, width=max(2, w // 220))
            lx = int(round(cx + dx * (axis_len + max(11, w // 52))))
            ly = int(round(cy - dy * (axis_len + max(11, w // 52))))
            draw.text((lx - 4, ly - 7), lbl, fill=col, font=font)
        r_orig = max(3, w // 180)
        draw.ellipse([(cx - r_orig, cy - r_orig), (cx + r_orig, cy + r_orig)], fill=(51, 65, 85, 255))

    if draw_scalebar and px_per_ang > 5.0:
        bar_ang = 2.0
        bar_px = int(round(bar_ang * px_per_ang))
        if bar_px > int(0.28 * w):
            bar_ang = 1.0
            bar_px = int(round(bar_ang * px_per_ang))
        x1 = int(0.935 * w)
        x0 = x1 - bar_px
        y0 = int(0.915 * h)
        lw = max(2, w // 220)
        draw.line([(x0, y0), (x1, y0)], fill=(51, 65, 85, 235), width=lw)
        draw.line([(x0, y0 - 4), (x0, y0 + 4)], fill=(51, 65, 85, 235), width=lw)
        draw.line([(x1, y0 - 4), (x1, y0 + 4)], fill=(51, 65, 85, 235), width=lw)
        lbl_sb = f"{bar_ang:.0f} Å"
        draw.text(
            (int(0.5 * (x0 + x1)) - 12, y0 - max(17, w // 32)), lbl_sb, fill=(51, 65, 85, 240), font=font
        )

    return img


def render_cluster_image(
    cluster: Any,
    *,
    view: str | None = "3d",
    elev: float | None = None,
    azim: float | None = None,
    size: int = 720,
    ssaa: int = 2,
    style: str = "ball_and_stick",
    color_by: str = "element",
    show_empty_spheres: bool = True,
    show_mt_spheres: bool = False,
    show_bonds: bool = True,
    bond_cutoff_angstrom: float | None = None,
    show_polyhedron: bool = True,
    highlight_absorber: bool = True,
    muffintin: Any | None = None,
    draw_triad: bool = True,
    draw_scalebar: bool = True,
) -> np.ndarray:
    """Render an anti-aliased ray-traced 3D studio image of a Taris cluster.

    Returns an ``(size, size, 3)`` ``uint8`` RGB image suitable for ``imshow`` or PNG export.
    Features exact analytical ray-sphere & ray-cylinder intersection, three-point studio
    lighting, Inigo Quilez analytic ambient occlusion, ray-traced soft shadows, optional
    translucent coordination polyhedron, and Fresnel-shaded glass spheres for ``Z=0`` sites.
    """
    cl = _coerce_cluster(cluster)
    pos = cl.positions_angstrom
    colors_hex, _, is_es, _ = _resolve_colors_and_sizes(
        cl, color_by, muffintin, highlight_absorber=highlight_absorber
    )
    rgb_sites = np.array([_hex_to_rgb01(h) for h in colors_hex], dtype=np.float64)
    radii_ball = _ball_radii_ang(cl, muffintin, style)
    radii_mt = _estimate_mt_radii_ang(cl, muffintin)
    bonds = (
        _compute_bonds(pos, is_es, bond_cutoff_angstrom, z_nums=cl.atomic_numbers)
        if (show_bonds and style != "space_filling")
        else []
    )

    R_cam, _, _ = _camera_basis(view, elev=elev, azim=azim)
    center_w = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    pos_cam = (pos - center_w[None, :]) @ R_cam  # (N, 3): x_right, y_up, z_depth (+z toward camera)

    # Compute world framing half-width so spheres/glass never clip
    max_r = float(np.max(radii_mt if show_mt_spheres else radii_ball))
    extent_x = float(np.max(np.abs(pos_cam[:, 0]) + radii_ball))
    extent_y = float(np.max(np.abs(pos_cam[:, 1]) + radii_ball))
    half_ang = max(extent_x, extent_y, 1.8) + max_r * 0.45 + 0.55

    ss = max(1, int(ssaa))
    res = int(size) * ss
    px_per_ang = res / (2.0 * half_ang)
    xs_world = np.linspace(-half_ang, half_ang, res)
    ys_world = np.linspace(half_ang, -half_ang, res)  # top row = +y_up

    z_buf = np.full((res, res), -1e9, dtype=np.float64)
    n_buf = np.zeros((res, res, 3), dtype=np.float64)
    col_buf = np.ones((res, res, 3), dtype=np.float64)
    hit_mask = np.zeros((res, res), dtype=bool)
    spec_pow = np.full((res, res), 42.0, dtype=np.float64)
    spec_str = np.full((res, res), 0.34, dtype=np.float64)
    owner_buf = np.full((res, res), -1, dtype=np.int32)

    # 1. Exact analytic ray-sphere intersection for opaque real atoms (Z > 0)
    real_idx = np.where(~is_es)[0]
    for idx in real_idx:
        cx, cy, cz = pos_cam[idx]
        r = float(radii_ball[idx])
        r2 = r * r
        ix0 = max(0, int(np.floor((cx - r + half_ang) * px_per_ang)) - 1)
        ix1 = min(res, int(np.ceil((cx + r + half_ang) * px_per_ang)) + 1)
        iy0 = max(0, int(np.floor((half_ang - (cy + r)) * px_per_ang)) - 1)
        iy1 = min(res, int(np.ceil((half_ang - (cy - r)) * px_per_ang)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        dx, dy = np.broadcast_arrays(xs_world[ix0:ix1][None, :] - cx, ys_world[iy0:iy1][:, None] - cy)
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
        owner_buf[iy0:iy1, ix0:ix1][upd] = int(idx)
        col_buf[iy0:iy1, ix0:ix1][upd] = rgb_sites[idx]
        is_abs = highlight_absorber and (idx == cl.absorber_index)
        spec_pow[iy0:iy1, ix0:ix1][upd] = 56.0 if is_abs else 44.0
        spec_str[iy0:iy1, ix0:ix1][upd] = 0.52 if is_abs else 0.34
        nx = dx[upd] / r
        ny = dy[upd] / r
        nz = dz[upd] / r
        n_sub = n_buf[iy0:iy1, ix0:ix1]
        n_sub[upd, 0] = nx
        n_sub[upd, 1] = ny
        n_sub[upd, 2] = nz

    # 2. Exact analytic ray-cylinder intersection for dual-colored bond rods
    r_bond = 0.105
    rb2 = r_bond * r_bond
    for a, b in bonds:
        pa = pos_cam[a]
        pb = pos_cam[b]
        ab = pb - pa
        blen = float(np.linalg.norm(ab))
        if blen < 1e-6:
            continue
        ax_u = ab / blen
        vx, vy, vz = -ax_u[2] * ax_u[0], -ax_u[2] * ax_u[1], 1.0 - ax_u[2] * ax_u[2]
        v_dot_v = vx * vx + vy * vy + vz * vz
        if v_dot_v < 1e-9:
            # Bond points straight along view axis -> hidden behind atom spheres anyway
            continue

        min_x = min(pa[0], pb[0]) - r_bond
        max_x = max(pa[0], pb[0]) + r_bond
        min_y = min(pa[1], pb[1]) - r_bond
        max_y = max(pa[1], pb[1]) + r_bond
        ix0 = max(0, int(np.floor((min_x + half_ang) * px_per_ang)) - 1)
        ix1 = min(res, int(np.ceil((max_x + half_ang) * px_per_ang)) + 1)
        iy0 = max(0, int(np.floor((half_ang - max_y) * px_per_ang)) - 1)
        iy1 = min(res, int(np.ceil((half_ang - min_y) * px_per_ang)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        rx, ry = np.broadcast_arrays(xs_world[ix0:ix1][None, :] - pa[0], ys_world[iy0:iy1][:, None] - pa[1])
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
        owner_buf[iy0:iy1, ix0:ix1][upd] = -2  # bonds do not shadow-test self against endcap spheres harshly
        s_u = s_proj[upd]
        is_first_half = s_u <= 0.5 * blen
        c_hit = np.where(is_first_half[:, None], rgb_sites[a][None, :], rgb_sites[b][None, :])
        col_buf[iy0:iy1, ix0:ix1][upd] = c_hit
        spec_pow[iy0:iy1, ix0:ix1][upd] = 28.0
        spec_str[iy0:iy1, ix0:ix1][upd] = 0.24

        qx = rx[upd] - s_u * ax_u[0]
        qy = ry[upd] - s_u * ax_u[1]
        qz = (t_hit[upd] - pa[2]) - s_u * ax_u[2]
        qn = np.sqrt(np.maximum(qx * qx + qy * qy + qz * qz, 1e-18))
        n_sub = n_buf[iy0:iy1, ix0:ix1]
        n_sub[upd, 0] = qx / qn
        n_sub[upd, 1] = qy / qn
        n_sub[upd, 2] = qz / qn

    # 3. Shade opaque pixels with 3-point studio lighting + analytic AO + cast shadows + depth cue
    img_arr = np.ones((res, res, 3), dtype=np.float64)  # crisp pure white background
    if np.any(hit_mask):
        hy, hx = np.where(hit_mask)
        px = xs_world[hx]
        py = ys_world[hy]
        pz = z_buf[hy, hx]
        P_hit = np.column_stack([px, py, pz])
        N_hit = n_buf[hy, hx]
        albedo = col_buf[hy, hx]
        spow = spec_pow[hy, hx]
        sstr = spec_str[hy, hx]
        owners = owner_buf[hy, hx]

        # Camera-space studio lights (+z points toward viewer)
        L_key = np.array([-0.48, 0.62, 0.62], dtype=np.float64)
        L_key /= np.linalg.norm(L_key)
        L_fill = np.array([0.68, 0.22, 0.45], dtype=np.float64)
        L_fill /= np.linalg.norm(L_fill)
        L_rim = np.array([0.05, -0.58, -0.45], dtype=np.float64)
        L_rim /= np.linalg.norm(L_rim)
        V_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        H_key = L_key + V_dir
        H_key /= np.linalg.norm(H_key)
        H_fill = L_fill + V_dir
        H_fill /= np.linalg.norm(H_fill)

        # Analytic sphere ambient occlusion + soft ray-traced shadows against real opaque atoms
        ao = np.ones(P_hit.shape[0], dtype=np.float64)
        shadow = np.ones(P_hit.shape[0], dtype=np.float64)

        for idx in real_idx:
            C_j = pos_cam[idx]
            r_j = float(radii_ball[idx])
            r2_j = r_j * r_j
            D = C_j[None, :] - P_hit
            dist2 = np.sum(D * D, axis=1)
            mask_other = (owners != int(idx)) & (dist2 > 1e-6)
            if not np.any(mask_other):
                continue

            Dm = D[mask_other]
            dm2 = dist2[mask_other]
            inv_d = 1.0 / np.sqrt(dm2)
            # Inigo Quilez exact analytic sphere occlusion factor
            nd = np.maximum(0.0, np.sum(Dm * N_hit[mask_other], axis=1) * inv_d)
            occ = np.clip((r2_j / np.maximum(dm2, r2_j)) * nd, 0.0, 0.72)
            ao[mask_other] *= 1.0 - 0.85 * occ

            # Ray-sphere shadow test along L_key
            proj_l = Dm @ L_key
            in_front = proj_l > 0.05
            if np.any(in_front):
                perp2 = dm2[in_front] - proj_l[in_front] ** 2
                # Smooth soft penumbra edge around sphere silhouette
                s_fac = np.clip(
                    (np.sqrt(np.maximum(perp2, 0.0)) - 0.82 * r_j) / (0.28 * r_j + 1e-9), 0.36, 1.0
                )
                idx_m = np.where(mask_other)[0][in_front]
                shadow[idx_m] = np.minimum(shadow[idx_m], s_fac)

        ao = np.clip(ao, 0.42, 1.0)
        diff_key = np.maximum(0.0, N_hit @ L_key) * shadow
        diff_fill = np.maximum(0.0, N_hit @ L_fill)
        rim = np.maximum(0.0, 1.0 - np.abs(N_hit @ V_dir)) ** 2.2 * np.maximum(
            0.25, 0.5 + 0.5 * (N_hit @ L_rim)
        )

        spec_key = (np.maximum(0.0, N_hit @ H_key) ** spow) * sstr * shadow
        spec_fill = (np.maximum(0.0, N_hit @ H_fill) ** (0.5 * spow)) * (0.35 * sstr)

        lit = (
            albedo
            * (
                0.26 * ao[:, None]
                + 0.76 * diff_key[:, None] * np.array([1.02, 0.99, 0.95])
                + 0.28 * diff_fill[:, None] * np.array([0.92, 0.97, 1.04]) * ao[:, None]
            )
            + (
                spec_key[:, None] * np.array([1.0, 0.98, 0.95])
                + spec_fill[:, None] * np.array([0.92, 0.96, 1.0])
            )
            + 0.10 * rim[:, None] * (0.4 + 0.6 * albedo)
        )

        # Gentle depth cueing toward pure studio white (+z closer -> cue 0, back -> ~0.12)
        z_min, z_max = float(pos_cam[:, 2].min()), float(pos_cam[:, 2].max())
        depth_t = np.clip((z_max - pz) / max(z_max - z_min, 1.0), 0.0, 1.0)
        lit = lit * (1.0 - 0.12 * depth_t[:, None]) + 0.12 * depth_t[:, None]
        img_arr[hy, hx] = np.clip(lit, 0.0, 1.0)

    # 4. Translucent coordination polyhedron around absorber (VESTA gold glass cage)
    poly_faces = _absorber_nn_polyhedron_faces(cl) if (show_polyhedron and style != "space_filling") else []
    edge_pairs: set[tuple[int, int]] = set()
    if poly_faces:
        face_records = []
        for i0, i1, i2 in poly_faces:
            p0, p1, p2 = pos_cam[i0], pos_cam[i1], pos_cam[i2]
            zc = float((p0[2] + p1[2] + p2[2]) / 3.0)
            fn = np.cross(p1 - p0, p2 - p0)
            fn_norm = float(np.linalg.norm(fn))
            if fn_norm < 1e-8:
                continue
            fn /= fn_norm
            if fn[2] < 0:
                fn = -fn
            face_records.append((zc, (p0, p1, p2), fn))
            for u, v in ((i0, i1), (i1, i2), (i2, i0)):
                edge_pairs.add((min(u, v), max(u, v)))
        face_records.sort(key=lambda t: t[0])  # back-to-front

        L_poly = np.array([-0.45, 0.62, 0.64], dtype=np.float64)
        L_poly /= np.linalg.norm(L_poly)
        gold_base = np.array([0.92, 0.72, 0.28], dtype=np.float64)

        for _, (p0, p1, p2), fn in face_records:
            min_x = min(p0[0], p1[0], p2[0])
            max_x = max(p0[0], p1[0], p2[0])
            min_y = min(p0[1], p1[1], p2[1])
            max_y = max(p0[1], p1[1], p2[1])
            ix0 = max(0, int(np.floor((min_x + half_ang) * px_per_ang)) - 1)
            ix1 = min(res, int(np.ceil((max_x + half_ang) * px_per_ang)) + 1)
            iy0 = max(0, int(np.floor((half_ang - max_y) * px_per_ang)) - 1)
            iy1 = min(res, int(np.ceil((half_ang - min_y) * px_per_ang)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            gx = xs_world[ix0:ix1][None, :]
            gy = ys_world[iy0:iy1][:, None]
            # Barycentric coordinates in 2D screen plane
            denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(denom) < 1e-10:
                continue
            l0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / denom
            l1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / denom
            l2 = 1.0 - l0 - l1
            in_tri = (l0 >= 0.0) & (l1 >= 0.0) & (l2 >= 0.0)
            if not np.any(in_tri):
                continue
            z_tri = l0 * p0[2] + l1 * p1[2] + l2 * p2[2]
            vis = in_tri & (z_tri > z_buf[iy0:iy1, ix0:ix1])
            if not np.any(vis):
                continue
            nd = max(0.0, float(fn @ L_poly))
            fcol = gold_base * (0.65 + 0.55 * nd)
            alpha_f = 0.24
            sub = img_arr[iy0:iy1, ix0:ix1]
            sub[vis] = (1.0 - alpha_f) * sub[vis] + alpha_f * np.clip(fcol, 0.0, 1.0)

        # Draw subtle crisp edges over visible polyhedron segments
        for u, v in edge_pairs:
            pu, pv = pos_cam[u], pos_cam[v]
            steps = max(8, int(np.linalg.norm(pv[:2] - pu[:2]) * px_per_ang * 1.4))
            ts = np.linspace(0.0, 1.0, steps)
            ex = pu[0] + ts * (pv[0] - pu[0])
            ey = pu[1] + ts * (pv[1] - pu[1])
            ez = pu[2] + ts * (pv[2] - pu[2])
            ixs = np.clip(np.round((ex + half_ang) * px_per_ang).astype(int), 0, res - 1)
            iys = np.clip(np.round((half_ang - ey) * px_per_ang).astype(int), 0, res - 1)
            vis_e = ez >= (z_buf[iys, ixs] - 0.02)
            edge_col = np.array([0.72, 0.50, 0.14], dtype=np.float64)
            img_arr[iys[vis_e], ixs[vis_e]] = 0.35 * img_arr[iys[vis_e], ixs[vis_e]] + 0.65 * edge_col

    # 5. Translucent Fresnel Glass Spheres for Z=0 Empty Spheres (and optional MT Glass Shells)
    glass_list: list[tuple[float, int, float, np.ndarray]] = []
    if show_empty_spheres:
        for idx in np.where(is_es)[0]:
            glass_list.append(
                (float(pos_cam[idx, 2]), int(idx), float(radii_ball[idx]), _hex_to_rgb01("#22B8CF"))
            )
    if show_mt_spheres:
        for idx in np.where(~is_es)[0]:
            glass_list.append(
                (float(pos_cam[idx, 2]), int(idx), float(radii_mt[idx]), _hex_to_rgb01("#94A3B8"))
            )

    if glass_list:
        glass_list.sort(key=lambda t: t[0])  # back-to-front
        L_g = np.array([-0.48, 0.62, 0.62], dtype=np.float64)
        L_g /= np.linalg.norm(L_g)
        H_g = L_g + np.array([0.0, 0.0, 1.0])
        H_g /= np.linalg.norm(H_g)

        for cz, idx, r_g, gcol in glass_list:
            cx, cy = pos_cam[idx, 0], pos_cam[idx, 1]
            r2 = r_g * r_g
            ix0 = max(0, int(np.floor((cx - r_g + half_ang) * px_per_ang)) - 1)
            ix1 = min(res, int(np.ceil((cx + r_g + half_ang) * px_per_ang)) + 1)
            iy0 = max(0, int(np.floor((half_ang - (cy + r_g)) * px_per_ang)) - 1)
            iy1 = min(res, int(np.ceil((half_ang - (cy - r_g)) * px_per_ang)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            dx, dy = np.broadcast_arrays(xs_world[ix0:ix1][None, :] - cx, ys_world[iy0:iy1][:, None] - cy)
            d2 = dx * dx + dy * dy
            inside = d2 <= r2
            if not np.any(inside):
                continue
            dz = np.sqrt(np.maximum(0.0, r2 - np.where(inside, d2, r2)))
            z_front = cz + dz
            vis_front = inside & (z_front > z_buf[iy0:iy1, ix0:ix1])
            if not np.any(vis_front):
                continue

            nx = dx[vis_front] / r_g
            ny = dy[vis_front] / r_g
            nz = dz[vis_front] / r_g
            # Schlick Fresnel rim reflection + crisp white glass highlight
            fresnel = np.clip((1.0 - nz) ** 2.4, 0.0, 1.0)
            spec_g = np.maximum(0.0, nx * H_g[0] + ny * H_g[1] + nz * H_g[2]) ** 72.0
            rim_shade = np.clip(0.65 + 0.35 * (nx * L_g[0] + ny * L_g[1] + nz * L_g[2]), 0.35, 1.1)
            alpha_g = np.clip(0.07 + 0.48 * fresnel + 0.65 * spec_g, 0.0, 0.88)
            glass_rgb = np.clip(
                gcol[None, :] * rim_shade[:, None] * (1.0 - 0.35 * fresnel[:, None])
                + 0.28 * fresnel[:, None] * np.array([0.85, 0.96, 1.0])
                + spec_g[:, None] * np.array([1.0, 1.0, 1.0]),
                0.0,
                1.0,
            )
            sub = img_arr[iy0:iy1, ix0:ix1]
            bg_p = sub[vis_front]
            sub[vis_front] = (1.0 - alpha_g[:, None]) * bg_p + alpha_g[:, None] * glass_rgb

    pil_hi = Image.fromarray((np.clip(img_arr, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    if ss > 1:
        pil_out = pil_hi.resize((int(size), int(size)), resample=Image.Resampling.LANCZOS)
    else:
        pil_out = pil_hi

    if draw_triad or draw_scalebar:
        _draw_triad_and_scalebar(
            pil_out, R_cam, px_per_ang / ss, draw_triad=draw_triad, draw_scalebar=draw_scalebar
        )
    return np.asarray(pil_out, dtype=np.uint8)


def _draw_legend_row(
    ax,
    cl,
    color_by: str,
    muffintin: Any | None,
    highlight_absorber: bool,
    show_empty_spheres: bool,
    *,
    compact: bool = False,
) -> None:
    """Draw shaded mini-spheres legend cleanly along a bottom axis strip."""
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    z_nums = cl.atomic_numbers
    is_es = z_nums == 0
    colors, _, _, layers = _resolve_colors_and_sizes(
        cl, color_by, muffintin, highlight_absorber=highlight_absorber
    )
    proto_ids = np.asarray(muffintin.atom_to_proto, dtype=np.int32) if muffintin is not None else None

    entries: list[tuple[str, str, bool]] = []
    seen_labels: set[str] = set()
    if highlight_absorber:
        ai = int(cl.absorber_index)
        entries.append((f"Absorber ({cl.symbols[ai]} #{ai})", _ABSORBER_GOLD, False))
        seen_labels.add("abs")

    if color_by == "element":
        for i, (sym, z) in enumerate(zip(cl.symbols, z_nums)):
            if is_es[i] or (
                highlight_absorber and i == cl.absorber_index and list(cl.symbols).count(sym) == 1
            ):
                continue
            if sym not in seen_labels:
                seen_labels.add(sym)
                entries.append((f"{sym} (Z={int(z)})", _element_color(sym, int(z)), False))
    else:
        for i, col in enumerate(colors):
            if is_es[i] or (highlight_absorber and i == cl.absorber_index):
                continue
            if color_by == "layer":
                lbl = f"Layer {int(layers[i])}"
            elif color_by == "prototype" and proto_ids is not None:
                lbl = f"Proto {int(proto_ids[i])}"
            else:
                lbl = f"{color_by.title()} {i}"
            if col not in seen_labels and len(entries) < 5:
                seen_labels.add(col)
                entries.append((lbl, col, False))

    n_es = int(np.sum(is_es))
    if show_empty_spheres and n_es > 0:
        entries.append(
            (
                f"Z=0 ES glass (n={n_es})" if compact else f"Empty spheres (Z=0 glass, n={n_es})",
                _VESTA_COLORS["X"],
                True,
            )
        )

    n_ent = max(1, len(entries))
    if compact and n_ent >= 3:
        coords = []
        for idx_e in range(n_ent):
            row = idx_e // 2
            col_i = idx_e % 2
            x_c = 1.0 + col_i * 4.7
            y_c = 0.72 if row == 0 else 0.25
            coords.append((x_c, y_c))
        fsize = 7.4
        msize = 85
    else:
        xs = np.linspace(1.1, 8.2, n_ent) if n_ent > 1 else [4.4]
        coords = [(float(x0), 0.50) for x0 in xs]
        fsize = 8.2
        msize = 110

    for (x0, y0), (lbl, col, is_glass) in zip(coords, entries):
        ax.scatter(
            [x0],
            [y0],
            s=msize,
            color=col,
            alpha=0.40 if is_glass else 0.96,
            edgecolors="#0891B2" if is_glass else "#1E293B",
            linewidths=1.1,
        )
        if not is_glass:
            ax.scatter(
                [x0 - 0.06], [y0 + 0.06], s=msize * 0.16, color="#FFFFFF", alpha=0.55, edgecolors="none"
            )
        ax.text(x0 + 0.35, y0, lbl, ha="left", va="center", fontsize=fsize, color="#1E293B")


def plot_cluster(
    cluster: Any,
    *,
    save_path: str | pathlib.Path | None = None,
    views: Sequence[str] = ("top", "side", "3d"),
    style: str = "ball_and_stick",
    color_by: str = "element",
    show_empty_spheres: bool = True,
    show_mt_spheres: bool = False,
    show_bonds: bool = True,
    bond_cutoff_angstrom: float | None = None,
    show_polyhedron: bool = True,
    highlight_absorber: bool = True,
    muffintin: Any | None = None,
    title: str | None = None,
    render_size: int = 720,
    dpi: int = 220,
    show: bool = False,
    enabled: bool | None = None,
):
    """Render a publication-quality multi-view ray-traced cluster figure.

    Returns ``(fig, axes)``. Saving to ``save_path`` always works even in headless/disabled
    environments; interactive window display triggers only when ``show=True`` and visualization
    is enabled with an active display server.
    """
    import matplotlib.pyplot as plt

    cl = _coerce_cluster(cluster)
    view_list = [str(v).strip().lower() for v in views]
    if not view_list:
        raise ValueError("views must contain at least one of 'top', 'side', '3d'.")

    view_titles = {
        "top": "Top View [001]",
        "side": "Side View [010]",
        "3d": "Isometric 3D View",
    }

    fig = plt.figure(figsize=(4.2 * len(view_list), 4.75), constrained_layout=True)
    gs = fig.add_gridspec(2, len(view_list), height_ratios=[1.0, 0.14], hspace=0.02, wspace=0.03)
    axes: list[Any] = []

    for idx_v, vname in enumerate(view_list):
        ax = fig.add_subplot(gs[0, idx_v])
        rgb = render_cluster_image(
            cl,
            view=vname,
            size=render_size,
            ssaa=2,
            style=style,
            color_by=color_by,
            show_empty_spheres=show_empty_spheres,
            show_mt_spheres=show_mt_spheres,
            show_bonds=show_bonds,
            bond_cutoff_angstrom=bond_cutoff_angstrom,
            show_polyhedron=show_polyhedron,
            highlight_absorber=highlight_absorber,
            muffintin=muffintin,
            draw_triad=True,
            draw_scalebar=True,
        )
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(view_titles.get(vname, vname), fontsize=10.0, fontweight="bold", pad=6)
        axes.append(ax)

    ax_leg = fig.add_subplot(gs[1, :])
    _draw_legend_row(ax_leg, cl, color_by, muffintin, highlight_absorber, show_empty_spheres)

    n_es = int(np.sum(cl.atomic_numbers == 0))
    n_real = cl.n_atoms - n_es
    default_title = (
        f"Cluster Structure ({n_real} atoms" + (f" + {n_es} Z=0 empty spheres" if n_es else "") + ")"
    )
    fig.suptitle(title if title is not None else default_title, fontsize=11.0, fontweight="bold")

    if save_path is not None:
        out = pathlib.Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")

    if show and _effective_show(enabled):
        plt.show()
    elif not show:
        plt.close(fig)

    return fig, axes


def export_povray(
    cluster: Any,
    path: str | pathlib.Path,
    *,
    elev: float = 20.0,
    azim: float = 34.0,
    style: str = "ball_and_stick",
    color_by: str = "element",
    show_empty_spheres: bool = True,
    show_bonds: bool = True,
    highlight_absorber: bool = True,
    muffintin: Any | None = None,
) -> pathlib.Path:
    """Export a clean POV-Ray `.pov` scene file with glossy spheres, bonds, and glass empty spheres."""
    cl = _coerce_cluster(cluster)
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pos = cl.positions_angstrom
    cen = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    p = pos - cen[None, :]
    colors_hex, _, is_es, _ = _resolve_colors_and_sizes(
        cl, color_by, muffintin, highlight_absorber=highlight_absorber
    )
    radii = _ball_radii_ang(cl, muffintin, style)
    bonds = (
        _compute_bonds(pos, is_es, z_nums=cl.atomic_numbers)
        if (show_bonds and style != "space_filling")
        else []
    )

    R_cam, _, _ = _camera_basis(None, elev=elev, azim=azim)
    cam_dist = max(float(np.max(np.linalg.norm(p, axis=1))) * 3.1, 10.0)
    cam_loc = R_cam[:, 2] * cam_dist
    cam_up = R_cam[:, 1]
    cam_right = R_cam[:, 0] * (4.0 / 3.0)

    lines = [
        "#version 3.7;",
        "global_settings { assumed_gamma 1.0 ambient_light rgb <0.35, 0.35, 0.38> }",
        "background { color rgb <1, 1, 1> }",
        "camera {",
        "  orthographic",
        f"  location <{cam_loc[0]:.4f}, {cam_loc[1]:.4f}, {cam_loc[2]:.4f}>",
        "  look_at <0, 0, 0>",
        f"  up <{cam_up[0]:.4f}, {cam_up[1]:.4f}, {cam_up[2]:.4f}> * {cam_dist * 0.58:.4f}",
        f"  right <{cam_right[0]:.4f}, {cam_right[1]:.4f}, {cam_right[2]:.4f}> * {cam_dist * 0.58:.4f}",
        "}",
        f"light_source {{ <{cam_loc[0] - 10:.2f}, {cam_loc[1] + 12:.2f}, {cam_loc[2] + 10:.2f}> color rgb <1.05, 1.02, 0.96> }}",
        f"light_source {{ <{cam_loc[0] + 14:.2f}, {cam_loc[1] - 4:.2f}, {cam_loc[2] + 6:.2f}> color rgb <0.40, 0.45, 0.52> shadowless }}",
    ]
    for i in range(cl.n_atoms):
        c = _hex_to_rgb01(colors_hex[i])
        r = float(radii[i])
        x, y, z = p[i]
        if is_es[i]:
            if not show_empty_spheres:
                continue
            lines.append(
                f"sphere {{ <{x:.5f}, {y:.5f}, {z:.5f}>, {r:.4f} "
                f"texture {{ pigment {{ rgbt <{c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}, 0.72> }} "
                f"finish {{ specular 0.75 roughness 0.015 reflection {{ 0.08, 0.45 fresnel }} }} }} "
                f"interior {{ ior 1.48 }} }}"
            )
        else:
            lines.append(
                f"sphere {{ <{x:.5f}, {y:.5f}, {z:.5f}>, {r:.4f} "
                f"texture {{ pigment {{ rgb <{c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}> }} "
                f"finish {{ ambient 0.22 diffuse 0.72 specular 0.40 roughness 0.025 }} }} }}"
            )
    for a, b in bonds:
        pa, pb = p[a], p[b]
        pm = 0.5 * (pa + pb)
        ca, cb = _hex_to_rgb01(colors_hex[a]), _hex_to_rgb01(colors_hex[b])
        lines.append(
            f"cylinder {{ <{pa[0]:.5f}, {pa[1]:.5f}, {pa[2]:.5f}>, <{pm[0]:.5f}, {pm[1]:.5f}, {pm[2]:.5f}>, 0.105 "
            f"texture {{ pigment {{ rgb <{ca[0]:.3f}, {ca[1]:.3f}, {ca[2]:.3f}> }} finish {{ ambient 0.20 diffuse 0.72 specular 0.25 roughness 0.04 }} }} }}"
        )
        lines.append(
            f"cylinder {{ <{pm[0]:.5f}, {pm[1]:.5f}, {pm[2]:.5f}>, <{pb[0]:.5f}, {pb[1]:.5f}, {pb[2]:.5f}>, 0.105 "
            f"texture {{ pigment {{ rgb <{cb[0]:.3f}, {cb[1]:.3f}, {cb[2]:.3f}> }} finish {{ ambient 0.20 diffuse 0.72 specular 0.25 roughness 0.04 }} }} }}"
        )

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _write_interactive_html(
    cl,
    out_path: pathlib.Path,
    *,
    color_by: str,
    show_empty_spheres: bool,
    show_mt_spheres: bool,
    show_bonds: bool,
    muffintin: Any | None,
) -> pathlib.Path:
    """Write a zero-CDN offline HTML5 Canvas viewer with Phong-shaded spheres & Fresnel glass."""
    pos = cl.positions_angstrom
    z_nums = cl.atomic_numbers
    colors_el, _, is_es, layers = _resolve_colors_and_sizes(cl, "element", muffintin)
    colors_lay, _, _, _ = _resolve_colors_and_sizes(cl, "layer", muffintin)
    radii_ball = _ball_radii_ang(cl, muffintin, "ball_and_stick")
    mt_radii = _estimate_mt_radii_ang(cl, muffintin)
    bonds = _compute_bonds(pos, is_es)
    abs_pos = pos[cl.absorber_index]
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))

    atoms_payload = []
    for i in range(cl.n_atoms):
        d_abs = float(np.linalg.norm(pos[i] - abs_pos))
        atoms_payload.append(
            {
                "idx": i,
                "sym": cl.symbols[i],
                "z": int(z_nums[i]),
                "es": bool(is_es[i]),
                "abs": bool(i == cl.absorber_index),
                "x": round(float(pos[i, 0] - center[0]), 5),
                "y": round(float(pos[i, 1] - center[1]), 5),
                "z_pos": round(float(pos[i, 2] - center[2]), 5),
                "raw_pos": [round(float(v), 4) for v in pos[i]],
                "d_abs": round(d_abs, 4),
                "r_ball": round(float(radii_ball[i]), 4),
                "r_mt": round(float(mt_radii[i]), 4),
                "layer": int(layers[i]),
                "col_el": colors_el[i],
                "col_lay": colors_lay[i],
            }
        )

    payload_json = json.dumps(
        {
            "atoms": atoms_payload,
            "bonds": bonds,
            "defaults": {
                "color_by": color_by,
                "es": show_empty_spheres,
                "mt": show_mt_spheres,
                "bonds": show_bonds,
            },
        }
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Taris 3D Studio Viewer ({len(atoms_payload)} sites)</title>
<style>
  body {{ margin:0; font-family: system-ui, -apple-system, sans-serif; background:#f8fafc; color:#0f172a; overflow:hidden; }}
  #bar {{ display:flex; gap:14px; align-items:center; padding:10px 16px; background:#ffffff; border-bottom:1px solid #cbd5e1; font-size:13px; flex-wrap:wrap; }}
  label {{ display:flex; align-items:center; gap:5px; cursor:pointer; }}
  button {{ background:#0284c7; color:#fff; border:none; border-radius:5px; padding:5px 10px; cursor:pointer; font-weight:600; }}
  button:hover {{ background:#0369a1; }}
  #canvas {{ width:100vw; height:calc(100vh - 46px); display:block; cursor:grab; background:#ffffff; }}
  #tip {{ position:fixed; pointer-events:none; background:rgba(15,23,42,0.93); color:#f8fafc; border:1px solid #38bdf8; border-radius:6px; padding:7px 10px; font-size:12px; display:none; }}
</style>
</head>
<body>
<div id="bar">
  <strong>Taris 3D Studio Viewer</strong>
  <label><input type="checkbox" id="chkES"> Empty spheres (Z=0 glass)</label>
  <label><input type="checkbox" id="chkBonds"> Bonds</label>
  <label><input type="checkbox" id="chkMT"> MT Shells</label>
  <label><input type="checkbox" id="chkLayer"> Color by Layer</label>
  <button id="btnReset">Reset View</button>
  <button id="btnSave">Save PNG</button>
  <span style="color:#64748b">Drag to orbit · Scroll to zoom · Hover atom for metadata</span>
</div>
<canvas id="canvas"></canvas>
<div id="tip"></div>
<script>
const DATA = {payload_json};
const cvs = document.getElementById('canvas');
const ctx = cvs.getContext('2d');
const tip = document.getElementById('tip');
const chkES = document.getElementById('chkES');
const chkBonds = document.getElementById('chkBonds');
const chkMT = document.getElementById('chkMT');
const chkLayer = document.getElementById('chkLayer');

chkES.checked = DATA.defaults.es;
chkBonds.checked = DATA.defaults.bonds;
chkMT.checked = DATA.defaults.mt;
chkLayer.checked = DATA.defaults.color_by === 'layer';

let rotX = 0.35, rotY = -0.60, zoom = 52.0;
let drag = false, lastX = 0, lastY = 0, mx = -1, my = -1;

function resize() {{ cvs.width = window.innerWidth; cvs.height = window.innerHeight - 46; draw(); }}
window.addEventListener('resize', resize);

function shadeHex(hex, factor) {{
  const n = parseInt(hex.slice(1), 16);
  const r = Math.min(255, Math.max(0, Math.round(((n >> 16) & 255) * factor)));
  const g = Math.min(255, Math.max(0, Math.round(((n >> 8) & 255) * factor)));
  const b = Math.min(255, Math.max(0, Math.round((n & 255) * factor)));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function proj(p) {{
  const cx = Math.cos(rotY), sx = Math.sin(rotY);
  const cy = Math.cos(rotX), sy = Math.sin(rotX);
  let x1 = p.x * cx - p.z_pos * sx;
  let z1 = p.x * sx + p.z_pos * cx;
  let y2 = p.y * cy - z1 * sy;
  let z2 = p.y * sy + z1 * cy;
  return {{ sx: cvs.width * 0.5 + x1 * zoom, sy: cvs.height * 0.5 - y2 * zoom, z: z2 }};
}}

function draw() {{
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, cvs.width, cvs.height);
  const pt = DATA.atoms.map(a => Object.assign({{}}, a, proj(a)));
  const items = [];
  for (const a of pt) {{
    if (a.es && !chkES.checked) continue;
    items.push({{ type: 'atom', z: a.z, a }});
  }}
  if (chkBonds.checked) {{
    for (const [i, j] of DATA.bonds) {{
      items.push({{ type: 'bond', z: 0.5 * (pt[i].z + pt[j].z) - 0.05, a: pt[i], b: pt[j] }});
    }}
  }}
  items.sort((u, v) => u.z - v.z);
  let hit = null;

  for (const it of items) {{
    if (it.type === 'bond') {{
      const {{ a, b }} = it;
      const mxp = 0.5 * (a.sx + b.sx), myp = 0.5 * (a.sy + b.sy);
      const ca = chkLayer.checked ? a.col_lay : a.col_el;
      const cb = chkLayer.checked ? b.col_lay : b.col_el;
      ctx.lineCap = 'butt';
      ctx.lineWidth = Math.max(3, 0.21 * zoom);
      ctx.strokeStyle = shadeHex(ca, 0.85);
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(mxp, myp); ctx.stroke();
      ctx.strokeStyle = shadeHex(cb, 0.85);
      ctx.beginPath(); ctx.moveTo(mxp, myp); ctx.lineTo(b.sx, b.sy); ctx.stroke();
    }} else {{
      const a = it.a;
      const r = a.r_ball * zoom;
      const col = chkLayer.checked ? a.col_lay : a.col_el;
      if (a.es) {{
        const grad = ctx.createRadialGradient(a.sx - 0.28 * r, a.sy - 0.28 * r, 0.08 * r, a.sx, a.sy, r);
        grad.addColorStop(0.0, 'rgba(255,255,255,0.65)');
        grad.addColorStop(0.35, 'rgba(34,184,207,0.12)');
        grad.addColorStop(0.85, 'rgba(34,184,207,0.34)');
        grad.addColorStop(1.0, 'rgba(8,145,178,0.68)');
        ctx.beginPath(); ctx.arc(a.sx, a.sy, r, 0, Math.PI * 2);
        ctx.fillStyle = grad; ctx.fill();
        ctx.lineWidth = 1.0; ctx.strokeStyle = 'rgba(8,145,178,0.72)'; ctx.stroke();
      }} else {{
        const grad = ctx.createRadialGradient(a.sx - 0.34 * r, a.sy - 0.34 * r, 0.05 * r, a.sx, a.sy, r);
        grad.addColorStop(0.0, '#ffffff');
        grad.addColorStop(0.28, shadeHex(col, 1.15));
        grad.addColorStop(0.78, col);
        grad.addColorStop(1.0, shadeHex(col, 0.45));
        ctx.beginPath(); ctx.arc(a.sx, a.sy, r, 0, Math.PI * 2);
        ctx.fillStyle = grad; ctx.fill();
        ctx.lineWidth = a.abs ? 2.2 : 0.7;
        ctx.strokeStyle = a.abs ? '#92400e' : shadeHex(col, 0.35);
        ctx.stroke();
      }}
      if (chkMT.checked && !a.es) {{
        ctx.beginPath(); ctx.arc(a.sx, a.sy, a.r_mt * zoom, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(100,116,139,0.28)'; ctx.lineWidth = 1.0; ctx.stroke();
      }}
      if (mx >= 0 && Math.hypot(mx - a.sx, my - a.sy) <= r + 3) hit = a;
    }}
  }}
  if (hit) {{
    tip.style.display = 'block';
    tip.style.left = (mx + 14) + 'px';
    tip.style.top = (my + 58) + 'px';
    tip.innerHTML = `<strong>#${{hit.idx}} ${{hit.sym}} (Z=${{hit.z}})</strong>${{hit.abs ? ' [Absorber]' : ''}}${{hit.es ? ' [Empty Sphere]' : ''}}<br>` +
      `Pos: (${{hit.raw_pos.join(', ')}}) Å<br>r_MT=${{hit.r_mt}} Å · d_abs=${{hit.d_abs}} Å`;
  }} else {{
    tip.style.display = 'none';
  }}
}}

cvs.addEventListener('mousedown', e => {{ drag = true; lastX = e.clientX; lastY = e.clientY; cvs.style.cursor = 'grabbing'; }});
window.addEventListener('mouseup', () => {{ drag = false; cvs.style.cursor = 'grab'; }});
window.addEventListener('mousemove', e => {{
  const rect = cvs.getBoundingClientRect();
  mx = e.clientX - rect.left; my = e.clientY - rect.top;
  if (drag) {{ rotY += (e.clientX - lastX) * 0.01; rotX += (e.clientY - lastY) * 0.01; lastX = e.clientX; lastY = e.clientY; }}
  draw();
}});
cvs.addEventListener('wheel', e => {{ e.preventDefault(); zoom *= (e.deltaY < 0 ? 1.1 : 0.9); zoom = Math.max(12, Math.min(220, zoom)); draw(); }}, {{ passive: false }});
[chkES, chkBonds, chkMT, chkLayer].forEach(el => el.addEventListener('change', draw));
document.getElementById('btnReset').onclick = () => {{ rotX = 0.35; rotY = -0.60; zoom = 52.0; draw(); }};
document.getElementById('btnSave').onclick = () => {{
  const a = document.createElement('a'); a.download = 'taris_cluster_3d.png'; a.href = cvs.toDataURL('image/png'); a.click();
}};
resize();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def view_cluster(
    cluster: Any,
    *,
    backend: str = "auto",
    style: str = "ball_and_stick",
    color_by: str = "element",
    show_empty_spheres: bool = True,
    show_mt_spheres: bool = False,
    show_bonds: bool = True,
    show_polyhedron: bool = True,
    highlight_absorber: bool = True,
    muffintin: Any | None = None,
    save_html: str | pathlib.Path | None = None,
    open_browser: bool = True,
    block: bool = True,
    enabled: bool | None = None,
):
    """Open an interactive 3D studio pop-up viewer (returns None immediately if disabled/headless).

    Backends
    --------
    - ``'auto'`` / ``'matplotlib'``: live ray-traced 3D crystal viewer with mouse orbit,
      scroll zoom, live layer/polyhedron/glass toggles, and PNG save button.
    - ``'ase'``: launches ASE's native ``ase gui`` window with real atoms + empty spheres.
    - ``'html'``: standalone offline 3D Phong + Fresnel-glass HTML5 viewer.
    """
    cl = _coerce_cluster(cluster)
    mode = str(backend).strip().lower()
    if mode not in {"auto", "matplotlib", "ase", "html"}:
        raise ValueError(
            f"Unsupported viewer backend='{backend}'. Expected 'auto', 'matplotlib', 'ase', or 'html'."
        )

    if mode == "html":
        if (
            not (save_html is not None and not open_browser)
            and not _effective_show(enabled)
            and save_html is None
        ):
            return None
        out = (
            pathlib.Path(save_html)
            if save_html is not None
            else pathlib.Path(tempfile.gettempdir()) / f"taris_cluster_{cl.n_atoms}.html"
        )
        _write_interactive_html(
            cl,
            out,
            color_by=color_by,
            show_empty_spheres=show_empty_spheres,
            show_mt_spheres=show_mt_spheres,
            show_bonds=show_bonds,
            muffintin=muffintin,
        )
        if open_browser and _effective_show(enabled):
            webbrowser.open(out.resolve().as_uri())
        return out

    if not _effective_show(enabled):
        return None

    if mode == "ase":
        with tempfile.NamedTemporaryFile(suffix=".extxyz", delete=False) as tf:
            tmp_path = pathlib.Path(tf.name)
        cl.save(tmp_path, format="extxyz")
        cmd = [sys.executable, "-m", "ase", "gui", str(tmp_path)]
        if block:
            subprocess.run(cmd, check=False)
            tmp_path.unlink(missing_ok=True)
            return None
        return subprocess.Popen(cmd)

    # Interactive ray-traced Matplotlib pop-up with smooth mouse orbit + live toggles
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, CheckButtons, RadioButtons

    state: dict[str, Any] = {
        "es": bool(show_empty_spheres),
        "mt": bool(show_mt_spheres),
        "bonds": bool(show_bonds),
        "poly": bool(show_polyhedron),
        "color_by": str(color_by).lower(),
        "elev": 20.0,
        "azim": 34.0,
        "dragging": False,
        "last_xy": None,
    }

    fig = plt.figure(figsize=(8.8, 6.6), facecolor="#FFFFFF")
    ax = fig.add_axes([0.02, 0.04, 0.70, 0.90])
    ax.axis("off")

    def _redraw(fast: bool = False) -> None:
        rgb = render_cluster_image(
            cl,
            view=None,
            elev=state["elev"],
            azim=state["azim"],
            size=300 if fast else 560,
            ssaa=1 if fast else 2,
            style=style,
            color_by=state["color_by"],
            show_empty_spheres=state["es"],
            show_mt_spheres=state["mt"],
            show_bonds=state["bonds"],
            show_polyhedron=state["poly"],
            highlight_absorber=highlight_absorber,
            muffintin=muffintin,
        )
        ax.cla()
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(
            f"Taris 3D Studio Viewer ({cl.n_atoms} sites · Absorber #{cl.absorber_index} {cl.symbols[cl.absorber_index]})",
            fontsize=10.5,
            fontweight="bold",
        )
        fig.canvas.draw_idle()

    def _on_press(ev) -> None:
        if ev.inaxes is ax and ev.button == 1:
            state["dragging"] = True
            state["last_xy"] = (ev.x, ev.y)

    def _on_release(_ev) -> None:
        if state["dragging"]:
            state["dragging"] = False
            _redraw(fast=False)

    def _on_move(ev) -> None:
        if not state["dragging"] or state["last_xy"] is None:
            return
        lx, ly = state["last_xy"]
        dx, dy = ev.x - lx, ev.y - ly
        state["last_xy"] = (ev.x, ev.y)
        state["azim"] -= dx * 0.45
        state["elev"] = float(np.clip(state["elev"] + dy * 0.45, -89.0, 89.0))
        _redraw(fast=True)

    fig.canvas.mpl_connect("button_press_event", _on_press)
    fig.canvas.mpl_connect("button_release_event", _on_release)
    fig.canvas.mpl_connect("motion_notify_event", _on_move)

    ax_chk = fig.add_axes([0.74, 0.56, 0.23, 0.28], frameon=True)
    ax_chk.set_title("Display Layers", fontsize=9, fontweight="bold")
    chk = CheckButtons(
        ax_chk,
        ["Empty Spheres", "Polyhedron", "Bonds", "MT Shells"],
        [state["es"], state["poly"], state["bonds"], state["mt"]],
    )

    def _on_chk(label: str) -> None:
        kmap = {"Empty Spheres": "es", "Polyhedron": "poly", "Bonds": "bonds", "MT Shells": "mt"}
        state[kmap[label]] = not state[kmap[label]]
        _redraw(fast=False)

    chk.on_clicked(_on_chk)

    ax_rad = fig.add_axes([0.74, 0.26, 0.23, 0.24], frameon=True)
    ax_rad.set_title("Color By", fontsize=9, fontweight="bold")
    modes = ["element", "layer", "prototype"]
    rad = RadioButtons(
        ax_rad, modes, active=modes.index(state["color_by"]) if state["color_by"] in modes else 0
    )

    def _on_rad(label: str) -> None:
        state["color_by"] = label
        _redraw(fast=False)

    rad.on_clicked(_on_rad)

    ax_btn = fig.add_axes([0.74, 0.14, 0.23, 0.07])
    btn = Button(ax_btn, "Save High-Res PNG")

    def _on_save(_ev) -> None:
        rgb_hi = render_cluster_image(
            cl,
            view=None,
            elev=state["elev"],
            azim=state["azim"],
            size=1024,
            ssaa=2,
            style=style,
            color_by=state["color_by"],
            show_empty_spheres=state["es"],
            show_mt_spheres=state["mt"],
            show_bonds=state["bonds"],
            show_polyhedron=state["poly"],
            highlight_absorber=highlight_absorber,
            muffintin=muffintin,
        )
        Image.fromarray(rgb_hi).save("taris_cluster_render.png")

    btn.on_clicked(_on_save)
    _redraw(fast=False)
    plt.show(block=block)
    return fig


def plot_potentials(
    result_or_mt: Any,
    *,
    energy_ev: float | None = None,
    save_path: str | pathlib.Path | None = None,
    show: bool = False,
    enabled: bool | None = None,
):
    """Plot Re[V_MT(r)] and |Im[V_MT(r)]| across all symmetry prototypes (including Z=0 ES)."""
    import matplotlib.pyplot as plt

    mt = result_or_mt.muffintin if hasattr(result_or_mt, "muffintin") else result_or_mt
    tm = getattr(result_or_mt, "tmatrix", None)
    e_ev = (
        float(tm.energies_ev[0])
        if (energy_ev is None and tm is not None and tm.n_energies > 0)
        else (100.0 if energy_ev is None else float(energy_ev))
    )
    e_ry = e_ev / RY_TO_EV

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#475569"]

    v0_re_ev = 0.0
    for ip, proto in enumerate(mt.prototypes):
        r_ang = np.asarray(proto.r_bohr, dtype=np.float64) * BOHR_TO_ANGSTROM
        rmt_ang = float(proto.r_mt_bohr) * BOHR_TO_ANGSTROM
        v_re, v_im, v0_r, _ = proto.eval_potential(e_ry)
        v0_re_ev = float(v0_r) * RY_TO_EV
        mask = (r_ang >= 0.02) & (r_ang <= rmt_ang)
        col = "#22B8CF" if proto.z == 0 else cols[ip % len(cols)]
        ls = "--" if proto.z == 0 else "-"
        lbl = f"Proto {ip}: {proto.symbol} (Z={proto.z}, r_MT={rmt_ang:.2f} Å)"
        ax1.plot(r_ang[mask], v_re[mask] * RY_TO_EV, ls=ls, color=col, lw=1.45, label=lbl)
        ax2.plot(r_ang[mask], v_im[mask] * RY_TO_EV, ls=ls, color=col, lw=1.45, label=lbl)

    ax1.axhline(v0_re_ev, color="#334155", ls=":", lw=1.0, label=f"Re V0 = {v0_re_ev:.2f} eV")
    ax1.set_xscale("log")
    ax1.set_xlabel("Radius r (Å)")
    ax1.set_ylabel("Re V_MT(r) (eV)")
    ax1.set_ylim(-140.0, max(10.0, v0_re_ev + 15.0))
    ax1.set_title(f"(a) Muffin-Tin Real Potential @ {e_ev:.1f} eV", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=6.8)
    ax1.grid(alpha=0.22, lw=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_xscale("log")
    ax2.set_xlabel("Radius r (Å)")
    ax2.set_ylabel("|Im V_MT(r)| (eV)")
    ax2.set_title(f"(b) Optical Damping |Im V_MT(r)| @ {e_ev:.1f} eV", fontweight="bold")
    ax2.grid(alpha=0.22, lw=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    if save_path is not None:
        out = pathlib.Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.06)

    if show and _effective_show(enabled):
        plt.show()
    elif not show:
        plt.close(fig)
    return fig, (ax1, ax2)


def plot_tmatrix(
    result_or_tm: Any,
    *,
    proto_idx: int = 0,
    l_values: Sequence[int] = (0, 1, 2, 3, 4),
    save_path: str | pathlib.Path | None = None,
    show: bool = False,
    enabled: bool | None = None,
):
    """Plot |t_l| partial-wave scattering magnitudes and IMFP / phase-shift dispersion."""
    import matplotlib.pyplot as plt

    tm = result_or_tm.tmatrix if hasattr(result_or_tm, "tmatrix") else result_or_tm
    energies = np.asarray(tm.energies_ev, dtype=np.float64)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#334155"]

    is_so = str(getattr(getattr(tm, "rel_mode", ""), "name", "")).upper() == "SO"
    if energies.size == 1:
        t_vec = np.asarray(tm.get_t(0, proto_idx), dtype=np.complex128)
        ent = tm.table[0][proto_idx]
        ls = np.arange(t_vec.size)
        if is_so and hasattr(ent, "t_minus"):
            tm_vec = np.asarray(ent.t_minus[: ent.lmax_used + 1], dtype=np.complex128)
            ax1.bar(ls - 0.17, np.abs(t_vec), color="#0072B2", width=0.34, label="j=l+1/2")
            ax1.bar(ls + 0.17, np.abs(tm_vec), color="#D55E00", width=0.34, label="j=l-1/2")
            ax1.legend(fontsize=7.2)
        else:
            ax1.bar(ls, np.abs(t_vec), color="#0072B2", width=0.65)
        ax1.set_xlabel("Angular Momentum l")
        ax1.set_ylabel("|t_l|")
        ax1.set_title(f"(a) Partial-Wave |t_l| @ {energies[0]:.1f} eV (Proto {proto_idx})", fontweight="bold")
        d_re = np.real(ent.delta[: ent.lmax_used + 1])
        if is_so and hasattr(ent, "delta_minus"):
            dm_re = np.real(ent.delta_minus[: ent.lmax_used + 1])
            ax2.plot(np.arange(d_re.size), d_re, "o-", color="#009E73", lw=1.4, label="j=l+1/2")
            ax2.plot(np.arange(dm_re.size), dm_re, "s--", color="#CC79A7", lw=1.2, label="j=l-1/2")
            ax2.legend(fontsize=7.2)
        else:
            ax2.plot(np.arange(d_re.size), d_re, "o-", color="#009E73", lw=1.4)
        ax2.set_xlabel("Angular Momentum l")
        ax2.set_ylabel("Re delta_l (rad)")
        ax2.set_title(f"(b) Phase Shifts Re[delta_l] @ {energies[0]:.1f} eV", fontweight="bold")
    else:
        for idx, l in enumerate(l_values):
            mags = np.array(
                [
                    abs(tm.get_t(ie, proto_idx)[l]) if l <= tm.table[ie][proto_idx].lmax_used else 0.0
                    for ie in range(energies.size)
                ]
            )
            ax1.plot(
                energies,
                mags,
                "-o",
                ms=3.0,
                color=cols[idx % len(cols)],
                lw=1.4,
                label=f"l={l}" + (" (+)" if is_so and l >= 1 else ""),
            )
            if is_so and l >= 1:
                mags_m = np.array(
                    [
                        abs(tm.table[ie][proto_idx].t_minus[l])
                        if l <= tm.table[ie][proto_idx].lmax_used
                        else 0.0
                        for ie in range(energies.size)
                    ]
                )
                ax1.plot(
                    energies,
                    mags_m,
                    "--",
                    color=cols[idx % len(cols)],
                    lw=1.0,
                    alpha=0.85,
                    label=f"l={l} (-)",
                )
        ax1.set_xlabel("Kinetic Energy (eV)")
        ax1.set_ylabel("|t_l(E)|")
        ax1.set_title(f"(a) Single-Site |t_l(E)| Dispersion (Proto {proto_idx})", fontweight="bold")
        ax1.legend(fontsize=7.2)

        imfp = np.asarray(tm.imfp_angstrom, dtype=np.float64)
        ax2.plot(energies, imfp, "-s", ms=3.0, color="#D55E00", lw=1.5, label="IMFP lambda(E)")
        ax2.set_xlabel("Kinetic Energy (eV)")
        ax2.set_ylabel("Inelastic Mean Free Path (Å)")
        ax2.set_title("(b) Optical Attenuation lambda(E)", fontweight="bold")
        ax2.legend(fontsize=7.2)

    for ax in (ax1, ax2):
        ax.grid(alpha=0.22, lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if save_path is not None:
        out = pathlib.Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.06)

    if show and _effective_show(enabled):
        plt.show()
    elif not show:
        plt.close(fig)
    return fig, (ax1, ax2)


def plot_bo_result(
    bo_result: Any,
    *,
    save_path: str | pathlib.Path | None = None,
    show: bool = False,
    enabled: bool | None = None,
):
    """Plot empty-sphere Bayesian Optimization convergence alongside a ray-traced 3D cluster render."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), constrained_layout=True)
    losses = np.array([float(h["loss"]) for h in bo_result.history], dtype=np.float64)
    it = np.arange(1, losses.size + 1)
    best_so_far = np.minimum.accumulate(losses)
    ax1.plot(it, losses, "o", ms=4.5, color="#94A3B8", label="Evaluated trials")
    ax1.step(it, best_so_far, where="post", color="#0072B2", lw=1.8, label="Best so far")
    ax1.axhline(
        float(bo_result.baseline_loss),
        color="#D55E00",
        ls="--",
        lw=1.2,
        label=f"No-ES baseline ({bo_result.baseline_loss:.3f})",
    )
    ax1.set_xlabel("BO Evaluation")
    ax1.set_ylabel("Objective Loss")
    ax1.set_title("(a) Bayesian Optimization Convergence", fontweight="bold")
    ax1.legend(fontsize=7.2)
    ax1.grid(alpha=0.22, lw=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    cl = _coerce_cluster(bo_result.best_cluster)
    n_es = int(np.sum(cl.atomic_numbers == 0))
    n_real = cl.n_atoms - n_es
    rgb = render_cluster_image(cl, view="3d", size=640, ssaa=2)
    ax2.imshow(rgb)
    ax2.axis("off")
    ax2.set_title(f"(b) Best Cluster (N_real={n_real}, N_ES={n_es})", fontweight="bold")

    if save_path is not None:
        out = pathlib.Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")

    if show and _effective_show(enabled):
        plt.show()
    elif not show:
        plt.close(fig)
    return fig, (ax1, ax2)


def plot_self_energy(
    se_or_result: Any,
    *,
    energies_ev: Sequence[float] | np.ndarray | None = None,
    title: str | None = None,
    save_path: str | pathlib.Path | None = None,
    show: bool | None = None,
    enabled: bool | None = None,
):
    """Plot complex self-energy Sigma(E) (Re, |Im|) and IMFP lambda(E) from a SelfEnergyResult or TarisResult."""
    import matplotlib.pyplot as plt

    if hasattr(se_or_result, "query_self_energy"):
        e_arr = (
            np.asarray(energies_ev, dtype=np.float64)
            if energies_ev is not None
            else np.asarray(se_or_result.tmatrix.energies_ev, dtype=np.float64)
        )
        se = se_or_result.query_self_energy(e_arr)
    else:
        se = se_or_result
        e_arr = np.asarray(se.energies_ev, dtype=np.float64)

    re_ev = np.asarray(se.re_sigma_ev, dtype=np.float64)
    im_ev = np.asarray(se.im_sigma_mag_ev, dtype=np.float64)
    imfp = np.asarray(se.imfp_angstrom, dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.28)
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.22, linewidth=0.5)

    ax1.plot(e_arr, re_ev, color="#0072B2", linewidth=1.7, label=r"$\mathrm{Re}\,\Sigma(E)$")
    ax1.plot(
        e_arr, -im_ev, color="#D55E00", linewidth=1.7, linestyle="--", label=r"$-|\mathrm{Im}\,\Sigma(E)|$"
    )
    ax1.axhline(0.0, color="#64748B", linewidth=0.7, linestyle=":")
    ax1.set_xlabel("Kinetic energy $E - E_F$ (eV)")
    ax1.set_ylabel(r"Self-energy $\Sigma(E)$ (eV)")
    ax1.set_title("(a) Complex Optical Self-Energy")
    ax1.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    mask = np.isfinite(imfp) & (imfp > 0.0) & (imfp < 1e4)
    if np.any(mask):
        ax2.plot(e_arr[mask], imfp[mask], color="#009E73", linewidth=1.8, label=r"IMFP $\lambda(E)$")
    ax2.set_xlabel("Kinetic energy $E - E_F$ (eV)")
    ax2.set_ylabel(r"IMFP $\lambda(E)$ ($\mathrm{\AA}$)")
    ax2.set_title("(b) Inelastic Mean Free Path")
    ax2.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    if title:
        fig.suptitle(title, fontsize=10.5, fontweight="bold", y=1.01)

    if save_path is not None:
        out = pathlib.Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")

    if show and _effective_show(enabled):
        plt.show()
    elif not show:
        plt.close(fig)
    return fig, (ax1, ax2)


def plot_elf(
    elf_data: Any,
    poles: Any | None = None,
    *,
    title: str | None = None,
    max_omega_ev: float = 120.0,
    save_path: str | pathlib.Path | None = None,
    show: bool | None = None,
    enabled: bool | None = None,
):
    """Plot an optical Energy-Loss Function Im[-1/eps(w)] with optional fitted Kas pole sticks."""
    import matplotlib.pyplot as plt

    w = np.asarray(elf_data.omega_ev, dtype=np.float64)
    L = np.asarray(elf_data.elf, dtype=np.float64)
    mask = (w >= 0.0) & (w <= float(max_omega_ev))

    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.22, linewidth=0.5)

    ax.plot(
        w[mask],
        L[mask],
        color="#0072B2",
        linewidth=1.75,
        label=rf"{getattr(elf_data, 'name', 'ELF')} optical ELF",
    )
    ax.fill_between(w[mask], 0.0, L[mask], color="#0072B2", alpha=0.12)

    if poles is not None:
        pw = np.asarray(poles.omega_ev, dtype=np.float64)
        pf = np.asarray(poles.weight, dtype=np.float64)
        pm = pw <= float(max_omega_ev)
        if np.any(pm):
            peak_l = float(np.max(L[mask])) if np.any(mask) and float(np.max(L[mask])) > 0.0 else 1.0
            max_f = float(np.max(pf[pm])) if float(np.max(pf[pm])) > 0.0 else 1.0
            heights = 0.88 * peak_l * (pf[pm] / max_f)
            ax.vlines(
                pw[pm],
                0.0,
                heights,
                color="#D55E00",
                linewidth=1.35,
                alpha=0.88,
                label=f"Fitted poles ($N_p={int(poles.n_poles)}$)",
            )
            ax.scatter(pw[pm], heights, color="#D55E00", s=16, zorder=4)

    gap_ev = float(getattr(elf_data, "gap_ev", 0.0))
    if gap_ev > 0.0 and gap_ev <= float(max_omega_ev):
        ax.axvline(gap_ev, color="#009E73", linestyle="--", linewidth=1.2, label=f"$E_g = {gap_ev:.2f}$ eV")

    ax.set_xlim(0.0, float(max_omega_ev))
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel(r"Loss energy $\omega$ (eV)")
    ax.set_ylabel(r"$\mathrm{Im}[-1/\varepsilon(\omega)]$")
    ax.set_title(title or f"Optical ELF: {getattr(elf_data, 'name', 'Material')}")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    if save_path is not None:
        out = pathlib.Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")

    if show and _effective_show(enabled):
        plt.show()
    elif not show:
        plt.close(fig)
    return fig, ax


__all__ = [
    "disable",
    "disabled",
    "enable",
    "enabled",
    "export_povray",
    "has_display",
    "is_enabled",
    "plot_bo_result",
    "plot_cluster",
    "plot_elf",
    "plot_potentials",
    "plot_self_energy",
    "plot_tmatrix",
    "render_cluster_image",
    "reset",
    "set_enabled",
    "view_cluster",
]
