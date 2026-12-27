"""Publication-grade Matplotlib Studio 3-panel crystal/cluster preview renderer.

Kept strictly separate from ``korringa.viz`` so importing ``korringa``,
``korringa.viz``, ``korringa.tui.builder``, or ``korringa.tui.renderers`` never
imports ``matplotlib``. All ``matplotlib`` imports happen lazily inside
:func:`render_cluster_figure`.

Layout:
  - Panel A: Top orthographic view ``[001]`` (x-y) with emitter double halo,
    dashed nearest-neighbor coordination shell, and labeled ``d_NN``.
  - Panel B: Side orthographic view ``[100]`` (x-z) showing layer heights,
    buckling, translucent ``z_surf`` surface barrier plane, and emitter depth ``d``.
  - Panel C: 3D isometric studio view with dual-colored bonds, depth-cued
    multi-layer shaded spheres (ambient rim + specular highlight), axis triad,
    and a crisp ``2 Å`` scale bar.
  - Header & footer: crisp title, element swatch legend with counts, and
    compact ``ClusterCertificate`` metadata strip.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np

from . import viz

# Studio color tokens (light publication palette)
_FIG_BG = "#FAFBFD"
_AX_BG = "#FFFFFF"
_SPINE = "#CBD5E1"
_GRID = "#E8EEF5"
_TEXT_DARK = "#0F172A"
_TEXT_MUTED = "#475569"
_EMITTER_HALO = "#E11D48"  # crisp rose-crimson accent
_EMITTER_RING = "#F59E0B"  # amber inner accent
_SURFACE_BLUE = "#2563EB"
_BOND_LIGHT = "#94A3B8"
_DEPTH_FADE_BG = np.array([241.0, 245.0, 249.0]) / 255.0


def _unpack_cluster_and_cert(
    cluster_or_vc: Any,
    certificate: Any | None = None,
) -> tuple[Any, Any | None, float | None]:
    """Accept either a ``VerifiedCluster`` or a plain ``Cluster`` / mapping."""
    cert = certificate
    cl = cluster_or_vc
    if hasattr(cluster_or_vc, "cluster") and hasattr(cluster_or_vc, "certificate"):
        cl = cluster_or_vc.cluster
        if cert is None:
            cert = cluster_or_vc.certificate
    z_surf = getattr(cl, "z_surf", None)
    if z_surf is None and isinstance(cl, dict):
        z_surf = cl.get("z_surf", None)
    z_surf_val = float(z_surf) if z_surf is not None and math.isfinite(float(z_surf)) else None
    return cl, cert, z_surf_val


# Approximate covalent radii (Å) for chemically accurate bond detection
_COVALENT_R_A: dict[str, float] = {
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
    "Zr": 1.75,
    "Nb": 1.64,
    "Mo": 1.54,
    "Rh": 1.42,
    "Pd": 1.39,
    "Ag": 1.45,
    "In": 1.42,
    "Sn": 1.39,
    "Sb": 1.39,
    "Te": 1.38,
    "Ta": 1.70,
    "W": 1.62,
    "Ir": 1.41,
    "Pt": 1.36,
    "Au": 1.36,
    "Pb": 1.46,
    "Bi": 1.48,
}


def _compute_chemical_bonds(
    pos: np.ndarray,
    symbols: list[str],
    z_arr: np.ndarray,
    max_atoms: int = 450,
) -> list[tuple[int, int]]:
    """Compute chemically aware nearest-neighbor bonds using covalent radii."""
    real = np.where(z_arr > 0)[0]
    if real.size < 2 or real.size > max_atoms:
        return []
    pr = pos[real]
    cr = np.array([_COVALENT_R_A.get(symbols[int(idx)].strip(), 1.30) for idx in real], dtype=np.float64)
    diff = pr[:, None, :] - pr[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    rcut = np.minimum(3.35, 1.16 * (cr[:, None] + cr[None, :]))
    # Keep B-B, C-C, Mo-S, W-S, Cu-Cu, Ag-Ag crisp; exclude long weak adlayer-metal bonds slightly above sum
    np.fill_diagonal(dmat, np.inf)
    ia, ib = np.where(np.triu((dmat <= rcut) & (dmat > 0.4), k=1))
    return [(int(real[a]), int(real[b])) for a, b in zip(ia.tolist(), ib.tolist())]


def _atom_radii_A(z_arr: np.ndarray, rmt: np.ndarray | None) -> np.ndarray:
    """Visual atomic radii in Angstroms calibrated for orthographic clarity."""
    if rmt is not None:
        return np.clip(0.36 * rmt, 0.28, 0.62)
    # Smooth covalent-like curve spanning H/B (small) through Ag/Au/W (large)
    z_clip = np.clip(z_arr.astype(np.float64), 1.0, 92.0)
    r = 0.28 + 0.0040 * z_clip + 0.06 * np.sqrt(z_clip / 30.0)
    return np.where(z_arr == 0, 0.24, np.clip(r, 0.28, 0.60))


def _blend(rgb: np.ndarray, target: np.ndarray, t: float) -> np.ndarray:
    t_c = max(0.0, min(1.0, float(t)))
    return np.clip((1.0 - t_c) * rgb + t_c * target, 0.0, 1.0)


def _draw_shaded_sphere_2d(
    ax: Any,
    Circle: Any,
    x: float,
    y: float,
    radius: float,
    color_rgb: np.ndarray,
    *,
    depth_fade: float = 0.0,
    is_emitter: bool = False,
    is_empty_sphere: bool = False,
    zorder: float = 2.0,
    edge_alpha: float = 0.78,
) -> None:
    """Draw a clean modern VESTA-like shaded sphere (or dashed ring for Z=0 empty sphere)."""
    if is_empty_sphere:
        ax.add_patch(
            Circle(
                (x, y),
                radius,
                facecolor="#ECFEFF",
                edgecolor="#06B6D4",
                linestyle=(0, (3, 2)),
                linewidth=0.85,
                alpha=0.45,
                zorder=max(0.5, zorder - 0.5),
            )
        )
        return
    base = np.array([0.88, 0.11, 0.28]) if is_emitter else _blend(color_rgb, _DEPTH_FADE_BG, depth_fade)
    rim_rgb = _blend(base, np.array([0.08, 0.12, 0.19]), 0.48)
    edge_col = _EMITTER_HALO if is_emitter else rim_rgb
    lw = 1.45 if is_emitter else 0.65

    if is_emitter:
        halo_outer = Circle(
            (x, y),
            radius * 1.46,
            facecolor="none",
            edgecolor=_EMITTER_HALO,
            linewidth=1.55,
            alpha=0.88,
            zorder=zorder - 0.02,
        )
        halo_inner = Circle(
            (x, y),
            radius * 1.24,
            facecolor="#FEF3C7",
            edgecolor=_EMITTER_RING,
            linewidth=1.15,
            alpha=0.92,
            zorder=zorder - 0.01,
        )
        ax.add_patch(halo_outer)
        ax.add_patch(halo_inner)

    # Slight soft body disc
    ax.add_patch(
        Circle(
            (x, y),
            radius,
            facecolor=tuple(base),
            edgecolor=(*edge_col, edge_alpha) if not is_emitter else _EMITTER_HALO,
            linewidth=lw,
            zorder=zorder,
        )
    )
    # Offset lit midtone cap (upper-left key light)
    lit = _blend(base, np.array([1.0, 1.0, 1.0]), 0.28)
    ax.add_patch(
        Circle(
            (x - 0.16 * radius, y + 0.16 * radius),
            radius * 0.66,
            facecolor=tuple(lit),
            edgecolor="none",
            alpha=0.52 * (1.0 - 0.45 * depth_fade),
            zorder=zorder + 0.002,
        )
    )
    # Crisp specular highlight
    spec = _blend(base, np.array([1.0, 1.0, 1.0]), 0.80)
    ax.add_patch(
        Circle(
            (x - 0.28 * radius, y + 0.28 * radius),
            radius * 0.26,
            facecolor=tuple(spec),
            edgecolor="none",
            alpha=0.72 * (1.0 - 0.55 * depth_fade),
            zorder=zorder + 0.004,
        )
    )


def _style_ortho_ax(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(_AX_BG)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=_TEXT_DARK, pad=9, loc="left")
    ax.set_xlabel(xlabel, fontsize=9.0, color=_TEXT_MUTED, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=9.0, color=_TEXT_MUTED, labelpad=4)
    ax.tick_params(labelsize=8.0, colors=_TEXT_MUTED, length=3.0, width=0.7)
    ax.grid(True, linestyle=":", linewidth=0.6, color=_GRID, zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_edgecolor(_SPINE)
        sp.set_linewidth(0.85)
    ax.set_aspect("equal", adjustable="box")


def _compute_nn_shell(pos: np.ndarray, z_arr: np.ndarray, em_idx: int) -> tuple[float | None, int]:
    """Return nearest-neighbor distance (Å) and approximate count around emitter."""
    if pos.shape[0] < 2:
        return None, 0
    dists = np.linalg.norm(pos - pos[em_idx : em_idx + 1], axis=1)
    dists[em_idx] = np.inf
    real_mask = z_arr > 0
    real_mask[em_idx] = False
    if not np.any(real_mask):
        return None, 0
    d_real = dists[real_mask]
    d_min = float(np.min(d_real))
    if not math.isfinite(d_min) or d_min <= 1e-6:
        return None, 0
    cn = int(np.sum(d_real <= 1.18 * d_min))
    return d_min, cn


def _draw_scale_bar(
    ax: Any,
    x0: float,
    y0: float,
    length_A: float = 2.0,
    *,
    label: str | None = None,
) -> None:
    """Draw a crisp publication scale bar with end caps in data coordinates."""
    txt = label or f"{length_A:g} Å"
    tick = 0.08 * length_A
    ax.plot([x0, x0 + length_A], [y0, y0], color=_TEXT_DARK, linewidth=2.2, solid_capstyle="butt", zorder=20)
    ax.plot([x0, x0], [y0 - tick, y0 + tick], color=_TEXT_DARK, linewidth=1.2, zorder=20)
    ax.plot(
        [x0 + length_A, x0 + length_A], [y0 - tick, y0 + tick], color=_TEXT_DARK, linewidth=1.2, zorder=20
    )
    ax.text(
        x0 + 0.5 * length_A,
        y0 + 1.55 * tick,
        txt,
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=_TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.80),
        zorder=21,
    )


def _draw_axis_triad(ax: Any, R_cam: np.ndarray, origin_xy: tuple[float, float], length: float) -> None:
    """Draw a clean 3D crystallographic axis triad projected by ``R_cam``."""
    ox, oy = origin_xy
    axes_spec = [
        (np.array([1.0, 0.0, 0.0]), "x", "#DC2626"),
        (np.array([0.0, 1.0, 0.0]), "y", "#16A34A"),
        (np.array([0.0, 0.0, 1.0]), "z", "#2563EB"),
    ]
    # Draw faint backdrop disc so labels remain readable over atoms
    import matplotlib.patches as mpatches

    ax.add_patch(
        mpatches.Circle(
            (ox, oy),
            length * 1.38,
            facecolor="#FFFFFF",
            edgecolor=_SPINE,
            linewidth=0.7,
            alpha=0.86,
            zorder=18,
        )
    )
    for vec, name, col in axes_spec:
        proj = vec @ R_cam
        dx, dy = float(proj[0]) * length, float(proj[1]) * length
        if math.hypot(dx, dy) < 0.05 * length:
            continue
        ax.annotate(
            "",
            xy=(ox + dx, oy + dy),
            xytext=(ox, oy),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=col, lw=1.45),
            zorder=19,
        )
        ax.text(
            ox + 1.24 * dx,
            oy + 1.24 * dy,
            name,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=col,
            zorder=20,
        )


def render_cluster_figure(
    cluster_or_vc: Any,
    out_path: Union[str, Path],
    *,
    title: Optional[str] = None,
    certificate: Any | None = None,
    elev_deg: float = 24.0,
    azim_deg: float = 38.0,
    dpi: int = 220,
    show_bonds: bool = True,
    show_z_surf: bool = True,
    annotate_nn: bool = True,
    figsize: Tuple[float, float] = (14.4, 5.25),
) -> Path:
    """Render a modern 3-panel light-studio figure (Top + Side + 3D Iso) of a cluster.

    Supports ``.png``, ``.pdf``, and ``.svg`` output paths transparently.
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    cl, cert, z_surf_val = _unpack_cluster_and_cert(cluster_or_vc, certificate)
    pos, symbols, z_arr, em_idx, rmt = viz._extract_cluster_arrays(cl)
    n = pos.shape[0]
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=figsize, facecolor=_FIG_BG)
    gs = GridSpec(
        1,
        3,
        figure=fig,
        left=0.052,
        right=0.985,
        top=0.77,
        bottom=0.165,
        wspace=0.22,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_side = fig.add_subplot(gs[0, 1])
    ax_iso = fig.add_subplot(gs[0, 2])

    if n == 0:
        for ax, lbl in ((ax_top, "A  Top [001]"), (ax_side, "B  Side [100]"), (ax_iso, "C  3D Studio")):
            _style_ortho_ax(ax, lbl, "x (Å)", "y (Å)")
            ax.text(
                0.5, 0.5, "Empty cluster", transform=ax.transAxes, ha="center", va="center", color=_TEXT_MUTED
            )
        fig.savefig(out_p, dpi=dpi, facecolor=_FIG_BG)
        plt.close(fig)
        return out_p

    # Center horizontally around emitter for clean crystallographic framing
    origin = pos[em_idx].copy()
    p_rel = pos - origin[None, :]
    z_surf_rel = (z_surf_val - float(origin[2])) if z_surf_val is not None else None
    z_surf_plane, surface_mask, bulk_mask, surf_center_xy, surf_radius = viz._detect_surface_and_bulk(
        pos, symbols, z_arr
    )
    z_surf_plane_rel = z_surf_plane - float(origin[2])
    surf_c_rel = surf_center_xy - origin[:2]
    radii = _atom_radii_A(z_arr, rmt)
    colors = [viz._site_color01(symbols[i], int(z_arr[i])) for i in range(n)]
    if np.any(bulk_mask):
        fade_tgt = np.array([0.82, 0.85, 0.89])
        for bi in np.where(bulk_mask)[0]:
            colors[int(bi)] = _blend(colors[int(bi)], fade_tgt, 0.42)
    bonds = (
        viz._compute_bonds(
            pos,
            z_arr,
            symbols=symbols,
            max_atoms=1200,
            bond_mode="selective",
            surface_mask=surface_mask,
            bulk_mask=bulk_mask,
            em_idx=em_idx,
        )
        if show_bonds
        else []
    )
    nn_dist, nn_cn = _compute_nn_shell(pos, z_arr, em_idx)

    # Shared bounds with generous padding so nothing touches spines
    xy_min = np.min(p_rel[:, :2] - radii[:, None], axis=0)
    xy_max = np.max(p_rel[:, :2] + radii[:, None], axis=0)
    xy_span = float(max(xy_max[0] - xy_min[0], xy_max[1] - xy_min[1], 4.0))
    xy_pad = 0.13 * xy_span
    xc = 0.5 * float(xy_min[0] + xy_max[0])
    yc = 0.5 * float(xy_min[1] + xy_max[1])
    xy_half = 0.5 * xy_span + xy_pad

    z_min_v = float(np.min(p_rel[:, 2] - radii))
    z_max_v = float(np.max(p_rel[:, 2] + radii))
    if z_surf_rel is not None and show_z_surf:
        z_min_v = min(z_min_v, z_surf_rel - 0.55)
        z_max_v = max(z_max_v, z_surf_rel + 0.55)
    z_pad = max(0.85, 0.14 * max(z_max_v - z_min_v, 2.5))
    ax_side_z_lo = z_min_v - z_pad
    ax_side_z_hi = z_max_v + z_pad
    # Detect distinct atomic z-layers on REAL atoms only (centroid-linked, tol=0.30 Å)
    real_z = np.sort(p_rel[z_arr > 0, 2]) if np.any(z_arr > 0) else np.sort(p_rel[:, 2])
    z_layers: list[float] = []
    grp: list[float] = [float(real_z[0])]
    for zv in real_z[1:]:
        if abs(float(zv) - float(np.mean(grp))) <= 0.30:
            grp.append(float(zv))
        else:
            z_layers.append(float(np.mean(grp)))
            grp = [float(zv)]
    z_layers.append(float(np.mean(grp)))
    z_layers.sort(reverse=True)  # top layer first

    # --- Panel A: Top View [001] (x-y) ---
    _style_ortho_ax(ax_top, "A   Top View [001]", "x (Å)", "y (Å)")
    if int(np.sum(surface_mask)) >= 3:
        ax_top.add_patch(
            mpatches.Circle(
                (float(surf_c_rel[0]), float(surf_c_rel[1])),
                float(surf_radius),
                facecolor="#38BDF8",
                edgecolor="#0284C7",
                linestyle="--",
                linewidth=1.25,
                alpha=0.14,
                zorder=0.8,
            )
        )
        ax_top.add_patch(
            mpatches.Circle(
                (float(surf_c_rel[0]), float(surf_c_rel[1])),
                float(surf_radius),
                facecolor="none",
                edgecolor="#0284C7",
                linestyle="--",
                linewidth=1.25,
                alpha=0.82,
                zorder=1.1,
            )
        )
    if show_bonds:
        z_span = float(np.ptp(p_rel[:, 2]))
        for i, j in bonds:
            zm = 0.5 * float(p_rel[i, 2] + p_rel[j, 2])
            zf = 0.44 * (1.0 - (zm - float(p_rel[:, 2].min())) / max(z_span, 1e-6)) if z_span > 0.25 else 0.0
            ax_top.plot(
                [p_rel[i, 0], p_rel[j, 0]],
                [p_rel[i, 1], p_rel[j, 1]],
                color=_blend(np.array([0.45, 0.52, 0.62]), _DEPTH_FADE_BG, zf),
                linewidth=1.05,
                alpha=0.72,
                zorder=2.0 + (zm - float(p_rel[:, 2].min())) / max(z_span, 1e-6) * 5.0 - 0.15,
            )
    z_lo, z_hi = float(p_rel[:, 2].min()), float(p_rel[:, 2].max())
    z_rng = max(z_hi - z_lo, 1e-6)
    for i in np.argsort(p_rel[:, 2]):
        fade = 0.44 * (1.0 - (float(p_rel[i, 2]) - z_lo) / z_rng) if z_rng > 0.25 else 0.0
        _draw_shaded_sphere_2d(
            ax_top,
            mpatches.Circle,
            float(p_rel[i, 0]),
            float(p_rel[i, 1]),
            float(radii[i]),
            colors[i],
            depth_fade=fade,
            is_emitter=(int(i) == em_idx),
            is_empty_sphere=(int(z_arr[i]) == 0),
            zorder=2.0 + (float(p_rel[i, 2]) - z_lo) / z_rng * 5.0,
        )
    if annotate_nn and (
        nn_dist is not None or (cert is not None and getattr(cert, "emitter_nn_min_A", None) is not None)
    ):
        c_min = getattr(cert, "emitter_nn_min_A", None) if cert is not None else None
        c_max = getattr(cert, "emitter_nn_max_A", None) if cert is not None else None
        c_cn = getattr(cert, "emitter_cn", None) if cert is not None else None
        if c_min is not None and c_max is not None and c_cn is not None:
            r_ring = float(c_max)
            if abs(float(c_max) - float(c_min)) > 0.01:
                nn_label = rf"$d_{{\mathrm{{NN}}}} = {float(c_min):.2f}\text{{–}}{float(c_max):.2f}\ \mathrm{{\AA}}$ (CN={int(c_cn)})"
            else:
                nn_label = rf"$d_{{\mathrm{{NN}}}} = {float(c_min):.3f}\ \mathrm{{\AA}}$ (CN={int(c_cn)})"
        else:
            assert nn_dist is not None
            r_ring = float(nn_dist)
            nn_label = rf"$d_{{\mathrm{{NN}}}} = {float(nn_dist):.3f}\ \mathrm{{\AA}}$ (CN={nn_cn})"
        nn_circle = mpatches.Circle(
            (0.0, 0.0),
            r_ring,
            facecolor="none",
            edgecolor=_EMITTER_HALO,
            linestyle=(0, (4, 3)),
            linewidth=1.20,
            alpha=0.86,
            zorder=12,
        )
        ax_top.add_patch(nn_circle)
        # Callout placed diagonally into upper-right open corner inside axes
        ang_c = math.radians(38.0)
        p_ring = (r_ring * math.cos(ang_c), r_ring * math.sin(ang_c))
        p_txt = (xc + xy_half * 0.94, yc + xy_half * 0.93)
        ax_top.annotate(
            nn_label,
            xy=p_ring,
            xytext=p_txt,
            ha="right",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=_EMITTER_HALO,
            bbox=dict(
                boxstyle="round,pad=0.22", facecolor="#FFF1F2", edgecolor="#FDA4AF", linewidth=0.8, alpha=0.96
            ),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.32,head_width=0.18",
                color=_EMITTER_HALO,
                lw=1.0,
                alpha=0.85,
                connectionstyle="arc3,rad=-0.12",
            ),
            zorder=16,
        )
    ax_top.set_xlim(xc - xy_half, xc + xy_half)
    ax_top.set_ylim(yc - xy_half, yc + xy_half)

    # --- Panel B: Side View [100] (x-z) ---
    _style_ortho_ax(ax_side, "B   Side View [100]", "x (Å)", "z − z_emit (Å)")
    x_side_half = xy_half * 1.12
    if show_z_surf and z_surf_rel is not None:
        ax_side.axhspan(z_surf_rel, ax_side_z_hi + 4.0, facecolor="#EFF6FF", alpha=0.55, zorder=0.2)
        ax_side.axhline(
            z_surf_rel, color=_SURFACE_BLUE, linestyle="--", linewidth=1.35, alpha=0.90, zorder=11
        )
        ax_side.text(
            xc + x_side_half * 0.96,
            z_surf_rel + 0.16,
            f"z_surf ({z_surf_val:.2f} Å)",
            ha="right",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=_SURFACE_BLUE,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
            zorder=14,
        )
    if len(z_layers) >= 2:
        z_top, z_sub = z_layers[0], z_layers[1]
        dz_val = abs(z_top - z_sub)
        if dz_val >= 0.45:
            x_dz = xc - x_side_half * 0.88
            ax_side.annotate(
                "",
                xy=(x_dz, z_top),
                xytext=(x_dz, z_sub),
                arrowprops=dict(arrowstyle="<->", color="#0F766E", lw=1.25),
                zorder=13,
            )
            ax_side.text(
                x_dz + 0.22,
                0.5 * (z_top + z_sub),
                rf"$\Delta z = {dz_val:.2f}\ \mathrm{{\AA}}$",
                ha="left",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color="#0F766E",
                bbox=dict(
                    boxstyle="round,pad=0.12",
                    facecolor="#F0FDFA",
                    edgecolor="#99F6E4",
                    linewidth=0.7,
                    alpha=0.94,
                ),
                zorder=15,
            )
    if show_bonds:
        y_lo, y_hi = float(p_rel[:, 1].min()), float(p_rel[:, 1].max())
        y_rng = max(y_hi - y_lo, 1e-6)
        for i, j in bonds:
            ym = 0.5 * float(p_rel[i, 1] + p_rel[j, 1])
            yf = 0.50 * ((ym - y_lo) / y_rng) if y_rng > 0.25 else 0.0
            ax_side.plot(
                [p_rel[i, 0], p_rel[j, 0]],
                [p_rel[i, 2], p_rel[j, 2]],
                color=_blend(np.array([0.45, 0.52, 0.62]), _DEPTH_FADE_BG, yf),
                linewidth=1.05,
                alpha=0.70,
                zorder=1.0,
            )
    y_lo, y_hi = float(p_rel[:, 1].min()), float(p_rel[:, 1].max())
    y_rng = max(y_hi - y_lo, 1e-6)
    # Atoms with smaller y are closer to viewer looking along +y -> larger y drawn first
    for i in np.argsort(-p_rel[:, 1]):
        fade = 0.44 * ((float(p_rel[i, 1]) - y_lo) / y_rng) if y_rng > 0.25 else 0.0
        _draw_shaded_sphere_2d(
            ax_side,
            mpatches.Circle,
            float(p_rel[i, 0]),
            float(p_rel[i, 2]),
            float(radii[i]),
            colors[i],
            depth_fade=fade,
            is_emitter=(int(i) == em_idx),
            is_empty_sphere=(int(z_arr[i]) == 0),
            zorder=2.0 + (y_hi - float(p_rel[i, 1])) / y_rng * 5.0,
        )
    ax_side.axhline(0.0, color=_EMITTER_RING, linestyle=":", linewidth=0.95, alpha=0.75, zorder=1.1)
    # Restore buried emitter depth d callout on right side (opposite Δz)
    if show_z_surf and z_surf_rel is not None and z_surf_rel > 0.40:
        x_d = xc + x_side_half * 0.88
        ax_side.annotate(
            "",
            xy=(x_d, z_surf_rel),
            xytext=(x_d, 0.0),
            arrowprops=dict(arrowstyle="<->", color=_SURFACE_BLUE, lw=1.15),
            zorder=13,
        )
        ax_side.text(
            x_d - 0.22,
            0.5 * z_surf_rel,
            rf"$d={z_surf_rel:.2f}\ \mathrm{{\AA}}$",
            ha="right",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=_SURFACE_BLUE,
            bbox=dict(
                boxstyle="round,pad=0.10", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.6, alpha=0.92
            ),
            zorder=14,
        )
    # Keep Panel B readable even for ultra-wide planar 2D sheets (cap aspect distortion <= 2.5x)
    z_box_span = max(ax_side_z_hi - ax_side_z_lo, 2.5)
    x_box_span = 2.0 * x_side_half
    z_box_mid = 0.5 * (ax_side_z_hi + ax_side_z_lo)
    raw_ratio = x_box_span / max(z_box_span, 1e-6)
    if raw_ratio > 4.0:
        ax_side.set_aspect("auto")
    else:
        ax_side.set_aspect("equal", adjustable="box")
    ax_side.set_xlim(xc - x_side_half, xc + x_side_half)
    ax_side.set_ylim(z_box_mid - 0.5 * z_box_span, z_box_mid + 0.5 * z_box_span)
    ax_side.set_anchor("C")

    # --- Panel C: 3D Isometric Studio View ---
    _style_ortho_ax(ax_iso, f"C   3D Studio (el={elev_deg:.0f}°, az={azim_deg:.0f}°)", "u (Å)", "v (Å)")
    ax_iso.grid(False)
    ax_iso.set_xticks([])
    ax_iso.set_yticks([])
    ax_iso.set_xlabel("")
    ax_iso.set_ylabel("")
    center_3d = 0.5 * (p_rel.min(axis=0) + p_rel.max(axis=0))
    R_cam = viz._camera_basis(elev_deg, azim_deg)
    p_cam = (p_rel - center_3d[None, :]) @ R_cam

    d_lo, d_hi = float(p_cam[:, 2].min()), float(p_cam[:, 2].max())
    d_rng = max(d_hi - d_lo, 1e-6)
    u_min, u_max = float(np.min(p_cam[:, 0] - radii)), float(np.max(p_cam[:, 0] + radii))
    v_min, v_max = float(np.min(p_cam[:, 1] - radii)), float(np.max(p_cam[:, 1] + radii))
    iso_span = max(u_max - u_min, v_max - v_min, 4.0)
    iso_half = 0.5 * iso_span * 1.24
    uc, vc = 0.5 * (u_min + u_max), 0.5 * (v_min + v_max)

    if show_bonds:
        for i, j in bonds:
            p1 = p_cam[i, :2]
            p2 = p_cam[j, :2]
            vec = p2 - p1
            dist2d = float(np.hypot(vec[0], vec[1]))
            if dist2d < 1e-4:
                continue
            u = vec / dist2d
            s1 = p1 + u * min(0.76 * float(radii[i]), 0.45 * dist2d)
            s2 = p2 - u * min(0.76 * float(radii[j]), 0.45 * dist2d)
            if float(np.dot(s2 - s1, u)) <= 0.0:
                continue
            mid = 0.5 * (s1 + s2)
            dm = 0.5 * float(p_cam[i, 2] + p_cam[j, 2])
            fade = 0.52 * (1.0 - (dm - d_lo) / d_rng) if d_rng > 0.25 else 0.0
            c_i = _blend(colors[i], np.array([0.38, 0.44, 0.52]), 0.35)
            c_j = _blend(colors[j], np.array([0.38, 0.44, 0.52]), 0.35)
            c_i = _blend(c_i, _DEPTH_FADE_BG, fade)
            c_j = _blend(c_j, _DEPTH_FADE_BG, fade)
            z_ord = 1.5 + (dm - d_lo) / d_rng * 5.0 - 0.12
            ax_iso.plot(
                [s1[0], mid[0]],
                [s1[1], mid[1]],
                color=tuple(c_i),
                lw=1.45,
                solid_capstyle="butt",
                zorder=z_ord,
            )
            ax_iso.plot(
                [mid[0], s2[0]],
                [mid[1], s2[1]],
                color=tuple(c_j),
                lw=1.45,
                solid_capstyle="butt",
                zorder=z_ord,
            )

    if int(np.sum(surface_mask)) >= 3:
        th_r = np.linspace(0.0, 2.0 * math.pi, 97, dtype=np.float64)
        rw = np.column_stack(
            [
                surf_c_rel[0] + surf_radius * np.cos(th_r),
                surf_c_rel[1] + surf_radius * np.sin(th_r),
                np.full_like(th_r, z_surf_plane_rel),
            ]
        )
        rc = (rw - center_3d[None, :]) @ R_cam
        ax_iso.fill(rc[:, 0], rc[:, 1], facecolor="#38BDF8", edgecolor="none", alpha=0.07, zorder=1.0)
        ax_iso.plot(rc[:, 0], rc[:, 1], color="#0284C7", ls="--", lw=1.25, alpha=0.82, zorder=8.2)
        ir_max = int(np.argmax(rc[:, 0]))
        ax_iso.text(
            float(rc[ir_max, 0]),
            float(rc[ir_max, 1]),
            "Surface",
            fontsize=6.5,
            fontweight="bold",
            color="#0369A1",
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#7DD3FC", lw=0.6, alpha=0.90),
            zorder=16,
        )

    for i in np.argsort(p_cam[:, 2]):
        fade = 0.48 * (1.0 - (float(p_cam[i, 2]) - d_lo) / d_rng) if d_rng > 0.25 else 0.0
        _draw_shaded_sphere_2d(
            ax_iso,
            mpatches.Circle,
            float(p_cam[i, 0]),
            float(p_cam[i, 1]),
            float(radii[i]),
            colors[i],
            depth_fade=fade,
            is_emitter=(int(i) == em_idx),
            is_empty_sphere=(int(z_arr[i]) == 0),
            zorder=2.0 + (float(p_cam[i, 2]) - d_lo) / d_rng * 5.0,
        )

    ax_iso.set_xlim(uc - iso_half, uc + iso_half)
    ax_iso.set_ylim(vc - iso_half, vc + iso_half)

    # Emitter callout arrow in Panel C
    em_sym_c = symbols[em_idx]
    em_core_c = ""
    if hasattr(cl, "emitter") and getattr(cl.emitter, "core_level", None):
        em_core_c = f" {cl.emitter.core_level}"
    ex_i, ey_i = float(p_cam[em_idx, 0]), float(p_cam[em_idx, 1])
    tx_i = uc - iso_half * 0.88 if ex_i >= uc else uc + iso_half * 0.88
    ha_i = "left" if ex_i >= uc else "right"
    ty_i = vc + iso_half * 0.82
    ax_iso.annotate(
        f"Emitter ({em_sym_c}{em_core_c})",
        xy=(ex_i, ey_i),
        xytext=(tx_i, ty_i),
        ha=ha_i,
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFF1F2", ec="#E11D48", lw=0.9, alpha=0.95),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.35,head_width=0.20", color="#BE123C", lw=1.35, shrinkB=5
        ),
        zorder=22,
    )

    # Axis triad (bottom-left) & scale bar (bottom-right)
    triad_len = 0.145 * iso_half
    _draw_axis_triad(ax_iso, R_cam, (uc - iso_half * 0.78, vc - iso_half * 0.74), triad_len)
    scale_len = 2.0 if iso_half <= 9.0 else 5.0
    _draw_scale_bar(ax_iso, uc + iso_half * 0.86 - scale_len, vc - iso_half * 0.82, length_A=scale_len)

    # --- Header: title + element swatch legend ---
    em_sym = symbols[em_idx]
    fig_title = title or f"Cluster Studio Preview — {em_sym}[{em_idx}] Emitter ({n} atoms)"
    fig.text(0.052, 0.935, fig_title, fontsize=13.0, fontweight="bold", color=_TEXT_DARK, ha="left", va="top")

    counts = Counter(symbols)
    legend_handles = []
    for sym, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        # Pick matching Z for palette
        idx_s = symbols.index(sym)
        col = viz._site_color01(sym, int(z_arr[idx_s]))
        legend_handles.append(
            mpatches.Patch(facecolor=tuple(col), edgecolor="#475569", linewidth=0.7, label=f"{sym} ({cnt})")
        )
    legend_handles.append(
        mpatches.Patch(
            facecolor="#E11D48",
            edgecolor="#881337",
            linewidth=1.4,
            label=f"Emitter: {em_sym}[{em_idx}]",
        )
    )
    if np.any(bulk_mask):
        b_sym = symbols[int(np.where(bulk_mask)[0][0])]
        b_col = _blend(
            viz._site_color01(b_sym, int(z_arr[int(np.where(bulk_mask)[0][0])])),
            np.array([0.82, 0.85, 0.89]),
            0.42,
        )
        legend_handles.append(
            mpatches.Patch(
                facecolor=tuple(b_col),
                edgecolor="#94A3B8",
                linewidth=0.7,
                label=f"Bulk {b_sym} ({int(np.sum(bulk_mask))})",
            )
        )
    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.048, 0.885),
        ncol=min(8, len(legend_handles)),
        frameon=False,
        fontsize=8.6,
        handlelength=1.25,
        columnspacing=1.35,
    )

    # --- Footer: ClusterCertificate strip ---
    if cert is not None:
        cert_txt = cert.summary()
        badge_bg = "#ECFDF5" if not getattr(cert, "warnings", ()) else "#FEF3C7"
        badge_edge = "#10B981" if not getattr(cert, "warnings", ()) else "#F59E0B"
        badge_fg = "#065F46" if not getattr(cert, "warnings", ()) else "#92400E"
        status_tag = "CERTIFIED PASS" if not getattr(cert, "warnings", ()) else "CERTIFIED (WARNINGS)"
        line = f"{status_tag}  |  {cert_txt}"
    else:
        nn_txt = f"d_NN={nn_dist:.3f} Å, CN={nn_cn}" if nn_dist is not None else "d_NN=n/a"
        z_txt = f"z_surf={z_surf_val:.2f} Å" if z_surf_val is not None else "z_surf=n/a"
        badge_bg, badge_edge, badge_fg = "#F1F5F9", "#CBD5E1", _TEXT_MUTED
        line = f"GEOMETRY PREVIEW  |  N={n} atoms  ·  em={em_sym}[{em_idx}]  ·  {nn_txt}  ·  {z_txt}"

    fig.text(
        0.518,
        0.036,
        line,
        ha="center",
        va="center",
        fontsize=8.0,
        family="monospace",
        color=badge_fg,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=badge_bg, edgecolor=badge_edge, linewidth=0.9),
    )

    fig.savefig(out_p, dpi=dpi, facecolor=_FIG_BG)
    plt.close(fig)
    return out_p


def draw_vesta_ball_2d(
    ax: Any,
    x: float,
    y: float,
    radius_A: float,
    symbol: str,
    *,
    z_atomic: int | None = None,
    is_emitter: bool = False,
    alpha: float = 1.0,
    zorder: float = 5.0,
    edge_alpha: float = 0.85,
) -> None:
    """Draw a single VESTA-style shaded sphere in 2D orthographic coordinates."""
    from matplotlib.patches import Circle

    sym = str(symbol).strip()
    z_val = 0 if sym.upper() in ("X", "ES", "EMPTY") else (29 if z_atomic is None else int(z_atomic))
    col = viz._site_color01(sym, z_val)
    fade = max(0.0, min(0.75, 1.0 - float(alpha)))
    _draw_shaded_sphere_2d(
        ax,
        Circle,
        float(x),
        float(y),
        float(radius_A),
        col,
        depth_fade=fade,
        is_emitter=is_emitter,
        is_empty_sphere=(z_val == 0),
        zorder=zorder,
        edge_alpha=edge_alpha,
    )


def render_vesta_panel(
    ax: Any,
    cluster: Any,
    *,
    elev_deg: float = 22.0,
    azim_deg: float = 35.0,
    width: int = 760,
    height: int = 560,
    supersample: int = 2,
    show_bonds: bool = True,
    show_emitter: bool = True,
    show_polyhedra: bool = False,
    polyhedra_centers: Any = None,
    polyhedra_alpha: float = 0.28,
    center: Any = None,
    half_extent: float | None = None,
    atom_radius_scale: float = 1.0,
    bond_radius_scale: float = 1.0,
    atom_colors: Any = None,
    bond_mode: str = "selective",
    highlight_surface_layer: bool = True,
    show_surface_plane: bool = True,
    highlight_emitter_color: bool = True,
    show_emitter_callout: bool = True,
    emitter_callout_text: str | None = None,
    title: str | None = None,
    title_fontsize: float = 9.0,
    show_triad: bool = True,
    show_scalebar: bool = True,
    show_legend: bool = True,
    emitter_label: str | None = None,
    axis_labels: tuple[str, str, str] = ("a", "b", "c"),
) -> dict[str, Any]:
    """Render a publication-grade VESTA-style 3D crystal panel into an existing Matplotlib ``ax``.

    Uses pure-NumPy analytical ray-tracing (:func:`korringa.viz.render_cluster_rgb`
    with ``style="vesta"`` and ``supersample=2``), then overlays crisp vector
    surface-plane ring, emitter callout arrow, crystallographic axes (RGB triad),
    exact ``2 Å`` scale bar, and element swatches.
    """
    from matplotlib.lines import Line2D

    cl, _, _ = _unpack_cluster_and_cert(cluster)
    eff_bond_scale = (
        0.82 * bond_radius_scale
        if (bond_mode == "selective" and abs(bond_radius_scale - 1.0) < 1e-6)
        else bond_radius_scale
    )
    rgb = viz.render_cluster_rgb(
        cl,
        width=width,
        height=height,
        elev_deg=elev_deg,
        azim_deg=azim_deg,
        show_emitter=show_emitter,
        show_bonds=show_bonds,
        style="vesta",
        supersample=supersample,
        center=center,
        half_extent=half_extent,
        show_polyhedra=show_polyhedra,
        polyhedra_centers=polyhedra_centers,
        polyhedra_alpha=polyhedra_alpha,
        atom_radius_scale=atom_radius_scale,
        bond_radius_scale=eff_bond_scale,
        atom_colors=atom_colors,
        bond_mode=bond_mode,
        highlight_surface_layer=highlight_surface_layer,
        show_surface_plane=False,
        highlight_emitter_color=highlight_emitter_color,
    )
    c_arr, half_y, px_per_ang = viz.compute_camera_frame(
        cl,
        elev_deg=elev_deg,
        azim_deg=azim_deg,
        width=width,
        height=height,
        style="vesta",
        atom_radius_scale=atom_radius_scale,
        show_emitter=show_emitter,
        center=center,
        half_extent=half_extent,
    )

    ax.imshow(rgb, interpolation="bilinear")
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(_SPINE)
        sp.set_linewidth(0.85)
    ax.set_facecolor("#FFFFFF")
    if title:
        ax.set_title(title, fontsize=title_fontsize, fontweight="bold", color=_TEXT_DARK, pad=5)

    # Precompute surface/bulk info & camera projection for crisp vector overlays
    pos_o, syms_o, z_o, em_idx_o, _ = viz._extract_cluster_arrays(cl)
    R_cam = viz._camera_basis(elev_deg, azim_deg)
    half_x = half_y * (float(width) / float(max(height, 1)))
    z_surf_p, surf_m, bulk_m, surf_c_xy, surf_r = viz._detect_surface_and_bulk(pos_o, syms_o, z_o)

    def _proj_px(pt3: np.ndarray) -> tuple[float, float]:
        pc = (np.asarray(pt3, dtype=np.float64) - c_arr) @ R_cam
        return (float(pc[0]) + half_x) * px_per_ang - 0.5, (half_y - float(pc[1])) * px_per_ang - 0.5

    # Vector dashed circular surface-plane ring ("round on the surface")
    if show_surface_plane and int(np.sum(surf_m)) >= 3:
        th_r = np.linspace(0.0, 2.0 * math.pi, 97, dtype=np.float64)
        rw = np.column_stack(
            [
                surf_c_xy[0] + surf_r * np.cos(th_r),
                surf_c_xy[1] + surf_r * np.sin(th_r),
                np.full_like(th_r, z_surf_p),
            ]
        )
        rc = (rw - c_arr[None, :]) @ R_cam
        rpx = (rc[:, 0] + half_x) * px_per_ang - 0.5
        rpy = (half_y - rc[:, 1]) * px_per_ang - 0.5
        ax.fill(rpx, rpy, facecolor="#38BDF8", edgecolor="none", alpha=0.07, zorder=3)
        ax.plot(rpx, rpy, color="#0284C7", ls="--", lw=1.35, alpha=0.84, zorder=4)
        # Place concise "Surface" label near rightmost rim point, clamped inside axes
        ir = int(np.argmax(rpx))
        sx = min(0.955 * width, max(0.08 * width, float(rpx[ir])))
        sy = min(0.84 * height, max(0.18 * height, float(rpy[ir]) - 0.025 * height))
        ax.text(
            sx,
            sy,
            "Surface",
            fontsize=6.4,
            fontweight="bold",
            color="#0369A1",
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#7DD3FC", lw=0.6, alpha=0.90),
            zorder=9,
        )

    # Emitter callout arrow + pill pointing directly at the highlighted emitter
    if show_emitter and show_emitter_callout and pos_o.shape[0] > 0:
        xe, ye = _proj_px(pos_o[em_idx_o])
        em_sym_c = syms_o[em_idx_o]
        if emitter_callout_text:
            em_txt = emitter_callout_text
        else:
            core_lvl = ""
            if hasattr(cl, "emitter") and getattr(cl.emitter, "core_level", None):
                core_lvl = f" {cl.emitter.core_level}"
            em_txt = f"Emitter ({em_sym_c}{core_lvl})"
        if xe < 0.62 * width:
            tx, ty, ha_t = 0.955 * width, 0.135 * height, "right"
        else:
            tx, ty, ha_t = 0.24 * width, 0.22 * height, "left"
        ax.annotate(
            em_txt,
            xy=(xe, ye),
            xytext=(tx, ty),
            ha=ha_t,
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color="#9F1239",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFF1F2", ec="#E11D48", lw=0.95, alpha=0.95),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#BE123C",
                lw=1.55,
                mutation_scale=9.0,
                shrinkA=2,
                shrinkB=7,
            ),
            zorder=13,
        )

    # Crisp RGB crystallographic axis triad (bottom-left, axis-fraction coords)
    if show_triad:
        x0 = 0.095 * width
        y0 = 0.875 * height
        L = 0.088 * min(width, height)
        cols = ("#DC2626", "#16A34A", "#2563EB")
        for axis_idx, (col, lbl) in enumerate(zip(cols, axis_labels)):
            vec = np.zeros(3, dtype=np.float64)
            vec[axis_idx] = 1.0
            proj = vec @ R_cam
            dx = float(proj[0]) * L
            dy = -float(proj[1]) * L  # image y points downward
            ax.annotate(
                "",
                xy=(x0 + dx, y0 + dy),
                xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle="-|>", color=col, lw=1.45, mutation_scale=7.5, shrinkA=0, shrinkB=0
                ),
                zorder=10,
            )
            norm_2d = max(math.hypot(dx, dy), 1e-6)
            lx = x0 + dx + (dx / norm_2d) * (0.019 * min(width, height))
            ly = y0 + dy + (dy / norm_2d) * (0.019 * min(width, height))
            ax.text(
                lx,
                ly,
                lbl,
                fontsize=6.8,
                fontweight="bold",
                color=col,
                ha="center",
                va="center",
                zorder=11,
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.72),
            )
        ax.plot([x0], [y0], "o", color="#0F172A", ms=2.6, zorder=11)

    # Exact scale bar (bottom-right)
    if show_scalebar:
        scale_A = 2.0 if half_y <= 9.0 else 5.0
        bar_px = scale_A * px_per_ang
        xr = 0.94 * width
        xl = xr - bar_px
        yb = 0.915 * height
        tick_h = 0.014 * height
        ax.plot([xl, xr], [yb, yb], color=_TEXT_DARK, lw=1.9, solid_capstyle="butt", zorder=10)
        ax.plot([xl, xl], [yb - tick_h, yb + tick_h], color=_TEXT_DARK, lw=1.3, zorder=10)
        ax.plot([xr, xr], [yb - tick_h, yb + tick_h], color=_TEXT_DARK, lw=1.3, zorder=10)
        ax.text(
            0.5 * (xl + xr),
            yb - 0.032 * height,
            f"{scale_A:.0f} Å",
            fontsize=6.9,
            fontweight="bold",
            color=_TEXT_DARK,
            ha="center",
            va="bottom",
            zorder=11,
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.78),
        )

    # Compact element swatch legend (top-left)
    if show_legend:
        if syms_o:
            em_sym = syms_o[em_idx_o]
            handles = []
            seen_sp: set[str] = set()
            for sym in sorted(set(syms_o), key=lambda s: (-syms_o.count(s), s)):
                if sym in seen_sp:
                    continue
                seen_sp.add(sym)
                idx_s = syms_o.index(sym)
                col = viz._site_color01(sym, int(z_o[idx_s]))
                is_em_sp = show_emitter and (sym == em_sym)
                sp_mask = np.array([s == sym for s in syms_o], dtype=bool)
                has_sp_surf = (
                    highlight_surface_layer and np.any(sp_mask & surf_m) and np.any(sp_mask & bulk_m)
                )
                if has_sp_surf:
                    handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker="o",
                            color="none",
                            markerfacecolor=tuple(col),
                            markeredgecolor="#334155",
                            markeredgewidth=0.75,
                            markersize=6.4,
                            label=f"Surf. {sym}",
                        )
                    )
                    bcol = _blend(col, np.array([0.82, 0.85, 0.89]), 0.42)
                    handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker="o",
                            color="none",
                            markerfacecolor=tuple(bcol),
                            markeredgecolor="#94A3B8",
                            markeredgewidth=0.65,
                            markersize=6.0,
                            label=f"Bulk {sym}",
                        )
                    )
                    continue
                lbl = emitter_label if (is_em_sp and emitter_label) else sym
                if is_em_sp and highlight_emitter_color:
                    # Show non-emitter species swatch if multiple atoms share em_sym
                    if int(np.sum(sp_mask)) > 1:
                        handles.append(
                            Line2D(
                                [0],
                                [0],
                                marker="o",
                                color="none",
                                markerfacecolor=tuple(col),
                                markeredgecolor="#334155",
                                markeredgewidth=0.75,
                                markersize=6.4,
                                label=sym,
                            )
                        )
                    handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker="o",
                            color="none",
                            markerfacecolor="#E11D48",
                            markeredgecolor="#881337",
                            markeredgewidth=1.2,
                            markersize=6.6,
                            label=(emitter_label if emitter_label else f"Emitter ({em_sym})"),
                        )
                    )
                else:
                    handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker="o",
                            color="none",
                            markerfacecolor=tuple(col),
                            markeredgecolor=_EMITTER_HALO if is_em_sp else "#334155",
                            markeredgewidth=1.4 if is_em_sp else 0.75,
                            markersize=6.4,
                            label=(f"{sym}*" if is_em_sp and not emitter_label else lbl),
                        )
                    )
            ax.legend(
                handles=handles,
                loc="upper left",
                ncol=min(3, len(handles)),
                fontsize=6.2,
                frameon=True,
                facecolor="white",
                edgecolor="#CBD5E1",
                framealpha=0.92,
                handletextpad=0.35,
                columnspacing=0.65,
                borderpad=0.30,
            )

    return {"center": c_arr, "half_extent": half_y, "px_per_ang": px_per_ang}


__all__ = ["draw_vesta_ball_2d", "render_cluster_figure", "render_vesta_panel"]
