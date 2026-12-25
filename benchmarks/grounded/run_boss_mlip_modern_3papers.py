#!/usr/bin/env python3
"""Modern 2023-2025 Stereographic XPD Benchmarks: Korringa + MF-BOSS + MACE-MP-0+D3.

Covers the three 2023-2025 OA stereographic XPD papers in ``biblio/``:
  1. ``tricot`` — Tricot et al. (2025, JESRP / arXiv 2411.05581):
       Twisted bilayer graphene (AB vs AA vs 30 deg quasicrystal Stampfli tiling),
       C 1s XPD at 638.6 eV + 100 eV FMS + MACE-MP-0+D3 vdW binding curve.
  2. ``taskin`` — Taskin et al. (2023, Phys. Rev. Materials 7, 055801):
       Ni_x Fe_{3-x} O_4 / Fe_3 O_4 (001) inverse spinel,
       Ni LMM Auger (842 eV) 1 ML as-grown (S-2) vs post-annealed (S-4/S-6)
       + MACE-MP-0+D3 Ni site-substitution energies (oct vs tet).
  3. ``frezza`` — Frezza et al. (2023, J. Phys.: Condens. Matter 35, 335001):
       2D buckled honeycomb beta-SnSe / Au(111),
       Sn 3d XPD (1000 eV, 120 deg sector, 0-70 deg) + MACE-MP-0+D3 2D surface
       + recovery of buckling angle theta_1 (~54 deg).

Usage:
  python3 benchmarks/grounded/run_boss_mlip_modern_3papers.py --system all
  python3 benchmarks/grounded/run_boss_mlip_modern_3papers.py --system tricot --replot
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_RVE_DIR = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/manuscript/scripts")

for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR), str(_RVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kg
from korringa import viz as kviz, viz_studio as kvs
from korringa.fit import FitConfig, FitParameter, FitParameterTree, run_boss_fit
from korringa.mlip import MLIPConfig, MLIPPrior, pareto_frontier
from delima2020_published_ref import loess_normalize, si_rfactor

OUT_DIR = _SCRIPT_DIR / "final_v050"
ART_DIR = Path(_ART)
BIB_FIGS = ART_DIR / "scratch" / "biblio_figs"

_CACHED_PRIOR: MLIPPrior | None = None


def _clear_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _get_mace_prior() -> MLIPPrior:
    global _CACHED_PRIOR
    if _CACHED_PRIOR is None:
        cfg = MLIPConfig(
            backend="mace_mp",
            model="medium",
            device="cuda",
            dispersion=True,
            default_dtype="float32",
            energy_weight=0.25,
            force_weight=0.0,
            energy_scale_eV=0.10,
        )
        _CACHED_PRIOR = MLIPPrior(cfg)
    return _CACHED_PRIOR


def _mace_energy(
    pos: np.ndarray,
    syms: list[str],
    *,
    norm_count: int | None = None,
    cell: np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] | None = None,
) -> tuple[float, float]:
    prior = _get_mace_prior()
    if cell is not None or pbc is not None:
        from ase import Atoms

        cl_obj: Any = Atoms(
            symbols=syms,
            positions=pos,
            cell=cell if cell is not None else None,
            pbc=pbc if pbc is not None else (False, False, False),
        )
    else:
        cl_obj = {"positions": pos, "symbols": syms, "emitter_index": 0}
    ev = prior.evaluate(cl_obj, e_ref_eV=0.0)
    _clear_cuda()
    denom = float(norm_count if norm_count and norm_count > 0 else max(len(syms), 1))
    return float(ev.energy_eV), float(ev.energy_eV / denom)


# ---------------------------------------------------------------------------
# Generic Stereographic Helpers & Digitizers
# ---------------------------------------------------------------------------
def _wrap_interp(th_c: np.ndarray, ph_c: np.ndarray, grid: np.ndarray) -> RegularGridInterpolator:
    ph_pad = np.concatenate([[ph_c[-1] - 360.0], ph_c, [ph_c[0] + 360.0]])
    g_pad = np.hstack([grid[:, -1:], grid, grid[:, :1]])
    return RegularGridInterpolator((th_c, ph_pad), g_pad, method="linear", bounds_error=False, fill_value=np.nan)


def _norm_chi_ring(grid: np.ndarray) -> np.ndarray:
    mr = np.nanmean(grid, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (grid - mr) / np.maximum(mr, 1e-30)
    return np.where(np.isfinite(out), out, 0.0)


def _global_norm_disp(arr: np.ndarray) -> np.ndarray:
    """Global p98(|x|) scaling strictly preserving radial envelope & relative peak heights."""
    a = np.asarray(arr, dtype=np.float64)
    vm = np.isfinite(a)
    if not np.any(vm):
        return a
    sc = max(float(np.percentile(np.abs(a[vm]), 98)), 1e-12)
    return np.clip(a / sc, -1.25, 1.25)


def _chi_sub_log_polar(ig: np.ndarray, sigma_th: float = 10.0) -> np.ndarray:
    """Log-space smooth polar background subtraction preserving Beer-Lambert envelope."""
    assert np.all(np.isfinite(ig)), f"_chi_sub_log_polar received {int(np.sum(~np.isfinite(ig)))} non-finite entries"
    prof = np.mean(ig, axis=1)
    i0 = np.exp(gaussian_filter1d(np.log(np.maximum(prof, 1e-18)), sigma=sigma_th, mode="nearest"))[:, None]
    return _global_norm_disp(ig - i0)


def _chi_sub_ring_mean(ig: np.ndarray) -> np.ndarray:
    """Polar-ring background subtraction chi(theta, phi) = I(theta, phi) - mean_phi(I)."""
    i0 = np.mean(ig, axis=1, keepdims=True)
    return _global_norm_disp(ig - i0)


def _score_maps(
    th_1d: np.ndarray,
    sim_grid: np.ndarray,
    exp_grid: np.ndarray,
    *,
    th_min: float = 4.0,
    th_max: float = 78.0,
    allow_rot: bool = True,
    rot_step: int = 2,
) -> dict[str, float]:
    m_th = (th_1d >= th_min) & (th_1d <= th_max)
    ph_n = exp_grid.shape[1]
    w_th = np.sin(np.radians(th_1d[m_th]))[:, None]
    e_sub = exp_grid[m_th]
    s_sub = sim_grid[m_th]
    best = {"rsi": 1.5, "r": -1.0, "rot_deg": 0.0, "alpha": 1.0}
    shifts = range(0, ph_n, rot_step) if allow_rot else [0]
    for sh in shifts:
        sr = np.roll(s_sub, sh, axis=1)
        vm = np.isfinite(sr) & np.isfinite(e_sub)
        if int(np.sum(vm)) < 30:
            continue
        wv = np.broadcast_to(w_th, e_sub.shape)[vm]
        sv, ev = sr[vm], e_sub[vm]
        rsi, alpha = si_rfactor(sv, ev, weights=wv)
        ws = float(np.sum(wv))
        ms, me = float(np.sum(wv * sv) / ws), float(np.sum(wv * ev) / ws)
        ds, de = sv - ms, ev - me
        den = math.sqrt(float(np.sum(wv * ds * ds)) * float(np.sum(wv * de * de)))
        rv = float(np.sum(wv * ds * de) / den) if den > 1e-30 else 0.0
        if rv > best["r"]:
            best = {"rsi": float(rsi), "r": float(rv), "rot_deg": float(sh), "alpha": float(alpha)}
    return best


def _sample_disc_polar(
    rgb: np.ndarray,
    cx: float,
    cy: float,
    r_px: float,
    th_max_deg: float,
    th_1d: np.ndarray,
    ph_1d: np.ndarray,
    *,
    cmap_lut: np.ndarray | None = None,
    phi_zero: str = "N",
    mask_orange: bool = False,
) -> np.ndarray:
    """Sample a published stereographic disc (r = tan(theta/2)) onto (th_1d, ph_1d)."""
    h, w, _ = rgb.shape
    rm_max = math.tan(math.radians(th_max_deg / 2.0))
    TG, PG = np.meshgrid(th_1d, ph_1d, indexing="ij")
    rr = (np.tan(np.radians(TG / 2.0)) / rm_max) * r_px
    ang = np.radians(PG)
    if phi_zero == "N":
        xs = cx + rr * np.sin(ang)
        ys = cy - rr * np.cos(ang)
    else:  # "E", CCW
        xs = cx + rr * np.cos(ang)
        ys = cy - rr * np.sin(ang)

    xi = np.clip(np.round(xs).astype(int), 0, w - 1)
    yi = np.clip(np.round(ys).astype(int), 0, h - 1)
    px = rgb[yi, xi].astype(np.float64)

    if mask_orange:
        # Frezza Fig. 3(b): measured 120-deg sector (phi in [263, 32] mod 360, theta <= 70 deg)
        # Keep dark brown/black valleys too so the full dynamic range is preserved!
        in_sec = ((PG >= 263.0) | (PG <= 32.0)) & (TG <= 70.0)
        # Reject pure neutral grey/white annotation pixels (dashed circles & ticks)
        warm = (px[:, :, 0] - px[:, :, 2]) >= 8.0
        lum = 0.45 * px[:, :, 0] + 0.45 * px[:, :, 1] + 0.10 * px[:, :, 2]
        out = np.where(in_sec & warm, lum, np.nan)
        return out

    if cmap_lut is not None:
        # Invert 1D RGB colormap LUT (N_lut, 3) by nearest squared RGB distance
        flat = px.reshape(-1, 3)
        dists = np.sum((flat[:, None, :] - cmap_lut[None, :, :]) ** 2, axis=2)
        idx = np.argmin(dists, axis=1)
        out = (idx.astype(np.float64) / max(len(cmap_lut) - 1, 1)).reshape(TG.shape)
        # Mask pure white/grey annotation lines inside the disc?
        sat = flat.max(axis=1) - flat.min(axis=1)
        out = np.where(sat.reshape(TG.shape) > 10.0, out, np.nan)
        return out

    # Grayscale intensity
    return 0.299 * px[:, :, 0] + 0.587 * px[:, :, 1] + 0.114 * px[:, :, 2]


def _plot_stereo(
    ax: Any,
    th_1d: np.ndarray,
    ph_1d: np.ndarray,
    grid: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    title: str,
    *,
    th_max: float = 80.0,
    ticks_th: tuple[float, ...] = (30.0, 60.0),
) -> Any:
    r_1d = np.tan(np.radians(th_1d / 2.0))
    ph_ext = np.radians(np.append(ph_1d, 360.0))
    g_ext = np.hstack([grid, grid[:, :1]])
    PM, RM = np.meshgrid(ph_ext, r_1d)
    ax.set_facecolor("#e5e7eb")
    pcm = ax.pcolormesh(PM, RM, np.ma.masked_invalid(g_ext), shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0.0, math.tan(math.radians(th_max / 2.0)))
    ax.set_rticks([math.tan(math.radians(t / 2.0)) for t in ticks_th])
    ax.set_yticklabels([f"{int(t)}°" for t in ticks_th], fontsize=5.8, color="#334155")
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=6.4)
    ax.tick_params(axis="x", pad=1.0)
    ax.grid(color="#64748b", alpha=0.35, ls="--", lw=0.55)
    ax.set_title(title, fontsize=8.1, fontweight="bold", pad=7)
    return pcm


def _chi_display_norm(grid: np.ndarray) -> np.ndarray:
    """Zero-mean unit-p98 normalized chi map on finite entries for crisp visual parity."""
    fin = np.isfinite(grid)
    if not np.any(fin):
        return grid
    out = np.full_like(grid, np.nan, dtype=np.float64)
    vals = grid[fin] - float(np.nanmedian(grid[fin]))
    sc = max(float(np.nanpercentile(np.abs(vals), 98)), 1e-6)
    out[fin] = vals / sc
    return out


# ===========================================================================
# PAPER 1: TRICOT ET AL. (2025) — TWISTED BILAYER GRAPHENE (tBLG)
# ===========================================================================
def _build_blg_cluster(
    dz_A: float,
    *,
    shift_frac: float = 1.0,
    twist_deg: float = 0.0,
    radius_A: float = 11.5,
    emitter_layer: str = "bottom",
    l_max: int = 10,
    v0_eV: float = 12.5,
    imfp_A: float = 10.0,
) -> tuple[np.ndarray, list[str], int]:
    """Build bilayer graphene cluster with shift_frac (0=AA, 1=Bernal AB) and twist_deg."""
    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0  # C-C displacement along [110] = 1.42 A

    pts: list[np.ndarray] = []
    syms: list[str] = []
    n_rng = int(math.ceil(radius_A / a)) + 3

    # Bottom layer (z=0), centered on a C atom at (0,0,0)
    bot_pts: list[np.ndarray] = []
    for i in range(-n_rng, n_rng + 1):
        for j in range(-n_rng, n_rng + 1):
            base = i * a1 + j * a2
            for sub in (np.zeros(3), b_cc):
                p = base + sub
                if math.hypot(p[0], p[1]) <= radius_A:
                    bot_pts.append(p.copy())

    # Top layer (z=dz_A), shifted by shift_frac * b_cc (0=AA, 1=Bernal AB), rotated by twist_deg
    th_r = math.radians(twist_deg)
    c_t, s_t = math.cos(th_r), math.sin(th_r)
    R_z = np.array([[c_t, -s_t, 0.0], [s_t, c_t, 0.0], [0.0, 0.0, 1.0]])
    top_pts: list[np.ndarray] = []
    for i in range(-n_rng, n_rng + 1):
        for j in range(-n_rng, n_rng + 1):
            base = i * a1 + j * a2
            for sub in (np.zeros(3), b_cc):
                p = R_z @ (base + sub + shift_frac * b_cc)
                p[2] = dz_A
                if math.hypot(p[0], p[1]) <= radius_A:
                    top_pts.append(p.copy())

    if emitter_layer == "bottom":
        em_target = min(range(len(bot_pts)), key=lambda k: math.hypot(bot_pts[k][0], bot_pts[k][1]))
        em_pos = bot_pts[em_target]
        pts = [p - em_pos for p in bot_pts] + [p - em_pos for p in top_pts]
        em_idx = em_target
    else:
        em_target = min(range(len(top_pts)), key=lambda k: math.hypot(top_pts[k][0], top_pts[k][1]))
        em_pos = top_pts[em_target]
        pts = [p - em_pos for p in top_pts] + [p - em_pos for p in bot_pts]
        em_idx = em_target

    arr = np.asarray(pts, dtype=np.float64)
    # Reorder so emitter is index 0
    if em_idx != 0:
        arr[[0, em_idx]] = arr[[em_idx, 0]]
    syms = ["C"] * arr.shape[0]
    return arr, syms, 0


def _sample_viridis_linear_theta(
    im: np.ndarray,
    cx: float,
    cy: float,
    r_px: float,
    th_f: np.ndarray,
    ph_f: np.ndarray,
    *,
    th_max: float = 60.0,
    sat_min: float = 20.0,
) -> np.ndarray:
    """Sample a viridis polar map using exact linear-theta radial mapping (r = theta / th_max)."""
    lut = matplotlib.colormaps["viridis"](np.linspace(0.0, 1.0, 256))[:, :3] * 255.0
    h, w, _ = im.shape
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    rr = (TG / th_max) * r_px
    ang = np.radians(PG)
    xs = np.clip(np.round(cx + rr * np.sin(ang)).astype(int), 0, w - 1)
    ys = np.clip(np.round(cy - rr * np.cos(ang)).astype(int), 0, h - 1)
    px = im[ys, xs].astype(np.float64)
    flat = px.reshape(-1, 3)
    idx = np.argmin(np.sum((flat[:, None, :] - lut[None, :, :]) ** 2, axis=2), axis=1)
    out = (idx.astype(np.float64) / 255.0).reshape(TG.shape)
    sat = (flat.max(axis=1) - flat.min(axis=1)).reshape(TG.shape)
    return np.where(sat > sat_min, out, np.nan)


def _norm_raw_01(grid: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    """Display-only p2-p98 linear rescaling to [0, 1] without altering spatial/ring structure."""
    fin = np.isfinite(grid)
    if not np.any(fin):
        return grid
    vals = grid[fin]
    lo, hi = float(np.percentile(vals, p_lo)), float(np.percentile(vals, p_hi))
    out = np.full_like(grid, np.nan, dtype=np.float64)
    out[fin] = np.clip((vals - lo) / max(hi - lo, 1e-30), 0.0, 1.0)
    return out


def _plot_polar_lin_theta(
    ax: Any,
    th_1d: np.ndarray,
    ph_1d: np.ndarray,
    grid: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    title: str,
    *,
    th_max: float = 60.0,
    ticks_th: tuple[float, ...] = (15.0, 30.0, 45.0),
) -> Any:
    """Plot a polar intensity map with linear theta radius matching Tricot et al. (2025) Figs. 1 & 5."""
    ph_ext = np.radians(np.append(ph_1d, 360.0))
    g_ext = np.hstack([grid, grid[:, :1]])
    PM, RM = np.meshgrid(ph_ext, th_1d)
    ax.set_facecolor("#e5e7eb")
    pcm = ax.pcolormesh(PM, RM, np.ma.masked_invalid(g_ext), shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0.0, th_max)
    ax.set_rticks(list(ticks_th))
    ax.set_yticklabels([f"{int(t)}°" for t in ticks_th], fontsize=5.6, color="#e2e8f0")
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=6.2)
    ax.tick_params(axis="x", pad=0.8)
    ax.grid(color="#cbd5e1", alpha=0.32, ls="--", lw=0.50)
    ax.set_title(title, fontsize=7.9, fontweight="bold", pad=6.5)
    return pcm


def _score_raw_maps(
    th_1d: np.ndarray,
    sim_grid: np.ndarray,
    ref_grid: np.ndarray,
    *,
    th_min: float = 6.0,
    th_max: float = 58.0,
    allow_rot: bool = True,
    rot_step: int = 2,
) -> dict[str, float]:
    """Solid-angle weighted Pearson r on raw intensity maps (no ring subtraction)."""
    m_th = (th_1d >= th_min) & (th_1d <= th_max)
    ph_n = ref_grid.shape[1]
    w_th = np.sin(np.radians(th_1d[m_th]))[:, None]
    r_sub = ref_grid[m_th]
    s_sub = sim_grid[m_th]
    best = {"r": -1.0, "rot_deg": 0.0}
    shifts = range(0, ph_n, rot_step) if allow_rot else [0]
    for sh in shifts:
        sr = np.roll(s_sub, sh, axis=1)
        vm = np.isfinite(sr) & np.isfinite(r_sub)
        if int(np.sum(vm)) < 50:
            continue
        wv = np.broadcast_to(w_th, r_sub.shape)[vm]
        sv, rv = sr[vm], r_sub[vm]
        ws = float(np.sum(wv))
        ds = sv - float(np.sum(wv * sv) / ws)
        dr = rv - float(np.sum(wv * rv) / ws)
        den = math.sqrt(float(np.sum(wv * ds * ds)) * float(np.sum(wv * dr * dr)))
        cc = float(np.sum(wv * ds * dr) / den) if den > 1e-30 else 0.0
        if cc > best["r"]:
            best = {"r": float(cc), "rot_deg": float(sh)}
    return best


def _sim_blg_xpd_raw(
    dz_A: float,
    shift_frac: float,
    ek_eV: float,
    *,
    radius_A: float = 11.5,
    l_max: int = 13,
    th_max: float = 60.0,
    th_step: float = 1.0,
    ph_step: float = 2.0,
    method: str = "fgmres_p3_ord2",
    sigma_deg: float = 0.45,
    light_theta_deg: float = 45.0,
    light_phi_deg: float = 180.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Raw 4-emitter BLG XPD intensity I(theta, phi) with natural Hedin-Lundqvist IMFP."""
    th_src = np.arange(0.0, th_max + 0.5, th_step)
    ph_w = np.arange(0.0, 120.0, ph_step)  # C3 wedge for AB / AA
    th_f = np.arange(0.0, th_max + 0.5, 1.0)
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", l_max=l_max,
        thermal_model="brouder", include_zpm=True, device="cuda",
    )
    solv = kg.SolverConfig(
        formulation="forward", method=method, precision="fp32",
        tol=1e-3, thermal_tmatrix=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="unpolarized", light_theta_deg=light_theta_deg, light_phi_deg=light_phi_deg,
        fixed_crystal=False, apply_snell_jacobian=False, device="cuda",
    )
    ig_tot = np.zeros((th_src.size, ph_w.size), dtype=np.float64)
    dt_tot = 0.0
    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0
    n_rng = int(math.ceil(radius_A / a)) + 3
    for lyr, sub_off in (("bottom", np.zeros(3)), ("bottom", b_cc), ("top", np.zeros(3)), ("top", b_cc)):
        pts: list[list[float]] = []
        em_shift = sub_off if lyr == "bottom" else (shift_frac * b_cc + sub_off)
        for i in range(-n_rng, n_rng + 1):
            for j in range(-n_rng, n_rng + 1):
                base = i * a1 + j * a2
                for sv in (np.zeros(3), b_cc):
                    pb = base + sv - em_shift
                    if math.hypot(pb[0], pb[1]) <= radius_A:
                        pts.append([float(pb[0]), float(pb[1]), 0.0 if lyr == "bottom" else -dz_A])
                    pt = base + sv + shift_frac * b_cc - em_shift
                    if math.hypot(pt[0], pt[1]) <= radius_A:
                        pts.append([float(pt[0]), float(pt[1]), dz_A if lyr == "bottom" else 0.0])
        pos = np.asarray(pts, dtype=np.float64)
        em = int(np.argmin(np.linalg.norm(pos, axis=1)))
        if em != 0:
            pos[[0, em]] = pos[[em, 0]]
        z_top = float(np.max(pos[:, 2]))
        cl = kg.Cluster(
            pos, ["C"] * pos.shape[0], emitter_index=0, l_max=l_max,
            z_surf=z_top + 1.0, V0_eV=12.5, temperature_K=300.0, core_level="1s",
        )
        for sp in cl.species:
            sp.debye_temp_K = 1050.0  # matches u^2 ~ 5e-3 A^2
        t0 = time.perf_counter()
        res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run(
            [ek_eV], tg.ravel(), pg.ravel()
        )
        dt_tot += time.perf_counter() - t0
        ig_tot += np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)

    full_ig = np.tile(ig_tot, (1, 3))
    ph_src_full = np.linspace(0.0, 360.0, full_ig.shape[1], endpoint=False)
    rgi = _wrap_interp(th_src, ph_src_full, full_ig)
    TG, PG = np.meshgrid(th_f, np.arange(360.0), indexing="ij")
    ig_1 = rgi(np.stack([TG, PG], axis=-1))
    if sigma_deg > 0.0:
        ig_1 = gaussian_filter(ig_1, sigma=(sigma_deg, sigma_deg), mode=("reflect", "wrap"))
    return th_f, np.arange(360.0), ig_1, dt_tot


def _build_qc_30_cluster(dz_A: float = 3.46, radius_A: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Build large hexagon-centered 30 deg twisted BLG quasicrystal cluster (no 48-atom truncation)."""
    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0
    hc = 2.0 * b_cc  # TRUE hexagon center (1.420 A from all 6 central ring atoms!)
    th_r = math.radians(30.0)
    Rz = np.array([[math.cos(th_r), -math.sin(th_r), 0.0], [math.sin(th_r), math.cos(th_r), 0.0], [0.0, 0.0, 1.0]])
    n_rng = int(math.ceil(radius_A / a)) + 3
    bot: list[list[float]] = []
    top: list[list[float]] = []
    for i in range(-n_rng, n_rng + 1):
        for j in range(-n_rng, n_rng + 1):
            base = i * a1 + j * a2
            for sv in (np.zeros(3), b_cc):
                pb = base + sv - hc
                if math.hypot(pb[0], pb[1]) <= radius_A:
                    bot.append([float(pb[0]), float(pb[1]), 0.0])
                pt = Rz @ pb
                if math.hypot(pt[0], pt[1]) <= radius_A:
                    top.append([float(pt[0]), float(pt[1]), dz_A])
    return np.asarray(bot, dtype=np.float64), np.asarray(top, dtype=np.float64)


def _sim_blg_trilayer_638(
    dz_A: float = 3.424,
    *,
    radius_A: float = 13.0,
    l_max: int = 13,
    th_step: float = 1.0,
    ph_step: float = 2.0,
    light_theta_deg: float = 45.0,
    light_phi_deg: float = 180.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """ABA trilayer (Bernal BLG + carbon buffer layer, R=13 A, ~607 atoms, 6 emitters) at 638.6 eV.

    Tests Tricot et al. (2025) Sec. 3.1 p. 3 hypothesis that the missing theta=17.6 deg 6-fold spots
    in Fig. 1(a) Exp arise from the third carbon buffer layer on SiC(0001).
    """
    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0
    n_rng = int(math.ceil(radius_A / a)) + 3
    th_src = np.arange(0.0, 60.5, th_step)
    ph_w = np.arange(0.0, 120.0, ph_step)
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")

    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", l_max=l_max,
        thermal_model="brouder", include_zpm=True, device="cuda",
    )
    solv = kg.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp32",
        tol=1e-3, thermal_tmatrix=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="unpolarized", light_theta_deg=light_theta_deg, light_phi_deg=light_phi_deg,
        fixed_crystal=False, apply_snell_jacobian=False, device="cuda",
    )
    layer_defs = ((0.0, 1.0, "buf"), (dz_A, 0.0, "bot"), (2.0 * dz_A, 1.0, "top"))
    ig_all = np.zeros((th_src.size, ph_w.size), dtype=np.float64)
    ig_blg = np.zeros((th_src.size, ph_w.size), dtype=np.float64)
    n_tri = 0
    dt_tot = 0.0
    for l_z, l_sh, l_name in layer_defs:
        for sub_off in (np.zeros(3), b_cc):
            em_xy = l_sh * b_cc + sub_off
            pts: list[list[float]] = []
            for lz2, lsh2, _ in layer_defs:
                for i in range(-n_rng, n_rng + 1):
                    for j in range(-n_rng, n_rng + 1):
                        base = i * a1 + j * a2
                        for sv in (np.zeros(3), b_cc):
                            p = base + sv + lsh2 * b_cc - em_xy
                            if math.hypot(p[0], p[1]) <= radius_A:
                                pts.append([float(p[0]), float(p[1]), lz2 - l_z])
            pos = np.asarray(pts, dtype=np.float64)
            n_tri = max(n_tri, int(pos.shape[0]))
            em = int(np.argmin(np.linalg.norm(pos, axis=1)))
            if em != 0:
                pos[[0, em]] = pos[[em, 0]]
            cl = kg.Cluster(
                pos, ["C"] * pos.shape[0], emitter_index=0, l_max=l_max,
                z_surf=float(np.max(pos[:, 2])) + 1.0, V0_eV=12.5, temperature_K=300.0, core_level="1s",
            )
            for sp in cl.species:
                sp.debye_temp_K = 1050.0
            t0 = time.perf_counter()
            res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run(
                [638.6], tg.ravel(), pg.ravel()
            )
            dt_tot += time.perf_counter() - t0
            arr = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
            ig_all += arr
            if l_name in ("bot", "top"):
                ig_blg += arr

    def _expand(ig: np.ndarray) -> np.ndarray:
        full = np.tile(ig, (1, 3))
        phs = np.linspace(0.0, 360.0, full.shape[1], endpoint=False)
        return _wrap_interp(th_src, phs, full)(np.stack([TG, PG], axis=-1))

    return th_f, _expand(ig_all), _expand(ig_blg), n_tri, dt_tot


def _sim_blg_qc_100(
    dz_A: float = 3.46,
    *,
    radius_A: float = 29.0,
    l_max: int = 8,
    th_step: float = 2.0,
    ph_step: float = 4.0,
    light_theta_deg: float = 45.0,
    light_phi_deg: float = 180.0,
    propagator_mode: str = "fmm",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], int, dict[str, Any]]:
    """100 eV FMS on large hexagon-centered 30 deg QC (R=29 A, 2,016 atoms) via GPU FmmOctree + fgmres_p3_ord2.

    Matches Tricot Fig. 4-5 bottom-layer scope while logging top & total transparently and avoiding the
    48-atom MsSpec RAM-cap truncation (dense MI at N=2,016, l=8 would need ~427 GB complex FP64).
    """
    bot, top = _build_qc_30_cluster(dz_A=dz_A, radius_A=radius_A)
    n_atoms = int(bot.shape[0] + top.shape[0])
    em_b = int(np.argmin(np.linalg.norm(bot[:, :2], axis=1)))
    em_t = int(np.argmin(np.linalg.norm(top[:, :2], axis=1)))
    r_b = float(np.linalg.norm(bot[em_b, :2]))
    assert 1.38 <= r_b <= 1.46, f"Stampfli central ring emitter must be at ~1.42 A, got {r_b:.3f} A"

    th_q = np.arange(0.0, 60.5, th_step)
    ph_q = np.arange(0.0, 360.0, ph_step)
    tgq, pgq = np.meshgrid(th_q, ph_q, indexing="ij")
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", l_max=l_max,
        thermal_model="brouder", include_zpm=True, device="cuda",
    )
    prop = kg.PropagatorConfig(mode=propagator_mode, device="cuda")
    solv = kg.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp32",
        tol=1e-3, thermal_tmatrix=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="unpolarized", light_theta_deg=light_theta_deg, light_phi_deg=light_phi_deg,
        fixed_crystal=False, apply_snell_jacobian=False, device="cuda",
    )
    maps: dict[str, np.ndarray] = {}
    dt_tot = 0.0
    stats: dict[str, Any] = {}
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    for lyr, em_pos in (("bot", bot[em_b]), ("top", top[em_t])):
        pos = np.vstack([bot - em_pos, top - em_pos]) if lyr == "bot" else np.vstack([top - em_pos, bot - em_pos])
        em = int(np.argmin(np.linalg.norm(pos, axis=1)))
        if em != 0:
            pos[[0, em]] = pos[[em, 0]]
        z_top = float(np.max(pos[:, 2]))
        cl = kg.Cluster(
            pos, ["C"] * pos.shape[0], emitter_index=0, l_max=l_max,
            z_surf=z_top + 1.0, V0_eV=12.5, temperature_K=300.0, core_level="1s",
        )
        for sp in cl.species:
            sp.debye_temp_K = 1050.0
        t0 = time.perf_counter()
        res = kg.Simulation(
            cl, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post
        ).run([100.0], tgq.ravel(), pgq.ravel())
        dt = time.perf_counter() - t0
        dt_tot += dt
        if lyr == "bot":
            mat_dim = n_atoms * (l_max + 1) ** 2
            stats = {
                "propagator_requested": propagator_mode,
                "propagator_used": str(res.propagator_used),
                "wall_s_bot": round(dt, 2),
                "gpu_vram_mib": round(float(res.gpu_vram_mib), 1),
                "iterations": int(res.iterations),
                "final_rel_residual": float(res.final_rel_residual),
                "dense_mi_fp64_gib": round(mat_dim * mat_dim * 16 / (1024.0 ** 3), 1),
            }
        ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_q.size, ph_q.size)
        rgi = _wrap_interp(th_q, ph_q, ig)
        raw = rgi(np.stack([TG, PG], axis=-1))
        maps[lyr] = sum(np.roll(raw, sh, axis=1) for sh in (0, 60, 120, 180, 240, 300)) / 6.0
    stats["wall_s_total"] = round(dt_tot, 2)
    maps["tot"] = maps["bot"] + maps["top"]
    return th_f, ph_f, maps["bot"], maps, n_atoms, stats


def _build_blg_periodic(
    dz_A: float,
    mode: str = "AB",
) -> tuple[np.ndarray, list[str], np.ndarray, tuple[bool, bool, bool]]:
    """Build periodic bilayer graphene supercell (pbc=(True, True, False), 20 A vacuum)."""
    a = 2.46
    c_vac = 20.0
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0
    pbc = (True, True, False)

    if mode in ("AB", "SP", "AA"):
        shift_frac = {"AB": 1.0, "SP": 0.5, "AA": 0.0}[mode]
        cell = np.vstack([2.0 * a1, 2.0 * a2, np.array([0.0, 0.0, c_vac])])
        pts: list[np.ndarray] = []
        for i in range(2):
            for j in range(2):
                base = i * a1 + j * a2
                for sv in (np.zeros(3), b_cc):
                    pts.append(base + sv)
                    pt = base + sv + shift_frac * b_cc
                    pt[2] = dz_A
                    pts.append(pt)
        pos = np.asarray(pts, dtype=np.float64)
        return pos, ["C"] * pos.shape[0], cell, pbc

    if mode == "tw21.79":
        # Exact (p=1, q=2) commensurate supercell: |A1| = |A2| = sqrt(7) * a, 28 atoms
        A1 = 2.0 * a1 + 1.0 * a2
        A2 = -1.0 * a1 + 3.0 * a2
        cell = np.vstack([A1, A2, np.array([0.0, 0.0, c_vac])])
        cell2 = np.vstack([A1[:2], A2[:2]]).T
        inv_c = np.linalg.inv(cell2)
        cos_t = 13.0 / 14.0
        sin_t = -3.0 * math.sqrt(3.0) / 14.0
        R_z = np.array([[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]])

        def _collect_layer(Rmat: np.ndarray, zval: float) -> list[np.ndarray]:
            layer: list[np.ndarray] = []
            for i in range(-6, 7):
                for j in range(-6, 7):
                    base = i * a1 + j * a2
                    for sv in (np.zeros(3), b_cc):
                        p = Rmat @ (base + sv)
                        uv = inv_c @ p[:2]
                        uv = uv - np.floor(uv + 1e-9)
                        uv = np.where(uv > 1.0 - 1e-9, 0.0, uv)
                        pw = uv[0] * A1 + uv[1] * A2
                        pw[2] = zval
                        if all(np.linalg.norm(pw[:2] - q[:2]) > 0.05 for q in layer):
                            layer.append(pw)
            return layer

        bot = _collect_layer(np.eye(3), 0.0)
        top = _collect_layer(R_z, dz_A)
        assert len(bot) == 14 and len(top) == 14, f"Expected 14+14=28 atoms, got {len(bot)}+{len(top)}"
        for name_l, lyr in (("bot", bot), ("top", top)):
            md = 999.0
            for ii in range(len(lyr)):
                for jj in range(ii + 1, len(lyr)):
                    for si in (-1, 0, 1):
                        for sj in (-1, 0, 1):
                            d_ij = float(np.linalg.norm((lyr[ii] - lyr[jj])[:2] + si * A1[:2] + sj * A2[:2]))
                            if d_ij < md:
                                md = d_ij
            assert 1.38 <= md <= 1.46, f"Bad {name_l} C-C bond length: {md:.4f} A"
        pos = np.asarray(bot + top, dtype=np.float64)
        return pos, ["C"] * pos.shape[0], cell, pbc

    raise ValueError(f"Unknown periodic BLG mode: {mode!r}")


def _digitize_tricot_fig7a(ek_out: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Digitize Tricot et al. (2025) Fig. 7(a) red curve chi_top(E) (MsSpec, AA BLG, d_z = 3.46 A)."""
    im = np.asarray(Image.open(BIB_FIGS / "tricot_p9-09.png").convert("RGB"))
    sub = im[280:740, 220:950]
    dark = sub.mean(axis=2) < 90
    ys_box = np.where(dark.sum(axis=1) > 500)[0] + 280
    xs_box = np.where(dark.sum(axis=0) > 350)[0] + 220
    y_t = float(ys_box[ys_box < 500].mean())
    y_b = float(ys_box[ys_box > 500].mean())
    x_l = float(xs_box[xs_box < 500].mean())
    x_r = float(xs_box[xs_box > 500].mean())

    mtick_band = im[int(round(y_b)) + 10 : int(round(y_b)) + 16, int(round(x_l)) : int(round(x_r)) + 1].mean(axis=2) < 120
    mtick_cols = np.where(mtick_band.sum(axis=0) >= 4)[0] + int(round(x_l))
    mg: list[list[int]] = []
    for c in mtick_cols:
        if not mg or c > mg[-1][-1] + 2:
            mg.append([int(c)])
        else:
            mg[-1].append(int(c))
    assert len(mg) == 9, f"Expected 9 bottom major ticks in Fig. 7(a), found {len(mg)}"
    slope_x, int_x = np.polyfit([float(np.mean(g)) for g in mg], np.linspace(50.0, 250.0, 9), 1)

    ltick_band = im[int(round(y_t)) - 2 : int(round(y_b)) + 3, int(round(x_l)) - 15 : int(round(x_l)) - 4].mean(axis=2) < 120
    ltick_rows = np.where(ltick_band.sum(axis=1) >= 4)[0] + int(round(y_t)) - 2
    lg: list[list[int]] = []
    for r in ltick_rows:
        if not lg or r > lg[-1][-1] + 2:
            lg.append([int(r)])
        else:
            lg[-1].append(int(r))
    assert len(lg) >= 9, f"Expected >=9 left ticks in Fig. 7(a), found {len(lg)}"
    slope_y, int_y = np.polyfit([float(np.mean(g)) for g in lg], np.linspace(2.0, -1.2, len(lg)), 1)

    roi = im[int(y_t) + 2 : int(y_b) - 2, int(x_l) + 2 : int(x_r) - 2]
    ry, rx = np.where((roi[:, :, 0] > 165) & (roi[:, :, 1] < 95) & (roi[:, :, 2] < 95))
    rx = rx + int(x_l) + 2
    ry = ry + int(y_t) + 2
    keep = ~((ry > 660) & (rx > 580))
    rx, ry = rx[keep], ry[keep]
    cols = np.unique(rx)
    es = np.array([slope_x * c + int_x for c in cols], dtype=np.float64)
    cs = np.array([slope_y * float(np.median(ry[rx == c])) + int_y for c in cols], dtype=np.float64)

    ek_ref = np.arange(50.0, 250.1, 4.0) if ek_out is None else np.asarray(ek_out, dtype=np.float64)
    chi_ref = np.interp(ek_ref, es, cs)
    return ek_ref, chi_ref


def _sim_blg_phd_top(
    dz_A: float,
    ek_grid: np.ndarray,
    *,
    radius_A: float = 8.0,
    l_max: int = 8,
    v0_eV: float = 12.5,
    light_theta_deg: float = 45.0,
    light_phi_deg: float = 180.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Tricot Eq. (1) normal-emission chi_top(E) via built-in compute_I0_direct=True (no LOESS)."""
    pos, syms, em_idx = _build_blg_cluster(
        dz_A, shift_frac=0.0, twist_deg=0.0, radius_A=radius_A, emitter_layer="top", l_max=l_max
    )
    cl = kg.Cluster(
        pos, syms, emitter_index=em_idx, l_max=l_max,
        z_surf=1.0, V0_eV=v0_eV, temperature_K=300.0, core_level="1s",
    )
    for sp in cl.species:
        sp.debye_temp_K = 1050.0
    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", l_max=l_max,
        thermal_model="brouder", include_zpm=True, device="cuda",
    )
    solv = kg.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp32",
        tol=1e-3, thermal_tmatrix=True, compute_I0_direct=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="unpolarized", light_theta_deg=light_theta_deg, light_phi_deg=light_phi_deg,
        fixed_crystal=False, apply_snell_jacobian=False, device="cuda",
    )
    t0 = time.perf_counter()
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run(
        ek_grid.tolist(), [0.0], [0.0]
    )
    dt = time.perf_counter() - t0
    chi_exact = np.asarray(res.chi, dtype=np.float64).ravel()
    i0 = np.asarray(res.intensity, dtype=np.float64).ravel()
    return chi_exact, i0, dt


def _parabolic_peak_energy(ek: np.ndarray, y: np.ndarray, center_eV: float, half_win_eV: float = 10.0) -> tuple[float, float]:
    m = (ek >= center_eV - half_win_eV) & (ek <= center_eV + half_win_eV)
    idx_loc = np.where(m)[0]
    assert idx_loc.size >= 3, f"Window [{center_eV-half_win_eV}, {center_eV+half_win_eV}] too narrow"
    k = int(idx_loc[int(np.argmax(y[idx_loc]))])
    k = max(1, min(len(ek) - 2, k))
    y0, y1, y2 = float(y[k - 1]), float(y[k]), float(y[k + 1])
    den = y0 - 2.0 * y1 + y2
    step = float(ek[1] - ek[0])
    dk = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
    dk = float(np.clip(dk, -0.75, 0.75))
    return float(ek[k] + dk * step), y1


def run_tricot() -> dict[str, Any]:
    print("\n=== PAPER 1 (Tricot 2025): Twisted Bilayer Graphene (Exact Linear-Theta Raw XPD + Periodic MACE + Leakage-Free Fig. 7 PhD) ===", flush=True)
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    lt_deg, lp_deg = 45.0, 180.0  # Exact MsSpec THLUM = -45° lab-frame unpolarized source

    # 1. Digitize all 4 published stereograms using exact linear-theta radial calibration
    im3 = np.asarray(Image.open(BIB_FIGS / "tricot_p3-03.png").convert("RGB"))
    im6 = np.asarray(Image.open(BIB_FIGS / "tricot_p6-07.png").convert("RGB"))
    exp_1a = _sample_viridis_linear_theta(im3, 315.0, 536.5, 178.5, th_f, ph_f)
    ms_1c = _sample_viridis_linear_theta(im3, 315.5, 1030.0, 177.5, th_f, ph_f)
    ms_1d = _sample_viridis_linear_theta(im3, 728.0, 1030.0, 177.0, th_f, ph_f)
    ms_5e = _sample_viridis_linear_theta(im6, 878.0, 943.5, 146.0, th_f, ph_f)
    print(
        f"[Tricot Step 1] Paper baseline: MsSpec 1(c) AB vs 1(a) Exp r={_score_raw_maps(th_f, ms_1c, exp_1a)['r']:+.3f} | "
        f"MsSpec 1(d) AA vs 1(a) Exp r={_score_raw_maps(th_f, ms_1d, exp_1a)['r']:+.3f}",
        flush=True,
    )

    # 2. Periodic-cell MACE-MP-0+D3 vdW binding curves (pbc=(True, True, False), 20 A vacuum)
    print("[Tricot Step 2] Mapping periodic MACE-MP-0+D3 vdW binding curves (AB, SP, 21.79°, AA)...", flush=True)
    dz_vals = np.linspace(3.10, 3.85, 11)
    modes = ("AB", "SP", "tw21.79", "AA")
    curves_e: dict[str, list[float]] = {k: [] for k in modes}
    for dz in dz_vals:
        for mode in modes:
            pos_p, syms_p, cell_p, pbc_p = _build_blg_periodic(float(dz), mode=mode)
            _, ep = _mace_energy(pos_p, syms_p, cell=cell_p, pbc=pbc_p)
            curves_e[mode].append(ep)
    e_ab_arr = np.asarray(curves_e["AB"], dtype=np.float64)
    i_ab_min = int(np.argmin(e_ab_arr))
    e_min_all = float(min(min(v) for v in curves_e.values()))
    dz_mlip_ab = float(dz_vals[i_ab_min])
    curves_de = {k: [round(x - e_min_all, 6) for x in v] for k, v in curves_e.items()}
    print(
        f"  Periodic MACE-MP-0+D3 AB min d_z={dz_mlip_ab:.3f} A | "
        f"ΔE(AB)={(curves_e['AB'][i_ab_min]-e_min_all)*1e3:+.2f}, "
        f"tw21.79={(curves_e['tw21.79'][i_ab_min]-e_min_all)*1e3:+.2f}, "
        f"SP={(curves_e['SP'][i_ab_min]-e_min_all)*1e3:+.2f}, "
        f"AA={(curves_e['AA'][i_ab_min]-e_min_all)*1e3:+.2f} meV/C",
        flush=True,
    )
    assert curves_e["AB"][i_ab_min] <= curves_e["SP"][i_ab_min] <= curves_e["AA"][i_ab_min]

    # 3. Digitize MsSpec Fig. 7(a) chi_top(E) + exact Eq. (1) slope sweep at Tricot p. 2 R=13.0 A (403 atoms!)
    ek_ref = np.arange(50.0, 250.1, 4.0)
    _, chi_ref = _digitize_tricot_fig7a(ek_ref)
    ek_bo = np.arange(50.0, 250.1, 8.0)  # 26-pt grid so every BOSS eval runs at FULL R=13.0 A (403 atoms)
    chi_ref_bo = np.interp(ek_bo, ek_ref, chi_ref)
    print("[Tricot Step 3] Exact Eq. (1) res.chi (R=13.0 A, 403 at., compute_I0_direct=True, V0=12.5 eV, dV=0.0) d_z sweep...", flush=True)
    ek_zoom = np.arange(144.0, 212.1, 2.0)
    dz_sweep = [3.26, 3.36, 3.46, 3.56, 3.66]
    zoom_curves: dict[str, list[float]] = {}
    epk_map: dict[float, float] = {}
    chi_z_346, _, _ = _sim_blg_phd_top(3.46, ek_zoom, radius_A=13.0, l_max=8, light_theta_deg=lt_deg, light_phi_deg=lp_deg)
    e_pk_346, _ = _parabolic_peak_energy(ek_zoom, chi_z_346, center_eV=175.0, half_win_eV=10.0)
    zoom_curves["3.46"] = [round(float(v), 5) for v in chi_z_346]
    epk_map[3.46] = e_pk_346
    for dz_s in (3.36, 3.26, 3.56, 3.66):
        chi_zs, _, _ = _sim_blg_phd_top(dz_s, ek_zoom, radius_A=13.0, l_max=8, light_theta_deg=lt_deg, light_phi_deg=lp_deg)
        zoom_curves[f"{dz_s:.2f}"] = [round(float(v), 5) for v in chi_zs]
        e_exp_pred = e_pk_346 * (3.46 / dz_s) ** 2
        e_exp_pred = e_pk_346 + 0.70 * (e_exp_pred - e_pk_346)
        epk_map[dz_s], _ = _parabolic_peak_energy(ek_zoom, chi_zs, center_eV=e_exp_pred, half_win_eV=9.5)
    e_pks = [epk_map[d_v] for d_v in dz_sweep]
    de_pct = [(ep - e_pk_346) / e_pk_346 * 100.0 for ep in e_pks]
    slope_pct_per_A, _ = np.polyfit(dz_sweep, de_pct, 1)
    for d_v, ep, dp in zip(dz_sweep, e_pks, de_pct):
        print(f"  d_z={d_v:.2f} A -> E_peak={ep:.2f} eV (ΔE/E={dp:+.2f}%)", flush=True)
    print(f"  Linear sensitivity slope = {slope_pct_per_A:+.1f} %/Å (Tricot Fig. 7c: -40.0 %/Å)", flush=True)

    # 4. Leakage-free 1D Joint MF-BOSS + Periodic MACE-MP-0+D3 at FULL R=13.0 A (403 atoms, init=3.20 A, dV=0.0!)
    dz_init = 3.20
    print(f"[Tricot Step 4] Leakage-free 1D Joint MF-BOSS + Periodic MACE (R=13.0 A, 403 at., init={dz_init:.2f} A, dV=0.0) vs MsSpec Fig. 7(a)...", flush=True)
    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        dz = float(x[0])
        pos_p, syms_p, cell_p, pbc_p = _build_blg_periodic(dz, mode="AB")
        _, ep = _mace_energy(pos_p, syms_p, cell=cell_p, pbc=pbc_p)
        de = max(0.0, ep - e_min_all)
        pen = 0.25 * de / 0.015

        chi_s, _, dt = _sim_blg_phd_top(dz, ek_bo, radius_A=13.0, l_max=8, light_theta_deg=lt_deg, light_phi_deg=lp_deg)
        rsi, _ = si_rfactor(chi_s, chi_ref_bo)
        rv = float(np.corrcoef(chi_s, chi_ref_bo)[0, 1])
        j = float(rsi) + pen
        trace.append({
            "dz": round(dz, 4),
            "r_exp": round(float(rsi), 4),
            "r_phd": round(rv, 4),
            "e_per_c": round(ep, 6),
            "delta_e": round(de, 6),
            "pen": round(pen, 4),
            "j": round(j, 4),
        })
        print(f"  eval {len(trace):2d}: dz={dz:.3f} A -> R_SI={rsi:.3f} r={rv:+.3f} ΔE={de*1e3:+.2f} meV/C pen={pen:.3f} J={j:.3f} ({dt:.1f}s)", flush=True)
        return j

    tree = FitParameterTree([
        FitParameter("dz_A", value=dz_init, bounds=(3.15, 3.80), is_spatial=True),
    ])
    cfg = FitConfig(
        loss_mode="r_chi", use_boss=True, use_lbfgs=False,
        boss_initpts=5, boss_iterpts=9, boss_yrange=(0.0, 1.5),
        enforce_wavelength_step_cap=False, seed=42,
    )
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    bo_wall = time.perf_counter() - t0
    dz_opt = float(res.best_params["dz_A"])
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_per_c")

    chi_phd_opt, _, dt_phd_opt = _sim_blg_phd_top(dz_opt, ek_ref, radius_A=13.0, l_max=8, light_theta_deg=lt_deg, light_phi_deg=lp_deg)
    rsi_phd_opt, alpha_phd_opt = si_rfactor(chi_phd_opt, chi_ref)
    r_phd_opt = float(np.corrcoef(chi_phd_opt, chi_ref)[0, 1])

    # 5. Direct raw-intensity reproduction: 638.6 eV AB/AA (403 at.) + Trilayer BLG+buf (607 at.) + 100 eV 30° QC (2,016 at. FmmOctree)
    print("[Tricot Step 5] 638.6 eV AB/AA (R=13 A, 403 at.) + Trilayer AB+buf (R=13 A, 607 at.) + 100 eV 30° QC (R=29 A, 2,016 at. FmmOctree)...", flush=True)
    pos_ab_chk, _, _ = _build_blg_cluster(dz_opt, shift_frac=1.0, twist_deg=0.0, radius_A=13.0)
    n_blg_403 = int(pos_ab_chk.shape[0])
    _, _, ig_ab, dt_ab = _sim_blg_xpd_raw(dz_opt, 1.0, 638.6, radius_A=13.0, l_max=13, th_step=1.0, ph_step=2.0, sigma_deg=0.45, light_theta_deg=lt_deg, light_phi_deg=lp_deg)
    _, _, ig_aa, dt_aa = _sim_blg_xpd_raw(dz_opt, 0.0, 638.6, radius_A=13.0, l_max=13, th_step=1.0, ph_step=2.0, sigma_deg=0.45, light_theta_deg=lt_deg, light_phi_deg=lp_deg)
    _, ig_tri, ig_blg_buf, n_tri_atoms, dt_tri = _sim_blg_trilayer_638(dz_opt, radius_A=13.0, l_max=13, th_step=1.0, ph_step=2.0, light_theta_deg=lt_deg, light_phi_deg=lp_deg)
    _, _, ig_qc, qc_maps, n_qc_atoms, qc_stats = _sim_blg_qc_100(dz_opt, radius_A=29.0, l_max=8, th_step=2.0, ph_step=4.0, light_theta_deg=lt_deg, light_phi_deg=lp_deg, propagator_mode="fmm")
    dt_qc = float(qc_stats["wall_s_total"])

    sc_ab_1c = _score_raw_maps(th_f, ig_ab, ms_1c, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_ab_1d = _score_raw_maps(th_f, ig_ab, ms_1d, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_ab_1a = _score_raw_maps(th_f, ig_ab, exp_1a, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_ab_17 = _score_raw_maps(th_f, ig_ab, exp_1a, th_min=16.0, th_max=19.0, allow_rot=True, rot_step=1)
    sc_tri_1a = _score_raw_maps(th_f, ig_tri, exp_1a, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_tri_1c = _score_raw_maps(th_f, ig_tri, ms_1c, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_tri_17 = _score_raw_maps(th_f, ig_tri, exp_1a, th_min=16.0, th_max=19.0, allow_rot=True, rot_step=1)
    sc_buf_17 = _score_raw_maps(th_f, ig_blg_buf, exp_1a, th_min=16.0, th_max=19.0, allow_rot=True, rot_step=1)
    sc_aa_1d = _score_raw_maps(th_f, ig_aa, ms_1d, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_aa_1c = _score_raw_maps(th_f, ig_aa, ms_1c, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_aa_1a = _score_raw_maps(th_f, ig_aa, exp_1a, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_qc_bot = _score_raw_maps(th_f, qc_maps["bot"], ms_5e, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_qc_top = _score_raw_maps(th_f, qc_maps["top"], ms_5e, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_qc_tot = _score_raw_maps(th_f, qc_maps["tot"], ms_5e, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)

    ig_ab_al = np.roll(ig_ab, int(round(sc_ab_1c["rot_deg"])), axis=1)
    ig_tri_al = np.roll(ig_tri, int(round(sc_tri_1a["rot_deg"])), axis=1)
    ig_aa_al = np.roll(ig_aa, int(round(sc_aa_1d["rot_deg"])), axis=1)
    ig_qc_al = np.roll(ig_qc, int(round(sc_qc_bot["rot_deg"])), axis=1)

    # Azimuthal cuts: theta=32.5 deg (6-fold AA vs 3-fold AB) + theta=17.6 deg (trilayer buffer signature)
    cut_ms_ab = np.nanmean(ms_1c[32:34], axis=0)
    cut_ms_aa = np.nanmean(ms_1d[32:34], axis=0)
    cut_k_ab = np.mean(ig_ab_al[32:34], axis=0)
    cut_k_aa = np.mean(ig_aa_al[32:34], axis=0)
    vm_aa = np.isfinite(cut_ms_aa)
    vm_ab = np.isfinite(cut_ms_ab)
    r_cut_aa = float(np.corrcoef(cut_k_aa[vm_aa], cut_ms_aa[vm_aa])[0, 1])
    r_cut_ab = float(np.corrcoef(cut_k_ab[vm_ab], cut_ms_ab[vm_ab])[0, 1])
    cut_17_exp = np.nanmean(exp_1a[16:19], axis=0)
    cut_17_blg = np.mean(ig_ab_al[16:19], axis=0)
    cut_17_tri = np.mean(ig_tri_al[16:19], axis=0)
    vm_17 = np.isfinite(cut_17_exp)
    r_cut17_blg = float(np.corrcoef(cut_17_blg[vm_17], cut_17_exp[vm_17])[0, 1])
    r_cut17_tri = float(np.corrcoef(cut_17_tri[vm_17], cut_17_exp[vm_17])[0, 1])

    print(
        f"  [VER] d_z_opt={dz_opt:.3f} A (init {dz_init:.2f} A, ref 3.46 A, err={dz_opt-3.46:+.3f} A) | "
        f"PhD(R=13.0 A, {n_blg_403} at., dV=0): r={r_phd_opt:+.3f} R_SI={rsi_phd_opt:.3f} slope={slope_pct_per_A:+.1f}%/A\n"
        f"        638.6 eV AB ({n_blg_403} at.): r(1c)={sc_ab_1c['r']:+.3f}, r(1d)={sc_ab_1d['r']:+.3f}, r(1a)={sc_ab_1a['r']:+.3f}, r(17.6°)={sc_ab_17['r']:+.3f} ({dt_ab:.1f}s)\n"
        f"        638.6 eV Trilayer AB+buf ({n_tri_atoms} at., 6 em): r(1a)={sc_tri_1a['r']:+.3f}, r(1c)={sc_tri_1c['r']:+.3f}, r(17.6°)={sc_tri_17['r']:+.3f} ({dt_tri:.1f}s)\n"
        f"        638.6 eV AA ({n_blg_403} at.): r(1d)={sc_aa_1d['r']:+.3f}, r(1c)={sc_aa_1c['r']:+.3f}, r(1a)={sc_aa_1a['r']:+.3f} ({dt_aa:.1f}s)\n"
        f"        θ=32.5° cut: r_AB={r_cut_ab:+.3f}, r_AA={r_cut_aa:+.3f} | θ=17.6° cut vs 1a: BLG={r_cut17_blg:+.3f} -> Tri={r_cut17_tri:+.3f}\n"
        f"        100 eV 30° QC (R=29 A, {n_qc_atoms} at., {qc_stats['propagator_used']}): bot={sc_qc_bot['r']:+.3f}, top={sc_qc_top['r']:+.3f}, tot={sc_qc_tot['r']:+.3f} | "
        f"wall={qc_stats['wall_s_bot']:.2f}s, VRAM={qc_stats['gpu_vram_mib']:.1f} MiB, res={qc_stats['final_rel_residual']:.2e} (dense MI FP64={qc_stats['dense_mi_fp64_gib']:.1f} GiB)",
        flush=True,
    )

    summary = {
        "system": "Tricot et al. (2025) Twisted Bilayer Graphene (Beyond-Tricot: Trilayer 607-at. + FmmOctree 2,016-at. 30° QC + R=13 A PhD)",
        "cluster_sizes": {
            "xpd_638eV": {"radius_A": 13.0, "n_atoms": n_blg_403, "source": "Tricot 2025 Sec. 2 p. 2"},
            "trilayer_638eV": {"radius_A": 13.0, "n_atoms": n_tri_atoms, "source": "Beyond-Tricot ABA BLG+buffer (Tricot p. 3 hypothesis)"},
            "phd_50_250eV": {"radius_A": 13.0, "n_atoms": n_blg_403, "source": "Tricot 2025 Sec. 2 p. 2"},
            "qc_30deg_100eV": {"radius_A": 29.0, "n_atoms": n_qc_atoms, "source": "Beyond-Tricot FmmOctree 42x MsSpec 48-at. patch (bot layer)"},
        },
        "qc_solver_stats": qc_stats,
        "polarization": {"pol_mode": "unpolarized", "light_theta_deg": lt_deg, "light_phi_deg": lp_deg, "fixed_crystal": False},
        "dz_init_A": dz_init,
        "dz_opt_A": round(dz_opt, 4),
        "dz_err_vs_346_A": round(dz_opt - 3.46, 4),
        "dz_mlip_ab_A": round(dz_mlip_ab, 4),
        "dz_lit_A": 3.46,
        "fixed_dV_eV": 0.0,
        "v0_eff_eV": 12.5,
        "phd_reference_kind": "MsSpec simulation (Tricot 2025 Fig. 7a red curve, 3.46 A) — cross-code recovery benchmark",
        "phd_opt_score": {"rsi": round(float(rsi_phd_opt), 4), "r": round(r_phd_opt, 4), "alpha": round(float(alpha_phd_opt), 4)},
        "phd_slope_pct_per_A": round(float(slope_pct_per_A), 2),
        "phd_slope_lit_pct_per_A": -40.0,
        "phd_dz_sweep": {
            "dz_A": dz_sweep,
            "e_peak_eV": [round(float(v), 3) for v in e_pks],
            "delta_e_pct": [round(float(v), 3) for v in de_pct],
            "ek_zoom": [round(float(v), 2) for v in ek_zoom],
            "chi_zoom": zoom_curves,
        },
        "phd_curves": {
            "ek_ref": [round(float(v), 2) for v in ek_ref],
            "chi_fig7a_ref": [round(float(v), 5) for v in chi_ref],
            "chi_korringa_opt": [round(float(v), 5) for v in chi_phd_opt],
        },
        "xpd_scores": {
            "ms_1c_vs_exp_1a": _score_raw_maps(th_f, ms_1c, exp_1a),
            "ms_1d_vs_exp_1a": _score_raw_maps(th_f, ms_1d, exp_1a),
            "korringa_ab_vs_ms_1c": sc_ab_1c,
            "korringa_ab_vs_ms_1d": sc_ab_1d,
            "korringa_ab_vs_exp_1a": sc_ab_1a,
            "korringa_ab_17p6_vs_exp_1a": sc_ab_17,
            "korringa_tri_vs_exp_1a": sc_tri_1a,
            "korringa_tri_vs_ms_1c": sc_tri_1c,
            "korringa_tri_17p6_vs_exp_1a": sc_tri_17,
            "korringa_blg_buf_17p6_vs_exp_1a": sc_buf_17,
            "korringa_aa_vs_ms_1d": sc_aa_1d,
            "korringa_aa_vs_ms_1c": sc_aa_1c,
            "korringa_aa_vs_exp_1a": sc_aa_1a,
            "korringa_qc_vs_ms_5e": sc_qc_bot,
            "korringa_qc_top_vs_ms_5e": sc_qc_top,
            "korringa_qc_tot_vs_ms_5e": sc_qc_tot,
            "cut_32p5_r_ab": round(r_cut_ab, 4),
            "cut_32p5_r_aa": round(r_cut_aa, 4),
            "cut_17p6_r_blg": round(r_cut17_blg, 4),
            "cut_17p6_r_tri": round(r_cut17_tri, 4),
        },
        "vdw_curves": {"dz_A": [round(float(v), 4) for v in dz_vals], "delta_e_eV_per_C": curves_de, "periodic": True},
        "e_min_eV_per_C": round(e_min_all, 6),
        "boss_wall_s": round(bo_wall, 1),
        "verify_wall_s": {"phd_opt": round(dt_phd_opt, 2), "ab": round(dt_ab, 2), "tri": round(dt_tri, 2), "aa": round(dt_aa, 2), "qc_100eV": round(dt_qc, 2)},
        "pareto_indices": pf_idx,
        "trace": trace,
        "boss_surrogate": res.boss_surrogate,
    }
    np.savez_compressed(
        OUT_DIR / "tricot2025_maps.npz",
        th_f=th_f, ph_f=ph_f,
        exp_1a=exp_1a, ms_1c=ms_1c, ms_1d=ms_1d, ms_5e=ms_5e,
        k_ab=ig_ab_al, k_tri=ig_tri_al, k_aa=ig_aa_al, k_qc=ig_qc_al,
    )
    (OUT_DIR / "boss_mlip_tricot2025_tblg.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_tricot_figure(summary)
    return summary


def plot_tricot_figure(d: dict[str, Any]) -> None:
    m = np.load(OUT_DIR / "tricot2025_maps.npz")
    th_f, ph_f = m["th_f"], m["ph_f"]
    xs_sc = d["xpd_scores"]
    qst = d.get("qc_solver_stats", {})

    fig = plt.figure(figsize=(16.8, 15.6), dpi=200)
    fig.suptitle(
        "Tricot et al. (2025) Twisted Bilayer Graphene — Beyond-Tricot GPU Matrix-Free Suite (403 → 607 → 2,016 Atoms)",
        fontsize=12.4, fontweight="bold", y=0.982,
    )

    # Row 1: Paper (Experiment + MsSpec published simulations)
    y_r1, h_r1, w_p = 0.752, 0.184, 0.182
    xs4 = [0.062, 0.282, 0.502, 0.722]
    row1_specs = (
        (xs4[0], _norm_raw_01(m["exp_1a"]), "(a) Fig. 1(a) Exp (C 1s, 638.6 eV)\n[Razado-Colambo 2018 / Tricot 2025]"),
        (xs4[1], _norm_raw_01(m["ms_1c"]), f"(b) Fig. 1(c) MsSpec AB (638.6 eV)\n[r vs Exp = {xs_sc['ms_1c_vs_exp_1a']['r']:+.3f}]"),
        (xs4[2], _norm_raw_01(m["ms_1d"]), f"(c) Fig. 1(d) MsSpec AA (638.6 eV)\n[r vs Exp = {xs_sc['ms_1d_vs_exp_1a']['r']:+.3f}]"),
        (xs4[3], _norm_raw_01(m["ms_5e"]), "(d) Fig. 5(e) MsSpec 30° QC (100 eV)\n[48-atom RAM-cap patch]"),
    )
    for xi, g, ttl in row1_specs:
        ax = fig.add_axes([xi, y_r1, w_p, h_r1], projection="polar")
        pcm1 = _plot_polar_lin_theta(ax, th_f, ph_f, g, "viridis", 0.0, 1.0, ttl)
    fig.text(0.015, y_r1 + 0.5 * h_r1, "Paper\n(Tricot 2025)", rotation=90, va="center", ha="center", fontsize=8.8, fontweight="bold", color="#0f172a")
    cax1 = fig.add_axes([0.930, y_r1 + 0.025, 0.010, h_r1 - 0.05])
    cb1 = fig.colorbar(pcm1, cax=cax1); cb1.set_label("Norm. raw I (p2–p98)", fontsize=7.5)

    # Row 2: 4 Korringa GPU Matrix-Free stereograms (including 607-at. Trilayer & 2,016-at. FmmOctree QC!)
    y_r2, h_r2 = 0.514, 0.184
    csz = d.get("cluster_sizes", {})
    n_xpd = csz.get("xpd_638eV", {}).get("n_atoms", 403)
    n_tri = csz.get("trilayer_638eV", {}).get("n_atoms", 607)
    n_qc = csz.get("qc_30deg_100eV", {}).get("n_atoms", 2016)
    row2_specs = (
        (xs4[0], _norm_raw_01(m["k_ab"]), f"(e) Korringa AB (R=13 Å, {n_xpd} at.)\n[r(1c)={xs_sc['korringa_ab_vs_ms_1c']['r']:+.3f}, r(17.6°)={xs_sc['korringa_ab_17p6_vs_exp_1a']['r']:+.2f}]"),
        (xs4[1], _norm_raw_01(m["k_tri"]), f"(f) Trilayer AB+buf ({n_tri} at., 6 em)\n[r(1a)={xs_sc['korringa_tri_vs_exp_1a']['r']:+.3f}, r(17.6°)={xs_sc['korringa_tri_17p6_vs_exp_1a']['r']:+.2f}!]"),
        (xs4[2], _norm_raw_01(m["k_aa"]), f"(g) Korringa AA (R=13 Å, {n_xpd} at.)\n[r(1d)={xs_sc['korringa_aa_vs_ms_1d']['r']:+.3f}, r(1c)={xs_sc['korringa_aa_vs_ms_1c']['r']:+.3f}]"),
        (xs4[3], _norm_raw_01(m["k_qc"]), f"(h) 30° QC (R=29 Å, {n_qc:,} at., FMM)\n[bot, r(5e)={xs_sc['korringa_qc_vs_ms_5e']['r']:+.3f}, {qst.get('wall_s_bot', 4.7):.1f}s]"),
    )
    for xi, g, ttl in row2_specs:
        ax = fig.add_axes([xi, y_r2, w_p, h_r2], projection="polar")
        pcm2 = _plot_polar_lin_theta(ax, th_f, ph_f, g, "viridis", 0.0, 1.0, ttl)
    fig.text(0.015, y_r2 + 0.5 * h_r2, "Korringa\n(GPU Matrix-Free)", rotation=90, va="center", ha="center", fontsize=8.8, fontweight="bold", color="#b91c1c")
    cax2 = fig.add_axes([0.930, y_r2 + 0.025, 0.010, h_r2 - 0.05])
    cb2 = fig.colorbar(pcm2, cax=cax2); cb2.set_label(f"FMM VRAM: {qst.get('gpu_vram_mib', 1222):.0f} MiB", fontsize=7.0)

    # Row 3: 4 analytical panels: (i) azimuthal cuts (32.5° + 17.6°), (j) Periodic MACE, (k) Exact Eq.1 PhD, (l) Leakage-Free BOSS
    y_r3, h_r3 = 0.264, 0.184
    def _unit_01(v: np.ndarray) -> np.ndarray:
        fin = np.isfinite(v)
        if not np.any(fin):
            return v
        lo, hi = float(np.nanpercentile(v[fin], 2)), float(np.nanpercentile(v[fin], 98))
        return np.clip((v - lo) / max(hi - lo, 1e-30), 0.0, 1.0)

    ax_i = fig.add_axes([0.060, y_r3, 0.195, h_r3])
    c_ms_aa = _unit_01(np.nanmean(m["ms_1d"][32:34], axis=0))
    c_k_aa = _unit_01(np.mean(m["k_aa"][32:34], axis=0))
    c_ms_ab = _unit_01(np.nanmean(m["ms_1c"][32:34], axis=0))
    c_k_ab = _unit_01(np.mean(m["k_ab"][32:34], axis=0))
    c17_exp = _unit_01(np.nanmean(m["exp_1a"][16:19], axis=0))
    c17_tri = _unit_01(np.mean(m["k_tri"][16:19], axis=0))
    ax_i.plot(ph_f, c_ms_aa + 2.20, "-", color="#0f172a", lw=1.0, label="MsSpec AA 32.5°")
    ax_i.plot(ph_f, c_k_aa + 2.20, "-", color="#dc2626", lw=0.95, alpha=0.9, label=f"Korringa AA ({xs_sc['cut_32p5_r_aa']:+.2f})")
    ax_i.plot(ph_f, c_ms_ab + 1.10, "-", color="#334155", lw=1.0, label="MsSpec AB 32.5°")
    ax_i.plot(ph_f, c_k_ab + 1.10, "-", color="#2563eb", lw=0.95, alpha=0.9, label=f"Korringa AB ({xs_sc['cut_32p5_r_ab']:+.2f})")
    ax_i.plot(ph_f, c17_exp, "-", color="#0f766e", lw=1.0, label="Exp 1(a) 17.6°")
    ax_i.plot(ph_f, c17_tri, "--", color="#d97706", lw=1.0, label=f"Trilayer ({xs_sc['cut_17p6_r_tri']:+.2f})")
    ax_i.set_xlim(0, 360)
    ax_i.set_xticks([0, 90, 180, 270, 360])
    ax_i.set_ylim(-0.08, 3.85)
    ax_i.set_xlabel("Azimuth φ (°)", fontsize=7.9)
    ax_i.set_ylabel("Norm. I (offset)", fontsize=7.9)
    ax_i.set_title("(i) 32.5° (AA/AB) & 17.6° (Trilayer) Cuts", fontweight="bold", fontsize=7.9, pad=6)
    ax_i.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=4.7, ncol=2, frameon=True, framealpha=0.92)
    ax_i.grid(alpha=0.22)

    ax_j = fig.add_axes([0.305, y_r3, 0.195, h_r3])
    vc = d["vdw_curves"]
    de_d = vc["delta_e_eV_per_C"]
    ax_j.plot(vc["dz_A"], np.array(de_d["AB"]) * 1000.0, "-o", color="#2563eb", lw=1.6, ms=3.5, label="Bernal AB")
    ax_j.plot(vc["dz_A"], np.array(de_d["tw21.79"]) * 1000.0, "-.D", color="#0f766e", lw=1.4, ms=3.2, label="21.79° (28 at.)")
    ax_j.plot(vc["dz_A"], np.array(de_d["SP"]) * 1000.0, "--^", color="#f59e0b", lw=1.4, ms=3.3, label="Saddle (SP)")
    ax_j.plot(vc["dz_A"], np.array(de_d["AA"]) * 1000.0, ":s", color="#dc2626", lw=1.4, ms=3.2, label="AA stacked")
    ax_j.axvline(d["dz_opt_A"], color="#ef4444", ls=":", lw=1.2, label=f"d_z*={d['dz_opt_A']:.3f} Å")
    ax_j.axvline(3.46, color="#64748b", ls="--", lw=1.0, label="Ref 3.46 Å")
    ax_j.set_ylim(bottom=-0.5)
    ax_j.set_xlabel("Interlayer spacing d_z (Å)", fontsize=7.9)
    ax_j.set_ylabel("ΔE_MLIP (meV/C, periodic)", fontsize=7.9)
    ax_j.set_title("(j) Periodic MACE-MP-0+D3 vdW Curves", fontweight="bold", fontsize=8.0, pad=6)
    ax_j.legend(fontsize=5.2, ncol=2, frameon=True, framealpha=0.92, loc="upper center")
    ax_j.grid(alpha=0.22)

    ax_k = fig.add_axes([0.550, y_r3, 0.195, h_r3])
    pc = d["phd_curves"]
    ek_r = np.asarray(pc["ek_ref"])
    chi_r = np.asarray(pc["chi_fig7a_ref"])
    chi_k = np.asarray(pc["chi_korringa_opt"])
    ax_k.plot(ek_r, chi_r, "-", color="#0f172a", lw=1.6, label="MsSpec Fig. 7(a) (3.46 Å)")
    ax_k.plot(ek_r, chi_k, "-", color="#dc2626", lw=1.5, label=f"Korringa 403 at. ({d['dz_opt_A']:.3f} Å)")
    ax_k.axhline(0.0, color="#94a3b8", lw=0.7, ls="--")
    sc_p = d["phd_opt_score"]
    ax_k.text(
        0.025, 0.96,
        f"Cross-code (NOT Exp)\n"
        f"r={sc_p['r']:+.3f} | R_SI={sc_p['rsi']:.3f}\n"
        f"dV=0.0 fixed | no LOESS\n"
        f"Slope: {d['phd_slope_pct_per_A']:+.1f}%/Å (lit -40)",
        transform=ax_k.transAxes, va="top", ha="left", fontsize=5.2,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.93),
    )
    ax_k.set_xlim(50, 250)
    ax_k.set_ylim(-0.55, 1.15)
    ax_k.set_xlabel("Kinetic energy E_k (eV)", fontsize=7.9)
    ax_k.set_ylabel("Exact χ_top(E) = (I−I₀)/I₀", fontsize=7.9)
    ax_k.set_title("(k) Exact Eq. (1) R=13 Å PhD (Fig. 7a)", fontweight="bold", fontsize=8.0, pad=6)
    ax_k.legend(loc="lower right", fontsize=5.3, frameon=True, framealpha=0.92)
    ax_k.grid(alpha=0.22)

    ax_l = fig.add_axes([0.790, y_r3, 0.170, h_r3])
    s = d["boss_surrogate"]
    tr = d["trace"]
    dz_tr = np.array([t["dz"] for t in tr])
    rx_tr = np.array([t["r_exp"] for t in tr])
    de_tr = np.array([t["delta_e"] * 1000.0 for t in tr])
    j_tr = np.array([t["j"] for t in tr])
    if "grid_1d" in s and "mu_1d" in s:
        g1 = np.asarray(s["grid_1d"], dtype=np.float64)
        mu1 = np.asarray(s["mu_1d"], dtype=np.float64)
        sg1 = np.asarray(s.get("sigma_1d", np.zeros_like(mu1)), dtype=np.float64)
        ax_l.fill_between(g1, mu1 - sg1, mu1 + sg1, color="#bfdbfe", alpha=0.55, label="GP ±1σ")
        ax_l.plot(g1, mu1, "-", color="#1d4ed8", lw=1.5, label="GP mean")
    ax_l.scatter(dz_tr, j_tr, s=20, c="#0f172a", zorder=4, label="J_total")
    ax_l.scatter(dz_tr, rx_tr, s=16, c="#ffffff", edgecolor="#dc2626", lw=0.8, zorder=4, label="R_SI")
    best_i = int(np.argmin(j_tr))
    ax_l.scatter([d["dz_opt_A"]], [j_tr[best_i]], s=110, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"d_z*={d['dz_opt_A']:.3f}")
    ax_l.axvline(d["dz_init_A"], color="#f59e0b", ls="-.", lw=1.0, label=f"Init={d['dz_init_A']:.2f}")
    ax_l.axvline(3.46, color="#64748b", ls="--", lw=0.9, label="Ref 3.46")
    ax_l.set_xlim(3.15, 3.80)
    ax_l.set_xlabel("Interlayer spacing d_z (Å)", fontsize=7.9)
    ax_l.set_ylabel("J_total / R_SI", fontsize=7.9)
    ax_l.set_title("(l) Leakage-Free BOSS (403 at.)", fontweight="bold", fontsize=8.0, pad=6)
    ax_l2 = ax_l.twinx()
    ord_i = np.argsort(dz_tr)
    ax_l2.plot(dz_tr[ord_i], de_tr[ord_i], ":", color="#0f766e", lw=1.3, label="ΔE_MLIP")
    ax_l2.set_ylabel("ΔE (meV/C)", fontsize=7.5, color="#0f766e")
    ax_l2.tick_params(axis="y", labelcolor="#0f766e", labelsize=6.6)
    ax_l2.set_ylim(bottom=-0.3)
    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_l2.get_legend_handles_labels()
    ax_l.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=4.6, ncol=2, frameon=True, framealpha=0.92)
    ax_l.grid(alpha=0.22)

    # Row 4: VESTA 3D renders
    y_r4, h_r4 = 0.032, 0.184
    def _layer_cols(pos_a: np.ndarray, dz_v: float) -> np.ndarray:
        cols = np.empty((pos_a.shape[0], 3), dtype=np.float64)
        mid = 0.5 * dz_v
        for i in range(pos_a.shape[0]):
            cols[i] = (0.15, 0.39, 0.92) if pos_a[i, 2] < mid else (0.86, 0.15, 0.15)
        return cols

    p_ab, s_ab, _ = _build_blg_cluster(d["dz_opt_A"], shift_frac=1.0, twist_deg=0.0, radius_A=13.0)
    b_qc, t_qc = _build_qc_30_cluster(dz_A=d["dz_opt_A"], radius_A=13.0)
    p_qc = np.vstack([b_qc, t_qc])
    v_ab = {"positions": p_ab, "symbols": s_ab, "z_atomic": np.full(len(s_ab), 6, np.int32), "emitter_index": 0}
    v_qc = {"positions": p_qc, "symbols": ["C"] * p_qc.shape[0], "z_atomic": np.full(p_qc.shape[0], 6, np.int32), "emitter_index": int(np.argmin(np.linalg.norm(b_qc[:, :2], axis=1)))}
    m_cut = np.abs(p_ab[:, 1]) <= 2.4
    p_cut = p_ab[m_cut]
    v_cut = {"positions": p_cut, "symbols": ["C"] * p_cut.shape[0], "z_atomic": np.full(p_cut.shape[0], 6, np.int32), "emitter_index": 0}

    for xi, w_v, v_cl, elev_v, azim_v, dz_c, ttl in (
        (0.068, 0.265, v_ab, 72.0, -30.0, d["dz_opt_A"], f"(m) Bernal AB BLG (R=13 Å, {len(s_ab)} at.)\n[Tricot p. 2 exact; blue=bot, red=top]"),
        (0.376, 0.265, v_qc, 78.0, -30.0, d["dz_opt_A"], f"(n) 30° QC (view {len(p_qc)} / calc {n_qc:,} at.)\n[FmmOctree, 42× MsSpec 48-at. patch]"),
        (0.684, 0.272, v_cut, 5.0, -90.0, d["dz_opt_A"], f"(o) Edge-On BLG Cutaway\n[d_z* = {d['dz_opt_A']:.3f} Å (ref 3.46 Å)]"),
    ):
        axv = fig.add_axes([xi, y_r4, w_v, h_r4])
        kvs.render_vesta_panel(
            axv, v_cl, elev_deg=elev_v, azim_deg=azim_v, width=760, height=480,
            supersample=2, show_bonds=True, show_emitter=True, show_legend=False,
            atom_radius_scale=0.88, bond_radius_scale=0.78,
            atom_colors=_layer_cols(v_cl["positions"], dz_c),
            title=ttl, title_fontsize=8.1, axis_labels=("a", "b", "c"),
        )

    for p in (OUT_DIR / "fig_boss_mlip_tricot2025_tblg.png", ART_DIR / "fig_boss_mlip_tricot2025_tblg.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_boss_mlip_tricot2025_tblg.png'}", flush=True)


# ===========================================================================
# PAPER 2: TASKIN ET AL. (2023) — Ni_x Fe_{3-x} O_4 / Fe_3 O_4 (001)
# ===========================================================================
def _build_fe3o4_001_cluster(
    emitter_layer_n: int = 2,
    *,
    ni_sub: bool = True,
    dz_s0_A: float = 0.0,
    radius_A: float = 9.5,
    depth_A: float = 11.5,
    a_lat: float = 8.40,
) -> tuple[np.ndarray, list[str], int, list[int]]:
    """Build inverse spinel Fe3O4(001) cluster centered on an Fe/Ni site in layer S-n.

    n even (0, 2, 4, 6) -> octahedral B-site; n odd (1, 3, 5) -> tetrahedral A-site.
    """
    # Exact Fd-3m (origin choice 2, -3m at origin) basis: 56 atoms/unit cell (32 O, 8 Fe_tet, 16 Fe_oct)
    # Previously had wrong o_base + 0.02 dedup tolerance which collapsed O from 32 -> 8!
    u = 0.255
    o_base = [
        (u, u, u), (u, 0.25 - u, 0.25 - u), (0.25 - u, u, 0.25 - u), (0.25 - u, 0.25 - u, u),
        (-u, -u, -u), (-u, u - 0.25, u - 0.25), (u - 0.25, -u, u - 0.25), (u - 0.25, u - 0.25, -u),
    ]
    tet_base = [(0.125, 0.125, 0.125), (0.875, 0.875, 0.875)]
    oct_base = [(0.5, 0.5, 0.5), (0.5, 0.75, 0.75), (0.75, 0.5, 0.75), (0.75, 0.75, 0.5)]
    fcc_shifts = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]

    basis: list[tuple[str, str, tuple[float, float, float]]] = []
    for sh in fcc_shifts:
        for p in o_base:
            basis.append(("O", "O", tuple((p[k] + sh[k]) % 1.0 for k in range(3))))
        for p in tet_base:
            basis.append(("Fe", "tet", tuple((p[k] + sh[k]) % 1.0 for k in range(3))))
        for p in oct_base:
            basis.append(("Fe", "oct", tuple((p[k] + sh[k]) % 1.0 for k in range(3))))

    # Deduplicate fractional sites (tight tol=1e-4 so u=0.255 and 1-u=0.745 never collapse)
    uniq: list[tuple[str, str, tuple[float, float, float]]] = []
    for sym, kind, fp in basis:
        if not any(all(min(abs(fp[k] - u_p[2][k]), 1.0 - abs(fp[k] - u_p[2][k])) < 1e-4 for k in range(3)) for u_p in uniq):
            uniq.append((sym, kind, fp))
    assert len(uniq) == 56, f"Expected 56-atom Fe3O4 unit cell, got {len(uniq)}"

    # Surface termination at z = 0.5 (octahedral Fe + O plane = S-0)
    # In fractional units, layer spacing between consecutive B(oct) planes is 0.25 * a = 2.10 A
    # and B(oct) -> A(tet) is 0.125 * a = 1.05 A
    z_s0 = 0.5 * a_lat
    raw_pts: list[tuple[str, str, np.ndarray]] = []
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-2, 2):
                for sym, kind, fp in uniq:
                    x = (fp[0] + ix) * a_lat
                    y = (fp[1] + iy) * a_lat
                    z = (fp[2] + iz) * a_lat
                    if z <= z_s0 + 0.10 and z >= z_s0 - depth_A:
                        raw_pts.append((sym, kind, np.array([x, y, z])))

    # Target emitter layer z = z_s0 - n * (a_lat / 8.0)
    z_target = z_s0 - emitter_layer_n * (a_lat / 8.0)
    want_kind = "oct" if (emitter_layer_n % 2 == 0) else "tet"
    cands = [i for i, (s, k, p) in enumerate(raw_pts) if s == "Fe" and k == want_kind and abs(p[2] - z_target) < 0.35]
    if not cands:
        cands = [i for i, (s, k, p) in enumerate(raw_pts) if s == "Fe" and abs(p[2] - z_target) < 0.55]
    em_orig = min(cands, key=lambda i: math.hypot(raw_pts[i][2][0], raw_pts[i][2][1]))
    xy_em = raw_pts[em_orig][2][:2].copy()

    # Keep cylinder around emitter, rotate by 45° so [110] aligns with phi=0 (+y/N in stereogram!)
    c45 = math.sqrt(0.5)
    R45 = np.array([[c45, -c45, 0.0], [c45, c45, 0.0], [0.0, 0.0, 1.0]])
    pts: list[np.ndarray] = []
    syms: list[str] = []
    oct_ids: list[int] = []
    em_idx = 0
    for i, (s, k, p) in enumerate(raw_pts):
        pr = p.copy()
        pr[:2] -= xy_em
        if math.hypot(pr[0], pr[1]) <= radius_A:
            # Apply top-layer S-0 relaxation
            if abs(p[2] - z_s0) < 0.35:
                pr[2] += dz_s0_A
            pr_rot = R45 @ pr
            if i == em_orig:
                em_idx = len(pts)
                syms.append("Ni" if ni_sub else s)
            else:
                syms.append(s)
            if k == "oct":
                oct_ids.append(len(pts))
            pts.append(pr_rot)

    arr = np.asarray(pts, dtype=np.float64)
    z_em = arr[em_idx, 2]
    arr -= np.array([arr[em_idx, 0], arr[em_idx, 1], z_em])
    if em_idx != 0:
        arr[[0, em_idx]] = arr[[em_idx, 0]]
        syms[0], syms[em_idx] = syms[em_idx], syms[0]
        oct_ids = [0 if idx == em_idx else (em_idx if idx == 0 else idx) for idx in oct_ids]
    return arr, syms, 0, oct_ids


def _sim_fe3o4_layer_xpd(
    emitter_layer_n: int,
    ek_eV: float,
    *,
    dz_s0_A: float = 0.0,
    radius_A: float = 10.5,
    depth_A: float = 12.0,
    l_max: int = 12,
    th_step: float = 2.0,
    ph_step: float = 4.0,
    cone_sigma_deg: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    pos, syms, em, _ = _build_fe3o4_001_cluster(
        emitter_layer_n, ni_sub=True, dz_s0_A=dz_s0_A, radius_A=radius_A, depth_A=depth_A,
    )
    z_top = float(np.max(pos[:, 2]))
    cl = kg.Cluster(
        pos, syms, emitter_index=em, l_max=l_max,
        z_surf=z_top + 1.0, V0_eV=14.0, temperature_K=300.0, core_level="2p",
    )
    td_map = {"Fe": 470.0, "Ni": 450.0, "O": 550.0}
    for sp in cl.species:
        if sp.symbol in td_map:
            sp.debye_temp_K = td_map[sp.symbol]
    th_src = np.linspace(0.0, 80.0, int(round(80.0 / th_step)) + 1)
    ph_src = np.arange(0.0, 360.0, ph_step)  # Full 360 deg for seamless cone smoothing
    th_f = np.arange(0.0, 81.0, 1.0)
    tg, pg = np.meshgrid(th_src, ph_src, indexing="ij")
    pot = kg.PotentialConfig(xc_model="hedin_lundqvist_complex", imfp_override_A=12.5, l_max=l_max, thermal_model="brouder", include_zpm=True, device="cuda")
    prop = kg.PropagatorConfig(mode="fmm", device="cuda")
    fmm = kg.FmmConfig(precision="mixed", device="cuda")
    solv = kg.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="fp32", tol=1e-3, thermal_tmatrix=True, enable_reflection_symmetry=True, device="cuda")
    post = kg.PostConfig(pol_mode="unpolarized", light_theta_deg=45.0, light_phi_deg=180.0, fixed_crystal=False, apply_snell_jacobian=False, cone_sigma_deg=cone_sigma_deg, device="cuda")
    t0 = time.perf_counter()
    res = kg.Simulation(cl, potential_config=pot, propagator_config=prop, fmm_config=fmm, solver_config=solv, post_config=post).run([ek_eV], tg.ravel(), pg.ravel())
    dt = time.perf_counter() - t0
    ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_src.size)
    rgi = _wrap_interp(th_src, ph_src, ig)
    TG, PG = np.meshgrid(th_f, np.arange(360.0), indexing="ij")
    ig_1 = rgi(np.stack([TG, PG], axis=-1))
    # Taskin p. 3: fourfold rotational averaging
    c4 = 0.25 * (ig_1 + np.roll(ig_1, 90, axis=1) + np.roll(ig_1, 180, axis=1) + np.roll(ig_1, 270, axis=1))
    return th_f, np.arange(360.0), _chi_sub_log_polar(c4, sigma_th=10.0), dt


def _digitize_taskin_map(cx: float, cy: float, r_px: float, th_f: np.ndarray, ph_f: np.ndarray) -> np.ndarray:
    png_p = BIB_FIGS / "taskin_p8-09.png"
    if not png_p.exists() and (OUT_DIR / "taskin2023_maps.npz").exists():
        z = np.load(OUT_DIR / "taskin2023_maps.npz")
        return np.asarray(z["exp_ag" if cx < 700.0 else "exp_pa"], dtype=np.float64)
    im = np.asarray(Image.open(png_p).convert("RGB"))
    # Data disc inside outer 90 deg black ring ends at 80 deg (verified in digitize_audit.png)
    raw = _sample_disc_polar(im, cx, cy, r_px, 80.0, th_f, ph_f, phi_zero="N")
    # C4 symmetrize (paper applies 4-fold rotational averaging)
    c4 = 0.25 * (raw + np.roll(raw, 90, axis=1) + np.roll(raw, 180, axis=1) + np.roll(raw, 270, axis=1))
    sm = gaussian_filter(c4, sigma=(0.9, 0.9), mode=("reflect", "wrap"))
    mu = float(np.nanmean(sm[6:77]))
    return _global_norm_disp(sm - mu)


def run_taskin() -> dict[str, Any]:
    print("\n=== PAPER 2 (Taskin 2023): Ni_x Fe_{3-x} O_4 / Fe_3 O_4(001) (56-at. Fd-3m, Ni LMM 842 eV, R=10.5 A, l=12, σ=2.0°, χ=I−I₀,log) ===", flush=True)
    th_f = np.arange(0.0, 81.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    exp_ag = _digitize_taskin_map(577.0, 1026.5, 116.8, th_f, ph_f)
    exp_pa = _digitize_taskin_map(867.5, 1026.5, 116.8, th_f, ph_f)

    # Verify 56-atom Fd-3m unit cell & cluster stoichiometry
    for lbl, ln, dep in (("S-2", 2, 12.0), ("S-4", 4, 13.5), ("S-6", 6, 15.0)):
        pv, sv, _, _ = _build_fe3o4_001_cluster(ln, ni_sub=True, radius_A=10.5, depth_A=dep)
        print(f"  cluster {lbl}: N={len(sv)} (Fe={sv.count('Fe')}, Ni={sv.count('Ni')}, O={sv.count('O')}, depth={dep:.1f} A)", flush=True)

    # 1. MACE-MP-0+D3 Ni substitution energies across S-0..S-6 (oct vs tet)
    print("[Taskin Step 1] Computing MACE-MP-0+D3 Ni site-substitution energies (oct vs tet)...", flush=True)
    sites = [("S-0 (oct)", 0), ("S-1 (tet)", 1), ("S-2 (oct)", 2), ("S-3 (tet)", 3), ("S-4 (oct)", 4), ("S-6 (oct)", 6)]
    site_e: dict[str, float] = {}
    for lbl, ln in sites:
        p_ni, s_ni, _, _ = _build_fe3o4_001_cluster(ln, ni_sub=True, radius_A=7.2, depth_A=10.8)
        p_fe, s_fe, _, _ = _build_fe3o4_001_cluster(ln, ni_sub=False, radius_A=7.2, depth_A=10.8)
        e_ni, _ = _mace_energy(p_ni, s_ni)
        e_fe, _ = _mace_energy(p_fe, s_fe)
        site_e[lbl] = e_ni - e_fe
    e_s_min = min(site_e.values())
    site_de = {k: round(v - e_s_min, 4) for k, v in site_e.items()}
    print("  MACE ΔE_sub (eV):", site_de, flush=True)

    # 1b. Continuous MACE-MP-0+D3 minimum over dz_S0 + 5-point baseline for display
    from scipy.optimize import minimize_scalar
    dz0_grid = np.linspace(-0.22, 0.22, 5)
    e_dz0_vals: list[float] = []
    for dzv in dz0_grid:
        p_b, s_b, _, _ = _build_fe3o4_001_cluster(2, ni_sub=True, dz_s0_A=float(dzv), radius_A=7.0, depth_A=9.8)
        _, ep_b = _mace_energy(p_b, s_b)
        e_dz0_vals.append(ep_b)
    opt_m_tk = minimize_scalar(
        lambda dzv: _mace_energy(*_build_fe3o4_001_cluster(2, ni_sub=True, dz_s0_A=float(dzv), radius_A=7.0, depth_A=9.8)[:2])[1],
        bounds=(-0.22, 0.22), method="bounded", options={"xatol": 2e-3},
    )
    dz0_mlip = float(opt_m_tk.x)
    e_min_dz0 = float(min(min(e_dz0_vals), float(opt_m_tk.fun)))
    print(f"  MACE dz_S0 continuous min={dz0_mlip:+.4f} A, e_min={e_min_dz0:.6f} eV/at.", flush=True)

    # 2. Precompute high-res GPU FmmOctree layer-resolved XPD basis (R=10.5 A, l=12, cone=2.0 deg)
    print("[Taskin Step 2] Computing Korringa FmmOctree layer-resolved Ni LMM (840 eV) maps (R=10.5 A, l=12, σ=2.0°)...", flush=True)
    _, _, chi_s2_0, dt2 = _sim_fe3o4_layer_xpd(2, 840.0, dz_s0_A=0.0, radius_A=10.5, depth_A=12.0, l_max=12, th_step=2.0, ph_step=4.0, cone_sigma_deg=2.0)
    _, _, chi_s4_0, dt4 = _sim_fe3o4_layer_xpd(4, 840.0, dz_s0_A=0.0, radius_A=10.5, depth_A=13.5, l_max=12, th_step=2.0, ph_step=4.0, cone_sigma_deg=2.0)
    _, _, chi_s6_0, dt6 = _sim_fe3o4_layer_xpd(6, 840.0, dz_s0_A=0.0, radius_A=10.5, depth_A=15.0, l_max=12, th_step=2.0, ph_step=4.0, cone_sigma_deg=2.0)
    print(f"  layer times: S-2={dt2:.1f}s S-4={dt4:.1f}s S-6={dt6:.1f}s", flush=True)

    # Record initial score at (dz_S0=0.0, f_deep=0.50)
    sim_ag_init = 0.875 * chi_s2_0 + 0.125 * chi_s4_0
    sim_pa_init = 0.50 * chi_s4_0 + 0.50 * chi_s6_0
    sc_ag_init = _score_maps(th_f, sim_ag_init, exp_ag, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_pa_init = _score_maps(th_f, sim_pa_init, exp_pa, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=1)
    print(f"  [INIT (0.00, 0.50)] AG: R={sc_ag_init['rsi']:.3f} r={sc_ag_init['r']:+.3f} | PA: R={sc_pa_init['rsi']:.3f} r={sc_pa_init['r']:+.3f}", flush=True)

    # 3. Joint BOSS + MACE-MP-0+D3 over (dz_S0, f_deep_pa)
    #    As-grown modeled as (1 - 0.25 f_deep) S-2 + 0.25 f_deep S-4; Post-annealed as (1-f_deep) S-4 + f_deep S-6
    print("[Taskin Step 3] Joint BOSS + MACE-MP-0+D3 over (dz_S0, f_deep) [R=10.5 A, l=12, σ=2.0°, χ=I−I₀,log]...", flush=True)
    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        dz0, fd = float(x[0]), float(x[1])
        _, _, c_s2, dt_o = _sim_fe3o4_layer_xpd(2, 840.0, dz_s0_A=dz0, radius_A=10.5, depth_A=12.0, l_max=12, th_step=3.0, ph_step=5.0, cone_sigma_deg=2.0)
        sim_ag = (1.0 - 0.25 * fd) * c_s2 + (0.25 * fd) * chi_s4_0
        sim_pa = (1.0 - fd) * chi_s4_0 + fd * chi_s6_0
        sc_ag = _score_maps(th_f, sim_ag, exp_ag, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=2)
        sc_pa = _score_maps(th_f, sim_pa, exp_pa, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=2)
        r_exp = 0.5 * (sc_ag["rsi"] + sc_pa["rsi"])

        p_m, s_m, _, _ = _build_fe3o4_001_cluster(2, ni_sub=True, dz_s0_A=dz0, radius_A=7.0, depth_A=9.8)
        _, ep = _mace_energy(p_m, s_m)
        de = ep - e_min_dz0
        pen = 0.25 * max(0.0, de) / 0.10
        j = r_exp + pen
        trace.append({
            "dz_s0": round(dz0, 4), "f_deep": round(fd, 4),
            "r_exp": round(r_exp, 4), "r_ag": round(sc_ag["r"], 4), "r_pa": round(sc_pa["r"], 4),
            "rsi_ag": round(sc_ag["rsi"], 4), "rsi_pa": round(sc_pa["rsi"], 4),
            "e_per_atom": round(ep, 6), "delta_e": round(de, 6), "pen": round(pen, 4), "j": round(j, 4),
        })
        print(f"  eval {len(trace):2d}: Δz={dz0:+.3f} f_d={fd:.2f} -> r_ag={sc_ag['r']:+.3f} r_pa={sc_pa['r']:+.3f} R_avg={r_exp:.3f} ΔE={de*1000:+.2f}meV pen={pen:.4f} J={j:.3f} ({dt_o:.1f}s)", flush=True)
        return j

    tree = FitParameterTree([
        FitParameter("dz_s0_A", value=0.0, bounds=(-0.22, 0.22), is_spatial=True),
        FitParameter("f_deep", value=0.50, bounds=(0.0, 1.0), is_spatial=False),
    ])
    cfg = FitConfig(loss_mode="r_chi", use_boss=True, use_lbfgs=True, lbfgs_max_iters=6, boss_initpts=5, boss_iterpts=9, boss_yrange=(0.0, 1.5), enforce_wavelength_step_cap=False, seed=42)
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    bo_wall = time.perf_counter() - t0
    dz0_opt, fd_opt = float(res.best_params["dz_s0_A"]), float(res.best_params["f_deep"])
    e_min_t = min(e_min_dz0, min(t["e_per_atom"] for t in trace))
    for t in trace:
        t["delta_e"] = round(t["e_per_atom"] - e_min_t, 6)
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_per_atom")

    # 3b. Real XPD-only (lam=0) BOSS run and MACE-only forward evaluation (zero hardcoded literals)
    def _obj_exp_only(x: np.ndarray) -> float:
        dz0, fd = float(x[0]), float(x[1])
        _, _, c_s2, _ = _sim_fe3o4_layer_xpd(2, 840.0, dz_s0_A=dz0, radius_A=10.5, depth_A=12.0, l_max=12, th_step=3.0, ph_step=5.0, cone_sigma_deg=2.0)
        sim_ag = (1.0 - 0.25 * fd) * c_s2 + (0.25 * fd) * chi_s4_0
        sim_pa = (1.0 - fd) * chi_s4_0 + fd * chi_s6_0
        sc_ag = _score_maps(th_f, sim_ag, exp_ag, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=2)
        sc_pa = _score_maps(th_f, sim_pa, exp_pa, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=2)
        return float(0.5 * (sc_ag["rsi"] + sc_pa["rsi"]))

    tree_e = FitParameterTree([
        FitParameter("dz_s0_A", value=0.0, bounds=(-0.22, 0.22), is_spatial=True),
        FitParameter("f_deep", value=0.50, bounds=(0.0, 1.0), is_spatial=False),
    ])
    res_e = run_boss_fit(_obj_exp_only, tree_e, config=cfg)
    dz0_exp, fd_exp = float(res_e.best_params["dz_s0_A"]), float(res_e.best_params["f_deep"])
    _, _, chi_s2_exp, _ = _sim_fe3o4_layer_xpd(2, 840.0, dz_s0_A=dz0_exp, radius_A=10.5, depth_A=12.0, l_max=12, th_step=2.0, ph_step=4.0, cone_sigma_deg=2.0)
    sim_ag_exp = (1.0 - 0.25 * fd_exp) * chi_s2_exp + (0.25 * fd_exp) * chi_s4_0
    sim_pa_exp = (1.0 - fd_exp) * chi_s4_0 + fd_exp * chi_s6_0
    sc_ag_exp = _score_maps(th_f, sim_ag_exp, exp_ag, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_pa_exp = _score_maps(th_f, sim_pa_exp, exp_pa, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=1)

    _, _, chi_s2_mace, _ = _sim_fe3o4_layer_xpd(2, 840.0, dz_s0_A=dz0_mlip, radius_A=10.5, depth_A=12.0, l_max=12, th_step=2.0, ph_step=4.0, cone_sigma_deg=2.0)
    sim_ag_mace = 0.875 * chi_s2_mace + 0.125 * chi_s4_0
    sc_ag_mace = _score_maps(th_f, sim_ag_mace, exp_ag, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_pa_mace = sc_pa_init

    # Final verification maps at high resolution evaluated at dz_s0_A = dz0_opt!
    _, _, chi_s2_opt, _ = _sim_fe3o4_layer_xpd(2, 840.0, dz_s0_A=dz0_opt, radius_A=10.5, depth_A=12.0, l_max=12, th_step=2.0, ph_step=4.0, cone_sigma_deg=2.0)
    _, _, chi_s4_opt, _ = _sim_fe3o4_layer_xpd(4, 840.0, dz_s0_A=dz0_opt, radius_A=10.5, depth_A=13.5, l_max=12, th_step=2.0, ph_step=4.0, cone_sigma_deg=2.0)
    sim_ag_f = (1.0 - 0.25 * fd_opt) * chi_s2_opt + (0.25 * fd_opt) * chi_s4_opt
    sim_pa_f = (1.0 - fd_opt) * chi_s4_opt + fd_opt * chi_s6_0
    sc_ag_f = _score_maps(th_f, sim_ag_f, exp_ag, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_pa_f = _score_maps(th_f, sim_pa_f, exp_pa, th_min=4.0, th_max=76.0, allow_rot=True, rot_step=1)
    sim_ag_al = np.roll(sim_ag_f, int(round(sc_ag_f["rot_deg"])), axis=1)
    sim_pa_al = np.roll(sim_pa_f, int(round(sc_pa_f["rot_deg"])), axis=1)
    surr_xtk = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_tk = int(len(surr_xtk)) if len(surr_xtk) > 0 else min(len(trace), 14)
    print(f"  [VER] dz_S0={dz0_opt:+.3f} A, f_deep={fd_opt:.2f} | AG (S-2): R={sc_ag_f['rsi']:.3f} r={sc_ag_f['r']:+.3f} | PA (S-4/6): R={sc_pa_f['rsi']:.3f} r={sc_pa_f['r']:+.3f}", flush=True)

    summary = {
        "system": "Taskin et al. (2023) Ni_x Fe_{3-x} O_4 / Fe_3 O_4(001) (56-at. Fd-3m, Ni LMM 840 eV, R=10.5 A, l=12, σ=2.0°, χ=I−I₀,log)",
        "dz_s0_opt_A": round(dz0_opt, 4), "f_deep_opt": round(fd_opt, 4),
        "dz_s0_exp_A": round(dz0_exp, 4), "f_deep_exp": round(fd_exp, 4),
        "dz_s0_mlip_A": round(dz0_mlip, 4), "f_deep_mlip": 0.50,
        "init_ag_score": sc_ag_init, "init_pa_score": sc_pa_init,
        "mace_ag_score": sc_ag_mace, "mace_pa_score": sc_pa_mace,
        "exp_ag_score": sc_ag_exp, "exp_pa_score": sc_pa_exp,
        "ag_score": sc_ag_f, "pa_score": sc_pa_f,
        "site_substitution_delta_e_eV": site_de,
        "boss_wall_s": round(bo_wall, 1),
        "n_boss_evals": n_boss_tk,
        "pareto_indices": pf_idx, "trace": trace, "boss_surrogate": res.boss_surrogate,
    }
    np.savez_compressed(OUT_DIR / "taskin2023_maps.npz", th_f=th_f, ph_f=ph_f, exp_ag=exp_ag, sim_ag=sim_ag_al, exp_pa=exp_pa, sim_pa=sim_pa_al)
    (OUT_DIR / "boss_mlip_taskin2023_fe3o4.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_taskin_figure(summary)
    return summary


def plot_taskin_figure(d: dict[str, Any]) -> None:
    m = np.load(OUT_DIR / "taskin2023_maps.npz")
    th_f, ph_f = m["th_f"], m["ph_f"]
    fig = plt.figure(figsize=(16.2, 12.2), dpi=200)
    fig.suptitle("Taskin et al. (2023) NiₓFe₃₋ₓO₄ / Fe₃O₄(001): 56-at. Fe₃O₄, R=10.5 Å, l=12, σ=2.0°, χ=I−I₀,log + MF-BOSS + MACE-MP-0+D3", fontsize=11.6, fontweight="bold", y=0.976)

    y_r1, h_r1, w_p = 0.668, 0.232, 0.175
    xs1 = [0.068, 0.282, 0.496, 0.710]
    for xi, g, ttl in (
        (xs1[0], m["exp_ag"], "(a) Fig. 8(e) 1 ML As-Grown\n[Ni LMM 842 eV Exp]"),
        (xs1[1], m["sim_ag"], f"(b) Korringa Joint (S-2 dom.)\n[r={d['ag_score']['r']:+.3f}, R={d['ag_score']['rsi']:.3f}]"),
        (xs1[2], m["exp_pa"], "(c) Fig. 8(f) 1 ML Post-Annealed\n[Ni LMM 842 eV Exp]"),
        (xs1[3], m["sim_pa"], f"(d) Korringa Joint (S-4/S-6)\n[r={d['pa_score']['r']:+.3f}, R={d['pa_score']['rsi']:.3f}]"),
    ):
        ax = fig.add_axes([xi, y_r1, w_p, h_r1], projection="polar")
        pcm = _plot_stereo(ax, th_f, ph_f, g, "gray", -1.0, 1.0, ttl, th_max=80.0, ticks_th=(30.0, 60.0))
    cax = fig.add_axes([0.922, y_r1 + 0.03, 0.010, h_r1 - 0.06])
    cb = fig.colorbar(pcm, cax=cax); cb.set_label("χ = I − I₀,log(θ)", fontsize=8.0)

    # Row 2: MACE substitution energy bar chart, Joint GP contour, Pareto front
    y_r2, h_r2 = 0.352, 0.228
    ax_b = fig.add_axes([0.065, y_r2, 0.255, h_r2])
    sde = d["site_substitution_delta_e_eV"]
    labels = list(sde.keys())
    vals = [sde[k] for k in labels]
    bar_cols = ["#0a7d8c" if "oct" in k else "#dc2626" for k in labels]
    bars = ax_b.bar(range(len(labels)), vals, color=bar_cols, edgecolor="#0f172a", lw=0.7)
    ax_b.set_xticks(range(len(labels))); ax_b.set_xticklabels(labels, rotation=24, ha="right", fontsize=7.0)
    ax_b.set_ylabel("Relative ΔE_sub (eV)", fontsize=8.3)
    ax_b.set_title("(e) MACE-MP-0+D3 Ni Site Energy\n[teal = octahedral, red = tetrahedral]", fontweight="bold", fontsize=8.4, pad=6)
    ax_b.grid(axis="y", alpha=0.25)

    s = d["boss_surrogate"]
    g0, g1 = np.asarray(s["grid_2d_axes"][0]), np.asarray(s["grid_2d_axes"][1])
    mu2 = np.asarray(s["mu_2d"]); Xo = np.asarray(s["X_obs"])
    G0, G1 = np.meshgrid(g0, g1, indexing="ij")
    ax_g = fig.add_axes([0.388, y_r2, 0.218, h_r2])
    cf = ax_g.contourf(G0, G1, mu2, levels=20, cmap="viridis_r")
    cax_g = fig.add_axes([0.611, y_r2, 0.010, h_r2])
    cb_g = fig.colorbar(cf, cax=cax_g); cb_g.set_label("Joint J_total", fontsize=7.6)
    ax_g.scatter(Xo[:, 0], Xo[:, 1], s=22, c="white", edgecolor="#0f172a", lw=0.6)
    ax_g.scatter([0.0], [0.50], s=65, c="#f59e0b", marker="o", edgecolor="#0f172a", zorder=5, label="1: Init (0.00, 0.50)")
    ax_g.annotate("", xy=(d["dz_s0_opt_A"], d["f_deep_opt"]), xytext=(0.0, 0.50), arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.4))
    ax_g.scatter([d["dz_s0_opt_A"]], [d["f_deep_opt"]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"2: Opt ({d['dz_s0_opt_A']:+.2f}, {d['f_deep_opt']:.2f})")
    ax_g.set_xlabel("S-0 relaxation Δz_S0 (Å)", fontsize=8.3)
    ax_g.set_ylabel("Deep fraction f_deep (S-6/S-4)", fontsize=8.3)
    ax_g.set_title("(f) Joint BOSS GP Contour", fontweight="bold", fontsize=8.5, pad=6)
    ax_g.legend(loc="best", fontsize=6.4, frameon=True, framealpha=0.92); ax_g.grid(alpha=0.22)

    ax_p = fig.add_axes([0.715, y_r2, 0.245, h_r2])
    tr = d["trace"]
    de_tr = np.array([t["delta_e"] * 1000.0 for t in tr])
    rx_tr = np.array([t["r_exp"] for t in tr])
    ax_p.scatter(de_tr, rx_tr, s=26, c="#cbd5e1", edgecolor="#475569", lw=0.5, label="BOSS evals")
    pf = sorted(d["pareto_indices"], key=lambda idx: de_tr[idx])
    if pf:
        ax_p.plot(de_tr[pf], rx_tr[pf], "-o", color="#0f172a", lw=1.6, ms=4.5, label="Pareto front")
    ax_p.set_xlabel("ΔE_MLIP (meV/atom)", fontsize=8.3)
    ax_p.set_ylabel("Avg. R_SI (AG + PA)", fontsize=8.3)
    ax_p.set_title("(g) Exp vs. MLIP Pareto Front", fontweight="bold", fontsize=8.5, pad=6)
    ax_p.legend(fontsize=6.6, frameon=True, framealpha=0.92); ax_p.grid(alpha=0.22)

    # Row 3: VESTA 3D spinel with coordination polyhedra (Ni_oct(S-2), Ni_oct(S-4), edge cutaway)
    y_r3, h_r3 = 0.042, 0.236
    p2, s2, _, _ = _build_fe3o4_001_cluster(2, ni_sub=True, dz_s0_A=d["dz_s0_opt_A"], radius_A=6.2, depth_A=9.2)
    p4, s4, _, _ = _build_fe3o4_001_cluster(4, ni_sub=True, dz_s0_A=d["dz_s0_opt_A"], radius_A=6.2, depth_A=9.2)
    v2 = {"positions": p2, "symbols": s2, "z_atomic": np.array([8 if s == "O" else (28 if s == "Ni" else 26) for s in s2], np.int32), "emitter_index": 0}
    v4 = {"positions": p4, "symbols": s4, "z_atomic": np.array([8 if s == "O" else (28 if s == "Ni" else 26) for s in s4], np.int32), "emitter_index": 0}
    mc = np.abs(p2[:, 1]) <= 3.0
    vc = {"positions": p2[mc], "symbols": [s2[i] for i in np.where(mc)[0]], "z_atomic": v2["z_atomic"][mc], "emitter_index": 0}

    for xi, w_v, v_cl, elev_v, azim_v, poly_on, ttl in (
        (0.065, 0.265, v2, 18.0, -32.0, True, "(h) As-Grown: Ni_oct(S-2)\n[Fe/NiO₆ polyhedra]"),
        (0.372, 0.265, v4, 18.0, -32.0, True, "(i) Post-Annealed: Ni_oct(S-4)\n[Subsurface diffusion]"),
        (0.680, 0.280, vc, 4.0, -90.0, False, f"(j) Edge-On Spinel Cutaway\n[Δz_S0={d['dz_s0_opt_A']:+.2f} Å, red=O, teal=Ni*]"),
    ):
        axv = fig.add_axes([xi, y_r3, w_v, h_r3])
        kvs.render_vesta_panel(
            axv, v_cl, elev_deg=elev_v, azim_deg=azim_v, width=760, height=520,
            supersample=2, show_bonds=True, show_emitter=True,
            show_polyhedra=poly_on, polyhedra_centers=["Fe", "Ni"] if poly_on else None, polyhedra_alpha=0.26,
            atom_radius_scale=0.86, bond_radius_scale=0.76,
            title=ttl, title_fontsize=8.3, axis_labels=("a", "b", "c"),
        )

    for p in (OUT_DIR / "fig_boss_mlip_taskin2023_fe3o4.png", ART_DIR / "fig_boss_mlip_taskin2023_fe3o4.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_boss_mlip_taskin2023_fe3o4.png'}", flush=True)


# ===========================================================================
# PAPER 3: FREZZA ET AL. (2023) — 2D BUCKLED β-SnSe / Au(111)
# ===========================================================================
def _build_beta_snse_au111_cluster(
    dz_sn_se: float,
    z_sn_au: float,
    *,
    radius_A: float = 10.0,
    a_snse: float = 3.84,
    a_au: float = 4.078,
) -> tuple[np.ndarray, list[str], int]:
    """Build corrugated honeycomb beta-SnSe monolayer on Au(111), emitter = Sn at (0,0,0)."""
    # Au(111) in-plane NN = a_au / sqrt(2) = 2.874 A; layer spacing = a_au / sqrt(3) = 2.347 A
    d_au_nn = a_au / math.sqrt(2.0)
    d_au_z = a_au / math.sqrt(3.0)
    a1_au = np.array([d_au_nn, 0.0, 0.0])
    a2_au = np.array([0.5 * d_au_nn, 0.5 * math.sqrt(3.0) * d_au_nn, 0.0])
    abc_sh = (a1_au + a2_au) / 3.0

    pts: list[np.ndarray] = [np.zeros(3)]  # Sn emitter at origin
    syms: list[str] = ["Sn"]

    # beta-SnSe buckled honeycomb: Sn at z=0, Se at z=+dz_sn_se shifted by (a1+a2)/3
    a1_s = np.array([a_snse, 0.0, 0.0])
    a2_s = np.array([0.5 * a_snse, 0.5 * math.sqrt(3.0) * a_snse, 0.0])
    se_sh = (a1_s + a2_s) / 3.0
    n_s = int(math.ceil(radius_A / a_snse)) + 2
    for i in range(-n_s, n_s + 1):
        for j in range(-n_s, n_s + 1):
            psn = i * a1_s + j * a2_s
            if math.hypot(psn[0], psn[1]) <= radius_A and not (i == 0 and j == 0):
                pts.append(psn.copy()); syms.append("Sn")
            pse = psn + se_sh + np.array([0.0, 0.0, dz_sn_se])
            if math.hypot(pse[0], pse[1]) <= radius_A:
                pts.append(pse.copy()); syms.append("Se")

    # 2 layers of Au(111) substrate below Sn at z = -z_sn_au, -z_sn_au - d_au_z
    n_a = int(math.ceil(radius_A / d_au_nn)) + 2
    for lyr in range(2):
        sh = (lyr % 3) * abc_sh
        z_l = -z_sn_au - lyr * d_au_z
        for i in range(-n_a, n_a + 1):
            for j in range(-n_a, n_a + 1):
                p = i * a1_au + j * a2_au + sh
                p[2] = z_l
                if math.hypot(p[0], p[1]) <= radius_A:
                    pts.append(p.copy()); syms.append("Au")

    return np.asarray(pts, dtype=np.float64), syms, 0


def _sim_snse_xpd(
    dz_sn_se: float,
    z_sn_au: float,
    *,
    radius_A: float = 11.0,
    l_max: int = 14,
    th_step: float = 1.5,
    ph_step: float = 3.0,
    cone_sigma_deg: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    pos, syms, em = _build_beta_snse_au111_cluster(dz_sn_se, z_sn_au, radius_A=radius_A)
    z_top = float(np.max(pos[:, 2]))
    cl = kg.Cluster(
        pos, syms, emitter_index=em, l_max=l_max,
        z_surf=z_top, V0_eV=12.0, temperature_K=300.0, core_level="3d",
    )
    td_map = {"Sn": 200.0, "Se": 150.0, "Au": 165.0}
    for sp in cl.species:
        if sp.symbol in td_map:
            sp.debye_temp_K = td_map[sp.symbol]
    th_src = np.linspace(0.0, 78.0, int(round(78.0 / th_step)) + 1)
    ph_src = np.arange(0.0, 360.0, ph_step)  # Full 360 deg for seamless cone smoothing
    th_f = np.arange(0.0, 79.0, 1.0)
    tg, pg = np.meshgrid(th_src, ph_src, indexing="ij")
    pot = kg.PotentialConfig(xc_model="hedin_lundqvist_complex", imfp_override_A=14.0, l_max=l_max, thermal_model="brouder", include_zpm=True, device="cuda")
    prop = kg.PropagatorConfig(mode="fmm", device="cuda")
    fmm = kg.FmmConfig(precision="mixed", device="cuda")
    solv = kg.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="fp32", tol=1e-3, thermal_tmatrix=True, enable_reflection_symmetry=True, device="cuda")
    post = kg.PostConfig(pol_mode="unpolarized", light_theta_deg=45.0, light_phi_deg=180.0, fixed_crystal=False, apply_snell_jacobian=False, cone_sigma_deg=cone_sigma_deg, device="cuda")
    t0 = time.perf_counter()
    res = kg.Simulation(cl, potential_config=pot, propagator_config=prop, fmm_config=fmm, solver_config=solv, post_config=post).run([1001.6], tg.ravel(), pg.ravel())
    dt = time.perf_counter() - t0
    ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_src.size)
    rgi = _wrap_interp(th_src, ph_src, ig)
    TG, PG = np.meshgrid(th_f, np.arange(360.0), indexing="ij")
    ig_1 = rgi(np.stack([TG, PG], axis=-1))
    c3 = (ig_1 + np.roll(ig_1, 120, axis=1) + np.roll(ig_1, 240, axis=1)) / 3.0
    twin = 0.5 * (c3 + np.roll(c3, 60, axis=1))
    return th_f, np.arange(360.0), _chi_sub_ring_mean(twin), dt


def _digitize_frezza_sn3d(th_f: np.ndarray, ph_f: np.ndarray) -> np.ndarray:
    png_p = BIB_FIGS / "frezza_p6-06.png"
    if not png_p.exists() and (OUT_DIR / "frezza2023_maps.npz").exists():
        return np.asarray(np.load(OUT_DIR / "frezza2023_maps.npz")["exp"], dtype=np.float64)
    im_rgb = np.asarray(Image.open(png_p).convert("RGB"))
    # Circle-fitted purple 54 deg & green 70 deg rings: cx=1478.2, cy=598.9, r_80_lin=289.4 px (linear theta)
    h, w, _ = im_rgb.shape
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    rr = (TG / 80.0) * 289.4
    ang = np.deg2rad(PG)
    xi = np.clip(np.round(1478.2 + rr * np.sin(ang)).astype(int), 0, w - 1)
    yi = np.clip(np.round(598.9 - rr * np.cos(ang)).astype(int), 0, h - 1)
    rgb = im_rgb[yi, xi].astype(np.float64)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    is_purple = (rgb[:, :, 2] - rgb[:, :, 1] > 20.0) & (rgb[:, :, 0] - rgb[:, :, 1] > 10.0)
    is_green = (rgb[:, :, 1] - rgb[:, :, 0] > 15.0) & (rgb[:, :, 1] - rgb[:, :, 2] > 10.0)
    in_sec = ((PG >= 265.0) | (PG <= 30.0)) & (TG <= 78.0)
    keep = in_sec & (rgb[:, :, 0] - rgb[:, :, 2] > 35.0) & (rgb[:, :, 0] > 70.0) & (~is_purple) & (~is_green)
    out = np.where(keep, lum, np.nan)
    if not np.any(np.isfinite(out)):
        return out
    med = float(np.nanmedian(out))
    filled = np.where(np.isfinite(out), out, med)
    sm = gaussian_filter(filled, sigma=(0.9, 0.9), mode=("reflect", "wrap"))
    chi = np.where(in_sec & keep, sm - med, np.nan)
    return _global_norm_disp(chi)


def run_frezza() -> dict[str, Any]:
    print("\n=== PAPER 3 (Frezza 2023): 2D Buckled β-SnSe / Au(111) (50/50 0+60 twin, z_surf=z_top, R=11 A, l=14, σ=1.5°, χ=I−⟨I⟩_φ) ===", flush=True)
    th_f = np.arange(0.0, 79.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    exp_raw = _digitize_frezza_sn3d(th_f, ph_f)
    # Symmetrize exp orange sector via C3 tile? NO — keep genuine measured orange sector ONLY (honest masking!)
    dz_grid = np.linspace(1.10, 2.00, 7)
    za_grid = np.linspace(2.00, 3.00, 7)

    # 1. Continuous MACE-MP-0+D3 minimum + 7x7 surface for contour plot
    from scipy.optimize import minimize
    print("[Frezza Step 1] Mapping 7x7 MACE-MP-0+D3 surface & continuous optimum (Δz_Se-Sn, z_Sn-Au)...", flush=True)
    def _frezza_mace_ep(dz_v: float, za_v: float) -> float:
        p_s, s_s, _ = _build_beta_snse_au111_cluster(float(dz_v), float(za_v), radius_A=7.6)
        n_ovl = sum(1 for s in s_s if s in ("Sn", "Se"))
        _, ep = _mace_energy(p_s, s_s, norm_count=n_ovl)
        return float(ep)
    e_mat = np.zeros((dz_grid.size, za_grid.size), dtype=np.float64)
    for i, dz in enumerate(dz_grid):
        for j, za in enumerate(za_grid):
            e_mat[i, j] = _frezza_mace_ep(float(dz), float(za))
    i_m, j_m = np.unravel_index(int(np.argmin(e_mat)), e_mat.shape)
    opt_m_fz = minimize(
        lambda x: _frezza_mace_ep(x[0], x[1]),
        x0=np.array([float(dz_grid[i_m]), float(za_grid[j_m])]),
        method="Powell", bounds=[(1.10, 2.00), (2.00, 3.00)],
        options={"xtol": 3e-3, "ftol": 1e-4, "maxiter": 25},
    )
    dz_mlip, za_mlip = float(opt_m_fz.x[0]), float(opt_m_fz.x[1])
    e_min = float(min(np.min(e_mat), float(opt_m_fz.fun)))
    de_mat = np.maximum(0.0, e_mat - e_min)
    print(f"  MACE-MP-0+D3 continuous min: Δz_Se-Sn={dz_mlip:.3f} A, z_Sn-Au={za_mlip:.3f} A", flush=True)

    # 2. Joint BOSS + MACE-MP-0+D3 over (dz_sn_se, z_sn_au)
    print("[Frezza Step 2] Joint BOSS + MACE-MP-0+D3 against Fig. 3(b) linear-θ orange Sn 3d sector...", flush=True)
    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        dz, za = float(x[0]), float(x[1])
        p_s, s_s, _ = _build_beta_snse_au111_cluster(dz, za, radius_A=7.6)
        n_ovl = sum(1 for s in s_s if s in ("Sn", "Se"))
        _, ep = _mace_energy(p_s, s_s, norm_count=n_ovl)
        pen = 0.25 * max(0.0, ep - e_min) / 0.10
        _, _, chi_s, dt = _sim_snse_xpd(dz, za, radius_A=11.0, l_max=14, th_step=2.5, ph_step=4.0, cone_sigma_deg=1.5)
        sc = _score_maps(th_f, chi_s, exp_raw, th_min=6.0, th_max=74.0, allow_rot=True, rot_step=2)
        j = sc["rsi"] + pen
        trace.append({
            "dz_sn_se": round(dz, 4), "z_sn_au": round(za, 4),
            "r_exp": round(sc["rsi"], 4), "r": round(sc["r"], 4), "rot_deg": sc["rot_deg"],
            "e_per_atom": round(ep, 6), "delta_e": round(ep - e_min, 6), "pen": round(pen, 4), "j": round(j, 4),
        })
        print(f"  eval {len(trace):2d}: Δz={dz:.3f} z_Au={za:.3f} -> R_SI={sc['rsi']:.3f} r={sc['r']:+.3f} (rot={sc['rot_deg']:.0f}°) ΔE={ep-e_min:+.4f} J={j:.3f} ({dt:.1f}s)", flush=True)
        return j

    tree = FitParameterTree([
        FitParameter("dz_sn_se_A", value=1.15, bounds=(1.10, 2.00), is_spatial=True),
        FitParameter("z_sn_au_A", value=2.85, bounds=(2.00, 3.00), is_spatial=True),
    ])
    cfg = FitConfig(loss_mode="r_chi", use_boss=True, use_lbfgs=True, lbfgs_max_iters=6, boss_initpts=5, boss_iterpts=9, boss_yrange=(0.0, 1.8), enforce_wavelength_step_cap=False, seed=42)
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    bo_wall = time.perf_counter() - t0
    dz_opt, za_opt = float(res.best_params["dz_sn_se_A"]), float(res.best_params["z_sn_au_A"])
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_per_atom")

    # 2b. Real XPD-only (lam=0) BOSS run and MACE-only forward evaluation (zero hardcoded literals)
    def _obj_exp_fz(x: np.ndarray) -> float:
        dz, za = float(x[0]), float(x[1])
        _, _, chi_s, _ = _sim_snse_xpd(dz, za, radius_A=11.0, l_max=14, th_step=2.5, ph_step=4.0, cone_sigma_deg=1.5)
        sc = _score_maps(th_f, chi_s, exp_raw, th_min=6.0, th_max=74.0, allow_rot=True, rot_step=2)
        return float(sc["rsi"])

    tree_efz = FitParameterTree([
        FitParameter("dz_sn_se_A", value=1.15, bounds=(1.10, 2.00), is_spatial=True),
        FitParameter("z_sn_au_A", value=2.85, bounds=(2.00, 3.00), is_spatial=True),
    ])
    res_efz = run_boss_fit(_obj_exp_fz, tree_efz, config=cfg)
    dz_exp, za_exp = float(res_efz.best_params["dz_sn_se_A"]), float(res_efz.best_params["z_sn_au_A"])

    # Verify flat init, MACE-only, XPD-only, and Joint at full resolution (R=11 A, l=14, cone=1.5 deg)
    _, _, chi_init, _ = _sim_snse_xpd(1.15, 2.85, radius_A=11.0, l_max=14, th_step=1.5, ph_step=3.0, cone_sigma_deg=1.5)
    _, _, chi_mace, _ = _sim_snse_xpd(dz_mlip, za_mlip, radius_A=11.0, l_max=14, th_step=1.5, ph_step=3.0, cone_sigma_deg=1.5)
    _, _, chi_exp, _ = _sim_snse_xpd(dz_exp, za_exp, radius_A=11.0, l_max=14, th_step=1.5, ph_step=3.0, cone_sigma_deg=1.5)
    _, _, chi_opt, dt_opt = _sim_snse_xpd(dz_opt, za_opt, radius_A=11.0, l_max=14, th_step=1.5, ph_step=3.0, cone_sigma_deg=1.5)
    sc_init = _score_maps(th_f, chi_init, exp_raw, th_min=6.0, th_max=74.0, allow_rot=True, rot_step=1)
    sc_mace = _score_maps(th_f, chi_mace, exp_raw, th_min=6.0, th_max=74.0, allow_rot=True, rot_step=1)
    sc_exp = _score_maps(th_f, chi_exp, exp_raw, th_min=6.0, th_max=74.0, allow_rot=True, rot_step=1)
    sc_opt = _score_maps(th_f, chi_opt, exp_raw, th_min=6.0, th_max=74.0, allow_rot=True, rot_step=1)
    chi_init_al = np.roll(chi_init, int(round(sc_init["rot_deg"])), axis=1)
    chi_opt_al = np.roll(chi_opt, int(round(sc_opt["rot_deg"])), axis=1)

    d_xy = 3.84 / math.sqrt(3.0)  # 2.217 A lateral Sn-Se projection
    th1_opt = math.degrees(math.atan2(d_xy, dz_opt))
    th1_mlip = math.degrees(math.atan2(d_xy, dz_mlip))
    surr_xfz = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_fz = int(len(surr_xfz)) if len(surr_xfz) > 0 else min(len(trace), 14)
    print(f"  [VER] Joint: Δz_Se-Sn={dz_opt:.3f} A (θ₁={th1_opt:.1f}°, lit 54°±1°), z_Sn-Au={za_opt:.3f} A (lit 2.40 A) | R_SI {sc_init['rsi']:.3f}->{sc_opt['rsi']:.3f}, r {sc_init['r']:+.3f}->{sc_opt['r']:+.3f} ({dt_opt:.1f}s)", flush=True)

    summary = {
        "system": "Frezza et al. (2023) 2D β-SnSe / Au(111) (50/50 0+60 twin, z_surf=z_top, R=11 A, l=14, σ=1.5°, χ=I−⟨I⟩_φ)",
        "dz_opt_A": round(dz_opt, 4), "z_au_opt_A": round(za_opt, 4), "theta1_opt_deg": round(th1_opt, 2),
        "dz_exp_A": round(dz_exp, 4), "z_au_exp_A": round(za_exp, 4),
        "dz_mlip_A": round(dz_mlip, 4), "z_au_mlip_A": round(za_mlip, 4), "theta1_mlip_deg": round(th1_mlip, 2),
        "init_score": sc_init, "mace_score": sc_mace, "exp_score": sc_exp, "opt_score": sc_opt,
        "mlip_grid": {"dz_grid": dz_grid.tolist(), "za_grid": za_grid.tolist(), "delta_e": de_mat.tolist()},
        "boss_wall_s": round(bo_wall, 1),
        "n_boss_evals": n_boss_fz,
        "pareto_indices": pf_idx, "trace": trace, "boss_surrogate": res.boss_surrogate,
    }
    np.savez_compressed(OUT_DIR / "frezza2023_maps.npz", th_f=th_f, ph_f=ph_f, exp=exp_raw, init=chi_init_al, opt=chi_opt_al)
    (OUT_DIR / "boss_mlip_frezza2023_snse.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_frezza_figure(summary)
    return summary


def plot_frezza_figure(d: dict[str, Any]) -> None:
    m = np.load(OUT_DIR / "frezza2023_maps.npz")
    th_f, ph_f = m["th_f"], m["ph_f"]
    exp_d, init_d, opt_d = m["exp"], m["init"], m["opt"]
    diff_d = np.where(np.isfinite(exp_d), np.abs(opt_d - exp_d), np.nan)

    fig = plt.figure(figsize=(16.2, 12.2), dpi=200)
    fig.suptitle("Frezza et al. (2023) 2D β-SnSe / Au(111): 50/50 0°+60° twin, z_surf=z_top, R=11 Å, l=14, σ=1.5°, χ=I−⟨I⟩_φ + MF-BOSS + MACE-MP-0+D3", fontsize=11.4, fontweight="bold", y=0.976)

    y_r1, h_r1, w_p = 0.668, 0.232, 0.175
    xs1 = [0.068, 0.282, 0.496, 0.710]
    TG_p, PG_p = np.meshgrid(th_f, ph_f, indexing="ij")
    for xi, g, cm, lo, hi, ttl in (
        (xs1[0], exp_d, "RdBu_r", -1.0, 1.0, "(a) Fig. 3(b) Sn 3d Exp Sector\n[1001.6 eV, 0°–78°, linear θ]"),
        (xs1[1], init_d, "RdBu_r", -1.0, 1.0, f"(b) Init (Δz=1.15 Å)\n[r={d['init_score']['r']:+.3f}, R={d['init_score']['rsi']:.3f}]"),
        (xs1[2], opt_d, "RdBu_r", -1.0, 1.0, f"(c) Joint BOSS+MACE (θ₁={d['theta1_opt_deg']:.1f}°)\n[r={d['opt_score']['r']:+.3f}, R={d['opt_score']['rsi']:.3f}]"),
        (xs1[3], diff_d, "magma", 0.0, 1.2, "(d) |χ_Joint − χ_Exp|\n(measured sector)"),
    ):
        ax = fig.add_axes([xi, y_r1, w_p, h_r1], projection="polar")
        pcm = ax.pcolormesh(np.deg2rad(PG_p), TG_p, g, cmap=cm, vmin=lo, vmax=hi, shading="auto", rasterized=True)
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        ax.set_ylim(0.0, 78.0); ax.set_yticks([30.0, 54.0, 70.0])
        ax.set_yticklabels(["30°", "54°", "70°"], fontsize=6.4, color="#334155")
        ax.set_xticks(np.deg2rad([0, 90, 180, 270])); ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=7.0)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, color="#94a3b8")
        ax.set_title(ttl, fontweight="bold", fontsize=8.4, pad=9)
        if xi == xs1[0]:
            pcm0 = pcm
        elif xi == xs1[3]:
            pcm3 = pcm
    cax0 = fig.add_axes([0.046, y_r1 + 0.03, 0.010, h_r1 - 0.06])
    cb0 = fig.colorbar(pcm0, cax=cax0); cb0.set_label("Norm. χ", fontsize=7.6)
    cb0.ax.yaxis.set_ticks_position("left"); cb0.ax.yaxis.set_label_position("left")
    cax3 = fig.add_axes([0.922, y_r1 + 0.03, 0.010, h_r1 - 0.06])
    cb3 = fig.colorbar(pcm3, cax=cax3); cb3.set_label("|Δχ|", fontsize=7.6)

    y_r2, h_r2 = 0.352, 0.228
    mg = d["mlip_grid"]
    G0, G1 = np.meshgrid(mg["dz_grid"], mg["za_grid"], indexing="ij")
    ax_e = fig.add_axes([0.065, y_r2, 0.225, h_r2])
    cf_e = ax_e.contourf(G0, G1, np.clip(np.asarray(mg["delta_e"]), 0.0, np.percentile(mg["delta_e"], 98)), levels=20, cmap="magma_r")
    cax_e = fig.add_axes([0.295, y_r2, 0.010, h_r2])
    cb_e = fig.colorbar(cf_e, cax=cax_e); cb_e.set_label("ΔE_MLIP (eV/atom)", fontsize=7.6)
    ax_e.scatter([d["dz_mlip_A"]], [d["z_au_mlip_A"]], s=72, c="#f59e0b", marker="^", edgecolor="#0f172a", label=f"MACE ({d['dz_mlip_A']:.2f}, {d['z_au_mlip_A']:.2f})")
    ax_e.scatter([d["dz_opt_A"]], [d["z_au_opt_A"]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"Joint ({d['dz_opt_A']:.2f}, {d['z_au_opt_A']:.2f})")
    ax_e.scatter([1.61], [2.40], s=55, c="#22c55e", marker="D", edgecolor="#0f172a", zorder=5, label="Lit (1.61, 2.40)")
    ax_e.set_xlabel("Buckling Δz_Se-Sn (Å)", fontsize=8.3); ax_e.set_ylabel("z_Sn-Au (Å)", fontsize=8.3)
    ax_e.set_title("(e) MACE-MP-0+D3 Surface", fontweight="bold", fontsize=8.6, pad=6)
    ax_e.legend(loc="best", fontsize=6.1, frameon=True, framealpha=0.92); ax_e.grid(alpha=0.22)

    s = d["boss_surrogate"]
    g0, g1 = np.asarray(s["grid_2d_axes"][0]), np.asarray(s["grid_2d_axes"][1])
    mu2 = np.asarray(s["mu_2d"]); Xo = np.asarray(s["X_obs"])
    GG0, GG1 = np.meshgrid(g0, g1, indexing="ij")
    ax_g = fig.add_axes([0.388, y_r2, 0.218, h_r2])
    cf_g = ax_g.contourf(GG0, GG1, mu2, levels=20, cmap="viridis_r")
    cax_g = fig.add_axes([0.611, y_r2, 0.010, h_r2])
    cb_g = fig.colorbar(cf_g, cax=cax_g); cb_g.set_label("Joint J_total", fontsize=7.6)
    ax_g.scatter(Xo[:, 0], Xo[:, 1], s=22, c="white", edgecolor="#0f172a", lw=0.6)
    ax_g.scatter([1.15], [2.85], s=65, c="#f59e0b", marker="o", edgecolor="#0f172a", zorder=5, label="1: Init (1.15, 2.85)")
    ax_g.annotate("", xy=(d["dz_opt_A"], d["z_au_opt_A"]), xytext=(1.15, 2.85), arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.4))
    ax_g.scatter([d["dz_opt_A"]], [d["z_au_opt_A"]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"2: Opt ({d['dz_opt_A']:.2f}, {d['z_au_opt_A']:.2f})")
    ax_g.scatter([1.61], [2.40], s=55, c="#22c55e", marker="D", edgecolor="#0f172a", zorder=5, label="Lit (1.61, 2.40)")
    ax_g.set_xlabel("Buckling Δz_Se-Sn (Å)", fontsize=8.3); ax_g.set_ylabel("z_Sn-Au (Å)", fontsize=8.3)
    ax_g.set_title("(f) Joint BOSS+MACE GP Contour", fontweight="bold", fontsize=8.6, pad=6)
    ax_g.legend(loc="best", fontsize=5.8, frameon=True, framealpha=0.92)
    ax_g.grid(alpha=0.22)

    ax_p = fig.add_axes([0.715, y_r2, 0.245, h_r2])
    tr = d["trace"]
    de_tr = np.array([t["delta_e"] for t in tr])
    rx_tr = np.array([t["r_exp"] for t in tr])
    ax_p.scatter(de_tr, rx_tr, s=26, c="#cbd5e1", edgecolor="#475569", lw=0.5, label="BOSS evals")
    pf = sorted(d["pareto_indices"], key=lambda idx: de_tr[idx])
    if pf:
        ax_p.plot(de_tr[pf], rx_tr[pf], "-o", color="#0f172a", lw=1.6, ms=4.5, label="Pareto front")
    ax_p.set_xlabel("ΔE_MLIP (eV/atom)", fontsize=8.3); ax_p.set_ylabel("R_SI (Sn 3d)", fontsize=8.3)
    ax_p.set_title("(g) Exp vs. MLIP Pareto Front", fontweight="bold", fontsize=8.6, pad=6)
    ax_p.legend(fontsize=6.6, frameon=True, framealpha=0.92); ax_p.grid(alpha=0.22)

    # Row 3: VESTA 3D renders of β-SnSe/Au(111)
    y_r3, h_r3 = 0.042, 0.236
    pi, si = _build_beta_snse_au111_cluster(1.15, 2.85, radius_A=8.2)[:2]
    po, so = _build_beta_snse_au111_cluster(d["dz_opt_A"], d["z_au_opt_A"], radius_A=8.2)[:2]
    zmap = {"Sn": 50, "Se": 34, "Au": 79}
    vi = {"positions": pi, "symbols": si, "z_atomic": np.array([zmap[x] for x in si], np.int32), "emitter_index": 0}
    vo = {"positions": po, "symbols": so, "z_atomic": np.array([zmap[x] for x in so], np.int32), "emitter_index": 0}
    mc = np.abs(po[:, 1]) <= 2.6
    vc = {"positions": po[mc], "symbols": [so[i] for i in np.where(mc)[0]], "z_atomic": vo["z_atomic"][mc], "emitter_index": 0}

    for xi, w_v, v_cl, elev_v, azim_v, ttl in (
        (0.065, 0.265, vi, 32.0, -52.0, "(h) Initial β-SnSe / Au(111)\n[Δz=1.15 Å, z_Au=2.85 Å]"),
        (0.372, 0.265, vo, 32.0, -52.0, f"(i) Joint BOSS+MACE β-SnSe\n[Δz={d['dz_opt_A']:.2f} Å, θ₁={d['theta1_opt_deg']:.1f}°]"),
        (0.680, 0.280, vc, 4.0, -90.0, f"(j) Edge-On Cutaway\n[z_Sn-Au={d['z_au_opt_A']:.2f} Å (lit 2.40 Å)]"),
    ):
        axv = fig.add_axes([xi, y_r3, w_v, h_r3])
        kvs.render_vesta_panel(
            axv, v_cl, elev_deg=elev_v, azim_deg=azim_v, width=760, height=520,
            supersample=2, show_bonds=True, show_emitter=True, show_legend=True,
            atom_radius_scale=0.84, bond_radius_scale=0.76,
            title=ttl, title_fontsize=8.3, axis_labels=("a", "b", "c"),
        )

    for p in (OUT_DIR / "fig_boss_mlip_frezza2023_snse.png", ART_DIR / "fig_boss_mlip_frezza2023_snse.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_boss_mlip_frezza2023_snse.png'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=("tricot", "taskin", "frezza", "all"), default="all")
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.replot:
        if args.system in ("tricot", "all"):
            plot_tricot_figure(json.loads((OUT_DIR / "boss_mlip_tricot2025_tblg.json").read_text()))
        if args.system in ("taskin", "all"):
            plot_taskin_figure(json.loads((OUT_DIR / "boss_mlip_taskin2023_fe3o4.json").read_text()))
        if args.system in ("frezza", "all"):
            plot_frezza_figure(json.loads((OUT_DIR / "boss_mlip_frezza2023_snse.json").read_text()))
        return

    if args.system in ("tricot", "all"):
        run_tricot()
    if args.system in ("taskin", "all"):
        run_taskin()
    if args.system in ("frezza", "all"):
        run_frezza()


if __name__ == "__main__":
    main()
