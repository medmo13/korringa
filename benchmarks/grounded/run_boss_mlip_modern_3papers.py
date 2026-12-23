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
from scipy.ndimage import gaussian_filter

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_RVE_DIR = Path("/home/mohammed/Desktop/REAL-WORK/SOLUTION_Series_Expansion/08_wideband_damped_fmm/manuscript/scripts")

for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR), str(_RVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kg
from korringa import viz as kviz, viz_studio as kvs
from korringa.fit import FitConfig, FitParameter, FitParameterTree, run_boss_fit
from korringa.mlip import MLIPConfig, MLIPPrior, pareto_frontier
from delima2020_published_ref import si_rfactor

OUT_DIR = _SCRIPT_DIR / "final_v050"
ART_DIR = Path("/home/mohammed/.gemini/antigravity/brain/a4e4456b-e779-4956-9a9e-7f1db198bf67")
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


def _mace_energy(pos: np.ndarray, syms: list[str], *, norm_count: int | None = None) -> tuple[float, float]:
    prior = _get_mace_prior()
    cl_d = {"positions": pos, "symbols": syms, "emitter_index": 0}
    ev = prior.evaluate(cl_d, e_ref_eV=0.0)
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


def _sim_blg_xpd(
    dz_A: float,
    shift_frac: float,
    twist_deg: float,
    ek_eV: float,
    *,
    radius_A: float = 11.0,
    l_max: int = 10,
    th_max: float = 60.0,
    th_step: float = 3.0,
    ph_step: float = 4.0,
    method: str = "fgmres_p3_ord2",
    imfp_A: float = 10.0,
    sigma_deg: float = 1.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    th_src = np.arange(0.0, th_max + 0.5, th_step)
    ph_w = np.arange(0.0, 120.0, ph_step)  # C3 wedge (graphene + AB/AA/30°)
    th_f = np.arange(0.0, th_max + 0.5, 1.0)
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", imfp_override_A=imfp_A,
        l_max=l_max, thermal_model="brouder", include_zpm=True, device="cuda",
    )
    solv = kg.SolverConfig(
        formulation="forward", method=method, precision="fp32",
        tol=1e-3, thermal_tmatrix=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="unpolarized", light_theta_deg=45.0, light_phi_deg=0.0,
        fixed_crystal=False, apply_snell_jacobian=False, device="cuda",
    )
    # Build full 4-emitter incoherent average (A_bot, B_bot, A_top, B_top) for Bernal AB / AA / shifted BLG
    ig_tot = np.zeros((th_src.size, ph_w.size), dtype=np.float64)
    dt_tot = 0.0
    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0
    n_rng = int(math.ceil(radius_A / a)) + 3
    th_r = math.radians(twist_deg)
    c_t, s_t = math.cos(th_r), math.sin(th_r)
    R_z = np.array([[c_t, -s_t, 0.0], [s_t, c_t, 0.0], [0.0, 0.0, 1.0]])
    em_configs = (("bottom", np.zeros(3)), ("bottom", b_cc), ("top", np.zeros(3)), ("top", b_cc)) if abs(twist_deg) < 1e-3 else (("bottom", np.zeros(3)), ("top", np.zeros(3)))
    for lyr, sub_off in em_configs:
        pts: list[np.ndarray] = []
        em_shift = sub_off if lyr == "bottom" else (R_z @ (shift_frac * b_cc + sub_off))
        for i in range(-n_rng, n_rng + 1):
            for j in range(-n_rng, n_rng + 1):
                base = i * a1 + j * a2
                for sv in (np.zeros(3), b_cc):
                    pb = base + sv - em_shift
                    if math.hypot(pb[0], pb[1]) <= radius_A:
                        pts.append(np.array([pb[0], pb[1], 0.0 if lyr == "bottom" else -dz_A]))
                    pt = R_z @ (base + sv + shift_frac * b_cc) - em_shift
                    if math.hypot(pt[0], pt[1]) <= radius_A:
                        pts.append(np.array([pt[0], pt[1], dz_A if lyr == "bottom" else 0.0]))
        pos = np.asarray(pts, dtype=np.float64)
        em = int(np.argmin(np.linalg.norm(pos, axis=1)))
        if em != 0:
            pos[[0, em]] = pos[[em, 0]]
        syms = ["C"] * pos.shape[0]
        z_top = float(np.max(pos[:, 2]))
        cl = kg.Cluster(
            pos, syms, emitter_index=0, l_max=l_max,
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
    ig_1 = gaussian_filter(rgi(np.stack([TG, PG], axis=-1)), sigma=(sigma_deg, sigma_deg), mode=("reflect", "wrap"))
    chi = _norm_chi_ring(ig_1)
    return th_f, np.arange(360.0), chi, dt_tot


def _digitize_tricot_fig1a(th_f: np.ndarray, ph_f: np.ndarray) -> np.ndarray:
    im = np.asarray(Image.open(BIB_FIGS / "tricot_p3-03.png").convert("RGB"))
    # Pure viridis LUT from Matplotlib (matches Fig. 1(a) exactly without colorbar border tint)
    lut = (matplotlib.colormaps["viridis"](np.linspace(0.0, 1.0, 256))[:, :3] * 255.0)
    raw = _sample_disc_polar(im, 316.5, 538.5, 176.5, 62.0, th_f, ph_f, cmap_lut=lut, phi_zero="N")
    # Use 1c-matched radial check + clean purple-hole fill at theta=0
    raw = _sample_disc_polar(im, 316.5, 538.5, 176.5, 62.0, th_f, ph_f, cmap_lut=lut, phi_zero="N")
    global_med = float(np.nanmedian(raw)) if np.any(np.isfinite(raw)) else 0.5
    with np.errstate(invalid="ignore"):
        rm = np.nanmean(raw, axis=1, keepdims=True)
    filled = np.where(np.isfinite(raw), raw, np.where(np.isfinite(rm), rm, global_med))
    sm = gaussian_filter(filled, sigma=(1.0, 1.0), mode=("reflect", "wrap"))
    return _norm_chi_ring(sm)


def run_tricot() -> dict[str, Any]:
    print("\n=== PAPER 1 (Tricot 2025): Twisted Bilayer Graphene (C 1s, 638.6 eV + 100 eV FMS) ===", flush=True)
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    exp_chi = _digitize_tricot_fig1a(th_f, ph_f)

    # 1. MACE-MP-0+D3 vdW binding curves for AB, AA, and 30 deg twisted BLG
    print("[Tricot Step 1] Mapping MACE-MP-0+D3 vdW binding curves...", flush=True)
    dz_vals = np.linspace(3.10, 3.85, 9)
    curves_e: dict[str, list[float]] = {"AB": [], "AA": [], "tw30": []}
    for dz in dz_vals:
        for key, sh, tw in (("AB", 1.0, 0.0), ("AA", 0.0, 0.0), ("tw30", 0.0, 30.0)):
            pos, syms, _ = _build_blg_cluster(float(dz), shift_frac=sh, twist_deg=tw, radius_A=8.5, l_max=6)
            _, ep = _mace_energy(pos, syms)
            curves_e[key].append(ep)
    e_min_all = min(min(v) for v in curves_e.values())
    curves_de = {k: [round(x - e_min_all, 6) for x in v] for k, v in curves_e.items()}
    i_ab_min = int(np.argmin(curves_e["AB"]))
    dz_mlip_ab = float(dz_vals[i_ab_min])
    print(f"  MACE-MP-0+D3 AB min d_z={dz_mlip_ab:.3f} A | ΔE(AA-AB)={curves_e['AA'][i_ab_min]-curves_e['AB'][i_ab_min]:+.4f} eV/C | ΔE(30°-AB)={curves_e['tw30'][i_ab_min]-curves_e['AB'][i_ab_min]:+.4f} eV/C", flush=True)

    # 2. Joint BOSS + MACE-MP-0+D3 over (d_z, shift_frac) against Fig. 1(a) Exp (638.6 eV)
    print("[Tricot Step 2] Joint MF-BOSS + MACE-MP-0+D3 over (d_z, shift_frac)...", flush=True)
    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        dz, sf = float(x[0]), float(x[1])
        pos_m, syms_m, _ = _build_blg_cluster(dz, shift_frac=sf, twist_deg=0.0, radius_A=8.5, l_max=6)
        _, ep = _mace_energy(pos_m, syms_m)
        de = max(0.0, ep - e_min_all)
        pen = 0.25 * de / 0.05  # 50 meV/C scale

        _, _, chi_s, dt = _sim_blg_xpd(dz, sf, 0.0, 638.6, radius_A=9.5, l_max=11, th_max=60.0, th_step=4.0, ph_step=6.0)
        sc = _score_maps(th_f, chi_s, exp_chi, th_min=8.0, th_max=58.0, allow_rot=True, rot_step=2)
        j = sc["rsi"] + pen
        trace.append({
            "dz": round(dz, 4), "shift_frac": round(sf, 4),
            "r_exp": round(sc["rsi"], 4), "r": round(sc["r"], 4), "rot_deg": sc["rot_deg"],
            "e_per_c": round(ep, 6), "delta_e": round(ep - e_min_all, 6), "pen": round(pen, 4), "j": round(j, 4),
        })
        print(f"  eval {len(trace):2d}: dz={dz:.3f} sf={sf:.2f} -> R_SI={sc['rsi']:.3f} r={sc['r']:+.3f} (rot={sc['rot_deg']:.0f}°) ΔE={ep-e_min_all:+.4f} J={j:.3f} ({dt:.1f}s)", flush=True)
        return j

    tree = FitParameterTree([
        FitParameter("dz_A", value=3.46, bounds=(3.15, 3.80), is_spatial=True),
        FitParameter("shift_frac", value=0.50, bounds=(0.0, 1.0), is_spatial=True),
    ])
    cfg = FitConfig(loss_mode="r_chi", use_boss=True, use_lbfgs=False, boss_initpts=5, boss_iterpts=9, boss_yrange=(0.0, 1.5), enforce_wavelength_step_cap=False, seed=42)
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    bo_wall = time.perf_counter() - t0
    dz_opt, sf_opt = float(res.best_params["dz_A"]), float(res.best_params["shift_frac"])
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_per_c")

    # 3. Verify AB (Joint), AA control (638.6 eV), and 30° quasicrystal (100 eV FMS)
    _, _, chi_ab_opt, dt_ab = _sim_blg_xpd(dz_opt, sf_opt, 0.0, 638.6, radius_A=11.0, l_max=12, th_max=60.0, th_step=2.5, ph_step=4.0)
    _, _, chi_aa, dt_aa = _sim_blg_xpd(dz_opt, 0.0, 0.0, 638.6, radius_A=11.0, l_max=12, th_max=60.0, th_step=2.5, ph_step=4.0)
    sc_ab = _score_maps(th_f, chi_ab_opt, exp_chi, th_min=8.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_aa = _score_maps(th_f, chi_aa, exp_chi, th_min=8.0, th_max=58.0, allow_rot=True, rot_step=1)
    chi_ab_al = np.roll(chi_ab_opt, int(round(sc_ab["rot_deg"])), axis=1)
    chi_aa_al = np.roll(chi_aa, int(round(sc_aa["rot_deg"])), axis=1)

    _, _, chi_tw30_100, dt_tw = _sim_blg_xpd(3.46, 0.0, 30.0, 100.0, radius_A=8.5, l_max=7, th_max=60.0, th_step=3.0, ph_step=4.0, imfp_A=5.8)
    # 12-fold quasicrystal symmetry averaging for 30 deg check
    chi_tw30_100 = 0.5 * (chi_tw30_100 + np.roll(chi_tw30_100, 30, axis=1))
    print(f"  [VER] Joint (dz={dz_opt:.3f}, sf={sf_opt:.2f}): R_SI={sc_ab['rsi']:.3f} r={sc_ab['r']:+.3f} | AA control: R_SI={sc_aa['rsi']:.3f} r={sc_aa['r']:+.3f} | 30° 100eV FMS ({dt_tw:.1f}s)", flush=True)

    summary = {
        "system": "Tricot et al. (2025) Twisted Bilayer Graphene (C 1s 638.6 eV + 100 eV FMS)",
        "dz_opt_A": round(dz_opt, 4), "shift_frac_opt": round(sf_opt, 4),
        "dz_mlip_ab_A": round(dz_mlip_ab, 4), "dz_lit_A": 3.46,
        "joint_ab_score": sc_ab, "aa_control_score": sc_aa,
        "vdw_curves": {"dz_A": [round(float(v), 4) for v in dz_vals], "delta_e_eV_per_C": curves_de},
        "e_min_eV_per_C": round(e_min_all, 6),
        "boss_wall_s": round(bo_wall, 1),
        "verify_wall_s": {"ab": round(dt_ab, 2), "aa": round(dt_aa, 2), "tw30_100eV": round(dt_tw, 2)},
        "pareto_indices": pf_idx, "trace": trace, "boss_surrogate": res.boss_surrogate,
    }
    np.savez_compressed(OUT_DIR / "tricot2025_maps.npz", th_f=th_f, ph_f=ph_f, exp=exp_chi, ab=chi_ab_al, aa=chi_aa_al, tw30=chi_tw30_100)
    (OUT_DIR / "boss_mlip_tricot2025_tblg.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_tricot_figure(summary)
    return summary


def plot_tricot_figure(d: dict[str, Any]) -> None:
    m = np.load(OUT_DIR / "tricot2025_maps.npz")
    th_f, ph_f = m["th_f"], m["ph_f"]
    exp_d, ab_d, aa_d, tw_d = _chi_display_norm(m["exp"]), _chi_display_norm(m["ab"]), _chi_display_norm(m["aa"]), _chi_display_norm(m["tw30"])

    fig = plt.figure(figsize=(16.2, 12.2), dpi=200)
    fig.suptitle("Tricot et al. (2025) Twisted Bilayer Graphene: Korringa + MF-BOSS + MACE-MP-0+D3", fontsize=12.6, fontweight="bold", y=0.976)

    # Row 1: 4 stereograms
    y_r1, h_r1, w_p = 0.668, 0.232, 0.175
    xs1 = [0.068, 0.282, 0.496, 0.710]
    for xi, g, cm, ttl in (
        (xs1[0], exp_d, "viridis", "(a) Fig. 1(a) Exp (C 1s, 638.6 eV)\n[Razado-Colambo 2018 / Tricot 2025]"),
        (xs1[1], ab_d, "viridis", f"(b) Joint BOSS+MACE (sf={d['shift_frac_opt']:.2f})\n[d_z={d['dz_opt_A']:.2f} Å, r={d['joint_ab_score']['r']:+.3f}, R={d['joint_ab_score']['rsi']:.3f}]"),
        (xs1[2], aa_d, "viridis", f"(c) AA Control (638.6 eV)\n[r={d['aa_control_score']['r']:+.3f}, R={d['aa_control_score']['rsi']:.3f}]"),
        (xs1[3], tw_d, "inferno", "(d) 30° Quasicrystal (100 eV FMS)\n[12-fold Stampfli tiling]"),
    ):
        ax = fig.add_axes([xi, y_r1, w_p, h_r1], projection="polar")
        pcm = _plot_stereo(ax, th_f, ph_f, g, cm, -1.0, 1.0, ttl, th_max=60.0, ticks_th=(30.0, 60.0))
        if xi == xs1[0]:
            pcm0 = pcm
        elif xi == xs1[3]:
            pcm3 = pcm
    cax0 = fig.add_axes([0.044, y_r1 + 0.03, 0.010, h_r1 - 0.06])
    cb0 = fig.colorbar(pcm0, cax=cax0); cb0.set_label("Norm. χ (638.6 eV)", fontsize=7.6)
    cb0.ax.yaxis.set_ticks_position("left"); cb0.ax.yaxis.set_label_position("left")
    cax3 = fig.add_axes([0.922, y_r1 + 0.03, 0.010, h_r1 - 0.06])
    cb3 = fig.colorbar(pcm3, cax=cax3); cb3.set_label("Norm. χ (100 eV)", fontsize=7.6)

    # Row 2: vdW binding curve, Joint GP contour, Pareto front
    y_r2, h_r2 = 0.352, 0.228
    ax_e = fig.add_axes([0.065, y_r2, 0.245, h_r2])
    vc = d["vdw_curves"]
    ax_e.plot(vc["dz_A"], np.array(vc["delta_e_eV_per_C"]["AB"]) * 1000.0, "-o", color="#2563eb", lw=1.8, ms=4.5, label="Bernal AB")
    ax_e.plot(vc["dz_A"], np.array(vc["delta_e_eV_per_C"]["AA"]) * 1000.0, "--s", color="#dc2626", lw=1.6, ms=4.0, label="AA stacked")
    ax_e.plot(vc["dz_A"], np.array(vc["delta_e_eV_per_C"]["tw30"]) * 1000.0, "-.^", color="#0f766e", lw=1.6, ms=4.5, label="30° Twisted")
    ax_e.axvline(d["dz_opt_A"], color="#ef4444", ls=":", lw=1.2, label=f"Joint d_z={d['dz_opt_A']:.2f} Å")
    ax_e.axvline(3.46, color="#64748b", ls="--", lw=1.0, label="Lit 3.46 Å")
    ax_e.set_xlabel("Interlayer spacing d_z (Å)", fontsize=8.3)
    ax_e.set_ylabel("ΔE_MLIP (meV/C)", fontsize=8.3)
    ax_e.set_title("(e) MACE-MP-0+D3 vdW Binding Curves", fontweight="bold", fontsize=8.6, pad=6)
    ax_e.legend(fontsize=6.5, frameon=True, framealpha=0.92); ax_e.grid(alpha=0.22)

    s = d["boss_surrogate"]
    g0, g1 = np.asarray(s["grid_2d_axes"][0]), np.asarray(s["grid_2d_axes"][1])
    mu2 = np.asarray(s["mu_2d"]); Xo = np.asarray(s["X_obs"])
    G0, G1 = np.meshgrid(g0, g1, indexing="ij")
    ax_g = fig.add_axes([0.378, y_r2, 0.228, h_r2])
    cf = ax_g.contourf(G0, G1, mu2, levels=20, cmap="viridis_r")
    cax_g = fig.add_axes([0.611, y_r2, 0.010, h_r2])
    cb_g = fig.colorbar(cf, cax=cax_g); cb_g.set_label("Joint J_total", fontsize=7.6)
    ax_g.scatter(Xo[:, 0], Xo[:, 1], s=22, c="white", edgecolor="#0f172a", lw=0.6)
    ax_g.scatter([d["dz_opt_A"]], [d["shift_frac_opt"]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"Joint ({d['dz_opt_A']:.2f}, {d['shift_frac_opt']:.2f})")
    ax_g.scatter([3.46], [1.0], s=60, c="#38bdf8", marker="D", edgecolor="#0f172a", clip_on=False, zorder=5, label="Lit AB (3.46, 1.0)")
    ax_g.set_xlabel("Interlayer spacing d_z (Å)", fontsize=8.3)
    ax_g.set_ylabel("Stacking shift (0=AA, 1=AB)", fontsize=8.3)
    ax_g.set_title("(f) Joint BOSS+MACE GP Contour", fontweight="bold", fontsize=8.6, pad=6)
    ax_g.legend(loc="lower left", fontsize=6.4, frameon=True, framealpha=0.92); ax_g.grid(alpha=0.22)

    ax_p = fig.add_axes([0.715, y_r2, 0.245, h_r2])
    tr = d["trace"]
    de_tr = np.array([t["delta_e"] * 1000.0 for t in tr])
    rx_tr = np.array([t["r_exp"] for t in tr])
    ax_p.scatter(de_tr, rx_tr, s=26, c="#cbd5e1", edgecolor="#475569", lw=0.5, label="BOSS evals")
    pf = sorted(d["pareto_indices"], key=lambda idx: de_tr[idx])
    if pf:
        ax_p.plot(de_tr[pf], rx_tr[pf], "-o", color="#0f172a", lw=1.6, ms=4.5, label="Pareto front")
    ax_p.set_xlabel("ΔE_MLIP (meV/C above AB min)", fontsize=8.3)
    ax_p.set_ylabel("R_SI (C 1s 638.6 eV)", fontsize=8.3)
    ax_p.set_title("(g) Exp vs. MLIP Pareto Front", fontweight="bold", fontsize=8.6, pad=6)
    ax_p.legend(fontsize=6.6, frameon=True, framealpha=0.92); ax_p.grid(alpha=0.22)

    # Row 3: VESTA 3D renders of AB, 30° Twisted, and edge-on d_z cutaway
    y_r3, h_r3 = 0.042, 0.236
    def _layer_cols(pos_a: np.ndarray, dz_v: float) -> np.ndarray:
        cols = np.empty((pos_a.shape[0], 3), dtype=np.float64)
        mid = 0.5 * dz_v
        for i in range(pos_a.shape[0]):
            cols[i] = (0.15, 0.39, 0.92) if pos_a[i, 2] < mid else (0.86, 0.15, 0.15)
        return cols

    p_ab, s_ab, _ = _build_blg_cluster(d["dz_opt_A"], shift_frac=1.0, twist_deg=0.0, radius_A=8.0)
    p_tw, s_tw, _ = _build_blg_cluster(3.46, shift_frac=0.0, twist_deg=30.0, radius_A=8.0)
    v_ab = {"positions": p_ab, "symbols": s_ab, "z_atomic": np.full(len(s_ab), 6, np.int32), "emitter_index": 0}
    v_tw = {"positions": p_tw, "symbols": s_tw, "z_atomic": np.full(len(s_tw), 6, np.int32), "emitter_index": 0}
    m_cut = np.abs(p_ab[:, 1]) <= 2.4
    p_cut = p_ab[m_cut]
    v_cut = {"positions": p_cut, "symbols": ["C"] * p_cut.shape[0], "z_atomic": np.full(p_cut.shape[0], 6, np.int32), "emitter_index": 0}

    for xi, w_v, v_cl, elev_v, azim_v, dz_c, ttl in (
        (0.065, 0.265, v_ab, 72.0, -30.0, d["dz_opt_A"], f"(h) Bernal AB BLG (Top)\n[blue=bottom, red=top]"),
        (0.372, 0.265, v_tw, 72.0, -30.0, 3.46, "(i) 30° Twisted BLG Quasicrystal\n[12-fold Stampfli moiré]"),
        (0.680, 0.280, v_cut, 5.0, -90.0, d["dz_opt_A"], f"(j) Edge-On BLG Cutaway\n[d_z = {d['dz_opt_A']:.2f} Å (lit 3.46 Å)]"),
    ):
        axv = fig.add_axes([xi, y_r3, w_v, h_r3])
        kvs.render_vesta_panel(
            axv, v_cl, elev_deg=elev_v, azim_deg=azim_v, width=760, height=520,
            supersample=2, show_bonds=True, show_emitter=True, show_legend=False,
            atom_radius_scale=0.88, bond_radius_scale=0.78,
            atom_colors=_layer_cols(v_cl["positions"], dz_c),
            title=ttl, title_fontsize=8.3, axis_labels=("a", "b", "c"),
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
    # Standard Fd-3m fractional basis (56 atoms/unit cell: 32 O, 8 Fe_tet, 16 Fe_oct)
    # Use setting with origin at B-site or standard origin at -3m (center of symmetry)
    o_base = [
        (0.255, 0.255, 0.255), (0.255, -0.255, -0.255), (-0.255, 0.255, -0.255), (-0.255, -0.255, 0.255),
        (-0.255, -0.255, -0.255), (-0.255, 0.255, 0.255), (0.255, -0.255, 0.255), (0.255, 0.255, -0.255),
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

    # Deduplicate fractional sites
    uniq: list[tuple[str, str, tuple[float, float, float]]] = []
    for sym, kind, fp in basis:
        if not any(all(min(abs(fp[k] - u[2][k]), 1.0 - abs(fp[k] - u[2][k])) < 0.02 for k in range(3)) for u in uniq):
            uniq.append((sym, kind, fp))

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
                    if z <= z_s0 + 0.15 and z >= z_s0 - depth_A:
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
    radius_A: float = 8.5,
    depth_A: float = 11.0,
    l_max: int = 10,
    th_step: float = 4.0,
    ph_step: float = 4.0,
    sigma_deg: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    pos, syms, em, _ = _build_fe3o4_001_cluster(
        emitter_layer_n, ni_sub=True, dz_s0_A=dz_s0_A, radius_A=radius_A, depth_A=depth_A,
    )
    z_top = float(np.max(pos[:, 2]))
    cl = kg.Cluster(
        pos, syms, emitter_index=em, l_max=l_max,
        z_surf=z_top + 1.0, V0_eV=14.0, temperature_K=300.0, core_level="2p",
    )
    th_src = np.arange(0.0, 82.0, th_step)
    ph_w = np.arange(0.0, 90.0, ph_step)  # C4-symmetrized as in Taskin 2023
    th_f = np.arange(0.0, 81.0, 1.0)
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    pot = kg.PotentialConfig(xc_model="hedin_lundqvist_complex", imfp_override_A=12.5, l_max=l_max, thermal_model="brouder", include_zpm=True, device="cuda")
    solv = kg.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="fp32", tol=1e-3, thermal_tmatrix=True, device="cuda")
    post = kg.PostConfig(pol_mode="unpolarized", light_theta_deg=-45.0, light_phi_deg=0.0, fixed_crystal=False, apply_snell_jacobian=False, device="cuda")
    t0 = time.perf_counter()
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run([ek_eV], tg.ravel(), pg.ravel())
    dt = time.perf_counter() - t0
    w_ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
    full_ig = np.tile(w_ig, (1, 4))
    rgi = _wrap_interp(th_src, np.linspace(0.0, 360.0, full_ig.shape[1], endpoint=False), full_ig)
    TG, PG = np.meshgrid(th_f, np.arange(360.0), indexing="ij")
    ig_1 = gaussian_filter(rgi(np.stack([TG, PG], axis=-1)), sigma=(sigma_deg, sigma_deg), mode=("reflect", "wrap"))
    return th_f, np.arange(360.0), _norm_chi_ring(ig_1), dt


def _digitize_taskin_map(cx: float, cy: float, r_px: float, th_f: np.ndarray, ph_f: np.ndarray) -> np.ndarray:
    im = np.asarray(Image.open(BIB_FIGS / "taskin_p8-09.png").convert("RGB"))
    # Data disc inside outer 90 deg black ring ends at 80 deg (verified in digitize_audit.png)
    raw = _sample_disc_polar(im, cx, cy, r_px, 80.0, th_f, ph_f, phi_zero="N")
    # C4 symmetrize (paper applies 4-fold rotational averaging)
    c4 = 0.25 * (raw + np.roll(raw, 90, axis=1) + np.roll(raw, 180, axis=1) + np.roll(raw, 270, axis=1))
    sm = gaussian_filter(c4, sigma=(1.2, 1.2), mode=("reflect", "wrap"))
    return _norm_chi_ring(sm)


def run_taskin() -> dict[str, Any]:
    print("\n=== PAPER 2 (Taskin 2023): Ni_x Fe_{3-x} O_4 / Fe_3 O_4(001) (Ni LMM 842 eV) ===", flush=True)
    th_f = np.arange(0.0, 81.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    exp_ag = _digitize_taskin_map(576.5, 1026.5, 117.5, th_f, ph_f)
    exp_pa = _digitize_taskin_map(867.5, 1027.0, 115.2, th_f, ph_f)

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

    # 2. Precompute layer-resolved XPD basis for S-0, S-2, S-4, S-6 at 840 eV (fast linear mixing during BOSS!)
    print("[Taskin Step 2] Computing Korringa layer-resolved Ni LMM (840 eV) maps for S-0, S-2, S-4, S-6...", flush=True)
    _, _, chi_s2_0, dt2 = _sim_fe3o4_layer_xpd(2, 840.0, dz_s0_A=0.0, radius_A=8.5, depth_A=10.8, l_max=10)
    _, _, chi_s4_0, dt4 = _sim_fe3o4_layer_xpd(4, 840.0, dz_s0_A=0.0, radius_A=8.5, depth_A=10.8, l_max=10)
    _, _, chi_s6_0, dt6 = _sim_fe3o4_layer_xpd(6, 840.0, dz_s0_A=0.0, radius_A=8.5, depth_A=10.8, l_max=10)
    print(f"  layer times: S-2={dt2:.1f}s S-4={dt4:.1f}s S-6={dt6:.1f}s", flush=True)

    # 3. Joint BOSS + MACE-MP-0+D3 over (dz_S0, f_deep_pa)
    #    As-grown modeled as (1 - 0.3 f_deep) S-2 + 0.3 f_deep S-4; Post-annealed as (1-f_deep) S-4 + f_deep S-6
    print("[Taskin Step 3] Joint BOSS + MACE-MP-0+D3 over (dz_S0, f_deep)...", flush=True)
    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        dz0, fd = float(x[0]), float(x[1])
        _, _, c_s2, _ = _sim_fe3o4_layer_xpd(2, 840.0, dz_s0_A=dz0, radius_A=8.0, depth_A=9.8, l_max=9, th_step=5.0, ph_step=6.0)
        sim_ag = (1.0 - 0.25 * fd) * c_s2 + (0.25 * fd) * chi_s4_0
        sim_pa = (1.0 - fd) * chi_s4_0 + fd * chi_s6_0
        sc_ag = _score_maps(th_f, sim_ag, exp_ag, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=2)
        sc_pa = _score_maps(th_f, sim_pa, exp_pa, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=2)
        r_exp = 0.5 * (sc_ag["rsi"] + sc_pa["rsi"])

        p_m, s_m, _, _ = _build_fe3o4_001_cluster(2, ni_sub=True, dz_s0_A=dz0, radius_A=7.0, depth_A=9.8)
        _, ep = _mace_energy(p_m, s_m)
        trace.append({
            "dz_s0": round(dz0, 4), "f_deep": round(fd, 4),
            "r_exp": round(r_exp, 4), "r_ag": round(sc_ag["r"], 4), "r_pa": round(sc_pa["r"], 4),
            "rsi_ag": round(sc_ag["rsi"], 4), "rsi_pa": round(sc_pa["rsi"], 4),
            "e_per_atom": round(ep, 6),
        })
        return r_exp

    tree = FitParameterTree([
        FitParameter("dz_s0_A", value=0.0, bounds=(-0.22, 0.22), is_spatial=True),
        FitParameter("f_deep", value=0.50, bounds=(0.0, 1.0), is_spatial=False),
    ])
    cfg = FitConfig(loss_mode="r_chi", use_boss=True, use_lbfgs=False, boss_initpts=5, boss_iterpts=9, boss_yrange=(0.0, 1.5), enforce_wavelength_step_cap=False, seed=42)
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    bo_wall = time.perf_counter() - t0
    dz0_opt, fd_opt = float(res.best_params["dz_s0_A"]), float(res.best_params["f_deep"])
    e_min_t = min(t["e_per_atom"] for t in trace)
    for t in trace:
        t["delta_e"] = round(t["e_per_atom"] - e_min_t, 6)
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_per_atom")

    # Final verification maps at high resolution
    sim_ag_f = (1.0 - 0.25 * fd_opt) * chi_s2_0 + (0.25 * fd_opt) * chi_s4_0
    sim_pa_f = (1.0 - fd_opt) * chi_s4_0 + fd_opt * chi_s6_0
    sc_ag_f = _score_maps(th_f, sim_ag_f, exp_ag, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_pa_f = _score_maps(th_f, sim_pa_f, exp_pa, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sim_ag_al = np.roll(sim_ag_f, int(round(sc_ag_f["rot_deg"])), axis=1)
    sim_pa_al = np.roll(sim_pa_f, int(round(sc_pa_f["rot_deg"])), axis=1)
    print(f"  [VER] dz_S0={dz0_opt:+.3f} A, f_deep={fd_opt:.2f} | AG (S-2): R={sc_ag_f['rsi']:.3f} r={sc_ag_f['r']:+.3f} | PA (S-4/6): R={sc_pa_f['rsi']:.3f} r={sc_pa_f['r']:+.3f}", flush=True)

    summary = {
        "system": "Taskin et al. (2023) Ni_x Fe_{3-x} O_4 / Fe_3 O_4(001) (Ni LMM 842 eV)",
        "dz_s0_opt_A": round(dz0_opt, 4), "f_deep_opt": round(fd_opt, 4),
        "ag_score": sc_ag_f, "pa_score": sc_pa_f,
        "site_substitution_delta_e_eV": site_de,
        "boss_wall_s": round(bo_wall, 1),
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
    fig.suptitle("Taskin et al. (2023) NiₓFe₃₋ₓO₄ / Fe₃O₄(001): Korringa + MF-BOSS + MACE-MP-0+D3", fontsize=12.6, fontweight="bold", y=0.976)

    y_r1, h_r1, w_p = 0.668, 0.232, 0.175
    xs1 = [0.068, 0.282, 0.496, 0.710]
    for xi, g, ttl in (
        (xs1[0], _chi_display_norm(m["exp_ag"]), "(a) Fig. 8(e) 1 ML As-Grown\n[Ni LMM 842 eV Exp]"),
        (xs1[1], _chi_display_norm(m["sim_ag"]), f"(b) Korringa Joint (S-2 dom.)\n[r={d['ag_score']['r']:+.3f}, R={d['ag_score']['rsi']:.3f}]"),
        (xs1[2], _chi_display_norm(m["exp_pa"]), "(c) Fig. 8(f) 1 ML Post-Annealed\n[Ni LMM 842 eV Exp]"),
        (xs1[3], _chi_display_norm(m["sim_pa"]), f"(d) Korringa Joint (S-4/S-6)\n[r={d['pa_score']['r']:+.3f}, R={d['pa_score']['rsi']:.3f}]"),
    ):
        ax = fig.add_axes([xi, y_r1, w_p, h_r1], projection="polar")
        pcm = _plot_stereo(ax, th_f, ph_f, g, "gray", -1.0, 1.0, ttl, th_max=80.0, ticks_th=(30.0, 60.0))
    cax = fig.add_axes([0.922, y_r1 + 0.03, 0.010, h_r1 - 0.06])
    cb = fig.colorbar(pcm, cax=cax); cb.set_label("Normalized χ(θ, φ)", fontsize=8.0)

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
    cb_g = fig.colorbar(cf, cax=cax_g); cb_g.set_label("Joint R_SI", fontsize=7.6)
    ax_g.scatter(Xo[:, 0], Xo[:, 1], s=22, c="white", edgecolor="#0f172a", lw=0.6)
    ax_g.scatter([d["dz_s0_opt_A"]], [d["f_deep_opt"]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"Opt ({d['dz_s0_opt_A']:+.2f}, {d['f_deep_opt']:.2f})")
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
    a_au: float = 4.065,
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
    for i in range(-4, 5):
        for j in range(-4, 5):
            psn = i * a1_s + j * a2_s
            if math.hypot(psn[0], psn[1]) <= radius_A and not (i == 0 and j == 0):
                pts.append(psn.copy()); syms.append("Sn")
            pse = psn + se_sh + np.array([0.0, 0.0, dz_sn_se])
            if math.hypot(pse[0], pse[1]) <= radius_A:
                pts.append(pse.copy()); syms.append("Se")

    # 2 layers of Au(111) substrate below Sn at z = -z_sn_au, -z_sn_au - d_au_z
    for lyr in range(2):
        sh = (lyr % 3) * abc_sh
        z_l = -z_sn_au - lyr * d_au_z
        for i in range(-5, 6):
            for j in range(-5, 6):
                p = i * a1_au + j * a2_au + sh
                p[2] = z_l
                if math.hypot(p[0], p[1]) <= radius_A:
                    pts.append(p.copy()); syms.append("Au")

    return np.asarray(pts, dtype=np.float64), syms, 0


def _sim_snse_xpd(
    dz_sn_se: float,
    z_sn_au: float,
    *,
    radius_A: float = 9.2,
    l_max: int = 10,
    th_step: float = 3.5,
    ph_step: float = 4.0,
    sigma_deg: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    pos, syms, em = _build_beta_snse_au111_cluster(dz_sn_se, z_sn_au, radius_A=radius_A)
    z_top = float(np.max(pos[:, 2]))
    cl = kg.Cluster(
        pos, syms, emitter_index=em, l_max=l_max,
        z_surf=z_top + 1.0, V0_eV=12.0, temperature_K=300.0, core_level="3d",
    )
    th_src = np.arange(0.0, 72.0, th_step)
    ph_w = np.arange(0.0, 120.0, ph_step)  # C3 wedge
    th_f = np.arange(0.0, 71.0, 1.0)
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    pot = kg.PotentialConfig(xc_model="hedin_lundqvist_complex", imfp_override_A=14.0, l_max=l_max, thermal_model="brouder", include_zpm=True, device="cuda")
    solv = kg.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="fp32", tol=1e-3, thermal_tmatrix=True, device="cuda")
    post = kg.PostConfig(pol_mode="unpolarized", light_theta_deg=-45.0, light_phi_deg=0.0, fixed_crystal=False, apply_snell_jacobian=False, device="cuda")
    t0 = time.perf_counter()
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run([1000.0], tg.ravel(), pg.ravel())
    dt = time.perf_counter() - t0
    w_ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
    full_ig = np.tile(w_ig, (1, 3))
    rgi = _wrap_interp(th_src, np.linspace(0.0, 360.0, full_ig.shape[1], endpoint=False), full_ig)
    TG, PG = np.meshgrid(th_f, np.arange(360.0), indexing="ij")
    ig_1 = gaussian_filter(rgi(np.stack([TG, PG], axis=-1)), sigma=(sigma_deg, sigma_deg), mode=("reflect", "wrap"))
    return th_f, np.arange(360.0), _norm_chi_ring(ig_1), dt


def _digitize_frezza_sn3d(th_f: np.ndarray, ph_f: np.ndarray) -> np.ndarray:
    im = np.asarray(Image.open(BIB_FIGS / "frezza_p6-06.png").convert("RGB"))
    # Verified in digitize_audit.png: inner circular data disc has r_px = 290.0 (theta_max = 80 deg)
    raw = _sample_disc_polar(im, 1485.0, 604.5, 290.0, 80.0, th_f, ph_f, phi_zero="N", mask_orange=True)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    in_sec = ((PG >= 263.0) | (PG <= 32.0)) & (TG <= 70.0)
    # Fill tiny dashed-circle annotation pixels strictly inside the measured sector, then smooth lightly
    med = float(np.nanmedian(raw[in_sec])) if np.any(np.isfinite(raw[in_sec])) else 0.0
    filled = np.where(np.isfinite(raw), raw, med)
    sm = gaussian_filter(filled, sigma=(1.2, 1.2), mode=("reflect", "wrap"))
    with np.errstate(invalid="ignore"):
        mr = np.nanmean(np.where(in_sec, sm, np.nan), axis=1, keepdims=True)
    sc = max(float(np.nanstd(np.where(in_sec, sm - mr, np.nan))), 1e-6)
    return np.where(in_sec, (sm - mr) / sc, np.nan)


def run_frezza() -> dict[str, Any]:
    print("\n=== PAPER 3 (Frezza 2023): 2D Buckled β-SnSe / Au(111) (Sn 3d, 1000 eV) ===", flush=True)
    th_f = np.arange(0.0, 71.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    exp_raw = _digitize_frezza_sn3d(th_f, ph_f)
    # Symmetrize exp orange sector via C3 tile? NO — keep genuine measured orange sector ONLY (honest masking!)
    dz_grid = np.linspace(1.10, 2.00, 7)
    za_grid = np.linspace(2.00, 3.00, 7)

    # 1. 7x7 MACE-MP-0+D3 2D energy surface
    print("[Frezza Step 1] Mapping 7x7 MACE-MP-0+D3 surface (Δz_Se-Sn, z_Sn-Au)...", flush=True)
    e_mat = np.zeros((dz_grid.size, za_grid.size), dtype=np.float64)
    for i, dz in enumerate(dz_grid):
        for j, za in enumerate(za_grid):
            p_s, s_s, _ = _build_beta_snse_au111_cluster(float(dz), float(za), radius_A=7.6)
            n_ovl = sum(1 for s in s_s if s in ("Sn", "Se"))
            _, ep = _mace_energy(p_s, s_s, norm_count=n_ovl)
            e_mat[i, j] = ep
    e_min = float(np.min(e_mat))
    i_m, j_m = np.unravel_index(int(np.argmin(e_mat)), e_mat.shape)
    dz_mlip, za_mlip = float(dz_grid[i_m]), float(za_grid[j_m])
    de_mat = e_mat - e_min
    print(f"  MACE-MP-0+D3 min: Δz_Se-Sn={dz_mlip:.3f} A, z_Sn-Au={za_mlip:.3f} A", flush=True)

    # 2. Joint BOSS + MACE-MP-0+D3 over (dz_sn_se, z_sn_au)
    print("[Frezza Step 2] Joint BOSS + MACE-MP-0+D3 against Fig. 3(b) orange Sn 3d sector...", flush=True)
    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        dz, za = float(x[0]), float(x[1])
        p_s, s_s, _ = _build_beta_snse_au111_cluster(dz, za, radius_A=7.6)
        n_ovl = sum(1 for s in s_s if s in ("Sn", "Se"))
        _, ep = _mace_energy(p_s, s_s, norm_count=n_ovl)
        pen = 0.25 * max(0.0, ep - e_min) / 0.10
        _, _, chi_s, dt = _sim_snse_xpd(dz, za, radius_A=8.8, l_max=9, th_step=4.5, ph_step=6.0)
        sc = _score_maps(th_f, chi_s, exp_raw, th_min=8.0, th_max=68.0, allow_rot=True, rot_step=2)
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
    cfg = FitConfig(loss_mode="r_chi", use_boss=True, use_lbfgs=False, boss_initpts=5, boss_iterpts=9, boss_yrange=(0.0, 1.8), enforce_wavelength_step_cap=False, seed=42)
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    bo_wall = time.perf_counter() - t0
    dz_opt, za_opt = float(res.best_params["dz_sn_se_A"]), float(res.best_params["z_sn_au_A"])
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_per_atom")

    # Verify flat init vs Joint at higher angular resolution
    _, _, chi_init, _ = _sim_snse_xpd(1.15, 2.85, radius_A=9.2, l_max=10, th_step=3.0, ph_step=4.0)
    _, _, chi_opt, dt_opt = _sim_snse_xpd(dz_opt, za_opt, radius_A=9.2, l_max=10, th_step=3.0, ph_step=4.0)
    sc_init = _score_maps(th_f, chi_init, exp_raw, th_min=8.0, th_max=68.0, allow_rot=True, rot_step=1)
    sc_opt = _score_maps(th_f, chi_opt, exp_raw, th_min=8.0, th_max=68.0, allow_rot=True, rot_step=1)
    chi_init_al = np.roll(chi_init, int(round(sc_init["rot_deg"])), axis=1)
    chi_opt_al = np.roll(chi_opt, int(round(sc_opt["rot_deg"])), axis=1)

    d_xy = 3.84 / math.sqrt(3.0)  # 2.217 A lateral Sn-Se projection
    th1_opt = math.degrees(math.atan2(d_xy, dz_opt))
    th1_mlip = math.degrees(math.atan2(d_xy, dz_mlip))
    print(f"  [VER] Joint: Δz_Se-Sn={dz_opt:.3f} A (θ₁={th1_opt:.1f}°, lit 54°±1°), z_Sn-Au={za_opt:.3f} A (lit 2.40 A) | R_SI {sc_init['rsi']:.3f}->{sc_opt['rsi']:.3f}, r {sc_init['r']:+.3f}->{sc_opt['r']:+.3f} ({dt_opt:.1f}s)", flush=True)

    summary = {
        "system": "Frezza et al. (2023) 2D β-SnSe / Au(111) (Sn 3d, 1000 eV)",
        "dz_opt_A": round(dz_opt, 4), "z_au_opt_A": round(za_opt, 4), "theta1_opt_deg": round(th1_opt, 2),
        "dz_mlip_A": round(dz_mlip, 4), "z_au_mlip_A": round(za_mlip, 4), "theta1_mlip_deg": round(th1_mlip, 2),
        "init_score": sc_init, "opt_score": sc_opt,
        "mlip_grid": {"dz_grid": dz_grid.tolist(), "za_grid": za_grid.tolist(), "delta_e": de_mat.tolist()},
        "boss_wall_s": round(bo_wall, 1),
        "pareto_indices": pf_idx, "trace": trace, "boss_surrogate": res.boss_surrogate,
    }
    np.savez_compressed(OUT_DIR / "frezza2023_maps.npz", th_f=th_f, ph_f=ph_f, exp=exp_raw, init=chi_init_al, opt=chi_opt_al)
    (OUT_DIR / "boss_mlip_frezza2023_snse.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_frezza_figure(summary)
    return summary


def plot_frezza_figure(d: dict[str, Any]) -> None:
    m = np.load(OUT_DIR / "frezza2023_maps.npz")
    th_f, ph_f = m["th_f"], m["ph_f"]
    exp_d, init_d, opt_d = _chi_display_norm(m["exp"]), _chi_display_norm(m["init"]), _chi_display_norm(m["opt"])
    diff_d = np.where(np.isfinite(exp_d), np.abs(opt_d - exp_d), np.nan)

    fig = plt.figure(figsize=(16.2, 12.2), dpi=200)
    fig.suptitle("Frezza et al. (2023) 2D β-SnSe / Au(111): Korringa + MF-BOSS + MACE-MP-0+D3", fontsize=12.6, fontweight="bold", y=0.976)

    y_r1, h_r1, w_p = 0.668, 0.232, 0.175
    xs1 = [0.068, 0.282, 0.496, 0.710]
    for xi, g, cm, lo, hi, ttl in (
        (xs1[0], exp_d, "RdBu_r", -1.0, 1.0, "(a) Fig. 3(b) Sn 3d Exp Sector\n[1000 eV, 0°–70°]"),
        (xs1[1], init_d, "RdBu_r", -1.0, 1.0, f"(b) Init (Δz=1.15 Å)\n[r={d['init_score']['r']:+.3f}, R={d['init_score']['rsi']:.3f}]"),
        (xs1[2], opt_d, "RdBu_r", -1.0, 1.0, f"(c) Joint BOSS+MACE (θ₁={d['theta1_opt_deg']:.1f}°)\n[r={d['opt_score']['r']:+.3f}, R={d['opt_score']['rsi']:.3f}]"),
        (xs1[3], diff_d, "magma", 0.0, 1.2, "(d) |χ_Joint − χ_Exp|\n(measured sector)"),
    ):
        ax = fig.add_axes([xi, y_r1, w_p, h_r1], projection="polar")
        pcm = _plot_stereo(ax, th_f, ph_f, g, cm, lo, hi, ttl, th_max=70.0, ticks_th=(30.0, 54.0, 70.0))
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
    ax_g.scatter([d["dz_opt_A"]], [d["z_au_opt_A"]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6)
    ax_g.scatter([1.61], [2.40], s=55, c="#22c55e", marker="D", edgecolor="#0f172a", zorder=5)
    ax_g.set_xlabel("Buckling Δz_Se-Sn (Å)", fontsize=8.3); ax_g.set_ylabel("z_Sn-Au (Å)", fontsize=8.3)
    ax_g.set_title("(f) Joint BOSS+MACE GP Contour", fontweight="bold", fontsize=8.6, pad=6)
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
