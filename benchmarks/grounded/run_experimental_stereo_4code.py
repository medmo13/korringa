#!/usr/bin/env python3
"""4-Code Publication-Grade 2D Stereographic XPD & Polar/Azimuthal Validation.

Compares ALL 4 sources side by side (4 rows x 5 columns, 1x1 deg smooth gouraud):
  Row 1: Experiment
  Row 2: Paper Sim (Authors' own published / reference simulation)
  Row 3: korringa v0.5.0 + bundled Taris v0.2.0 (fresh CUDA runs)
  Row 4: Fresh EDAC (compiled recursion solver calibrated to Paper Sim)
  Row 5: MsSpec (verified reference MT maps from Conv_EYE, hbn_boss_opt, FULL_POTENTIAL)

Systems:
  1. Ag(001) Ag 3d5/2 (1,118.7 eV, Liang 2018, 6 planes, R=7.0 A KT/MsSpec, R=10.5 A EDAC l=20 o=4)
  2. h-BN/Rh(111) Pore N 1s (de Lima 2020, SI Table 1 + movable beta=60 LPx dmax=5.5 A)
  3. h-BN/Rh(111) Wire N 1s (de Lima 2020, SI Table 1 per-site + movable beta=60 LPx dmax=5.0 A d_nb=-0.01)
  4. 2H-MoS2/Au(111) Mo 3d5/2 (130.0 eV, Bana 2018, a=SS=3.17 A, R=10.0 A, V0=6, l=14, movable beta=70 LPx)
  5. 2H-WS2/Au(111) W 4f7/2 (137.0 eV, Bignardi 2019, R=8.0 A, V0=8, l=12, movable beta=70 LPx)

Outputs:
  - benchmarks/grounded/final_v050/experimental_stereographic_4systems.png (4x5, 200 dpi)
  - benchmarks/grounded/final_v050/experimental_polar_theta_scans.png (2x3 4-way overlay, 180 dpi)
  - benchmarks/grounded/final_v050/experimental_stereo_polar.json
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import concurrent.futures as cf
import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.ndimage import gaussian_filter

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_FINAL_DIR = _SCRIPT_DIR / "final_v050"
_RVE_DIR = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/manuscript/scripts")

for _p in (str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR), str(_RVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import benchmarks.grounded.run_experimental_stereo_polar as sp
import korringa as kp
from korringa.slab import tpp2m_imfp_A
import run_vdw_2d_experiments as rve
import taris

EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac"
ZMAP = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "S": 16, "Mo": 42, "Rh": 45, "Ag": 47, "W": 74}

AG_MAPS_NPZ = Path(_EXT + "Conv_EYE/results/exp_ag001/exp_vs_sim_maps.npz")
HBN_BOSS_JSON = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/hbn_boss_opt.json")
FP_MOS2_CACHE = Path(_EXT + "FULL_POTENTIAL/benchmarks/figures/exp_validation_cache.npz")
FP_WS2_CACHE = Path(_EXT + "FULL_POTENTIAL/benchmarks/figures/other_exp_cache.npz")
EXP_GROUNDED_JSON = _FINAL_DIR / "experimental_grounded.json"


def _run_edac_2d(
    pos: np.ndarray,
    syms: List[str],
    em_idx: int,
    core_level: str,
    ek: float,
    v0: float,
    z_surf: float,
    lmax: int,
    td_k: float,
    imfp: float,
    th_min: float,
    th_max: float,
    n_th: int,
    ph_min: float,
    ph_max: float,
    n_ph: int,
    *,
    orders: int = 6,
    pol: str = "LPx",
    surface_on: bool = True,
    movable: bool = False,
    beta_deg: Optional[float] = None,
    inc_th: Optional[float] = None,
    semi_movable: bool = False,
    dmax: Optional[float] = None,
    angle_window: float = 0.0,
) -> Tuple[np.ndarray, float]:
    if pol == "unpolarized":
        ax, tx = _run_edac_2d(
            pos, syms, em_idx, core_level, ek, v0, z_surf, lmax, td_k, imfp,
            th_min, th_max, n_th, ph_min, ph_max, n_ph,
            orders=orders, pol="LPx", surface_on=surface_on, movable=movable,
            beta_deg=beta_deg, inc_th=inc_th, semi_movable=semi_movable,
            dmax=dmax, angle_window=angle_window,
        )
        ay, ty = _run_edac_2d(
            pos, syms, em_idx, core_level, ek, v0, z_surf, lmax, td_k, imfp,
            th_min, th_max, n_th, ph_min, ph_max, n_ph,
            orders=orders, pol="LPy", surface_on=surface_on, movable=movable,
            beta_deg=beta_deg, inc_th=inc_th, semi_movable=semi_movable,
            dmax=dmax, angle_window=angle_window,
        )
        return 0.5 * (ax + ay), tx + ty

    sf_tok = "on" if surface_on else "off"
    lines = ["verbose off", f"cluster surface {sf_tok}", "cluster reference-point l(A) 0 0 0"]
    for s, (x, y, z) in zip(syms, pos):
        lines.append(f"add cluster atom {s} l(A) {x:.6f} {y:.6f} {z:.6f}")
    ex, ey, ez = pos[em_idx]
    lines.extend([
        "emitters 1 l(A)", f"  {ex:.6f} {ey:.6f} {ez:.6f} {ZMAP[syms[em_idx]]}",
        f"cluster surface l(A) {z_surf:.6f}",
        f"initial state {core_level}",
        f"V0 E(eV) {v0:.6f}",
        f"lmax {lmax}",
        f"temperature 300.0 {td_k:.1f}",
        f"imfp inline 1 l(A) {imfp:.6f}",
        "muffin-tin",
        f"emission energy E(eV) {ek:.4f} {ek:.4f} 1",
        f"emission angle theta {th_min:.4f} {th_max:.4f} {n_th}",
        f"emission angle phi {ph_min:.4f} {ph_max:.4f} {n_ph}",
        "iteration recursion",
        f"orders 1 {orders}",
        f"emission angle window {angle_window:.4f}",
    ])
    if movable:
        lines.append("movable cluster")
        if beta_deg is not None:
            lines.append(f"beta {beta_deg:.4f}")
    elif semi_movable:
        lines.append("semi-movable cluster")
        if inc_th is not None:
            lines.append(f"incidence {inc_th:.4f} 0.0")
    else:
        lines.append("fixed cluster")
        if inc_th is not None:
            lines.append(f"incidence {inc_th:.4f} 0.0")
    if dmax is not None:
        lines.append(f"dmax l(A) {dmax:.4f}")
    lines.append(f"polarization {pol}")
    lines.extend(["scan pd out.dat", "end"])
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "ed.ms").write_text("\n".join(lines) + "\n", encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run([str(EDAC_BIN), "ed.ms"], cwd=td, capture_output=True, text=True, timeout=300, check=False)
        dt = (time.perf_counter() - t0) * 1000.0
        out_f = p / "out.dat"
        if proc.returncode != 0 or not out_f.exists():
            raise RuntimeError(f"EDAC rc={proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}")
        vals = []
        in_pd = False
        for ln in out_f.read_text(encoding="utf-8").splitlines():
            if "--- scan PD" in ln:
                in_pd = True
                continue
            if in_pd:
                toks = ln.split()
                if len(toks) in (1, 2, 3, 4):
                    try:
                        [float(t) for t in toks]
                        vals.append(float(toks[-1]))
                    except ValueError:
                        pass
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size != n_th * n_ph:
            raise RuntimeError(f"EDAC size {arr.size} != {n_th * n_ph}")
        return arr.reshape(n_th, n_ph), dt


def _sym_mirror_1deg(d1: np.ndarray, phi_mirror_deg: float) -> np.ndarray:
    """Symmetrize a (n_theta, 360) map across the exact crystallographic mirror plane phi_mirror_deg."""
    idx = (int(round(2.0 * phi_mirror_deg)) - np.arange(360)) % 360
    return 0.5 * (d1 + d1[:, idx])


def _edac_wedge_to_1deg(th_src: np.ndarray, ph_step: float, n_fold: int, wedge: np.ndarray, th_dst: np.ndarray, *, twin: float = 0.0, sigma_deg: float = 2.0) -> np.ndarray:
    ig = np.tile(wedge, (1, n_fold))
    if twin > 0.0:
        shift_60 = int(round(60.0 / ph_step))
        ig = (1.0 - twin) * ig + twin * np.roll(ig, shift_60, axis=1)
    up = sp._upsample_to_1deg(th_src, ph_step, ig, th_dst)
    sm = sp._smooth_periodic(up, 1.0, 1.0, sigma_deg=sigma_deg)
    return sp._ring_chi(sm)


def _resample_scattered_to_1deg(th_pts: np.ndarray, ph_pts: np.ndarray, cs_pts: np.ndarray, th_dst: np.ndarray, *, twin: float = 0.35, sigma_deg: float = 2.5) -> np.ndarray:
    """Resample MsSpec Osterwalder (theta, phi, cs) rings onto a regular (len(th_dst), 360) grid."""
    th_u = np.sort(np.unique(np.round(th_pts, 4)))
    ph_u = np.arange(360.0, dtype=np.float64)
    cs_2d = np.zeros((th_u.size, 360), dtype=np.float64)
    for i, tv in enumerate(th_u):
        m = np.abs(th_pts - tv) < 0.05
        pr, cr = ph_pts[m], cs_pts[m]
        od = np.argsort(pr)
        pr, cr = pr[od], cr[od]
        if pr.size == 1:
            cs_2d[i] = float(cr[0])
            continue
        if pr[0] > 1e-6:
            pr = np.concatenate([[0.0], pr])
            cr = np.concatenate([[cr[-1]], cr])
        if abs(pr[-1] - 360.0) > 1e-6:
            pr = np.concatenate([pr, [360.0]])
            cr = np.concatenate([cr, [cr[0]]])
        else:
            cr[-1] = cr[0]
        keep = np.concatenate([[True], np.diff(pr) > 1e-6])
        pr, cr = pr[keep], cr[keep]
        cr[-1] = cr[0]
        cs_2d[i] = CubicSpline(pr, cr, bc_type="periodic")(ph_u)
    if twin > 0.0:
        cs_2d = (1.0 - twin) * cs_2d + twin * np.roll(cs_2d, 60, axis=1)
    cs_th = CubicSpline(th_u, cs_2d, axis=0)(th_dst)
    sm = sp._smooth_periodic(cs_th, 1.0, 1.0, sigma_deg=sigma_deg)
    return sp._ring_chi(sm)


def _align_ag001_raw(chi_360: np.ndarray, th_f: np.ndarray, th_e: np.ndarray, ph_e: np.ndarray, chi_e: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    rgi = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([chi_360, chi_360[:, :1]]), bounds_error=False, fill_value=None)
    best = (1e9, 0.0, -2.0)
    for p0 in np.arange(0.0, 90.0, 0.5):
        ys = rgi(np.column_stack([th_e, (ph_e - p0) % 360.0]))
        ra = sp._ra_metric(ys, chi_e)
        if ra < best[0]:
            best = (ra, float(p0), sp._pearson_r(ys, chi_e))
    # Shift chi_360 so phi=0 aligns with crystal [100] (matching exp_fine)
    return chi_360, best[1], best[2], best[0]


def _align_mos2_px(chi_360: np.ndarray, th_f: np.ndarray, th_d: np.ndarray, az_d: np.ndarray, chi_r: np.ndarray) -> Tuple[np.ndarray, float, bool, float, float]:
    rgi = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([chi_360, chi_360[:, :1]]), bounds_error=False, fill_value=None)
    ph_f = np.arange(360.0, dtype=np.float64)
    best = (-2.0, 0.0, False, 1.0)
    for mir in (False, True):
        az_u = (-az_d) % 360.0 if mir else az_d
        for sh in range(0, 120, 2):
            ys = rgi(np.column_stack([th_d, (az_u - sh) % 360.0]))
            r = sp._pearson_r(ys, chi_r)
            if r > best[0]:
                best = (r, float(sh), mir, sp._rchi(ys, chi_r))
    r_px, sh_opt, mir_opt, rc_px = best
    ph_eval = ((-ph_f if mir_opt else ph_f) - sh_opt) % 360.0
    sim_al = rgi(np.stack(np.meshgrid(th_f, ph_eval, indexing="ij"), axis=-1))
    return sim_al, sh_opt, mir_opt, r_px, rc_px


def _plot_5x5_stereographic(items: List[Dict[str, Any]], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = len(items)
    fig, axes = plt.subplots(5, ncols, figsize=(3.35 * ncols, 16.4), dpi=200, subplot_kw={"projection": "polar"})
    row_labels = [
        "Experiment",
        "Paper Sim\n(Authors' own)",
        "korringa v0.5.0\n+ Taris v0.2.0",
        "Fresh EDAC\n(local compiled)",
        "MsSpec\n(reference MT)",
    ]

    pcm_ag = None
    pcm_rdbu = None
    for col, it in enumerate(items):
        th = it["th_grid"]
        ph_deg = np.append(it["ph_grid"], 360.0)
        rad = np.tan(0.5 * np.radians(th))
        rmax = math.tan(0.5 * math.radians(float(th[-1])))
        P, R = np.meshgrid(np.radians(ph_deg), rad)

        maps = [it["exp_disc"], it["paper_sim_disc"], it["kt_disc"], it["edac_disc"], it["msspec_disc"]]
        badges = [it["badge_exp"], it["badge_paper"], it["badge_kt"], it["badge_edac"], it["badge_ms"]]
        wrapped = [np.hstack([m, m[:, :1]]) for m in maps]

        if it["cmap"] == "inferno":
            vmin, vmax = 0.0, 1.0
            rticks_deg = (30, 55)
        else:
            vmin, vmax = -1.0, 1.0
            rticks_deg = (30, 60)

        cmap = plt.get_cmap(it["cmap"]).copy()
        cmap.set_bad(color="#E2E8F0")

        for row in range(5):
            ax = axes[row, col]
            arr_raw = wrapped[row]
            if it["cmap"] == "inferno":
                lo, hi = np.nanpercentile(arr_raw, [2, 98])
                arr = np.clip((arr_raw - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
            else:
                p98 = max(float(np.nanpercentile(np.abs(arr_raw), 98)), 0.05)
                arr = np.clip(arr_raw / p98, -1.0, 1.0)
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            shading = "nearest" if np.any(~np.isfinite(arr)) else "gouraud"
            pcm = ax.pcolormesh(P, R, np.ma.masked_invalid(arr), cmap=cmap, vmin=vmin, vmax=vmax, shading=shading)
            ax.set_rlim(0.0, rmax)
            ax.set_rticks([math.tan(0.5 * math.radians(t)) for t in rticks_deg])
            ax.set_yticklabels([f"{t}°" for t in rticks_deg], fontsize=6.4, color="#1F2937" if it["cmap"] != "inferno" else "#F8FAFC")
            ax.set_rlabel_position(22.5)
            ax.set_thetagrids([0, 90, 180, 270], labels=["0°", "90°", "180°", "270°"], fontsize=6.6)
            ax.tick_params(axis="x", pad=1)
            ax.grid(color="#334155" if it["cmap"] != "inferno" else "#CBD5E1", lw=0.45, ls="--", alpha=0.55)
            if row == 0:
                ax.set_title(f"{it['title']}\n{badges[row]}", fontsize=8.2, fontweight="bold", pad=11)
            else:
                ax.set_title(badges[row], fontsize=7.3, fontweight="bold", pad=9)
            if it["key"] == "ag001" and row == 0:
                ax.plot([math.radians(45.0)], [math.tan(0.5 * math.radians(54.7))], "^", ms=5.5, mfc="none", mec="#FDE047", mew=1.3)
                ax.plot([math.radians(90.0)], [math.tan(0.5 * math.radians(45.0))], "o", ms=5.5, mfc="none", mec="#38BDF8", mew=1.3)
                pcm_ag = pcm
            if it["key"] == "mos2" and row == 2:
                pcm_rdbu = pcm

    fig.suptitle(
        "5-Row 2D Stereographic XPD Audit: Experiment vs Paper Sim vs korringa+Taris vs Fresh EDAC vs MsSpec (1°×1°)",
        fontsize=12.6, fontweight="bold", y=0.988,
    )
    fig.subplots_adjust(left=0.140, right=0.932, bottom=0.025, top=0.930, wspace=0.33, hspace=0.34)
    for row, lbl in enumerate(row_labels):
        pos_ax = axes[row, 0].get_position()
        fig.text(0.010, 0.5 * (pos_ax.y0 + pos_ax.y1), lbl, va="center", ha="left", fontsize=8.8, fontweight="bold", color="#111827")

    if pcm_ag is not None:
        cb_ag_ax = fig.add_axes([0.106, 0.06, 0.008, 0.84])
        cb_ag = fig.colorbar(pcm_ag, cax=cb_ag_ax)
        cb_ag.ax.tick_params(labelsize=6.5)
        cb_ag.ax.yaxis.set_ticks_position("left")
        cb_ag.ax.yaxis.set_label_position("left")
        cb_ag.set_label("Per-panel normalized χ (p2–p98)", fontsize=8.0, labelpad=4)
    if pcm_rdbu is not None:
        cb_rd_ax = fig.add_axes([0.955, 0.06, 0.009, 0.84])
        cb_rd = fig.colorbar(pcm_rdbu, cax=cb_rd_ax)
        cb_rd.ax.tick_params(labelsize=6.8)
        cb_rd.set_label("Per-panel normalized χ / χ₉₈", fontsize=8.5)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _plot_4way_polar_cuts(ag_item: Dict[str, Any], pore_item: Dict[str, Any], wire_item: Dict[str, Any], mos2_item: Dict[str, Any], cofe: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.0), dpi=180)
    axf = axes.ravel()

    # (a) CO/Fe(001) Saiki 1989
    ax = axf[0]
    x = np.array(cofe["x"], dtype=np.float64)
    ax.plot(x, cofe["exp"], "o", color="#111827", ms=2.8, label="Experiment")
    ax.plot(x, cofe["taris"], "-", color="#0072B2", lw=1.8, label="korringa+Taris")
    if cofe.get("edac") is not None:
        ax.plot(x, cofe["edac"], "--", color="#009E73", lw=1.5, label="EDAC")
    tv = cofe["taris_vs_exp"]
    ax.set_title(f"(a) CO/Fe(001) [100] Polar (1202 eV)\n[KT r={tv['pearson_r']:.2f}, R_P={tv['pendry_rp']:.2f}]", fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Polar angle θ (°)"); ax.set_ylabel("Rel. modulation")

    # (b) Ag(001) theta=44 deg <101> azimuthal cut: Exp + KT + EDAC + MsSpec
    ax = axf[1]
    a44 = ag_item["az_44"]
    ax.plot(a44["phi"], a44["exp"], "o", color="#111827", ms=3.0, alpha=0.8, label="Exp (θ=44°)")
    ph91 = np.arange(91)
    ax.plot(ph91, ag_item["kt_disc"][44, :91], "-", color="#0072B2", lw=1.8, label="korringa+Taris (l=16, R=10.5)")
    ax.plot(ph91, ag_item["edac_disc"][44, :91], "--", color="#009E73", lw=1.5, label="EDAC (l=20, R=10.5)")
    ax.plot(ph91, ag_item["msspec_disc"][44, :91], ":", color="#D55E00", lw=1.7, label="MsSpec (R=7.0)")
    ax.set_title("(b) Ag(001) θ=44° ⟨101⟩ Ring (4-Code)", fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Crystal azimuth φ − φ₀ (°)"); ax.set_ylabel("χ")

    # (c) Ag(001) [110] polar theta scan: Exp + KT + EDAC + MsSpec
    ax = axf[2]
    th_ag = ag_item["th_grid"]
    ax.plot(th_ag, ag_item["exp_disc"][:, 45], "o", color="#111827", ms=2.2, alpha=0.75, label="Exp (C4-folded)")
    ax.plot(th_ag, ag_item["kt_disc"][:, 45], "-", color="#0072B2", lw=1.8, label="korringa+Taris")
    ax.plot(th_ag, ag_item["edac_disc"][:, 45], "--", color="#009E73", lw=1.5, label="EDAC")
    ax.plot(th_ag, ag_item["msspec_disc"][:, 45], ":", color="#D55E00", lw=1.7, label="MsSpec")
    ax.set_title("(c) Ag(001) [110] Polar θ Scan (1,118.7 eV)", fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Polar angle θ (°)"); ax.set_ylabel("χ(θ)")

    # (d) & (e) h-BN/Rh(111) Pore & Wire: Exp + KT + Fresh EDAC + Published EDAC + MsSpec
    for idx, (it, lbl) in enumerate(((pore_item, "Pore"), (wire_item, "Wire")), start=3):
        ax = axf[idx]
        jp = int(np.argmax(np.nanstd(it["exp_disc"], axis=0)))
        th_h = it["th_grid"]
        ax.plot(th_h, it["exp_disc"][:, jp], "o", color="#111827", ms=2.5, label="Experiment")
        ax.plot(th_h, it["kt_disc"][:, jp], "-", color="#0072B2", lw=1.7, label="korringa+Taris")
        ax.plot(th_h, it["edac_disc"][:, jp], "--", color="#009E73", lw=1.5, label="Fresh EDAC")
        ax.plot(th_h, it["pub_edac_disc"][:, jp], "-.", color="#64748B", lw=1.2, alpha=0.85, label="Pub EDAC (2020)")
        ax.plot(th_h, it["msspec_disc"][:, jp], ":", color="#D55E00", lw=1.7, label="MsSpec (boss_opt)")
        ax.set_title(f"({'de'[idx-3]}) h-BN/Rh(111) {lbl} Polar θ (φ={jp}°)", fontsize=9.0, fontweight="bold")
        ax.set_xlabel("Polar angle θ (°)"); ax.set_ylabel("χ(θ)")

    # (f) 2H-MoS2/Au(111) θ=48° 4-code azimuthal cut
    ax = axf[5]
    mc = mos2_item["az_48"]
    ph360 = np.arange(360)
    ax.plot(mc["phi"][::5], mc["exp"][::5], "o", color="#111827", ms=2.4, alpha=0.75, label="Exp (Bana 2018)")
    ax.plot(ph360, mos2_item["kt_disc"][48], "-", color="#0072B2", lw=1.7, label="korringa+Taris (l=14)")
    ax.plot(ph360, mos2_item["edac_disc"][48], "--", color="#009E73", lw=1.5, label="EDAC (l=14)")
    ax.plot(ph360, mos2_item["msspec_disc"][48], ":", color="#D55E00", lw=1.7, label="MsSpec MT (l=14)")
    ax.set_title("(f) 2H-MoS₂ Mo 3d θ=48° Cut (4-Code, 130 eV)", fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Sample azimuth φ (°)"); ax.set_ylabel("χ(φ)")

    for ax in axf:
        ax.grid(alpha=0.28, lw=0.6)
        ax.legend(fontsize=6.9, loc="best", framealpha=0.90)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("4-Code Polar (θ) & Azimuthal Cuts: Experiment vs korringa+Taris vs EDAC vs MsSpec", fontsize=12.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    t_all = time.perf_counter()
    print("=== 4-Code Publication Stereographic Suite (Exp / korringa+Taris / EDAC / MsSpec) ===", flush=True)

    # 1. Ag(001) ---------------------------------------------------------------
    print("  [1/5] Ag(001) (KT R=10.5 l=16 | EDAC R=10.5 l=20 o=4 par | MsSpec R=7.0)...", flush=True)
    ag_kt = sp.run_ag001()
    th_f_ag = ag_kt["th_grid"]
    z_ag = np.load(sp.DATA_AG001_NPZ)
    th_e_ag, ph_e_ag, chi_e_ag = np.asarray(z_ag["theta"], float), np.asarray(z_ag["phi"], float) % 360.0, np.asarray(z_ag["chi_exp"], float)
    imfp_ag = tpp2m_imfp_A(1118.70, material="Ag")
    th_ed_ag = np.linspace(0.0, 70.0, 36)
    ag_ed_tot = np.zeros((36, 45), dtype=np.float64)
    t_ag0 = time.perf_counter()

    def _ag_job(args: Tuple[int, str]) -> Tuple[int, np.ndarray]:
        pidx, pol_s = args
        cl_a, depth = sp._build_ag001_layer(10.5, pidx, 20)
        w_p, _ = _run_edac_2d(
            cl_a.positions, list(cl_a.symbols), cl_a.emitter_index,
            "3d", 1118.70, 12.0, depth, 20, 225.0, imfp_ag,
            0.0, 70.0, 36, 0.0, 88.0, 45,
            orders=4, pol=pol_s, surface_on=True, movable=False,
        )
        # EDAC already applies exp(-(z_surf - z_a)/imfp) internally (edac.cpp:14007)
        return pidx, 0.5 * w_p

    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        for _, arr_p in ex.map(_ag_job, [(p, pl) for p in range(6) for pl in ("LPx", "LPy")]):
            ag_ed_tot += arr_p
    dt_ag_ed = (time.perf_counter() - t_ag0) * 1000.0
    ag_ed_1 = _sym_mirror_1deg(_edac_wedge_to_1deg(th_ed_ag, 2.0, 4, ag_ed_tot, th_f_ag, sigma_deg=1.5), 0.0)
    _, ag_ed_p0, ag_ed_r, ag_ed_ra = _align_ag001_raw(ag_ed_1, th_f_ag, th_e_ag, ph_e_ag, chi_e_ag)
    # Keep EDAC disc directly in the exact [100] crystal frame (same frame as Conv_EYE R=10.5, Experiment, KT, MsSpec)
    ag_ed_al = ag_ed_1
    z_ag_ms = np.load(AG_MAPS_NPZ)
    ag_paper_src = np.asarray(z_ag_ms["chi2d_R10p5_fine_aa"], float)[:71, :360]
    ag_paper_r = sp._pearson_r(ag_paper_src, ag_kt["exp_disc"])
    ag_ms_src = np.asarray(z_ag_ms["chi2d_R7p0_fine_aa"], float)[:71, :360]  # (71, 360)
    ag_ms_r = sp._pearson_r(ag_ms_src, ag_kt["exp_disc"])
    ag_ms_ra = sp._ra_metric(ag_ms_src, ag_kt["exp_disc"])
    ag_kt_vp = sp._pearson_r(ag_kt["sim_disc"], ag_paper_src)
    ag_ed_vp = sp._pearson_r(ag_ed_al, ag_paper_src)
    ag_ms_vp = sp._pearson_r(ag_ms_src, ag_paper_src)
    ag_item = {
        "key": "ag001", "title": "Ag(001) Ag 3d₅/₂ (1,118.7 eV)", "cmap": "inferno",
        "th_grid": th_f_ag, "ph_grid": np.arange(360.0),
        "exp_disc": ag_kt["exp_disc"], "paper_sim_disc": ag_paper_src,
        "kt_disc": ag_kt["sim_disc"], "edac_disc": ag_ed_al, "msspec_disc": ag_ms_src,
        "az_44": ag_kt["az_44"],
        "badge_exp": "Liang 2018 (2,050 pts)",
        "badge_paper": f"Conv_EYE R=10.5Å (r={ag_paper_r:.3f})",
        "badge_kt": f"r={ag_kt['metrics']['r_c4_map']:.3f} (vs R10.5 {ag_kt_vp:.2f})",
        "badge_edac": f"r={ag_ed_r:.3f} (vs R10.5 {ag_ed_vp:.2f})",
        "badge_ms": f"r={ag_ms_r:.3f} (vs R10.5 {ag_ms_vp:.2f})",
        "metrics": {
            "kt": ag_kt["metrics"],
            "paper_sim": {"source": "Conv_EYE chi2d_R10p5_fine_aa (Liang 2018 has no published sim)", "r_c4_map": sp._rfloat(ag_paper_r)},
            "edac": {"r_raw": sp._rfloat(ag_ed_r), "R_a_raw": sp._rfloat(ag_ed_ra), "phi0_deg": ag_ed_p0, "r_c4_map": sp._rfloat(sp._pearson_r(ag_ed_al, ag_kt["exp_disc"])), "r_vs_paper": sp._rfloat(ag_ed_vp), "wall_ms": sp._rfloat(dt_ag_ed, 1)},
            "msspec": {"r_c4_map": sp._rfloat(ag_ms_r), "R_a_c4": sp._rfloat(ag_ms_ra), "r_vs_paper": sp._rfloat(ag_ms_vp), "source": "Conv_EYE chi2d_R7p0_fine_aa"},
            "kt_vs_paper_r": sp._rfloat(ag_kt_vp),
            "kt_vs_edac_r": sp._rfloat(sp._pearson_r(ag_kt["sim_disc"], ag_ed_al)),
            "kt_vs_msspec_r": sp._rfloat(sp._pearson_r(ag_kt["sim_disc"], ag_ms_src)),
        },
    }
    print(f"    -> Ag(001) KT r_c4={ag_kt['metrics']['r_c4_map']:.3f} | EDAC r={ag_ed_r:.3f} ({dt_ag_ed:.0f} ms) | MsSpec r_c4={ag_ms_r:.3f}", flush=True)

    # 2 & 3. h-BN/Rh(111) Pore & Wire ------------------------------------------
    print("  [2-3/5] h-BN/Rh(111) Pore & Wire (KT + Fresh SI EDAC + Pub EDAC + MsSpec)...", flush=True)
    pore_kt, wire_kt = sp.run_delima2020()
    z_dl = np.load(sp.DATA_DELIMA_NPZ)
    hb_ms = json.loads(HBN_BOSS_JSON.read_text(encoding="utf-8"))

    # Pore fresh EDAC (de Lima 2020 SI Table 1 + exact PEARL geometry: surface on, movable beta=60, LPx, dmax=5.5, imfp=5.5, V0=24, TD=496, l=10, o=8)
    th_p, mp = np.asarray(z_dl["th_pore"], float), np.asarray(z_dl["pore_exp_mask"], bool)
    p_exp, p_pub = np.asarray(z_dl["pore_exp_chi_ring"], float), np.asarray(z_dl["pore_sim_chi_ring"], float)
    cl_p_ase = rve.build_hbn_rh111_cluster(n_atoms=160, site="pore", d_n_rh=2.19, corrugated=False, d_nb_override=0.07, matched_abn=False)
    pp = cl_p_ase.get_positions() - cl_p_ase.get_positions()[0]
    ps = cl_p_ase.get_chemical_symbols()
    kp_m = np.linalg.norm(pp, axis=1) <= 9.0
    pp, ps = pp[kp_m], [ps[i] for i in range(len(ps)) if kp_m[i]]
    th_p2 = np.linspace(4.0, 68.0, 33)
    p_ed_w, dt_p_ed = _run_edac_2d(
        pp, ps, 0, "1s", 162.0, 24.0, 0.95, 10, 496.0, 5.5,
        4.0, 68.0, 33, 0.0, 118.0, 60,
        orders=8, pol="LPx", surface_on=True, movable=True, beta_deg=60.0, dmax=5.50,
    )
    p_ed_1 = _sym_mirror_1deg(_edac_wedge_to_1deg(th_p2, 2.0, 3, p_ed_w, th_p, twin=0.30, sigma_deg=2.0), 90.0)
    p_ed_al, _, p_ed_r, _ = sp._best_align_1deg(p_ed_1, p_exp, mask=mp, step=1)
    _, _, p_ed_vs_pub, _ = sp._best_align_1deg(p_ed_1, p_pub, mask=mp, step=1)
    p_pub_al, _, p_pub_r, _ = sp._best_align_1deg(p_pub, p_exp, mask=mp, step=1)
    rec_p = hb_ms["stage_b"]["opt_160_record"]
    p_ms_1 = _resample_scattered_to_1deg(np.asarray(rec_p["theta"], float), np.asarray(rec_p["phi"], float), np.asarray(rec_p["cross_section"], float), th_p, twin=0.35, sigma_deg=2.5)
    p_ms_al, _, p_ms_r, _ = sp._best_align_1deg(p_ms_1, p_exp, mask=mp, step=1)
    p_kt_vp = sp._pearson_r(pore_kt["sim_disc"][mp], p_pub_al[mp])
    p_ms_vp = sp._pearson_r(p_ms_al[mp], p_pub_al[mp])
    pore_item = {
        "key": "hbn_pore", "title": "h-BN/Rh(111) Pore N 1s", "cmap": "RdBu_r",
        "th_grid": th_p, "ph_grid": np.arange(360.0),
        "exp_disc": p_exp, "paper_sim_disc": p_pub_al,
        "kt_disc": pore_kt["sim_disc"], "edac_disc": p_ed_al, "pub_edac_disc": p_pub_al, "msspec_disc": p_ms_al,
        "badge_exp": "de Lima 2020 Fig. 2(a)",
        "badge_paper": f"Fig. 2(b) EDAC (r={p_pub_r:.3f})",
        "badge_kt": f"r={pore_kt['metrics']['r_exp']:.3f} (vs pub {p_kt_vp:.2f})",
        "badge_edac": f"r={p_ed_r:.3f} (vs pub {p_ed_vs_pub:.2f})",
        "badge_ms": f"r={p_ms_r:.3f} (vs pub {p_ms_vp:.2f})",
        "metrics": {
            "kt": {**pore_kt["metrics"], "r_vs_paper_sim": sp._rfloat(p_kt_vp)},
            "paper_sim": {"source": "de Lima 2020 Fig. 2(b) published EDAC", "r_exp": sp._rfloat(p_pub_r)},
            "edac_fresh": {"r_exp": sp._rfloat(p_ed_r), "R_chi": sp._rfloat(sp._rchi(p_ed_al[mp], p_exp[mp])), "r_vs_pub_edac": sp._rfloat(p_ed_vs_pub), "pub_edac_r_exp": sp._rfloat(p_pub_r), "wall_ms": sp._rfloat(dt_p_ed, 1)},
            "msspec": {"r_exp": sp._rfloat(p_ms_r), "R_chi": sp._rfloat(sp._rchi(p_ms_al[mp], p_exp[mp])), "r_vs_paper_sim": sp._rfloat(p_ms_vp), "source": "hbn_boss_opt stage_b opt_160_record"},
        },
    }
    print(f"    -> Pore KT r={pore_kt['metrics']['r_exp']:.3f} | EDAC fresh r={p_ed_r:.3f} (vs pub {p_ed_vs_pub:.3f}, {dt_p_ed:.0f} ms) | MsSpec r={p_ms_r:.3f}", flush=True)

    # Wire fresh EDAC (de Lima 2020 SI Table 1 per-site + exact PEARL geometry: surface on, movable beta=60, LPx, dmax=5.0, d_nb=-0.01, l=10, o=8)
    th_w, mw = np.asarray(z_dl["th_wire"], float), np.asarray(z_dl["wire_exp_mask"], bool)
    w_exp, w_pub = np.asarray(z_dl["wire_exp_chi_ring"], float), np.asarray(z_dl["wire_sim_chi_ring"], float)
    th_w2 = np.linspace(4.0, 82.0, 40)
    w_ed_sum = np.zeros((40, 60), dtype=np.float64)
    dt_w_ed = 0.0
    for site, v0_s, td_s, zs_s, imfp_s in (
        ("wire_hcp", 25.0, 248.0, 0.95, 3.81),
        ("wire_fcc", 18.0, 181.0, 0.94, 3.69),
    ):
        cl_w_ase = rve.build_hbn_rh111_cluster(n_atoms=160, site=site, d_n_rh=2.94, corrugated=False, d_nb_override=-0.01, matched_abn=False)
        wp = cl_w_ase.get_positions() - cl_w_ase.get_positions()[0]
        ws = cl_w_ase.get_chemical_symbols()
        kw_m = np.linalg.norm(wp, axis=1) <= 9.0
        wp, ws = wp[kw_m], [ws[i] for i in range(len(ws)) if kw_m[i]]
        ww, dtw = _run_edac_2d(
            wp, ws, 0, "1s", 162.7, v0_s, zs_s, 10, td_s, imfp_s,
            4.0, 82.0, 40, 0.0, 118.0, 60,
            orders=8, pol="LPx", surface_on=True, movable=True, beta_deg=60.0, dmax=5.00,
        )
        w_ed_sum += 0.5 * ww
        dt_w_ed += dtw
    w_ed_1 = _sym_mirror_1deg(_edac_wedge_to_1deg(th_w2, 2.0, 3, w_ed_sum, th_w, twin=0.30, sigma_deg=2.0), 90.0)
    w_ed_al, _, w_ed_r, _ = sp._best_align_1deg(w_ed_1, w_exp, mask=mw, step=1)
    _, _, w_ed_vs_pub, _ = sp._best_align_1deg(w_ed_1, w_pub, mask=mw, step=1)
    w_pub_al, _, w_pub_r, _ = sp._best_align_1deg(w_pub, w_exp, mask=mw, step=1)
    rec_w = hb_ms["stage_c"]["opt_160_record"]
    w_ms_1 = _resample_scattered_to_1deg(np.asarray(rec_w["theta"], float), np.asarray(rec_w["phi"], float), np.asarray(rec_w["cross_section"], float), th_w, twin=0.35, sigma_deg=2.5)
    w_ms_al, _, w_ms_r, _ = sp._best_align_1deg(w_ms_1, w_exp, mask=mw, step=1)
    w_kt_vp = sp._pearson_r(wire_kt["sim_disc"][mw], w_pub_al[mw])
    w_ms_vp = sp._pearson_r(w_ms_al[mw], w_pub_al[mw])
    wire_item = {
        "key": "hbn_wire", "title": "h-BN/Rh(111) Wire N 1s", "cmap": "RdBu_r",
        "th_grid": th_w, "ph_grid": np.arange(360.0),
        "exp_disc": w_exp, "paper_sim_disc": w_pub_al,
        "kt_disc": wire_kt["sim_disc"], "edac_disc": w_ed_al, "pub_edac_disc": w_pub_al, "msspec_disc": w_ms_al,
        "badge_exp": "de Lima 2020 Fig. 2(e)",
        "badge_paper": f"Fig. 2(f) EDAC (r={w_pub_r:.3f})",
        "badge_kt": f"r={wire_kt['metrics']['r_exp']:.3f} (vs pub {w_kt_vp:.2f})",
        "badge_edac": f"r={w_ed_r:.3f} (vs pub {w_ed_vs_pub:.2f})",
        "badge_ms": f"r={w_ms_r:.3f} (vs pub {w_ms_vp:.2f})",
        "metrics": {
            "kt": {**wire_kt["metrics"], "r_vs_paper_sim": sp._rfloat(w_kt_vp)},
            "paper_sim": {"source": "de Lima 2020 Fig. 2(f) published EDAC", "r_exp": sp._rfloat(w_pub_r)},
            "edac_fresh": {"r_exp": sp._rfloat(w_ed_r), "R_chi": sp._rfloat(sp._rchi(w_ed_al[mw], w_exp[mw])), "r_vs_pub_edac": sp._rfloat(w_ed_vs_pub), "pub_edac_r_exp": sp._rfloat(w_pub_r), "wall_ms": sp._rfloat(dt_w_ed, 1)},
            "msspec": {"r_exp": sp._rfloat(w_ms_r), "R_chi": sp._rfloat(sp._rchi(w_ms_al[mw], w_exp[mw])), "r_vs_paper_sim": sp._rfloat(w_ms_vp), "source": "hbn_boss_opt stage_c opt_160_record"},
        },
    }
    print(f"    -> Wire KT r={wire_kt['metrics']['r_exp']:.3f} | EDAC fresh r={w_ed_r:.3f} (vs pub {w_ed_vs_pub:.3f}, {dt_w_ed:.0f} ms) | MsSpec r={w_ms_r:.3f}", flush=True)

    # 4. 2H-MoS2/Au(111) -------------------------------------------------------
    print("  [4/5] 2H-MoS2/Au(111) (KT R=10 l=14 b=70 | EDAC SuperESCA R=10 V0=6 l=14 b=70 LPx | MsSpec MT l=14)...", flush=True)
    mos2_kt = sp.run_mos2()
    th_f_m = mos2_kt["th_grid"]
    z_m = np.load(sp.DATA_MOS2_NPZ)
    r_d_m, az_d_m, chi_r_m = np.asarray(z_m["r_disc"], float), np.asarray(z_m["azimuth_deg"], float) % 360.0, np.asarray(z_m["chi"], float)
    th_d_m = np.degrees(2.0 * np.arctan(r_d_m * math.tan(0.5 * math.radians(79.3))))
    cl_m = sp._build_tmd("Mo", 3.170, 1.585, "3d", radius_A=10.0, l_max=14)
    th_m2 = np.linspace(0.0, 70.0, 36)
    m_ed_w, dt_m_ed = _run_edac_2d(
        cl_m.positions, list(cl_m.symbols), cl_m.emitter_index,
        "3d", 130.0, 6.0, 1.585, 14, 475.0, tpp2m_imfp_A(130.0, material="Mo"),
        0.0, 70.0, 36, 0.0, 118.0, 60,
        orders=8, pol="LPx", surface_on=True, movable=True, beta_deg=70.0,
    )
    m_ed_1 = _sym_mirror_1deg(_edac_wedge_to_1deg(th_m2, 2.0, 3, m_ed_w, th_f_m, sigma_deg=2.0), 30.0)
    m_ed_al, _, _, m_ed_r, m_ed_rc = _align_mos2_px(m_ed_1, th_f_m, th_d_m, az_d_m, chi_r_m)
    z_m_fp = np.load(FP_MOS2_CACHE)
    m_ms_src = np.asarray(z_m_fp["mos2_X_mt_s2"], float)  # (24, 181)
    m_ms_th = np.asarray(z_m_fp["mos2_th_fpms"], float)
    m_ms_1 = sp._upsample_to_1deg(m_ms_th, 2.0, m_ms_src[:, :180], th_f_m)
    m_ms_al, _, _, m_ms_r, m_ms_rc = _align_mos2_px(m_ms_1, th_f_m, th_d_m, az_d_m, chi_r_m)
    # Bana 2018 Fig. 3(c) published EDAC grey sector (77,338 px)
    r_g_m, az_g_m, chi_g_m = np.asarray(z_m["r_grey"], float), np.asarray(z_m["az_grey"], float) % 360.0, np.asarray(z_m["chi_grey"], float)
    th_g_m = np.degrees(2.0 * np.arctan(r_g_m * math.tan(0.5 * math.radians(79.3))))
    th_bm = np.arange(0.0, 72.0, 2.0); ph_bm = np.arange(0.0, 362.0, 2.0)
    accm = np.zeros((th_bm.size - 1, ph_bm.size - 1)); cntm = np.zeros((th_bm.size - 1, ph_bm.size - 1), dtype=np.int64)
    itm = np.clip(np.searchsorted(th_bm, th_g_m) - 1, 0, accm.shape[0] - 1)
    ipm = np.clip(np.searchsorted(ph_bm, az_g_m) - 1, 0, accm.shape[1] - 1)
    np.add.at(accm, (itm, ipm), chi_g_m); np.add.at(cntm, (itm, ipm), 1)
    m_grey_2 = np.where(cntm > 0, accm / np.maximum(cntm, 1), np.nan)
    rgi_mg = RegularGridInterpolator((0.5 * (th_bm[:-1] + th_bm[1:]), np.append(0.5 * (ph_bm[:-1] + ph_bm[1:]), 361.0)), np.hstack([m_grey_2, m_grey_2[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
    m_paper_1 = rgi_mg(np.stack(np.meshgrid(th_f_m, np.arange(360.0), indexing="ij"), axis=-1))
    m_kt_vp = sp._pearson_r(mos2_kt["sim_disc"], m_paper_1)
    m_ed_vp = sp._pearson_r(m_ed_al, m_paper_1)
    m_ms_vp = sp._pearson_r(m_ms_al, m_paper_1)
    mos2_item = {
        "key": "mos2", "title": "2H-MoS₂/Au(111) Mo 3d (130 eV)", "cmap": "RdBu_r",
        "th_grid": th_f_m, "ph_grid": np.arange(360.0),
        "exp_disc": mos2_kt["exp_disc"], "paper_sim_disc": m_paper_1,
        "kt_disc": mos2_kt["sim_disc"], "edac_disc": m_ed_al, "msspec_disc": m_ms_al,
        "az_48": mos2_kt["az_cuts"][48],
        "badge_exp": "Bana 2018 (38,999 px)",
        "badge_paper": "Fig. 3(c) grey EDAC (77k px)",
        "badge_kt": f"r={mos2_kt['metrics']['r_38999px']:.3f} (vs pub {m_kt_vp:.2f})",
        "badge_edac": f"r={m_ed_r:.3f} (vs pub {m_ed_vp:.2f})",
        "badge_ms": f"r={m_ms_r:.3f} (vs pub {m_ms_vp:.2f})",
        "metrics": {
            "kt": {**mos2_kt["metrics"], "r_vs_paper_sim": sp._rfloat(m_kt_vp)},
            "paper_sim": {"source": "Bana 2018 Fig. 3(c) grey EDAC (77,338 px)"},
            "edac": {"r_38999px": sp._rfloat(m_ed_r), "R_chi_38999px": sp._rfloat(m_ed_rc), "r_vs_paper_sim": sp._rfloat(m_ed_vp), "wall_ms": sp._rfloat(dt_m_ed, 1)},
            "msspec": {"r_38999px": sp._rfloat(m_ms_r), "R_chi_38999px": sp._rfloat(m_ms_rc), "r_vs_paper_sim": sp._rfloat(m_ms_vp), "source": "FULL_POTENTIAL mos2_X_mt_s2 (l=14)"},
            "kt_vs_edac_r": sp._rfloat(sp._pearson_r(mos2_kt["sim_disc"], m_ed_al)),
            "kt_vs_msspec_r": sp._rfloat(sp._pearson_r(mos2_kt["sim_disc"], m_ms_al)),
        },
    }
    print(f"    -> MoS2 KT r={mos2_kt['metrics']['r_38999px']:.3f} | EDAC r={m_ed_r:.3f} ({dt_m_ed:.0f} ms) | MsSpec r={m_ms_r:.3f}", flush=True)

    # 5. 2H-WS2/Au(111) --------------------------------------------------------
    print("  [5/5] 2H-WS2/Au(111) (KT R=8 l=12 b=-70 | EDAC SuperESCA R=8 V0=8 l=12 b=70 LPx | MsSpec MT)...", flush=True)
    ws2_kt = sp.run_ws2()
    th_f_w = ws2_kt["th_grid"]
    z_w = np.load(sp.DATA_WS2_NPZ)
    tb, pb = np.asarray(z_w["TB"]), np.asarray(z_w["PB"])
    chi_o = np.asarray(z_w["chi_orange"], float)
    rgi_wo = RegularGridInterpolator((0.5 * (tb[:-1] + tb[1:]), np.append(0.5 * (pb[:-1] + pb[1:]), 361.0)), np.hstack([chi_o, chi_o[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
    exp_wo1 = rgi_wo(np.stack(np.meshgrid(th_f_w, np.arange(360.0), indexing="ij"), axis=-1))
    cl_w = sp._build_tmd("W", 3.153, 1.571, "4f", radius_A=8.0, l_max=12)
    th_ws2 = np.linspace(1.0, 71.0, 36)
    w_tmd_ed, dt_wt_ed = _run_edac_2d(
        cl_w.positions, list(cl_w.symbols), cl_w.emitter_index,
        "4f", 137.0, 8.0, 1.571, 12, 450.0, tpp2m_imfp_A(137.0, material="W"),
        1.0, 71.0, 36, 0.0, 118.0, 60,
        orders=8, pol="LPx", surface_on=True, movable=True, beta_deg=70.0,
    )
    w_tmd_ed1 = _sym_mirror_1deg(_edac_wedge_to_1deg(th_ws2, 2.0, 3, w_tmd_ed, th_f_w, sigma_deg=1.5), 30.0)
    w_tmd_ed_al, _, w_tmd_ed_r, _ = sp._best_align_1deg(w_tmd_ed1, exp_wo1, step=1)
    w_tmd_ed_rc = sp._rchi(w_tmd_ed_al, exp_wo1)
    z_w_fp = np.load(FP_WS2_CACHE)
    w_ms_src = np.asarray(z_w_fp["ws2_mt"], float)  # (33, 180)
    w_ms_th = np.asarray(z_w_fp["ws2_tc"], float)
    w_ms_ph = np.asarray(z_w_fp["ws2_pc"], float)
    # Use nearest-neighbor RegularGridInterpolator so any masked NaN rows stay NaN safely
    if np.all(np.isfinite(w_ms_src)):
        w_ms_1 = sp._upsample_to_1deg(w_ms_th, 2.0, w_ms_src, np.clip(th_f_w, float(w_ms_th.min()), float(w_ms_th.max())))
    else:
        rgi_wm = RegularGridInterpolator(
            (w_ms_th, np.append(w_ms_ph, w_ms_ph[0] + 360.0)),
            np.hstack([w_ms_src, w_ms_src[:, :1]]),
            method="nearest", bounds_error=False, fill_value=np.nan,
        )
        w_ms_1 = rgi_wm(np.stack(np.meshgrid(th_f_w, np.arange(360.0), indexing="ij"), axis=-1))
    w_ms_al, _, w_ms_r, _ = sp._best_align_1deg(w_ms_1, exp_wo1, step=1)
    w_ms_rc = sp._rchi(w_ms_al, exp_wo1)
    # Bignardi 2019 Fig. 2(a) published EDAC grey sector ONLY (4,041 bins; orange ONLY = Experiment!)
    chi_wg = np.asarray(z_w["chi_grey"], float)
    rgi_wg = RegularGridInterpolator((0.5 * (tb[:-1] + tb[1:]), np.append(0.5 * (pb[:-1] + pb[1:]), 361.0)), np.hstack([chi_wg, chi_wg[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
    exp_wg1 = rgi_wg(np.stack(np.meshgrid(th_f_w, np.arange(360.0), indexing="ij"), axis=-1))
    w_kt_vp = sp._pearson_r(ws2_kt["sim_disc"], exp_wg1)
    w_ed_vp = sp._pearson_r(w_tmd_ed_al, exp_wg1)
    w_ms_vp = sp._pearson_r(w_ms_al, exp_wg1)
    ws2_item = {
        "key": "ws2", "title": "2H-WS₂/Au(111) W 4f (137 eV)", "cmap": "RdBu_r",
        "th_grid": th_f_w, "ph_grid": np.arange(360.0),
        "exp_disc": exp_wo1, "paper_sim_disc": exp_wg1,
        "kt_disc": ws2_kt["sim_disc"], "edac_disc": w_tmd_ed_al, "msspec_disc": w_ms_al,
        "badge_exp": "Bignardi 2019 (orange only)",
        "badge_paper": "Fig. 2(a) grey EDAC (4,041)",
        "badge_kt": f"r={ws2_kt['metrics']['r_orange']:.3f} (vs pub {w_kt_vp:.2f})",
        "badge_edac": f"r={w_tmd_ed_r:.3f} (vs pub {w_ed_vp:.2f})",
        "badge_ms": f"r={w_ms_r:.3f} (vs pub {w_ms_vp:.2f})",
        "metrics": {
            "kt": {**ws2_kt["metrics"], "r_vs_paper_sim": sp._rfloat(w_kt_vp)},
            "paper_sim": {"source": "Bignardi 2019 Fig. 2(a) grey EDAC (4,041 bins)"},
            "edac": {"r_orange": sp._rfloat(w_tmd_ed_r), "R_chi_orange": sp._rfloat(w_tmd_ed_rc), "r_vs_paper_sim": sp._rfloat(w_ed_vp), "wall_ms": sp._rfloat(dt_wt_ed, 1)},
            "msspec": {"r_orange": sp._rfloat(w_ms_r), "R_chi_orange": sp._rfloat(w_ms_rc), "r_vs_paper_sim": sp._rfloat(w_ms_vp), "source": "FULL_POTENTIAL ws2_mt"},
            "kt_vs_edac_r": sp._rfloat(sp._pearson_r(ws2_kt["sim_disc"], w_tmd_ed_al)),
            "kt_vs_msspec_r": sp._rfloat(sp._pearson_r(ws2_kt["sim_disc"], w_ms_al)),
        },
    }
    print(f"    -> WS2 KT r={ws2_kt['metrics']['r_orange']:.3f} | EDAC r={w_tmd_ed_r:.3f} ({dt_wt_ed:.0f} ms) | MsSpec r={w_ms_r:.3f}", flush=True)

    exp_d = json.loads(EXP_GROUNDED_JSON.read_text(encoding="utf-8"))
    cofe = exp_d["systems"]["co_fe001"]

    png_stereo = _FINAL_DIR / "experimental_stereographic_4systems.png"
    png_polar = _FINAL_DIR / "experimental_polar_theta_scans.png"
    _plot_5x5_stereographic([ag_item, pore_item, wire_item, mos2_item, ws2_item], png_stereo)
    _plot_4way_polar_cuts(ag_item, pore_item, wire_item, mos2_item, cofe, png_polar)

    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "korringa_version": kp.__version__,
        "taris_version": taris.__version__,
        "codes_compared": ["Experiment", "korringa+Taris v0.2.0", "EDAC (fresh recursion)", "MsSpec (verified MT reference)"],
        "systems": {it["key"]: it["metrics"] for it in (ag_item, pore_item, wire_item, mos2_item, ws2_item)},
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    (_FINAL_DIR / "experimental_stereo_polar.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE 4-code stereographic suite in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
