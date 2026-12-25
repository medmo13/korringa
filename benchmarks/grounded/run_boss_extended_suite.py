#!/usr/bin/env python3
"""Extended BOSS Structure Determination Suite with VESTA-Grade Visualization.

Covers three additional published experimental datasets across heavy 5d TMD
stereographic XPD, 2D/3D nanomesh interface stereographic XPD, and azimuthal
phi-scan surface-alloy LEPD (completing all four XPD scan modes alongside
energy PhD and polar theta-scans):

  - Suite C (2D Stereographic XPD): 2H-WS2/Au(111) W 4f7/2 (Bignardi 2019, 137 eV)
    recovers (a, z_S) with translucent VESTA WS6 trigonal-prismatic polyhedra.
  - Suite D (2D Stereographic Interface XPD): h-BN/Rh(111) Pore N 1s
    (de Lima 2020, 167.22 eV) recovers (d_N_Rh, d_NB) interlayer chemisorption.
  - Suite E (Azimuthal phi-Scan LEPD): Sb/Ag(111) Sb 4d (Cruguel 1997, 45 eV,
    theta=40 deg) recovers substitutional buckling (dz_Sb, V0).

Use ``--replot`` to regenerate all three figures from the saved JSON without
rerunning BOSS optimization.
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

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
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_RVE_DIR = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/manuscript/scripts")

for _p in (str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR), str(_RVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kg
from korringa import verify, viz as kviz, viz_studio as kvs
from korringa.fit import FitConfig, FitParameter, FitParameterTree, run_boss_fit
from korringa.slab import tpp2m_imfp_A
import run_vdw_2d_experiments as rve

OUT_DIR = _SCRIPT_DIR / "final_v050"
OUT_JSON = OUT_DIR / "boss_extended_suite.json"
ART_DIR = Path(_ART)

DATA_WS2_NPZ = Path(_EXT + "Full_Potential_MsSpec/03-07-2023--rad_tau/nmt_validation/solid_ws2/ws2_exp_luma.npz")
DATA_DELIMA_NPZ = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/delima2020_published_exp.npz")
PEARL_PORE_ETPI = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/pearl_raw_data/extracted/data/N1s_P1_oct16.etpi")
PEARL_WIRE_ETPI = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/pearl_raw_data/extracted/data/N1s_P2_oct16.etpi")
EXP_GROUNDED_JSON = OUT_DIR / "experimental_grounded.json"


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 5:
        return 0.0
    xm = x[m] - np.mean(x[m])
    ym = y[m] - np.mean(y[m])
    den = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    return float(np.dot(xm, ym) / den) if den > 1e-24 else 0.0


def _rchi(calc: np.ndarray, exp: np.ndarray) -> float:
    c = np.asarray(calc, dtype=np.float64).ravel()
    e = np.asarray(exp, dtype=np.float64).ravel()
    m = np.isfinite(c) & np.isfinite(e)
    if int(np.sum(m)) < 5:
        return 1.5
    cm, em = c[m], e[m]
    den = float(np.dot(cm, cm) + np.dot(em, em))
    return float(np.dot(cm - em, cm - em) / den) if den > 1e-24 else 1.5


def _wrap_interp(th_c: np.ndarray, ph_c: np.ndarray, grid: np.ndarray, method: str = "nearest", fill_value: Any = np.nan) -> RegularGridInterpolator:
    ph_pad = np.concatenate([[ph_c[-1] - 360.0], ph_c, [ph_c[0] + 360.0]])
    g_pad = np.hstack([grid[:, -1:], grid, grid[:, :1]])
    return RegularGridInterpolator((th_c, ph_pad), g_pad, method=method, bounds_error=False, fill_value=fill_value)


def _sym_mirror_1deg(grid: np.ndarray, axis_deg: float) -> np.ndarray:
    ph = np.arange(360, dtype=int)
    idx_m = np.round(2.0 * axis_deg - ph).astype(int) % 360
    return 0.5 * (grid + grid[:, idx_m])


def _shared_frame(cl_a: Any, cl_b: Any, elev: float, azim: float, w: int = 760, h: int = 580) -> tuple[np.ndarray, float]:
    pa = np.asarray(cl_a.positions, dtype=np.float64)
    pb = np.asarray(cl_b.positions, dtype=np.float64)
    p_all = np.vstack([pa, pb])
    c_sh = 0.5 * (p_all.min(axis=0) + p_all.max(axis=0))
    _, ha, _ = kviz.compute_camera_frame(cl_a, elev_deg=elev, azim_deg=azim, width=w, height=h, style="vesta", center=c_sh)
    _, hb, _ = kviz.compute_camera_frame(cl_b, elev_deg=elev, azim_deg=azim, width=w, height=h, style="vesta", center=c_sh)
    return c_sh, max(ha, hb)


def _plot_stereo(ax: Any, th_1d: np.ndarray, ph_1d: np.ndarray, grid: np.ndarray, cmap: str, vmin: float, vmax: float, title: str, th_max: float = 70.0) -> Any:
    r_1d = np.tan(np.radians(th_1d / 2.0))
    ph_ext = np.radians(np.append(ph_1d, 360.0))
    g_ext = np.hstack([grid, grid[:, :1]])
    PM, RM = np.meshgrid(ph_ext, r_1d)
    ax.set_facecolor("#e5e7eb")
    pcm = ax.pcolormesh(PM, RM, g_ext, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0.0, math.tan(math.radians(th_max / 2.0)))
    ax.set_rticks([math.tan(math.radians(15.0)), math.tan(math.radians(30.0))])
    ax.set_yticklabels(["30°", "60°"], fontsize=6.5, color="#334155")
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=7.2)
    ax.grid(color="#64748b", alpha=0.35, ls="--", lw=0.6)
    ax.set_title(title, fontsize=8.8, fontweight="bold", pad=10)
    return pcm


def _build_ws2(a_A: float, z_s: float, radius_A: float = 5.8, l_max: int = 10) -> kg.Cluster:
    a1 = np.array([a_A, 0.0, 0.0])
    a2 = np.array([0.5 * a_A, 0.5 * math.sqrt(3.0) * a_A, 0.0])
    s_off = (a1 + a2) / 3.0
    pos: list[np.ndarray] = []
    syms: list[str] = []
    n_lim = int(math.ceil(radius_A / a_A)) + 2
    for i in range(-n_lim, n_lim + 1):
        for j in range(-n_lim, n_lim + 1):
            base = i * a1 + j * a2
            if float(np.linalg.norm(base[:2])) <= radius_A + 1e-6:
                pos.append(base)
                syms.append("W")
            for sz in (-z_s, z_s):
                ps = base + s_off + np.array([0.0, 0.0, sz])
                if float(np.linalg.norm(ps[:2])) <= radius_A + 1e-6:
                    pos.append(ps)
                    syms.append("S")
    arr = np.asarray(pos, dtype=np.float64)
    w_cands = [k for k, s in enumerate(syms) if s == "W"]
    em = min(w_cands, key=lambda k: float(np.linalg.norm(arr[k])))
    arr -= arr[em]
    return kg.Cluster(
        arr, syms, emitter_index=em, l_max=l_max,
        z_surf=float(z_s) + 0.3, V0_eV=8.0, temperature_K=300.0, core_level="4f",
    )


def _sim_ws2_chi(a_A: float, z_s: float, th_src: np.ndarray, ph_w: np.ndarray, th_f: np.ndarray, imfp_w: float, l_max: int = 10) -> tuple[np.ndarray, bool]:
    cl = _build_ws2(a_A, z_s, radius_A=5.8, l_max=l_max)
    try:
        verify.verify_cluster(cl, allow_above_surface=True)
    except Exception:
        return np.zeros((th_f.size, 360)), False
    pot = kg.PotentialConfig(xc_model="hedin_lundqvist_complex", imfp_override_A=imfp_w, l_max=l_max, device="cuda")
    solv = kg.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="mixed", tol=1e-3, thermal_tmatrix=True, device="cuda")
    post = kg.PostConfig(pol_mode="goniometer_linear", light_theta_deg=-70.0, light_phi_deg=0.0, fixed_crystal=False, device="cuda")
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run([137.0], tg.ravel(), pg.ravel())
    w_ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
    full_ig = np.tile(w_ig, (1, 3))
    rgi = _wrap_interp(th_src, np.arange(0.0, 360.0, 4.0), full_ig, method="linear", fill_value=None)
    TG, PG = np.meshgrid(th_f, np.arange(360.0), indexing="ij")
    ig_1 = rgi(np.stack([TG, PG], axis=-1))
    ig_sm = gaussian_filter(ig_1, sigma=(2.0, 2.0), mode=("reflect", "wrap"))
    mr = np.mean(ig_sm, axis=1, keepdims=True)
    chi = (ig_sm - mr) / np.maximum(mr, 1e-30)
    return _sym_mirror_1deg(chi, 30.0), True


def _load_ws2_exp(th_f: np.ndarray, ph_f: np.ndarray) -> np.ndarray:
    z = np.load(DATA_WS2_NPZ)
    tb, pb = np.asarray(z["TB"]), np.asarray(z["PB"])
    th_c = 0.5 * (tb[:-1] + tb[1:])
    ph_c = 0.5 * (pb[:-1] + pb[1:])
    chi_o = np.asarray(z["chi_orange"], dtype=np.float64)  # measured sector ONLY (never merge chi_grey!)
    rgi_e = _wrap_interp(th_c, ph_c, chi_o, method="nearest", fill_value=np.nan)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    return rgi_e(np.stack([TG, PG], axis=-1))


def run_suite_c_ws2() -> dict[str, Any]:
    print("[Suite C — 2D Stereo BOSS] 2H-WS2/Au(111) W 4f7/2 (Bignardi 2019, 137 eV)...", flush=True)
    th_f = np.arange(1.0, 72.0, 1.0)
    ph_f = np.arange(0.0, 360.0, 1.0)
    th_src = np.arange(1.0, 74.0, 4.0)
    ph_w = np.arange(0.0, 120.0, 4.0)
    imfp_w = float(tpp2m_imfp_A(137.0, material="W"))
    exp_o1 = _load_ws2_exp(th_f, ph_f)
    mask = np.isfinite(exp_o1)

    # Calibrate azimuthal alignment once at literature geometry
    chi_lit, _ = _sim_ws2_chi(3.153, 1.571, th_src, ph_w, th_f, imfp_w)
    best_al = (-2.0, 0, False)
    for mir in (False, True):
        c_u = chi_lit[:, ::-1] if mir else chi_lit
        for sh in range(0, 120, 2):
            rp = _pearson(np.roll(c_u, sh, axis=1)[mask], exp_o1[mask])
            if rp > best_al[0]:
                best_al = (rp, sh, mir)
    _, sh_opt, mir_opt = best_al

    def _align(cm: np.ndarray) -> np.ndarray:
        c_u = cm[:, ::-1] if mir_opt else cm
        return np.roll(c_u, sh_opt, axis=1)

    a_init, zs_init = 2.95, 1.35
    chi_i, _ = _sim_ws2_chi(a_init, zs_init, th_src, ph_w, th_f, imfp_w)
    map_i = _align(chi_i)
    rchi_i, r_i = _rchi(map_i[mask], exp_o1[mask]), _pearson(map_i[mask], exp_o1[mask])
    print(f"  Initial strained (a={a_init:.2f}, z_S={zs_init:.2f}): R_chi={rchi_i:.3f}, r={r_i:.3f} (align sh={sh_opt}, mir={mir_opt})", flush=True)

    trace_rchi: list[float] = []
    times: list[float] = []

    def _obj(x: np.ndarray) -> float:
        aa, zz = float(x[0]), float(x[1])
        t0 = time.perf_counter()
        cm, ok = _sim_ws2_chi(aa, zz, th_src, ph_w, th_f, imfp_w)
        dt = time.perf_counter() - t0
        times.append(dt)
        if not ok:
            trace_rchi.append(1.5)
            return 1.5
        ma = _align(cm)
        rc, rp = _rchi(ma[mask], exp_o1[mask]), _pearson(ma[mask], exp_o1[mask])
        loss_bal = 0.5 * rc + 0.5 * (1.0 - rp)
        trace_rchi.append(rc)
        print(f"  eval {len(trace_rchi):2d}: a={aa:.3f} A, z_S={zz:.3f} A -> R_chi={rc:.3f} r={rp:.3f} bal={loss_bal:.3f} ({dt:.2f}s)", flush=True)
        return loss_bal

    tree = FitParameterTree([
        FitParameter("a_A", value=a_init, bounds=(2.85, 3.45), is_spatial=True),
        FitParameter("z_S_A", value=zs_init, bounds=(1.25, 1.90), is_spatial=True),
    ])
    cfg = FitConfig(
        loss_mode="r_chi", use_boss=True, use_lbfgs=True, lbfgs_max_iters=8,
        boss_initpts=8, boss_iterpts=18, boss_yrange=(0.0, 1.3),
        enforce_wavelength_step_cap=False, seed=42,
    )
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t0

    a_opt, zs_opt = float(res.best_params["a_A"]), float(res.best_params["z_S_A"])
    chi_o, _ = _sim_ws2_chi(a_opt, zs_opt, th_src, ph_w, th_f, imfp_w)
    map_o = _align(chi_o)
    rchi_o, r_o = _rchi(map_o[mask], exp_o1[mask]), _pearson(map_o[mask], exp_o1[mask])
    surr_xw = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_w = int(len(surr_xw)) if len(surr_xw) > 0 else min(len(trace_rchi), 26)
    print(f"[Suite C DONE] a={a_opt:.3f} A (lit 3.170), z_S={zs_opt:.3f} A (lit 1.585) | R_chi: {rchi_i:.3f}->{rchi_o:.3f} | r: {r_i:.3f}->{r_o:.3f} | {n_boss_w} BOSS evals in {wall_s:.1f}s", flush=True)
    return {
        "system": "1H-WS2 W 4f7/2 (Bignardi 2019, 137 eV)",
        "a_init": a_init, "zs_init": zs_init,
        "a_opt": round(a_opt, 4), "zs_opt": round(zs_opt, 4),
        "a_lit": 3.170, "zs_lit": 1.585,
        "rchi_init": round(rchi_i, 4), "r_init": round(r_i, 4),
        "rchi_opt": round(rchi_o, 4), "r_opt": round(r_o, 4),
        "align_shift_deg": int(sh_opt), "align_mirror": bool(mir_opt),
        "n_evals": n_boss_w, "n_total_evals": len(trace_rchi), "wall_s": round(wall_s, 2),
        "mean_eval_s": round(float(np.mean(times)), 3),
        "trace_rchi": [round(float(v), 5) for v in trace_rchi],
        "boss_surrogate": res.boss_surrogate,
    }


def _set_debye_temps(cl: kg.Cluster, overrides: dict[str, float]) -> None:
    for sp in cl.species:
        if sp.symbol in overrides:
            sp.debye_temp_K = float(overrides[sp.symbol])


def _load_pearl_etpi(path: Path) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load raw PEARL .etpi file (E_kin, theta, phi, intensity) -> ring chi + smooth 1x1 deg grid."""
    arr = np.loadtxt(path, dtype=np.float64)
    ek = float(arr[0, 0])
    th_raw = arr[:, 1]
    ph_raw = np.mod(arr[:, 2], 360.0)
    inten = arr[:, 3]
    chi_raw = np.zeros_like(inten, dtype=np.float64)
    uth = np.unique(np.round(th_raw, 4))
    for tv in uth:
        m = np.abs(th_raw - tv) < 1e-3
        mu = float(np.mean(inten[m]))
        if abs(mu) > 1e-30:
            chi_raw[m] = (inten[m] - mu) / mu
    # Smooth 1x1 deg display grid (0..84 deg, zero PDF text artifacts!)
    ph_u = np.arange(360.0, dtype=np.float64)
    ring_grid = np.zeros((uth.size, 360), dtype=np.float64)
    for i, tv in enumerate(uth):
        idx = np.where(np.abs(th_raw - tv) < 1e-3)[0]
        if idx.size == 1:
            ring_grid[i, :] = chi_raw[idx[0]]
        else:
            oi = np.argsort(ph_raw[idx])
            ps, vs = ph_raw[idx][oi], chi_raw[idx][oi]
            ring_grid[i, :] = np.interp(
                ph_u,
                np.concatenate([ps - 360.0, ps, ps + 360.0]),
                np.concatenate([vs, vs, vs]),
            )
    th_f = np.arange(0.0, float(uth[-1]) + 0.5, 1.0)
    rgi = _wrap_interp(uth, ph_u, ring_grid, method="linear", fill_value=0.0)
    TG, PG = np.meshgrid(th_f, ph_u, indexing="ij")
    exp_1deg = gaussian_filter(rgi(np.stack([TG, PG], axis=-1)), sigma=(0.8, 0.8), mode=("reflect", "wrap"))
    return ek, th_raw, ph_raw, chi_raw, exp_1deg, th_f


def _r_si_weighted(chi_s: np.ndarray, chi_e: np.ndarray, th_deg: np.ndarray) -> tuple[float, float, float]:
    """Exact de Lima 2020 SI Eq. (1) solid-angle-weighted R_SI, optimal scale alpha, and weighted r."""
    m = (th_deg > 1e-3) & np.isfinite(chi_s) & np.isfinite(chi_e)
    if int(np.sum(m)) < 10:
        return 1.5, 0.0, 0.0
    w = np.sin(np.radians(th_deg[m]))
    sm, em = chi_s[m], chi_e[m]
    den_s = float(np.sum(w * sm * sm))
    den_e = float(np.sum(w * em * em))
    if den_s < 1e-30 or den_e < 1e-30:
        return 1.5, 0.0, 0.0
    alpha = max(0.0, float(np.sum(w * sm * em) / den_s))
    rsi = float(np.sum(w * (alpha * sm - em) ** 2) / den_e)
    ws = float(np.sum(w))
    ms, me = float(np.sum(w * sm) / ws), float(np.sum(w * em) / ws)
    ds, de = sm - ms, em - me
    denom = math.sqrt(float(np.sum(w * ds * ds)) * float(np.sum(w * de * de)))
    rw = float(np.sum(w * ds * de) / denom) if denom > 1e-30 else 0.0
    return rsi, alpha, rw


def _build_hbn_site(site: str, d_n_rh: float, d_nb: float, *, v0_eV: float, z_surf: float, td_overrides: dict[str, float], n_atoms: int = 160, l_max: int = 9) -> kg.Cluster:
    ase_cl = rve.build_hbn_rh111_cluster(
        n_atoms=n_atoms, site=site, d_n_rh=float(d_n_rh),
        corrugated=False, d_nb_override=float(d_nb), matched_abn=True,
    )
    pos = np.asarray(ase_cl.get_positions(), dtype=np.float64)
    pos -= pos[0]
    syms = list(ase_cl.get_chemical_symbols())
    cl = kg.Cluster(
        pos, syms, emitter_index=0, l_max=l_max,
        z_surf=float(z_surf), V0_eV=float(v0_eV), temperature_K=300.0, core_level="1s",
    )
    _set_debye_temps(cl, td_overrides)
    return cl


def _sim_hbn_pearl_chi(
    site: str,
    ek_eV: float,
    d_n_rh: float,
    d_nb: float,
    *,
    v0_eV: float,
    z_surf: float,
    imfp_A: float,
    td_overrides: dict[str, float],
    twin_frac: float,
    sigma_deg: float = 3.0,
    n_atoms: int = 160,
    l_max: int = 9,
) -> tuple[np.ndarray, np.ndarray, bool]:
    th_src = np.arange(2.0, 86.0, 4.0)
    ph_w = np.arange(0.0, 120.0, 4.0)
    th_f = np.arange(0.0, 85.0, 1.0)
    cl = _build_hbn_site(site, d_n_rh, d_nb, v0_eV=v0_eV, z_surf=z_surf, td_overrides=td_overrides, n_atoms=n_atoms, l_max=l_max)
    try:
        verify.verify_cluster(cl, allow_above_surface=True)
    except Exception:
        return th_f, np.zeros((th_f.size, 360)), False
    pot = kg.PotentialConfig(xc_model="hedin_lundqvist_complex", imfp_override_A=float(imfp_A), l_max=l_max, thermal_model="brouder", include_zpm=True, device="cuda")
    solv = kg.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="mixed", tol=1e-3, thermal_tmatrix=True, device="cuda")
    post = kg.PostConfig(pol_mode="goniometer_linear", light_theta_deg=-60.0, light_phi_deg=0.0, fixed_crystal=False, apply_snell_jacobian=False, device="cuda")
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run([float(ek_eV)], tg.ravel(), pg.ravel())
    w_ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
    full_ig = np.tile(w_ig, (1, 3))
    ig_tw = (1.0 - twin_frac) * full_ig + twin_frac * np.roll(full_ig, int(round(60.0 / 4.0)), axis=1)
    rgi = _wrap_interp(th_src, np.arange(0.0, 360.0, 4.0), ig_tw, method="linear", fill_value=None)
    TG, PG = np.meshgrid(th_f, np.arange(360.0), indexing="ij")
    ig_1 = gaussian_filter(rgi(np.stack([TG, PG], axis=-1)), sigma=(sigma_deg, sigma_deg), mode=("reflect", "wrap"))
    mr = np.mean(ig_1, axis=1, keepdims=True)
    chi = (ig_1 - mr) / np.maximum(mr, 1e-30)
    return th_f, _sym_mirror_1deg(chi, 90.0), True


def _run_hbn_pearl_boss(
    *,
    tag: str,
    etpi_path: Path,
    site: str,
    v0_eV: float,
    z_surf: float,
    imfp_A: float,
    td_overrides: dict[str, float],
    twin_frac: float,
    d_lit: float,
    nb_lit: float,
    d_init: float,
    nb_init: float,
    d_bounds: tuple[float, float],
    nb_bounds: tuple[float, float],
    score_th_range: tuple[float, float],
) -> dict[str, Any]:
    ek, th_e, ph_e, chi_e, _, _ = _load_pearl_etpi(etpi_path)
    print(f"[{tag}] Raw PEARL {etpi_path.name} (E_kin={ek:.1f} eV, {th_e.size} pts, score th={score_th_range[0]:.0f}..{score_th_range[1]:.0f} deg)...", flush=True)
    m_sc = (th_e >= score_th_range[0]) & (th_e <= score_th_range[1])

    def _eval_pts(th_f: np.ndarray, chi_map: np.ndarray, sh: int, mir: bool) -> np.ndarray:
        rgi = _wrap_interp(th_f, np.arange(360.0), chi_map, method="linear", fill_value=0.0)
        pe = (-ph_e) % 360.0 if mir else ph_e
        return rgi(np.column_stack([th_e, (pe + sh) % 360.0]))

    # Calibrate azimuthal alignment once at literature geometry
    th_f, chi_lit, _ = _sim_hbn_pearl_chi(site, ek, d_lit, nb_lit, v0_eV=v0_eV, z_surf=z_surf, imfp_A=imfp_A, td_overrides=td_overrides, twin_frac=twin_frac)
    best_al = (9.0, 0, False, 0.0)
    for mir in (False, True):
        for sh in range(0, 120, 2):
            ys = _eval_pts(th_f, chi_lit, sh, mir)
            rsi, _, rw = _r_si_weighted(ys[m_sc], chi_e[m_sc], th_e[m_sc])
            if rsi < best_al[0]:
                best_al = (rsi, sh, mir, rw)
    _, sh_opt, mir_opt, _ = best_al

    th_f, chi_i, _ = _sim_hbn_pearl_chi(site, ek, d_init, nb_init, v0_eV=v0_eV, z_surf=z_surf, imfp_A=imfp_A, td_overrides=td_overrides, twin_frac=twin_frac)
    ys_i = _eval_pts(th_f, chi_i, sh_opt, mir_opt)
    rsi_i, _, rw_i = _r_si_weighted(ys_i[m_sc], chi_e[m_sc], th_e[m_sc])
    print(f"  Initial (d_NRh={d_init:.2f}, d_NB={nb_init:+.2f}): R_SI={rsi_i:.3f}, r_w={rw_i:+.3f} (align sh={sh_opt}, mir={mir_opt})", flush=True)

    trace_rsi: list[float] = []
    times: list[float] = []

    def _obj(x: np.ndarray) -> float:
        dn, nb = float(x[0]), float(x[1])
        t0 = time.perf_counter()
        tf, cm, ok = _sim_hbn_pearl_chi(site, ek, dn, nb, v0_eV=v0_eV, z_surf=z_surf, imfp_A=imfp_A, td_overrides=td_overrides, twin_frac=twin_frac)
        dt = time.perf_counter() - t0
        times.append(dt)
        if not ok:
            trace_rsi.append(1.5)
            return 1.5
        ys = _eval_pts(tf, cm, sh_opt, mir_opt)
        rsi, _, rw = _r_si_weighted(ys[m_sc], chi_e[m_sc], th_e[m_sc])
        trace_rsi.append(rsi)
        print(f"  eval {len(trace_rsi):2d}: d_NRh={dn:.3f} A, d_NB={nb:+.3f} A -> R_SI={rsi:.3f} r_w={rw:+.3f} ({dt:.2f}s)", flush=True)
        return rsi

    tree = FitParameterTree([
        FitParameter("d_N_Rh_A", value=d_init, bounds=d_bounds, is_spatial=True),
        FitParameter("d_NB_A", value=nb_init, bounds=nb_bounds, is_spatial=True),
    ])
    cfg = FitConfig(
        loss_mode="r_chi", use_boss=True, use_lbfgs=False,
        boss_initpts=8, boss_iterpts=18, boss_yrange=(0.0, 1.5),
        enforce_wavelength_step_cap=False, seed=42,
    )
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t0

    d_opt, nb_opt = float(res.best_params["d_N_Rh_A"]), float(res.best_params["d_NB_A"])
    th_f, chi_o, _ = _sim_hbn_pearl_chi(site, ek, d_opt, nb_opt, v0_eV=v0_eV, z_surf=z_surf, imfp_A=imfp_A, td_overrides=td_overrides, twin_frac=twin_frac)
    ys_o = _eval_pts(th_f, chi_o, sh_opt, mir_opt)
    rsi_o, _, rw_o = _r_si_weighted(ys_o[m_sc], chi_e[m_sc], th_e[m_sc])
    rsi_full, _, rw_full = _r_si_weighted(ys_o, chi_e, th_e)
    print(f"[{tag} DONE] d_NRh={d_opt:.3f} A (lit {d_lit:.2f}), d_NB={nb_opt:+.3f} A (lit {nb_lit:+.2f}) | R_SI: {rsi_i:.3f}->{rsi_o:.3f} | r_w: {rw_i:+.3f}->{rw_o:+.3f} (full r_w={rw_full:+.3f}) | {len(trace_rsi)} evals in {wall_s:.1f}s", flush=True)
    return {
        "system": tag,
        "etpi_file": etpi_path.name,
        "site": site,
        "ek_eV": round(ek, 2),
        "v0_eV": v0_eV,
        "z_surf": z_surf,
        "imfp_A": imfp_A,
        "td_overrides": td_overrides,
        "twin_frac": twin_frac,
        "score_th_range": list(score_th_range),
        "d_init": d_init, "nb_init": nb_init,
        "d_opt": round(d_opt, 4), "nb_opt": round(nb_opt, 4),
        "d_lit": d_lit, "nb_lit": nb_lit,
        "rsi_init": round(rsi_i, 4), "rw_init": round(rw_i, 4),
        "rsi_opt": round(rsi_o, 4), "rw_opt": round(rw_o, 4),
        "rsi_full_opt": round(rsi_full, 4), "rw_full_opt": round(rw_full, 4),
        "align_shift_deg": int(sh_opt), "align_mirror": bool(mir_opt),
        "n_evals": len(trace_rsi), "wall_s": round(wall_s, 2),
        "mean_eval_s": round(float(np.mean(times)), 3),
        "trace_rsi": [round(float(v), 5) for v in trace_rsi],
        "boss_surrogate": res.boss_surrogate,
    }


def run_suite_d1_hbn_pore() -> dict[str, Any]:
    return _run_hbn_pearl_boss(
        tag="Suite D1 — h-BN/Rh(111) Pore N 1s (Raw PEARL P1)",
        etpi_path=PEARL_PORE_ETPI,
        site="pore",
        v0_eV=14.046, z_surf=0.7325, imfp_A=4.8825,
        td_overrides={"N": 500.0, "B": 500.0, "Rh": 480.0},
        twin_frac=0.50,
        d_lit=2.1675, nb_lit=0.1162,
        d_init=2.02, nb_init=-0.06,
        d_bounds=(2.00, 2.38), nb_bounds=(-0.08, 0.22),
        score_th_range=(10.0, 76.0),
    )


def run_suite_d2_hbn_wire() -> dict[str, Any]:
    return _run_hbn_pearl_boss(
        tag="Suite D2 — h-BN/Rh(111) Wire N 1s (Raw PEARL P2)",
        etpi_path=PEARL_WIRE_ETPI,
        site="wire_hcp",
        v0_eV=18.68, z_surf=0.90, imfp_A=4.88,
        td_overrides={"N": 248.0, "B": 248.0, "Rh": 480.0},
        twin_frac=0.50,
        d_lit=3.0835, nb_lit=-0.167,
        d_init=2.72, nb_init=0.12,
        d_bounds=(2.70, 3.30), nb_bounds=(-0.22, 0.15),
        score_th_range=(2.0, 84.0),
    )


def _build_sbag111(dz_sb: float, v0_eV: float = 10.5, radius_A: float = 10.0, l_max: int = 6) -> kg.Cluster:
    """Dilute substitutional Sb in top-layer Ag(111) with locked V0=10.5 eV (Cruguel et al., PRB 55, R16061, 1997; R=10.0 A, N=109)."""
    a_A = 4.0853
    d_nn = a_A / math.sqrt(2.0)
    d_z = a_A / math.sqrt(3.0)
    a1 = np.array([d_nn * math.cos(math.radians(30.0)), d_nn * math.sin(math.radians(30.0)), 0.0])
    a2 = np.array([d_nn * math.cos(math.radians(90.0)), d_nn * math.sin(math.radians(90.0)), 0.0])
    b_shift = np.array([d_nn / math.sqrt(3.0), 0.0, 0.0])
    c_shift = -b_shift
    pts = []
    syms = []
    for layer, (sh, z) in enumerate(((np.zeros(3), 0.0), (b_shift, -d_z), (c_shift, -2.0 * d_z))):
        for n1 in range(-10, 11):
            for n2 in range(-10, 11):
                is_sb = (layer == 0) and (n1 == 0) and (n2 == 0)
                z_atom = z + (float(dz_sb) if is_sb else 0.0)
                p = n1 * a1 + n2 * a2 + sh + np.array([0.0, 0.0, z_atom])
                if float(np.linalg.norm(np.array([p[0], p[1], z]))) <= radius_A:
                    pts.append(p)
                    syms.append("Sb" if is_sb else "Ag")
    pos = np.asarray(pts, dtype=np.float64)
    em = syms.index("Sb")
    pos -= pos[em]
    return kg.Cluster(
        pos, syms, emitter_index=em, l_max=l_max,
        z_surf=max(0.0, -float(dz_sb)), V0_eV=float(v0_eV),
        temperature_K=300.0, debye_temp_K=225.0, core_level="4d",
    )


def _sim_sbag_azim(dz_sb: float, v0_eV: float, ph: np.ndarray, imfp_ag: float) -> np.ndarray:
    cl = _build_sbag111(dz_sb, 10.5)
    dev = "cuda" if bool(kg.gpu_info().get("cuda_available", False)) else "cpu"
    pot = kg.PotentialConfig(xc_model="hedin_lundqvist_complex", imfp_override_A=imfp_ag, l_max=6, thermal_model="brouder", include_zpm=True, device=dev)
    solv = kg.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="mixed", tol=1e-4, thermal_tmatrix=True, device=dev)
    post = kg.PostConfig(pol_mode="unpolarized", light_theta_deg=0.0, fixed_crystal=True, apply_snell_jacobian=False, device=dev)
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run([45.0], np.full_like(ph, 40.0), ph)
    y = np.asarray(res.intensity, dtype=np.float64)
    return (y - np.min(y)) / max(float(np.max(y) - np.min(y)), 1e-30)


def run_suite_e_sbag111() -> dict[str, Any]:
    print("[Suite E — Azimuthal φ-Scan LEPD BOSS] Substitutional Sb/Ag(111) Sb 4d (Cruguel 1997, 45 eV, R=10.0 A, N=109, V0=10.5 eV locked)...", flush=True)
    eg = json.loads(EXP_GROUNDED_JSON.read_text(encoding="utf-8"))["systems"]["sb_ag111"]
    ph = np.asarray(eg["x"], dtype=np.float64)
    y_exp = np.asarray(eg["exp"], dtype=np.float64)
    imfp_ag = float(tpp2m_imfp_A(45.0, material="Ag"))

    dz_init, v0_locked = 0.45, 10.5
    yi = _sim_sbag_azim(dz_init, v0_locked, ph, imfp_ag)
    rp_i = float(kg.metrics.pendry_rp(ph, yi, y_exp, vi=10.0, axis="angle"))
    rchi_i = _rchi(yi, y_exp)
    r_i = _pearson(yi, y_exp)
    print(f"  Initial displaced (dz_Sb={dz_init:+.2f} A, V0={v0_locked:.1f} eV locked): R_I={rchi_i:.3f}, R_P={rp_i:.3f}, r={r_i:.3f}", flush=True)

    trace_rp: list[float] = []
    times: list[float] = []

    def _obj(x: np.ndarray) -> float:
        dz = float(x[0])
        t0 = time.perf_counter()
        ys = _sim_sbag_azim(dz, v0_locked, ph, imfp_ag)
        dt = time.perf_counter() - t0
        times.append(dt)
        rc = _rchi(ys, y_exp)
        rr = _pearson(ys, y_exp)
        rp = float(kg.metrics.pendry_rp(ph, ys, y_exp, vi=10.0, axis="angle"))
        trace_rp.append(rc)
        print(f"  eval {len(trace_rp):2d}: dz_Sb={dz:+.3f} A (V0=10.5 locked) -> R_I={rc:.3f} R_P={rp:.3f} r={rr:.3f} ({dt:.2f}s)", flush=True)
        return rc

    tree = FitParameterTree([
        FitParameter("dz_Sb_A", value=dz_init, bounds=(-0.30, 0.60), is_spatial=True),
    ])
    cfg = FitConfig(
        loss_mode="r_chi", use_boss=True, use_lbfgs=True, lbfgs_max_iters=6,
        boss_initpts=6, boss_iterpts=12, boss_yrange=(0.0, 1.0),
        enforce_wavelength_step_cap=False, seed=42,
    )
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t0

    dz_opt = float(res.best_params["dz_Sb_A"])
    yo = _sim_sbag_azim(dz_opt, v0_locked, ph, imfp_ag)
    rp_o = float(kg.metrics.pendry_rp(ph, yo, y_exp, vi=10.0, axis="angle"))
    rchi_o = _rchi(yo, y_exp)
    r_o = _pearson(yo, y_exp)
    surr_xs = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_s = int(len(surr_xs)) if len(surr_xs) > 0 else min(len(trace_rp), 18)
    print(f"[Suite E DONE] dz_Sb={dz_opt:+.3f} A (lit +0.05 A, V0=10.5 locked) | R_I: {rchi_i:.3f}->{rchi_o:.3f} | r: {r_i:.3f}->{r_o:.3f} | {n_boss_s} BOSS evals in {wall_s:.1f}s", flush=True)
    return {
        "system": "Substitutional Sb/Ag(111) Sb 4d Azim LEPD (Cruguel 1997, 45 eV, R=10.0 A, N=109, V0=10.5 eV locked)",
        "phi_deg": ph.tolist(), "y_exp": y_exp.tolist(),
        "y_init": yi.tolist(), "y_opt": yo.tolist(),
        "dz_init": dz_init, "v0_init": v0_locked,
        "dz_opt": round(dz_opt, 4), "v0_opt": v0_locked,
        "dz_lit": 0.05, "v0_lit": v0_locked,
        "rp_init": round(rchi_i, 4), "r_init": round(r_i, 4),
        "rp_opt": round(rchi_o, 4), "r_opt": round(r_o, 4),
        "pendry_rp_opt": round(rp_o, 4),
        "n_evals": n_boss_s, "n_total_evals": len(trace_rp), "wall_s": round(wall_s, 2),
        "mean_eval_s": round(float(np.mean(times)), 3),
        "trace_rp": [round(float(v), 5) for v in trace_rp],
        "boss_surrogate": res.boss_surrogate,
    }


def _plot_stereo_vesta_2x4(
    *,
    suptitle: str,
    th: np.ndarray,
    ph: np.ndarray,
    exp_m: np.ndarray,
    init_m: np.ndarray,
    opt_m: np.ndarray,
    exp_ttl: str,
    init_ttl: str,
    opt_ttl: str,
    gp_d: dict[str, Any],
    gp_x: tuple[str, float, float, float],
    gp_y: tuple[str, float, float, float],
    gp_title: str,
    cl_i: kg.Cluster,
    cl_o: kg.Cluster,
    ttl_i: str,
    ttl_o: str,
    elev: float,
    azim: float,
    poly_centers: list[str] | None,
    overlay_fn: Any,
    out_name: str,
    th_max: float = 70.0,
    gp_cbar_label: str = "GP R_χ",
) -> None:
    fig = plt.figure(figsize=(16.2, 8.8), dpi=200)
    fig.suptitle(suptitle, fontsize=12.6, fontweight="bold", y=0.975)
    diff_m = np.where(np.isfinite(exp_m), np.abs(opt_m - exp_m), np.nan)

    w_p, h_p, y1 = 0.178, 0.335, 0.545
    xs1 = [0.078, 0.298, 0.518, 0.738]
    ax1 = fig.add_axes([xs1[0], y1, w_p, h_p], projection="polar")
    pcm = _plot_stereo(ax1, th, ph, exp_m, "RdBu_r", -0.6, 0.6, exp_ttl, th_max=th_max)
    ax2 = fig.add_axes([xs1[1], y1, w_p, h_p], projection="polar")
    _plot_stereo(ax2, th, ph, init_m, "RdBu_r", -0.6, 0.6, init_ttl, th_max=th_max)
    ax3 = fig.add_axes([xs1[2], y1, w_p, h_p], projection="polar")
    _plot_stereo(ax3, th, ph, opt_m, "RdBu_r", -0.6, 0.6, opt_ttl, th_max=th_max)
    ax4 = fig.add_axes([xs1[3], y1, w_p, h_p], projection="polar")
    pcm_d = _plot_stereo(ax4, th, ph, diff_m, "magma", 0.0, 0.6, "(d) |χ_BOSS − χ_Exp|\n(measured sector)", th_max=th_max)

    cax_c = fig.add_axes([0.042, y1 + 0.03, 0.011, h_p - 0.06])
    cb_c = fig.colorbar(pcm, cax=cax_c)
    cb_c.set_label("χ(θ, φ)", fontsize=8.2)
    cb_c.ax.yaxis.set_ticks_position("left")
    cb_c.ax.yaxis.set_label_position("left")
    cb_c.ax.tick_params(labelsize=7.2)

    cax_d = fig.add_axes([0.935, y1 + 0.03, 0.011, h_p - 0.06])
    cb_d = fig.colorbar(pcm_d, cax=cax_d)
    cb_d.set_label("|Δχ|", fontsize=8.2)
    cb_d.ax.tick_params(labelsize=7.2)

    y2, h2 = 0.085, 0.345
    g0, g1 = np.asarray(gp_d["grid_2d_axes"][0]), np.asarray(gp_d["grid_2d_axes"][1])
    mu2 = np.asarray(gp_d["mu_2d"]); Xo = np.asarray(gp_d["X_obs"])
    G0, G1 = np.meshgrid(g0, g1, indexing="ij")
    ax5 = fig.add_axes([0.055, y2, 0.175, h2])
    cf = ax5.contourf(G0, G1, mu2, levels=20, cmap="viridis_r")
    cax_gp = fig.add_axes([0.236, y2, 0.010, h2])
    cb_gp = fig.colorbar(cf, cax=cax_gp)
    cb_gp.set_label(gp_cbar_label, fontsize=8.0, labelpad=3)
    cb_gp.ax.tick_params(labelsize=7.2)
    ax5.scatter(Xo[:, 0], Xo[:, 1], s=26, c="white", edgecolor="#0f172a", lw=0.6)
    ax5.scatter([gp_x[1]], [gp_y[1]], s=70, c="#94a3b8", marker="s", edgecolor="#0f172a", label=f"Init ({gp_x[1]:.2f}, {gp_y[1]:.2f})")
    ax5.scatter([gp_x[2]], [gp_y[2]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"BOSS ({gp_x[2]:.3f}, {gp_y[2]:.3f})")
    ax5.scatter([gp_x[3]], [gp_y[3]], s=55, c="#38bdf8", marker="D", edgecolor="#0f172a", zorder=5, label=f"Lit ({gp_x[3]:.2f}, {gp_y[3]:.2f})")
    ax5.set_xlabel(gp_x[0], fontsize=8.5); ax5.set_ylabel(gp_y[0], fontsize=8.5)
    ax5.set_title(gp_title, fontweight="bold", fontsize=9.0, pad=8)
    ax5.legend(loc="best", fontsize=6.4, frameon=True, framealpha=0.92); ax5.grid(alpha=0.22)

    c_sh, hy_sh = _shared_frame(cl_i, cl_o, elev, azim)
    for ax_x, cl_u, ttl in ((0.288, cl_i, ttl_i), (0.520, cl_o, ttl_o)):
        ax = fig.add_axes([ax_x, y2, 0.214, h2])
        kvs.render_vesta_panel(
            ax, cl_u, elev_deg=elev, azim_deg=azim, width=760, height=580,
            supersample=2, show_bonds=True, show_emitter=True,
            show_polyhedra=(poly_centers is not None), polyhedra_centers=poly_centers, polyhedra_alpha=0.26,
            center=c_sh, half_extent=hy_sh,
            title=ttl, title_fontsize=8.6, axis_labels=("a", "b", "c"),
        )

    ax8 = fig.add_axes([0.772, y2, 0.192, h2])
    overlay_fn(ax8)

    for p in (OUT_DIR / out_name, ART_DIR / out_name):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / out_name}", flush=True)


def plot_suite_c_ws2(d: dict[str, Any]) -> None:
    th_f, ph_f = np.arange(1.0, 72.0, 1.0), np.arange(0.0, 360.0, 1.0)
    th_src, ph_w = np.arange(1.0, 74.0, 4.0), np.arange(0.0, 120.0, 4.0)
    imfp_w = float(tpp2m_imfp_A(137.0, material="W"))
    exp_m = _load_ws2_exp(th_f, ph_f)
    sh, mir = int(d["align_shift_deg"]), bool(d["align_mirror"])

    def _al(cm: np.ndarray) -> np.ndarray:
        return np.roll(cm[:, ::-1] if mir else cm, sh, axis=1)

    init_m = _al(_sim_ws2_chi(d["a_init"], d["zs_init"], th_src, ph_w, th_f, imfp_w)[0])
    opt_m = _al(_sim_ws2_chi(d["a_opt"], d["zs_opt"], th_src, ph_w, th_f, imfp_w)[0])
    cl_i = _build_ws2(d["a_init"], d["zs_init"])
    cl_o = _build_ws2(d["a_opt"], d["zs_opt"])

    def _ov(ax: Any) -> None:
        pi, po = np.asarray(cl_i.positions), np.asarray(cl_o.positions)
        syms = [str(x) for x in cl_o.symbols]
        for a_i, b_i in kviz._compute_bonds(po, np.asarray(cl_o.z_atomic, dtype=np.int32), symbols=syms):
            ax.plot([po[a_i, 0], po[b_i, 0]], [po[a_i, 2], po[b_i, 2]], "-", color="#94a3b8", lw=1.3, alpha=0.80, zorder=2)
        ax.scatter(pi[:, 0], pi[:, 2], s=140, facecolors="none", edgecolors="#64748b", linestyles="--", lw=1.05, zorder=3, label="Initial strained")
        for atom_i in np.argsort(po[:, 1]):
            sk = syms[int(atom_i)]
            kvs.draw_vesta_ball_2d(ax, po[atom_i, 0], po[atom_i, 2], 0.40 if sk == "W" else 0.28, sk, z_atomic=(74 if sk == "W" else 16), is_emitter=(int(atom_i) == int(cl_o.emitter_index)), zorder=4.0 + 0.01 * float(po[atom_i, 1]))
        ax.plot([], [], "o", color=tuple(kviz._site_color01("W", 74)), markeredgecolor="#334155", ms=7.2, label="BOSS W")
        ax.plot([], [], "o", color=tuple(kviz._site_color01("S", 16)), markeredgecolor="#334155", ms=6.2, label="BOSS S")
        ax.axhline(d["zs_lit"], color="#0284c7", ls=":", lw=1.3, zorder=1.5, label=f"Lit z_S=±{d['zs_lit']:.3f} Å")
        ax.axhline(-d["zs_lit"], color="#0284c7", ls=":", lw=1.3, zorder=1.5)
        ax.set_xlim(-6.2, 6.2); ax.set_ylim(-3.1, 2.35); ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (Å)", fontsize=8.6); ax.set_ylabel("z (Å)", fontsize=8.6)
        ax.set_title(f"(h) Side Overlay (Δa={d['a_opt']-d['a_init']:+.2f}, Δz_S={d['zs_opt']-d['zs_init']:+.2f} Å)", fontweight="bold", fontsize=8.4, pad=8)
        ax.legend(loc="lower center", ncol=2, fontsize=6.2, frameon=True, framealpha=0.94, markerscale=0.72, columnspacing=0.85); ax.grid(alpha=0.22)

    _plot_stereo_vesta_2x4(
        suptitle="2D Stereographic Map BOSS Structure Determination: 2H-WS₂/Au(111) W 4f₇/₂ (Bignardi 2019, 137 eV)",
        th=th_f, ph=ph_f, exp_m=exp_m, init_m=init_m, opt_m=opt_m,
        exp_ttl="(a) Experiment\n(Bignardi 2019, measured)",
        init_ttl=f"(b) Initial Strained ({d['a_init']:.2f}, {d['zs_init']:.2f} Å)\n[r={d['r_init']:.3f}, Rχ={d['rchi_init']:.3f}]",
        opt_ttl=f"(c) BOSS Opt ({d['a_opt']:.3f}, {d['zs_opt']:.3f} Å)\n[r={d['r_opt']:.3f}, Rχ={d['rchi_opt']:.3f}]",
        gp_d=d["boss_surrogate"],
        gp_x=("Lattice a (Å)", d["a_init"], d["a_opt"], d["a_lit"]),
        gp_y=("W–S z_S (Å)", d["zs_init"], d["zs_opt"], d["zs_lit"]),
        gp_title="(e) BOSS 2D GP Loss(a, z_S)",
        cl_i=cl_i, cl_o=cl_o,
        ttl_i=f"(f) Initial Strained\n(a={d['a_init']:.2f}, z_S={d['zs_init']:.2f} Å)",
        ttl_o=f"(g) BOSS-Optimized\n(a={d['a_opt']:.3f}, z_S={d['zs_opt']:.3f} Å)",
        elev=26.0, azim=32.0, poly_centers=["W"], overlay_fn=_ov,
        out_name="fig_boss_stereo_ws2.png", th_max=71.0, gp_cbar_label="GP Loss",
    )


def _plot_hbn_pearl_suite(d: dict[str, Any], *, etpi_path: Path, suptitle: str, exp_ttl: str, init_tag: str, opt_tag: str, ov_title: str, out_name: str) -> None:
    ek, _, _, _, exp_1, th_f = _load_pearl_etpi(etpi_path)
    ph_f = np.arange(360.0, dtype=np.float64)
    sh, mir = int(d["align_shift_deg"]), bool(d["align_mirror"])
    td_ov = d["td_overrides"]

    def _al(cm: np.ndarray) -> np.ndarray:
        return np.roll(cm[:, ::-1] if mir else cm, sh, axis=1)

    _, ci, _ = _sim_hbn_pearl_chi(d["site"], ek, d["d_init"], d["nb_init"], v0_eV=d["v0_eV"], z_surf=d["z_surf"], imfp_A=d["imfp_A"], td_overrides=td_ov, twin_frac=d["twin_frac"])
    _, co, _ = _sim_hbn_pearl_chi(d["site"], ek, d["d_opt"], d["nb_opt"], v0_eV=d["v0_eV"], z_surf=d["z_surf"], imfp_A=d["imfp_A"], td_overrides=td_ov, twin_frac=d["twin_frac"])
    init_m, opt_m = _al(ci), _al(co)
    cl_i = _build_hbn_site(d["site"], d["d_init"], d["nb_init"], v0_eV=d["v0_eV"], z_surf=d["z_surf"], td_overrides=td_ov, n_atoms=100)
    cl_o = _build_hbn_site(d["site"], d["d_opt"], d["nb_opt"], v0_eV=d["v0_eV"], z_surf=d["z_surf"], td_overrides=td_ov, n_atoms=100)

    def _ov(ax: Any) -> None:
        pi = np.asarray(cl_i.positions, dtype=np.float64).copy()
        po = np.asarray(cl_o.positions, dtype=np.float64).copy()
        syms = [str(x) for x in cl_o.symbols]
        pi[:, 2] -= max(p[2] for p, s in zip(pi, syms) if s == "Rh")
        po[:, 2] -= max(p[2] for p, s in zip(po, syms) if s == "Rh")
        ax.axhline(0.0, color="#64748b", lw=1.3, alpha=0.55, zorder=1)
        ax.axhline(d["d_lit"], color="#0284c7", ls=":", lw=1.3, zorder=1.5, label=f"Ref d(N–Rh)={d['d_lit']:.2f} Å")
        bn_i = [k for k, s in enumerate(syms) if s in ("N", "B") and abs(pi[k, 0]) <= 5.2]
        ax.scatter(pi[bn_i, 0], pi[bn_i, 2], s=110, facecolors="none", edgecolors="#64748b", linestyles="--", lw=1.0, zorder=3, label=f"Initial ({d['d_init']:.2f} Å)")
        keep = [k for k in range(len(syms)) if abs(po[k, 0]) <= 5.2 and po[k, 2] >= -0.4]
        for k in sorted(keep, key=lambda idx: po[idx, 1]):
            sk = syms[k]
            r_b = 0.36 if sk == "Rh" else 0.25
            z_at = 45 if sk == "Rh" else (7 if sk == "N" else 5)
            kvs.draw_vesta_ball_2d(ax, po[k, 0], po[k, 2], r_b, sk, z_atomic=z_at, is_emitter=(k == 0), zorder=4.0 + 0.01 * po[k, 1])
        dz = po[0, 2] - pi[0, 2]
        y_top = max(float(po[0, 2]), float(pi[0, 2]))
        ax.annotate("", xy=(0.0, po[0, 2]), xytext=(0.0, pi[0, 2]),
                    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.9), zorder=6)
        ax.text(0.0, y_top + 0.68, f"Δz(N*)={dz:+.2f} Å, d_NB={d['nb_opt']:+.2f} Å", color="#991b1b", fontsize=6.6, fontweight="bold",
                ha="center", va="center", bbox=dict(boxstyle="round,pad=0.18", fc="#fef2f2", ec="#ef4444", lw=0.7), zorder=7)
        for sk, zat in (("N", 7), ("B", 5), ("Rh", 45)):
            ax.plot([], [], "o", color=tuple(kviz._site_color01(sk, zat)), markeredgecolor="#334155", ms=6.2, label=f"BOSS {sk}")
        ax.set_xlim(-5.2, 5.2); ax.set_ylim(-1.15, 4.35); ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (Å)", fontsize=8.6); ax.set_ylabel("Height above Rh(111) (Å)", fontsize=8.2)
        ax.set_title(ov_title, fontweight="bold", fontsize=8.6, pad=8)
        ax.legend(loc="lower center", ncol=2, fontsize=5.9, frameon=True, framealpha=0.94, markerscale=0.72, columnspacing=0.7); ax.grid(alpha=0.22)

    _plot_stereo_vesta_2x4(
        suptitle=suptitle,
        th=th_f, ph=ph_f, exp_m=exp_1, init_m=init_m, opt_m=opt_m,
        exp_ttl=exp_ttl,
        init_ttl=f"(b) {init_tag} ({d['d_init']:.2f}, {d['nb_init']:+.2f} Å)\n[r_w={d['rw_init']:.3f}, R_SI={d['rsi_init']:.3f}]",
        opt_ttl=f"(c) {opt_tag} ({d['d_opt']:.3f}, {d['nb_opt']:+.3f} Å)\n[r_w={d['rw_opt']:.3f}, R_SI={d['rsi_opt']:.3f}]",
        gp_d=d["boss_surrogate"],
        gp_x=("d(N–Rh) (Å)", d["d_init"], d["d_opt"], d["d_lit"]),
        gp_y=("Buckling d_NB (Å)", d["nb_init"], d["nb_opt"], d["nb_lit"]),
        gp_title="(e) BOSS 2D GP R_SI(d_NRh, d_NB)",
        cl_i=cl_i, cl_o=cl_o,
        ttl_i=f"(f) {init_tag}\n(d_NRh={d['d_init']:.2f} Å)",
        ttl_o=f"(g) {opt_tag}\n(d_NRh={d['d_opt']:.3f} Å)",
        elev=15.0, azim=-62.0, poly_centers=None, overlay_fn=_ov,
        out_name=out_name, th_max=float(th_f[-1]), gp_cbar_label="GP R_SI",
    )


def plot_suite_d1_hbn_pore(d: dict[str, Any]) -> None:
    _plot_hbn_pearl_suite(
        d, etpi_path=PEARL_PORE_ETPI,
        suptitle="Raw PEARL h-BN/Rh(111) PORE N 1s BOSS (de Lima 2020, E_kin=161.9 eV, 0°–84°)",
        exp_ttl="(a) Raw PEARL P1 (Pore)\n(3,611 pts, 161.9 eV)",
        init_tag="Low Flat Init", opt_tag="Chemisorbed BOSS",
        ov_title="(h) Pore Chemisorption Shift",
        out_name="fig_boss_stereo_hbn_pore.png",
    )


def plot_suite_d2_hbn_wire(d: dict[str, Any]) -> None:
    _plot_hbn_pearl_suite(
        d, etpi_path=PEARL_WIRE_ETPI,
        suptitle="Raw PEARL h-BN/Rh(111) WIRE N 1s BOSS (de Lima 2020, E_kin=162.6 eV, 0°–84°)",
        exp_ttl="(a) Raw PEARL P2 (Wire)\n(3,611 pts, 162.6 eV)",
        init_tag="Low Buckled Init", opt_tag="Physisorbed BOSS",
        ov_title="(h) Wire Detachment Shift",
        out_name="fig_boss_stereo_hbn_wire.png",
    )


def plot_suite_e_sbag111(d: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(14.4, 8.2), dpi=200)
    s = d["boss_surrogate"]

    ax = fig.add_subplot(2, 3, 1)
    if "grid_2d_axes" in s:
        g0, g1 = np.asarray(s["grid_2d_axes"][0]), np.asarray(s["grid_2d_axes"][1])
        mu2 = np.asarray(s["mu_2d"]); Xo = np.asarray(s["X_obs"])
        G0, G1 = np.meshgrid(g0, g1, indexing="ij")
        cf = ax.contourf(G0, G1, mu2, levels=20, cmap="viridis_r")
        fig.colorbar(cf, ax=ax, shrink=0.88).set_label("GP Intensity R_I")
        ax.scatter(Xo[:, 0], Xo[:, 1], s=26, c="white", edgecolor="#0f172a", lw=0.6, label=f"Samples (n={len(Xo)})")
        ax.scatter([d["dz_init"]], [d["v0_init"]], s=75, c="#94a3b8", marker="s", edgecolor="#0f172a", label=f"Init ({d['dz_init']:+.2f} Å)")
        ax.scatter([d["dz_opt"]], [d["v0_opt"]], s=140, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"Refined ({d['dz_opt']:+.3f} Å)")
        ax.scatter([d["dz_lit"]], [d["v0_lit"]], s=60, c="#38bdf8", marker="D", edgecolor="#0f172a", zorder=5, label=f"Lit (~{d['dz_lit']:+.2f} Å)")
        ax.set_xlabel("Sb vertical offset Δz_Sb (Å)"); ax.set_ylabel("Inner potential V₀ (eV)")
        ax.set_title("(a) 2D GP posterior R_I(Δz_Sb, V₀)", fontweight="bold", fontsize=9.6)
    else:
        gx = np.asarray(s["grid_1d"]); mu1 = np.asarray(s["mu_1d"]); sg1 = np.asarray(s["sigma_1d"])
        xo = np.asarray(s["X_obs"]).ravel(); yo_s = np.asarray(s["Y_obs"]).ravel()
        ax.fill_between(gx, mu1 - 2.0 * sg1, mu1 + 2.0 * sg1, color="#38bdf8", alpha=0.22, label="GP μ ± 2σ")
        ax.plot(gx, mu1, "-", color="#0284c7", lw=2.0, label="GP posterior mean")
        ax.scatter(xo, yo_s, s=28, c="#f59e0b", edgecolor="#0f172a", lw=0.6, zorder=5, label=f"Samples (n={len(xo)})")
        ax.axvline(d["dz_init"], color="#64748b", ls=":", lw=1.3, label=f"Initial ({d['dz_init']:+.2f} Å)")
        ax.axvline(d["dz_opt"], color="#ef4444", ls="-", lw=1.6, label=f"Refined ({d['dz_opt']:+.3f} Å)")
        ax.axvline(d["dz_lit"], color="#16a34a", ls="-.", lw=1.4, label=f"Lit. (~{d['dz_lit']:+.2f} Å)")
        ax.set_xlabel("Sb vertical offset Δz_Sb (Å)"); ax.set_ylabel("Intensity R-factor R_I")
        ax.set_title("(a) 1D GP posterior R_I(Δz_Sb) (V₀=10.5 eV)", fontweight="bold", fontsize=9.6)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.92); ax.grid(alpha=0.22)

    ax = fig.add_subplot(2, 3, 2)
    ph = np.asarray(d["phi_deg"])
    ax.plot(ph, d["y_exp"], "o-", color="#0f172a", lw=1.6, ms=3.0, label="Experiment (Cruguel 1997)")
    ax.plot(ph, d["y_init"], "--", color="#64748b", lw=1.6, label=f"Initial ({d['dz_init']:+.2f} Å; R_I={d['rp_init']:.2f}, r={d['r_init']:.2f})")
    ax.plot(ph, d["y_opt"], "-", color="#0284c7", lw=2.2, label=f"BOSS opt ({d['dz_opt']:+.3f} Å; R_I={d['rp_opt']:.2f}, r={d['r_opt']:.2f})")
    ax.set_ylim(-0.04, 1.24)
    ax.set_xlabel("Azimuthal Angle φ (°) at θ=40°"); ax.set_ylabel("Normalized Intensity (0–1)")
    ax.set_title("(b) Azimuthal φ-Scan: Initial vs. BOSS vs. Exp", fontweight="bold", fontsize=9.6)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.92); ax.grid(alpha=0.22)

    ax = fig.add_subplot(2, 3, 3)
    tr = np.asarray(d["trace_rp"]); ev = np.arange(1, tr.size + 1)
    ax.plot(ev, tr, "o", color="#f59e0b", ms=4.2, label="Sampled R_I")
    ax.step(ev, np.minimum.accumulate(tr), where="post", color="#0284c7", lw=2.2, label="Best R_I")
    ax.axvline(8.5, color="#64748b", ls=":", lw=1.2, label="Sobol → GP eLCB")
    ax.set_xlabel("BOSS Evaluation #"); ax.set_ylabel("Intensity R-Factor R_I")
    ax.set_title("(c) Azimuthal-Scan BOSS Convergence", fontweight="bold", fontsize=9.6)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True); ax.grid(alpha=0.22)
    ax.text(0.50, 0.14, f"{d['n_evals']} evals in {d['wall_s']:.1f} s\n({d['mean_eval_s']:.2f} s/eval)\nR_I: {d['rp_init']:.2f} → {d['rp_opt']:.2f}",
            transform=ax.transAxes, fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#0284c7"))

    cl_i = _build_sbag111(d["dz_init"], d["v0_init"])
    cl_o = _build_sbag111(d["dz_opt"], d["v0_opt"])
    elev_s, azim_s = 18.0, -58.0
    c_sh, hy_sh = _shared_frame(cl_i, cl_o, elev_s, azim_s)
    for idx, (cl_u, ttl) in enumerate([
        (cl_i, f"(d) Initial Displaced (Δz_Sb={d['dz_init']:+.2f} Å)"),
        (cl_o, f"(e) BOSS Substitutional (Δz_Sb={d['dz_opt']:+.3f} Å)"),
    ], start=4):
        ax = fig.add_subplot(2, 3, idx)
        kvs.render_vesta_panel(
            ax, cl_u, elev_deg=elev_s, azim_deg=azim_s, width=760, height=560,
            supersample=2, show_bonds=True, show_emitter=True,
            center=c_sh, half_extent=hy_sh, title=ttl, title_fontsize=9.1, axis_labels=("x", "y", "z"),
        )

    ax6 = fig.add_subplot(2, 3, 6)
    po = np.asarray(cl_o.positions, dtype=np.float64).copy()
    pi = np.asarray(cl_i.positions, dtype=np.float64).copy()
    syms = list(cl_o.symbols)
    ag_top = max(p[2] for p, sym in zip(po, syms) if sym == "Ag")
    po[:, 2] -= ag_top
    pi[:, 2] -= ag_top
    em_o = int(cl_o.emitter_index)
    ax6.axhline(0.0, color="#64748b", lw=1.4, alpha=0.6, zorder=1, label="Top Ag(111) plane (z=0)")
    for k in range(len(syms)):
        if syms[k] == "Ag" and abs(po[k, 2]) < 0.05 and abs(po[k, 0]) <= 3.6:
            kvs.draw_vesta_ball_2d(ax6, po[k, 0], po[k, 2], 0.34, "Ag", z_atomic=47, alpha=0.82, zorder=3)
    ax6.scatter([0.0], [pi[em_o, 2]], s=340, facecolors="none", edgecolors="#64748b", linestyles="--", lw=1.8, zorder=4, label=f"Initial Sb* ({d['dz_init']:+.2f} Å)")
    kvs.draw_vesta_ball_2d(ax6, 0.0, po[em_o, 2], 0.36, "Sb", z_atomic=51, is_emitter=True, zorder=5)
    ax6.plot([], [], "o", color=tuple(kviz._site_color01("Sb", 51)), markeredgecolor="#e11d48", markeredgewidth=1.4, ms=7.8, label=f"BOSS Sb* ({d['dz_opt']:+.3f} Å)")
    ax6.annotate("", xy=(0.55, po[em_o, 2]), xytext=(0.55, pi[em_o, 2]), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.0), zorder=6)
    ax6.text(0.68, 0.5 * (po[em_o, 2] + pi[em_o, 2]), f"Δz={po[em_o,2]-pi[em_o,2]:+.3f} Å", color="#991b1b", fontsize=7.8, fontweight="bold",
             va="center", bbox=dict(boxstyle="round,pad=0.16", fc="#fef2f2", ec="#ef4444", lw=0.7))
    ax6.set_xlim(-3.4, 3.4); ax6.set_ylim(-1.15, 1.15); ax6.set_aspect("equal", adjustable="box")
    ax6.set_xlabel("x (Å)"); ax6.set_ylabel("Height above Ag(111) (Å)")
    ax6.set_title("(f) Sb Vertical Shift Overlay (Initial → BOSS)", fontweight="bold", fontsize=9.2)
    ax6.legend(loc="lower center", ncol=2, fontsize=6.6, frameon=True, framealpha=0.94, markerscale=0.58); ax6.grid(alpha=0.22)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    for p in (OUT_DIR / "fig_boss_azim_sbag111.png", ART_DIR / "fig_boss_azim_sbag111.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_boss_azim_sbag111.png'}", flush=True)


def main() -> None:
    if "--replot" in sys.argv:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if "suite_c_ws2" in data:
            plot_suite_c_ws2(data["suite_c_ws2"])
        if "suite_d1_hbn_pore" in data:
            plot_suite_d1_hbn_pore(data["suite_d1_hbn_pore"])
        if "suite_d2_hbn_wire" in data:
            plot_suite_d2_hbn_wire(data["suite_d2_hbn_wire"])
        if "suite_e_sbag111" in data:
            plot_suite_e_sbag111(data["suite_e_sbag111"])
        return
    if "--hbn-only" in sys.argv:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
        data.pop("suite_d_hbn_rh111", None)
        d1 = run_suite_d1_hbn_pore()
        d2 = run_suite_d2_hbn_wire()
        data["suite_d1_hbn_pore"] = d1
        data["suite_d2_hbn_wire"] = d2
        OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Updated JSON: {OUT_JSON}", flush=True)
        plot_suite_d1_hbn_pore(d1)
        plot_suite_d2_hbn_wire(d2)
        return
    if "--ws2-sbag-only" in sys.argv:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
        dc = run_suite_c_ws2()
        de = run_suite_e_sbag111()
        data["suite_c_ws2"] = dc
        data["suite_e_sbag111"] = de
        OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Updated JSON: {OUT_JSON}", flush=True)
        plot_suite_c_ws2(dc)
        plot_suite_e_sbag111(de)
        return
    print("=== Extended BOSS + VESTA Suite (WS2, h-BN/Rh(111) Pore & Wire, Sb/Ag(111)) ===", flush=True)
    dc = run_suite_c_ws2()
    d1 = run_suite_d1_hbn_pore()
    d2 = run_suite_d2_hbn_wire()
    de = run_suite_e_sbag111()
    OUT_JSON.write_text(json.dumps({
        "suite_c_ws2": dc,
        "suite_d1_hbn_pore": d1,
        "suite_d2_hbn_wire": d2,
        "suite_e_sbag111": de,
    }, indent=2), encoding="utf-8")
    print(f"Saved JSON: {OUT_JSON}", flush=True)
    plot_suite_c_ws2(dc)
    plot_suite_d1_hbn_pore(d1)
    plot_suite_d2_hbn_wire(d2)
    plot_suite_e_sbag111(de)


if __name__ == "__main__":
    main()
