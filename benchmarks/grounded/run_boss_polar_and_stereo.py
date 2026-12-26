#!/usr/bin/env python3
"""Phase 2B — Polar Theta-Scan & 2D Stereographic Map BOSS Structure Determination.

Extends BOSS automated Bayesian structure search across ALL canonical PED/XPD scan modes:
  - Demo A (Polar theta-scan): CO/Fe(001) C 1s / O 1s ratio (Saiki 1989, 1,202 eV, 0-82 deg)
      2D BOSS over (tilt tau_deg in [0, 75], height z_C in [0.05, 0.70] A) from upright initial guess.
      Generates fig_boss_polar_cofe001.png (2x3: GP contour, polar curve before/after/exp,
      convergence, 3D initial upright, 3D BOSS tilted, zoomed dashed-ghost shift overlay).
  - Demo B (2D Stereographic map): 2H-MoS2/Au(111) Mo 3d (Bana 2018, 130 eV, 38,999 raw pixels)
      2D BOSS over (lattice a_A in [2.85, 3.45], Mo-S z_S in [1.25, 1.90] A) from strained initial guess.
      Generates fig_boss_stereo_mos2.png (2x4: Exp/Init/BOSS/|diff| stereograms in house r=tan(theta/2)
      projection, plus GP contour, 3D initial strained, 3D BOSS-optimized, zoomed overlay).

Outputs:
  - benchmarks/grounded/final_v050/boss_polar_and_stereo.json
  - benchmarks/grounded/final_v050/fig_boss_polar_cofe001.png
  - benchmarks/grounded/final_v050/fig_boss_stereo_mos2.png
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

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "benchmarks"))
sys.path.insert(0, str(_REPO / "benchmarks" / "grounded"))

import korringa as kg
from korringa import metrics as kp_metrics
from korringa import verify
from korringa.fit import FitConfig, FitParameter, FitParameterTree, run_boss_fit
from korringa.slab import tpp2m_imfp_A

OUT_DIR = Path(__file__).resolve().parent / "final_v050"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "boss_polar_and_stereo.json"
ART_DIR = Path(_ART)
ART_DIR.mkdir(parents=True, exist_ok=True)

DATA_COFE_TXT = Path(
    _EXT + "research_differentiable_ms/experiments/data/cofe001_c1s_polar_100_saiki1989.txt"
)
DATA_MOS2_NPZ = Path(
    _EXT + "Full_Potential_MsSpec/release/msspec-fp/examples/data/mos2_bana2018_chi.npz"
)


def _norm_chi(vals: np.ndarray) -> np.ndarray:
    a = np.asarray(vals, dtype=np.float64)
    m = float(np.nanmean(a))
    return a / max(m, 1e-30) - 1.0


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x, y = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if np.sum(m) < 5:
        return float("nan")
    xm, ym = x[m] - np.mean(x[m]), y[m] - np.mean(y[m])
    den = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    return float(np.dot(xm, ym) / den) if den > 1e-24 else float("nan")


def _rchi(calc: np.ndarray, exp: np.ndarray) -> float:
    c, e = np.asarray(calc, float).ravel(), np.asarray(exp, float).ravel()
    m = np.isfinite(c) & np.isfinite(e)
    if np.sum(m) < 5:
        return float("nan")
    cm, em = c[m], e[m]
    den = float(np.dot(cm, cm))
    a = max(float(np.dot(cm, em) / den) if den > 1e-30 else 1.0, 0.0)
    ref = float(np.sum(em ** 2))
    return float(np.sum((a * cm - em) ** 2) / ref) if ref > 1e-30 else float("nan")


def _build_cofe001(tau_deg: float, z_c: float, *, radius_A: float = 10.0, l_max: int = 16) -> kg.Cluster:
    """Converged multi-layer tilted CO/Fe(001) hollow site (N>=150 at radius_A=10.0 A, l_max=16 for 1202 eV)."""
    fe_a = 2.8665
    h = fe_a / 2.0
    tau = math.radians(float(tau_deg))
    c_pos = np.array([0.0, 0.0, 0.0])
    o_pos = np.array([1.15 * math.sin(tau), 0.0, 1.15 * math.cos(tau)])
    pos, syms = [c_pos, o_pos], ["C", "O"]
    n_lat = int(math.ceil(radius_A / h)) + 2
    n_layers = int(math.ceil(radius_A / h)) + 1
    for lk in range(n_layers):
        z_layer = -float(z_c) - lk * h
        want_odd = (lk % 2 == 0)
        for ix in range(-n_lat, n_lat + 1):
            if (abs(ix) % 2 == 1) != want_odd:
                continue
            for iy in range(-n_lat, n_lat + 1):
                if (abs(iy) % 2 == 1) != want_odd:
                    continue
                p = np.array([ix * h, iy * h, z_layer])
                if float(np.linalg.norm(p)) <= radius_A:
                    pos.append(p)
                    syms.append("Fe")
    return kg.Cluster(
        np.asarray(pos, dtype=np.float64), syms, emitter_index=0, l_max=l_max,
        z_surf=-float(z_c), V0_eV=10.0, temperature_K=300.0, debye_temp_K=470.0, core_level="1s",
    )


def _eval_cofe_polar(tau_deg: float, z_c: float, th_fe: np.ndarray, imfp_fe: float) -> tuple[np.ndarray, bool]:
    cl = _build_cofe001(tau_deg, z_c, radius_A=10.0, l_max=16)
    try:
        verify.verify_cluster(cl, allow_above_surface=True)
    except Exception:
        return np.zeros_like(th_fe), False
    dev = "cuda" if bool(kg.gpu_info().get("cuda_available", False)) else "cpu"
    pot = kg.PotentialConfig(xc_model="hedin_lundqvist_complex", imfp_override_A=imfp_fe, l_max=16, device=dev)
    solv = kg.SolverConfig(method="fgmres_p3_ord2", device=dev, precision="mixed", tol=1e-4, thermal_tmatrix=True)
    post = kg.PostConfig(pol_mode="unpolarized", light_theta_deg=55.0, light_phi_deg=0.0, fixed_crystal=False, cone_sigma_deg=3.0, device=dev)
    ph_z = np.zeros_like(th_fe)
    rots = (0.0, 90.0, 180.0, 270.0)
    rc = np.asarray(kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post, rotations_deg=rots).run([1202.0], th_fe, ph_z).intensity, dtype=np.float64).ravel()
    cl_o = cl.with_emitter(1)
    ro = np.asarray(kg.Simulation(cl_o, potential_config=pot, solver_config=solv, post_config=post, rotations_deg=rots).run([1202.0], th_fe, ph_z).intensity, dtype=np.float64).ravel()
    return rc / np.maximum(ro, 1e-30), True


def run_demo_a_polar_cofe() -> dict[str, Any]:
    print("[Demo A — Polar θ-Scan BOSS] CO/Fe(001) C 1s / O 1s (Saiki 1989, 1202 eV)...", flush=True)
    if not DATA_COFE_TXT.exists():
        # Fallback: locate from experimental_grounded.py path
        alt = Path("final_v050/experimental_grounded.json")
        eg = json.loads(alt.read_text())
        th_fe = np.asarray(eg["systems"]["co_fe001"]["x"], dtype=np.float64)
        y_fe = np.asarray(eg["systems"]["co_fe001"]["exp"], dtype=np.float64) + 1.0
    else:
        raw_fe = np.loadtxt(DATA_COFE_TXT)
        m_pos = raw_fe[:, 0] >= 0.0
        th_fe = raw_fe[m_pos, 0][::2]
        y_fe = raw_fe[m_pos, 1][::2]
    imfp_fe = float(tpp2m_imfp_A(1202.0, material="Fe"))

    tau_init, zc_init = 10.0, 0.50
    ratio_init, _ = _eval_cofe_polar(tau_init, zc_init, th_fe, imfp_fe)
    rp_init = float(kp_metrics.pendry_rp(th_fe, ratio_init, y_fe, vi=10.0, axis="angle"))
    r_init = _pearson(_norm_chi(ratio_init), _norm_chi(y_fe))
    print(f"  Initial upright (tau={tau_init:.1f} deg, z_C={zc_init:.2f} A): R_P={rp_init:.3f} r={r_init:.3f}", flush=True)

    trace_rp: list[float] = []
    times: list[float] = []

    def _obj(x: np.ndarray) -> float:
        tau_d, zc = float(x[0]), float(x[1])
        t0 = time.perf_counter()
        ratio, ok = _eval_cofe_polar(tau_d, zc, th_fe, imfp_fe)
        dt = time.perf_counter() - t0
        times.append(dt)
        if not ok:
            trace_rp.append(2.0)
            return 2.0
        rp = float(kp_metrics.pendry_rp(th_fe, ratio, y_fe, vi=10.0, axis="angle"))
        r = _pearson(_norm_chi(ratio), _norm_chi(y_fe))
        trace_rp.append(rp)
        print(f"  eval {len(trace_rp):2d}: tau={tau_d:5.1f} deg, z_C={zc:.3f} A -> R_P={rp:.3f} r={r:.3f} ({dt:.2f}s)", flush=True)
        return rp

    tree = FitParameterTree([
        FitParameter("tau_deg", value=tau_init, bounds=(0.0, 75.0)),
        FitParameter("z_c_A", value=zc_init, bounds=(0.05, 0.70), is_spatial=True),
    ])
    cfg = FitConfig(
        loss_mode="pendry_rp", use_boss=True, use_lbfgs=True, lbfgs_max_iters=8,
        boss_initpts=8, boss_iterpts=18, boss_yrange=(0.0, 1.8),
        enforce_wavelength_step_cap=False, seed=42,
    )
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t0

    tau_opt = float(res.best_params["tau_deg"])
    zc_opt = float(res.best_params["z_c_A"])
    ratio_opt, _ = _eval_cofe_polar(tau_opt, zc_opt, th_fe, imfp_fe)
    rp_opt = float(kp_metrics.pendry_rp(th_fe, ratio_opt, y_fe, vi=10.0, axis="angle"))
    r_opt = _pearson(_norm_chi(ratio_opt), _norm_chi(y_fe))
    rr = math.sqrt(8.0 * 10.0 / max(float(th_fe[-1] - th_fe[0]), 1.0))
    cl_chk = _build_cofe001(tau_opt, zc_opt, radius_A=10.0, l_max=16)
    surr_xa = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_a = int(len(surr_xa)) if len(surr_xa) > 0 else min(len(trace_rp), 26)

    print(
        f"[Demo A DONE] N={cl_chk.n_atoms} l_max=16 | tau={tau_opt:.1f} deg (Saiki 1989: 55+-2 deg), z_C={zc_opt:.3f} A | "
        f"R_P: {rp_init:.3f}->{rp_opt:.3f} | r: {r_init:.3f}->{r_opt:.3f} | {n_boss_a} BOSS (+{max(0, len(trace_rp)-n_boss_a)} polish) evals in {wall_s:.1f}s",
        flush=True,
    )
    return {
        "system": "CO/Fe(001) C 1s / O 1s Polar XPD (Saiki 1989, 1202 eV, converged cluster)",
        "n_atoms": int(cl_chk.n_atoms),
        "l_max": 16,
        "theta_deg": th_fe.tolist(),
        "chi_exp": _norm_chi(y_fe).tolist(),
        "chi_init": _norm_chi(ratio_init).tolist(),
        "chi_opt": _norm_chi(ratio_opt).tolist(),
        "tau_init": tau_init, "zc_init": zc_init,
        "tau_opt": round(tau_opt, 2), "zc_opt": round(zc_opt, 4),
        "tau_lit": 55.0, "zc_lit": 0.22,
        "rp_init": round(rp_init, 4), "r_init": round(r_init, 4),
        "rp_opt": round(rp_opt, 4), "r_opt": round(r_opt, 4),
        "pendry_rr": round(rr, 4),
        "n_evals": n_boss_a,
        "n_total_evals": len(trace_rp),
        "wall_s": round(wall_s, 2),
        "mean_eval_s": round(float(np.mean(times)), 3),
        "trace_rp": [round(float(v), 5) for v in trace_rp],
        "boss_surrogate": res.boss_surrogate,
    }


def _build_mos2(a_A: float, z_s: float, *, radius_A: float = 7.2, l_max: int = 10) -> kg.Cluster:
    a1 = np.array([float(a_A), 0.0, 0.0])
    a2 = np.array([0.5 * float(a_A), 0.5 * math.sqrt(3.0) * float(a_A), 0.0])
    bs = (a1 + a2) / 3.0
    pos, sym = [], []
    for n1 in range(-4, 5):
        for n2 in range(-4, 5):
            rc = n1 * a1 + n2 * a2
            for p, s in ((rc, "Mo"), (rc + bs + np.array([0.0, 0.0, float(z_s)]), "S"), (rc + bs + np.array([0.0, 0.0, -float(z_s)]), "S")):
                if np.linalg.norm(p) <= radius_A:
                    pos.append(p); sym.append(s)
    pa = np.asarray(pos, dtype=np.float64)
    ei = int(np.argmin(np.linalg.norm(pa, axis=1)))
    return kg.Cluster(pa, sym, emitter_index=ei, l_max=l_max, z_surf=float(z_s), V0_eV=6.0, temperature_K=300.0, debye_temp_K=475.0, core_level="3d")


def _sim_mos2_chi(a_A: float, z_s: float, th_src: np.ndarray, ph_w: np.ndarray, th_f: np.ndarray, imfp_mo: float) -> tuple[np.ndarray, bool]:
    cl = _build_mos2(a_A, z_s, radius_A=7.2, l_max=10)
    try:
        verify.verify_cluster(cl, allow_above_surface=True)
    except Exception:
        return np.zeros((th_f.size, 360)), False
    pot = kg.PotentialConfig(xc_model="hedin_lundqvist_complex", imfp_override_A=imfp_mo, l_max=10, device="cuda")
    solv = kg.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="mixed", tol=1e-3, thermal_tmatrix=True, device="cuda")
    post = kg.PostConfig(pol_mode="goniometer_linear", light_theta_deg=70.0, light_phi_deg=0.0, fixed_crystal=False, device="cuda")
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run([130.0], tg.ravel(), pg.ravel())
    w_ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
    full_ig = np.tile(w_ig, (1, 3))
    # Upsample smoothly onto 1x1 deg and compute ring-normalized chi
    rgi = RegularGridInterpolator((th_src, np.arange(0.0, 361.0, 4.0)), np.hstack([full_ig, full_ig[:, :1]]), bounds_error=False, fill_value=None)
    TG, PG = np.meshgrid(th_f, np.arange(360.0), indexing="ij")
    ig_1 = rgi(np.stack([TG, PG], axis=-1))
    ig_sm = gaussian_filter(ig_1, sigma=(2.0, 2.0), mode=("reflect", "wrap"))
    mr = np.mean(ig_sm, axis=1, keepdims=True)
    chi = (ig_sm - mr) / np.maximum(mr, 1e-30)
    idx_m = (60 - np.arange(360)) % 360
    return 0.5 * (chi + chi[:, idx_m]), True


def run_demo_b_stereo_mos2() -> dict[str, Any]:
    print("[Demo B — 2D Stereographic Map BOSS] 2H-MoS2/Au(111) Mo 3d (Bana 2018, 130 eV)...", flush=True)
    z = np.load(DATA_MOS2_NPZ)
    r_d = np.asarray(z["r_disc"], dtype=np.float64)
    az_d = np.asarray(z["azimuth_deg"], dtype=np.float64) % 360.0
    chi_r = np.asarray(z["chi"], dtype=np.float64)
    th_d = np.degrees(2.0 * np.arctan(r_d * math.tan(0.5 * math.radians(79.3))))

    th_f = np.arange(0.0, 71.0, 1.0)
    ph_f = np.arange(0.0, 360.0, 1.0)
    th_src = np.arange(0.0, 72.0, 4.0)
    ph_w = np.arange(0.0, 120.0, 4.0)
    imfp_mo = float(tpp2m_imfp_A(130.0, material="Mo"))

    # Bin experimental 38,999 pixels onto 2x2 deg -> 1x1 deg (NaN outside measured sector!)
    th_b = np.arange(0.0, 72.0, 2.0)
    ph_b = np.arange(0.0, 362.0, 2.0)
    acc = np.zeros((th_b.size - 1, ph_b.size - 1))
    cnt = np.zeros((th_b.size - 1, ph_b.size - 1), dtype=np.int64)
    it = np.clip(np.searchsorted(th_b, th_d) - 1, 0, acc.shape[0] - 1)
    ip = np.clip(np.searchsorted(ph_b, az_d) - 1, 0, acc.shape[1] - 1)
    np.add.at(acc, (it, ip), chi_r); np.add.at(cnt, (it, ip), 1)
    exp_2 = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    th_2c, ph_2c = 0.5 * (th_b[:-1] + th_b[1:]), 0.5 * (ph_b[:-1] + ph_b[1:])
    rgi_e = RegularGridInterpolator(
        (th_2c, np.concatenate([[ph_2c[-1] - 360.0], ph_2c, [ph_2c[0] + 360.0]])),
        np.hstack([exp_2[:, -1:], exp_2, exp_2[:, :1]]),
        method="nearest", bounds_error=False, fill_value=np.nan,
    )
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    exp_1 = rgi_e(np.stack([TG, PG], axis=-1))

    # Calibrate azimuthal alignment once at the literature geometry so BOSS optimizes pure structure (a, z_S)
    chi_lit, _ = _sim_mos2_chi(3.170, 1.585, th_src, ph_w, th_f, imfp_mo)
    rgi_l = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([chi_lit, chi_lit[:, :1]]), bounds_error=False, fill_value=None)
    best_al = (-2.0, 0, False)
    for mir in (False, True):
        az_u = (-az_d) % 360.0 if mir else az_d
        for sh in range(0, 120, 2):
            ys = rgi_l(np.column_stack([th_d, (az_u - sh) % 360.0]))
            rp = _pearson(ys, chi_r)
            if rp > best_al[0]:
                best_al = (rp, sh, mir)
    _, sh_opt, mir_opt = best_al
    az_eval = ((-az_d if mir_opt else az_d) - sh_opt) % 360.0
    ph_eval = ((-ph_f if mir_opt else ph_f) - sh_opt) % 360.0

    def _score_map(chi_map: np.ndarray) -> tuple[float, float, np.ndarray]:
        rgi_s = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([chi_map, chi_map[:, :1]]), bounds_error=False, fill_value=None)
        ys = rgi_s(np.column_stack([th_d, az_eval]))
        rc = _rchi(ys, chi_r)
        rp = _pearson(ys, chi_r)
        map_al = rgi_s(np.stack(np.meshgrid(th_f, ph_eval, indexing="ij"), axis=-1))
        return rc, rp, map_al

    a_init, zs_init = 2.95, 1.35
    chi_i, _ = _sim_mos2_chi(a_init, zs_init, th_src, ph_w, th_f, imfp_mo)
    rchi_init, r_init, map_init = _score_map(chi_i)
    print(f"  Initial strained (a={a_init:.2f} A, z_S={zs_init:.2f} A): R_chi={rchi_init:.3f} r={r_init:.3f} (align sh={sh_opt}, mir={mir_opt})", flush=True)

    trace_rchi: list[float] = []
    times: list[float] = []

    def _obj(x: np.ndarray) -> float:
        aa, zz = float(x[0]), float(x[1])
        t0 = time.perf_counter()
        cm, ok = _sim_mos2_chi(aa, zz, th_src, ph_w, th_f, imfp_mo)
        dt = time.perf_counter() - t0
        times.append(dt)
        if not ok:
            trace_rchi.append(1.5)
            return 1.5
        rc, rp, _ = _score_map(cm)
        trace_rchi.append(rc)
        print(f"  eval {len(trace_rchi):2d}: a={aa:.3f} A, z_S={zz:.3f} A -> R_chi={rc:.3f} r={rp:.3f} ({dt:.2f}s)", flush=True)
        return rc

    tree = FitParameterTree([
        FitParameter("a_A", value=a_init, bounds=(2.85, 3.45), is_spatial=True),
        FitParameter("z_S_A", value=zs_init, bounds=(1.25, 1.90), is_spatial=True),
    ])
    cfg = FitConfig(
        loss_mode="r_chi", use_boss=True, use_lbfgs=True, lbfgs_max_iters=8,
        boss_initpts=8, boss_iterpts=18, boss_yrange=(0.0, 1.2),
        enforce_wavelength_step_cap=False, seed=42,
    )
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t0

    a_opt = float(res.best_params["a_A"])
    zs_opt = float(res.best_params["z_S_A"])
    chi_o, _ = _sim_mos2_chi(a_opt, zs_opt, th_src, ph_w, th_f, imfp_mo)
    rchi_opt, r_opt, map_opt = _score_map(chi_o)
    surr_x = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_m = int(len(surr_x)) if len(surr_x) > 0 else min(len(trace_rchi), 26)
    print(
        f"[Demo B DONE] a={a_opt:.3f} A (lit 3.170), z_S={zs_opt:.3f} A (lit 1.585) | "
        f"R_chi: {rchi_init:.3f}->{rchi_opt:.3f} | r: {r_init:.3f}->{r_opt:.3f} | {n_boss_m} BOSS (+{max(0, len(trace_rchi)-n_boss_m)} polish) evals in {wall_s:.1f}s",
        flush=True,
    )
    return {
        "system": "1H-MoS2/Au(111) Mo 3d (Bana 2018, 130 eV, 38,999 px)",
        "th_grid": th_f, "ph_grid": ph_f,
        "exp_map": exp_1, "init_map": map_init, "opt_map": map_opt,
        "a_init": a_init, "zs_init": zs_init,
        "a_opt": round(a_opt, 4), "zs_opt": round(zs_opt, 4),
        "a_lit": 3.170, "zs_lit": 1.585,
        "rchi_init": round(rchi_init, 4), "r_init": round(r_init, 4),
        "rchi_opt": round(rchi_opt, 4), "r_opt": round(r_opt, 4),
        "n_evals": n_boss_m, "n_total_evals": len(trace_rchi), "wall_s": round(wall_s, 2),
        "mean_eval_s": round(float(np.mean(times)), 3),
        "trace_rchi": [round(float(v), 5) for v in trace_rchi],
        "boss_surrogate": res.boss_surrogate,
    }


def plot_demo_a_polar(d: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(14.4, 7.9), dpi=200)
    s = d["boss_surrogate"]
    g0, g1 = np.asarray(s["grid_2d_axes"][0]), np.asarray(s["grid_2d_axes"][1])
    mu2 = np.asarray(s["mu_2d"])
    Xo = np.asarray(s["X_obs"])
    G0, G1 = np.meshgrid(g0, g1, indexing="ij")

    # (a) GP Contour
    ax = fig.add_subplot(2, 3, 1)
    cf = ax.contourf(G0, G1, mu2, levels=20, cmap="viridis_r")
    fig.colorbar(cf, ax=ax, shrink=0.88).set_label("GP Pendry R_P")
    ax.scatter(Xo[:, 0], Xo[:, 1], s=28, c="white", edgecolor="#0f172a", lw=0.6, label=f"Samples (n={len(Xo)})")
    ax.scatter([d["tau_init"]], [d["zc_init"]], s=75, c="#94a3b8", marker="s", edgecolor="#0f172a", label=f"Init ({d['tau_init']:.0f}°, {d['zc_init']:.2f} Å)")
    ax.scatter([d["tau_opt"]], [d["zc_opt"]], s=140, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"BOSS ({d['tau_opt']:.1f}°, {d['zc_opt']:.2f} Å)")
    ax.axvspan(53.0, 57.0, color="#38bdf8", alpha=0.22, zorder=2, label=r"Saiki 1989 ($\tau=55^\circ\pm 2^\circ$)")
    ax.axvline(55.0, color="#38bdf8", ls="--", lw=1.4, zorder=3)
    ax.set_ylim(0.01, 0.72)
    ax.set_xlabel("CO Tilt Angle τ (°)"); ax.set_ylabel("C Height z_C (Å)")
    ax.set_title("(a) BOSS 2D GP Surrogate R_P(τ, z_C)", fontweight="bold", fontsize=9.8)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.92); ax.grid(alpha=0.22)

    # (b) Polar curve before/after/exp
    ax = fig.add_subplot(2, 3, 2)
    th = np.asarray(d["theta_deg"])
    ax.plot(th, d["chi_exp"], "o-", color="#0f172a", lw=1.6, ms=3.2, label="Experiment (Saiki 1989)")
    ax.plot(th, d["chi_init"], "--", color="#64748b", lw=1.6, label=f"Initial ({d['tau_init']:.0f}°; R_P={d['rp_init']:.2f}, r={d['r_init']:.2f})")
    ax.plot(th, d["chi_opt"], "-", color="#0284c7", lw=2.2, label=f"BOSS opt ({d['tau_opt']:.1f}°; R_P={d['rp_opt']:.2f}, r={d['r_opt']:.2f})")
    ax.set_ylim(-0.24, 0.49)
    ax.set_xlabel("Polar Angle θ (°) [100]"); ax.set_ylabel("Relative Modulation (ratio/mean − 1)")
    ax.set_title("(b) Polar θ-Scan: Initial vs. BOSS vs. Exp", fontweight="bold", fontsize=9.8)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92); ax.grid(alpha=0.22)

    # (c) Convergence trace (BOSS active-learning stage)
    ax = fig.add_subplot(2, 3, 3)
    tr_all = np.asarray(d["trace_rp"])
    n_boss_a = int(d["n_evals"])
    n_pol_a = max(0, int(d.get("n_total_evals", tr_all.size)) - n_boss_a)
    tr = tr_all[:n_boss_a]
    ev = np.arange(1, tr.size + 1)
    ax.plot(ev, tr, "o", color="#f59e0b", ms=4.2, label="Sampled R_P")
    ax.step(ev, np.minimum.accumulate(tr), where="post", color="#0284c7", lw=2.2, label="Best R_P")
    ax.axvline(8.5, color="#64748b", ls=":", lw=1.2, label="Sobol → GP eLCB")
    ax.set_xlabel("BOSS Evaluation #"); ax.set_ylabel("Pendry R_P")
    ax.set_title("(c) Polar-Scan BOSS Convergence", fontweight="bold", fontsize=9.8)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True); ax.grid(alpha=0.22)
    pol_note = f"+{n_pol_a}={n_boss_a + n_pol_a}" if n_pol_a > 0 else f"{n_boss_a}"
    ax.text(0.42, 0.14, f"{n_boss_a}{f'+{n_pol_a}={n_boss_a + n_pol_a}' if n_pol_a > 0 else ''} evals ({d['wall_s']:.1f} s)\n(GP+polish; {d['mean_eval_s']:.2f} s/eval)\nR_P: {d['rp_init']:.2f} → {d['rp_opt']:.2f}",
            transform=ax.transAxes, fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#0284c7"))

    # (d)-(e) VESTA-grade 3D Initial upright vs BOSS tilted (locked shared camera frame)
    from korringa import viz as kviz, viz_studio as kvs
    cl_i = _build_cofe001(d["tau_init"], d["zc_init"])
    cl_o = _build_cofe001(d["tau_opt"], d["zc_opt"])
    elev_a, azim_a = 18.0, -64.0
    p_all = np.vstack([np.asarray(cl_i.positions, dtype=np.float64), np.asarray(cl_o.positions, dtype=np.float64)])
    c_shared_a = 0.5 * (p_all.min(axis=0) + p_all.max(axis=0))
    _, hy_i, _ = kviz.compute_camera_frame(cl_i, elev_deg=elev_a, azim_deg=azim_a, width=760, height=560, style="vesta", center=c_shared_a)
    _, hy_o, _ = kviz.compute_camera_frame(cl_o, elev_deg=elev_a, azim_deg=azim_a, width=760, height=560, style="vesta", center=c_shared_a)
    hy_shared_a = max(hy_i, hy_o)
    for idx, (cl_u, ttl) in enumerate([
        (cl_i, f"(d) Initial Upright (τ={d['tau_init']:.0f}°, z_C={d['zc_init']:.2f} Å)"),
        (cl_o, f"(e) BOSS Tilted (τ={d['tau_opt']:.1f}°, z_C={d['zc_opt']:.2f} Å)"),
    ], start=4):
        ax = fig.add_subplot(2, 3, idx)
        kvs.render_vesta_panel(
            ax, cl_u, elev_deg=elev_a, azim_deg=azim_a, width=760, height=560,
            supersample=2, show_bonds=True, show_emitter=True,
            center=c_shared_a, half_extent=hy_shared_a,
            title=ttl, title_fontsize=9.1, axis_labels=("x", "y", "z"),
        )

    # (f) Zoomed side-view overlay (VESTA-shaded balls + dual-colored bond stick)
    ax = fig.add_subplot(2, 3, 6)
    zi_c, zo_c = d["zc_init"], d["zc_opt"]
    ti, to = math.radians(d["tau_init"]), math.radians(d["tau_opt"])
    xi_o, zi_o = 1.15 * math.sin(ti), zi_c + 1.15 * math.cos(ti)
    xo_o, zo_o = 1.15 * math.sin(to), zo_c + 1.15 * math.cos(to)
    tl = math.radians(d["tau_lit"])
    ax.axhline(0.0, color="#64748b", lw=1.6, ls="-", alpha=0.65, zorder=1)
    kvs.draw_vesta_ball_2d(ax, 0.0, 0.0, 0.12, "Fe", z_atomic=26, alpha=0.22, zorder=1.2)
    # Dashed ghost initial CO
    ax.plot([0, xi_o], [zi_c, zi_o], "--", color="#64748b", lw=1.9, zorder=2)
    ax.scatter([0, xi_o], [zi_c, zi_o], s=260, facecolors="none", edgecolors="#64748b", linestyles="--", lw=1.7, zorder=3, label=f"Initial (τ={d['tau_init']:.0f}°)")
    # Dual-colored BOSS CO bond stick
    xm_b, zm_b = 0.5 * xo_o, 0.5 * (zo_c + zo_o)
    c_col = kviz._site_color01("C", 6)
    o_col = kviz._site_color01("O", 8)
    ax.plot([0, xm_b], [zo_c, zm_b], "-", color=tuple(c_col), lw=5.2, solid_capstyle="round", zorder=3.5)
    ax.plot([xm_b, xo_o], [zm_b, zo_o], "-", color=tuple(o_col), lw=5.2, solid_capstyle="round", zorder=3.5)
    kvs.draw_vesta_ball_2d(ax, 0.0, zo_c, 0.145, "C", z_atomic=6, is_emitter=True, zorder=5)
    kvs.draw_vesta_ball_2d(ax, xo_o, zo_o, 0.130, "O", z_atomic=8, zorder=5)
    # Legend proxies
    ax.plot([], [], "-", color="#334155", lw=2.2, label=f"BOSS opt (τ={d['tau_opt']:.1f}°)")
    ax.plot([0, 1.15 * math.sin(tl)], [d["zc_lit"], d["zc_lit"] + 1.15 * math.cos(tl)], ":", color="#0284c7", lw=2.2, zorder=4, label=f"{d['tau_lit']:.0f}° tilt ref.")
    ax.plot([], [], "-", color="#64748b", lw=1.6, label="Top Fe(001) plane (z=0)")
    ax.annotate("", xy=(xo_o, zo_o + 0.14), xytext=(xi_o, zi_o - 0.14), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.0), zorder=6)
    ax.text(0.5 * (xi_o + xo_o) + 0.11, 0.5 * (zi_o + zo_o) + 0.07, f"Δτ={d['tau_opt'] - d['tau_init']:+.1f}°", color="#991b1b", fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="#fef2f2", ec="#ef4444", lw=0.7))
    ax.set_xlim(-0.42, 1.58); ax.set_ylim(-0.22, 1.92); ax.set_aspect("equal")
    ax.set_xlabel("x (Å) [100]"); ax.set_ylabel("Height above Fe(001) (Å)")
    ax.set_title("(f) CO Tilt Shift Overlay (Initial → BOSS)", fontweight="bold", fontsize=9.3)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.94, markerscale=0.55); ax.grid(alpha=0.22)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_boss_polar_cofe001.pdf")
    for p in (OUT_DIR / "fig_boss_polar_cofe001.png", ART_DIR / "fig_boss_polar_cofe001.png"):
        if p == OUT_DIR / "fig_boss_polar_cofe001.png" or p.resolve() != (OUT_DIR / "fig_boss_polar_cofe001.png").resolve():
            fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved polar BOSS figure: {OUT_DIR / 'fig_boss_polar_cofe001.png'}", flush=True)


def _plot_stereo(ax, th_1d, ph_1d, grid, cmap, vmin, vmax, title):
    r_1d = np.tan(np.radians(th_1d / 2.0))
    ph_ext = np.radians(np.append(ph_1d, 360.0))
    g_ext = np.hstack([grid, grid[:, :1]])
    PM, RM = np.meshgrid(ph_ext, r_1d)
    ax.set_facecolor("#e5e7eb")
    pcm = ax.pcolormesh(PM, RM, g_ext, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0.0, math.tan(math.radians(70.0 / 2.0)))
    ax.set_rticks([math.tan(math.radians(15.0)), math.tan(math.radians(30.0))])
    ax.set_yticklabels(["30°", "60°"], fontsize=6.5, color="#334155")
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=7.2)
    ax.grid(color="#64748b", alpha=0.35, ls="--", lw=0.6)
    ax.set_title(title, fontsize=8.8, fontweight="bold", pad=10)
    return pcm


def plot_demo_b_stereo(d: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(16.2, 8.4), dpi=200)
    th, ph = d["th_grid"], d["ph_grid"]
    exp_m, init_m, opt_m = d["exp_map"], d["init_map"], d["opt_map"]
    diff_m = np.where(np.isfinite(exp_m), np.abs(opt_m - exp_m), np.nan)

    # Explicit non-overlapping layout: equal-sized Row-1 polar discs + dedicated side colorbars
    w_p, h_p, y1 = 0.178, 0.335, 0.545
    xs1 = [0.078, 0.298, 0.518, 0.738]
    ax1 = fig.add_axes([xs1[0], y1, w_p, h_p], projection="polar")
    pcm = _plot_stereo(ax1, th, ph, exp_m, "RdBu_r", -0.6, 0.6, "(a) Experiment\n(Bana 2018, 38,999 px)")
    ax2 = fig.add_axes([xs1[1], y1, w_p, h_p], projection="polar")
    _plot_stereo(ax2, th, ph, init_m, "RdBu_r", -0.6, 0.6, f"(b) Initial Strained ({d['a_init']:.2f}, {d['zs_init']:.2f} Å)\n[r={d['r_init']:.3f}, R_SI={d['rchi_init']:.3f}]")
    ax3 = fig.add_axes([xs1[2], y1, w_p, h_p], projection="polar")
    _plot_stereo(ax3, th, ph, opt_m, "RdBu_r", -0.6, 0.6, f"(c) BOSS Opt ({d['a_opt']:.3f}, {d['zs_opt']:.3f} Å)\n[r={d['r_opt']:.3f}, R_SI={d['rchi_opt']:.3f}]")
    ax4 = fig.add_axes([xs1[3], y1, w_p, h_p], projection="polar")
    pcm_d = _plot_stereo(ax4, th, ph, diff_m, "magma", 0.0, 0.6, "(d) |χ_BOSS − χ_Exp|\n(measured sector)")

    # Dedicated colorbars placed cleanly outside the discs (zero overlap)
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

    # Row 2 with generous vertical clearance below Row-1 180° labels
    y2, h2 = 0.085, 0.345
    s = d["boss_surrogate"]
    g0, g1 = np.asarray(s["grid_2d_axes"][0]), np.asarray(s["grid_2d_axes"][1])
    mu2 = np.asarray(s["mu_2d"]); Xo = np.asarray(s["X_obs"])
    G0, G1 = np.meshgrid(g0, g1, indexing="ij")
    ax5 = fig.add_axes([0.055, y2, 0.175, h2])
    cf = ax5.contourf(G0, G1, mu2, levels=20, cmap="viridis_r")
    cax_gp = fig.add_axes([0.236, y2, 0.010, h2])
    cb_gp = fig.colorbar(cf, cax=cax_gp)
    cb_gp.set_label("GP R_SI", fontsize=8.0, labelpad=3)
    cb_gp.ax.tick_params(labelsize=7.2)
    ax5.scatter(Xo[:, 0], Xo[:, 1], s=26, c="white", edgecolor="#0f172a", lw=0.6)
    ax5.scatter([d["a_init"]], [d["zs_init"]], s=70, c="#94a3b8", marker="s", edgecolor="#0f172a", label=f"Init ({d['a_init']:.2f}, {d['zs_init']:.2f})")
    ax5.scatter([d["a_opt"]], [d["zs_opt"]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"BOSS ({d['a_opt']:.3f}, {d['zs_opt']:.3f})")
    ax5.scatter([d["a_lit"]], [d["zs_lit"]], s=55, c="#38bdf8", marker="D", edgecolor="#0f172a", zorder=5, label=f"Lit ({d['a_lit']:.2f}, {d['zs_lit']:.3f})")
    nb_b = int(d.get("n_evals", len(Xo)))
    nt_b = int(d.get("n_total_evals", nb_b))
    np_b = max(0, nt_b - nb_b)
    ev_tag_b = f"{nb_b}+{np_b}" if np_b > 0 else f"{nb_b}"
    ax5.set_xlabel("Lattice a (Å)", fontsize=8.6); ax5.set_ylabel("Mo–S z_S (Å)", fontsize=8.6)
    ax5.set_title(f"(e) 2D GP R_SI(a, z_S) [{ev_tag_b} evals]", fontweight="bold", fontsize=8.9, pad=8)
    ax5.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.92); ax5.grid(alpha=0.22)

    # (f)-(g) VESTA-grade 3D Initial vs BOSS MoS2 trilayer with translucent MoS6 polyhedra (locked camera frame)
    from korringa import viz as kviz, viz_studio as kvs
    cl_i = _build_mos2(d["a_init"], d["zs_init"], radius_A=5.8)
    cl_o = _build_mos2(d["a_opt"], d["zs_opt"], radius_A=5.8)
    elev_b, azim_b = 26.0, 32.0
    p_all_b = np.vstack([np.asarray(cl_i.positions, dtype=np.float64), np.asarray(cl_o.positions, dtype=np.float64)])
    c_shared_b = 0.5 * (p_all_b.min(axis=0) + p_all_b.max(axis=0))
    _, hy_bi, _ = kviz.compute_camera_frame(cl_i, elev_deg=elev_b, azim_deg=azim_b, width=760, height=580, style="vesta", center=c_shared_b)
    _, hy_bo, _ = kviz.compute_camera_frame(cl_o, elev_deg=elev_b, azim_deg=azim_b, width=760, height=580, style="vesta", center=c_shared_b)
    hy_shared_b = max(hy_bi, hy_bo)
    for idx, (ax_x, cl_u, ttl) in enumerate([
        (0.288, cl_i, f"(f) Initial Strained\n(a={d['a_init']:.2f}, z_S={d['zs_init']:.2f} Å)"),
        (0.520, cl_o, f"(g) BOSS-Optimized\n(a={d['a_opt']:.3f}, z_S={d['zs_opt']:.3f} Å)"),
    ]):
        ax = fig.add_axes([ax_x, y2, 0.214, h2])
        kvs.render_vesta_panel(
            ax, cl_u, elev_deg=elev_b, azim_deg=azim_b, width=760, height=580,
            supersample=2, show_bonds=True, show_emitter=True,
            show_polyhedra=True, polyhedra_centers=["Mo"], polyhedra_alpha=0.26,
            center=c_shared_b, half_extent=hy_shared_b,
            title=ttl, title_fontsize=8.7, axis_labels=("a", "b", "c"),
        )

    # (h) Side-view overlay (dashed initial vs VESTA-shaded optimized + Mo-S bonds)
    ax8 = fig.add_axes([0.772, y2, 0.192, h2])
    pi, po = np.asarray(cl_i.positions), np.asarray(cl_o.positions)
    syms = [str(x) for x in cl_o.symbols]
    z_arr_o = np.asarray(cl_o.z_atomic, dtype=np.int32)
    bonds_o = kviz._compute_bonds(po, z_arr_o, symbols=syms)
    for a_i, b_i in bonds_o:
        ax8.plot([po[a_i, 0], po[b_i, 0]], [po[a_i, 2], po[b_i, 2]], "-", color="#94a3b8", lw=1.3, alpha=0.80, zorder=2)
    ax8.scatter(pi[:, 0], pi[:, 2], s=140, facecolors="none", edgecolors="#64748b", linestyles="--", lw=1.05, zorder=3, label="Initial strained")
    y_order = np.argsort(po[:, 1])
    for atom_i in y_order:
        sk = syms[int(atom_i)]
        r_b = 0.40 if sk == "Mo" else 0.28
        kvs.draw_vesta_ball_2d(
            ax8, po[atom_i, 0], po[atom_i, 2], r_b, sk,
            z_atomic=(42 if sk == "Mo" else 16),
            is_emitter=(int(atom_i) == int(cl_o.emitter_index)),
            zorder=4.0 + 0.01 * float(po[atom_i, 1]),
        )
    ax8.plot([], [], "o", color=tuple(kviz._site_color01("Mo", 42)), markeredgecolor="#334155", ms=7.2, label="BOSS Mo")
    ax8.plot([], [], "o", color=tuple(kviz._site_color01("S", 16)), markeredgecolor="#334155", ms=6.2, label="BOSS S")
    ax8.axhline(d["zs_lit"], color="#0284c7", ls=":", lw=1.3, zorder=1.5, label=f"Lit z_S=±{d['zs_lit']:.3f} Å")
    ax8.axhline(-d["zs_lit"], color="#0284c7", ls=":", lw=1.3, zorder=1.5)
    ax8.set_xlim(-6.2, 6.2); ax8.set_ylim(-3.1, 2.35)
    ax8.set_aspect("equal", adjustable="box")
    ax8.set_xlabel("x (Å)", fontsize=8.6); ax8.set_ylabel("z (Å)", fontsize=8.6)
    ax8.set_title(f"(h) Side Overlay (Δa={d['a_opt']-d['a_init']:+.2f}, Δz_S={d['zs_opt']-d['zs_init']:+.2f} Å)", fontweight="bold", fontsize=8.4, pad=8)
    ax8.legend(loc="lower center", ncol=2, fontsize=6.2, frameon=True, framealpha=0.94, markerscale=0.72, columnspacing=0.85); ax8.grid(alpha=0.22)

    fig.savefig(OUT_DIR / "fig_boss_stereo_mos2.pdf")
    for p in (OUT_DIR / "fig_boss_stereo_mos2.png", ART_DIR / "fig_boss_stereo_mos2.png"):
        if p == OUT_DIR / "fig_boss_stereo_mos2.png" or p.resolve() != (OUT_DIR / "fig_boss_stereo_mos2.png").resolve():
            fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved stereo BOSS figure: {OUT_DIR / 'fig_boss_stereo_mos2.png'}", flush=True)


def replot_from_json() -> None:
    raw = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    da = raw["demo_a_polar_cofe001"]
    db = raw["demo_b_stereo_mos2"]
    plot_demo_a_polar(da)

    # Reconstruct 2D maps cleanly (~0.5 s) using fixed phi=0 wrap
    z = np.load(DATA_MOS2_NPZ)
    r_d = np.asarray(z["r_disc"], dtype=np.float64)
    az_d = np.asarray(z["azimuth_deg"], dtype=np.float64) % 360.0
    chi_r = np.asarray(z["chi"], dtype=np.float64)
    th_d = np.degrees(2.0 * np.arctan(r_d * math.tan(0.5 * math.radians(79.3))))
    th_f, ph_f = np.arange(0.0, 71.0, 1.0), np.arange(0.0, 360.0, 1.0)
    th_src, ph_w = np.arange(0.0, 72.0, 4.0), np.arange(0.0, 120.0, 4.0)
    imfp_mo = float(tpp2m_imfp_A(130.0, material="Mo"))

    th_b, ph_b = np.arange(0.0, 72.0, 2.0), np.arange(0.0, 362.0, 2.0)
    acc = np.zeros((th_b.size - 1, ph_b.size - 1)); cnt = np.zeros_like(acc, dtype=np.int64)
    it = np.clip(np.searchsorted(th_b, th_d) - 1, 0, acc.shape[0] - 1)
    ip = np.clip(np.searchsorted(ph_b, az_d) - 1, 0, acc.shape[1] - 1)
    np.add.at(acc, (it, ip), chi_r); np.add.at(cnt, (it, ip), 1)
    exp_2 = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    th_2c, ph_2c = 0.5 * (th_b[:-1] + th_b[1:]), 0.5 * (ph_b[:-1] + ph_b[1:])
    rgi_e = RegularGridInterpolator(
        (th_2c, np.concatenate([[ph_2c[-1] - 360.0], ph_2c, [ph_2c[0] + 360.0]])),
        np.hstack([exp_2[:, -1:], exp_2, exp_2[:, :1]]),
        method="nearest", bounds_error=False, fill_value=np.nan,
    )
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    exp_1 = rgi_e(np.stack([TG, PG], axis=-1))

    chi_lit, _ = _sim_mos2_chi(3.170, 1.585, th_src, ph_w, th_f, imfp_mo)
    rgi_l = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([chi_lit, chi_lit[:, :1]]), bounds_error=False, fill_value=None)
    best_al = (-2.0, 0, False)
    for mir in (False, True):
        az_u = (-az_d) % 360.0 if mir else az_d
        for sh in range(0, 120, 2):
            rp = _pearson(rgi_l(np.column_stack([th_d, (az_u - sh) % 360.0])), chi_r)
            if rp > best_al[0]:
                best_al = (rp, sh, mir)
    _, sh_opt, mir_opt = best_al
    ph_eval = ((-ph_f if mir_opt else ph_f) - sh_opt) % 360.0

    def _al(cm: np.ndarray) -> np.ndarray:
        rgi_s = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([cm, cm[:, :1]]), bounds_error=False, fill_value=None)
        return rgi_s(np.stack(np.meshgrid(th_f, ph_eval, indexing="ij"), axis=-1))

    chi_i, _ = _sim_mos2_chi(db["a_init"], db["zs_init"], th_src, ph_w, th_f, imfp_mo)
    chi_o, _ = _sim_mos2_chi(db["a_opt"], db["zs_opt"], th_src, ph_w, th_f, imfp_mo)
    db_full = dict(db, th_grid=th_f, ph_grid=ph_f, exp_map=exp_1, init_map=_al(chi_i), opt_map=_al(chi_o))
    plot_demo_b_stereo(db_full)


def main() -> None:
    import sys
    if "--replot" in sys.argv:
        replot_from_json()
        return
    print("=== Phase 2B: Polar θ-Scan & 2D Stereographic BOSS Benchmarks ===", flush=True)
    da = run_demo_a_polar_cofe()
    db = run_demo_b_stereo_mos2()
    plot_demo_a_polar(da)
    plot_demo_b_stereo(db)
    # Strip large 2D arrays from JSON summary
    db_slim = {k: v for k, v in db.items() if k not in ("th_grid", "ph_grid", "exp_map", "init_map", "opt_map")}
    OUT_JSON.write_text(json.dumps({"demo_a_polar_cofe001": da, "demo_b_stereo_mos2": db_slim}, indent=2), encoding="utf-8")
    print(f"Saved JSON: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
