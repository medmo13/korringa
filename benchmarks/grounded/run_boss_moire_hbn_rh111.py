#!/usr/bin/env python3
"""Corrugated 3.2 nm Moire h-BN/Rh(111) Nanomesh: 4-Observable Joint MF-BOSS + N=1,000 Verification.

Faithfully matches the physical moire nanomesh model from
``SOLUTION_Series_Expansion/08_wideband_damped_fmm`` (de Lima et al. 2020, 2D Mater. 7, 035006)
and raw PEARL experimental datasets from session ``1e5159af``:
  - Pore XPD: N1s_P1_oct16.etpi    (E_kin = 161.9 eV, 3,611 pts, theta 0-84 deg)
  - Wire XPD: N1s_P2_oct16.etpi    (E_kin = 162.6 eV, 3,611 pts, theta 0-84 deg)
  - Pore 1D PhD: N1s_P1_PhD_al0.etpi (36-425 eV normal emission)
  - Wire 1D PhD: N1s_P2_PhD_al0.etpi (100-425 eV normal emission)

ONE continuous corrugated 3.2 nm (13x13)/(12x12) moire nanomesh is parameterized by
(z_pore, z_wire) with elastic relaxation (relax_xy=True, matched_abn=True,
pore_c_cut=1.25, rh_rumple=0.05 A).

Two-stage multi-fidelity workflow using Korringa CUDA FGMRES-P3 (FP32) and exact
de Lima et al. (2020) SI Eq. (1) R_SI + LOESS normalization:
  - Stage 1: Joint BOSS search (XPD N=600, l_max=8; 1D PhD N=160, l_max=10) minimizing
             J(z_pore, z_wire) = 0.30*R_SI(Pore XPD) + 0.30*R_SI(Wire XPD)
                               + 0.20*R_SI(Pore PhD) + 0.20*R_SI(Wire PhD).
  - Stage 2: Full N = 1,000-atom (3.9 nm diameter > 1 full 3.2 nm moire period,
             l_max = 9) XPD + high-res (50/42-pt) 1D PhD verification comparing
             Flat Initial vs. Corrugated BOSS.

Use ``--replot`` to regenerate ``fig_boss_moire_hbn_rh111.png`` from the saved JSON.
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
from matplotlib.transforms import ScaledTranslation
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
import run_vdw_2d_experiments as rve
from delima2020_published_ref import loess_normalize, si_rfactor

OUT_DIR = _SCRIPT_DIR / "final_v050"
OUT_JSON = OUT_DIR / "boss_moire_hbn_rh111.json"
ART_DIR = Path(_ART)

PEARL_PORE_ETPI = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/pearl_raw_data/extracted/data/N1s_P1_oct16.etpi")
PEARL_WIRE_ETPI = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/pearl_raw_data/extracted/data/N1s_P2_oct16.etpi")
PEARL_PORE_PHD = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/pearl_raw_data/extracted/data/N1s_P1_PhD_al0.etpi")
PEARL_WIRE_PHD = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/pearl_raw_data/extracted/data/N1s_P2_PhD_al0.etpi")

# Exact raw-PEARL physics parameters learned from 08_wideband_damped_fmm + session 1e5159af
EK_PORE = 161.9
EK_WIRE = 162.6
V0_PORE = 14.046
V0_WIRE = 18.68
IMFP_A = 4.88
D_NB_PORE = 0.14
D_NB_WIRE = -0.05
RH_RUMPLE = 0.05
PORE_C_CUT = 1.25
TWIN_FRAC = 0.50
SIGMA_DEG = 3.0
TD_PORE = {"N": 500.0, "B": 500.0, "Rh": 480.0}
TD_WIRE = {"N": 248.0, "B": 248.0, "Rh": 480.0}

# Initial flat-sheet trial vs. literature reference
Z_PORE_INIT, Z_WIRE_INIT = 2.55, 2.65
Z_PORE_LIT, Z_WIRE_LIT = 2.20, 3.02


def _wrap_interp(th_c: np.ndarray, ph_c: np.ndarray, grid: np.ndarray, method: str = "linear", fill_value: Any = 0.0) -> RegularGridInterpolator:
    ph_pad = np.concatenate([[ph_c[-1] - 360.0], ph_c, [ph_c[0] + 360.0]])
    g_pad = np.hstack([grid[:, -1:], grid, grid[:, :1]])
    return RegularGridInterpolator((th_c, ph_pad), g_pad, method=method, bounds_error=False, fill_value=fill_value)


def _load_pearl_etpi(path: Path) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
                ph_u, np.concatenate([ps - 360.0, ps, ps + 360.0]), np.concatenate([vs, vs, vs])
            )
    th_f = np.arange(0.0, float(uth[-1]) + 0.5, 1.0)
    rgi = _wrap_interp(uth, ph_u, ring_grid, method="linear", fill_value=0.0)
    TG, PG = np.meshgrid(th_f, ph_u, indexing="ij")
    exp_1deg = gaussian_filter(rgi(np.stack([TG, PG], axis=-1)), sigma=(0.8, 0.8), mode=("reflect", "wrap"))
    return ek, th_raw, ph_raw, chi_raw, exp_1deg, th_f


def _r_si_weighted(chi_s: np.ndarray, chi_e: np.ndarray, th_deg: np.ndarray) -> tuple[float, float, float]:
    m = (th_deg > 1e-3) & np.isfinite(chi_s) & np.isfinite(chi_e)
    if int(np.sum(m)) < 10:
        return 1.5, 0.0, 0.0
    w = np.sin(np.radians(th_deg[m]))
    sm, em = chi_s[m], chi_e[m]
    den_s = float(np.sum(w * sm * sm))
    den_e = float(np.sum(w * em * em))
    if den_s < 1e-30 or den_e < 1e-30:
        return 1.5, 0.0, 0.0
    rsi, alpha = si_rfactor(sm, em, weights=w)
    ws = float(np.sum(w))
    ms, me = float(np.sum(w * sm) / ws), float(np.sum(w * em) / ws)
    ds, de = sm - ms, em - me
    denom = math.sqrt(float(np.sum(w * ds * ds)) * float(np.sum(w * de * de)))
    rw = float(np.sum(w * ds * de) / denom) if denom > 1e-30 else 0.0
    return float(rsi), float(alpha), rw


def _load_pearl_phd1d(path: Path, ek_min: float, ek_max: float) -> tuple[np.ndarray, np.ndarray]:
    arr = np.loadtxt(path, dtype=np.float64)
    m = (arr[:, 0] >= ek_min) & (arr[:, 0] <= ek_max)
    ek = arr[m, 0]
    chi, _ = loess_normalize(ek, arr[m, 3], frac=0.35)
    return ek, chi


def _build_moire_cluster(site: str, z_pore: float, z_wire: float, *, n_atoms: int, l_max: int) -> kg.Cluster:
    """Build ONE continuous corrugated 3.2 nm h-BN/Rh(111) moire cluster centered on Pore or Wire."""
    if site == "pore":
        ase_cl = rve.build_hbn_rh111_cluster(
            n_atoms=n_atoms, site="pore", d_n_rh=float(z_pore),
            corrugated=True, z_wire_override=float(z_wire),
            d_nb_pore_override=D_NB_PORE, d_nb_wire_override=D_NB_WIRE,
            pore_c_cut=PORE_C_CUT, rh_rumple=RH_RUMPLE,
            matched_abn=True, relax_xy=True,
        )
        v0, td_ov = V0_PORE, TD_PORE
    elif site == "wire_hcp":
        ase_cl = rve.build_hbn_rh111_cluster(
            n_atoms=n_atoms, site="wire_hcp", d_n_rh=float(z_wire),
            corrugated=True, z_pore_override=float(z_pore),
            d_nb_pore_override=D_NB_PORE, d_nb_wire_override=D_NB_WIRE,
            pore_c_cut=PORE_C_CUT, rh_rumple=RH_RUMPLE,
            matched_abn=True, relax_xy=True,
        )
        v0, td_ov = V0_WIRE, TD_WIRE
    else:
        raise ValueError(f"Unknown site: {site}")

    pos = np.asarray(ase_cl.get_positions(), dtype=np.float64)
    syms = list(ase_cl.get_chemical_symbols())
    pos -= pos[0]
    z_n_max = max(float(p[2]) for p, s in zip(pos, syms) if s == "N")
    cl = kg.Cluster(
        pos, syms, emitter_index=0, l_max=l_max,
        z_surf=z_n_max + 0.90, V0_eV=v0, temperature_K=300.0, core_level="1s",
    )
    for sp in cl.species:
        if sp.symbol in td_ov:
            sp.debye_temp_K = float(td_ov[sp.symbol])
    return cl


def _sim_moire_chi(site: str, z_pore: float, z_wire: float, *, n_atoms: int, l_max: int) -> tuple[np.ndarray, np.ndarray, float, int]:
    ek = EK_PORE if site == "pore" else EK_WIRE
    cl = _build_moire_cluster(site, z_pore, z_wire, n_atoms=n_atoms, l_max=l_max)
    th_src = np.arange(2.0, 86.0, 4.0)
    ph_w = np.arange(0.0, 120.0, 4.0)
    th_f = np.arange(0.0, 85.0, 1.0)
    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", imfp_override_A=IMFP_A,
        l_max=l_max, thermal_model="brouder", include_zpm=True, device="cuda",
    )
    solv = kg.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp32",
        tol=1e-3, thermal_tmatrix=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="goniometer_linear", light_theta_deg=-60.0, light_phi_deg=0.0,
        fixed_crystal=False, apply_snell_jacobian=False, device="cuda",
    )
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    t0 = time.perf_counter()
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run([ek], tg.ravel(), pg.ravel())
    dt = time.perf_counter() - t0
    w_ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
    full_ig = np.tile(w_ig, (1, 3))
    ig_tw = (1.0 - TWIN_FRAC) * full_ig + TWIN_FRAC * np.roll(full_ig, int(round(60.0 / 4.0)), axis=1)
    rgi = _wrap_interp(th_src, np.arange(0.0, 360.0, 4.0), ig_tw, method="linear", fill_value=None)
    TG, PG = np.meshgrid(th_f, np.arange(360.0), indexing="ij")
    ig_1 = gaussian_filter(rgi(np.stack([TG, PG], axis=-1)), sigma=(SIGMA_DEG, SIGMA_DEG), mode=("reflect", "wrap"))
    mr = np.mean(ig_1, axis=1, keepdims=True)
    chi = (ig_1 - mr) / np.maximum(mr, 1e-30)
    idx_m = np.round(180.0 - np.arange(360)).astype(int) % 360
    return th_f, 0.5 * (chi + chi[:, idx_m]), dt, int(cl.n_atoms)


def _sim_moire_phd1d(
    site: str,
    z_pore: float,
    z_wire: float,
    eks: np.ndarray,
    *,
    n_atoms: int = 160,
    l_max: int = 10,
) -> tuple[np.ndarray, np.ndarray, float]:
    cl = _build_moire_cluster(site, z_pore, z_wire, n_atoms=n_atoms, l_max=l_max)
    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", imfp_override_A=IMFP_A,
        l_max=l_max, thermal_model="brouder", include_zpm=True, device="cuda",
    )
    solv = kg.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp32",
        tol=1e-3, thermal_tmatrix=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="goniometer_linear", light_theta_deg=-60.0, light_phi_deg=0.0,
        fixed_crystal=False, apply_snell_jacobian=False, device="cuda",
    )
    t0 = time.perf_counter()
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run(
        eks.tolist(), [0.0], [90.0]
    )
    dt = time.perf_counter() - t0
    inten = np.asarray(res.intensity, dtype=np.float64).ravel()
    chi_s, _ = loess_normalize(eks, inten, frac=0.35)
    return eks, chi_s, dt


def _score_phd1d(
    eks: np.ndarray,
    chi_s: np.ndarray,
    ek_e: np.ndarray,
    chi_e: np.ndarray,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    ek_lo, ek_hi = float(eks.min()), float(eks.max())
    for dE in np.linspace(-4.0, 14.0, 37):
        ov = (ek_e + dE >= ek_lo) & (ek_e + dE <= ek_hi)
        if int(ov.sum()) < 12:
            continue
        cs_i = np.interp(ek_e[ov] + dE, eks, chi_s)
        rsi, alpha = si_rfactor(cs_i, chi_e[ov])
        r = float(np.corrcoef(cs_i, chi_e[ov])[0, 1]) if np.std(cs_i) > 1e-12 else 0.0
        if best is None or rsi < best["rsi"]:
            best = {
                "rsi": float(rsi),
                "r": float(r),
                "alpha": float(alpha),
                "dE_ev": float(dE),
            }
    assert best is not None
    chi_aligned = np.interp(ek_e + best["dE_ev"], eks, chi_s, left=np.nan, right=np.nan) * best["alpha"]
    best["chi_aligned"] = chi_aligned
    return best


def _score_on_raw(th_f: np.ndarray, chi_map: np.ndarray, th_e: np.ndarray, ph_e: np.ndarray, chi_e: np.ndarray, th_range: tuple[float, float]) -> tuple[float, float]:
    m = (th_e >= th_range[0]) & (th_e <= th_range[1])
    rgi = _wrap_interp(th_f, np.arange(360.0), chi_map, method="linear", fill_value=0.0)
    ys = rgi(np.column_stack([th_e[m], ph_e[m] % 360.0]))
    rsi, _, rw = _r_si_weighted(ys, chi_e[m], th_e[m])
    return rsi, rw


def run_moire_pipeline() -> dict[str, Any]:
    print("=== Corrugated 3.2 nm Moire h-BN/Rh(111): 4-Observable Joint MF-BOSS + N=1,000 Verification ===", flush=True)
    _, p_th, p_ph, p_chi, _, _ = _load_pearl_etpi(PEARL_PORE_ETPI)
    _, w_th, w_ph, w_chi, _, _ = _load_pearl_etpi(PEARL_WIRE_ETPI)
    p_phd_ek, p_phd_chi = _load_pearl_phd1d(PEARL_PORE_PHD, 36.0, 425.0)
    w_phd_ek, w_phd_chi = _load_pearl_phd1d(PEARL_WIRE_PHD, 100.0, 425.0)

    n_search, l_search = 600, 8
    n_verify, l_verify = 1000, 9
    n_phd, l_phd = 160, 10
    eks_p_search = np.linspace(36.0, 428.0, 36)
    eks_w_search = np.linspace(100.0, 428.0, 28)
    eks_p_hr = np.linspace(36.0, 428.0, 50)
    eks_w_hr = np.linspace(100.0, 428.0, 42)

    # Stage 1: Joint 4-observable MF-BOSS optimization of ONE corrugated 3.2 nm moire (z_pore, z_wire)
    print(
        f"[Stage 1] Joint 4-obs BOSS (XPD N={n_search}, l={l_search}; PhD N={n_phd}, l={l_phd}) "
        f"starting from flat ({Z_PORE_INIT:.2f}, {Z_WIRE_INIT:.2f}) A...",
        flush=True,
    )
    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        zp, zw = float(x[0]), float(x[1])
        tf_p, cm_p, dt_p, _ = _sim_moire_chi("pore", zp, zw, n_atoms=n_search, l_max=l_search)
        tf_w, cm_w, dt_w, _ = _sim_moire_chi("wire_hcp", zp, zw, n_atoms=n_search, l_max=l_search)
        _, phd_sp, dt_pp = _sim_moire_phd1d("pore", zp, zw, eks_p_search, n_atoms=n_phd, l_max=l_phd)
        _, phd_sw, dt_pw = _sim_moire_phd1d("wire_hcp", zp, zw, eks_w_search, n_atoms=n_phd, l_max=l_phd)

        rsi_xp, rw_xp = _score_on_raw(tf_p, cm_p, p_th, p_ph, p_chi, (10.0, 76.0))
        rsi_xw, rw_xw = _score_on_raw(tf_w, cm_w, w_th, w_ph, w_chi, (2.0, 84.0))
        phd_p = _score_phd1d(eks_p_search, phd_sp, p_phd_ek, p_phd_chi)
        phd_w = _score_phd1d(eks_w_search, phd_sw, w_phd_ek, w_phd_chi)

        j_val = 0.30 * rsi_xp + 0.30 * rsi_xw + 0.20 * phd_p["rsi"] + 0.20 * phd_w["rsi"]
        dt_tot = dt_p + dt_w + dt_pp + dt_pw
        trace.append({
            "z_pore": round(zp, 4), "z_wire": round(zw, 4),
            "rsi_xp": round(rsi_xp, 4), "rw_xp": round(rw_xp, 4),
            "rsi_xw": round(rsi_xw, 4), "rw_xw": round(rw_xw, 4),
            "rsi_pp": round(phd_p["rsi"], 4), "r_pp": round(phd_p["r"], 4),
            "rsi_pw": round(phd_w["rsi"], 4), "r_pw": round(phd_w["r"], 4),
            "j": round(j_val, 4), "dt_s": round(dt_tot, 2),
        })
        print(
            f"  eval {len(trace):2d}: z_P={zp:.3f}, z_W={zw:.3f} (Δz={zw-zp:.3f}) -> "
            f"XP:{rsi_xp:.3f}/{rw_xp:+.3f} XW:{rsi_xw:.3f}/{rw_xw:+.3f} | "
            f"PhDP:{phd_p['rsi']:.3f}/{phd_p['r']:+.3f} PhDW:{phd_w['rsi']:.3f}/{phd_w['r']:+.3f} | "
            f"J={j_val:.3f} ({dt_tot:.1f}s)",
            flush=True,
        )
        return j_val

    tree = FitParameterTree([
        FitParameter("z_pore_A", value=Z_PORE_INIT, bounds=(2.00, 2.55), is_spatial=True),
        FitParameter("z_wire_A", value=Z_WIRE_INIT, bounds=(2.65, 3.30), is_spatial=True),
    ])
    cfg = FitConfig(
        loss_mode="r_chi", use_boss=True, use_lbfgs=False,
        boss_initpts=6, boss_iterpts=12, boss_yrange=(0.0, 1.0),
        enforce_wavelength_step_cap=False, seed=42,
    )
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    boss_wall_s = time.perf_counter() - t0
    zp_opt, zw_opt = float(res.best_params["z_pore_A"]), float(res.best_params["z_wire_A"])
    print(f"[Stage 1 DONE] z_pore={zp_opt:.3f} A, z_wire={zw_opt:.3f} A, corrug Δz={zw_opt-zp_opt:.3f} A | {len(trace)} evals in {boss_wall_s:.1f}s", flush=True)

    # Stage 2: Full N=1,000 (3.9 nm > 1 full 3.2 nm moire period, l_max=9) XPD + high-res 1D PhD verification
    print(f"[Stage 2] Verifying Flat Initial vs. Corrugated BOSS at N={n_verify} (l_max={l_verify}) + HR 1D PhD...", flush=True)
    tf_pi, cm_pi, dt_pi, n_pi = _sim_moire_chi("pore", Z_PORE_INIT, Z_WIRE_INIT, n_atoms=n_verify, l_max=l_verify)
    tf_wi, cm_wi, dt_wi, n_wi = _sim_moire_chi("wire_hcp", Z_PORE_INIT, Z_WIRE_INIT, n_atoms=n_verify, l_max=l_verify)
    tf_po, cm_po, dt_po, n_po = _sim_moire_chi("pore", zp_opt, zw_opt, n_atoms=n_verify, l_max=l_verify)
    tf_wo, cm_wo, dt_wo, n_wo = _sim_moire_chi("wire_hcp", zp_opt, zw_opt, n_atoms=n_verify, l_max=l_verify)

    _, pp_si, dt_ppi = _sim_moire_phd1d("pore", Z_PORE_INIT, Z_WIRE_INIT, eks_p_hr, n_atoms=n_phd, l_max=l_phd)
    _, pw_si, dt_pwi = _sim_moire_phd1d("wire_hcp", Z_PORE_INIT, Z_WIRE_INIT, eks_w_hr, n_atoms=n_phd, l_max=l_phd)
    _, pp_so, dt_ppo = _sim_moire_phd1d("pore", zp_opt, zw_opt, eks_p_hr, n_atoms=n_phd, l_max=l_phd)
    _, pw_so, dt_pwo = _sim_moire_phd1d("wire_hcp", zp_opt, zw_opt, eks_w_hr, n_atoms=n_phd, l_max=l_phd)

    p_init = _score_on_raw(tf_pi, cm_pi, p_th, p_ph, p_chi, (10.0, 76.0))
    p_init_full = _score_on_raw(tf_pi, cm_pi, p_th, p_ph, p_chi, (2.0, 84.0))
    p_opt = _score_on_raw(tf_po, cm_po, p_th, p_ph, p_chi, (10.0, 76.0))
    p_opt_full = _score_on_raw(tf_po, cm_po, p_th, p_ph, p_chi, (2.0, 84.0))
    w_init = _score_on_raw(tf_wi, cm_wi, w_th, w_ph, w_chi, (2.0, 84.0))
    w_opt = _score_on_raw(tf_wo, cm_wo, w_th, w_ph, w_chi, (2.0, 84.0))

    phd_pi = _score_phd1d(eks_p_hr, pp_si, p_phd_ek, p_phd_chi)
    phd_po = _score_phd1d(eks_p_hr, pp_so, p_phd_ek, p_phd_chi)
    phd_wi = _score_phd1d(eks_w_hr, pw_si, w_phd_ek, w_phd_chi)
    phd_wo = _score_phd1d(eks_w_hr, pw_so, w_phd_ek, w_phd_chi)

    print(f"  [N={n_po}] PORE XPD (10-76): R_SI {p_init[0]:.3f}->{p_opt[0]:.3f} | r_w {p_init[1]:+.3f}->{p_opt[1]:+.3f} | full r_w {p_init_full[1]:+.3f}->{p_opt_full[1]:+.3f} ({dt_po:.1f}s)", flush=True)
    print(f"  [N={n_wo}] WIRE XPD ( 2-84): R_SI {w_init[0]:.3f}->{w_opt[0]:.3f} | r_w {w_init[1]:+.3f}->{w_opt[1]:+.3f} ({dt_wo:.1f}s)", flush=True)
    print(f"  [HR 50pt] PORE PhD (36-425): R_SI {phd_pi['rsi']:.3f}->{phd_po['rsi']:.3f} | r {phd_pi['r']:+.3f}->{phd_po['r']:+.3f} (dE={phd_po['dE_ev']:+.1f} eV, {dt_ppo:.1f}s)", flush=True)
    print(f"  [HR 42pt] WIRE PhD (100-425): R_SI {phd_wi['rsi']:.3f}->{phd_wo['rsi']:.3f} | r {phd_wi['r']:+.3f}->{phd_wo['r']:+.3f} (dE={phd_wo['dE_ev']:+.1f} eV, {dt_pwo:.1f}s)", flush=True)

    def _safe_list(arr: np.ndarray) -> list[float | None]:
        return [None if not np.isfinite(v) else round(float(v), 5) for v in arr]

    summary = {
        "system": "Corrugated 3.2 nm Moire h-BN/Rh(111) (raw PEARL P1+P2 XPD + Pore+Wire 1D PhD)",
        "rfactor_def": "de Lima et al. (2020) SI Eq. (1) si_rfactor + LOESS(frac=0.35)",
        "weights": {"xpd_pore": 0.30, "xpd_wire": 0.30, "phd_pore": 0.20, "phd_wire": 0.20},
        "n_search": n_search, "l_search": l_search,
        "n_phd": n_phd, "l_phd": l_phd,
        "n_verify_pore": n_po, "n_verify_wire": n_wo, "l_verify": l_verify,
        "z_pore_init": Z_PORE_INIT, "z_wire_init": Z_WIRE_INIT,
        "z_pore_opt": round(zp_opt, 4), "z_wire_opt": round(zw_opt, 4),
        "corrug_init_A": round(Z_WIRE_INIT - Z_PORE_INIT, 4),
        "corrug_opt_A": round(zw_opt - zp_opt, 4),
        "z_pore_lit": Z_PORE_LIT, "z_wire_lit": Z_WIRE_LIT,
        "pore_win_init": {"rsi": round(p_init[0], 4), "rw": round(p_init[1], 4)},
        "pore_win_opt": {"rsi": round(p_opt[0], 4), "rw": round(p_opt[1], 4)},
        "pore_full_init": {"rsi": round(p_init_full[0], 4), "rw": round(p_init_full[1], 4)},
        "pore_full_opt": {"rsi": round(p_opt_full[0], 4), "rw": round(p_opt_full[1], 4)},
        "wire_full_init": {"rsi": round(w_init[0], 4), "rw": round(w_init[1], 4)},
        "wire_full_opt": {"rsi": round(w_opt[0], 4), "rw": round(w_opt[1], 4)},
        "phd_pore_init": {"rsi": round(phd_pi["rsi"], 4), "r": round(phd_pi["r"], 4), "dE_ev": round(phd_pi["dE_ev"], 2), "alpha": round(phd_pi["alpha"], 4)},
        "phd_pore_opt": {"rsi": round(phd_po["rsi"], 4), "r": round(phd_po["r"], 4), "dE_ev": round(phd_po["dE_ev"], 2), "alpha": round(phd_po["alpha"], 4)},
        "phd_wire_init": {"rsi": round(phd_wi["rsi"], 4), "r": round(phd_wi["r"], 4), "dE_ev": round(phd_wi["dE_ev"], 2), "alpha": round(phd_wi["alpha"], 4)},
        "phd_wire_opt": {"rsi": round(phd_wo["rsi"], 4), "r": round(phd_wo["r"], 4), "dE_ev": round(phd_wo["dE_ev"], 2), "alpha": round(phd_wo["alpha"], 4)},
        "phd_curves": {
            "pore": {
                "ek": [round(float(v), 3) for v in p_phd_ek],
                "chi_exp": _safe_list(p_phd_chi),
                "chi_init": _safe_list(phd_pi["chi_aligned"]),
                "chi_opt": _safe_list(phd_po["chi_aligned"]),
            },
            "wire": {
                "ek": [round(float(v), 3) for v in w_phd_ek],
                "chi_exp": _safe_list(w_phd_chi),
                "chi_init": _safe_list(phd_wi["chi_aligned"]),
                "chi_opt": _safe_list(phd_wo["chi_aligned"]),
            },
        },
        "n_boss_evals": len(trace), "boss_wall_s": round(boss_wall_s, 1),
        "verify_wall_s": {
            "pore_xpd_init": round(dt_pi, 2), "wire_xpd_init": round(dt_wi, 2),
            "pore_xpd_opt": round(dt_po, 2), "wire_xpd_opt": round(dt_wo, 2),
            "pore_phd_init": round(dt_ppi, 2), "wire_phd_init": round(dt_pwi, 2),
            "pore_phd_opt": round(dt_ppo, 2), "wire_phd_opt": round(dt_pwo, 2),
        },
        "trace": trace,
        "boss_surrogate": res.boss_surrogate,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON: {OUT_JSON}", flush=True)
    plot_moire_figure(summary, maps={"pi": cm_pi, "po": cm_po, "wi": cm_wi, "wo": cm_wo, "th_f": tf_po})
    return summary


def _plot_stereo(ax: Any, th_1d: np.ndarray, ph_1d: np.ndarray, grid: np.ndarray, cmap: str, vmin: float, vmax: float, title: str) -> Any:
    r_1d = np.tan(np.radians(th_1d / 2.0))
    ph_ext = np.radians(np.append(ph_1d, 360.0))
    g_ext = np.hstack([grid, grid[:, :1]])
    PM, RM = np.meshgrid(ph_ext, r_1d)
    ax.set_facecolor("#e5e7eb")
    pcm = ax.pcolormesh(PM, RM, g_ext, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0.0, math.tan(math.radians(84.0 / 2.0)))
    ax.set_rticks([math.tan(math.radians(15.0)), math.tan(math.radians(30.0)), math.tan(math.radians(40.0))])
    ax.set_yticklabels(["30°", "60°", "80°"], fontsize=6.0, color="#334155")
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=6.9)
    ax.grid(color="#64748b", alpha=0.35, ls="--", lw=0.55)
    ax.set_title(title, fontsize=8.3, fontweight="bold", pad=8)
    return pcm


def _trim_for_moire_vesta(cl: kg.Cluster, max_r_xy: float = 17.5) -> dict[str, Any]:
    """Keep full 3.2 nm corrugated h-BN sheet + top 2 Rh(111) layers for crisp VESTA clarity."""
    pos = np.asarray(cl.positions, dtype=np.float64)
    syms = list(cl.symbols)
    z_at = np.asarray(cl.z_atomic, dtype=np.int32)
    z_rh_uniq = sorted({round(float(p[2]), 2) for p, s in zip(pos, syms) if s == "Rh"}, reverse=True)
    z_rh_cut = z_rh_uniq[1] - 0.35 if len(z_rh_uniq) >= 2 else -5.0
    keep = [
        i for i in range(len(syms))
        if math.hypot(float(pos[i, 0]), float(pos[i, 1])) <= max_r_xy
        and (syms[i] in ("N", "B") or float(pos[i, 2]) >= z_rh_cut)
    ]
    em_new = keep.index(0) if 0 in keep else 0
    return {
        "positions": pos[keep],
        "symbols": [syms[i] for i in keep],
        "z_atomic": z_at[keep],
        "emitter_index": em_new,
    }


def _height_colors_for_moire(
    v_cl: dict[str, Any],
    z_rh_ref: float,
    vmin: float = 2.15,
    vmax: float = 3.05,
    z_orig: np.ndarray | None = None,
) -> np.ndarray:
    """Color h-BN atoms by height z - z_Rh (coolwarm: blue=Pore, red=Wire); Rh muted slate."""
    pos = np.asarray(v_cl["positions"], dtype=np.float64)
    syms = list(v_cl["symbols"])
    z_vals = np.asarray(z_orig, dtype=np.float64) if z_orig is not None else pos[:, 2]
    cmap = matplotlib.colormaps["coolwarm"]
    cols = np.empty((len(syms), 3), dtype=np.float64)
    rh_rgb = np.array([0.62, 0.67, 0.71], dtype=np.float64)
    for i, sym in enumerate(syms):
        if sym in ("N", "B"):
            t = float(np.clip((z_vals[i] - z_rh_ref - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0))
            cols[i] = cmap(t)[:3]
        else:
            cols[i] = rh_rgb
    return cols


def _make_edge_cutaway(
    cl: kg.Cluster,
    z_rh_ref: float,
    y_half: float = 3.6,
    max_x: float = 17.2,
    z_exag: float = 2.5,
) -> tuple[dict[str, Any], np.ndarray]:
    """Extract a central 3.2 nm strip and vertically exaggerate ONLY h-BN corrugation."""
    pos = np.asarray(cl.positions, dtype=np.float64)
    syms = list(cl.symbols)
    z_at = np.asarray(cl.z_atomic, dtype=np.int32)
    z_rh_uniq = sorted({round(float(p[2]), 2) for p, s in zip(pos, syms) if s == "Rh"}, reverse=True)
    z_rh_cut = z_rh_uniq[1] - 0.35 if len(z_rh_uniq) >= 2 else -5.0
    keep = [
        i for i in range(len(syms))
        if abs(float(pos[i, 1])) <= y_half
        and abs(float(pos[i, 0])) <= max_x
        and (syms[i] in ("N", "B") or float(pos[i, 2]) >= z_rh_cut)
    ]
    p_sub = pos[keep].copy()
    s_sub = [syms[i] for i in keep]
    z_orig = p_sub[:, 2].copy()
    for i, sym in enumerate(s_sub):
        if sym in ("N", "B"):
            p_sub[i, 2] = z_rh_ref + 1.8 + z_exag * (z_orig[i] - z_rh_ref - 2.2)
    em_new = keep.index(0) if 0 in keep else 0
    return (
        {
            "positions": p_sub,
            "symbols": s_sub,
            "z_atomic": z_at[keep],
            "emitter_index": em_new,
        },
        z_orig,
    )


def plot_moire_figure(d: dict[str, Any], maps: dict[str, np.ndarray] | None = None) -> None:
    _, _, _, _, p_exp_1, th_f = _load_pearl_etpi(PEARL_PORE_ETPI)
    _, _, _, _, w_exp_1, _ = _load_pearl_etpi(PEARL_WIRE_ETPI)
    ph_f = np.arange(360.0, dtype=np.float64)

    if maps is None:
        nv, lv = int(d["n_verify_pore"]), int(d["l_verify"])
        print(f"Recomputing N={nv} (l_max={lv}) maps for --replot...", flush=True)
        _, cm_pi, _, _ = _sim_moire_chi("pore", d["z_pore_init"], d["z_wire_init"], n_atoms=nv, l_max=lv)
        _, cm_po, _, _ = _sim_moire_chi("pore", d["z_pore_opt"], d["z_wire_opt"], n_atoms=nv, l_max=lv)
        _, cm_wi, _, _ = _sim_moire_chi("wire_hcp", d["z_pore_init"], d["z_wire_init"], n_atoms=nv, l_max=lv)
        _, cm_wo, _, _ = _sim_moire_chi("wire_hcp", d["z_pore_opt"], d["z_wire_opt"], n_atoms=nv, l_max=lv)
    else:
        cm_pi, cm_po, cm_wi, cm_wo = maps["pi"], maps["po"], maps["wi"], maps["wo"]

    fig = plt.figure(figsize=(16.4, 15.8), dpi=200)
    fig.suptitle(
        f"Corrugated 3.2 nm Moiré h-BN/Rh(111) Nanomesh: 4-Observable Joint MF-BOSS + N={d['n_verify_pore']:,}-Atom Verification",
        fontsize=12.8, fontweight="bold", y=0.982,
    )

    w_p, h_p = 0.174, 0.175
    xs1 = [0.078, 0.296, 0.514, 0.732]
    y_r1, y_r2, y_r3, y_r4 = 0.735, 0.500, 0.258, 0.028
    h_r3, h_r4 = 0.175, 0.175

    # Row 1: Pore XPD (N=1,000)
    ax = fig.add_axes([xs1[0], y_r1, w_p, h_p], projection="polar")
    pcm = _plot_stereo(ax, th_f, ph_f, p_exp_1, "RdBu_r", -0.55, 0.55, "(a) Raw PEARL P1 (Pore)\n(3,611 pts, 161.9 eV)")
    ax = fig.add_axes([xs1[1], y_r1, w_p, h_p], projection="polar")
    _plot_stereo(ax, th_f, ph_f, cm_pi, "RdBu_r", -0.55, 0.55, f"(b) Flat Init N={d['n_verify_pore']:,}\n[r_w={d['pore_win_init']['rw']:+.3f}, R_SI={d['pore_win_init']['rsi']:.3f}]")
    ax = fig.add_axes([xs1[2], y_r1, w_p, h_p], projection="polar")
    _plot_stereo(ax, th_f, ph_f, cm_po, "RdBu_r", -0.55, 0.55, f"(c) Moiré BOSS N={d['n_verify_pore']:,}\n[r_w={d['pore_win_opt']['rw']:+.3f}, R_SI={d['pore_win_opt']['rsi']:.3f}]")
    ax = fig.add_axes([xs1[3], y_r1, w_p, h_p], projection="polar")
    pcm_d = _plot_stereo(ax, th_f, ph_f, np.abs(cm_po - p_exp_1), "magma", 0.0, 0.55, "(d) Pore |χ_BOSS − χ_Exp|\n(0°–84° raw PEARL)")

    # Row 2: Wire XPD (N=1,000)
    ax = fig.add_axes([xs1[0], y_r2, w_p, h_p], projection="polar")
    _plot_stereo(ax, th_f, ph_f, w_exp_1, "RdBu_r", -0.55, 0.55, "(e) Raw PEARL P2 (Wire)\n(3,611 pts, 162.6 eV)")
    ax = fig.add_axes([xs1[1], y_r2, w_p, h_p], projection="polar")
    _plot_stereo(ax, th_f, ph_f, cm_wi, "RdBu_r", -0.55, 0.55, f"(f) Flat Init N={d['n_verify_wire']:,}\n[r_w={d['wire_full_init']['rw']:+.3f}, R_SI={d['wire_full_init']['rsi']:.3f}]")
    ax = fig.add_axes([xs1[2], y_r2, w_p, h_p], projection="polar")
    _plot_stereo(ax, th_f, ph_f, cm_wo, "RdBu_r", -0.55, 0.55, f"(g) Moiré BOSS N={d['n_verify_wire']:,}\n[r_w={d['wire_full_opt']['rw']:+.3f}, R_SI={d['wire_full_opt']['rsi']:.3f}]")
    ax = fig.add_axes([xs1[3], y_r2, w_p, h_p], projection="polar")
    _plot_stereo(ax, th_f, ph_f, np.abs(cm_wo - w_exp_1), "magma", 0.0, 0.55, "(h) Wire |χ_BOSS − χ_Exp|\n(0°–84° raw PEARL)")

    # Shared side colorbars spanning Rows 1-2
    cax_c = fig.add_axes([0.042, y_r2 + 0.032, 0.011, (y_r1 + h_p - 0.032) - (y_r2 + 0.032)])
    cb_c = fig.colorbar(pcm, cax=cax_c)
    cb_c.set_label("χ(θ, φ)", fontsize=8.4)
    cb_c.ax.yaxis.set_ticks_position("left"); cb_c.ax.yaxis.set_label_position("left")
    cax_d = fig.add_axes([0.933, y_r2 + 0.032, 0.011, (y_r1 + h_p - 0.032) - (y_r2 + 0.032)])
    cb_d = fig.colorbar(pcm_d, cax=cax_d)
    cb_d.set_label("|Δχ|", fontsize=8.4)

    def _to_arr(vals: list[float | None]) -> np.ndarray:
        return np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)

    # Row 3 (i): Pore 1D PhD (36-425 eV)
    pc = d["phd_curves"]["pore"]
    pp_i, pp_o = d["phd_pore_init"], d["phd_pore_opt"]
    ax_pp = fig.add_axes([0.052, y_r3, 0.188, h_r3])
    ax_pp.plot(pc["ek"], _to_arr(pc["chi_exp"]), "o-", color="#111827", ms=2.4, lw=1.0, label="Raw PEARL Pore")
    ax_pp.plot(pc["ek"], _to_arr(pc["chi_init"]), "--", color="#64748b", lw=1.4, label=f"Init (R={pp_i['rsi']:.2f}, r={pp_i['r']:+.2f})")
    ax_pp.plot(pc["ek"], _to_arr(pc["chi_opt"]), "-", color="#2563eb", lw=1.7, label=f"BOSS (R={pp_o['rsi']:.2f}, r={pp_o['r']:+.2f})")
    ax_pp.axhline(0.0, color="#94a3b8", lw=0.7, ls=":")
    ax_pp.set_xlabel("Kinetic energy E_kin (eV)", fontsize=8.1)
    ax_pp.set_ylabel("χ(E_kin)", fontsize=8.1)
    ax_pp.set_title(f"(i) Pore 1D PhD (36–425 eV)\n[ΔE={pp_o['dE_ev']:+.1f} eV, N={d['n_phd']}]", fontweight="bold", fontsize=8.3, pad=6)
    ax_pp.legend(loc="best", fontsize=5.8, frameon=True, framealpha=0.92)
    ax_pp.grid(alpha=0.22)
    ax_pp.tick_params(labelsize=7.2)

    # Row 3 (j): Wire 1D PhD (100-425 eV)
    wc = d["phd_curves"]["wire"]
    pw_i, pw_o = d["phd_wire_init"], d["phd_wire_opt"]
    ax_pw = fig.add_axes([0.285, y_r3, 0.188, h_r3])
    ax_pw.plot(wc["ek"], _to_arr(wc["chi_exp"]), "o-", color="#111827", ms=2.7, lw=1.0, label="Raw PEARL Wire")
    ax_pw.plot(wc["ek"], _to_arr(wc["chi_init"]), "--", color="#64748b", lw=1.4, label=f"Init (R={pw_i['rsi']:.2f}, r={pw_i['r']:+.2f})")
    ax_pw.plot(wc["ek"], _to_arr(wc["chi_opt"]), "-", color="#dc2626", lw=1.7, label=f"BOSS (R={pw_o['rsi']:.2f}, r={pw_o['r']:+.2f})")
    ax_pw.axhline(0.0, color="#94a3b8", lw=0.7, ls=":")
    ax_pw.set_xlabel("Kinetic energy E_kin (eV)", fontsize=8.1)
    ax_pw.set_ylabel("χ(E_kin)", fontsize=8.1)
    ax_pw.set_title(f"(j) Wire 1D PhD (100–425 eV)\n[ΔE={pw_o['dE_ev']:+.1f} eV, N={d['n_phd']}]", fontweight="bold", fontsize=8.3, pad=6)
    ax_pw.legend(loc="best", fontsize=5.8, frameon=True, framealpha=0.92)
    ax_pw.grid(alpha=0.22)
    ax_pw.tick_params(labelsize=7.2)

    # Row 3 (k): Joint 4-Observable GP contour
    s = d["boss_surrogate"]
    g0, g1 = np.asarray(s["grid_2d_axes"][0]), np.asarray(s["grid_2d_axes"][1])
    mu2 = np.asarray(s["mu_2d"]); Xo = np.asarray(s["X_obs"])
    G0, G1 = np.meshgrid(g0, g1, indexing="ij")
    ax9 = fig.add_axes([0.520, y_r3, 0.160, h_r3])
    cf = ax9.contourf(G0, G1, mu2, levels=20, cmap="viridis_r")
    cax_gp = fig.add_axes([0.685, y_r3, 0.009, h_r3])
    cb_gp = fig.colorbar(cf, cax=cax_gp); cb_gp.set_label("Joint 4-obs R_SI", fontsize=7.6, labelpad=3)
    cb_gp.ax.tick_params(labelsize=6.8)
    ax9.scatter(Xo[:, 0], Xo[:, 1], s=22, c="white", edgecolor="#0f172a", lw=0.6)
    ax9.scatter([d["z_pore_init"]], [d["z_wire_init"]], s=62, c="#94a3b8", marker="s", edgecolor="#0f172a", clip_on=False, zorder=5, label=f"Flat ({d['z_pore_init']:.2f}, {d['z_wire_init']:.2f})")
    ax9.scatter([d["z_pore_opt"]], [d["z_wire_opt"]], s=125, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"BOSS ({d['z_pore_opt']:.2f}, {d['z_wire_opt']:.2f})")
    ax9.scatter([d["z_pore_lit"]], [d["z_wire_lit"]], s=50, c="#38bdf8", marker="D", edgecolor="#0f172a", zorder=5, label=f"Ref ({d['z_pore_lit']:.2f}, {d['z_wire_lit']:.2f})")
    ax9.set_xlabel("Pore z_pore (Å)", fontsize=8.1); ax9.set_ylabel("Wire z_wire (Å)", fontsize=8.1)
    ax9.set_title(f"(k) Joint 4-Obs GP\n(N={d['n_search']}/{d['n_phd']}, {d['n_boss_evals']} ev)", fontweight="bold", fontsize=8.3, pad=6)
    ax9.legend(loc="lower left", fontsize=5.8, frameon=True, framealpha=0.92); ax9.grid(alpha=0.22)
    ax9.tick_params(labelsize=7.2)

    # Row 3 (l): Full 3.2 nm moire cross-section z(x)
    cl_full_i = _build_moire_cluster("pore", d["z_pore_init"], d["z_wire_init"], n_atoms=1000, l_max=9)
    cl_full_o = _build_moire_cluster("pore", d["z_pore_opt"], d["z_wire_opt"], n_atoms=1000, l_max=9)
    ax12 = fig.add_axes([0.772, y_r3, 0.195, h_r3])
    pi = np.asarray(cl_full_i.positions, dtype=np.float64)
    po = np.asarray(cl_full_o.positions, dtype=np.float64)
    syms = list(cl_full_o.symbols)
    z_rh_ref = max(float(p[2]) for p, s_k in zip(po, syms) if s_k == "Rh") - RH_RUMPLE
    sl_bn = [k for k, s_k in enumerate(syms) if s_k in ("N", "B") and abs(po[k, 1]) <= 1.8 and abs(po[k, 0]) <= 18.0]
    sl_n = [k for k in sl_bn if syms[k] == "N"]
    sl_rh = [k for k, s_k in enumerate(syms) if s_k == "Rh" and abs(po[k, 1]) <= 1.8 and abs(po[k, 0]) <= 18.0 and po[k, 2] - z_rh_ref >= -0.3]

    ord_i = sorted(sl_n, key=lambda k: pi[k, 0])
    ord_o = sorted(sl_n, key=lambda k: po[k, 0])
    ax12.plot(pi[ord_i, 0], pi[ord_i, 2] - (max(float(p[2]) for p, s_k in zip(pi, syms) if s_k == "Rh") - RH_RUMPLE),
              "--", color="#64748b", lw=1.6, zorder=3, label=f"Flat init (Δz={d['corrug_init_A']:.2f} Å)")
    ax12.plot(po[ord_o, 0], po[ord_o, 2] - z_rh_ref, "-", color="#2563eb", lw=1.9, alpha=0.85, zorder=4, label=f"BOSS N wave (Δz={d['corrug_opt_A']:.2f} Å)")
    rh_x = po[sl_rh, 0]
    rh_z = po[sl_rh, 2] - z_rh_ref
    ax12.scatter(rh_x, rh_z, s=130, c="#0a7d8c", edgecolor="#0f4c5c", lw=0.75, alpha=0.92, zorder=2.5)
    t_spec = ax12.transData + ScaledTranslation(-1.6 / 72.0, 1.6 / 72.0, fig.dpi_scale_trans)
    ax12.scatter(rh_x, rh_z, s=18, c="#ccfbf1", edgecolor="none", alpha=0.78, transform=t_spec, zorder=2.6)
    for k in sl_bn:
        sk = syms[k]
        if sk == "B":
            ax12.scatter([po[k, 0]], [po[k, 2] - z_rh_ref], s=20, c="#d97745", edgecolor="#7c2d12", lw=0.4, zorder=4.5)
        else:
            ax12.scatter([po[k, 0]], [po[k, 2] - z_rh_ref], s=26, c="#2563eb", edgecolor="#1e3a8a", lw=0.5, zorder=5.0)
    ax12.axhline(d["z_pore_lit"], color="#0284c7", ls=":", lw=1.0, alpha=0.8, label=f"Lit {d['z_pore_lit']:.2f} / {d['z_wire_lit']:.2f} Å")
    ax12.axhline(d["z_wire_lit"], color="#0284c7", ls=":", lw=1.0, alpha=0.8)
    ax12.text(0.0, d["z_pore_opt"] - 0.62, "PORE", ha="center", fontsize=6.4, fontweight="bold", color="#1e40af")
    ax12.text(-13.8, max(d["z_wire_opt"], d["z_wire_lit"]) + 0.25, "WIRE", ha="center", fontsize=6.2, fontweight="bold", color="#991b1b")
    ax12.text(13.8, max(d["z_wire_opt"], d["z_wire_lit"]) + 0.25, "WIRE", ha="center", fontsize=6.2, fontweight="bold", color="#991b1b")
    ax12.set_xlim(-18.5, 18.5); ax12.set_ylim(-1.35, 4.05)
    ax12.set_xlabel("x along 3.2 nm moiré (Å)", fontsize=8.1); ax12.set_ylabel("z − z_Rh (Å)", fontsize=8.1)
    ax12.set_title("(l) Full 3.2 nm Moiré Profile z(x)\n(Pore & Wire cross-section)", fontweight="bold", fontsize=8.3, pad=6)
    ax12.legend(loc="lower center", ncol=2, fontsize=5.2, columnspacing=0.9, handlelength=1.4, frameon=True, framealpha=0.93)
    ax12.grid(alpha=0.22)
    ax12.tick_params(labelsize=7.2)

    # Row 4 (m)-(o): Height-colored 3D VESTA topography + edge-on exaggerated cutaway slab
    h_r4 = 0.178
    z_rh_ref_i = max(float(p[2]) for p, s_k in zip(pi, syms) if s_k == "Rh") - RH_RUMPLE
    z_rh_ref_o = z_rh_ref
    vi = _trim_for_moire_vesta(cl_full_i, max_r_xy=17.2)
    vo = _trim_for_moire_vesta(cl_full_o, max_r_xy=17.2)
    vmin_h, vmax_h = 2.15, 3.05
    cols_i = _height_colors_for_moire(vi, z_rh_ref_i, vmin=vmin_h, vmax=vmax_h)
    cols_o = _height_colors_for_moire(vo, z_rh_ref_o, vmin=vmin_h, vmax=vmax_h)

    elev_h, azim_h = 40.0, -58.0
    p_all = np.vstack([vi["positions"], vo["positions"]])
    c_sh = 0.5 * (p_all.min(axis=0) + p_all.max(axis=0))
    _, hi_y, _ = kviz.compute_camera_frame(vi, elev_deg=elev_h, azim_deg=azim_h, width=760, height=500, style="vesta", atom_radius_scale=0.86, center=c_sh)
    _, ho_y, _ = kviz.compute_camera_frame(vo, elev_deg=elev_h, azim_deg=azim_h, width=760, height=500, style="vesta", atom_radius_scale=0.86, center=c_sh)
    hy_sh = max(hi_y, ho_y)

    def _proj_px(pt3: np.ndarray, c_v: np.ndarray, px_a: float, elev_d: float, azim_d: float, w_px: int, h_px: int) -> tuple[float, float]:
        Rc = kviz._camera_basis(elev_d, azim_d)
        pc_v = (np.asarray(pt3, dtype=np.float64) - c_v) @ Rc
        return 0.5 * w_px + float(pc_v[0]) * px_a, 0.5 * h_px - float(pc_v[1]) * px_a

    # (m) Flat Init height-colored oblique VESTA
    ax_m = fig.add_axes([0.052, y_r4, 0.275, h_r4])
    kvs.render_vesta_panel(
        ax_m, vi, elev_deg=elev_h, azim_deg=azim_h, width=760, height=500,
        supersample=2, show_bonds=True, show_emitter=True, show_legend=False,
        atom_radius_scale=0.86, bond_radius_scale=0.78, atom_colors=cols_i,
        center=c_sh, half_extent=hy_sh,
        title=f"(m) Flat Init — Height Map\n(z_P={d['z_pore_init']:.2f}, z_W={d['z_wire_init']:.2f} Å, Δz={d['corrug_init_A']:.2f} Å)",
        title_fontsize=8.2, axis_labels=("a", "b", "c"),
    )

    # (n) Moire BOSS height-colored oblique VESTA with explicit PORE/WIRE callouts
    ax_n = fig.add_axes([0.345, y_r4, 0.275, h_r4])
    fr_n = kvs.render_vesta_panel(
        ax_n, vo, elev_deg=elev_h, azim_deg=azim_h, width=760, height=500,
        supersample=2, show_bonds=True, show_emitter=True, show_legend=False,
        atom_radius_scale=0.86, bond_radius_scale=0.78, atom_colors=cols_o,
        center=c_sh, half_extent=hy_sh,
        title=f"(n) Moiré BOSS — Height Map (N={d['n_verify_pore']:,})\n(z_P={d['z_pore_opt']:.2f}, z_W={d['z_wire_opt']:.2f} Å, Δz={d['corrug_opt_A']:.2f} Å)",
        title_fontsize=8.2, axis_labels=("a", "b", "c"),
    )
    bn_o = [i for i, sym in enumerate(vo["symbols"]) if sym in ("N", "B")]
    i_pore = min(bn_o, key=lambda i: math.hypot(float(vo["positions"][i, 0]), float(vo["positions"][i, 1])))
    # Pick a high red Wire atom on the right side of the projected image so callouts never cross
    wire_cands = [i for i in bn_o if float(vo["positions"][i, 2] - z_rh_ref_o) >= d["z_wire_opt"] - 0.12]
    i_wire = max(
        wire_cands or bn_o,
        key=lambda i: _proj_px(vo["positions"][i], fr_n["center"], fr_n["px_per_ang"], elev_h, azim_h, 760, 500)[0]
        - 0.35 * _proj_px(vo["positions"][i], fr_n["center"], fr_n["px_per_ang"], elev_h, azim_h, 760, 500)[1],
    )
    px_p, py_p = _proj_px(vo["positions"][i_pore], fr_n["center"], fr_n["px_per_ang"], elev_h, azim_h, 760, 500)
    px_w, py_w = _proj_px(vo["positions"][i_wire], fr_n["center"], fr_n["px_per_ang"], elev_h, azim_h, 760, 500)
    ax_n.annotate(
        f"PORE ({d['z_pore_opt']:.2f} Å)",
        xy=(px_p, py_p), xytext=(175.0, 36.0),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.18", fc="#eff6ff", ec="#3b82f6", lw=0.85, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color="#1d4ed8", lw=1.25, shrinkA=2, shrinkB=4),
        zorder=15,
    )
    ax_n.annotate(
        f"WIRE ({d['z_wire_opt']:.2f} Å)",
        xy=(px_w, py_w), xytext=(595.0, 36.0),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.18", fc="#fef2f2", ec="#ef4444", lw=0.85, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=1.25, shrinkA=2, shrinkB=4),
        zorder=15,
    )

    # Shared vertical height colorbar for (m), (n), (o)
    cax_h = fig.add_axes([0.626, y_r4, 0.009, h_r4])
    sm_h = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(vmin=vmin_h, vmax=vmax_h),
        cmap=matplotlib.colormaps["coolwarm"],
    )
    cb_h = fig.colorbar(sm_h, cax=cax_h, ticks=[2.2, 2.4, 2.6, 2.8, 3.0])
    cb_h.set_label("h-BN height z − z_Rh (Å)", fontsize=7.6, labelpad=4)
    cb_h.ax.tick_params(labelsize=6.9)

    # (o) Edge-on 3D VESTA cutaway slab (2.5x h-BN z-exaggeration)
    z_exag = 2.5
    v_cut, z_orig_cut = _make_edge_cutaway(cl_full_o, z_rh_ref_o, y_half=3.6, max_x=17.2, z_exag=z_exag)
    cols_cut = _height_colors_for_moire(v_cut, z_rh_ref_o, vmin=vmin_h, vmax=vmax_h, z_orig=z_orig_cut)
    elev_e, azim_e = 4.0, -90.0
    ax_o = fig.add_axes([0.685, y_r4, 0.282, h_r4])
    fr_o = kvs.render_vesta_panel(
        ax_o, v_cut, elev_deg=elev_e, azim_deg=azim_e, width=780, height=500,
        supersample=2, show_bonds=True, show_emitter=True, show_legend=False,
        show_triad=True, show_scalebar=True,
        atom_radius_scale=0.88, bond_radius_scale=0.80, atom_colors=cols_cut,
        title=f"(o) Edge-On 3D Cutaway (BOSS, {z_exag:.1f}× h-BN z-scale)\n(3.2 nm strip |y| ≤ 3.6 Å, Δz = {d['corrug_opt_A']:.2f} Å)",
        title_fontsize=8.2, axis_labels=("a", "b", "c"),
    )
    bn_c = [i for i, sym in enumerate(v_cut["symbols"]) if sym in ("N", "B")]
    ic_p = min(bn_c, key=lambda i: abs(float(v_cut["positions"][i, 0])))
    ic_wl = max(bn_c, key=lambda i: float(v_cut["positions"][i, 2]) if float(v_cut["positions"][i, 0]) < -8.0 else -1e9)
    ic_wr = max(bn_c, key=lambda i: float(v_cut["positions"][i, 2]) if float(v_cut["positions"][i, 0]) > 8.0 else -1e9)
    cx_p, cy_p = _proj_px(v_cut["positions"][ic_p], fr_o["center"], fr_o["px_per_ang"], elev_e, azim_e, 780, 500)
    cx_wl, cy_wl = _proj_px(v_cut["positions"][ic_wl], fr_o["center"], fr_o["px_per_ang"], elev_e, azim_e, 780, 500)
    cx_wr, cy_wr = _proj_px(v_cut["positions"][ic_wr], fr_o["center"], fr_o["px_per_ang"], elev_e, azim_e, 780, 500)
    ax_o.plot([cx_wl, cx_wr], [cy_wr, cy_wr], ls=":", color="#dc2626", lw=0.85, alpha=0.55, zorder=13)
    ax_o.text(cx_p - 55, cy_p - 52, "PORE", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#1e3a8a",
              bbox=dict(boxstyle="round,pad=0.15", fc="#eff6ff", ec="#3b82f6", lw=0.75, alpha=0.94), zorder=15)
    ax_o.text(cx_wl, max(28.0, cy_wl - 34), "WIRE", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#991b1b",
              bbox=dict(boxstyle="round,pad=0.14", fc="#fef2f2", ec="#ef4444", lw=0.75, alpha=0.92), zorder=15)
    ax_o.text(cx_wr, max(28.0, cy_wr - 34), "WIRE", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#991b1b",
              bbox=dict(boxstyle="round,pad=0.14", fc="#fef2f2", ec="#ef4444", lw=0.75, alpha=0.92), zorder=15)
    # Vertical Δz double arrow cleanly in open white basin between Wire level and Pore floor
    x_arr = cx_p + 18
    ax_o.annotate(
        "", xy=(x_arr, cy_wr), xytext=(x_arr, cy_p - 6),
        arrowprops=dict(arrowstyle="<->", color="#0f172a", lw=1.25), zorder=14,
    )
    ax_o.text(
        x_arr + 9, 0.5 * (cy_wr + cy_p) - 18, f"Δz = {d['corrug_opt_A']:.2f} Å",
        ha="left", va="center", fontsize=6.1, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="#94a3b8", lw=0.65, alpha=0.94), zorder=15,
    )
    ax_o.text(
        0.025, 0.94, f"{z_exag:.1f}× h-BN z-scale",
        transform=ax_o.transAxes, ha="left", va="top",
        fontsize=6.1, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="#cbd5e1", lw=0.75, alpha=0.94),
        zorder=15,
    )

    for p in (OUT_DIR / "fig_boss_moire_hbn_rh111.png", ART_DIR / "fig_boss_moire_hbn_rh111.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_boss_moire_hbn_rh111.png'}", flush=True)


def main() -> None:
    if "--replot" in sys.argv:
        d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        plot_moire_figure(d)
        return
    run_moire_pipeline()


if __name__ == "__main__":
    main()
