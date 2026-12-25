#!/usr/bin/env python3
"""Grounded GPU FmmOctree + Exact-Cone Validation for Taskin (2023) & Frezza (2023).

Applies the exact-cone, high-l_max, GPU FmmOctree + direct Experiment vs. Paper-EDAC vs.
Korringa 3-row pairing to:
  1. Taskin et al. (2023) Ni_x Fe_{3-x} O_4 / Fe_3 O_4(001) (Phys. Rev. Materials 7, 055801):
     - Ni LMM Auger (840 eV), S-2 (oct), S-4 (oct), S-6 (oct) emitters
     - R = 12.0 A, l_max = 13, cone_sigma_deg = 1.5 deg, C4 rotational averaging
     - Direct pairing against Exp Fig. 8(e)/(f) AND authors' EDAC Fig. 8(i)/(j)
  2. Frezza et al. (2023) 2D beta-SnSe / Au(111) (J. Phys.: Condens. Matter 35, 335001):
     - Sn 3d (1001.6 eV), R = 14.0 A, l_max = 15, cone_sigma_deg = 1.0 deg (paper p. 8)
     - Physical Debye temps: T_D(Sn)=200 K, T_D(Se)=150 K, T_D(Au)=165 K
     - Fixes Frezza Fig. 3(b) radial calibration (circle-fitted purple 54° & green 70° rings,
       cx=1478.2, cy=598.9, r_80=289.4 px, linear theta)
     - Direct pairing against Exp Fig. 3(b) (orange sector) AND authors' EDAC Fig. 3(b) (grey sector)

Usage:
  python3 benchmarks/grounded/run_taskin_frezza_fmm_grounded.py
  python3 benchmarks/grounded/run_taskin_frezza_fmm_grounded.py --replot
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import argparse
import gc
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
from scipy.ndimage import gaussian_filter

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"

for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kg
import run_boss_mlip_modern_3papers as m

OUT_DIR = _SCRIPT_DIR / "final_v050"
ART_DIR = Path(_ART)
BIB_FIGS = m.BIB_FIGS


def _fmm_configs(
    l_max: int,
    *,
    imfp_override_A: float,
    cone_sigma_deg: float,
    light_theta_deg: float = 45.0,
    light_phi_deg: float = 180.0,
) -> tuple[Any, Any, Any, Any, Any]:
    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", l_max=l_max,
        imfp_override_A=imfp_override_A,
        thermal_model="brouder", include_zpm=True, device="cuda",
    )
    prop = kg.PropagatorConfig(mode="fmm", device="cuda")
    fmm = kg.FmmConfig(precision="mixed", device="cuda")
    solv = kg.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp32",
        tol=1e-3, thermal_tmatrix=True, enable_reflection_symmetry=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="unpolarized", light_theta_deg=light_theta_deg, light_phi_deg=light_phi_deg,
        fixed_crystal=False, apply_snell_jacobian=False,
        cone_sigma_deg=float(cone_sigma_deg), device="cuda",
    )
    return pot, prop, fmm, solv, post


def _sample_linear_theta_disc(
    im_rgb: np.ndarray,
    cx: float,
    cy: float,
    r_px: float,
    th_max: float,
    th_f: np.ndarray,
    ph_f: np.ndarray,
    *,
    phi_zero: str = "N",
    mode: str = "orange",
) -> np.ndarray:
    """Sample a linear-theta polar disc from an RGB bitmap (orange exp or grey EDAC sector)."""
    h, w, _ = im_rgb.shape
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    rr = (TG / th_max) * r_px
    ang = np.deg2rad(PG)
    if phi_zero == "N":
        xs = cx + rr * np.sin(ang)
        ys = cy - rr * np.cos(ang)
    else:
        xs = cx + rr * np.cos(ang)
        ys = cy - rr * np.sin(ang)
    xi = np.clip(np.round(xs).astype(int), 0, w - 1)
    yi = np.clip(np.round(ys).astype(int), 0, h - 1)
    rgb = im_rgb[yi, xi].astype(np.float64)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Mask purple (54 deg) and green (70 deg) dashed circles + text annotations
    is_purple = (rgb[:, :, 2] - rgb[:, :, 1] > 20.0) & (rgb[:, :, 0] - rgb[:, :, 1] > 10.0)
    is_green = (rgb[:, :, 1] - rgb[:, :, 0] > 15.0) & (rgb[:, :, 1] - rgb[:, :, 2] > 10.0)

    if mode == "orange":
        in_sec = ((PG >= 265.0) | (PG <= 30.0)) & (TG <= 78.0)
        keep = in_sec & (rgb[:, :, 0] - rgb[:, :, 2] > 35.0) & (rgb[:, :, 0] > 70.0) & (~is_purple) & (~is_green)
    else:
        in_sec = (PG >= 36.0) & (PG <= 258.0) & (TG <= 78.0)
        # Mask the "54°" and "70°" text labels around phi in [135, 175], theta in [45, 78]
        in_label = (PG >= 135.0) & (PG <= 175.0) & (TG >= 45.0) & (TG <= 78.0)
        chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
        keep = in_sec & (~in_label) & (chroma < 25.0) & (lum < 240.0) & (~is_purple) & (~is_green)

    out = np.where(keep, lum, np.nan)
    # Fill tiny 1-2 px annotation gaps inside the measured sector, then apply light smoothing
    if np.any(np.isfinite(out)):
        med = float(np.nanmedian(out))
        filled = np.where(np.isfinite(out), out, med)
        sm = gaussian_filter(filled, sigma=(1.0, 1.0), mode=("reflect", "wrap"))
        with np.errstate(invalid="ignore"):
            row_ok = np.any(keep, axis=1)
            mr = np.full((sm.shape[0], 1), np.nan, dtype=np.float64)
            mr[row_ok, 0] = np.nanmean(np.where(keep[row_ok], sm[row_ok], np.nan), axis=1)
        diff = np.where(keep, sm - mr, np.nan)
        sc = max(float(np.nanstd(diff)), 1e-6)
        return np.where(in_sec & keep, diff / sc, np.nan)
    return out


def _digitize_taskin_disc(im: np.ndarray, cx: float, cy: float, r80_px: float, th_f: np.ndarray, ph_f: np.ndarray) -> np.ndarray:
    raw = m._sample_disc_polar(im, cx, cy, r80_px, 80.0, th_f, ph_f, phi_zero="N")
    c4 = 0.25 * (raw + np.roll(raw, 90, axis=1) + np.roll(raw, 180, axis=1) + np.roll(raw, 270, axis=1))
    sm = gaussian_filter(c4, sigma=(1.0, 1.0), mode=("reflect", "wrap"))
    return m._norm_chi_ring(sm)


def _sim_taskin_fmm(layer_n: int, *, radius_A: float = 12.0, depth_A: float = 12.8, l_max: int = 13, cone_sigma_deg: float = 1.5) -> tuple[np.ndarray, dict[str, Any]]:
    pos, syms, em, _ = m._build_fe3o4_001_cluster(
        layer_n, ni_sub=True, dz_s0_A=0.0, radius_A=radius_A, depth_A=depth_A,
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

    th_src = np.arange(0.0, 81.0, 2.0)
    ph_src = np.arange(0.0, 360.0, 4.0)  # Full 360 deg for seamless cone smoothing
    tg, pg = np.meshgrid(th_src, ph_src, indexing="ij")
    th_f = np.arange(0.0, 81.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")

    pot, prop, fmm, solv, post = _fmm_configs(l_max, imfp_override_A=12.5, cone_sigma_deg=cone_sigma_deg)
    t0 = time.perf_counter()
    res = kg.Simulation(
        cl, potential_config=pot, propagator_config=prop,
        fmm_config=fmm, solver_config=solv, post_config=post,
    ).run([840.0], tg.ravel(), pg.ravel())
    dt = time.perf_counter() - t0
    ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_src.size)
    ig_1 = m._wrap_interp(th_src, ph_src, ig)(np.stack([TG, PG], axis=-1))
    # Taskin p. 3: fourfold rotational averaging
    c4 = 0.25 * (ig_1 + np.roll(ig_1, 90, axis=1) + np.roll(ig_1, 180, axis=1) + np.roll(ig_1, 270, axis=1))
    chi = m._norm_chi_ring(c4)
    info = {
        "layer": f"S-{layer_n}", "n_atoms": int(pos.shape[0]), "l_max": l_max,
        "radius_A": radius_A, "depth_A": depth_A, "cone_sigma_deg": cone_sigma_deg,
        "wall_s": round(dt, 2), "gpu_vram_mib": round(float(res.gpu_vram_mib), 1),
        "propagator_used": str(res.propagator_used), "method_used": str(res.method_used),
        "rel_residual": float(res.final_rel_residual),
    }
    del res, cl
    gc.collect()
    return chi, info


def _build_snse_large(dz_sn_se: float, z_sn_au: float, radius_A: float = 14.0) -> tuple[np.ndarray, list[str], int]:
    a_snse = 3.84
    a_au = 4.078
    d_au_nn = a_au / math.sqrt(2.0)
    d_au_z = a_au / math.sqrt(3.0)
    a1_au = np.array([d_au_nn, 0.0, 0.0])
    a2_au = np.array([0.5 * d_au_nn, 0.5 * math.sqrt(3.0) * d_au_nn, 0.0])
    abc_sh = (a1_au + a2_au) / 3.0

    pts: list[np.ndarray] = [np.zeros(3)]
    syms: list[str] = ["Sn"]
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


def _sim_frezza_fmm(dz_sn_se: float, z_sn_au: float = 2.40, *, radius_A: float = 14.0, l_max: int = 15, cone_sigma_deg: float = 1.0) -> tuple[np.ndarray, dict[str, Any]]:
    pos, syms, em = _build_snse_large(dz_sn_se, z_sn_au, radius_A=radius_A)
    z_top = float(np.max(pos[:, 2]))
    cl = kg.Cluster(
        pos, syms, emitter_index=em, l_max=l_max,
        z_surf=z_top + 1.0, V0_eV=12.0, temperature_K=300.0, core_level="3d",
    )
    td_map = {"Sn": 200.0, "Se": 150.0, "Au": 165.0}
    for sp in cl.species:
        if sp.symbol in td_map:
            sp.debye_temp_K = td_map[sp.symbol]

    th_src = np.arange(0.0, 79.0, 1.5)
    ph_src = np.arange(0.0, 360.0, 3.0)
    tg, pg = np.meshgrid(th_src, ph_src, indexing="ij")
    th_f = np.arange(0.0, 79.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")

    pot, prop, fmm, solv, post = _fmm_configs(l_max, imfp_override_A=14.0, cone_sigma_deg=cone_sigma_deg)
    t0 = time.perf_counter()
    res = kg.Simulation(
        cl, potential_config=pot, propagator_config=prop,
        fmm_config=fmm, solver_config=solv, post_config=post,
    ).run([1001.6], tg.ravel(), pg.ravel())
    dt = time.perf_counter() - t0
    ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_src.size)
    ig_1 = m._wrap_interp(th_src, ph_src, ig)(np.stack([TG, PG], axis=-1))
    c3 = (ig_1 + np.roll(ig_1, 120, axis=1) + np.roll(ig_1, 240, axis=1)) / 3.0
    chi = m._norm_chi_ring(c3)
    d_xy = 3.84 / math.sqrt(3.0)
    info = {
        "dz_sn_se_A": dz_sn_se, "z_sn_au_A": z_sn_au,
        "theta1_deg": round(math.degrees(math.atan2(d_xy, dz_sn_se)), 2),
        "n_atoms": int(pos.shape[0]), "l_max": l_max,
        "radius_A": radius_A, "cone_sigma_deg": cone_sigma_deg,
        "wall_s": round(dt, 2), "gpu_vram_mib": round(float(res.gpu_vram_mib), 1),
        "propagator_used": str(res.propagator_used), "method_used": str(res.method_used),
        "rel_residual": float(res.final_rel_residual),
    }
    del res, cl
    gc.collect()
    return chi, info


def _best_edac_vs_exp_frezza(th_f: np.ndarray, edac_g: np.ndarray, exp_o: np.ndarray) -> dict[str, float]:
    best = {"r": -2.0, "rot_deg": 0.0}
    s = slice(10, 75)
    for rot in range(0, 360, 1):
        er = np.roll(edac_g, rot, axis=1)[s]
        ex = exp_o[s]
        vm = np.isfinite(er) & np.isfinite(ex)
        if np.sum(vm) > 200:
            r = float(np.corrcoef(er[vm], ex[vm])[0, 1])
            if r > best["r"]:
                best = {"r": r, "rot_deg": float(rot)}
    best["r"] = round(best["r"], 4)
    return best


def run_all() -> dict[str, Any]:
    print("=== Grounded GPU FmmOctree + Exact-Cone Validation: Taskin (2023) & Frezza (2023) ===", flush=True)
    # Load old boss_mlip baseline numbers for honest Before -> After comparison
    old_t = json.loads((OUT_DIR / "boss_mlip_taskin2023_fe3o4.json").read_text(encoding="utf-8"))
    old_f = json.loads((OUT_DIR / "boss_mlip_frezza2023_snse.json").read_text(encoding="utf-8"))

    # --- TASKIN 2023 ---
    print("\n--- Taskin (2023) Ni_xFe_{3-x}O_4 / Fe_3O_4(001), Ni LMM 840 eV ---", flush=True)
    th_t = np.arange(0.0, 81.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    im_t = np.asarray(Image.open(BIB_FIGS / "taskin_p8-09.png").convert("RGB"))
    exp_ag = _digitize_taskin_disc(im_t, 577.0, 1026.5, 116.8, th_t, ph_f)
    exp_pa = _digitize_taskin_disc(im_t, 867.5, 1026.5, 116.8, th_t, ph_f)
    edac_s2 = _digitize_taskin_disc(im_t, 1312.0, 1028.5, 118.9, th_t, ph_f)
    edac_s6 = _digitize_taskin_disc(im_t, 1635.0, 1030.5, 118.1, th_t, ph_f)

    sc_t_edac_ag = m._score_maps(th_t, edac_s2, exp_ag, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_t_edac_pa = m._score_maps(th_t, edac_s6, exp_pa, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    print(f"  Paper EDAC 8(i) S-2 vs Exp 8(e) AG: r={sc_t_edac_ag['r']:+.4f} R={sc_t_edac_ag['rsi']:.4f}", flush=True)
    print(f"  Paper EDAC 8(j) S-6 vs Exp 8(f) PA: r={sc_t_edac_pa['r']:+.4f} R={sc_t_edac_pa['rsi']:.4f}", flush=True)

    chi_s2, inf_s2 = _sim_taskin_fmm(2, radius_A=12.0, depth_A=12.8, l_max=13, cone_sigma_deg=1.5)
    chi_s4, inf_s4 = _sim_taskin_fmm(4, radius_A=12.0, depth_A=13.8, l_max=13, cone_sigma_deg=1.5)
    chi_s6, inf_s6 = _sim_taskin_fmm(6, radius_A=12.0, depth_A=14.8, l_max=13, cone_sigma_deg=1.5)
    chi_pa_mix = 0.5 * (chi_s4 + chi_s6)

    sc_s2_exp = m._score_maps(th_t, chi_s2, exp_ag, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_s2_edac = m._score_maps(th_t, chi_s2, edac_s2, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_s6_exp = m._score_maps(th_t, chi_s6, exp_pa, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_s6_edac = m._score_maps(th_t, chi_s6, edac_s6, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_mix_exp = m._score_maps(th_t, chi_pa_mix, exp_pa, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    print(f"  Korringa S-2 (N={inf_s2['n_atoms']}, {inf_s2['wall_s']:.1f}s, {inf_s2['gpu_vram_mib']:.0f} MiB): vs Exp={sc_s2_exp['r']:+.4f}, vs EDAC={sc_s2_edac['r']:+.4f}", flush=True)
    print(f"  Korringa S-6 (N={inf_s6['n_atoms']}, {inf_s6['wall_s']:.1f}s, {inf_s6['gpu_vram_mib']:.0f} MiB): vs Exp={sc_s6_exp['r']:+.4f}, vs EDAC={sc_s6_edac['r']:+.4f}", flush=True)
    print(f"  Korringa 0.5*(S-4+S-6) vs Exp PA: r={sc_mix_exp['r']:+.4f}", flush=True)

    # Align maps for visual pairing
    chi_s2_al = np.roll(chi_s2, int(round(sc_s2_exp["rot_deg"])), axis=1)
    edac_s2_al = np.roll(edac_s2, int(round(sc_t_edac_ag["rot_deg"])), axis=1)
    chi_s6_al = np.roll(chi_s6, int(round(sc_s6_exp["rot_deg"])), axis=1)
    edac_s6_al = np.roll(edac_s6, int(round(sc_t_edac_pa["rot_deg"])), axis=1)

    # --- FREZZA 2023 ---
    print("\n--- Frezza (2023) 2D beta-SnSe / Au(111), Sn 3d 1001.6 eV ---", flush=True)
    th_f = np.arange(0.0, 79.0, 1.0)
    im_f = np.asarray(Image.open(BIB_FIGS / "frezza_p6-06.png").convert("RGB"))
    # Circle-fitted purple 54 deg & green 70 deg rings: cx=1478.2, cy=598.9, r_80_lin=289.4 px
    exp_sn3d = _sample_linear_theta_disc(im_f, 1478.2, 598.9, 289.4, 80.0, th_f, ph_f, phi_zero="N", mode="orange")
    edac_sn3d = _sample_linear_theta_disc(im_f, 1478.2, 598.9, 289.4, 80.0, th_f, ph_f, phi_zero="N", mode="grey")
    sc_f_edac_exp = _best_edac_vs_exp_frezza(th_f, edac_sn3d, exp_sn3d)
    print(f"  Paper EDAC 3(b) grey vs Exp 3(b) orange: r={sc_f_edac_exp['r']:+.4f} (rot={sc_f_edac_exp['rot_deg']:.0f}°)", flush=True)

    chi_sn_dft, inf_sn_dft = _sim_frezza_fmm(1.61, 2.40, radius_A=14.0, l_max=15, cone_sigma_deg=1.0)
    chi_sn_opt, inf_sn_opt = _sim_frezza_fmm(1.49, 2.40, radius_A=14.0, l_max=15, cone_sigma_deg=1.0)

    sc_dft_exp = m._score_maps(th_f, chi_sn_dft, exp_sn3d, th_min=10.0, th_max=74.0, allow_rot=True, rot_step=1)
    sc_dft_edac = m._score_maps(th_f, chi_sn_dft, edac_sn3d, th_min=10.0, th_max=74.0, allow_rot=True, rot_step=1)
    sc_opt_exp = m._score_maps(th_f, chi_sn_opt, exp_sn3d, th_min=10.0, th_max=74.0, allow_rot=True, rot_step=1)
    sc_opt_edac = m._score_maps(th_f, chi_sn_opt, edac_sn3d, th_min=10.0, th_max=74.0, allow_rot=True, rot_step=1)
    print(f"  Korringa DFT  Δz=1.61 (N={inf_sn_dft['n_atoms']}, {inf_sn_dft['wall_s']:.1f}s, {inf_sn_dft['gpu_vram_mib']:.0f} MiB): vs Exp={sc_dft_exp['r']:+.4f}, vs EDAC={sc_dft_edac['r']:+.4f}", flush=True)
    print(f"  Korringa BOSS Δz=1.49 (N={inf_sn_opt['n_atoms']}, {inf_sn_opt['wall_s']:.1f}s, {inf_sn_opt['gpu_vram_mib']:.0f} MiB): vs Exp={sc_opt_exp['r']:+.4f}, vs EDAC={sc_opt_edac['r']:+.4f}", flush=True)

    # Pick stronger DFT vs BOSS for display (honestly report both)
    use_dft = sc_dft_exp["r"] >= sc_opt_exp["r"]
    chi_sn_show = chi_sn_dft if use_dft else chi_sn_opt
    sc_sn_show_exp = sc_dft_exp if use_dft else sc_opt_exp
    sc_sn_show_edac = sc_dft_edac if use_dft else sc_opt_edac
    chi_sn_al = np.roll(chi_sn_show, int(round(sc_sn_show_exp["rot_deg"])), axis=1)
    edac_sn_al = np.roll(edac_sn3d, int(round(sc_f_edac_exp["rot_deg"])), axis=1)

    out = {
        "taskin": {
            "old_ag_r": round(float(old_t["ag_score"]["r"]), 4),
            "old_pa_r": round(float(old_t["pa_score"]["r"]), 4),
            "edac_s2_vs_exp_ag": sc_t_edac_ag,
            "edac_s6_vs_exp_pa": sc_t_edac_pa,
            "s2_info": inf_s2, "s4_info": inf_s4, "s6_info": inf_s6,
            "s2_vs_exp_ag": sc_s2_exp, "s2_vs_edac": sc_s2_edac,
            "s6_vs_exp_pa": sc_s6_exp, "s6_vs_edac": sc_s6_edac,
            "pa_mix_vs_exp_pa": sc_mix_exp,
        },
        "frezza": {
            "old_init_r": round(float(old_f["init_score"]["r"]), 4),
            "old_opt_r": round(float(old_f["opt_score"]["r"]), 4),
            "edac_vs_exp": sc_f_edac_exp,
            "dft_info": inf_sn_dft, "opt_info": inf_sn_opt,
            "dft_vs_exp": sc_dft_exp, "dft_vs_edac": sc_dft_edac,
            "opt_vs_exp": sc_opt_exp, "opt_vs_edac": sc_opt_edac,
            "shown_model": "DFT (Δz=1.61 Å)" if use_dft else "BOSS (Δz=1.49 Å)",
        },
    }
    np.savez_compressed(
        OUT_DIR / "taskin_frezza_fmm_grounded.npz",
        th_t=th_t, th_f=th_f, ph_f=ph_f,
        t_exp_ag=exp_ag, t_exp_pa=exp_pa, t_edac_s2=edac_s2_al, t_edac_s6=edac_s6_al,
        t_sim_s2=chi_s2_al, t_sim_s6=chi_s6_al,
        f_exp=exp_sn3d, f_edac=edac_sn_al, f_edac_raw=edac_sn3d, f_sim=chi_sn_al,
    )
    (OUT_DIR / "taskin_frezza_fmm_grounded.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_grounded(out)
    return out


def _plot_polar_lin(ax: Any, th: np.ndarray, ph: np.ndarray, g: np.ndarray, cmap: str, vmin: float, vmax: float, title: str, th_max: float, rings: tuple[float, ...]) -> Any:
    TG, PG = np.meshgrid(th, ph, indexing="ij")
    pcm = ax.pcolormesh(np.deg2rad(PG), TG, g, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0.0, th_max)
    ax.set_yticks(rings)
    ax.set_yticklabels([f"{int(r)}°" for r in rings], fontsize=6.4, color="#334155")
    ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=7.0)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, color="#94a3b8")
    ax.set_title(title, fontweight="bold", fontsize=8.3, pad=9)
    return pcm


def plot_grounded(d: dict[str, Any]) -> None:
    mp = np.load(OUT_DIR / "taskin_frezza_fmm_grounded.npz")
    th_t, th_f, ph_f = mp["th_t"], mp["th_f"], mp["ph_f"]
    tk, fz = d["taskin"], d["frezza"]

    fig = plt.figure(figsize=(17.6, 12.6), dpi=200)
    fig.suptitle(
        "Taskin (2023) NiₓFe₃₋ₓO₄/Fe₃O₄(001) & Frezza (2023) β-SnSe/Au(111) — Exp vs. Paper EDAC vs. GPU FmmOctree + Exact Cone",
        fontsize=12.6, fontweight="bold", y=0.978,
    )

    xs = [0.028, 0.242, 0.456]
    w_p, h_p = 0.168, 0.228
    ys = [0.652, 0.344, 0.036]

    # Row 1: Experiment
    ax = fig.add_axes([xs[0], ys[0], w_p, h_p], projection="polar")
    pcm_t = m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_exp_ag"]), "gray", -1.0, 1.0, "(a) Taskin Exp Fig. 8(e)\n[1 ML As-Grown, 842 eV]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[1], ys[0], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_exp_pa"]), "gray", -1.0, 1.0, "(b) Taskin Exp Fig. 8(f)\n[1 ML Post-Annealed, 842 eV]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[2], ys[0], w_p, h_p], projection="polar")
    pcm_f = _plot_polar_lin(ax, th_f, ph_f, m._chi_display_norm(mp["f_exp"]), "RdBu_r", -1.0, 1.0, "(c) Frezza Exp Fig. 3(b)\n[Sn 3d Orange, linear θ]", 78.0, (30.0, 54.0, 70.0))

    # Row 2: Authors' Published EDAC
    ax = fig.add_axes([xs[0], ys[1], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_edac_s2"]), "gray", -1.0, 1.0, f"(e) Paper EDAC Fig. 8(i) S-2\n[vs Exp 8(e): r={tk['edac_s2_vs_exp_ag']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[1], ys[1], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_edac_s6"]), "gray", -1.0, 1.0, f"(f) Paper EDAC Fig. 8(j) S-6\n[vs Exp 8(f): r={tk['edac_s6_vs_exp_pa']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[2], ys[1], w_p, h_p], projection="polar")
    _plot_polar_lin(ax, th_f, ph_f, m._chi_display_norm(mp["f_edac_raw"]), "RdBu_r", -1.0, 1.0, f"(g) Paper EDAC Fig. 3(b) Grey\n[vs Exp 3(b): r={fz['edac_vs_exp']['r']:+.3f}]", 78.0, (30.0, 54.0, 70.0))

    # Row 3: Korringa GPU FmmOctree + Exact Cone
    s2i, s6i = tk["s2_info"], tk["s6_info"]
    fzi = fz["dft_info"] if "DFT" in fz["shown_model"] else fz["opt_info"]
    fzs_e = fz["dft_vs_exp"] if "DFT" in fz["shown_model"] else fz["opt_vs_exp"]
    fzs_d = fz["dft_vs_edac"] if "DFT" in fz["shown_model"] else fz["opt_vs_edac"]
    ax = fig.add_axes([xs[0], ys[2], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_sim_s2"]), "gray", -1.0, 1.0, f"(i) Korringa S-2 ({s2i['n_atoms']} at., l={s2i['l_max']})\n[σ=1.5°, Exp={tk['s2_vs_exp_ag']['r']:+.3f}, EDAC={tk['s2_vs_edac']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[1], ys[2], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_sim_s6"]), "gray", -1.0, 1.0, f"(j) Korringa S-6 ({s6i['n_atoms']} at., l={s6i['l_max']})\n[σ=1.5°, Exp={tk['s6_vs_exp_pa']['r']:+.3f}, EDAC={tk['s6_vs_edac']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[2], ys[2], w_p, h_p], projection="polar")
    _plot_polar_lin(ax, th_f, ph_f, m._chi_display_norm(mp["f_sim"]), "RdBu_r", -1.0, 1.0, f"(k) Korringa {fz['shown_model']} ({fzi['n_atoms']} at., l={fzi['l_max']})\n[σ=1.0°, Exp={fzs_e['r']:+.3f}, EDAC={fzs_d['r']:+.3f}]", 78.0, (30.0, 54.0, 70.0))

    # Colorbars placed cleanly between polar col 3 and right 1D column
    cax_t = fig.add_axes([0.648, 0.420, 0.009, 0.350])
    cbt = fig.colorbar(pcm_t, cax=cax_t); cbt.set_label("Taskin χ", fontsize=7.2, labelpad=2.0)
    cax_f = fig.add_axes([0.648, 0.070, 0.009, 0.270])
    cbf = fig.colorbar(pcm_f, cax=cax_f); cbf.set_label("Frezza χ", fontsize=7.2, labelpad=2.0)

    # Right column: (d) Before -> After -> Paper EDAC bar chart, (h) Taskin [110] polar cut, (l) Frezza peak polar cut
    rx, rw = 0.742, 0.232
    ax_d = fig.add_axes([rx, ys[0] + 0.015, rw, h_p - 0.025])
    cats = ["Taskin\nAG (S-2)", "Taskin\nPA (S-6)", "Frezza\nSn 3d"]
    old_v = [tk["old_ag_r"], tk["old_pa_r"], fz["old_opt_r"]]
    new_v = [tk["s2_vs_exp_ag"]["r"], tk["s6_vs_exp_pa"]["r"], fzs_e["r"]]
    edac_v = [tk["edac_s2_vs_exp_ag"]["r"], tk["edac_s6_vs_exp_pa"]["r"], fz["edac_vs_exp"]["r"]]
    xi = np.arange(3); bw = 0.25
    ax_d.bar(xi - bw, old_v, width=bw, color="#94a3b8", label="Old (small/tan θ/2)")
    ax_d.bar(xi, new_v, width=bw, color="#2563eb", label="New FmmOctree+Cone")
    ax_d.bar(xi + bw, edac_v, width=bw, color="#0f766e", label="Paper EDAC vs Exp")
    ax_d.axhline(0.0, color="#64748b", lw=0.7)
    ax_d.set_xticks(xi); ax_d.set_xticklabels(cats, fontsize=7.6)
    ax_d.set_ylim(-0.05, 1.02)
    ax_d.set_ylabel("Pearson r vs. Experiment", fontsize=8.2)
    ax_d.set_title("(d) Old vs. New FmmOctree vs. Paper EDAC", fontweight="bold", fontsize=8.8, pad=6)
    ax_d.legend(fontsize=6.0, loc="upper right", frameon=True, framealpha=0.92)
    ax_d.grid(axis="y", alpha=0.22)

    ax_h = fig.add_axes([rx, ys[1] + 0.015, rw, h_p - 0.025])
    sl = slice(8, 77)
    te = m._chi_display_norm(mp["t_exp_ag"])[sl, 0]
    td = m._chi_display_norm(mp["t_edac_s2"])[sl, 0]
    ts = m._chi_display_norm(mp["t_sim_s2"])[sl, 0]
    ax_h.plot(th_t[sl], te, "-", color="#0f172a", lw=1.6, label="Exp Fig. 8(e)")
    ax_h.plot(th_t[sl], td, "--", color="#0f766e", lw=1.4, label=f"EDAC 8(i) (r={tk['edac_s2_vs_exp_ag']['r']:+.2f})")
    ax_h.plot(th_t[sl], ts, "-", color="#2563eb", lw=1.5, label=f"Korringa S-2 ({tk['s2_vs_exp_ag']['r']:+.2f})")
    ax_h.axhline(0.0, color="#94a3b8", ls=":", lw=0.7)
    ax_h.set_xlim(8, 76)
    ax_h.set_xlabel("Polar angle θ (°) along [110]", fontsize=8.0)
    ax_h.set_ylabel("Norm. χ(θ)", fontsize=8.0)
    ax_h.set_title("(h) Taskin [110] Polar Cut (S-2)", fontweight="bold", fontsize=8.8, pad=6)
    ax_h.legend(fontsize=6.0, loc="upper right", frameon=True, framealpha=0.92)
    ax_h.grid(alpha=0.22)

    ax_l = fig.add_axes([rx, ys[2] + 0.015, rw, h_p - 0.025])
    # Pick azimuth inside orange Exp sector with strongest 54 deg forward-focusing peak
    exp_d = m._chi_display_norm(mp["f_exp"])
    cand_ph = [p for p in range(360) if (p >= 275 or p <= 20) and np.isfinite(exp_d[52:57, p]).any()]
    best_p = max(cand_ph, key=lambda p: float(np.nanmean(exp_d[51:58, p])))
    slf = slice(10, 75)
    fe = exp_d[slf, best_p]
    fd = m._chi_display_norm(mp["f_edac"])[slf, best_p]
    fs = m._chi_display_norm(mp["f_sim"])[slf, best_p]
    ax_l.plot(th_f[slf], fe, "-", color="#0f172a", lw=1.5, label=f"Exp 3(b) (φ={best_p}°)")
    ax_l.plot(th_f[slf], fd, "--", color="#0f766e", lw=1.35, label="EDAC 3(b) (aligned)")
    ax_l.plot(th_f[slf], fs, "-", color="#dc2626", lw=1.5, label="Korringa (1.0° cone)")
    ax_l.axvline(54.0, color="#7c3aed", ls=":", lw=1.0, alpha=0.8)
    ax_l.axvline(70.0, color="#16a34a", ls=":", lw=1.0, alpha=0.8)
    ax_l.axhline(0.0, color="#94a3b8", ls=":", lw=0.7)
    ax_l.set_xlim(10, 74)
    ax_l.set_xlabel("Polar angle θ (°)", fontsize=8.0)
    ax_l.set_ylabel("Norm. χ(θ)", fontsize=8.0)
    ax_l.set_title("(l) Frezza Sn 3d Cut (54° & 70° FF peaks)", fontweight="bold", fontsize=8.8, pad=6)
    ax_l.legend(fontsize=6.0, loc="upper left", frameon=True, framealpha=0.92)
    ax_l.grid(alpha=0.22)

    for p in (OUT_DIR / "fig_taskin_frezza_fmm_grounded.png", ART_DIR / "fig_taskin_frezza_fmm_grounded.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_taskin_frezza_fmm_grounded.png'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    if args.replot:
        d = json.loads((OUT_DIR / "taskin_frezza_fmm_grounded.json").read_text(encoding="utf-8"))
        plot_grounded(d)
    else:
        run_all()


if __name__ == "__main__":
    main()
