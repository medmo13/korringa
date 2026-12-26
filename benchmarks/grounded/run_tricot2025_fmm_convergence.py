#!/usr/bin/env python3
"""Large-Cluster FmmOctree Convergence Study for Tricot et al. (2025) tBLG (R = 13 -> 25 A).

Sweeps R in {13.0, 15.0, 17.0, 20.0, 25.0} A (up to N = 2,269 atoms, ~2.9 TiB dense MI FP64)
using Korringa's GPU FmmOctree propagator (theta-parity + reciprocal {+d,-d} symmetry) with
fgmres_p3_ord2 (enable_reflection_symmetry=True, FmmConfig(precision="mixed")) across all four
Tricot et al. (2025) observables (fixed d_z = 3.46 A, THLUM = -45 deg, V_0 = 12.5 eV, dV = 0,
natural Hedin-Lundqvist IMFP, zero LOESS / zero ring subtraction):
  1. 638.6 eV Bernal AB BLG (4 emitters, l_max = 13, 1 x 2 deg)
  2. 638.6 eV ABA Trilayer AB + carbon buffer layer (6 emitters, l_max = 13, 1 x 2 deg)
  3. 100 eV 30 deg dodecagonal QC (bottom layer + exact C6 ring, l_max = 8, 2 x 4 deg)
  4. 50-250 eV Normal-Emission PhD (26 energies, 8 eV step, exact Eq. 1 res.chi, l_max = 8)

Usage:
  python3 benchmarks/grounded/run_tricot2025_fmm_convergence.py
  python3 benchmarks/grounded/run_tricot2025_fmm_convergence.py --replot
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
_RVE_DIR = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/manuscript/scripts")

for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR), str(_RVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kg
from delima2020_published_ref import si_rfactor
import run_boss_mlip_modern_3papers as m

OUT_DIR = _SCRIPT_DIR / "final_v050"
ART_DIR = Path(_ART)
DATA_BLG_TXT = Path(_EXT + "research_differentiable_ms/experiments/data/blg_razado2018_fig6.txt")
RADII_A = (13.0, 15.0, 17.0, 20.0, 25.0)
DZ_REF_A = 3.46
LT_DEG, LP_DEG = 45.0, 180.0  # Exact MsSpec THLUM = -45 deg lab-frame unpolarized source


def _fmm_configs(
    l_max: int,
    *,
    compute_i0: bool = False,
    light_theta_deg: float = LT_DEG,
    light_phi_deg: float = LP_DEG,
    imfp_override_A: float = -1.0,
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
        tol=1e-3, thermal_tmatrix=True, compute_I0_direct=compute_i0,
        enable_reflection_symmetry=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="unpolarized", light_theta_deg=light_theta_deg, light_phi_deg=light_phi_deg,
        fixed_crystal=False, apply_snell_jacobian=False, device="cuda",
    )
    return pot, prop, fmm, solv, post


def _dense_mi_gib(n_atoms: int, l_max: int) -> float:
    dim = n_atoms * (l_max + 1) ** 2
    return float(dim * dim * 16 / (1024.0 ** 3))


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    vm = np.isfinite(a) & np.isfinite(b)
    if not np.any(vm):
        return float("nan")
    den = float(np.linalg.norm(b[vm]))
    return float(np.linalg.norm(a[vm] - b[vm]) / max(den, 1e-30))


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    vm = np.isfinite(x) & np.isfinite(y)
    if np.sum(vm) < 3:
        return float("nan")
    xm = x[vm] - np.mean(x[vm])
    ym = y[vm] - np.mean(y[vm])
    den = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    return float(np.dot(xm, ym) / den) if den > 1e-24 else float("nan")


def _norm_chi_pos(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    mu = float(np.nanmean(a))
    return (a - mu) / mu if abs(mu) > 1e-30 else np.zeros_like(a)


def _run_razado_exp_fmm(radius_A: float) -> tuple[np.ndarray, dict[str, Any]]:
    raw = np.loadtxt(DATA_BLG_TXT)
    az_exp = raw[:, 0]
    y_raw = raw[:, 1:]  # 5 polar traces: [37.5, 32.7, 26.7, 20.2, 12.2] deg
    polars = np.array([37.5, 32.7, 26.7, 20.2, 12.2], dtype=np.float64)
    ek, v0, lam_A, d_layer = 326.1, 16.5, 7.0, 3.48
    l_max = 10

    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_shift = (a1 + a2) / 3.0
    n_rng = int(math.ceil(radius_A / a)) + 3
    phi_per = np.arange(0.0, 120.0, 2.0, dtype=np.float64)
    th_flat = np.repeat(polars, phi_per.size)
    ph_flat = np.tile(phi_per, polars.size)

    pot, prop, fmm, solv, post = _fmm_configs(
        l_max, light_theta_deg=55.0, light_phi_deg=180.0, imfp_override_A=lam_A,
    )
    p_ab = np.zeros((polars.size, phi_per.size), dtype=np.float64)
    n_max, vram_max, dt_tot, prop_used, meth_used, max_res = 0, 0.0, 0.0, "", "", 0.0

    for lay in ("top", "bot"):
        z_t = 0.0 if lay == "top" else -d_layer
        z_surf_rel = 0.0 if lay == "top" else d_layer
        for sub in ("A", "B"):
            em_xy = np.zeros(3) if sub == "A" else (b_shift if lay == "top" else -b_shift)
            kept: list[np.ndarray] = []
            for n1 in range(-n_rng, n_rng + 1):
                for n2 in range(-n_rng, n_rng + 1):
                    rc = n1 * a1 + n2 * a2
                    for p in (
                        rc,
                        rc + b_shift,
                        rc + np.array([0.0, 0.0, -d_layer]),
                        rc - b_shift + np.array([0.0, 0.0, -d_layer]),
                    ):
                        rel = p - np.array([em_xy[0], em_xy[1], z_t])
                        if math.hypot(rel[0], rel[1]) <= radius_A:
                            kept.append(rel)
            pos = np.asarray(kept, dtype=np.float64)
            n_max = max(n_max, int(pos.shape[0]))
            em_idx = int(np.argmin(np.linalg.norm(pos, axis=1)))
            if em_idx != 0:
                pos[[0, em_idx]] = pos[[em_idx, 0]]
            cl = kg.Cluster(
                pos, ["C"] * pos.shape[0], emitter_index=0, l_max=l_max,
                z_surf=z_surf_rel, V0_eV=v0, temperature_K=300.0, core_level="1s",
            )
            for sp in cl.species:
                sp.debye_temp_K = 1050.0
            t0 = time.perf_counter()
            res = kg.Simulation(
                cl, potential_config=pot, propagator_config=prop,
                fmm_config=fmm, solver_config=solv, post_config=post,
            ).run([ek], th_flat, ph_flat)
            dt_tot += time.perf_counter() - t0
            p_ab += np.asarray(res.intensity, dtype=np.float64).reshape(polars.size, phi_per.size)
            vram_max = max(vram_max, float(res.gpu_vram_mib))
            max_res = max(max_res, float(res.final_rel_residual))
            prop_used, meth_used = str(res.propagator_used), str(res.method_used)
            del res, cl
            gc.collect()

    # 60 deg AB + BA twin average (matches 60 deg periodicity in Razado-Colambo 2018 Fig. 6)
    p_tot = 0.5 * (p_ab + np.roll(p_ab, phi_per.size // 2, axis=1))

    def _r_fit_linear(m_arr: np.ndarray, y_arr: np.ndarray) -> float:
        A = np.stack([m_arr, np.ones_like(m_arr)], axis=1)
        coef, *_ = np.linalg.lstsq(A, y_arr, rcond=None)
        resid = A @ coef - y_arr
        den = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        return float(np.dot(resid, resid) / den) if den > 1e-30 else float("nan")

    b_rfit, b_phi0, b_mir, b_r5, b_rs = float("inf"), 0.0, 1.0, float("nan"), []
    for mir in (1.0, -1.0):
        for phi0 in np.arange(0.0, 120.0, 0.5):
            psi = (mir * (az_exp - phi0)) % 120.0
            rfits, rs = [], []
            for k in range(polars.size):
                ck = np.interp(psi, phi_per, p_tot[k], period=120.0)
                rfits.append(_r_fit_linear(ck, y_raw[:, k]))
                rs.append(_pearson_r(ck, y_raw[:, k]))
            rm = float(np.mean(rfits))
            if rm < b_rfit:
                b_rfit, b_phi0, b_mir = rm, float(phi0), mir
                b_r5 = float(np.mean(rs))
                b_rs = [float(x) for x in rs]

    psi_opt = (b_mir * (az_exp - b_phi0)) % 120.0
    c37 = np.interp(psi_opt, phi_per, p_tot[0], period=120.0)
    A0 = np.stack([c37, np.ones_like(c37)], axis=1)
    a0, b0 = np.linalg.lstsq(A0, y_raw[:, 0], rcond=None)[0]
    y_cal0 = (y_raw[:, 0] - b0) / a0 if abs(a0) > 1e-30 else y_raw[:, 0]
    chi_e = _norm_chi_pos(y_cal0)
    chi_c = _norm_chi_pos(c37)

    info = {
        "radius_A": radius_A,
        "n_atoms": n_max,
        "dense_mi_fp64_gib": round(_dense_mi_gib(n_max, l_max), 1),
        "wall_s": round(dt_tot, 2),
        "gpu_vram_mib": round(vram_max, 1),
        "propagator_used": prop_used,
        "method_used": meth_used,
        "max_rel_residual": max_res,
        "phi0_deg": b_phi0,
        "mirror": b_mir,
        "r_37p5": round(float(b_rs[0]), 4),
        "r_5polar": round(b_r5, 4),
        "r_per_polar": [round(float(x), 4) for x in b_rs],
        "r_fit_5polar": round(b_rfit, 4),
        "chi_37p5_curve": [round(float(v), 5) for v in chi_c],
        "az_exp": [round(float(v), 3) for v in az_exp],
        "chi_exp_37p5": [round(float(v), 5) for v in chi_e],
    }
    return p_tot, info


def _run_ab_fmm(radius_A: float) -> tuple[np.ndarray, dict[str, Any]]:
    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0
    n_rng = int(math.ceil(radius_A / a)) + 3
    th_src = np.arange(0.0, 60.5, 1.0)
    ph_w = np.arange(0.0, 120.0, 2.0)
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    pot, prop, fmm, solv, post = _fmm_configs(13)

    ig_tot = np.zeros((th_src.size, ph_w.size), dtype=np.float64)
    n_max, vram_max, dt_tot, prop_used, meth_used, max_res = 0, 0.0, 0.0, "", "", 0.0
    for lyr, sub_off in (("bottom", np.zeros(3)), ("bottom", b_cc), ("top", np.zeros(3)), ("top", b_cc)):
        pts: list[list[float]] = []
        em_shift = sub_off if lyr == "bottom" else (b_cc + sub_off)
        for i in range(-n_rng, n_rng + 1):
            for j in range(-n_rng, n_rng + 1):
                base = i * a1 + j * a2
                for sv in (np.zeros(3), b_cc):
                    pb = base + sv - em_shift
                    if math.hypot(pb[0], pb[1]) <= radius_A:
                        pts.append([float(pb[0]), float(pb[1]), 0.0 if lyr == "bottom" else -DZ_REF_A])
                    pt = base + sv + b_cc - em_shift
                    if math.hypot(pt[0], pt[1]) <= radius_A:
                        pts.append([float(pt[0]), float(pt[1]), DZ_REF_A if lyr == "bottom" else 0.0])
        pos = np.asarray(pts, dtype=np.float64)
        n_max = max(n_max, int(pos.shape[0]))
        em = int(np.argmin(np.linalg.norm(pos, axis=1)))
        if em != 0:
            pos[[0, em]] = pos[[em, 0]]
        cl = kg.Cluster(
            pos, ["C"] * pos.shape[0], emitter_index=0, l_max=13,
            z_surf=float(np.max(pos[:, 2])) + 1.0, V0_eV=12.5, temperature_K=300.0, core_level="1s",
        )
        for sp in cl.species:
            sp.debye_temp_K = 1050.0
        t0 = time.perf_counter()
        res = kg.Simulation(cl, potential_config=pot, propagator_config=prop, fmm_config=fmm, solver_config=solv, post_config=post).run(
            [638.6], tg.ravel(), pg.ravel()
        )
        dt_tot += time.perf_counter() - t0
        ig_tot += np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
        vram_max = max(vram_max, float(res.gpu_vram_mib))
        max_res = max(max_res, float(res.final_rel_residual))
        prop_used, meth_used = str(res.propagator_used), str(res.method_used)
        del res, cl
        gc.collect()

    full = np.tile(ig_tot, (1, 3))
    phs = np.linspace(0.0, 360.0, full.shape[1], endpoint=False)
    ig_1 = gaussian_filter(m._wrap_interp(th_src, phs, full)(np.stack([TG, PG], axis=-1)), sigma=(0.45, 0.45), mode=("reflect", "wrap"))
    return ig_1, {
        "radius_A": radius_A, "n_atoms": n_max, "dense_mi_fp64_gib": round(_dense_mi_gib(n_max, 13), 1),
        "wall_s": round(dt_tot, 2), "gpu_vram_mib": round(vram_max, 1),
        "propagator_used": prop_used, "method_used": meth_used, "max_rel_residual": max_res,
    }


def _run_trilayer_fmm(radius_A: float) -> tuple[np.ndarray, dict[str, Any]]:
    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0
    n_rng = int(math.ceil(radius_A / a)) + 3
    th_src = np.arange(0.0, 60.5, 1.0)
    ph_w = np.arange(0.0, 120.0, 2.0)
    tg, pg = np.meshgrid(th_src, ph_w, indexing="ij")
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    pot, prop, fmm, solv, post = _fmm_configs(13)

    layer_defs = ((0.0, 1.0), (DZ_REF_A, 0.0), (2.0 * DZ_REF_A, 1.0))
    ig_all = np.zeros((th_src.size, ph_w.size), dtype=np.float64)
    n_max, vram_max, dt_tot, prop_used, meth_used, max_res = 0, 0.0, 0.0, "", "", 0.0
    for l_z, l_sh in layer_defs:
        for sub_off in (np.zeros(3), b_cc):
            em_xy = l_sh * b_cc + sub_off
            pts: list[list[float]] = []
            for lz2, lsh2 in layer_defs:
                for i in range(-n_rng, n_rng + 1):
                    for j in range(-n_rng, n_rng + 1):
                        base = i * a1 + j * a2
                        for sv in (np.zeros(3), b_cc):
                            p = base + sv + lsh2 * b_cc - em_xy
                            if math.hypot(p[0], p[1]) <= radius_A:
                                pts.append([float(p[0]), float(p[1]), lz2 - l_z])
            pos = np.asarray(pts, dtype=np.float64)
            n_max = max(n_max, int(pos.shape[0]))
            em = int(np.argmin(np.linalg.norm(pos, axis=1)))
            if em != 0:
                pos[[0, em]] = pos[[em, 0]]
            cl = kg.Cluster(
                pos, ["C"] * pos.shape[0], emitter_index=0, l_max=13,
                z_surf=float(np.max(pos[:, 2])) + 1.0, V0_eV=12.5, temperature_K=300.0, core_level="1s",
            )
            for sp in cl.species:
                sp.debye_temp_K = 1050.0
            t0 = time.perf_counter()
            res = kg.Simulation(cl, potential_config=pot, propagator_config=prop, fmm_config=fmm, solver_config=solv, post_config=post).run(
                [638.6], tg.ravel(), pg.ravel()
            )
            dt_tot += time.perf_counter() - t0
            ig_all += np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
            vram_max = max(vram_max, float(res.gpu_vram_mib))
            max_res = max(max_res, float(res.final_rel_residual))
            prop_used, meth_used = str(res.propagator_used), str(res.method_used)
            del res, cl
            gc.collect()

    full = np.tile(ig_all, (1, 3))
    phs = np.linspace(0.0, 360.0, full.shape[1], endpoint=False)
    ig_1 = gaussian_filter(m._wrap_interp(th_src, phs, full)(np.stack([TG, PG], axis=-1)), sigma=(0.45, 0.45), mode=("reflect", "wrap"))
    return ig_1, {
        "radius_A": radius_A, "n_atoms": n_max, "dense_mi_fp64_gib": round(_dense_mi_gib(n_max, 13), 1),
        "wall_s": round(dt_tot, 2), "gpu_vram_mib": round(vram_max, 1),
        "propagator_used": prop_used, "method_used": meth_used, "max_rel_residual": max_res,
    }


def _run_qc_fmm(radius_A: float) -> tuple[np.ndarray, dict[str, Any]]:
    bot, top = m._build_qc_30_cluster(dz_A=DZ_REF_A, radius_A=radius_A)
    em_b = int(np.argmin(np.linalg.norm(bot[:, :2], axis=1)))
    pos = np.vstack([bot - bot[em_b], top - bot[em_b]])
    em = int(np.argmin(np.linalg.norm(pos, axis=1)))
    if em != 0:
        pos[[0, em]] = pos[[em, 0]]
    n_at = int(pos.shape[0])
    th_q = np.arange(0.0, 60.5, 2.0)
    ph_q = np.arange(0.0, 360.0, 4.0)
    tgq, pgq = np.meshgrid(th_q, ph_q, indexing="ij")
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    pot, prop, fmm, solv, post = _fmm_configs(8)

    cl = kg.Cluster(
        pos, ["C"] * n_at, emitter_index=0, l_max=8,
        z_surf=float(np.max(pos[:, 2])) + 1.0, V0_eV=12.5, temperature_K=300.0, core_level="1s",
    )
    for sp in cl.species:
        sp.debye_temp_K = 1050.0
    t0 = time.perf_counter()
    res = kg.Simulation(cl, potential_config=pot, propagator_config=prop, fmm_config=fmm, solver_config=solv, post_config=post).run(
        [100.0], tgq.ravel(), pgq.ravel()
    )
    dt = time.perf_counter() - t0
    ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_q.size, ph_q.size)
    raw = m._wrap_interp(th_q, ph_q, ig)(np.stack([TG, PG], axis=-1))
    c6 = sum(np.roll(raw, sh, axis=1) for sh in (0, 60, 120, 180, 240, 300)) / 6.0
    info = {
        "radius_A": radius_A, "n_atoms": n_at, "dense_mi_fp64_gib": round(_dense_mi_gib(n_at, 8), 1),
        "wall_s": round(dt, 2), "gpu_vram_mib": round(float(res.gpu_vram_mib), 1),
        "propagator_used": str(res.propagator_used), "method_used": str(res.method_used),
        "iterations": int(res.iterations), "rel_residual": float(res.final_rel_residual),
    }
    del res, cl
    gc.collect()
    return c6, info


def _run_phd_fmm(radius_A: float, ek_grid: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    pos, syms, em_idx = m._build_blg_cluster(
        DZ_REF_A, shift_frac=0.0, twist_deg=0.0, radius_A=radius_A, emitter_layer="top", l_max=8
    )
    n_at = int(pos.shape[0])
    pot, prop, fmm, solv, post = _fmm_configs(8, compute_i0=True)
    cl = kg.Cluster(
        pos, syms, emitter_index=em_idx, l_max=8,
        z_surf=1.0, V0_eV=12.5, temperature_K=300.0, core_level="1s",
    )
    for sp in cl.species:
        sp.debye_temp_K = 1050.0
    t0 = time.perf_counter()
    res = kg.Simulation(cl, potential_config=pot, propagator_config=prop, fmm_config=fmm, solver_config=solv, post_config=post).run(
        ek_grid.tolist(), [0.0], [0.0]
    )
    dt = time.perf_counter() - t0
    chi = np.asarray(res.chi, dtype=np.float64).ravel()
    info = {
        "radius_A": radius_A, "n_atoms": n_at, "dense_mi_fp64_gib": round(_dense_mi_gib(n_at, 8), 1),
        "wall_s": round(dt, 2), "gpu_vram_mib": round(float(res.gpu_vram_mib), 1),
        "propagator_used": str(res.propagator_used), "method_used": str(res.method_used),
        "rel_residual": float(res.final_rel_residual),
    }
    del res, cl
    gc.collect()
    return chi, info


def run_sweep() -> dict[str, Any]:
    print("=== Tricot 2025 Large-Cluster FmmOctree Convergence Sweep (R = 13 -> 25 A) ===", flush=True)
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    im3 = np.asarray(Image.open(m.BIB_FIGS / "tricot_p3-03.png").convert("RGB"))
    im6 = np.asarray(Image.open(m.BIB_FIGS / "tricot_p6-07.png").convert("RGB"))
    exp_1a = m._sample_viridis_linear_theta(im3, 315.0, 536.5, 178.5, th_f, ph_f)
    ms_1c = m._sample_viridis_linear_theta(im3, 315.5, 1030.0, 177.5, th_f, ph_f)
    ms_5e = m._sample_viridis_linear_theta(im6, 878.0, 943.5, 146.0, th_f, ph_f)
    ek_phd = np.arange(50.0, 250.1, 8.0)  # 26 pts across 50-250 eV
    _, chi_ref_phd = m._digitize_tricot_fig7a(ek_phd)
    idx_62 = int(np.argmin(np.abs(ek_phd - 62.0)))
    idx_78 = int(np.argmin(np.abs(ek_phd - 78.0)))

    ab_maps, tri_maps, qc_maps, phd_curves, raz_maps = {}, {}, {}, {}, {}
    out: dict[str, Any] = {
        "radii_A": list(RADII_A),
        "dz_ref_A": DZ_REF_A,
        "ek_phd": ek_phd.tolist(),
        "chi_fig7a_ref": chi_ref_phd.tolist(),
        "ab": [], "trilayer": [], "qc30": [], "phd": [], "razado": [],
    }

    for R in RADII_A:
        print(f"\n--- R = {R:.1f} A ---", flush=True)
        ig_ab, inf_ab = _run_ab_fmm(R)
        sc_1c = m._score_raw_maps(th_f, ig_ab, ms_1c, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
        sc_1a = m._score_raw_maps(th_f, ig_ab, exp_1a, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
        sc_17 = m._score_raw_maps(th_f, ig_ab, exp_1a, th_min=16.0, th_max=19.0, allow_rot=True, rot_step=1)
        ig_ab_al = np.roll(ig_ab, int(round(sc_1c["rot_deg"])), axis=1)
        ab_maps[R] = ig_ab_al
        inf_ab.update({"r_vs_1c": round(sc_1c["r"], 4), "r_vs_1a": round(sc_1a["r"], 4), "r_17p6_vs_1a": round(sc_17["r"], 4)})
        out["ab"].append(inf_ab)
        print(f"  AB       (N={inf_ab['n_atoms']:4d}, dense={inf_ab['dense_mi_fp64_gib']:6.1f} GiB): r(1c)={sc_1c['r']:+.4f} r(1a)={sc_1a['r']:+.4f} r(17.6°)={sc_17['r']:+.4f} | {inf_ab['wall_s']:5.1f}s, {inf_ab['gpu_vram_mib']:.0f} MiB", flush=True)

        ig_tri, inf_tri = _run_trilayer_fmm(R)
        sc_t1a = m._score_raw_maps(th_f, ig_tri, exp_1a, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
        sc_t17 = m._score_raw_maps(th_f, ig_tri, exp_1a, th_min=16.0, th_max=19.0, allow_rot=True, rot_step=1)
        ig_tri_al = np.roll(ig_tri, int(round(sc_t1a["rot_deg"])), axis=1)
        tri_maps[R] = ig_tri_al
        c17_e = np.nanmean(exp_1a[16:19], axis=0)
        vm17 = np.isfinite(c17_e)
        r_c17 = float(np.corrcoef(np.mean(ig_tri_al[16:19], axis=0)[vm17], c17_e[vm17])[0, 1])
        inf_tri.update({"r_vs_1a": round(sc_t1a["r"], 4), "r_17p6_vs_1a": round(sc_t17["r"], 4), "cut_17p6_r": round(r_c17, 4)})
        out["trilayer"].append(inf_tri)
        print(f"  Trilayer (N={inf_tri['n_atoms']:4d}, dense={inf_tri['dense_mi_fp64_gib']:6.1f} GiB): r(1a)={sc_t1a['r']:+.4f} r(17.6°)={sc_t17['r']:+.4f} cut={r_c17:+.4f} | {inf_tri['wall_s']:5.1f}s, {inf_tri['gpu_vram_mib']:.0f} MiB", flush=True)

        ig_qc, inf_qc = _run_qc_fmm(R)
        sc_qc = m._score_raw_maps(th_f, ig_qc, ms_5e, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
        ig_qc_al = np.roll(ig_qc, int(round(sc_qc["rot_deg"])), axis=1)
        qc_maps[R] = ig_qc_al
        inf_qc.update({"r_vs_5e": round(sc_qc["r"], 4)})
        out["qc30"].append(inf_qc)
        print(f"  30° QC   (N={inf_qc['n_atoms']:4d}, dense={inf_qc['dense_mi_fp64_gib']:6.1f} GiB): r(5e)={sc_qc['r']:+.4f} | {inf_qc['wall_s']:5.1f}s, {inf_qc['gpu_vram_mib']:.0f} MiB, res={inf_qc['rel_residual']:.2e}", flush=True)

        chi_p, inf_p = _run_phd_fmm(R, ek_phd)
        rsi_p, _ = si_rfactor(chi_p, chi_ref_phd)
        r_p = float(np.corrcoef(chi_p, chi_ref_phd)[0, 1])
        phd_curves[R] = chi_p
        inf_p.update({
            "r_vs_7a": round(r_p, 4), "rsi_vs_7a": round(float(rsi_p), 4),
            "chi_62eV": round(float(chi_p[idx_62]), 4), "chi_78eV": round(float(chi_p[idx_78]), 4),
            "chi_curve": [round(float(v), 5) for v in chi_p],
        })
        out["phd"].append(inf_p)
        print(f"  PhD      (N={inf_p['n_atoms']:4d}, dense={inf_p['dense_mi_fp64_gib']:6.1f} GiB): r(7a)={r_p:+.4f} R_SI={rsi_p:.4f} chi62={chi_p[idx_62]:+.3f} chi78={chi_p[idx_78]:+.3f} | {inf_p['wall_s']:5.1f}s, {inf_p['gpu_vram_mib']:.0f} MiB", flush=True)

        p_raz, inf_raz = _run_razado_exp_fmm(R)
        raz_maps[R] = p_raz
        if "az_exp" not in out:
            out["az_exp"] = inf_raz.pop("az_exp")
            out["chi_exp_37p5"] = inf_raz.pop("chi_exp_37p5")
        else:
            inf_raz.pop("az_exp")
            inf_raz.pop("chi_exp_37p5")
        out["razado"].append(inf_raz)
        print(f"  Razado18 (N={inf_raz['n_atoms']:4d}, dense={inf_raz['dense_mi_fp64_gib']:6.1f} GiB): r(37.5°)={inf_raz['r_37p5']:+.4f} r(5pol)={inf_raz['r_5polar']:+.4f} R_fit={inf_raz['r_fit_5polar']:.4f} | {inf_raz['wall_s']:5.1f}s, {inf_raz['gpu_vram_mib']:.0f} MiB", flush=True)

    # Self-convergence relative to largest radius R_max = 25.0 A
    r_max = RADII_A[-1]
    for i, R in enumerate(RADII_A):
        out["ab"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(ab_maps[R], ab_maps[r_max]), 3)
        out["trilayer"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(tri_maps[R], tri_maps[r_max]), 3)
        out["qc30"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(qc_maps[R], qc_maps[r_max]), 3)
        out["phd"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(phd_curves[R], phd_curves[r_max]), 3)
        out["razado"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(raz_maps[R], raz_maps[r_max]), 3)

    np.savez_compressed(
        OUT_DIR / "tricot2025_fmm_conv_maps.npz",
        th_f=th_f, ph_f=ph_f,
        exp_1a=exp_1a, ms_1c=ms_1c, ms_5e=ms_5e,
        ab_25=ab_maps[r_max], tri_25=tri_maps[r_max], qc_25=qc_maps[r_max],
    )
    (OUT_DIR / "tricot2025_fmm_convergence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_convergence(out)
    return out


def add_razado_and_replot() -> dict[str, Any]:
    print("=== Adding Real Experiment Razado-Colambo (2018) BLG/SiC(0001) FmmOctree Sweep (R = 13 -> 25 A) ===", flush=True)
    json_path = OUT_DIR / "tricot2025_fmm_convergence.json"
    npz_path = OUT_DIR / "tricot2025_fmm_conv_maps.npz"
    out = json.loads(json_path.read_text(encoding="utf-8"))
    mp = dict(np.load(npz_path))
    th_f, ph_f = mp["th_f"], mp["ph_f"]

    # Ensure digitized paper/exp maps are saved into the convergence NPZ for self-contained --replot
    im3 = np.asarray(Image.open(m.BIB_FIGS / "tricot_p3-03.png").convert("RGB"))
    im6 = np.asarray(Image.open(m.BIB_FIGS / "tricot_p6-07.png").convert("RGB"))
    mp["exp_1a"] = m._sample_viridis_linear_theta(im3, 315.0, 536.5, 178.5, th_f, ph_f)
    mp["ms_1c"] = m._sample_viridis_linear_theta(im3, 315.5, 1030.0, 177.5, th_f, ph_f)
    mp["ms_5e"] = m._sample_viridis_linear_theta(im6, 878.0, 943.5, 146.0, th_f, ph_f)

    raz_maps: dict[float, np.ndarray] = {}
    out["razado"] = []
    out.pop("az_exp", None)
    out.pop("chi_exp_37p5", None)
    for R in [float(x) for x in out["radii_A"]]:
        p_raz, inf_raz = _run_razado_exp_fmm(R)
        raz_maps[R] = p_raz
        if "az_exp" not in out:
            out["az_exp"] = inf_raz.pop("az_exp")
            out["chi_exp_37p5"] = inf_raz.pop("chi_exp_37p5")
        else:
            inf_raz.pop("az_exp")
            inf_raz.pop("chi_exp_37p5")
        out["razado"].append(inf_raz)
        print(f"  Razado18 R={R:4.1f} A (N={inf_raz['n_atoms']:4d}, dense={inf_raz['dense_mi_fp64_gib']:6.1f} GiB): r(37.5°)={inf_raz['r_37p5']:+.4f} r(5pol)={inf_raz['r_5polar']:+.4f} R_fit={inf_raz['r_fit_5polar']:.4f} | {inf_raz['wall_s']:5.1f}s, {inf_raz['gpu_vram_mib']:.0f} MiB", flush=True)

    r_max = float(out["radii_A"][-1])
    for i, R in enumerate([float(x) for x in out["radii_A"]]):
        out["razado"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(raz_maps[R], raz_maps[r_max]), 3)

    np.savez_compressed(npz_path, **mp)
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_convergence(out)
    return out


def plot_convergence(d: dict[str, Any]) -> None:
    mp = np.load(OUT_DIR / "tricot2025_fmm_conv_maps.npz")
    th_f, ph_f = mp["th_f"], mp["ph_f"]
    R_arr = np.asarray(d["radii_A"], dtype=np.float64)
    has_raz = "razado" in d and len(d["razado"]) == len(R_arr)

    exp_1a = mp["exp_1a"]
    ms_1c = mp["ms_1c"]
    ms_5e = mp["ms_5e"]
    ab_25 = mp["ab_25"]
    tri_25 = mp["tri_25"]
    qc_25 = mp["qc_25"]

    fig = plt.figure(figsize=(17.6, 12.8), dpi=200)
    fig.suptitle(
        f"Tricot et al. (2025) & Razado-Colambo (2018) BLG — Experiment vs. GPU FmmOctree Convergence (R = 13 → 25 Å, up to {d['trilayer'][-1]['n_atoms']:,} Atoms)",
        fontsize=13.0, fontweight="bold", y=0.978,
    )

    # Row 1: (a) Correlation r vs R, (b) Self-convergence rel_L2 vs 25 A, (c) VRAM & Dense-MI scaling
    y1, h1, w1 = 0.728, 0.200, 0.258
    ax_a = fig.add_axes([0.055, y1, w1, h1])
    if has_raz:
        ax_a.plot(R_arr, [x["r_37p5"] for x in d["razado"]], "-P", color="#111827", lw=2.1, ms=5.8, label="Razado18 Exp (326 eV, 37.5°)")
        ax_a.plot(R_arr, [x["r_5polar"] for x in d["razado"]], "--P", color="#6b7280", lw=1.4, ms=4.5, label="Razado18 Exp (5-polar avg)")
    ax_a.plot(R_arr, [x["r_vs_1c"] for x in d["ab"]], "-o", color="#2563eb", lw=1.7, ms=4.8, label="AB vs MsSpec 1(c)")
    ax_a.plot(R_arr, [x["r_vs_1a"] for x in d["ab"]], "--s", color="#60a5fa", lw=1.4, ms=4.2, label="AB vs Exp 1(a)")
    ax_a.plot(R_arr, [x["r_17p6_vs_1a"] for x in d["trilayer"]], "-^", color="#d97706", lw=1.7, ms=4.8, label="Trilayer 17.6° vs Exp 1(a)")
    ax_a.plot(R_arr, [x["r_vs_5e"] for x in d["qc30"]], "-D", color="#0f766e", lw=1.7, ms=4.5, label="30° QC vs MsSpec 5(e)")
    ax_a.plot(R_arr, [x["r_vs_7a"] for x in d["phd"]], "-v", color="#dc2626", lw=1.7, ms=4.8, label="PhD vs MsSpec 7(a)")
    ax_a.set_xticks(R_arr)
    ax_a.set_xlabel("Cluster radius R (Å)", fontsize=8.8)
    ax_a.set_ylabel("Pearson r", fontsize=8.8)
    ax_a.set_title("(a) Agreement vs. Cluster Radius", fontweight="bold", fontsize=9.4, pad=6)
    ax_a.set_ylim(0.18, 0.99)
    ax_a.legend(fontsize=5.6, loc="lower center", ncol=2, frameon=True, framealpha=0.94, columnspacing=0.9, handlelength=1.8)
    ax_a.grid(alpha=0.25)

    ax_b = fig.add_axes([0.378, y1, w1, h1])
    b_series = [
        ("ab", "#2563eb", "o", f"638.6 eV AB ({d['ab'][0]['n_atoms']}→{d['ab'][-1]['n_atoms']:,})"),
        ("trilayer", "#d97706", "^", f"638.6 eV Trilayer ({d['trilayer'][0]['n_atoms']}→{d['trilayer'][-1]['n_atoms']:,})"),
        ("qc30", "#0f766e", "D", f"100 eV 30° QC ({d['qc30'][0]['n_atoms']}→{d['qc30'][-1]['n_atoms']:,})"),
        ("phd", "#dc2626", "v", f"50–250 eV PhD ({d['phd'][0]['n_atoms']}→{d['phd'][-1]['n_atoms']:,})"),
    ]
    if has_raz:
        b_series.insert(0, ("razado", "#111827", "P", f"326.1 eV Razado18 ({d['razado'][0]['n_atoms']}→{d['razado'][-1]['n_atoms']:,})"))
    for key, col, mk, lbl in b_series:
        ax_b.plot(R_arr[:-1], [x["rel_l2_vs_25A_pct"] for x in d[key][:-1]], f"-{mk}", color=col, lw=1.7, ms=4.8, label=lbl)
    ax_b.set_yscale("log")
    ax_b.set_xticks(R_arr[:-1])
    ax_b.set_xlabel("Cluster radius R (Å)", fontsize=8.8)
    ax_b.set_ylabel("Rel. L₂ change vs. R = 25 Å (%)", fontsize=8.8)
    ax_b.set_title("(b) Self-Convergence vs. R = 25 Å", fontweight="bold", fontsize=9.4, pad=6)
    ax_b.legend(fontsize=6.1, loc="upper right", frameon=True, framealpha=0.92)
    ax_b.grid(True, which="both", alpha=0.22)

    ax_c = fig.add_axes([0.708, y1, 0.258, h1])
    n_tri = np.array([x["n_atoms"] for x in d["trilayer"]], dtype=np.float64)
    v_tri = np.array([x["gpu_vram_mib"] for x in d["trilayer"]], dtype=np.float64) / 1024.0
    dm_tri = np.array([x["dense_mi_fp64_gib"] for x in d["trilayer"]], dtype=np.float64)
    n_ab = np.array([x["n_atoms"] for x in d["ab"]], dtype=np.float64)
    v_ab = np.array([x["gpu_vram_mib"] for x in d["ab"]], dtype=np.float64) / 1024.0
    ax_c.semilogy(n_tri, dm_tri, "--s", color="#94a3b8", lw=1.6, ms=4.5, label="Dense MI FP64 (GiB, l=13)")
    ax_c.semilogy(n_tri, v_tri, "-^", color="#d97706", lw=1.9, ms=5.2, label="FmmOctree Trilayer (GiB)")
    ax_c.semilogy(n_ab, v_ab, "-o", color="#2563eb", lw=1.8, ms=4.8, label="FmmOctree AB BLG (GiB)")
    if has_raz:
        n_rz = np.array([x["n_atoms"] for x in d["razado"]], dtype=np.float64)
        v_rz = np.array([x["gpu_vram_mib"] for x in d["razado"]], dtype=np.float64) / 1024.0
        ax_c.semilogy(n_rz, v_rz, "-P", color="#111827", lw=1.6, ms=4.8, label="FmmOctree Razado18 l=10 (GiB)")
    ax_c.axhline(4.0, color="#dc2626", ls=":", lw=1.3, label="RTX A500 4 GiB limit")
    ax_c.set_xlabel("Cluster atom count N", fontsize=8.8)
    ax_c.set_ylabel("Memory (GiB, log scale)", fontsize=8.8)
    ax_c.set_title("(c) GPU FmmOctree VRAM vs. Dense MI", fontweight="bold", fontsize=9.4, pad=6)
    ax_c.legend(fontsize=6.0, loc="center right", frameon=True, framealpha=0.92)
    ax_c.grid(True, which="both", alpha=0.22)

    # Row 2 (Experiment / Paper Reference) & Row 3 (R = 25 A GPU FmmOctree directly underneath)
    xs_pol = [0.032, 0.242, 0.452]
    w_pol = 0.165
    y2, h2 = 0.390, 0.248
    y3, h3 = 0.050, 0.248

    # Quick reference score of MsSpec 1(c) vs Exp 1(a) for honest subtitle
    sc_1c_1a = m._score_raw_maps(th_f, ms_1c, exp_1a, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)

    row2_specs = (
        (xs_pol[0], exp_1a, "(d) Experiment — Tricot Fig. 1(a)\n[C 1s, 638.6 eV, Razado-Colambo 2018]"),
        (xs_pol[1], ms_1c, f"(e) Paper Ref — Tricot Fig. 1(c)\n[MsSpec AB, 638.6 eV, r vs 1(a)={sc_1c_1a['r']:+.3f}]"),
        (xs_pol[2], ms_5e, "(f) Paper Ref — Tricot Fig. 5(e)\n[MsSpec 30° QC, 100 eV]"),
    )
    row2_axes = []
    for xi, g, ttl in row2_specs:
        ax = fig.add_axes([xi, y2, w_pol, h2], projection="polar")
        m._plot_polar_lin_theta(ax, th_f, ph_f, m._norm_raw_01(g), "viridis", 0.0, 1.0, ttl)
        row2_axes.append(ax)

    ab_l = d["ab"][-1]; tri_l = d["trilayer"][-1]; qc_l = d["qc30"][-1]
    row3_specs = (
        (xs_pol[0], ab_25, f"(h) R=25 Å Bernal AB ({ab_l['n_atoms']:,} at.)\n[r(1a)={ab_l['r_vs_1a']:+.3f}, r(1c)={ab_l['r_vs_1c']:+.3f}, {ab_l['wall_s']:.1f}s]"),
        (xs_pol[1], tri_25, f"(i) R=25 Å Trilayer ({tri_l['n_atoms']:,} at.)\n[r(1a)={tri_l['r_vs_1a']:+.3f}, r(17.6°)={tri_l['r_17p6_vs_1a']:+.3f}, {tri_l['wall_s']:.1f}s]"),
        (xs_pol[2], qc_25, f"(j) R=25 Å 30° QC ({qc_l['n_atoms']:,} at.)\n[bot, r(5e)={qc_l['r_vs_5e']:+.3f}, {qc_l['wall_s']:.1f}s, {qc_l['gpu_vram_mib']:.0f} MiB]"),
    )
    pcm = None
    row3_axes = []
    for xi, g, ttl in row3_specs:
        ax = fig.add_axes([xi, y3, w_pol, h3], projection="polar")
        pcm = m._plot_polar_lin_theta(ax, th_f, ph_f, m._norm_raw_01(g), "viridis", 0.0, 1.0, ttl)
        row3_axes.append(ax)

    # Highlight the theta = 17.6 deg ring on Exp Fig. 1(a) and Trilayer R=25 A for visual pairing
    row2_axes[0].plot(np.linspace(0.0, 2.0 * np.pi, 361), np.full(361, 17.6), color="#f97316", ls="--", lw=1.1, alpha=0.90)
    row3_axes[1].plot(np.linspace(0.0, 2.0 * np.pi, 361), np.full(361, 17.6), color="#f97316", ls="--", lw=1.1, alpha=0.90)

    cax = fig.add_axes([0.648, 0.130, 0.010, 0.435])
    cb = fig.colorbar(pcm, cax=cax)
    cb.set_label("Norm. raw I", fontsize=7.8, labelpad=2.5)

    # (g) Real Experiment Overlay — Razado-Colambo (2018) BLG/SiC(0001) (326.1 eV, theta = 37.5 deg)
    ax_g = fig.add_axes([0.732, 0.405, 0.242, 0.220])
    if has_raz:
        az = np.asarray(d["az_exp"], dtype=np.float64)
        chi_e = np.asarray(d["chi_exp_37p5"], dtype=np.float64)
        r13 = d["razado"][0]
        r25 = d["razado"][-1]
        ax_g.plot(az, chi_e, "-o", color="#0f172a", lw=1.5, ms=2.6, label="Real Exp (Razado 2018)")
        ax_g.plot(az, r13["chi_37p5_curve"], "-", color="#2563eb", lw=1.35, alpha=0.90,
                  label=f"R=13 Å (r={r13['r_37p5']:+.3f}, 5p={r13['r_5polar']:+.3f})")
        ax_g.plot(az, r25["chi_37p5_curve"], "-", color="#dc2626", lw=1.45, alpha=0.92,
                  label=f"R=25 Å (r={r25['r_37p5']:+.3f}, 5p={r25['r_5polar']:+.3f})")
        ax_g.axhline(0.0, color="#94a3b8", ls="--", lw=0.7)
        ax_g.set_xlim(float(az.min()), float(az.max()))
        ax_g.set_title("(g) Real Exp: Razado-Colambo (2018)\nBLG/SiC(0001) C 1s, 326.1 eV, θ=37.5°", fontweight="bold", fontsize=8.8, pad=6)
    else:
        ax_g.text(0.5, 0.5, "Run with --add-razado", ha="center", va="center", transform=ax_g.transAxes)
        ax_g.set_title("(g) Real Exp: Razado-Colambo (2018)", fontweight="bold", fontsize=8.8, pad=6)
    ax_g.set_xlabel("Azimuthal angle φ (°)", fontsize=8.2)
    ax_g.set_ylabel("Anisotropy χ(φ)", fontsize=8.2)
    ax_g.legend(fontsize=6.1, loc="lower right", frameon=True, framealpha=0.92)
    ax_g.grid(alpha=0.22)

    # (k) Exp Fig. 1(a) theta = 17.6 deg azimuthal cut vs R=25 A Trilayer & Bernal AB
    ax_k = fig.add_axes([0.732, 0.195, 0.242, 0.105])
    exp_ring = exp_1a[16:19]
    valid_col = np.any(np.isfinite(exp_ring), axis=0)
    raw_c17 = np.full(ph_f.size, np.nan, dtype=np.float64)
    raw_c17[valid_col] = np.nanmean(exp_ring[:, valid_col], axis=0)
    c17_exp = _norm_chi_pos(raw_c17)
    c17_tri = _norm_chi_pos(np.mean(tri_25[16:19], axis=0))
    sc_ab_a = m._score_raw_maps(th_f, ab_25, exp_1a, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    ab_25_e = np.roll(ab_25, int(round(sc_ab_a["rot_deg"])), axis=1)
    c17_ab = _norm_chi_pos(np.mean(ab_25_e[16:19], axis=0))
    r_c17_tri = _pearson_r(c17_tri, c17_exp)
    r_c17_ab = _pearson_r(c17_ab, c17_exp)
    ax_k.plot(ph_f, c17_exp, "-", color="#0f172a", lw=1.35, label="Exp Fig. 1(a) (16°–19°)")
    ax_k.plot(ph_f, c17_tri, "-", color="#d97706", lw=1.45, label=f"Trilayer R=25 Å (r={r_c17_tri:+.3f})")
    ax_k.plot(ph_f, c17_ab, "--", color="#2563eb", lw=1.2, label=f"AB R=25 Å (r={r_c17_ab:+.3f})")
    ax_k.axhline(0.0, color="#94a3b8", ls="--", lw=0.6)
    ax_k.set_xlim(0.0, 360.0)
    ax_k.set_ylim(-0.42, 0.98)
    ax_k.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax_k.set_xlabel("Azimuthal angle φ (°)", fontsize=7.8)
    ax_k.set_ylabel("Norm. χ(φ)", fontsize=7.8)
    ax_k.set_title("(k) Exp Fig. 1(a) θ = 17.6° Ring Cut (dashed orange)", fontweight="bold", fontsize=8.4, pad=4)
    ax_k.legend(fontsize=5.3, loc="upper right", frameon=True, framealpha=0.94, ncol=1)
    ax_k.tick_params(labelsize=7.2)
    ax_k.grid(alpha=0.22)

    # (l) 50-250 eV PhD chi(E) size convergence vs MsSpec Fig. 7(a)
    ax_l = fig.add_axes([0.732, 0.045, 0.242, 0.105])
    ek = np.asarray(d["ek_phd"])
    ax_l.plot(ek, d["chi_fig7a_ref"], "-", color="#0f172a", lw=1.5, label="MsSpec 7(a)")
    cols_p = ("#93c5fd", "#60a5fa", "#3b82f6", "#f59e0b", "#dc2626")
    for rec, col in zip(d["phd"], cols_p):
        lw = 1.45 if rec["radius_A"] == 25.0 else 0.85
        ax_l.plot(ek, rec["chi_curve"], "-", color=col, lw=lw, alpha=0.95,
                  label=f"R={rec['radius_A']:.0f}Å ({rec['r_vs_7a']:+.3f})")
    ax_l.axhline(0.0, color="#94a3b8", ls="--", lw=0.6)
    ax_l.set_xlim(50, 250)
    ax_l.set_ylim(-0.56, 1.18)
    ax_l.set_xlabel("Kinetic energy E_k (eV)", fontsize=7.8)
    ax_l.set_ylabel("Exact χ_top(E)", fontsize=7.8)
    ax_l.set_title(f"(l) PhD Size Convergence vs. MsSpec 7(a) (dV=0, R_SI={d['phd'][-1]['rsi_vs_7a']:.3f})", fontweight="bold", fontsize=8.4, pad=4)
    ax_l.legend(fontsize=4.9, loc="upper right", frameon=True, framealpha=0.94, ncol=3, columnspacing=0.8, handlelength=1.4)
    ax_l.tick_params(labelsize=7.2)
    ax_l.grid(alpha=0.22)

    for p in (OUT_DIR / "fig_tricot2025_fmm_convergence.png", ART_DIR / "fig_tricot2025_fmm_convergence.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_tricot2025_fmm_convergence.png'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--add-razado", action="store_true")
    args = ap.parse_args()
    if args.add_razado:
        add_razado_and_replot()
    elif args.replot:
        d = json.loads((OUT_DIR / "tricot2025_fmm_convergence.json").read_text(encoding="utf-8"))
        plot_convergence(d)
    else:
        run_sweep()


if __name__ == "__main__":
    main()
