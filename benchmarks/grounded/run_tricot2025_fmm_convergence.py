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
_RVE_DIR = Path("/home/mohammed/Desktop/REAL-WORK/SOLUTION_Series_Expansion/08_wideband_damped_fmm/manuscript/scripts")

for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR), str(_RVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kg
from delima2020_published_ref import si_rfactor
import run_boss_mlip_modern_3papers as m

OUT_DIR = _SCRIPT_DIR / "final_v050"
ART_DIR = Path("/home/mohammed/.gemini/antigravity/brain/a4e4456b-e779-4956-9a9e-7f1db198bf67")
RADII_A = (13.0, 15.0, 17.0, 20.0, 25.0)
DZ_REF_A = 3.46
LT_DEG, LP_DEG = 45.0, 180.0  # Exact MsSpec THLUM = -45 deg lab-frame unpolarized source


def _fmm_configs(l_max: int, *, compute_i0: bool = False) -> tuple[Any, Any, Any, Any, Any]:
    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", l_max=l_max,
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
        pol_mode="unpolarized", light_theta_deg=LT_DEG, light_phi_deg=LP_DEG,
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

    ab_maps, tri_maps, qc_maps, phd_curves = {}, {}, {}, {}
    out: dict[str, Any] = {
        "radii_A": list(RADII_A),
        "dz_ref_A": DZ_REF_A,
        "ek_phd": ek_phd.tolist(),
        "chi_fig7a_ref": chi_ref_phd.tolist(),
        "ab": [], "trilayer": [], "qc30": [], "phd": [],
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

    # Self-convergence relative to largest radius R_max = 25.0 A
    r_max = RADII_A[-1]
    for i, R in enumerate(RADII_A):
        out["ab"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(ab_maps[R], ab_maps[r_max]), 3)
        out["trilayer"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(tri_maps[R], tri_maps[r_max]), 3)
        out["qc30"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(qc_maps[R], qc_maps[r_max]), 3)
        out["phd"][i]["rel_l2_vs_25A_pct"] = round(100.0 * _rel_l2(phd_curves[R], phd_curves[r_max]), 3)

    np.savez_compressed(
        OUT_DIR / "tricot2025_fmm_conv_maps.npz",
        th_f=th_f, ph_f=ph_f,
        ab_25=ab_maps[r_max], tri_25=tri_maps[r_max], qc_25=qc_maps[r_max],
    )
    (OUT_DIR / "tricot2025_fmm_convergence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_convergence(out)
    return out


def plot_convergence(d: dict[str, Any]) -> None:
    mp = np.load(OUT_DIR / "tricot2025_fmm_conv_maps.npz")
    th_f, ph_f = mp["th_f"], mp["ph_f"]
    R_arr = np.asarray(d["radii_A"], dtype=np.float64)

    fig = plt.figure(figsize=(16.6, 8.8), dpi=200)
    fig.suptitle(
        f"Tricot et al. (2025) tBLG — Large-Cluster GPU FmmOctree Convergence Study (R = 13 → 25 Å, up to {d['trilayer'][-1]['n_atoms']:,} Atoms)",
        fontsize=12.6, fontweight="bold", y=0.975,
    )

    # Row 1: (a) Correlation r vs R, (b) Self-convergence rel_L2 vs 25 A, (c) VRAM & Dense-MI scaling
    y1, h1, w1 = 0.565, 0.320, 0.258
    ax_a = fig.add_axes([0.058, y1, w1, h1])
    ax_a.plot(R_arr, [x["r_vs_1c"] for x in d["ab"]], "-o", color="#2563eb", lw=1.8, ms=5, label="AB vs MsSpec 1(c)")
    ax_a.plot(R_arr, [x["r_vs_1a"] for x in d["ab"]], "--s", color="#60a5fa", lw=1.5, ms=4.5, label="AB vs Exp 1(a)")
    ax_a.plot(R_arr, [x["r_17p6_vs_1a"] for x in d["trilayer"]], "-^", color="#d97706", lw=1.8, ms=5, label="Trilayer 17.6° vs 1(a)")
    ax_a.plot(R_arr, [x["r_vs_5e"] for x in d["qc30"]], "-D", color="#0f766e", lw=1.8, ms=4.8, label="30° QC vs MsSpec 5(e)")
    ax_a.plot(R_arr, [x["r_vs_7a"] for x in d["phd"]], "-v", color="#dc2626", lw=1.8, ms=5, label="PhD vs MsSpec 7(a)")
    ax_a.set_xticks(R_arr)
    ax_a.set_xlabel("Cluster radius R (Å)", fontsize=8.8)
    ax_a.set_ylabel("Pearson r", fontsize=8.8)
    ax_a.set_title("(a) Agreement vs. Cluster Radius", fontweight="bold", fontsize=9.2, pad=6)
    ax_a.set_ylim(0.30, 0.90)
    ax_a.legend(fontsize=6.4, loc="lower right", frameon=True, framealpha=0.92)
    ax_a.grid(alpha=0.25)

    ax_b = fig.add_axes([0.376, y1, w1, h1])
    for key, col, mk, lbl in (
        ("ab", "#2563eb", "o", f"638.6 eV AB ({d['ab'][0]['n_atoms']}→{d['ab'][-1]['n_atoms']:,})"),
        ("trilayer", "#d97706", "^", f"638.6 eV Trilayer ({d['trilayer'][0]['n_atoms']}→{d['trilayer'][-1]['n_atoms']:,})"),
        ("qc30", "#0f766e", "D", f"100 eV 30° QC ({d['qc30'][0]['n_atoms']}→{d['qc30'][-1]['n_atoms']:,})"),
        ("phd", "#dc2626", "v", f"50–250 eV PhD ({d['phd'][0]['n_atoms']}→{d['phd'][-1]['n_atoms']:,})"),
    ):
        ax_b.plot(R_arr[:-1], [x["rel_l2_vs_25A_pct"] for x in d[key][:-1]], f"-{mk}", color=col, lw=1.8, ms=5, label=lbl)
    ax_b.set_yscale("log")
    ax_b.set_xticks(R_arr[:-1])
    ax_b.set_xlabel("Cluster radius R (Å)", fontsize=8.8)
    ax_b.set_ylabel("Rel. L₂ change vs. R = 25 Å (%)", fontsize=8.8)
    ax_b.set_title("(b) Self-Convergence vs. R = 25 Å", fontweight="bold", fontsize=9.2, pad=6)
    ax_b.legend(fontsize=6.4, loc="upper right", frameon=True, framealpha=0.92)
    ax_b.grid(True, which="both", alpha=0.22)

    ax_c = fig.add_axes([0.700, y1, 0.242, h1])
    n_tri = np.array([x["n_atoms"] for x in d["trilayer"]], dtype=np.float64)
    v_tri = np.array([x["gpu_vram_mib"] for x in d["trilayer"]], dtype=np.float64) / 1024.0
    dm_tri = np.array([x["dense_mi_fp64_gib"] for x in d["trilayer"]], dtype=np.float64)
    n_ab = np.array([x["n_atoms"] for x in d["ab"]], dtype=np.float64)
    v_ab = np.array([x["gpu_vram_mib"] for x in d["ab"]], dtype=np.float64) / 1024.0
    ax_c.semilogy(n_tri, dm_tri, "--s", color="#94a3b8", lw=1.6, ms=4.5, label="Dense MI FP64 (GiB, l=13)")
    ax_c.semilogy(n_tri, v_tri, "-^", color="#d97706", lw=1.9, ms=5.2, label="FmmOctree Trilayer (GiB)")
    ax_c.semilogy(n_ab, v_ab, "-o", color="#2563eb", lw=1.8, ms=4.8, label="FmmOctree AB BLG (GiB)")
    ax_c.axhline(4.0, color="#dc2626", ls=":", lw=1.2, label="RTX A500 4 GiB limit")
    ax_c.set_xlabel("Cluster atom count N", fontsize=8.8)
    ax_c.set_ylabel("Memory (GiB, log scale)", fontsize=8.8)
    ax_c.set_title("(c) GPU FmmOctree VRAM vs. Dense MI", fontweight="bold", fontsize=9.2, pad=6)
    ax_c.legend(fontsize=6.2, loc="center right", frameon=True, framealpha=0.92)
    ax_c.grid(True, which="both", alpha=0.22)

    # Row 2: R = 25 A maps (AB, Trilayer, 30° QC) + overlaid PhD curves
    y2, h2, w2 = 0.075, 0.355, 0.188
    xs2 = [0.048, 0.266, 0.484]
    ab_l = d["ab"][-1]; tri_l = d["trilayer"][-1]; qc_l = d["qc30"][-1]
    for xi, g, ttl in (
        (xs2[0], m._norm_raw_01(mp["ab_25"]), f"(d) R=25 Å Bernal AB ({ab_l['n_atoms']:,} at.)\n[r(1c)={ab_l['r_vs_1c']:+.3f}, {ab_l['wall_s']:.1f}s, {ab_l['gpu_vram_mib']:.0f} MiB]"),
        (xs2[1], m._norm_raw_01(mp["tri_25"]), f"(e) R=25 Å Trilayer ({tri_l['n_atoms']:,} at.)\n[r(17.6°)={tri_l['r_17p6_vs_1a']:+.3f}, {tri_l['wall_s']:.1f}s, {tri_l['gpu_vram_mib']:.0f} MiB]"),
        (xs2[2], m._norm_raw_01(mp["qc_25"]), f"(f) R=25 Å 30° QC ({qc_l['n_atoms']:,} at.)\n[bot, r(5e)={qc_l['r_vs_5e']:+.3f}, {qc_l['wall_s']:.1f}s, {qc_l['gpu_vram_mib']:.0f} MiB]"),
    ):
        ax = fig.add_axes([xi, y2, w2, h2], projection="polar")
        pcm = m._plot_polar_lin_theta(ax, th_f, ph_f, g, "viridis", 0.0, 1.0, ttl)
    cax = fig.add_axes([0.684, y2 + 0.04, 0.009, h2 - 0.08])
    cb = fig.colorbar(pcm, cax=cax); cb.set_label("Norm. raw I", fontsize=7.2, labelpad=2.0)

    ax_g = fig.add_axes([0.785, y2 + 0.025, 0.192, h2 - 0.055])
    ek = np.asarray(d["ek_phd"])
    ax_g.plot(ek, d["chi_fig7a_ref"], "-", color="#0f172a", lw=1.8, label="MsSpec Fig. 7(a)")
    cols_p = ("#93c5fd", "#60a5fa", "#3b82f6", "#f59e0b", "#dc2626")
    for rec, col in zip(d["phd"], cols_p):
        lw = 1.6 if rec["radius_A"] == 25.0 else 0.95
        ax_g.plot(ek, rec["chi_curve"], "-", color=col, lw=lw, alpha=0.95, label=f"R={rec['radius_A']:.0f}Å (r={rec['r_vs_7a']:+.3f})")
    ax_g.axhline(0.0, color="#94a3b8", ls="--", lw=0.7)
    ax_g.set_xlim(50, 250)
    ax_g.set_xlabel("Kinetic energy E_k (eV)", fontsize=8.4)
    ax_g.set_ylabel("Exact χ_top(E)", fontsize=8.4)
    ax_g.set_title("(g) PhD Size Convergence (dV=0)", fontweight="bold", fontsize=8.8, pad=6)
    ax_g.legend(fontsize=5.8, loc="upper right", frameon=True, framealpha=0.92)
    ax_g.grid(alpha=0.22)

    for p in (OUT_DIR / "fig_tricot2025_fmm_convergence.png", ART_DIR / "fig_tricot2025_fmm_convergence.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_tricot2025_fmm_convergence.png'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    if args.replot:
        d = json.loads((OUT_DIR / "tricot2025_fmm_convergence.json").read_text(encoding="utf-8"))
        plot_convergence(d)
    else:
        run_sweep()


if __name__ == "__main__":
    main()
