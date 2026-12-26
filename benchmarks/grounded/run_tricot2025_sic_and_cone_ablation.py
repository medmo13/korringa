#!/usr/bin/env python3
"""Tricot et al. (2025) Physical Fixes + SiC(0001) Substrate Ablation at 638.6 eV.

Tests the exact three physical fixes matching Tricot et al. (2025), Section 2 (p. 2),
plus the Step #1 SiC(0001) substrate bilayer test on top of GPU FmmOctree:
  1. Detector acceptance cone sweep: 0.0 deg, 0.60 deg, 0.75 deg (half-angle of 1.5 deg aperture),
     and 1.50 deg Gaussian (PostConfig(cone_sigma_deg=...), full 360 deg grid)
  2. Exact isotropic 1D MSD <u^2>_1D = 5e-3 A^2 (sp.u2_3d_A2 = 0.015 A^2)
  3. 60 deg AB + BA twin domain average (evaluated alongside single domain for every case)
  4. Step #1: ABA Trilayer (AB + carbon buffer) on a Si-terminated SiC(0001) top bilayer
     (graphene + buffer emitters only; SiC acts purely as scatterers due to C 1s chemical shift)

Cases at E_k = 638.6 eV (l_max = 13, THLUM = -45 deg, V_0 = 12.5 eV, FmmOctree + fgmres_p3_ord2):
  - ab_13_before    : R=13 A Bernal AB (403 at.), cone=0.0 deg, T_D=1050 K (<u^2>_1D=4.30e-3 A^2)
  - ab_13_c060      : R=13 A Bernal AB (403 at.), cone=0.60 deg, u2_3d=0.015 (<u^2>_1D=5.00e-3 A^2)
  - ab_13_fixed     : R=13 A Bernal AB (403 at.), cone=0.75 deg, u2_3d=0.015
  - ab_13_c150      : R=13 A Bernal AB (403 at.), cone=1.50 deg, u2_3d=0.015
  - ab_25_fixed     : R=25 A Bernal AB (1,513 at.), cone=0.75 deg, u2_3d=0.015
  - tri_13_fixed    : R=13 A ABA Trilayer AB+buf (597 at.), cone=0.75 deg, u2_3d=0.015
  - tri_sic_13_fixed: R=13 A ABA Trilayer + SiC(0001) bilayer (725 at., 6 C emitters), cone=0.75 deg, u2_3d=0.015

Usage:
  python3 benchmarks/grounded/run_tricot2025_sic_and_cone_ablation.py
  python3 benchmarks/grounded/run_tricot2025_sic_and_cone_ablation.py --replot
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
EK_EV = 638.6
L_MAX = 13
DZ_REF_A = 3.46
DZ_BUF_BOT_A = 3.35
LT_DEG, LP_DEG = 45.0, 180.0  # Exact MsSpec THLUM = -45 deg lab-frame unpolarized source
U2_3D_TRICOT = 0.015  # 1D MSD = 0.015 / 3 = 5.0e-3 A^2 (exact Tricot p. 2)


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


def _build_ab_clusters(radius_A: float, dz_A: float = DZ_REF_A) -> list[tuple[np.ndarray, list[str], float]]:
    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0
    n_rng = int(math.ceil(radius_A / a)) + 3
    out = []
    for lyr, sub_off in (("bottom", np.zeros(3)), ("bottom", b_cc), ("top", np.zeros(3)), ("top", b_cc)):
        pts: list[list[float]] = []
        em_shift = sub_off if lyr == "bottom" else (b_cc + sub_off)
        for i in range(-n_rng, n_rng + 1):
            for j in range(-n_rng, n_rng + 1):
                base = i * a1 + j * a2
                for sv in (np.zeros(3), b_cc):
                    pb = base + sv - em_shift
                    if math.hypot(pb[0], pb[1]) <= radius_A:
                        pts.append([float(pb[0]), float(pb[1]), 0.0 if lyr == "bottom" else -dz_A])
                    pt = base + sv + b_cc - em_shift
                    if math.hypot(pt[0], pt[1]) <= radius_A:
                        pts.append([float(pt[0]), float(pt[1]), dz_A if lyr == "bottom" else 0.0])
        pos = np.asarray(pts, dtype=np.float64)
        em = int(np.argmin(np.linalg.norm(pos, axis=1)))
        if em != 0:
            pos[[0, em]] = pos[[em, 0]]
        z_surf = float(np.max(pos[:, 2])) + 1.0
        out.append((pos, ["C"] * pos.shape[0], z_surf))
    return out


def _build_trilayer_clusters(
    radius_A: float,
    *,
    with_sic: bool = False,
) -> list[tuple[np.ndarray, list[str], float]]:
    a = 2.46
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_cc = (a1 + a2) / 3.0
    n_rng = int(math.ceil(radius_A / a)) + 3

    if with_sic:
        # Buffer at z=0, bot graphene at +3.35 A, top graphene at +6.81 A
        layer_defs = ((0.0, 1.0), (DZ_BUF_BOT_A, 0.0), (DZ_BUF_BOT_A + DZ_REF_A, 1.0))
        a_sic = 3.08
        s1 = np.array([a_sic, 0.0, 0.0])
        s2 = np.array([0.5 * a_sic, 0.5 * math.sqrt(3.0) * a_sic, 0.0])
        b_sic = (s1 + s2) / 3.0
        n_sic = int(math.ceil(radius_A / a_sic)) + 3
        z_si, z_c_sic = -2.50, -3.13
    else:
        layer_defs = ((0.0, 1.0), (DZ_REF_A, 0.0), (2.0 * DZ_REF_A, 1.0))

    out = []
    for l_z, l_sh in layer_defs:
        for sub_off in (np.zeros(3), b_cc):
            em_xy = l_sh * b_cc + sub_off
            pts: list[list[float]] = []
            syms: list[str] = []
            for lz2, lsh2 in layer_defs:
                for i in range(-n_rng, n_rng + 1):
                    for j in range(-n_rng, n_rng + 1):
                        base = i * a1 + j * a2
                        for sv in (np.zeros(3), b_cc):
                            p = base + sv + lsh2 * b_cc - em_xy
                            if math.hypot(p[0], p[1]) <= radius_A:
                                pts.append([float(p[0]), float(p[1]), lz2 - l_z])
                                syms.append("C")
            if with_sic:
                for i in range(-n_sic, n_sic + 1):
                    for j in range(-n_sic, n_sic + 1):
                        base_s = i * s1 + j * s2
                        p_si = base_s - em_xy
                        if math.hypot(p_si[0], p_si[1]) <= radius_A:
                            pts.append([float(p_si[0]), float(p_si[1]), z_si - l_z])
                            syms.append("Si")
                        p_cs = base_s + b_sic - em_xy
                        if math.hypot(p_cs[0], p_cs[1]) <= radius_A:
                            pts.append([float(p_cs[0]), float(p_cs[1]), z_c_sic - l_z])
                            syms.append("C")
            pos = np.asarray(pts, dtype=np.float64)
            # Emitter must strictly be the graphene/buffer C atom closest to the origin
            c_em_candidates = [idx for idx, s in enumerate(syms) if s == "C" and abs(pos[idx, 2]) < 0.1]
            em = min(c_em_candidates, key=lambda idx: float(np.linalg.norm(pos[idx])))
            if em != 0:
                pos[[0, em]] = pos[[em, 0]]
                syms[0], syms[em] = syms[em], syms[0]
            z_surf = float(np.max(pos[:, 2])) + 1.0
            out.append((pos, syms, z_surf))
    return out


def _run_fmm_map(
    clusters: list[tuple[np.ndarray, list[str], float]],
    *,
    cone_sigma_deg: float,
    u2_3d_A2: float,
    l_max: int = L_MAX,
    apply_small_interp_smooth: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    # Full 360 deg grid so PostConfig(cone_sigma_deg=1.5) wraps seamlessly across 0/360 deg
    th_src = np.arange(0.0, 60.5, 1.0)
    ph_src = np.arange(0.0, 360.0, 2.0)
    tg, pg = np.meshgrid(th_src, ph_src, indexing="ij")
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")

    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", l_max=l_max,
        thermal_model="brouder", include_zpm=True, device="cuda",
    )
    prop = kg.PropagatorConfig(mode="fmm", device="cuda")
    fmm = kg.FmmConfig(precision="mixed", device="cuda")
    solv = kg.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp32",
        tol=1e-3, thermal_tmatrix=True, enable_reflection_symmetry=True, device="cuda",
    )
    post = kg.PostConfig(
        pol_mode="unpolarized", light_theta_deg=LT_DEG, light_phi_deg=LP_DEG,
        fixed_crystal=False, apply_snell_jacobian=False,
        cone_sigma_deg=float(cone_sigma_deg), device="cuda",
    )

    ig_tot = np.zeros((th_src.size, ph_src.size), dtype=np.float64)
    n_max, n_si_max, vram_max, dt_tot, max_res = 0, 0, 0.0, 0.0, 0.0
    prop_used, meth_used = "", ""
    for pos, syms, z_surf in clusters:
        n_max = max(n_max, int(pos.shape[0]))
        n_si_max = max(n_si_max, sum(1 for s in syms if s == "Si"))
        cl = kg.Cluster(
            pos, syms, emitter_index=0, l_max=l_max,
            z_surf=z_surf, V0_eV=12.5, temperature_K=300.0, core_level="1s",
        )
        for sp in cl.species:
            if sp.symbol == "C":
                if u2_3d_A2 > 0.0:
                    sp.u2_3d_A2 = float(u2_3d_A2)
                else:
                    sp.debye_temp_K = 1050.0
            elif sp.symbol == "Si":
                sp.debye_temp_K = 1200.0
        t0 = time.perf_counter()
        res = kg.Simulation(
            cl, potential_config=pot, propagator_config=prop,
            fmm_config=fmm, solver_config=solv, post_config=post,
        ).run([EK_EV], tg.ravel(), pg.ravel())
        dt_tot += time.perf_counter() - t0
        ig_tot += np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_src.size)
        vram_max = max(vram_max, float(res.gpu_vram_mib))
        max_res = max(max_res, float(res.final_rel_residual))
        prop_used, meth_used = str(res.propagator_used), str(res.method_used)
        del res, cl
        gc.collect()

    ig_1 = m._wrap_interp(th_src, ph_src, ig_tot)(np.stack([TG, PG], axis=-1))
    if apply_small_interp_smooth:
        ig_1 = gaussian_filter(ig_1, sigma=(0.45, 0.45), mode=("reflect", "wrap"))

    u2_1d = (
        u2_3d_A2 / 3.0
        if u2_3d_A2 > 0.0
        else kg.compute_debye_u2_3d(12.011, 1050.0, 300.0, True) / 3.0
    )
    info = {
        "n_emitters": len(clusters),
        "n_atoms": n_max,
        "n_si_atoms": n_si_max,
        "cone_sigma_deg": float(cone_sigma_deg),
        "u2_3d_A2": float(u2_3d_A2),
        "u2_1d_A2": round(float(u2_1d), 6),
        "wall_s": round(dt_tot, 2),
        "gpu_vram_mib": round(vram_max, 1),
        "propagator_used": prop_used,
        "method_used": meth_used,
        "max_rel_residual": max_res,
    }
    return ig_1, info


def _score_case(th_f: np.ndarray, g: np.ndarray, exp_1a: np.ndarray, ms_1c: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    sc_1c = m._score_raw_maps(th_f, g, ms_1c, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_1a = m._score_raw_maps(th_f, g, exp_1a, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    sc_17 = m._score_raw_maps(th_f, g, exp_1a, th_min=16.0, th_max=19.0, allow_rot=True, rot_step=1)
    g_al_1c = np.roll(g, int(round(sc_1c["rot_deg"])), axis=1)
    g_al_1a = np.roll(g, int(round(sc_1a["rot_deg"])), axis=1)
    exp_ring = exp_1a[16:19]
    valid_col = np.any(np.isfinite(exp_ring), axis=0)
    raw_c17 = np.full(exp_1a.shape[1], np.nan, dtype=np.float64)
    raw_c17[valid_col] = np.nanmean(exp_ring[:, valid_col], axis=0)
    c17_exp = _norm_chi_pos(raw_c17)
    c17_sim = _norm_chi_pos(np.mean(g_al_1a[16:19], axis=0))
    return g_al_1c, {
        "r_vs_1c": round(float(sc_1c["r"]), 4),
        "r_vs_1a": round(float(sc_1a["r"]), 4),
        "r_17p6_vs_1a": round(float(sc_17["r"]), 4),
        "cut_17p6_r": round(_pearson_r(c17_sim, c17_exp), 4),
        "rot_1c_deg": float(sc_1c["rot_deg"]),
        "rot_1a_deg": float(sc_1a["rot_deg"]),
    }


def run_ablation() -> dict[str, Any]:
    print("=== Tricot 2025 Cone Sweep (0.0°/0.60°/0.75°/1.50° + <u²>_1D=5e-3 Å² + AB/BA twin) & SiC(0001) Ablation ===", flush=True)
    th_f = np.arange(0.0, 61.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    im3 = np.asarray(Image.open(m.BIB_FIGS / "tricot_p3-03.png").convert("RGB"))
    exp_1a = m._sample_viridis_linear_theta(im3, 315.0, 536.5, 178.5, th_f, ph_f)
    ms_1c = m._sample_viridis_linear_theta(im3, 315.5, 1030.0, 177.5, th_f, ph_f)
    sc_ms_1a = m._score_raw_maps(th_f, ms_1c, exp_1a, th_min=6.0, th_max=58.0, allow_rot=True, rot_step=1)
    print(f"Baseline digitized MsSpec 1(c) vs Exp 1(a): r = {sc_ms_1a['r']:+.4f}", flush=True)

    ab13_cl = _build_ab_clusters(13.0)
    case_specs = [
        ("ab_13_before", ab13_cl, 0.0, -1.0, True),
        ("ab_13_c060", ab13_cl, 0.60, U2_3D_TRICOT, False),
        ("ab_13_fixed", ab13_cl, 0.75, U2_3D_TRICOT, False),
        ("ab_13_c150", ab13_cl, 1.50, U2_3D_TRICOT, False),
        ("ab_25_fixed", _build_ab_clusters(25.0), 0.75, U2_3D_TRICOT, False),
        ("tri_13_fixed", _build_trilayer_clusters(13.0, with_sic=False), 0.75, U2_3D_TRICOT, False),
        ("tri_sic_13_fixed", _build_trilayer_clusters(13.0, with_sic=True), 0.75, U2_3D_TRICOT, False),
    ]

    maps_single: dict[str, np.ndarray] = {}
    maps_al1c: dict[str, np.ndarray] = {}
    maps_al1a: dict[str, np.ndarray] = {}
    out: dict[str, Any] = {
        "ek_eV": EK_EV,
        "l_max": L_MAX,
        "ms_1c_vs_exp_1a_r": round(float(sc_ms_1a["r"]), 4),
        "cases": {},
    }

    for name, clusters, cone_deg, u2_3d, sm in case_specs:
        print(f"\n--- {name} (N={clusters[0][0].shape[0]}, cone={cone_deg}°, u2_3d={u2_3d}) ---", flush=True)
        g, info = _run_fmm_map(
            clusters, cone_sigma_deg=cone_deg, u2_3d_A2=u2_3d, apply_small_interp_smooth=sm
        )
        g_al_1c, sc_s = _score_case(th_f, g, exp_1a, ms_1c)
        g_al_1a = np.roll(g, int(round(sc_s["rot_1a_deg"])), axis=1)
        g_twin = 0.5 * (g + np.roll(g, 60, axis=1))
        _, sc_t = _score_case(th_f, g_twin, exp_1a, ms_1c)

        info["single"] = sc_s
        info["twin60"] = sc_t
        out["cases"][name] = info
        maps_single[name] = g
        maps_al1c[name] = g_al_1c
        maps_al1a[name] = g_al_1a
        print(
            f"  Single: r(1c)={sc_s['r_vs_1c']:+.4f} r(1a)={sc_s['r_vs_1a']:+.4f} "
            f"r(17.6°)={sc_s['r_17p6_vs_1a']:+.4f} cut={sc_s['cut_17p6_r']:+.4f} | "
            f"Twin60: r(1c)={sc_t['r_vs_1c']:+.4f} r(1a)={sc_t['r_vs_1a']:+.4f} | "
            f"{info['wall_s']:.1f}s, {info['gpu_vram_mib']:.0f} MiB, res={info['max_rel_residual']:.2e}",
            flush=True,
        )

    rel_sic = _rel_l2(maps_single["tri_sic_13_fixed"], maps_single["tri_13_fixed"])
    out["sic_vs_tri_rel_l2_pct"] = round(100.0 * rel_sic, 3)
    print(f"\nSiC(0001) substrate rel_L2 vs bare Trilayer (R=13 A): {100.0 * rel_sic:.3f}%", flush=True)

    npz_payload = {"th_f": th_f, "ph_f": ph_f, "exp_1a": exp_1a, "ms_1c": ms_1c}
    for name in maps_al1c:
        npz_payload[f"{name}_al1c"] = maps_al1c[name]
        npz_payload[f"{name}_al1a"] = maps_al1a[name]
    np.savez_compressed(OUT_DIR / "tricot2025_sic_and_cone_ablation.npz", **npz_payload)
    (OUT_DIR / "tricot2025_sic_and_cone_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_ablation(out)
    return out


def plot_ablation(d: dict[str, Any]) -> None:
    mp = np.load(OUT_DIR / "tricot2025_sic_and_cone_ablation.npz")
    th_f, ph_f = mp["th_f"], mp["ph_f"]
    exp_1a, ms_1c = mp["exp_1a"], mp["ms_1c"]
    cs = d["cases"]

    fig = plt.figure(figsize=(17.6, 9.8), dpi=200)
    fig.suptitle(
        "Tricot et al. (2025) BLG (638.6 eV) — Tightened Cone Aperture (σ = 0.60° / 0.75° / 1.50°), ⟨u²⟩₁D = 5×10⁻³ Å² & SiC(0001)",
        fontsize=12.6, fontweight="bold", y=0.972,
    )

    xs_pol = [0.025, 0.255, 0.485, 0.715]
    w_pol, h_pol = 0.180, 0.365
    y1, y2 = 0.515, 0.060

    c_bef = cs["ab_13_before"]
    c_f13 = cs["ab_13_fixed"]
    c_f25 = cs["ab_25_fixed"]
    c_tri = cs["tri_13_fixed"]
    c_sic = cs["tri_sic_13_fixed"]

    row1 = [
        (xs_pol[0], exp_1a, "(a) Exp Fig. 1(a) (638.6 eV)\n[Razado-Colambo 2018, 17.6° ring]"),
        (xs_pol[1], ms_1c, f"(b) MsSpec Fig. 1(c) (AB)\n[Paper ref, r vs 1(a)={d['ms_1c_vs_exp_1a_r']:+.3f}]"),
        (xs_pol[2], mp["ab_13_before_al1c"], f"(c) Before Fix: AB R=13 Å\n[σ=0°, r(1c)={c_bef['single']['r_vs_1c']:+.3f}, r(1a)={c_bef['single']['r_vs_1a']:+.3f}]"),
        (xs_pol[3], mp["ab_13_fixed_al1c"], f"(d) After Fix: AB R=13 Å\n[σ={c_f13['cone_sigma_deg']:.2f}°, r(1c)={c_f13['single']['r_vs_1c']:+.3f}, r(1a)={c_f13['single']['r_vs_1a']:+.3f}]"),
    ]
    pcm = None
    ax_row1 = []
    for xi, g, ttl in row1:
        ax = fig.add_axes([xi, y1, w_pol, h_pol], projection="polar")
        pcm = m._plot_polar_lin_theta(ax, th_f, ph_f, m._norm_raw_01(g), "viridis", 0.0, 1.0, ttl)
        ax_row1.append(ax)

    row2 = [
        (xs_pol[0], mp["ab_25_fixed_al1c"], f"(e) After Fix: AB R=25 Å ({c_f25['n_atoms']:,} at.)\n[σ={c_f25['cone_sigma_deg']:.2f}°, r(1c)={c_f25['single']['r_vs_1c']:+.3f}, r(1a)={c_f25['single']['r_vs_1a']:+.3f}]"),
        (xs_pol[1], mp["tri_13_fixed_al1a"], f"(f) Trilayer AB+buf R=13 Å ({c_tri['n_atoms']} at.)\n[σ={c_tri['cone_sigma_deg']:.2f}°, r(1a)={c_tri['single']['r_vs_1a']:+.3f}, 17.6°={c_tri['single']['r_17p6_vs_1a']:+.3f}]"),
        (xs_pol[2], mp["tri_sic_13_fixed_al1a"], f"(g) Trilayer+SiC(0001) R=13 Å ({c_sic['n_atoms']} at.)\n[σ={c_sic['cone_sigma_deg']:.2f}°, r(1a)={c_sic['single']['r_vs_1a']:+.3f}, ΔL₂={d['sic_vs_tri_rel_l2_pct']:.1f}%]"),
    ]
    ax_row2 = []
    for xi, g, ttl in row2:
        ax = fig.add_axes([xi, y2, w_pol, h_pol], projection="polar")
        m._plot_polar_lin_theta(ax, th_f, ph_f, m._norm_raw_01(g), "viridis", 0.0, 1.0, ttl)
        ax_row2.append(ax)

    # Dashed orange theta = 17.6 deg ring on Exp (a), Trilayer (f), and Trilayer+SiC (g)
    phi_ring = np.linspace(0.0, 2.0 * np.pi, 361)
    r_ring = np.full(361, 17.6)
    ax_row1[0].plot(phi_ring, r_ring, color="#f97316", ls="--", lw=1.1, alpha=0.90)
    ax_row2[1].plot(phi_ring, r_ring, color="#f97316", ls="--", lw=1.1, alpha=0.90)
    ax_row2[2].plot(phi_ring, r_ring, color="#f97316", ls="--", lw=1.1, alpha=0.90)

    # Shared colorbar cleanly to the right of Row 1 col 4
    cax = fig.add_axes([0.930, y1 + 0.040, 0.011, h_pol - 0.080])
    cb = fig.colorbar(pcm, cax=cax)
    cb.set_label("Norm. raw I", fontsize=8.0, labelpad=3.0)

    # Panel (h) stacked in Row 2 col 4: top grouped bar chart, bottom 17.6 deg cut
    ax_h1 = fig.add_axes([0.735, y2 + 0.195, 0.235, 0.155])
    keys = [k for k in ("ab_13_before", "ab_13_c060", "ab_13_fixed", "ab_13_c150", "ab_25_fixed", "tri_13_fixed", "tri_sic_13_fixed") if k in cs]
    label_map = {
        "ab_13_before": "0.0°\n(bef)",
        "ab_13_c060": "0.60°\nAB13",
        "ab_13_fixed": "0.75°\nAB13",
        "ab_13_c150": "1.50°\nAB13",
        "ab_25_fixed": "0.75°\nAB25",
        "tri_13_fixed": "0.75°\nTri13",
        "tri_sic_13_fixed": "0.75°\n+SiC",
    }
    labels = [label_map[k] for k in keys]
    x = np.arange(len(keys))
    bw = 0.26
    r1c_vals = [cs[k]["single"]["r_vs_1c"] for k in keys]
    r1a_s = [cs[k]["single"]["r_vs_1a"] for k in keys]
    r1a_t = [cs[k]["twin60"]["r_vs_1a"] for k in keys]
    ax_h1.bar(x - bw, r1c_vals, width=bw, color="#2563eb", label="vs MsSpec 1(c)")
    ax_h1.bar(x, r1a_s, width=bw, color="#d97706", label="vs Exp 1(a) single")
    ax_h1.bar(x + bw, r1a_t, width=bw, color="#0f766e", label="vs Exp 1(a) AB+BA")
    ax_h1.axhline(d["ms_1c_vs_exp_1a_r"], color="#0f172a", ls="--", lw=1.0, label=f"MsSpec vs 1(a) ({d['ms_1c_vs_exp_1a_r']:+.2f})")
    ax_h1.set_xticks(x)
    ax_h1.set_xticklabels(labels, fontsize=5.8)
    ax_h1.set_ylim(0.25, 0.90)
    ax_h1.set_ylabel("Pearson r", fontsize=7.8)
    ax_h1.set_title("(h) Summary & θ = 17.6° Ring Cut", fontweight="bold", fontsize=8.8, pad=5)
    ax_h1.legend(fontsize=5.2, loc="upper right", frameon=True, framealpha=0.92, ncol=2)
    ax_h1.tick_params(axis="y", labelsize=7.0)
    ax_h1.grid(axis="y", alpha=0.22)

    ax_h2 = fig.add_axes([0.735, y2 + 0.010, 0.235, 0.130])
    exp_ring = exp_1a[16:19]
    valid_col = np.any(np.isfinite(exp_ring), axis=0)
    raw_c17 = np.full(ph_f.size, np.nan, dtype=np.float64)
    raw_c17[valid_col] = np.nanmean(exp_ring[:, valid_col], axis=0)
    c17_exp = _norm_chi_pos(raw_c17)
    c17_tri = _norm_chi_pos(np.mean(mp["tri_13_fixed_al1a"][16:19], axis=0))
    c17_sic = _norm_chi_pos(np.mean(mp["tri_sic_13_fixed_al1a"][16:19], axis=0))
    ax_h2.plot(ph_f, c17_exp, "-", color="#0f172a", lw=1.35, label="Exp Fig. 1(a)")
    ax_h2.plot(ph_f, c17_tri, "-", color="#d97706", lw=1.35, label=f"Trilayer ({c_tri['single']['cut_17p6_r']:+.3f})")
    ax_h2.plot(ph_f, c17_sic, "--", color="#dc2626", lw=1.35, label=f"Tri+SiC ({c_sic['single']['cut_17p6_r']:+.3f})")
    ax_h2.axhline(0.0, color="#94a3b8", ls="--", lw=0.6)
    ax_h2.set_xlim(0.0, 360.0)
    ax_h2.set_ylim(-0.42, 1.15)
    ax_h2.set_xticks([0, 60, 120, 180, 240, 300, 360])
    ax_h2.set_xlabel("Azimuthal angle φ (°)", fontsize=7.6)
    ax_h2.set_ylabel("Norm. χ(φ)", fontsize=7.6)
    ax_h2.legend(fontsize=5.0, loc="upper center", ncol=3, frameon=True, framealpha=0.94, columnspacing=0.8, handlelength=1.4)
    ax_h2.tick_params(labelsize=6.9)
    ax_h2.grid(alpha=0.22)

    for p in (OUT_DIR / "fig_tricot2025_sic_and_cone_ablation.png", ART_DIR / "fig_tricot2025_sic_and_cone_ablation.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_tricot2025_sic_and_cone_ablation.png'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    if args.replot:
        d = json.loads((OUT_DIR / "tricot2025_sic_and_cone_ablation.json").read_text(encoding="utf-8"))
        plot_ablation(d)
    else:
        run_ablation()


if __name__ == "__main__":
    main()
