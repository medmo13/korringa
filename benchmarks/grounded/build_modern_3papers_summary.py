#!/usr/bin/env python3
"""Unified Experimental XPD Benchmark Summary Builder (ZERO Simulation-Only Systems).

Combines ONLY real-experiment-validated benchmarks from ``final_v050/``:
  1. de Lima et al. (2020) — Corrugated 3.2 nm Moiré h-BN/Rh(111) (1,000 at., N 1s)
  2. Taskin et al. (2023)  — Ni_x Fe_{3-x} O_4 / Fe_3 O_4(001) (56-at. Fd-3m, 840 eV)
  3. Frezza et al. (2023)  — 2D β-SnSe / Au(111) (Sn 3d, 1001.6 eV, 50/50 0°+60° twin)
  4. Razado-Colambo et al. (2018) — BLG/SiC(0001) C 1s (326.1 eV, 403 -> 1,514 at.)

Outputs:
  1. ``final_v050/modern_3papers_unified_summary.json``
  2. ``final_v050/hbn_moire_opt_map.npz`` (cached 1,000-at. wire N 1s map)
  3. ``final_v050/fig_modern_3papers_unified_summary.png`` (also mirrored to ART_DIR)

Usage:
  python3 benchmarks/grounded/build_modern_3papers_summary.py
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
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT_DIR = _SCRIPT_DIR / "final_v050"
ART_DIR = Path(_ART)
HBN_CACHE = OUT_DIR / "hbn_moire_opt_map.npz"


def _load_or_compute_hbn_wire(z_pore: float, z_wire: float, *, n_atoms: int = 1000, l_max: int = 9) -> dict[str, Any]:
    """Load cached 1,000-atom h-BN/Rh(111) moiré wire N 1s map, or compute once on GPU."""
    if HBN_CACHE.exists():
        z = np.load(HBN_CACHE, allow_pickle=False)
        return {
            "th_f": z["th_f"],
            "ph_f": z["ph_f"],
            "chi_wire": z["chi_wire"],
            "wall_s": float(z["wall_s"]),
            "gpu_vram_mib": float(z["gpu_vram_mib"]),
            "n_atoms": int(z["n_atoms"]),
            "l_max": int(z["l_max"]),
            "propagator_used": str(z["propagator_used"]),
        }

    import korringa as kg
    import run_boss_moire_hbn_rh111 as hm

    cl = hm._build_moire_cluster("wire_hcp", z_pore, z_wire, n_atoms=n_atoms, l_max=l_max)
    th_src = np.arange(2.0, 86.0, 4.0)
    ph_w = np.arange(0.0, 120.0, 4.0)
    th_f = np.arange(0.0, 85.0, 1.0)
    ph_f = np.arange(360.0, dtype=np.float64)
    pot = kg.PotentialConfig(
        xc_model="hedin_lundqvist_complex", imfp_override_A=hm.IMFP_A,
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
    res = kg.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post).run(
        [hm.EK_WIRE], tg.ravel(), pg.ravel()
    )
    dt = time.perf_counter() - t0
    w_ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_src.size, ph_w.size)
    full_ig = np.tile(w_ig, (1, 3))
    ig_tw = (1.0 - hm.TWIN_FRAC) * full_ig + hm.TWIN_FRAC * np.roll(full_ig, int(round(60.0 / 4.0)), axis=1)
    rgi = hm._wrap_interp(th_src, np.arange(0.0, 360.0, 4.0), ig_tw, method="linear", fill_value=None)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    ig_1 = gaussian_filter(rgi(np.stack([TG, PG], axis=-1)), sigma=(hm.SIGMA_DEG, hm.SIGMA_DEG), mode=("reflect", "wrap"))
    mr = np.mean(ig_1, axis=1, keepdims=True)
    chi = (ig_1 - mr) / np.maximum(mr, 1e-30)
    idx_m = np.round(180.0 - np.arange(360)).astype(int) % 360
    chi_wire = 0.5 * (chi + chi[:, idx_m])

    # Global display normalization to [-1, 1] preserving radial structure
    sc = max(float(np.percentile(np.abs(chi_wire), 98)), 1e-12)
    chi_wire_disp = np.clip(chi_wire / sc, -1.0, 1.0)
    vram_mib = float(getattr(res, "gpu_vram_mib", 0.0))
    prop_used = str(getattr(res, "propagator_used", "FmmOctree"))

    np.savez_compressed(
        HBN_CACHE,
        th_f=th_f, ph_f=ph_f, chi_wire=chi_wire_disp,
        wall_s=np.float64(dt), gpu_vram_mib=np.float64(vram_mib),
        n_atoms=np.int32(cl.n_atoms), l_max=np.int32(l_max),
        propagator_used=np.asarray(prop_used),
    )
    print(f"Cached h-BN/Rh(111) wire map: N={cl.n_atoms}, l={l_max}, {dt:.2f}s, VRAM={vram_mib:.1f} MiB, prop={prop_used}", flush=True)
    return {
        "th_f": th_f, "ph_f": ph_f, "chi_wire": chi_wire_disp,
        "wall_s": float(dt), "gpu_vram_mib": vram_mib,
        "n_atoms": int(cl.n_atoms), "l_max": int(l_max),
        "propagator_used": prop_used,
    }


def _plot_polar_lin(
    ax: Any,
    th_1d: np.ndarray,
    ph_1d: np.ndarray,
    grid: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    title: str,
    *,
    th_max: float,
    ticks_th: tuple[float, ...],
    tick_color: str = "#334155",
) -> Any:
    ph_ext = np.radians(np.append(ph_1d, 360.0))
    g_ext = np.hstack([grid, grid[:, :1]])
    PM, RM = np.meshgrid(ph_ext, th_1d)
    ax.set_facecolor("#e5e7eb")
    pcm = ax.pcolormesh(PM, RM, np.ma.masked_invalid(g_ext), shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0.0, th_max)
    ax.set_rticks(list(ticks_th))
    ax.set_yticklabels([f"{int(t)}°" for t in ticks_th], fontsize=5.6, color=tick_color)
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=6.4)
    ax.tick_params(axis="x", pad=0.8)
    ax.grid(color="#64748b", alpha=0.35, ls="--", lw=0.50)
    ax.set_title(title, fontsize=7.9, fontweight="bold", pad=7.0)
    return pcm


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
    ax.set_yticklabels([f"{int(t)}°" for t in ticks_th], fontsize=5.6, color="#334155")
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=6.4)
    ax.tick_params(axis="x", pad=0.8)
    ax.grid(color="#64748b", alpha=0.35, ls="--", lw=0.50)
    ax.set_title(title, fontsize=7.9, fontweight="bold", pad=7.0)
    return pcm


def _load_all() -> dict[str, Any]:
    hb = json.loads((OUT_DIR / "boss_mlip_moire_hbn_rh111.json").read_text(encoding="utf-8"))
    j_hb = hb["verified_4way"]["joint"]
    hbn_wire = _load_or_compute_hbn_wire(
        float(j_hb["z_pore"]), float(j_hb["z_wire"]),
        n_atoms=int(hb["n_verify"]), l_max=int(hb["l_verify"]),
    )
    return {
        "hbn_boss": hb,
        "hbn_wire": hbn_wire,
        "razado_conv": json.loads((OUT_DIR / "tricot2025_fmm_convergence.json").read_text(encoding="utf-8"))["razado"],
        "taskin_boss": json.loads((OUT_DIR / "boss_mlip_taskin2023_fe3o4.json").read_text(encoding="utf-8")),
        "frezza_boss": json.loads((OUT_DIR / "boss_mlip_frezza2023_snse.json").read_text(encoding="utf-8")),
        "fresh_edac": json.loads((OUT_DIR / "taskin_frezza_fresh_edac.json").read_text(encoding="utf-8")),
        "taskin_npz": np.load(OUT_DIR / "taskin2023_maps.npz"),
        "frezza_npz": np.load(OUT_DIR / "frezza2023_maps.npz"),
    }


def build_summary_dict(raw: dict[str, Any]) -> dict[str, Any]:
    hb = raw["hbn_boss"]
    hw = raw["hbn_wire"]
    raz_raw = raw["razado_conv"]
    tk = raw["taskin_boss"]
    fz = raw["frezza_boss"]
    fe = raw["fresh_edac"]

    hb_flat = hb["verified_4way"]["flat_init"]
    hb_joint = hb["verified_4way"]["joint"]
    hb_n = int(hw["n_atoms"])
    hb_l = int(hw["l_max"])
    hb_dim = hb_n * (hb_l + 1) ** 2
    hb_dense_gib = round(hb_dim * hb_dim * 16 / (1024.0 ** 3), 1)
    hb_vram_gib = round(float(hw["gpu_vram_mib"]) / 1024.0, 3)

    raz_rows = []
    for row in raz_raw:
        vg = float(row["gpu_vram_mib"]) / 1024.0
        dg = float(row["dense_mi_fp64_gib"])
        raz_rows.append({
            "radius_A": float(row["radius_A"]),
            "n_atoms": int(row["n_atoms"]),
            "dense_mi_fp64_gib": round(dg, 1),
            "gpu_vram_gib": round(vg, 3),
            "compression_x": round(dg / vg, 1),
            "wall_s": round(float(row["wall_s"]), 2),
            "r_37p5": round(float(row["r_37p5"]), 4),
            "r_5polar": round(float(row["r_5polar"]), 4),
        })

    s2 = fe["taskin_s2"]
    s6 = fe["taskin_s6"]
    sn = fe["frezza_sn3d"]

    sp_s2 = round(float(s2["edac_info"]["wall_s"]) / float(s2["korringa_wall_s"]), 1)
    sp_s6 = round(float(s6["edac_info"]["wall_s"]) / float(s6["korringa_wall_s"]), 1)
    sp_sn = round(float(sn["edac_info"]["wall_s"]) / float(sn["korringa_wall_s"]), 1)

    best_tk_idx = min(range(len(tk["trace"])), key=lambda i: tk["trace"][i]["j"])
    tk_best_de_mev = round(float(tk["trace"][best_tk_idx]["delta_e"]) * 1000.0, 2)

    return {
        "title": "Unified Experimental XPD Benchmark Summary — h-BN/Rh(111) Moiré, Fe3O4(001), beta-SnSe/Au(111) & BLG/SiC(0001)",
        "papers": {
            "delima_2020_hbn_moire": {
                "citation": "de Lima et al. (2020) — Corrugated 3.2 nm Moiré h-BN/Rh(111) (N 1s XPD + PhD, 1,000 at.)",
                "n_atoms": hb_n,
                "l_max": hb_l,
                "propagator_used": hw["propagator_used"],
                "wire_wall_s": round(float(hw["wall_s"]), 2),
                "gpu_vram_gib": hb_vram_gib,
                "dense_mi_fp64_gib": hb_dense_gib,
                "compression_x": round(hb_dense_gib / max(hb_vram_gib, 1e-6), 1),
                "boss_mlip": {
                    "z_pore_opt_A": float(hb_joint["z_pore"]),
                    "z_pore_lit_A": 2.20,
                    "z_wire_opt_A": float(hb_joint["z_wire"]),
                    "z_wire_lit_A": 2.98,
                    "corrug_opt_A": float(hb_joint["corrug_A"]),
                    "delta_e_bn_mev": round(float(hb_joint["delta_e_bn"]) * 1000.0, 2),
                    "init_pore_win_rw": float(hb_flat["pore_win"]["rw"]),
                    "init_wire_full_rw": float(hb_flat["wire_full"]["rw"]),
                    "pore_win_rw": float(hb_joint["pore_win"]["rw"]),
                    "wire_full_rw": float(hb_joint["wire_full"]["rw"]),
                    "init_4obs_rsi": float(hb_flat["r_exp_4obs"]),
                    "opt_4obs_rsi": float(hb_joint["r_exp_4obs"]),
                    "init_phd_pore_rsi": float(hb_flat["phd_pore"]["rsi"]),
                    "opt_phd_pore_rsi": float(hb_joint["phd_pore"]["rsi"]),
                    "opt_phd_pore_r": float(hb_joint["phd_pore"]["r"]),
                },
            },
            "taskin_2023": {
                "citation": "Taskin et al. (2023) Phys. Rev. Materials 7, 055801 — Ni_x Fe_{3-x} O_4 / Fe_3 O_4(001) (56-at. Fd-3m, 840 eV)",
                "s2_as_grown": {
                    "n_atoms": int(s2["edac_info"]["n_atoms"]),
                    "l_max": int(s2["edac_info"]["l_max"]),
                    "edac_wall_s": float(s2["edac_info"]["wall_s"]),
                    "korringa_wall_s": float(s2["korringa_wall_s"]),
                    "speedup_x": sp_s2,
                    "pub_vs_exp_r": float(s2["pub_edac_vs_exp"]["r"]),
                    "fedac_vs_pub_r": float(s2["vs_pub_edac"]["r"]),
                    "fedac_vs_exp_r": float(s2["vs_exp"]["r"]),
                    "kor_vs_pub_r": float(s2["korringa_vs_pub"]["r"]),
                    "kor_vs_fedac_r": float(s2["korringa_vs_fresh_edac"]["r"]),
                    "kor_vs_exp_audit_r": float(s2["korringa_vs_exp"]["r"]),
                },
                "s6_post_annealed": {
                    "n_atoms": int(s6["edac_info"]["n_atoms"]),
                    "l_max": int(s6["edac_info"]["l_max"]),
                    "edac_wall_s": float(s6["edac_info"]["wall_s"]),
                    "korringa_wall_s": float(s6["korringa_wall_s"]),
                    "speedup_x": sp_s6,
                    "pub_vs_exp_r": float(s6["pub_edac_vs_exp"]["r"]),
                    "fedac_vs_pub_r": float(s6["vs_pub_edac"]["r"]),
                    "fedac_vs_exp_r": float(s6["vs_exp"]["r"]),
                    "kor_vs_pub_r": float(s6["korringa_vs_pub"]["r"]),
                    "kor_vs_fedac_r": float(s6["korringa_vs_fresh_edac"]["r"]),
                    "kor_vs_exp_audit_r": float(s6["korringa_vs_exp"]["r"]),
                },
                "boss_mlip": {
                    "dz_s0_opt_A": float(tk["dz_s0_opt_A"]),
                    "f_deep_opt": float(tk["f_deep_opt"]),
                    "best_delta_e_mev_per_atom": tk_best_de_mev,
                    "init_ag_r": round(float(tk["init_ag_score"]["r"]), 4),
                    "init_ag_rsi": round(float(tk["init_ag_score"]["rsi"]), 4),
                    "opt_ag_r": round(float(tk["ag_score"]["r"]), 4),
                    "opt_ag_rsi": round(float(tk["ag_score"]["rsi"]), 4),
                    "init_pa_r": round(float(tk["init_pa_score"]["r"]), 4),
                    "init_pa_rsi": round(float(tk["init_pa_score"]["rsi"]), 4),
                    "opt_pa_r": round(float(tk["pa_score"]["r"]), 4),
                    "opt_pa_rsi": round(float(tk["pa_score"]["rsi"]), 4),
                    "site_substitution_delta_e_eV": tk["site_substitution_delta_e_eV"],
                },
            },
            "frezza_2023": {
                "citation": "Frezza et al. (2023) J. Phys.: Condens. Matter 35, 335001 — 2D beta-SnSe / Au(111) (Sn 3d, 1001.6 eV, 50/50 0+60 twin)",
                "edac_parity": {
                    "n_atoms": int(sn["edac_info"]["n_atoms"]),
                    "l_max": int(sn["edac_info"]["l_max"]),
                    "edac_wall_s": float(sn["edac_info"]["wall_s"]),
                    "korringa_wall_s": float(sn["korringa_wall_s"]),
                    "speedup_x": sp_sn,
                    "pub_vs_exp_r": float(sn["pub_edac_vs_exp"]["r"]),
                    "fedac_vs_pub_r": float(sn["vs_pub_edac"]["r"]),
                    "fedac_vs_exp_r": float(sn["vs_exp"]["r"]),
                    "kor_vs_pub_r": float(sn["korringa_vs_pub"]["r"]),
                    "kor_vs_fedac_r": float(sn["korringa_vs_fresh_edac"]["r"]),
                    "kor_vs_exp_audit_r": float(sn["korringa_vs_exp"]["r"]),
                },
                "boss_mlip": {
                    "dz_opt_A": float(fz["dz_opt_A"]),
                    "dz_lit_A": 1.61,
                    "z_au_opt_A": float(fz["z_au_opt_A"]),
                    "z_au_lit_A": 2.40,
                    "theta1_opt_deg": float(fz["theta1_opt_deg"]),
                    "theta1_lit_deg": 54.0,
                    "init_r": round(float(fz["init_score"]["r"]), 4),
                    "init_rsi": round(float(fz["init_score"]["rsi"]), 4),
                    "opt_r": round(float(fz["opt_score"]["r"]), 4),
                    "opt_rsi": round(float(fz["opt_score"]["rsi"]), 4),
                },
            },
            "razado_colambo_2018": {
                "citation": "Razado-Colambo et al. (2018) — Experimental BLG/SiC(0001) C 1s (326.1 eV, 5-polar azimuthal scans)",
                "convergence": raz_rows,
            },
        },
        "headline": {
            "speedup_range_x": [min(sp_s2, sp_s6, sp_sn), max(sp_s2, sp_s6, sp_sn)],
            "vram_compression_max_x": max(r["compression_x"] for r in raz_rows),
            "fedac_vs_pub_range_r": [
                min(s2["vs_pub_edac"]["r"], s6["vs_pub_edac"]["r"], sn["vs_pub_edac"]["r"]),
                max(s2["vs_pub_edac"]["r"], s6["vs_pub_edac"]["r"], sn["vs_pub_edac"]["r"]),
            ],
            "kor_vs_fedac_range_r": [
                min(s2["korringa_vs_fresh_edac"]["r"], s6["korringa_vs_fresh_edac"]["r"], sn["korringa_vs_fresh_edac"]["r"]),
                max(s2["korringa_vs_fresh_edac"]["r"], s6["korringa_vs_fresh_edac"]["r"], sn["korringa_vs_fresh_edac"]["r"]),
            ],
        },
    }


def plot_unified_summary(raw: dict[str, Any], s: dict[str, Any]) -> None:
    p1 = s["papers"]["delima_2020_hbn_moire"]
    p2 = s["papers"]["taskin_2023"]
    p3 = s["papers"]["frezza_2023"]
    p4 = s["papers"]["razado_colambo_2018"]

    hw = raw["hbn_wire"]
    tk_m = raw["taskin_npz"]
    fz_m = raw["frezza_npz"]

    fig = plt.figure(figsize=(17.8, 13.4), dpi=200)

    # Row 1: experimental XPD reference cases
    y1, h1, w1 = 0.718, 0.212, 0.168
    xs4 = [0.036, 0.284, 0.502, 0.750]

    ax_a = fig.add_axes([xs4[0], y1, w1, h1], projection="polar")
    pcm_a = _plot_stereo(
        ax_a, hw["th_f"], hw["ph_f"], hw["chi_wire"], "RdBu_r", -1.0, 1.0,
        f"(a) h-BN/Rh(111) wire N 1s\n($N={p1['n_atoms']:,}$, $z={p1['boss_mlip']['z_wire_opt_A']:.2f}$ Å)",
        th_max=80.0, ticks_th=(30.0, 60.0),
    )
    cax_a = fig.add_axes([xs4[0] + w1 + 0.022, y1 + 0.025, 0.008, h1 - 0.050])
    cb_a = fig.colorbar(pcm_a, cax=cax_a)
    cb_a.ax.tick_params(labelsize=6.0)
    cb_a.set_label(r"$\chi_{\mathrm{wire}}$", fontsize=6.4, labelpad=1.5)

    ax_b = fig.add_axes([xs4[1], y1, w1, h1], projection="polar")
    _plot_stereo(
        ax_b, tk_m["th_f"], tk_m["ph_f"], tk_m["sim_ag"], "gray", -1.0, 1.0,
        f"(b) Fe$_3$O$_4$(001) S-2 (as-grown)\n($r_{{\\mathrm{{fixed}}}}={p2['s2_as_grown']['kor_vs_exp_audit_r']:+.3f}$, $r_{{\\mathrm{{EDAC}}}}={p2['s2_as_grown']['kor_vs_fedac_r']:+.3f}$)",
        th_max=80.0, ticks_th=(30.0, 60.0),
    )

    ax_c = fig.add_axes([xs4[2], y1, w1, h1], projection="polar")
    pcm_c = _plot_stereo(
        ax_c, tk_m["th_f"], tk_m["ph_f"], tk_m["sim_pa"], "gray", -1.0, 1.0,
        f"(c) Fe$_3$O$_4$(001) S-4/S-6 (annealed)\n($r_{{\\mathrm{{fixed}}}}={p2['s6_post_annealed']['kor_vs_exp_audit_r']:+.3f}$, $r_{{\\mathrm{{EDAC}}}}={p2['s6_post_annealed']['kor_vs_fedac_r']:+.3f}$)",
        th_max=80.0, ticks_th=(30.0, 60.0),
    )
    cax_c = fig.add_axes([xs4[2] + w1 + 0.022, y1 + 0.025, 0.008, h1 - 0.050])
    cb_c = fig.colorbar(pcm_c, cax=cax_c)
    cb_c.ax.tick_params(labelsize=6.0)
    cb_c.set_label(r"$\chi_{\log}$", fontsize=6.4, labelpad=1.5)

    ax_d = fig.add_axes([xs4[3], y1, w1, h1], projection="polar")
    pcm_d = _plot_polar_lin(
        ax_d, fz_m["th_f"], fz_m["ph_f"], fz_m["opt"], "RdBu_r", -1.0, 1.0,
        f"(d) $\\beta$-SnSe/Au(111) Sn 3d\n($r_{{\\mathrm{{fixed}}}}={p3['edac_parity']['kor_vs_exp_audit_r']:+.3f}$, $r_{{\\mathrm{{ref}}}}={p3['boss_mlip']['opt_r']:+.3f}$)",
        th_max=78.0, ticks_th=(30.0, 54.0, 70.0), tick_color="#334155",
    )
    cax_d = fig.add_axes([xs4[3] + w1 + 0.022, y1 + 0.025, 0.008, h1 - 0.050])
    cb_d = fig.colorbar(pcm_d, cax=cax_d)
    cb_d.ax.tick_params(labelsize=6.0)
    cb_d.set_label(r"$\chi_{\mathrm{ring}}$", fontsize=6.4, labelpad=1.5)

    # Row 2: agreement/parity, wall time, memory footprint
    y2, h2 = 0.376, 0.250
    rx3 = [0.058, 0.386, 0.706]
    rw3 = [0.268, 0.258, 0.254]

    # (e) Accuracy vs. Experiment & Cross-Code Parity (fixed vs. refined explicitly separated)
    ax_e = fig.add_axes([rx3[0], y2, rw3[0], h2])
    cats_e = ["h-BN\nPore", "h-BN\nWire", "BLG/SiC\n(C 1s)", "Fe$_3$O$_4$\nS-2", "Fe$_3$O$_4$\nS-6", "SnSe\nSn 3d"]
    xe = np.arange(len(cats_e))
    bw = 0.16
    pub_exp = [
        np.nan, np.nan, np.nan,
        p2["s2_as_grown"]["pub_vs_exp_r"],
        p2["s6_post_annealed"]["pub_vs_exp_r"],
        p3["edac_parity"]["pub_vs_exp_r"],
    ]
    fed_exp = [
        np.nan, np.nan, np.nan,
        p2["s2_as_grown"]["fedac_vs_exp_r"],
        p2["s6_post_annealed"]["fedac_vs_exp_r"],
        p3["edac_parity"]["fedac_vs_exp_r"],
    ]
    kor_fixed = [
        p1["boss_mlip"]["init_pore_win_rw"],
        p1["boss_mlip"]["init_wire_full_rw"],
        p4["convergence"][-1]["r_5polar"],
        p2["s2_as_grown"]["kor_vs_exp_audit_r"],
        p2["s6_post_annealed"]["kor_vs_exp_audit_r"],
        p3["edac_parity"]["kor_vs_exp_audit_r"],
    ]
    kor_ref = [
        p1["boss_mlip"]["pore_win_rw"],
        p1["boss_mlip"]["wire_full_rw"],
        np.nan,
        p2["boss_mlip"]["opt_ag_r"],
        p2["boss_mlip"]["opt_pa_r"],
        p3["boss_mlip"]["opt_r"],
    ]
    kor_peer = [
        np.nan, np.nan, np.nan,
        p2["s2_as_grown"]["kor_vs_fedac_r"],
        p2["s6_post_annealed"]["kor_vs_fedac_r"],
        p3["edac_parity"]["kor_vs_fedac_r"],
    ]
    for off, vals, col in (
        (-2.0 * bw, pub_exp, "#64748b"),
        (-1.0 * bw, fed_exp, "#f59e0b"),
        (0.0 * bw, kor_fixed, "#93c5fd"),
        (+1.0 * bw, kor_ref, "#2563eb"),
        (+2.0 * bw, kor_peer, "#0f766e"),
    ):
        clean = [0.0 if not np.isfinite(v) else v for v in vals]
        bars = ax_e.bar(xe + off, clean, width=bw, color=col, edgecolor="#0f172a", lw=0.42)
        for bi, orig in enumerate(vals):
            if not np.isfinite(orig):
                bars[bi].set_visible(False)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(cats_e, fontsize=6.1)
    ax_e.set_ylim(0.0, 1.28)
    ax_e.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.set_ylabel(r"Agreement ($r$ or $1 - R_{\mathrm{SI}}$)", fontsize=7.9)
    ax_e.set_title("(e) Experimental agreement and code parity", fontweight="bold", fontsize=8.8, pad=6)
    ax_e.legend(
        handles=[
            Patch(facecolor="#64748b", edgecolor="#0f172a", lw=0.42, label="Lit. EDAC vs. Exp."),
            Patch(facecolor="#f59e0b", edgecolor="#0f172a", lw=0.42, label="EDAC (fixed) vs. Exp."),
            Patch(facecolor="#93c5fd", edgecolor="#0f172a", lw=0.42, label="Korringa (fixed) vs. Exp."),
            Patch(facecolor="#2563eb", edgecolor="#0f172a", lw=0.42, label="Korringa (refined) vs. Exp."),
            Patch(facecolor="#0f766e", edgecolor="#0f172a", lw=0.42, label="Korringa vs. EDAC"),
        ],
        fontsize=5.3, loc="upper center", ncol=2, frameon=True, framealpha=0.94,
    )
    ax_e.grid(axis="y", alpha=0.22)

    # (f) Wall-Time Comparison (CPU EDAC vs Korringa GPU FMM)
    ax_f = fig.add_axes([rx3[1], y2, rw3[1], h2])
    cats_f = ["Fe$_3$O$_4$ S-2\n(406 at., $\\ell=12$)", "Fe$_3$O$_4$ S-6\n(530 at., $\\ell=12$)", "SnSe Sn 3d\n(167 at., $\\ell=14$)", f"h-BN Moir\\'e\n({p1['n_atoms']:,} at., $\\ell={p1['l_max']}$)""".replace("\\'", "é")]
    xf = np.arange(len(cats_f))
    bwf = 0.34
    t_edac = [
        p2["s2_as_grown"]["edac_wall_s"],
        p2["s6_post_annealed"]["edac_wall_s"],
        p3["edac_parity"]["edac_wall_s"],
    ]
    t_kor = [
        p2["s2_as_grown"]["korringa_wall_s"],
        p2["s6_post_annealed"]["korringa_wall_s"],
        p3["edac_parity"]["korringa_wall_s"],
        p1["wire_wall_s"],
    ]
    ax_f.bar(xf[:3] - 0.5 * bwf, t_edac, width=bwf, color="#dc2626", edgecolor="#0f172a", lw=0.5, label="EDAC (CPU)")
    ax_f.bar(xf[:3] + 0.5 * bwf, t_kor[:3], width=bwf, color="#2563eb", edgecolor="#0f172a", lw=0.5, label="Korringa (GPU)")
    ax_f.bar([xf[3]], [t_kor[3]], width=bwf, color="#2563eb", edgecolor="#0f172a", lw=0.5)
    for i in range(3):
        ax_f.text(xf[i] - 0.5 * bwf, t_edac[i] * 1.15, f"{t_edac[i]:.0f} s", ha="center", va="bottom", fontsize=5.8, color="#991b1b", fontweight="bold")
        ax_f.text(xf[i] + 0.5 * bwf, t_kor[i] * 1.18, f"{t_kor[i]:.2f} s", ha="center", va="bottom", fontsize=5.6, color="#1d4ed8", fontweight="bold")
    ax_f.text(xf[3], t_kor[3] * 1.22, f"{t_kor[3]:.1f} s\nFMM", ha="center", va="bottom", fontsize=5.6, color="#1d4ed8", fontweight="bold")
    ax_f.set_yscale("log")
    ax_f.set_ylim(0.2, 650.0)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(cats_f, fontsize=6.2)
    ax_f.set_ylabel("Wall time [s]", fontsize=8.2)
    ax_f.set_title("(f) Wall-clock time comparison", fontweight="bold", fontsize=8.8, pad=6)
    ax_f.legend(fontsize=6.0, loc="upper right", frameon=True, framealpha=0.94)
    ax_f.grid(axis="y", which="both", alpha=0.20)

    # (g) Memory Footprint (Dense MI FP64 vs Korringa GPU VRAM)
    ax_g = fig.add_axes([rx3[2], y2, rw3[2], h2])
    raz = p4["convergence"]
    mem_labels = [f"BLG {int(r['radius_A'])} Å\n({r['n_atoms']})" for r in raz] + [f"h-BN\n({p1['n_atoms']:,})"]
    dense_vals = [r["dense_mi_fp64_gib"] for r in raz] + [p1["dense_mi_fp64_gib"]]
    vram_vals = [r["gpu_vram_gib"] for r in raz] + [p1["gpu_vram_gib"]]
    xg = np.arange(len(mem_labels))
    bwg = 0.36
    ax_g.bar(xg - 0.5 * bwg, dense_vals, width=bwg, color="#7c3aed", edgecolor="#0f172a", lw=0.45, label="Dense FP64 [GiB]")
    ax_g.bar(xg + 0.5 * bwg, vram_vals, width=bwg, color="#0f766e", edgecolor="#0f172a", lw=0.45, label="Korringa GPU VRAM [GiB]")
    for i in (0, 2, 4, 5):
        ax_g.text(xg[i] - 0.5 * bwg, dense_vals[i] * 1.18, f"{dense_vals[i]:.0f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#5b21b6")
        ax_g.text(xg[i] + 0.5 * bwg, vram_vals[i] * 1.18, f"{vram_vals[i]:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#0f766e")
    ax_g.set_yscale("log")
    ax_g.set_ylim(0.3, 1800.0)
    ax_g.set_xticks(xg)
    ax_g.set_xticklabels(mem_labels, fontsize=6.0)
    ax_g.set_ylabel("Memory [GiB]", fontsize=8.2)
    ax_g.set_title("(g) Memory footprint", fontweight="bold", fontsize=8.8, pad=6)
    ax_g.legend(fontsize=6.0, loc="upper left", frameon=True, framealpha=0.94)
    ax_g.grid(axis="y", which="both", alpha=0.20)

    # Row 3: convergence, refinement R_SI, recovered geometry
    y3, h3 = 0.060, 0.250

    ax_h = fig.add_axes([rx3[0], y3, rw3[0], h3])
    ns = [r["n_atoms"] for r in raz]
    r5 = [r["r_5polar"] for r in raz]
    r37 = [r["r_37p5"] for r in raz]
    vgs = [r["gpu_vram_gib"] for r in raz]
    l1 = ax_h.plot(ns, r5, "-o", color="#2563eb", lw=1.7, ms=5.0, label="5-polar r")
    l2 = ax_h.plot(ns, r37, "--s", color="#0f766e", lw=1.4, ms=4.2, label="θ=37.5° r")
    ax_h.set_ylim(0.89, 0.96)
    ax_h.set_xlabel(r"Cluster size $N$ [atoms] ($R = 13 \to 25$ Å)", fontsize=8.0)
    ax_h.set_ylabel(r"Pearson $r$", fontsize=8.0, color="#1d4ed8")
    ax_h.tick_params(axis="y", labelcolor="#1d4ed8", labelsize=7.0)
    ax_h.set_title("(h) Cluster-size convergence (BLG/SiC)", fontweight="bold", fontsize=8.8, pad=6)
    ax_h2 = ax_h.twinx()
    l3 = ax_h2.plot(ns, vgs, ":^", color="#dc2626", lw=1.5, ms=4.8, label="GPU VRAM [GiB]")
    ax_h2.set_ylim(0.6, 1.5)
    ax_h2.set_ylabel("GPU VRAM [GiB]", fontsize=7.8, color="#dc2626")
    ax_h2.tick_params(axis="y", labelcolor="#dc2626", labelsize=7.0)
    lns = l1 + l2 + l3
    ax_h.legend(lns, [l.get_label() for l in lns], fontsize=5.9, loc="lower right", frameon=True, framealpha=0.94)
    ax_h.grid(alpha=0.22)

    # (i) Joint BOSS + MACE-MP-0+D3 Experimental Fit Gain (R_SI: Init -> Opt)
    ax_i = fig.add_axes([rx3[1], y3, rw3[1], h3])
    cats_i = ["h-BN\n4-obs", "h-BN\nPhD Pore", "Fe$_3$O$_4$\nS-2", "Fe$_3$O$_4$\nS-6", "SnSe\nSn 3d"]
    xi = np.arange(len(cats_i))
    rsi_init = [
        p1["boss_mlip"]["init_4obs_rsi"],
        p1["boss_mlip"]["init_phd_pore_rsi"],
        p2["boss_mlip"]["init_ag_rsi"],
        p2["boss_mlip"]["init_pa_rsi"],
        p3["boss_mlip"]["init_rsi"],
    ]
    rsi_opt = [
        p1["boss_mlip"]["opt_4obs_rsi"],
        p1["boss_mlip"]["opt_phd_pore_rsi"],
        p2["boss_mlip"]["opt_ag_rsi"],
        p2["boss_mlip"]["opt_pa_rsi"],
        p3["boss_mlip"]["opt_rsi"],
    ]
    bwi = 0.34
    ax_i.bar(xi - 0.5 * bwi, rsi_init, width=bwi, color="#94a3b8", edgecolor="#0f172a", lw=0.5, label="Initial")
    ax_i.bar(xi + 0.5 * bwi, rsi_opt, width=bwi, color="#16a34a", edgecolor="#0f172a", lw=0.5, label="XPD + MACE-D3")
    for k in range(len(cats_i)):
        ax_i.text(xi[k] - 0.5 * bwi, rsi_init[k] + 0.015, f"{rsi_init[k]:.2f}", ha="center", va="bottom", fontsize=5.6, color="#334155")
        ax_i.text(xi[k] + 0.5 * bwi, rsi_opt[k] + 0.015, f"{rsi_opt[k]:.2f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#15803d")
    ax_i.set_xticks(xi)
    ax_i.set_xticklabels(cats_i, fontsize=6.2)
    ax_i.set_ylim(0.0, 0.64)
    ax_i.set_ylabel(r"$R_{\mathrm{SI}}$", fontsize=8.2)
    ax_i.set_title(r"(i) Structure-refinement $R_{\mathrm{SI}}$", fontweight="bold", fontsize=8.8, pad=6)
    ax_i.legend(fontsize=6.2, loc="upper right", frameon=True, framealpha=0.94)
    ax_i.grid(axis="y", alpha=0.22)

    # (j) Recovered Experimental Geometry vs Literature
    ax_j = fig.add_axes([rx3[2], y3, rw3[2], h3])
    geom_labels = [
        "h-BN\n$z_{\\mathrm{pore}}$ [Å]",
        "h-BN\n$z_{\\mathrm{wire}}$ [Å]",
        "SnSe\n$z_{\\mathrm{Sn-Au}}$ [Å]",
        "SnSe\n$\\Delta z$ [Å]",
        "SnSe\n$\\theta_1$ [°]",
    ]
    opt_abs = [
        p1["boss_mlip"]["z_pore_opt_A"],
        p1["boss_mlip"]["z_wire_opt_A"],
        p3["boss_mlip"]["z_au_opt_A"],
        p3["boss_mlip"]["dz_opt_A"],
        p3["boss_mlip"]["theta1_opt_deg"],
    ]
    lit_abs = [
        p1["boss_mlip"]["z_pore_lit_A"],
        p1["boss_mlip"]["z_wire_lit_A"],
        p3["boss_mlip"]["z_au_lit_A"],
        p3["boss_mlip"]["dz_lit_A"],
        p3["boss_mlip"]["theta1_lit_deg"],
    ]
    ratio_pct = [100.0 * o / l for o, l in zip(opt_abs, lit_abs)]
    xj = np.arange(len(geom_labels))
    ax_j.axhline(100.0, color="#0f172a", ls="--", lw=1.0, label="Literature = 100%")
    ax_j.bar(xj, ratio_pct, width=0.56, color=["#2563eb", "#60a5fa", "#0f766e", "#f59e0b", "#dc2626"], edgecolor="#0f172a", lw=0.5, alpha=0.90)
    for k, (ov, lv, rp) in enumerate(zip(opt_abs, lit_abs, ratio_pct)):
        unit = "°" if "theta_1" in geom_labels[k] else " Å"
        ax_j.text(xj[k], rp + 1.8, f"{ov:.2f}{unit}\n(lit {lv:.2f})", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#0f172a")
    ax_j.set_xticks(xj)
    ax_j.set_xticklabels(geom_labels, fontsize=5.9)
    ax_j.set_ylim(0.0, 132.0)
    ax_j.set_yticks([0, 25, 50, 75, 100, 125])
    ax_j.set_ylabel("Recovered / Literature [%]", fontsize=8.0)
    ax_j.set_title("(j) Recovered geometry vs. literature", fontweight="bold", fontsize=8.8, pad=6)
    ax_j.legend(fontsize=5.5, loc="upper left", frameon=True, framealpha=0.94)
    ax_j.grid(axis="y", alpha=0.22)

    import csv
    out_png = OUT_DIR / "fig_modern_3papers_unified_summary.png"
    out_pdf = OUT_DIR / "fig_modern_3papers_unified_summary.pdf"
    out_csv = OUT_DIR / "fig_modern_3papers_unified_summary.csv"
    fig.savefig(out_pdf)
    for p in (out_png, ART_DIR / "fig_modern_3papers_unified_summary.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["system", "lit_edac_vs_exp", "edac_fixed_vs_exp", "korringa_fixed_vs_exp", "korringa_refined_vs_exp", "korringa_vs_edac"])
        w.writeheader()
        for k, name in enumerate(["hbn_pore", "hbn_wire", "blg_sic", "fe3o4_s2", "fe3o4_s6", "snse_sn3d"]):
            w.writerow({
                "system": name,
                "lit_edac_vs_exp": "" if not np.isfinite(pub_exp[k]) else f"{pub_exp[k]:.4f}",
                "edac_fixed_vs_exp": "" if not np.isfinite(fed_exp[k]) else f"{fed_exp[k]:.4f}",
                "korringa_fixed_vs_exp": "" if not np.isfinite(kor_fixed[k]) else f"{kor_fixed[k]:.4f}",
                "korringa_refined_vs_exp": "" if not np.isfinite(kor_ref[k]) else f"{kor_ref[k]:.4f}",
                "korringa_vs_edac": "" if not np.isfinite(kor_peer[k]) else f"{kor_peer[k]:.4f}",
            })
    print(f"Saved: {out_png}, {out_pdf}, {out_csv}", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = _load_all()
    summary = build_summary_dict(raw)
    out_json = OUT_DIR / "modern_3papers_unified_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {out_json}", flush=True)
    plot_unified_summary(raw, summary)
    h = summary["headline"]
    print(
        f"Headline (EXP-ONLY): speedup={h['speedup_range_x'][0]}–{h['speedup_range_x'][1]}x | "
        f"VRAM compression up to {h['vram_compression_max_x']}x | "
        f"fEDAC vs Pub r={h['fedac_vs_pub_range_r'][0]:.3f}–{h['fedac_vs_pub_range_r'][1]:.3f} | "
        f"Korringa vs fEDAC r={h['kor_vs_fedac_range_r'][0]:.3f}–{h['kor_vs_fedac_range_r'][1]:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
