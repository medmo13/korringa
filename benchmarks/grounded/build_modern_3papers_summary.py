#!/usr/bin/env python3
"""Unified 3-Paper Benchmark Summary Builder (Tricot 2025, Taskin 2023, Frezza 2023).

Reads ONLY the already-verified JSON/NPZ outputs in ``final_v050/`` and generates:
  1. ``final_v050/modern_3papers_unified_summary.json``
  2. ``final_v050/fig_modern_3papers_unified_summary.png`` (also mirrored to ART_DIR)

Usage:
  python3 benchmarks/grounded/build_modern_3papers_summary.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT_DIR = _SCRIPT_DIR / "final_v050"
ART_DIR = Path("/home/mohammed/.gemini/antigravity/brain/a4e4456b-e779-4956-9a9e-7f1db198bf67")


def _norm_01(grid: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    fin = np.isfinite(grid)
    if not np.any(fin):
        return grid
    vals = grid[fin]
    lo, hi = float(np.percentile(vals, p_lo)), float(np.percentile(vals, p_hi))
    out = np.full_like(grid, np.nan, dtype=np.float64)
    out[fin] = np.clip((vals - lo) / max(hi - lo, 1e-30), 0.0, 1.0)
    return out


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
    ax.set_title(title, fontsize=8.0, fontweight="bold", pad=7.0)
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
    ax.set_title(title, fontsize=8.0, fontweight="bold", pad=7.0)
    return pcm


def _load_all() -> dict[str, Any]:
    return {
        "tricot_boss": json.loads((OUT_DIR / "boss_mlip_tricot2025_tblg.json").read_text(encoding="utf-8")),
        "tricot_conv": json.loads((OUT_DIR / "tricot2025_fmm_convergence.json").read_text(encoding="utf-8")),
        "tricot_abl": json.loads((OUT_DIR / "tricot2025_sic_and_cone_ablation.json").read_text(encoding="utf-8")),
        "taskin_boss": json.loads((OUT_DIR / "boss_mlip_taskin2023_fe3o4.json").read_text(encoding="utf-8")),
        "frezza_boss": json.loads((OUT_DIR / "boss_mlip_frezza2023_snse.json").read_text(encoding="utf-8")),
        "fresh_edac": json.loads((OUT_DIR / "taskin_frezza_fresh_edac.json").read_text(encoding="utf-8")),
        "tricot_npz": np.load(OUT_DIR / "tricot2025_maps.npz"),
        "taskin_npz": np.load(OUT_DIR / "taskin2023_maps.npz"),
        "frezza_npz": np.load(OUT_DIR / "frezza2023_maps.npz"),
    }


def build_summary_dict(raw: dict[str, Any]) -> dict[str, Any]:
    tb = raw["tricot_boss"]
    tc = raw["tricot_conv"]
    ta = raw["tricot_abl"]
    tk = raw["taskin_boss"]
    fz = raw["frezza_boss"]
    fe = raw["fresh_edac"]

    qst = tb["qc_solver_stats"]
    qc_vram_gib = round(float(qst["gpu_vram_mib"]) / 1024.0, 3)
    qc_dense_gib = float(qst["dense_mi_fp64_gib"])

    raz_rows = []
    for row in tc["razado"]:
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
        "title": "Unified Modern 2023-2025 3-Paper XPD Benchmark Summary (Korringa FmmOctree + Fresh EDAC + MF-BOSS + MACE-MP-0+D3)",
        "papers": {
            "tricot_2025": {
                "citation": "Tricot et al. (2025) JESRP / arXiv 2411.05581 — BLG / tBLG (C 1s, 638.6 eV & 100 eV QC)",
                "clusters": {
                    "ab_638eV": {"radius_A": 13.0, "n_atoms": 403, "l_max": 13},
                    "trilayer_638eV": {"radius_A": 13.0, "n_atoms": 607, "l_max": 13},
                    "qc_30deg_100eV": {"radius_A": 29.0, "n_atoms": 2016, "l_max": 8},
                    "razado_max_25A": raz_rows[-1],
                },
                "ab_13_c150_single_vs_ms_1c_r": ta["cases"]["ab_13_c150"]["single"]["r_vs_1c"],
                "ab_13_c150_twin60_vs_exp_1a_r": ta["cases"]["ab_13_c150"]["twin60"]["r_vs_1a"],
                "ms_1c_vs_exp_1a_r": round(float(ta["ms_1c_vs_exp_1a_r"]), 4),
                "qc_vs_ms_5e_r": round(float(tb["xpd_scores"]["korringa_qc_vs_ms_5e"]["r"]), 4),
                "qc_fmm_wall_s_bot": float(qst["wall_s_bot"]),
                "qc_vram_gib": qc_vram_gib,
                "qc_dense_mi_fp64_gib": qc_dense_gib,
                "qc_compression_x": round(qc_dense_gib / qc_vram_gib, 1),
                "razado_convergence": raz_rows,
                "boss_mlip": {
                    "dz_init_A": float(tb["dz_init_A"]),
                    "dz_opt_A": float(tb["dz_opt_A"]),
                    "dz_lit_A": float(tb["dz_lit_A"]),
                    "dz_mlip_ab_A": tb.get("dz_mlip_ab_A"),
                    "phd_init_rsi": round(float(tb["trace"][0]["r_exp"]), 4),
                    "phd_init_r": round(float(tb["trace"][0]["r_phd"]), 4),
                    "phd_opt_rsi": round(float(tb["phd_opt_score"]["rsi"]), 4),
                    "phd_opt_r": round(float(tb["phd_opt_score"]["r"]), 4),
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
    p1 = s["papers"]["tricot_2025"]
    p2 = s["papers"]["taskin_2023"]
    p3 = s["papers"]["frezza_2023"]

    tr_m = raw["tricot_npz"]
    tk_m = raw["taskin_npz"]
    fz_m = raw["frezza_npz"]

    fig = plt.figure(figsize=(17.8, 14.2), dpi=200)
    fig.suptitle(
        "Unified Modern 2023–2025 XPD Benchmark Summary — Tricot (2025), Taskin (2023), Frezza (2023)\n"
        "Korringa GPU FmmOctree vs. Published Ref & Fresh Local EDAC  |  MF-BOSS + MACE-MP-0+D3 Structure Recovery",
        fontsize=12.4, fontweight="bold", y=0.982,
    )

    # ── Row 1: 4 representative hero polar maps ──
    y1, h1, w1 = 0.676, 0.200, 0.168
    xs4 = [0.036, 0.284, 0.502, 0.750]

    ax_a = fig.add_axes([xs4[0], y1, w1, h1], projection="polar")
    pcm_a = _plot_polar_lin(
        ax_a, tr_m["th_f"], tr_m["ph_f"], _norm_01(tr_m["k_qc"]), "viridis", 0.0, 1.0,
        f"(a) Tricot 2025: 30° QC (100 eV)\n[2,016 at., {p1['qc_fmm_wall_s_bot']:.1f}s, {p1['qc_vram_gib']:.2f} vs {p1['qc_dense_mi_fp64_gib']:.0f} GiB]",
        th_max=60.0, ticks_th=(15.0, 30.0, 45.0), tick_color="#e2e8f0",
    )
    cax_a = fig.add_axes([xs4[0] + w1 + 0.022, y1 + 0.025, 0.008, h1 - 0.050])
    cb_a = fig.colorbar(pcm_a, cax=cax_a)
    cb_a.ax.tick_params(labelsize=6.0)
    cb_a.set_label("Norm. I", fontsize=6.4, labelpad=1.5)

    ax_b = fig.add_axes([xs4[1], y1, w1, h1], projection="polar")
    _plot_stereo(
        ax_b, tk_m["th_f"], tk_m["ph_f"], tk_m["sim_ag"], "gray", -1.0, 1.0,
        f"(b) Taskin 2023: S-2 As-Grown\n[r_Exp={p2['boss_mlip']['opt_ag_r']:+.3f}, r_Pub={p2['s2_as_grown']['kor_vs_pub_r']:+.3f}, {p2['s2_as_grown']['speedup_x']:.1f}×]",
        th_max=80.0, ticks_th=(30.0, 60.0),
    )

    ax_c = fig.add_axes([xs4[2], y1, w1, h1], projection="polar")
    pcm_c = _plot_stereo(
        ax_c, tk_m["th_f"], tk_m["ph_f"], tk_m["sim_pa"], "gray", -1.0, 1.0,
        f"(c) Taskin 2023: S-4/S-6 PA\n[r_Exp={p2['boss_mlip']['opt_pa_r']:+.3f}, r_Pub={p2['s6_post_annealed']['kor_vs_pub_r']:+.3f}, {p2['s6_post_annealed']['speedup_x']:.1f}×]",
        th_max=80.0, ticks_th=(30.0, 60.0),
    )
    cax_c = fig.add_axes([xs4[2] + w1 + 0.022, y1 + 0.025, 0.008, h1 - 0.050])
    cb_c = fig.colorbar(pcm_c, cax=cax_c)
    cb_c.ax.tick_params(labelsize=6.0)
    cb_c.set_label("χ_log", fontsize=6.4, labelpad=1.5)

    ax_d = fig.add_axes([xs4[3], y1, w1, h1], projection="polar")
    pcm_d = _plot_polar_lin(
        ax_d, fz_m["th_f"], fz_m["ph_f"], fz_m["opt"], "RdBu_r", -1.0, 1.0,
        f"(d) Frezza 2023: β-SnSe Sn 3d\n[r_Exp={p3['boss_mlip']['opt_r']:+.3f}, r_fEDAC={p3['edac_parity']['kor_vs_fedac_r']:+.3f}, {p3['edac_parity']['speedup_x']:.1f}×]",
        th_max=78.0, ticks_th=(30.0, 54.0, 70.0), tick_color="#334155",
    )
    cax_d = fig.add_axes([xs4[3] + w1 + 0.022, y1 + 0.025, 0.008, h1 - 0.050])
    cb_d = fig.colorbar(pcm_d, cax=cax_d)
    cb_d.ax.tick_params(labelsize=6.0)
    cb_d.set_label("χ_ring", fontsize=6.4, labelpad=1.5)

    # ── Row 2: Accuracy/Parity, Speedup, VRAM Compression ──
    y2, h2 = 0.356, 0.236
    rx3 = [0.058, 0.386, 0.706]
    rw3 = [0.268, 0.258, 0.254]

    # (e) Accuracy & Cross-Code Parity (Pearson r)
    ax_e = fig.add_axes([rx3[0], y2, rw3[0], h2])
    cats_e = ["Tricot AB\n(638 eV)", "Tricot\nRazado", "Taskin\nS-2 (AG)", "Taskin\nS-6 (PA)", "Frezza\nSn 3d"]
    xe = np.arange(len(cats_e))
    bw = 0.19
    pub_exp = [
        p1["ms_1c_vs_exp_1a_r"],
        np.nan,
        p2["s2_as_grown"]["pub_vs_exp_r"],
        p2["s6_post_annealed"]["pub_vs_exp_r"],
        p3["edac_parity"]["pub_vs_exp_r"],
    ]
    fed_exp = [
        np.nan,
        np.nan,
        p2["s2_as_grown"]["fedac_vs_exp_r"],
        p2["s6_post_annealed"]["fedac_vs_exp_r"],
        p3["edac_parity"]["fedac_vs_exp_r"],
    ]
    kor_exp = [
        p1["ab_13_c150_twin60_vs_exp_1a_r"],
        p1["razado_convergence"][-1]["r_5polar"],
        p2["boss_mlip"]["opt_ag_r"],
        p2["boss_mlip"]["opt_pa_r"],
        p3["boss_mlip"]["opt_r"],
    ]
    kor_peer = [
        p1["ab_13_c150_single_vs_ms_1c_r"],
        np.nan,
        p2["s2_as_grown"]["kor_vs_fedac_r"],
        p2["s6_post_annealed"]["kor_vs_fedac_r"],
        p3["edac_parity"]["kor_vs_fedac_r"],
    ]
    for off, vals, col, lbl in (
        (-1.5 * bw, pub_exp, "#64748b", "Pub Ref vs Exp"),
        (-0.5 * bw, fed_exp, "#f59e0b", "Fresh EDAC vs Exp"),
        (+0.5 * bw, kor_exp, "#2563eb", "Korringa vs Exp"),
        (+1.5 * bw, kor_peer, "#0f766e", "Korringa vs Peer"),
    ):
        clean = [0.0 if not np.isfinite(v) else v for v in vals]
        bars = ax_e.bar(xe + off, clean, width=bw, color=col, edgecolor="#0f172a", lw=0.45, label=lbl)
        for bi, orig in enumerate(vals):
            if not np.isfinite(orig):
                bars[bi].set_visible(False)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(cats_e, fontsize=6.6)
    ax_e.set_ylim(0.0, 1.24)
    ax_e.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.set_ylabel("Pearson r", fontsize=8.2)
    ax_e.set_title("(e) Accuracy vs. Exp & Cross-Code Parity", fontweight="bold", fontsize=8.8, pad=6)
    from matplotlib.patches import Patch
    ax_e.legend(
        handles=[
            Patch(facecolor="#64748b", edgecolor="#0f172a", lw=0.45, label="Pub Ref vs Exp"),
            Patch(facecolor="#f59e0b", edgecolor="#0f172a", lw=0.45, label="Fresh EDAC vs Exp"),
            Patch(facecolor="#2563eb", edgecolor="#0f172a", lw=0.45, label="Korringa vs Exp"),
            Patch(facecolor="#0f766e", edgecolor="#0f172a", lw=0.45, label="Korringa vs Peer"),
        ],
        fontsize=5.8, loc="upper center", ncol=2, frameon=True, framealpha=0.94,
    )
    ax_e.grid(axis="y", alpha=0.22)

    # (f) Wall-Time Speedup (log scale)
    ax_f = fig.add_axes([rx3[1], y2, rw3[1], h2])
    cats_f = ["Taskin S-2\n(406 at., l=12)", "Taskin S-6\n(530 at., l=12)", "Frezza Sn 3d\n(167 at., l=14)", "Tricot 30° QC\n(2,016 at., l=8)"]
    xf = np.arange(len(cats_f))
    bwf = 0.34
    t_edac = [
        p2["s2_as_grown"]["edac_wall_s"],
        p2["s6_post_annealed"]["edac_wall_s"],
        p3["edac_parity"]["edac_wall_s"],
        np.nan,
    ]
    t_kor = [
        p2["s2_as_grown"]["korringa_wall_s"],
        p2["s6_post_annealed"]["korringa_wall_s"],
        p3["edac_parity"]["korringa_wall_s"],
        p1["qc_fmm_wall_s_bot"],
    ]
    b_ed = ax_f.bar(xf[:3] - 0.5 * bwf, t_edac[:3], width=bwf, color="#dc2626", edgecolor="#0f172a", lw=0.5, label="Fresh CPU EDAC")
    b_kr = ax_f.bar(xf[:3] + 0.5 * bwf, t_kor[:3], width=bwf, color="#2563eb", edgecolor="#0f172a", lw=0.5, label="Korringa GPU FMM")
    ax_f.bar([xf[3]], [t_kor[3]], width=bwf, color="#2563eb", edgecolor="#0f172a", lw=0.5)
    for i, spx in enumerate((p2["s2_as_grown"]["speedup_x"], p2["s6_post_annealed"]["speedup_x"], p3["edac_parity"]["speedup_x"])):
        ax_f.text(xf[i], max(t_edac[i], t_kor[i]) * 1.24, f"{spx:.1f}×", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#b91c1c")
        ax_f.text(xf[i] - 0.5 * bwf, t_edac[i] * 0.5, f"{t_edac[i]:.0f}s", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
        ax_f.text(xf[i] + 0.5 * bwf, t_kor[i] * 1.18, f"{t_kor[i]:.2f}s", ha="center", va="bottom", fontsize=5.4, color="#1d4ed8", fontweight="bold")
    ax_f.text(xf[3], t_kor[3] * 1.25, f"{t_kor[3]:.1f}s\n(no MI/EDAC)", ha="center", va="bottom", fontsize=5.6, color="#1d4ed8", fontweight="bold")
    ax_f.set_yscale("log")
    ax_f.set_ylim(0.2, 650.0)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(cats_f, fontsize=6.4)
    ax_f.set_ylabel("Wall time (s, log scale)", fontsize=8.2)
    ax_f.set_title("(f) Wall-Time Speedup: Fresh EDAC vs. FMM", fontweight="bold", fontsize=8.8, pad=6)
    ax_f.legend(fontsize=6.0, loc="upper right", frameon=True, framealpha=0.94)
    ax_f.grid(axis="y", which="both", alpha=0.20)

    # (g) Memory Compression (Dense MI FP64 vs Korringa FmmOctree VRAM)
    ax_g = fig.add_axes([rx3[2], y2, rw3[2], h2])
    raz = p1["razado_convergence"]
    mem_labels = [f"R={int(r['radius_A'])}Å\n({r['n_atoms']})" for r in raz] + ["QC 29Å\n(2,016)"]
    dense_vals = [r["dense_mi_fp64_gib"] for r in raz] + [p1["qc_dense_mi_fp64_gib"]]
    vram_vals = [r["gpu_vram_gib"] for r in raz] + [p1["qc_vram_gib"]]
    comp_vals = [r["compression_x"] for r in raz] + [p1["qc_compression_x"]]
    xg = np.arange(len(mem_labels))
    bwg = 0.36
    ax_g.bar(xg - 0.5 * bwg, dense_vals, width=bwg, color="#7c3aed", edgecolor="#0f172a", lw=0.45, label="Dense MI (FP64 GiB)")
    ax_g.bar(xg + 0.5 * bwg, vram_vals, width=bwg, color="#0f766e", edgecolor="#0f172a", lw=0.45, label="Korringa FMM VRAM")
    for i in (0, 2, 4, 5):
        ax_g.text(xg[i], dense_vals[i] * 1.22, f"{comp_vals[i]:.0f}×", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#5b21b6")
    ax_g.set_yscale("log")
    ax_g.set_ylim(0.3, 1800.0)
    ax_g.set_xticks(xg)
    ax_g.set_xticklabels(mem_labels, fontsize=6.1)
    ax_g.set_ylabel("Memory (GiB, log scale)", fontsize=8.2)
    ax_g.set_title("(g) Memory Compression: Dense MI vs. FMM", fontweight="bold", fontsize=8.8, pad=6)
    ax_g.legend(fontsize=6.0, loc="upper left", frameon=True, framealpha=0.94)
    ax_g.grid(axis="y", which="both", alpha=0.20)

    # ── Row 3: Convergence, BOSS+MACE Fit Gain, Recovered Structures vs Lit ──
    y3, h3 = 0.058, 0.240

    # (h) FmmOctree Cluster-Size Convergence (Razado-Colambo BLG/SiC 326.1 eV)
    ax_h = fig.add_axes([rx3[0], y3, rw3[0], h3])
    ns = [r["n_atoms"] for r in raz]
    r5 = [r["r_5polar"] for r in raz]
    r37 = [r["r_37p5"] for r in raz]
    vgs = [r["gpu_vram_gib"] for r in raz]
    l1 = ax_h.plot(ns, r5, "-o", color="#2563eb", lw=1.7, ms=5.0, label="5-polar r vs Exp")
    l2 = ax_h.plot(ns, r37, "--s", color="#0f766e", lw=1.4, ms=4.2, label="θ=37.5° r vs Exp")
    ax_h.set_ylim(0.89, 0.96)
    ax_h.set_xlabel("Cluster size N (atoms, R = 13 → 25 Å)", fontsize=8.0)
    ax_h.set_ylabel("Pearson r (Razado-Colambo)", fontsize=8.0, color="#1d4ed8")
    ax_h.tick_params(axis="y", labelcolor="#1d4ed8", labelsize=7.0)
    ax_h.set_title("(h) FmmOctree Convergence (403 → 1,514 at.)", fontweight="bold", fontsize=8.8, pad=6)
    ax_h2 = ax_h.twinx()
    l3 = ax_h2.plot(ns, vgs, ":^", color="#dc2626", lw=1.5, ms=4.8, label="GPU VRAM (GiB)")
    ax_h2.set_ylim(0.6, 1.5)
    ax_h2.set_ylabel("GPU VRAM (GiB)", fontsize=7.8, color="#dc2626")
    ax_h2.tick_params(axis="y", labelcolor="#dc2626", labelsize=7.0)
    lns = l1 + l2 + l3
    ax_h.legend(lns, [l.get_label() for l in lns], fontsize=5.9, loc="lower right", frameon=True, framealpha=0.94)
    ax_h.grid(alpha=0.22)

    # (i) Joint BOSS + MACE-MP-0+D3 R_SI Reduction (Init -> Opt)
    ax_i = fig.add_axes([rx3[1], y3, rw3[1], h3])
    cats_i = ["Tricot PhD\n(Eq. 1)", "Taskin AG\n(S-2 dom.)", "Taskin PA\n(S-4/S-6)", "Frezza\nSn 3d"]
    xi = np.arange(len(cats_i))
    rsi_init = [
        p1["boss_mlip"]["phd_init_rsi"],
        p2["boss_mlip"]["init_ag_rsi"],
        p2["boss_mlip"]["init_pa_rsi"],
        p3["boss_mlip"]["init_rsi"],
    ]
    rsi_opt = [
        p1["boss_mlip"]["phd_opt_rsi"],
        p2["boss_mlip"]["opt_ag_rsi"],
        p2["boss_mlip"]["opt_pa_rsi"],
        p3["boss_mlip"]["opt_rsi"],
    ]
    bwi = 0.34
    ax_i.bar(xi - 0.5 * bwi, rsi_init, width=bwi, color="#94a3b8", edgecolor="#0f172a", lw=0.5, label="Initial guess")
    ax_i.bar(xi + 0.5 * bwi, rsi_opt, width=bwi, color="#16a34a", edgecolor="#0f172a", lw=0.5, label="Joint BOSS+MACE")
    for k in range(len(cats_i)):
        ax_i.text(xi[k] - 0.5 * bwi, rsi_init[k] + 0.018, f"{rsi_init[k]:.2f}", ha="center", va="bottom", fontsize=5.8, color="#334155")
        ax_i.text(xi[k] + 0.5 * bwi, rsi_opt[k] + 0.018, f"{rsi_opt[k]:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#15803d")
    ax_i.set_xticks(xi)
    ax_i.set_xticklabels(cats_i, fontsize=6.6)
    ax_i.set_ylim(0.0, 0.96)
    ax_i.set_ylabel("R_SI (lower is better)", fontsize=8.2)
    ax_i.set_title("(i) Joint BOSS + MACE-MP-0+D3 Fit Gain", fontweight="bold", fontsize=8.8, pad=6)
    ax_i.legend(fontsize=6.2, loc="upper right", frameon=True, framealpha=0.94)
    ax_i.grid(axis="y", alpha=0.22)

    # (j) Recovered Geometry vs Literature Targets (clean ratio chart + absolute labels)
    ax_j = fig.add_axes([rx3[2], y3, rw3[2], h3])
    geom_labels = [
        "Tricot\nd_z (Å)",
        "Frezza\nz_Sn-Au (Å)",
        "Frezza\nΔz_Se-Sn (Å)",
        "Frezza\nθ₁ (°)",
    ]
    opt_abs = [
        p1["boss_mlip"]["dz_opt_A"],
        p3["boss_mlip"]["z_au_opt_A"],
        p3["boss_mlip"]["dz_opt_A"],
        p3["boss_mlip"]["theta1_opt_deg"],
    ]
    lit_abs = [
        p1["boss_mlip"]["dz_lit_A"],
        p3["boss_mlip"]["z_au_lit_A"],
        p3["boss_mlip"]["dz_lit_A"],
        p3["boss_mlip"]["theta1_lit_deg"],
    ]
    ratio_pct = [100.0 * o / l for o, l in zip(opt_abs, lit_abs)]
    xj = np.arange(len(geom_labels))
    ax_j.axhline(100.0, color="#0f172a", ls="--", lw=1.0, label="Literature = 100%")
    bars_j = ax_j.bar(xj, ratio_pct, width=0.52, color=["#2563eb", "#0f766e", "#f59e0b", "#dc2626"], edgecolor="#0f172a", lw=0.5, alpha=0.88)
    for k, (ov, lv, rp) in enumerate(zip(opt_abs, lit_abs, ratio_pct)):
        unit = "°" if "θ" in geom_labels[k] else " Å"
        ax_j.text(xj[k], rp + 1.5, f"{ov:.2f}{unit}\n(lit {lv:.2f})", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0f172a")
    ax_j.text(
        0.98, 0.97,
        f"Taskin Fe₃O₄: Δz_S0={p2['boss_mlip']['dz_s0_opt_A']:+.3f} Å, f_deep={p2['boss_mlip']['f_deep_opt']:.2f}\n"
        f"MACE min: S-4/S-6 oct = 0.00 eV (+{p2['boss_mlip']['best_delta_e_mev_per_atom']:.2f} meV/at.)",
        transform=ax_j.transAxes, ha="right", va="top", fontsize=5.1,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.96),
    )
    ax_j.set_xticks(xj)
    ax_j.set_xticklabels(geom_labels, fontsize=6.4)
    ax_j.set_ylim(0.0, 148.0)
    ax_j.set_yticks([0, 25, 50, 75, 100, 125])
    ax_j.set_ylabel("Recovered / Literature (%)", fontsize=8.0)
    ax_j.set_title("(j) Recovered Structure vs. Literature", fontweight="bold", fontsize=8.8, pad=6)
    ax_j.legend(fontsize=5.6, loc="upper left", frameon=True, framealpha=0.94)
    ax_j.grid(axis="y", alpha=0.22)

    out_png = OUT_DIR / "fig_modern_3papers_unified_summary.png"
    for p in (out_png, ART_DIR / "fig_modern_3papers_unified_summary.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_png}", flush=True)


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
        f"Headline: speedup={h['speedup_range_x'][0]}–{h['speedup_range_x'][1]}x | "
        f"VRAM compression up to {h['vram_compression_max_x']}x | "
        f"fEDAC vs Pub r={h['fedac_vs_pub_range_r'][0]:.3f}–{h['fedac_vs_pub_range_r'][1]:.3f} | "
        f"Korringa vs fEDAC r={h['kor_vs_fedac_range_r'][0]:.3f}–{h['kor_vs_fedac_range_r'][1]:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
