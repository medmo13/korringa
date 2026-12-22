#!/usr/bin/env python3
"""Plot all 6 Literature-Aligned Canonical Benchmark Figures (B1-B6).

Reads:
  benchmarks/grounded/final_v050/lit_bench_B1_B6.json

Writes:
  benchmarks/grounded/final_v050/fig_B1_dimer_convergence.png
  benchmarks/grounded/final_v050/fig_B2_convergence_laws.png
  benchmarks/grounded/final_v050/fig_B3_polar_forward_scattering.png
  benchmarks/grounded/final_v050/fig_B4_stereographic_w110o.png
  benchmarks/grounded/final_v050/fig_B5_scanned_energy_phd_rdz.png
  benchmarks/grounded/final_v050/fig_B6_solver_pareto_crossover.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter

_OUT = Path(__file__).resolve().parent / "final_v050"
_JSON = _OUT / "lit_bench_B1_B6.json"


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.4,
        "figure.dpi": 160,
        "lines.linewidth": 1.75,
    })


def plot_b1(b1: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.4), constrained_layout=True)
    # (a) C2 dimer EDAC Fig. 2
    ax = axes[0]
    c2 = b1["c2_dimer"]
    orders = np.asarray(c2["orders"], dtype=float)
    exact = float(c2["edac_exact"])
    ax.axhline(exact, color="black", lw=1.6, ls="--", label=f"EDAC/Korringa exact ({exact:.4f})")
    styles = [
        ("edac_jacobi", "EDAC Jacobi", "#d62728", "s", "-"),
        ("edac_recursion", "EDAC recursion", "#2ca02c", "o", "-"),
        ("cbs", "Korringa cbs", "#9467bd", "^", "--"),
        ("fgmres_tree", "Korringa fgmres_tree", "#1f77b4", "d", "-"),
        ("block_pcocr", "Korringa block_pcocr", "#ff7f0e", "v", "-."),
        ("tree_cheb4_rre", "Korringa tree_cheb4_rre", "#17becf", "P", ":"),
    ]
    for key, lbl, col, mk, ls in styles:
        vals = [np.nan if v is None else float(v) for v in c2["curves"].get(key, [])]
        if vals and any(np.isfinite(vals)):
            # Clip wild Jacobi divergence visually while marking it
            arr = np.asarray(vals, dtype=float)
            arr_plot = np.clip(arr, 0.0, exact * 3.5)
            ax.plot(orders, arr_plot, color=col, marker=mk, ls=ls, ms=4.5, label=lbl, alpha=0.92)
    ax.set_xlabel("Iteration / Scattering Order n")
    ax.set_ylabel("Forward-Scattering Intensity (arb. u.)")
    ax.set_title("(a) C₂ Dimer (d=1.2 Å, 15 eV, C 1s) — EDAC Fig. 2", fontweight="bold")
    ax.set_ylim(0.11, 0.24)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (b) MSCD Fig. 7 — 2-atom dimer s/p/d/f 0..180 deg
    ax = axes[1]
    colors = {"1s": "#1f77b4", "2p": "#ff7f0e", "3d": "#2ca02c", "4f": "#d62728"}
    offsets = {"1s": 3.0, "2p": 2.0, "3d": 1.0, "4f": 0.0}
    for core in ("1s", "2p", "3d", "4f"):
        rec = b1["mscd_fig7"].get(core)
        if not rec:
            continue
        th = np.asarray(rec["theta_deg"])
        ed = np.asarray(rec["edac"])
        kk = np.asarray(rec["korringa"])
        sc = max(float(np.max(ed)), 1e-30)
        off = offsets[core]
        ax.plot(th, ed / sc * 0.8 + off, color=colors[core], lw=2.3, alpha=0.85, label=f"{rec['label']} EDAC vs K (R_I={rec['R_I']:.1e})")
        ax.plot(th, kk / sc * 0.8 + off, color="black", lw=1.0, ls="--", marker="o", ms=2.2, markevery=3)
    ax.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax.set_yticklabels(["f (W₂ 4f)", "d (Cu₂ 3d)", "p (Cu₂ 2p)", "s (Cu₂ 1s)"])
    ax.set_xlabel("Emission Angle θ from Interatomic Axis (°)")
    ax.set_ylabel("Normalized Intensity (stacked)")
    ax.set_title("(b) 2-Atom Dimer s/p/d/f Parity (156 eV, 0–180°) — MSCD Fig. 7\nSolid = EDAC exact | Dashed = Korringa L1 (R_y(π) split)", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

    fig.suptitle("Fig. B1 — Minimal 2-Atom Dimer & Iteration Convergence Benchmarks (EDAC Fig. 2 & MSCD Fig. 7)", fontsize=12.0, fontweight="bold")
    out = _OUT / "fig_B1_dimer_convergence.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_b2(b2: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), constrained_layout=True)

    # (a) Cu(111) 2s R(N) — EDAC Fig. 3(b)
    ax = axes[0]
    rn = b2["cu111_r_vs_n"]
    ns = [r["n_atoms"] for r in rn]
    ax.semilogy(ns[:-1], [max(r["R_I_korringa"], 1e-12) for r in rn[:-1]], "o-", color="#1f77b4", label="Korringa L1 R_I(N)")
    ax.semilogy(ns[:-1], [max(r["R_I_edac"], 1e-12) for r in rn[:-1]], "s--", color="#2ca02c", label="EDAC rec8 R_I(N)")
    ax.semilogy(ns[:-1], [max(r["R_avg_korringa"], 1e-12) for r in rn[:-1]], "^:", color="#9467bd", label="Korringa Eq.34 R_avg(N)")
    ax.set_xlabel("Cluster Size N (paraboloid d_max)")
    ax.set_ylabel("Reliability Factor (log scale)")
    ax.set_title(f"(a) Cu(111) 2s R(N) (100 eV, θ=35°)\nEDAC Fig. 3(b) style (ref: N={ns[-1]})", fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", frameon=True)

    # (b) W(110)+O 4f R(order) — EDAC Fig. 4(a)
    ax = axes[1]
    ro = b2["w110o_r_vs_order"]
    ords = [r["order"] for r in ro]
    ax.semilogy(ords, [max(r["R_I_jacobi"], 1e-12) if math.isfinite(r["R_I_jacobi"]) else np.nan for r in ro], "s-", color="#d62728", label="EDAC Jacobi")
    ax.semilogy(ords, [max(r["R_I_recursion"], 1e-12) if math.isfinite(r["R_I_recursion"]) else np.nan for r in ro], "o-", color="#2ca02c", label="EDAC recursion")
    ax.semilogy(ords, [max(r["R_I_edgedp"], 1e-12) if math.isfinite(r["R_I_edgedp"]) else np.nan for r in ro], "^--", color="#1f77b4", label="Korringa edgedp")
    par = b2["w110o_lcp_parity"]
    ax.axhline(max(par["R_I"], 1e-12), color="#ff7f0e", ls=":", lw=1.6, label=f"Korringa exact vs EDAC ({par['R_I']:.1e})")
    ax.set_xlabel("Scattering Order n")
    ax.set_ylabel("MSCD Eq. (14) R_I vs EDAC exact (log)")
    ax.set_title("(b) W(110)+O 4f R(order) (250 eV, LCP, N=65)\nEDAC Fig. 4(a) style", fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", frameon=True, fontsize=7.2)

    # (c) W(110)+O 4f R(l_max) — EDAC Fig. 4(c)
    ax = axes[2]
    rl = b2["w110o_r_vs_lmax"]
    lms = [r["l_max"] for r in rl]
    ax.semilogy(lms, [max(r["R_I_korringa"], 1e-12) for r in rl], "o-", color="#1f77b4", label="Korringa L1 R_I(l_max)")
    ax.semilogy(lms, [max(r["R_I_edac"], 1e-12) for r in rl], "s--", color="#2ca02c", label="EDAC rec8 R_I(l_max)")
    krmt = par["lmax_krmt"]
    ax.axvline(krmt, color="#d62728", ls="--", lw=1.4, label=f"k·r_mt ≈ {krmt:.1f} (r_mt=1.25 Å)")
    ax.set_xlabel("Angular Momentum Cutoff l_max")
    ax.set_ylabel("MSCD Eq. (14) R_I vs l_max=12 (log)")
    ax.set_title("(c) W(110)+O 4f R(l_max) (250 eV, LCP, N=65)\nEDAC Fig. 4(c) style", fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", frameon=True)

    fig.suptitle("Fig. B2 — Convergence Laws: Cluster Size R(N), Scattering Order R(n), and Angular Momentum R(l_max) (EDAC Figs. 3b & 4a–c)", fontsize=11.6, fontweight="bold")
    out = _OUT / "fig_B2_convergence_laws.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_b3(b3: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), constrained_layout=True)

    for ax, ph_key, title in [
        (axes[0], "0", "(a) c(2×2)-CO/Ni(100) [010] (φ=0°)\nC 1s / O 1s Forward Scattering (1,200 eV)"),
        (axes[1], "45", "(b) c(2×2)-CO/Ni(100) [011] (φ=45°)\nC 1s / O 1s Forward Scattering (1,200 eV)"),
    ]:
        rec = b3["co_ni100_1200eV"][ph_key]
        th = np.asarray(rec["theta_deg"])
        ax.plot(th, rec["edac"], color="#2ca02c", lw=2.3, label="EDAC rec6")
        ax.plot(th, rec["korringa_l1"], color="#1f77b4", ls=":", marker="o", ms=2.6, markevery=2, label=f"Korringa L1 (R_I={rec['R_I_l1']:.1e})")
        ax.plot(th, rec["korringa_l2"], color="#9467bd", lw=1.4, ls="-", alpha=0.85, label=f"Korringa+Taris L2 (r={rec['r_l2']:.3f})")
        if rec.get("msspec"):
            ax.plot(th, rec["msspec"], color="#ff7f0e", ls="--", lw=1.4, label="MsSpec MI (14T)")
        ax.set_xlabel("Polar Angle θ (°)")
        ax.set_ylabel("I(C 1s) / I(O 1s) (norm at θ=0°)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.28)
        ax.legend(loc="best", frameon=True, fontsize=7.2)

    ax = axes[2]
    cu = b3["cu111_547eV"]
    th = np.asarray(cu["theta_deg"])
    def _norm(v):
        a = np.asarray(v, dtype=float)
        return a / max(float(np.mean(a)), 1e-30)
    ax.plot(th, _norm(cu["edac"]), color="#2ca02c", lw=2.3, label="EDAC rec8")
    ax.plot(th, _norm(cu["korringa_l1"]), color="#1f77b4", ls=":", marker="o", ms=2.3, markevery=3, label=f"Korringa[EDAC] L1 (R_I={cu['R_I_l1']:.1e})")
    ax.plot(th, _norm(cu["korringa_l2"]), color="#9467bd", lw=1.4, alpha=0.85, label=f"Korringa+Taris L2 (r={cu['r_l2']:.3f})")
    if cu.get("msspec"):
        ax.plot(th, _norm(cu["msspec"]), color="#ff7f0e", ls="--", lw=1.6, label=f"MsSpec MI (r={cu['r_msspec']:.3f} vs EDAC)")
    if cu.get("korringa_l1_phagen"):
        ax.plot(th, _norm(cu["korringa_l1_phagen"]), color="#17becf", ls="-.", marker="^", ms=2.4, markevery=4,
                label=f"Korringa[Phagen] L1 (r={cu['r_l1_phagen_vs_msspec']:.3f} vs MS)")
    ax.axvline(35.23, color="#d62728", ls="--", lw=1.2, alpha=0.8, label="35.23° fcc [110] axis")
    ax.set_xlabel("Polar Angle θ (°)")
    ax.set_ylabel("Normalized Intensity I / ⟨I⟩")
    ax.set_title(f"(c) Cu(111) 3p (547 eV, N={cu['n_atoms']})\nMSCD Fig. 5 Forward-Scattering Peak", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="best", frameon=True, fontsize=7.2)

    fig.suptitle("Fig. B3 — Polar θ Forward-Scattering Benchmarks (Woodruff Fig. 4 & MSCD Fig. 5)", fontsize=12.0, fontweight="bold")
    out = _OUT / "fig_B3_polar_forward_scattering.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _tile_c2_seam_closed(u_th: np.ndarray, u_ph_180: np.ndarray, grid_half: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact C2 tiling onto 0..360 deg (360 included so gouraud seam closes; zero blur)."""
    full_ph = np.concatenate([u_ph_180, u_ph_180 + 180.0, [360.0]])
    full_g = np.concatenate([grid_half, grid_half, grid_half[:, :1]], axis=1)
    return u_th, full_ph, full_g


def _style_journal_stereo(ax: Any, title: str, rmax: float) -> None:
    """Clean EDAC Fig. 5 / house plot_stereo.py polar axes (no 45/135 spiderweb clutter)."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0.0, rmax)
    ax.set_xticks(np.deg2rad([0.0, 90.0, 180.0, 270.0]))
    ax.set_xticklabels(["[001]", "[11̄0]", "", ""], fontsize=8.0, fontweight="bold")
    ax.set_yticks([np.tan(np.deg2rad(30.0) / 2.0), np.tan(np.deg2rad(60.0) / 2.0)])
    ax.set_yticklabels(["30°", "60°"], fontsize=6.5, color="#555555")
    ax.grid(True, linestyle=":", linewidth=0.45, color="#888888", alpha=0.55)
    ax.spines["polar"].set_linewidth(1.1)
    ax.spines["polar"].set_color("#111111")
    ax.set_title(title, fontsize=9.0, fontweight="bold", pad=10)


def plot_b4(b4: Dict[str, Any]) -> Path:
    u_th = np.asarray(b4["u_th"], dtype=np.float64)
    u_ph = np.asarray(b4["u_ph"], dtype=np.float64)
    th_p, ph_p, g_ed = _tile_c2_seam_closed(u_th, u_ph, np.asarray(b4["chi_edac_150"], dtype=np.float64))
    _, _, g_k1 = _tile_c2_seam_closed(u_th, u_ph, np.asarray(b4["chi_k_l1_150"], dtype=np.float64))
    _, _, g_k393 = _tile_c2_seam_closed(u_th, u_ph, np.asarray(b4["chi_k_l2_393"], dtype=np.float64))

    scale_ed = max(float(np.max(np.abs(g_ed))), 1e-30)
    g_diff = np.abs(g_k1 - g_ed) / scale_ed
    raw_max_d = float(b4.get("raw_max_d_l1", np.max(g_diff)))
    raw_rms_d = float(b4.get("raw_rms_d_l1", np.sqrt(np.mean(g_diff ** 2))))

    # Shared symmetric intensity limits across EDAC & Korringa L1 (house plot_stereo.py rule)
    vmin = min(float(g_ed.min()), float(g_k1.min()))
    vmax = max(float(g_ed.max()), float(g_k1.max()))
    rmax = float(np.tan(np.deg2rad(float(u_th[-1])) / 2.0))
    rr = np.tan(np.deg2rad(th_p) / 2.0)
    PP, RR = np.meshgrid(np.deg2rad(ph_p), rr)

    fig = plt.figure(figsize=(17.2, 4.9), constrained_layout=True)
    # Panel 1: EDAC rec8 (N=150) — gray_r (dark = high intensity, exact EDAC Fig. 5 convention)
    ax1 = fig.add_subplot(1, 4, 1, projection="polar")
    im1 = ax1.pcolormesh(PP, RR, g_ed, shading="gouraud", cmap="gray_r", vmin=vmin, vmax=vmax)
    _style_journal_stereo(ax1, f"EDAC rec8 (N=150)\n14P: {b4['edac_150_ms']:.0f} ms (2°×2°, no blur)", rmax)
    fig.colorbar(im1, ax=ax1, shrink=0.74, pad=0.08, label="χ = (I−I₀)/I₀")

    # Panel 2: Korringa L1 (N=150) — exact shared vmin/vmax
    ax2 = fig.add_subplot(1, 4, 2, projection="polar")
    im2 = ax2.pcolormesh(PP, RR, g_k1, shading="gouraud", cmap="gray_r", vmin=vmin, vmax=vmax)
    _style_journal_stereo(ax2, f"Korringa L1 (N=150)\n{b4['k_l1_150_ms']:.0f} ms | r={b4['r_l1_vs_edac']:.5f}", rmax)
    fig.colorbar(im2, ax=ax2, shrink=0.74, pad=0.08, label="χ = (I−I₀)/I₀")

    # Panel 3: |I_K - I_EDAC| / max|I_EDAC| — magma difference map (house plot_stereo.py rule)
    ax3 = fig.add_subplot(1, 4, 3, projection="polar")
    dvmax = max(float(np.max(g_diff)), 1e-4)
    im3 = ax3.pcolormesh(PP, RR, g_diff, shading="gouraud", cmap="magma", vmin=0.0, vmax=dvmax)
    _style_journal_stereo(ax3, f"|Δχ| / max|χ_EDAC|\nmax={raw_max_d:.2e}, rms={raw_rms_d:.2e} (raw)", rmax)
    fig.colorbar(im3, ax=ax3, shrink=0.74, pad=0.08, label="|d|")

    # Panel 4: Korringa + Taris at exact EDAC Fig. 5 size N=393
    ax4 = fig.add_subplot(1, 4, 4, projection="polar")
    v393 = float(np.percentile(np.abs(g_k393), 99)) or 1.0
    im4 = ax4.pcolormesh(PP, RR, g_k393, shading="gouraud", cmap="gray_r", vmin=-v393, vmax=v393)
    _style_journal_stereo(ax4, f"Korringa+Taris (N=393)\nEDAC Fig. 5 size | {b4['k_l2_393_ms']:.0f} ms", rmax)
    fig.colorbar(im4, ax=ax4, shrink=0.74, pad=0.08, label="χ = (I−I₀)/I₀")

    fig.suptitle("Fig. B4 — W(110)+O(1×1) W 4f, 250 eV, LCP Normal Incidence (EDAC Fig. 5 Style: 2°×2° Dense, gray_r + magma Diff)", fontsize=11.6, fontweight="bold")
    out = _OUT / "fig_B4_stereographic_w110o.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_b5(b5: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.4), constrained_layout=True)

    # (a) MSCD Fig. 10 — Cu(111) 3p scanned-energy PhD vs N
    ax = axes[0]
    es = np.asarray(b5["energies_eV"])
    colors = {"44": "#1f77b4", "77": "#ff7f0e", "119": "#2ca02c", "179": "#d62728"}
    for i, nk in enumerate(("44", "77", "119", "179")):
        rec = b5["phd_sizes"][nk]
        off = (3 - i) * 1.4
        ax.plot(es, np.asarray(rec["chi_edac"]) + off, color=colors[nk], lw=2.0, alpha=0.88,
                label=f"N={nk} (K={rec['korringa_ms']:.0f}ms vs ED={rec['edac_14p_ms']:.0f}ms, r={rec['r_vs_edac']:.3f})")
        ax.plot(es, np.asarray(rec["chi_korringa"]) + off, color="black", lw=1.0, ls="--")
    ax.set_xlabel("Kinetic Energy E_k (eV)")
    ax.set_ylabel("χ(E) (offset per cluster size N)")
    ax.set_title("(a) Cu(111) 3p Scanned-Energy PhD vs N — MSCD Fig. 10\nSolid = EDAC rec6 (14P) | Dashed = Korringa+Taris (cocg)", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=7.0)

    # (b) MSCD Fig. 11 — R_I(Delta z) structural sensitivity
    ax = axes[1]
    dz = np.asarray(b5["rdz"]["dz_A"])
    for mk, col, mkr, ls in [("cocg", "#1f77b4", "o", "-"), ("tree_cheb4_rre", "#2ca02c", "s", "--"), ("edgedp", "#d62728", "^", ":")]:
        vals = np.asarray(b5["rdz"]["R_I"][mk])
        dz_min = dz[int(np.argmin(vals))]
        ax.plot(dz, vals, color=col, marker=mkr, ls=ls, ms=5.0, label=f"{mk} (min at Δz={dz_min:+.3f} Å)")
    ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.7)
    ax.set_xlabel("First Interlayer Spacing Shift Δz₁ (Å)")
    ax.set_ylabel("MSCD Eq. (14) R_I(Δz₁)")
    ax.set_title("(b) Structural Sensitivity R_I(Δz₁) — MSCD Fig. 11\nCu(111) 3p (N=44, ref: exact dense_lu at Δz₁=0.00 Å)", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper center", frameon=True)

    fig.suptitle("Fig. B5 — Scanned-Energy PhD Convergence & Interlayer-Spacing Recovery (MSCD Figs. 10 & 11)", fontsize=12.0, fontweight="bold")
    out = _OUT / "fig_B5_scanned_energy_phd_rdz.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_b6(b6: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True)

    # (a) MSCD Fig. 8 Pareto Frontier: R_I vs Wall Time
    ax = axes[0]
    g_style = {
        "korringa_cpu": ("#1f77b4", "o", "Korringa CPU (14T)"),
        "korringa_gpu": ("#9467bd", "*", "Korringa GPU (RTX A500)"),
        "edac": ("#2ca02c", "s", "EDAC (-O3 -march=native)"),
        "msspec": ("#ff7f0e", "^", "MsSpec MI (14T)"),
    }
    offsets = {
        "edgedp": (6, -12),
        "edgedp_gpu": (6, -12),
        "EDAC rec2": (6, 5),
        "EDAC rec4": (6, 5),
        "EDAC rec6": (-46, 10),
        "EDAC rec8": (7, -3),
        "MsSpec MI (14T)": (-72, -16),
        "tree_cheb4_rre": (-30, 14),
        "tree_cheb4_rre_gpu": (-16, 26),
        "fgmres_tree": (6, -14),
        "cocg": (7, 6),
        "sym_ldl": (-28, 12),
        "cbs": (-4, 24),
        "dense_lu": (0, 34),
        "cbs_gpu": (10, -14),
        "fmm_octree": (-30, 14),
        "block_pcocr": (6, 26),
        "dense_lu_gpu": (-16, -16),
    }
    seen = set()
    for rec in b6["pareto_cu86"]:
        wm = float(rec["wall_ms"])
        ri = max(float(rec["R_I"]), 1e-13)
        if not (math.isfinite(wm) and math.isfinite(ri)):
            continue
        col, mkr, glbl = g_style.get(rec["group"], ("#555", "o", rec["group"]))
        lbl = glbl if rec["group"] not in seen else None
        seen.add(rec["group"])
        ax.scatter(wm, ri, s=115 if mkr == "*" else 68, color=col, marker=mkr, edgecolor="black", linewidth=0.5, label=lbl, zorder=4)
        dx, dy = offsets.get(rec["name"], (5, 5))
        ax.annotate(
            rec["name"], (wm, ri), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.5, alpha=0.95,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.55, "alpha": 0.7},
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(32, 9500)
    ax.set_ylim(2e-14, 6e-1)
    ax.set_xlabel("Wall Time (ms, log scale)")
    ax.set_ylabel("MSCD Eq. (14) R_I vs Exact dense_lu (log scale)")
    ax.set_title("(a) Accuracy–Speed Pareto Frontier — MSCD Fig. 8\nCu(111) 3p (150 eV, N=86, l_max=7, D=5,504)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", frameon=True, fontsize=7.6)

    # (b) EDAC Fig. 1 (N, l_max) Winning-Solver Crossover Map
    ax = axes[1]
    grid = b6["crossover_grid"]
    ns = grid["ns"]
    lms = grid["lmaxs"]
    win_map = {"dense_lu": 0, "sym_ldl": 1, "tree_cheb4_rre": 2, "fgmres_tree": 3, "cocg": 4}
    mat = np.full((len(ns), len(lms)), np.nan)
    labels = [["" for _ in lms] for _ in ns]
    for cell in grid["cells"]:
        ni = ns.index(cell["n_atoms"])
        li = lms.index(cell["l_max"])
        w = cell["winner"]
        mat[ni, li] = win_map.get(w, 2)
        sp = f"\n({cell['edac_rec6_ms']/cell['winner_ms']:.1f}× r6)" if cell.get("edac_rec6_ms") and cell["winner_ms"] > 0 else ""
        labels[ni][li] = f"{w}\n{cell['winner_ms']:.0f} ms{sp}"
    cmap = matplotlib.colors.ListedColormap(["#4e79a7", "#76b7b2", "#59a14f", "#f28e2b", "#e15759"])
    ax.imshow(mat, cmap=cmap, vmin=-0.5, vmax=4.5, aspect="auto", origin="lower")
    for ni in range(len(ns)):
        for li in range(len(lms)):
            ax.text(li, ni, labels[ni][li], ha="center", va="center", fontsize=7.2, fontweight="bold", color="white")
    ax.set_xticks(np.arange(len(lms)))
    ax.set_xticklabels([f"l_max={l}" for l in lms])
    ax.set_yticks(np.arange(len(ns)))
    ax.set_yticklabels([f"N={n}" for n in ns])
    ax.set_xlabel("Angular Momentum Cutoff l_max")
    ax.set_ylabel("Cluster Size N")
    ax.set_title("(b) (N, l_max) Winning Exact Solver Map — EDAC Fig. 1\n(Speedup vs EDAC rec6 shown where available)", fontweight="bold")

    fig.suptitle("Fig. B6 — Accuracy–Speed Pareto Frontier & (N, l_max) Winning-Solver Crossover (EDAC Fig. 1 & MSCD Fig. 8)", fontsize=12.0, fontweight="bold")
    out = _OUT / "fig_B6_solver_pareto_crossover.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> int:
    _setup_rc()
    data = json.loads(_JSON.read_text(encoding="utf-8"))
    for key, fn in [("B1", plot_b1), ("B2", plot_b2), ("B3", plot_b3), ("B4", plot_b4), ("B5", plot_b5), ("B6", plot_b6)]:
        if key in data:
            p = fn(data[key])
            print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
