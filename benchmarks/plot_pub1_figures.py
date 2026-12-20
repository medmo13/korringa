#!/usr/bin/env python3
"""Generate the 6 publication-ready CPC figures and CSV data tables for Pub 1.

Reads strictly from the fresh Phase 3 JSON outputs (read-only):
  - benchmarks/data/pub1_cross_code.json
  - benchmarks/data/pub1_scaling.json
  - benchmarks/data/pub1_experimental.json
  - benchmarks/all_solvers_bench.json

Writes exclusively to:
  - paper/pub1_cpc/figures/fig{1..6}_*.{pdf,png}
  - paper/pub1_cpc/data/*.csv

Style follows publication guidelines: colorblind-safe Okabe-Ito-derived palette,
despined top/right axes, subtle grids, crisp sans-serif typography, vector PDF +
300 dpi PNG exports, and zero overlapping text/annotations.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
DATA_DIR_IN = BENCH_DIR / "data"
OUT_FIG_DIR = REPO_ROOT / "paper" / "pub1_cpc" / "figures"
OUT_CSV_DIR = REPO_ROOT / "paper" / "pub1_cpc" / "data"

OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# House publication style (Okabe-Ito colorblind-safe + crisp neutrals)
# ---------------------------------------------------------------------------
C = {
    "navy": "#0F4D92",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "ink": "#1F2933",
    "slate": "#52606D",
    "muted": "#9AA5B1",
    "grid": "#E4E7EB",
    "bg_soft": "#F5F7FA",
    "bg_blue": "#EAF3FA",
    "bg_teal": "#E6F6F1",
    "bg_amber": "#FEF6E4",
    "bg_purple": "#F9EDF4",
    "bg_red": "#FCEEE6",
    "white": "#FFFFFF",
}

MPL_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelcolor": C["ink"],
    "axes.edgecolor": C["slate"],
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": C["ink"],
    "ytick.color": C["ink"],
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 8.3,
    "figure.facecolor": C["white"],
    "axes.facecolor": C["white"],
    "savefig.facecolor": C["white"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.default": "regular",
}
mpl.rcParams.update(MPL_STYLE)


def save_fig(fig: mpl.figure.Figure, stem: str) -> tuple[Path, Path]:
    pdf_path = OUT_FIG_DIR / f"{stem}.pdf"
    png_path = OUT_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"saved {pdf_path.relative_to(REPO_ROOT)} & {png_path.relative_to(REPO_ROOT)}")
    return pdf_path, png_path


def write_csv(filename: str, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path = OUT_CSV_DIR / filename
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"saved {path.relative_to(REPO_ROOT)} ({len(rows)} rows)")
    return path


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def panel_tag(ax: mpl.axes.Axes, tag: str, x: float = -0.13, y: float = 1.07) -> None:
    ax.text(
        x, y, tag,
        transform=ax.transAxes,
        fontsize=11.5, fontweight="bold", color=C["ink"],
        va="bottom", ha="left",
    )


def style_grid(ax: mpl.axes.Axes, axis: str = "y") -> None:
    ax.grid(True, axis=axis, which="major", color=C["grid"], linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: Architecture Schematic (Taris <-> korringa <-> Modern Ecosystem)
# ---------------------------------------------------------------------------
def draw_box(
    ax: mpl.axes.Axes,
    x: float, y: float, w: float, h: float,
    facecolor: str, edgecolor: str, lw: float = 1.3,
    rounding: float = 0.016, linestyle: str = "-", zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={rounding}",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=lw, linestyle=linestyle, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_badge(
    ax: mpl.axes.Axes, x: float, y: float, text: str,
    bg: str, fg: str = "#FFFFFF", fontsize: float = 7.4, pad_x: float = 0.012,
    h: float = 0.036, ha: str = "center",
) -> None:
    w = max(0.052, len(text) * 0.0068 + 2 * pad_x)
    x0 = x - w / 2 if ha == "center" else (x if ha == "left" else x - w)
    draw_box(ax, x0, y - h / 2, w, h, bg, bg, lw=0.0, rounding=0.010, zorder=5)
    ax.text(x0 + w / 2, y, text, color=fg, fontsize=fontsize,
            fontweight="bold", ha="center", va="center", zorder=6)


def make_fig1_architecture(cross: dict[str, Any], scaling: dict[str, Any]) -> None:
    taris_ver = cross["software"]["taris"]
    if isinstance(taris_ver, dict):
        taris_ver = taris_ver.get("version", "0.1.7")
    elif not isinstance(taris_ver, str):
        taris_ver = "0.1.7"
    kor_ver = scaling.get("korringa_version", "0.4.0")

    fig, ax = plt.subplots(figsize=(13.4, 6.2))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title bar
    ax.text(
        0.5, 0.962,
        "Software Architecture & Decoupled Ecosystem Boundary",
        ha="center", va="center", fontsize=12.8, fontweight="bold", color=C["ink"],
    )
    ax.text(
        0.5, 0.922,
        f"License-clean separation between scattering-input generation (GPL-3.0), core multiple-scattering solver (MIT), and optional ML / HPC / FAIR tooling",
        ha="center", va="center", fontsize=8.5, color=C["slate"],
    )

    # ---------------- Column 1: Taris (GPL-3.0) ----------------
    x1, w1 = 0.025, 0.225
    draw_box(ax, x1, 0.145, w1, 0.725, C["bg_amber"], C["orange"], lw=1.6, rounding=0.018)
    draw_box(ax, x1 + 0.004, 0.790, w1 - 0.008, 0.076, C["orange"], C["orange"], lw=0.0, rounding=0.012, zorder=3)
    ax.text(x1 + w1 / 2, 0.840, "Taris  (Scattering Inputs)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=C["white"], zorder=4)
    ax.text(x1 + w1 / 2, 0.809, f"v{taris_ver}  ·  GPL-3.0", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#FFF7E6", zorder=4)

    taris_items = [
        ("Atomic & Cluster Potentials", "Muffin-tin (MT) & full-potential (FP)\nrelativistic Dirac radial solver", 0.655),
        ("Optical Potential & IMFP", "Hedin–Lundqvist / TPP-2M\ncomplex self-energy  $\\Sigma(E)$", 0.525),
        ("Scattering T-Matrices", "Partial-wave phase shifts  $\\delta_l(E)$\nchannel amplitudes  $t_l(\\tilde{k})$", 0.395),
        ("Photoemission Matrix Elem.", "Radial dipole integrals  $R_\\pm(E)$\nrelativistic wavenumber  $\\tilde{k}$", 0.265),
    ]
    for title, desc, yb in taris_items:
        draw_box(ax, x1 + 0.015, yb, w1 - 0.030, 0.106, C["white"], "#E0B354", lw=0.9, rounding=0.010, zorder=3)
        ax.text(x1 + w1 / 2, yb + 0.074, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=C["ink"], zorder=4)
        ax.text(x1 + w1 / 2, yb + 0.034, desc, ha="center", va="center",
                fontsize=7.1, color=C["slate"], linespacing=1.28, zorder=4)

    ax.text(x1 + w1 / 2, 0.193, "Independent process or\nexplicit runtime boundary",
            ha="center", va="center", fontsize=7.3, style="italic", color="#8A5A00")

    # ---------------- Boundary Bridge: Taris <-> korringa ----------------
    bx = x1 + w1 + 0.008
    bw = 0.070
    # Solid bidirectional arrow between Taris and korringa
    arr_fwd = FancyArrowPatch(
        (x1 + w1 + 0.003, 0.55), (0.335, 0.55),
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        linewidth=2.0, color=C["ink"], zorder=6,
    )
    arr_bwd = FancyArrowPatch(
        (0.335, 0.45), (x1 + w1 + 0.003, 0.45),
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        linewidth=1.5, linestyle="--", color=C["slate"], zorder=6,
    )
    ax.add_patch(arr_fwd)
    ax.add_patch(arr_bwd)

    ax.text(0.2925, 0.625, "NPZ / In-Mem\nCUDA view\n($\\delta_l,\\ \\tilde{k},\\ R_\\pm$)", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.25", fc=C["white"], ec=C["muted"], lw=0.7))
    ax.text(0.2925, 0.375, "Shared-phase\nparity check\n(no link)", ha="center", va="center",
            fontsize=6.7, color=C["slate"],
            bbox=dict(boxstyle="round,pad=0.22", fc=C["white"], ec=C["grid"], lw=0.7))

    # Vertical license divider line
    ax.plot([0.2925, 0.2925], [0.145, 0.295], linestyle=":", color=C["muted"], lw=1.2)
    ax.plot([0.2925, 0.2925], [0.715, 0.870], linestyle=":", color=C["muted"], lw=1.2)

    # ---------------- Column 2: korringa Core (MIT) ----------------
    x2, w2 = 0.338, 0.348
    draw_box(ax, x2, 0.145, w2, 0.725, C["bg_blue"], C["navy"], lw=1.8, rounding=0.018)
    draw_box(ax, x2 + 0.004, 0.790, w2 - 0.008, 0.076, C["navy"], C["navy"], lw=0.0, rounding=0.012, zorder=3)
    ax.text(x2 + w2 / 2, 0.840, "korringa  (Core Solver Package)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=C["white"], zorder=4)
    ax.text(x2 + w2 / 2, 0.809, f"v{kor_ver}  ·  MIT License  ·  Zero mandatory deps beyond NumPy",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#DBEAFE", zorder=4)

    # Sub-layer A: Core Python (numpy-only)
    draw_box(ax, x2 + 0.016, 0.625, w2 - 0.032, 0.142, C["white"], C["sky"], lw=1.2, rounding=0.012, zorder=3)
    ax.text(x2 + w2 / 2, 0.742, "Python API  (numpy-only core)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=C["navy"], zorder=4)
    py_pills = [
        ("crystal", 0.055), ("slab", 0.125), ("config", 0.195), ("cache", 0.270),
    ]
    for name, dx in py_pills:
        draw_box(ax, x2 + dx - 0.028, 0.684, 0.064, 0.036, C["bg_blue"], C["sky"], lw=0.8, rounding=0.008, zorder=4)
        ax.text(x2 + dx + 0.004, 0.702, name, ha="center", va="center", fontsize=7.2, fontweight="bold", color=C["ink"], zorder=5)
    py_pills2 = [
        ("metrics ($R_P$, $RR$)", 0.095), ("orbitals", 0.198), ("cli (__main__)", 0.285),
    ]
    widths2 = [0.118, 0.068, 0.090]
    for (name, dx), pw in zip(py_pills2, widths2):
        draw_box(ax, x2 + dx - pw / 2, 0.638, pw, 0.036, C["bg_blue"], C["sky"], lw=0.8, rounding=0.008, zorder=4)
        ax.text(x2 + dx, 0.656, name, ha="center", va="center", fontsize=7.0, fontweight="bold", color=C["ink"], zorder=5)

    # Connector arrow Python <-> ABI
    ax.add_patch(FancyArrowPatch((x2 + w2 / 2, 0.623), (x2 + w2 / 2, 0.578),
                                 arrowstyle="<|-|>,head_length=5,head_width=3.2", lw=1.3, color=C["navy"], zorder=5))

    # Sub-layer B: C ABI + pybind11
    draw_box(ax, x2 + 0.016, 0.482, w2 - 0.032, 0.094, "#EEF4FB", C["blue"], lw=1.2, rounding=0.012, zorder=3)
    ax.text(x2 + w2 / 2, 0.550, "Shared Library & Binding Layer", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color=C["blue"], zorder=4)
    ax.text(x2 + w2 / 2, 0.514, "libkorringa.so  (C ABI: korringa_c.h)  ·  _korringa.so  (pybind11)\nVRAM-aware dispatcher ($B_{\\mathrm{vram}}$)  ·  graceful CPU / CUDA fallback",
            ha="center", va="center", fontsize=7.0, color=C["slate"], linespacing=1.30, zorder=4)

    # Connector arrow ABI <-> C++/CUDA
    ax.add_patch(FancyArrowPatch((x2 + w2 / 2, 0.480), (x2 + w2 / 2, 0.435),
                                 arrowstyle="<|-|>,head_length=5,head_width=3.2", lw=1.3, color=C["navy"], zorder=5))

    # Sub-layer C: C++20 / CUDA Engines
    draw_box(ax, x2 + 0.016, 0.170, w2 - 0.032, 0.262, C["white"], C["navy"], lw=1.3, rounding=0.012, zorder=3)
    ax.text(x2 + w2 / 2, 0.405, "C++20 / AVX2+FMA / CUDA Solver Core", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=C["navy"], zorder=4)

    engine_cards = [
        ("Direct Solvers", "DenseLU (FP64/32/16-IR)\nSymLDL  ·  Reflection2D", 0.296, x2 + 0.028),
        ("Krylov + Precond.", "FGMRES-P3-Ord2  ·  COCG\nBiCGSTAB  ·  CBS", 0.296, x2 + 0.178),
        ("Propagators & Scale", "PairRTR  ·  FMM ($\\mathcal{O}(N\\log N)$)\nRehr–Albers / Tree", 0.186, x2 + 0.028),
        ("Physics & Gradients", "Finite-T Brouder DW (+ZPM)\nExact Adjoint  $\\partial I/\\partial R$", 0.186, x2 + 0.178),
    ]
    for title, desc, yb, xb in engine_cards:
        draw_box(ax, xb, yb, 0.142, 0.092, C["bg_soft"], C["muted"], lw=0.85, rounding=0.008, zorder=4)
        ax.text(xb + 0.071, yb + 0.068, title, ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=C["ink"], zorder=5)
        ax.text(xb + 0.071, yb + 0.029, desc, ha="center", va="center",
                fontsize=6.6, color=C["slate"], linespacing=1.25, zorder=5)

    # ---------------- Column 3: Modern Ecosystem (Optional Extras) ----------------
    x3, w3 = 0.728, 0.247
    draw_box(ax, x3, 0.145, w3, 0.725, C["bg_teal"], C["teal"], lw=1.6, rounding=0.018)
    draw_box(ax, x3 + 0.004, 0.790, w3 - 0.008, 0.076, C["teal"], C["teal"], lw=0.0, rounding=0.012, zorder=3)
    ax.text(x3 + w3 / 2, 0.840, "Modern Ecosystem", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=C["white"], zorder=4)
    ax.text(x3 + w3 / 2, 0.809, "Optional extras  ·  Zero core bloat", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color="#E6FFFA", zorder=4)

    eco_cards = [
        ("High-Throughput Batch", "korringa.batch\nWorker pools · VRAM cap · resume cache", 0.668, C["blue"]),
        ("ML & Differentiable MS", "descriptors · dlpack · ml.{torch, jax}\nSO(3)-inv. features · autograd adjoint", 0.544, C["purple"]),
        ("FAIR Data & DFT I/O", "io.{nomad, hdf5} · dft_io · io_legacy\nSelf-describing archives & cube/pot. I/O", 0.420, C["teal"]),
        ("Surface & Inverse Fit", "surface · fit · thermal_mc\nSlab relaxation · R_P optimization · MC", 0.296, C["navy"]),
        ("Interfaces & Visualization", "viz · tui (Textual) · ase_calc\nPub figures · live workbench · ASE hook", 0.172, C["vermilion"]),
    ]
    for title, desc, yb, accent in eco_cards:
        draw_box(ax, x3 + 0.015, yb, w3 - 0.030, 0.104, C["white"], accent, lw=1.05, rounding=0.010, zorder=3)
        # Left accent bar
        draw_box(ax, x3 + 0.015, yb + 0.006, 0.009, 0.092, accent, accent, lw=0.0, rounding=0.004, zorder=4)
        ax.text(x3 + 0.035, yb + 0.072, title, ha="left", va="center",
                fontsize=7.9, fontweight="bold", color=C["ink"], zorder=4)
        ax.text(x3 + 0.035, yb + 0.031, desc, ha="left", va="center",
                fontsize=6.65, color=C["slate"], linespacing=1.28, zorder=4)
        # Optional dashed arrow from korringa Core -> ecosystem card
        yc = yb + 0.052
        ax.add_patch(FancyArrowPatch(
            (x2 + w2 + 0.003, max(0.24, min(0.70, yc))),
            (x3 + 0.012, yc),
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            linewidth=1.15, linestyle="--", color=C["teal"], zorder=5,
        ))

    # Bottom footer / legend strip
    draw_box(ax, 0.025, 0.042, 0.950, 0.072, C["bg_soft"], C["grid"], lw=0.9, rounding=0.012, zorder=2)
    legend_items = [
        (0.055, "solid", C["ink"], "Runtime / dataflow interface (NPZ, in-memory, C ABI)"),
        (0.415, "dashed", C["teal"], "Optional extra import (lazy; core remains NumPy-only)"),
        (0.750, "dotted", C["muted"], "GPL-3.0  ↔  MIT boundary (no static/dynamic link)"),
    ]
    for lx, ls, lc, ltxt in legend_items:
        ax.plot([lx, lx + 0.042], [0.078, 0.078], linestyle=ls, color=lc, lw=1.8)
        if ls != "dotted":
            ax.plot(lx + 0.042, 0.078, marker=">", markersize=4.5, color=lc)
        ax.text(lx + 0.052, 0.078, ltxt, va="center", ha="left", fontsize=7.5, color=C["ink"])

    save_fig(fig, "fig1_architecture")

    # Backing CSV
    arch_rows = [
        {"layer": "Scattering Inputs", "component": "Taris", "version": taris_ver, "license": "GPL-3.0",
         "interface": "NPZ / in-memory / CUDA view", "modules": "MT/FP potentials; Dirac radial; IMFP; delta_l; R_pm"},
        {"layer": "Core Python", "component": "korringa (numpy-only)", "version": kor_ver, "license": "MIT",
         "interface": "Python API + CLI", "modules": "crystal, slab, config, cache, metrics, orbitals, cli"},
        {"layer": "ABI / Binding", "component": "libkorringa.so / _korringa.so", "version": kor_ver, "license": "MIT",
         "interface": "C ABI (korringa_c.h) + pybind11", "modules": "B_vram dispatcher; CPU/CUDA fallback"},
        {"layer": "C++20 / CUDA Core", "component": "Solver Engines", "version": kor_ver, "license": "MIT",
         "interface": "AVX2+FMA / CUDA", "modules": "DenseLU, SymLDL, Reflection2D, FGMRES_P3_Ord2, COCG, BiCGSTAB, CBS, PairRTR, FMM, Brouder DW, Adjoint"},
        {"layer": "Modern Ecosystem", "component": "HT Batch", "version": kor_ver, "license": "MIT",
         "interface": "optional extra", "modules": "korringa.batch"},
        {"layer": "Modern Ecosystem", "component": "ML & Differentiable MS", "version": kor_ver, "license": "MIT",
         "interface": "optional extra", "modules": "descriptors, dlpack, ml.torch, ml.jax"},
        {"layer": "Modern Ecosystem", "component": "FAIR Data & DFT I/O", "version": kor_ver, "license": "MIT",
         "interface": "optional extra", "modules": "io.nomad, io.hdf5, dft_io, io_legacy"},
        {"layer": "Modern Ecosystem", "component": "Surface & Inverse Fit", "version": kor_ver, "license": "MIT",
         "interface": "optional extra", "modules": "surface, fit, thermal_mc"},
        {"layer": "Modern Ecosystem", "component": "Interfaces & Viz", "version": kor_ver, "license": "MIT",
         "interface": "optional extra", "modules": "viz, tui, ase_calc"},
    ]
    write_csv("fig1_architecture.csv", list(arch_rows[0].keys()), arch_rows)


# ---------------------------------------------------------------------------
# Figure 2: Tier-A Cross-Code Parity & Speedup + T=300 K Brouder DW
# ---------------------------------------------------------------------------
def make_fig2_tier_a_parity(cross: dict[str, Any]) -> None:
    sp = cross["shared_phase_tier_a"]
    sys_order = [("cu_111_3p", "Cu 3p"), ("ag_111_3d", "Ag 3d"), ("mgo_001_o1s", "MgO O 1s")]
    ek_order = [("35eV", "35"), ("150eV", "150"), ("500eV", "500")]

    labels = []
    rp_cpu_gpu = []
    rp_edac = []
    rp_msspec = []
    rp_mscd = []
    spd_edac_gpu = []
    spd_edac_cpu = []
    spd_ms_gpu = []
    spd_ms_cpu = []
    csv_rows = []

    for sk, sname in sys_order:
        for ek_key, ek_lbl in ek_order:
            e = sp[sk]["energies"][ek_key]
            lbl = f"{sname}\n{ek_lbl} eV"
            labels.append(lbl)

            r_cg = e["korringa_cpu_vs_gpu"]["dense_lu"]["pendry_rp"]
            ed = e["edac"]
            ms = e["msspec_mi"]
            mc = e.get("mscd_v137_ra2", {})

            r_ed = ed["shared_snell_jacobian_gpu"]["pendry_rp"] if ed.get("status") == "ok" else np.nan
            r_ms = ms["shared_phagen_gpu"]["pendry_rp"] if ms.get("status") == "ok" else np.nan
            r_mc = mc["shared_phases_gpu"]["pendry_rp"] if mc.get("status") == "ok" else np.nan

            ed_w = ed.get("edac_wall_ms", np.nan)
            ed_kg = ed.get("korringa_gpu_timing", {}).get("median_ms", np.nan)
            ed_kc = ed.get("korringa_cpu_timing", {}).get("median_ms", np.nan)
            ms_w = ms.get("msspec_wall_ms", np.nan)
            ms_kg = ms.get("korringa_gpu_timing", {}).get("median_ms", np.nan)
            ms_kc = ms.get("korringa_cpu_timing", {}).get("median_ms", np.nan)
            mc_w = mc.get("mscd_wall_ms", np.nan) if mc.get("status") == "ok" else np.nan

            s_eg = ed_w / ed_kg if np.isfinite(ed_w) and np.isfinite(ed_kg) else np.nan
            s_ec = ed_w / ed_kc if np.isfinite(ed_w) and np.isfinite(ed_kc) else np.nan
            s_mg = ms_w / ms_kg if np.isfinite(ms_w) and np.isfinite(ms_kg) else np.nan
            s_mc = ms_w / ms_kc if np.isfinite(ms_w) and np.isfinite(ms_kc) else np.nan

            rp_cpu_gpu.append(r_cg)
            rp_edac.append(r_ed)
            rp_msspec.append(r_ms)
            rp_mscd.append(r_mc)
            spd_edac_gpu.append(s_eg)
            spd_edac_cpu.append(s_ec)
            spd_ms_gpu.append(s_mg)
            spd_ms_cpu.append(s_mc)

            csv_rows.append({
                "system": sname,
                "ke_eV": int(ek_lbl),
                "korringa_cpu_vs_gpu_rp": f"{r_cg:.3e}",
                "edac_exact_rp": f"{r_ed:.3e}",
                "msspec_mi_rp": f"{r_ms:.3e}",
                "mscd_ra2_rp": f"{r_mc:.3e}" if np.isfinite(r_mc) else "",
                "edac_wall_ms": f"{ed_w:.3f}",
                "kor_gpu_vs_edac_ms": f"{ed_kg:.3f}",
                "kor_cpu_vs_edac_ms": f"{ed_kc:.3f}",
                "speedup_vs_edac_gpu": f"{s_eg:.2f}",
                "speedup_vs_edac_cpu": f"{s_ec:.2f}",
                "msspec_wall_ms": f"{ms_w:.3f}",
                "kor_gpu_vs_msspec_ms": f"{ms_kg:.3f}",
                "kor_cpu_vs_msspec_ms": f"{ms_kc:.3f}",
                "speedup_vs_msspec_gpu": f"{s_mg:.2f}",
                "speedup_vs_msspec_cpu": f"{s_mc:.2f}",
                "mscd_wall_ms": f"{mc_w:.3f}" if np.isfinite(mc_w) else "",
            })

    write_csv("fig2_tier_a_parity.csv", list(csv_rows[0].keys()), csv_rows)

    # DW data
    dw_rows = []
    dw_data = cross["finite_temp_brouder_dw"]
    for ek_key, ek_num in [("150eV", 150), ("500eV", 500)]:
        d = dw_data[ek_key]
        ec = d["edac_comparison"]
        dw_rows.append({
            "ke_eV": ek_num,
            "edac_300_over_0": f"{ec['edac_300_vs_0']['mean_ratio_300_over_0']:.5f}",
            "kor_nozpm_300_over_0": f"{ec['korringa_shared_t300_nozpm_mean_ratio']:.5f}",
            "kor_zpm_300_over_0": f"{ec['korringa_shared_t300_zpm_mean_ratio']:.5f}",
            "rp_nozpm_vs_edac300": f"{ec['korringa_shared_t300_nozpm_vs_edac_t300']['pendry_rp']:.4e}",
            "rp_zpm_vs_edac300": f"{ec['korringa_shared_t300_zpm_vs_edac_t300']['pendry_rp']:.4e}",
            "ratio_rp_nozpm": f"{ec['damping_ratio_match_nozpm']['pendry_rp']:.4e}",
            "ratio_rp_zpm": f"{ec['damping_ratio_match_zpm']['pendry_rp']:.4e}",
        })
    write_csv("fig2_brouder_dw.csv", list(dw_rows[0].keys()), dw_rows)

    # Plot layout: (a) left full height, (b) right top speedup, (c) right bottom DW bar
    fig = plt.figure(figsize=(13.6, 6.15))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.16, 1.02], height_ratios=[1.28, 0.96],
                          wspace=0.25, hspace=0.58)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_dw = fig.add_subplot(gs[1, 1])

    x = np.arange(len(labels))
    short_labels = [l.replace("MgO O 1s", "MgO O1s") for l in labels]

    # --- Panel (a): Pendry R_P (log scale) ---
    w = 0.21
    ax_a.bar(x - 1.5 * w, rp_cpu_gpu, w, label="korringa CPU vs GPU (DenseLU)",
             color=C["blue"], edgecolor=C["ink"], linewidth=0.55, zorder=3)
    ax_a.bar(x - 0.5 * w, rp_edac, w, label="korringa vs EDAC exact (r = 1.000000)",
             color=C["teal"], edgecolor=C["ink"], linewidth=0.55, zorder=3)
    ax_a.bar(x + 0.5 * w, rp_msspec, w, label="korringa vs MsSpec MI (T = 0)",
             color=C["orange"], edgecolor=C["ink"], linewidth=0.55, zorder=3)
    # Plot MSCD only where finite
    mc_idx = [i for i, v in enumerate(rp_mscd) if np.isfinite(v)]
    mc_vals = [rp_mscd[i] for i in mc_idx]
    ax_a.bar(np.array(mc_idx) + 1.5 * w, mc_vals, w, label="korringa vs MSCD v1.37 (RA=2)",
             color=C["purple"], edgecolor=C["ink"], linewidth=0.55, zorder=3)

    ax_a.set_yscale("log")
    ax_a.set_ylim(1e-32, 3.0)
    # Vertical group separators
    ax_a.axvline(2.5, color=C["muted"], linestyle=":", lw=0.9, zorder=1)
    ax_a.axvline(5.5, color=C["muted"], linestyle=":", lw=0.9, zorder=1)
    # Subtle regime reference lines with clean white pill labels
    ax_a.axhline(1e-10, color=C["teal"], linestyle="--", lw=0.75, alpha=0.65, zorder=1)
    ax_a.text(8.42, 2.5e-10, "exact parity (~10⁻¹¹)", ha="right", va="bottom",
              fontsize=6.9, color="#006B4E",
              bbox=dict(boxstyle="round,pad=0.14", fc=C["white"], ec="none", alpha=0.88), zorder=5)
    ax_a.axhline(1e-28, color=C["blue"], linestyle="--", lw=0.75, alpha=0.65, zorder=1)
    ax_a.text(8.42, 3.0e-28, "CPU–GPU FP64 (~10⁻²⁹)", ha="right", va="bottom",
              fontsize=6.9, color=C["blue"],
              bbox=dict(boxstyle="round,pad=0.14", fc=C["white"], ec="none", alpha=0.88), zorder=5)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short_labels, fontsize=7.1)
    ax_a.set_ylabel("Pendry R-factor  $R_P$  (lower is closer)")
    ax_a.set_title("Tier-A Shared-Phase Parity ($l_{max}=6$, 0–68°)", pad=32)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2,
                fontsize=7.2, columnspacing=1.0, handletextpad=0.4)
    style_grid(ax_a, "y")
    ax_a.set_yticks([1e-30, 1e-25, 1e-20, 1e-15, 1e-10, 1e-5, 1e0])
    panel_tag(ax_a, "(a)", x=-0.12, y=1.075)

    # --- Panel (b): Wall-time Speedup vs EDAC & MsSpec ---
    ws = 0.20
    ax_b.bar(x - 1.5 * ws, spd_edac_cpu, ws, label="vs EDAC (kor. CPU)",
             color=C["sky"], edgecolor=C["ink"], linewidth=0.45, zorder=3)
    ax_b.bar(x - 0.5 * ws, spd_edac_gpu, ws, label="vs EDAC (kor. GPU)",
             color=C["blue"], edgecolor=C["ink"], linewidth=0.45, zorder=3)
    ax_b.bar(x + 0.5 * ws, spd_ms_cpu, ws, label="vs MsSpec (kor. CPU)",
             color=C["orange"], edgecolor=C["ink"], linewidth=0.45, hatch="//", zorder=3)
    ax_b.bar(x + 1.5 * ws, spd_ms_gpu, ws, label="vs MsSpec (kor. GPU)",
             color=C["vermilion"], edgecolor=C["ink"], linewidth=0.45, zorder=3)

    ax_b.set_yscale("log")
    ax_b.set_ylim(10, 1400)
    ax_b.axvline(2.5, color=C["muted"], linestyle=":", lw=0.9, zorder=1)
    ax_b.axvline(5.5, color=C["muted"], linestyle=":", lw=0.9, zorder=1)
    # Highlight peak speedup on Ag 3d 150 eV vs MsSpec (9650 ms)
    peak_i = int(np.nanargmax(spd_ms_gpu))
    ax_b.annotate(
        f"{spd_ms_gpu[peak_i]:.0f}×",
        xy=(peak_i + 1.5 * ws, spd_ms_gpu[peak_i]),
        xytext=(peak_i + 1.5 * ws, spd_ms_gpu[peak_i] * 1.28),
        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C["vermilion"],
    )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short_labels, fontsize=6.6)
    ax_b.set_ylabel("Wall-Time Speedup  (×)")
    ax_b.set_title("Speedup vs Reference Codes (median of 5 runs)", pad=30)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2,
                fontsize=7.0, columnspacing=0.95, handletextpad=0.35)
    style_grid(ax_b, "y")
    panel_tag(ax_b, "(b)", x=-0.13, y=1.13)

    # --- Panel (c): Finite-T Brouder Debye-Waller (T = 300 K / 0 K) ---
    xd = np.arange(2)
    wd = 0.24
    ed_r = [float(r["edac_300_over_0"]) for r in dw_rows]
    nz_r = [float(r["kor_nozpm_300_over_0"]) for r in dw_rows]
    zp_r = [float(r["kor_zpm_300_over_0"]) for r in dw_rows]

    ax_dw.bar(xd - wd, ed_r, wd, label="EDAC exact (300/0 K)",
              color=C["slate"], edgecolor=C["ink"], linewidth=0.5, zorder=3)
    ax_dw.bar(xd, nz_r, wd, label="korringa (no ZPM)",
              color=C["sky"], edgecolor=C["ink"], linewidth=0.5, zorder=3)
    ax_dw.bar(xd + wd, zp_r, wd, label="korringa (+ ZPM)",
              color=C["teal"], edgecolor=C["ink"], linewidth=0.5, zorder=3)

    for i in range(2):
        ax_dw.text(xd[i] - wd, ed_r[i] + 0.005, f"{ed_r[i]:.4f}", ha="center", va="bottom", fontsize=6.7, color=C["ink"])
        ax_dw.text(xd[i], nz_r[i] + 0.005, f"{nz_r[i]:.4f}\n($R_P$={float(dw_rows[i]['rp_nozpm_vs_edac300']):.1e})",
                   ha="center", va="bottom", fontsize=6.0, color=C["blue"])
        ax_dw.text(xd[i] + wd, zp_r[i] + 0.005, f"{zp_r[i]:.4f}\n($R_P$={float(dw_rows[i]['rp_zpm_vs_edac300']):.1e})",
                   ha="center", va="bottom", fontsize=6.0, color="#006B4E")

    ax_dw.set_ylim(0.84, 1.015)
    ax_dw.set_xticks(xd)
    ax_dw.set_xticklabels(["Cu(111) 3p · 150 eV", "Cu(111) 3p · 500 eV"], fontsize=8.5)
    ax_dw.set_ylabel("Mean Intensity Ratio\n$I(300\\,\\mathrm{K}) / I(0\\,\\mathrm{K})$")
    ax_dw.set_title("Finite-T Brouder Debye–Waller ($\\Theta_D = 343$ K)", pad=20)
    ax_dw.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3,
                 fontsize=6.7, columnspacing=0.85, handletextpad=0.35)
    style_grid(ax_dw, "y")
    panel_tag(ax_dw, "(c)", x=-0.13, y=1.12)

    save_fig(fig, "fig2_tier_a_parity")


# ---------------------------------------------------------------------------
# Figure 3: Solver Benchmark Speedup & Case 2B Pareto Scatter
# ---------------------------------------------------------------------------
def make_fig3_solver_pareto(solvers: dict[str, Any]) -> None:
    cases = solvers["cases"]
    # Order cases nicely by N_dof: 1, 1B, 2A, 3, 2B
    case_order = ["cu111_35eV_lowke", "cu001_150eV_sym", "cu111_150eV_mid",
                  "cu111_500eV_hil", "cu111_150eV_large"]
    cmap = {c["id"]: c for c in cases}
    ordered = [cmap[cid] for cid in case_order]

    case_labels = [
        "Case 1\nCu(111) 35 eV\nN=1,225",
        "Case 1B\nCu(001) 150 eV\nN=4,293",
        "Case 2A\nCu(111) 150 eV\nN=4,455",
        "Case 3\nCu(111) 500 eV\nN=6,253",
        "Case 2B*\nCu(111) 150 eV\nN=7,399",
    ]

    def get_res(case: dict[str, Any], name: str) -> dict[str, Any] | None:
        for r in case["results"]:
            if r["solver"] == name and r.get("status") == "ok":
                return r
        return None

    solvers_to_plot = [
        ("DenseLU (CUDA)", "DenseLU FP32/mix (CUDA)", C["purple"]),
        ("SymLDL (CUDA)", "SymLDL (CUDA)", C["orange"]),
        ("COCG (CPU)", "COCG (CPU)", C["muted"]),
        ("FGMRES_P3_Ord2 (CPU)", "FGMRES_P3_Ord2 (CPU)", C["sky"]),
        ("FGMRES_P3_Ord2 (CUDA)", "FGMRES_P3_Ord2 (CUDA)", C["blue"]),
    ]

    spd_matrix: dict[str, list[float]] = {k: [] for k, _, _ in solvers_to_plot}
    csv_spd = []
    for c, clbl in zip(ordered, case_labels):
        base = get_res(c, "DenseLU FP64 (CPU)") or get_res(c, "DenseLU FP64 (CUDA)")
        base_name = base["solver"]
        base_ms = base["wall_ms"]
        row = {"case_id": c["id"], "n_atoms": c["n_atoms"], "l_max": c["l_max"],
               "n_dof": c["n_dof"], "baseline": base_name, "baseline_ms": f"{base_ms:.3f}"}
        for s_key, s_lbl, _ in solvers_to_plot:
            r = get_res(c, s_key)
            if r is not None:
                val = base_ms / r["wall_ms"]
                spd_matrix[s_key].append(val)
                row[s_key] = f"{val:.2f}"
                row[f"{s_key}_ms"] = f"{r['wall_ms']:.3f}"
                row[f"{s_key}_rp"] = f"{r['r_p']:.3e}"
            else:
                spd_matrix[s_key].append(np.nan)
                row[s_key] = ""
                row[f"{s_key}_ms"] = ""
                row[f"{s_key}_rp"] = ""
        csv_spd.append(row)
    write_csv("fig3_solver_speedup.csv", list(csv_spd[0].keys()), csv_spd)

    # Case 2B Pareto data
    c2b = cmap["cu111_150eV_large"]
    csv_2b = []
    for r in c2b["results"]:
        csv_2b.append({
            "solver": r["solver"], "device": r["device"], "propagator": r["propagator"],
            "status": r["status"], "wall_ms": f"{r['wall_ms']:.3f}",
            "r_p": f"{r['r_p']:.4e}", "nrmse": f"{r['nrmse']:.4e}", "iters": r.get("iters", ""),
        })
    write_csv("fig3_case2b_pareto.csv", list(csv_2b[0].keys()), csv_2b)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.25})

    # --- Panel (a): Speedup over DenseLU FP64 ---
    x = np.arange(len(ordered))
    bw = 0.155
    for idx, (s_key, s_lbl, col) in enumerate(solvers_to_plot):
        vals = np.array(spd_matrix[s_key], dtype=float)
        mask = np.isfinite(vals)
        offs = x[mask] + (idx - 2.0) * bw
        is_hero = s_key == "FGMRES_P3_Ord2 (CUDA)"
        ax_a.bar(
            offs, vals[mask], bw * (1.06 if is_hero else 0.96),
            color=col, edgecolor=C["ink"], linewidth=1.2 if is_hero else 0.5,
            label=s_lbl, zorder=4 if is_hero else 3,
        )
        if is_hero:
            for ox, val in zip(offs, vals[mask]):
                ax_a.text(ox, val * 1.18, f"{val:.1f}×", ha="center", va="bottom",
                          fontsize=7.3, fontweight="bold", color=C["navy"], zorder=6)

    ax_a.set_yscale("log")
    ax_a.set_ylim(1, 950)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(case_labels, fontsize=7.8)
    ax_a.set_ylabel("Speedup over DenseLU FP64  (×)")
    ax_a.set_title("Speedup vs DenseLU FP64 Across 5 Benchmarks", pad=10)
    ax_a.legend(loc="upper left", ncol=2, fontsize=7.3, columnspacing=0.9, handletextpad=0.35)
    ax_a.text(0.5, -0.205, "*Case 2B baseline: DenseLU FP64 (CUDA), 10,565 ms; all others: DenseLU FP64 (CPU).",
              transform=ax_a.transAxes, ha="center", va="top", fontsize=7.0, color=C["slate"], style="italic")
    style_grid(ax_a, "y")
    panel_tag(ax_a, "(a)", x=-0.12, y=1.03)

    # --- Panel (b): Case 2B Pareto Scatter (R_P vs wall_ms) ---
    RP_FLOOR = 1.0e-30
    pts = []
    for r in c2b["results"]:
        if r.get("status") != "ok":
            continue
        w_ms = float(r["wall_ms"])
        rp_raw = float(r["r_p"])
        rp_plot = max(rp_raw, RP_FLOOR)
        is_fmm = "fmm" in r.get("propagator", "").lower() or "FMM" in r["solver"]
        if is_fmm:
            col, mk, grp = C["teal"], "D", "FMM (CPU)"
        elif r["device"] == "cuda":
            col, mk, grp = C["blue"], "o", "CUDA solvers"
        else:
            col, mk, grp = C["orange"], "s", "CPU solvers"
        pts.append((r["solver"], w_ms, rp_plot, rp_raw, col, mk, grp))

    # Plot Pareto frontier (minimize both w_ms and rp_plot)
    sorted_pts = sorted(pts, key=lambda p: (p[1], p[2]))
    pareto = []
    best_rp = float("inf")
    for p in sorted_pts:
        if p[2] < best_rp:
            pareto.append(p)
            best_rp = p[2]
    px = [p[1] for p in pareto]
    py = [p[2] for p in pareto]
    ax_b.step(px, py, where="post", color=C["navy"], linestyle="--", linewidth=1.2, alpha=0.7, zorder=2, label="Pareto front")

    plotted_groups = set()
    for name, w_ms, rp_p, rp_raw, col, mk, grp in pts:
        is_hero = name in ("FGMRES_P3_Ord2 (CUDA)", "FGMRES_P3_Ord2 (FMM CPU)", "SymLDL (CUDA)")
        sz = 95 if name == "FGMRES_P3_Ord2 (CUDA)" else (70 if is_hero else 52)
        ax_b.scatter(
            w_ms, rp_p, s=sz, c=col, marker=mk,
            edgecolors=C["ink"], linewidths=1.1 if is_hero else 0.7,
            label=grp if grp not in plotted_groups else None, zorder=4,
        )
        plotted_groups.add(grp)

    # Carefully placed non-overlapping annotations for every solver on Case 2B
    label_offsets = {
        "SingleScattering (CPU)":     (30, 0.34, "left", "bottom", (0, 0)),
        "FGMRES_P3_Ord2 (CUDA)":      (17, 2.0e-15, "left", "center", (0, 0)),
        "FGMRES_P3_Ord2 (FMM CPU)":   (58, 4.0e-7, "left", "bottom", (0, 0)),
        "FGMRES_P2_Core (CUDA)":      (108, 2.2e-4, "center", "bottom", (0, 0)),
        "FGMRES_P3_Ord2 (CPU)":       (165, 2.5e-13, "center", "top", (0, 0)),
        "FGMRES_P2_Core (CPU)":       (230, 8.0e-18, "center", "top", (0, 0)),
        "COCG (CPU)":                 (305, 8.0e-6, "center", "bottom", (0, 0)),
        "FGMRES_PMultigrid (CPU)":    (900, 1.8e-13, "center", "top", (0, 0)),
        "FGMRES_Tree (CPU)":          (1050, 2.0e-5, "left", "bottom", (0, 0)),
        "BiCGSTAB_Tree (CPU)":        (1250, 1.0e-7, "left", "bottom", (0, 0)),
        "CBS (CPU)":                  (2200, 8.0e-13, "center", "top", (0, 0)),
        "CBS (CUDA)":                 (4600, 1.2e-6, "left", "bottom", (0, 0)),
        "FGMRES_Sweep (CPU)":         (5200, 4.0e-10, "left", "center", (0, 0)),
        "SymLDL (CUDA)":              (190, 2.0e-22, "right", "bottom", (0, 0)),
        "DenseLU_FP16 (CUDA)":        (720, 4.0e-20, "left", "bottom", (0, 0)),
        "DenseLU (CUDA)":             (950, 4.0e-25, "left", "center", (0, 0)),
        "DenseLU FP64 (CUDA)":        (5800, 2.0e-26, "center", "bottom", (0, 0)),
    }
    short_names = {
        "SingleScattering (CPU)": "SingleScat (CPU)",
        "FGMRES_P3_Ord2 (CUDA)": "FGMRES_P3 (CUDA)\n44.5 ms · 237.6×",
        "FGMRES_P3_Ord2 (FMM CPU)": "FMM CPU\n83.1 ms",
        "FGMRES_P2_Core (CUDA)": "P2_Core\n(CUDA)",
        "FGMRES_P3_Ord2 (CPU)": "FGMRES_P3\n(CPU)",
        "FGMRES_P2_Core (CPU)": "P2_Core (CPU)",
        "COCG (CPU)": "COCG (CPU)",
        "FGMRES_PMultigrid (CPU)": "PMultigrid\n(CPU)",
        "FGMRES_Tree (CPU)": "FGMRES_Tree",
        "BiCGSTAB_Tree (CPU)": "BiCGSTAB_Tree",
        "CBS (CPU)": "CBS (CPU)",
        "CBS (CUDA)": "CBS (CUDA)",
        "FGMRES_Sweep (CPU)": "Sweep (CPU)",
        "SymLDL (CUDA)": "SymLDL (CUDA)\n465 ms",
        "DenseLU_FP16 (CUDA)": "DenseLU_FP16\n(CUDA)",
        "DenseLU (CUDA)": "DenseLU\n(CUDA)",
        "DenseLU FP64 (CUDA)": "DenseLU FP64\n(CUDA ref, R_P=0)",
    }

    for name, w_ms, rp_p, rp_raw, col, mk, grp in pts:
        if name not in label_offsets:
            continue
        tx, ty, ha, va, _ = label_offsets[name]
        is_hero = name == "FGMRES_P3_Ord2 (CUDA)"
        ax_b.annotate(
            short_names[name],
            xy=(w_ms, rp_p), xytext=(tx, ty),
            ha=ha, va=va,
            fontsize=6.35 if not is_hero else 6.85,
            fontweight="bold" if is_hero else "normal",
            color=C["navy"] if is_hero else C["ink"],
            arrowprops=dict(arrowstyle="-", color=C["muted"], lw=0.65, shrinkA=1, shrinkB=3.5),
            zorder=5,
        )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(13, 21000)
    ax_b.set_ylim(2e-31, 4.0)
    ax_b.set_yticks([1e-30, 1e-25, 1e-20, 1e-15, 1e-10, 1e-5, 1e0])
    ax_b.set_yticklabels(["0 (ref)", "10⁻²⁵", "10⁻²⁰", "10⁻¹⁵", "10⁻¹⁰", "10⁻⁵", "10⁰"])
    ax_b.axhline(1e-29, color=C["grid"], linestyle=":", lw=0.8)
    ax_b.set_xlabel("Wall Time  (ms, log scale)")
    ax_b.set_ylabel("Pendry $R_P$ vs DenseLU FP64  (lower is better)")
    ax_b.set_title("Case 2B Accuracy–Speed Pareto (151 at, N=7,399)", pad=10)
    ax_b.legend(loc="lower left", fontsize=7.5)
    style_grid(ax_b, "both")
    panel_tag(ax_b, "(b)", x=-0.13, y=1.03)

    save_fig(fig, "fig3_solver_pareto")


# ---------------------------------------------------------------------------
# Figure 4: Cluster-Size Scaling (Cu(111), 31 -> 4,649 atoms / 74,384 DOF)
# ---------------------------------------------------------------------------
def make_fig4_cluster_scaling(scaling: dict[str, Any]) -> None:
    cs = scaling["cluster_scaling"]
    rows = cs["rows"]
    b_vram = scaling["hardware"]["b_vram_mib"]
    total_vram = scaling["hardware"]["gpu_info"]["vram_total_mib"]

    write_csv(
        "fig4_cluster_scaling.csv",
        ["label", "n_atoms", "N_dof", "status", "wall_ms", "solve_ms", "gpu_vram_mib",
         "est_vram_mib", "host_rss_mib", "R_P_vs_ref", "ref_solver"],
        [{
            "label": r["label"], "n_atoms": r["n_atoms"], "N_dof": r["N_dof"], "status": r["status"],
            "wall_ms": r.get("wall_ms"), "solve_ms": r.get("solve_ms"),
            "gpu_vram_mib": r.get("gpu_vram_mib"), "est_vram_mib": r.get("est_vram_mib"),
            "host_rss_mib": r.get("host_rss_mib"), "R_P_vs_ref": r.get("R_P_vs_ref"),
            "ref_solver": r.get("ref_solver"),
        } for r in rows],
    )

    series_spec = [
        ("DenseLU_FP64_CUDA",      "DenseLU FP64 (CUDA)",  C["vermilion"], "s", "-",  1.8),
        ("DenseLU_FP32_CUDA",      "DenseLU FP32 (CUDA)",  C["purple"],    "^", "-",  1.8),
        ("SymLDL_CUDA",            "SymLDL (CUDA)",        C["orange"],    "v", "-",  1.8),
        ("PairRTR_FGMRES_P3_CUDA", "PairRTR GPU",          C["blue"],      "o", "-",  2.1),
        ("FMM_FGMRES_P3_CPU",      "FMM CPU",              C["sky"],       "D", "--", 1.7),
        ("FMM_FGMRES_P3_CUDA",     "FMM GPU",              C["teal"],      "o", "-",  2.2),
    ]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"wspace": 0.24})

    # --- Panel (a): Wall Time vs N_dof ---
    for key, lbl, col, mk, ls, lw in series_spec:
        pts = sorted(
            [(r["N_dof"], r["wall_ms"], r["n_atoms"]) for r in rows if r["label"] == key and r["status"] == "ok"],
            key=lambda p: p[0],
        )
        if not pts:
            continue
        nd = np.array([p[0] for p in pts], dtype=float)
        wm = np.array([p[1] for p in pts], dtype=float)
        ax_a.plot(nd, wm, color=col, marker=mk, linestyle=ls, linewidth=lw,
                  markersize=5.6, markeredgecolor=C["ink"], markeredgewidth=0.55,
                  label=lbl, zorder=4)

    # Power-law guides (cleanly separated from data curves)
    xg3 = np.array([1500.0, 5200.0])
    yg3 = 180.0 * (xg3 / 1500.0) ** 3
    ax_a.plot(xg3, yg3, color=C["vermilion"], linestyle=":", lw=1.2, alpha=0.8, zorder=1)
    ax_a.text(2850, 2600, r"$\mathcal{O}(N^3)$", fontsize=8.0, color=C["vermilion"], rotation=32, ha="center")

    xg2 = np.array([10000.0, 70000.0])
    yg2 = 100.0 * (xg2 / 10000.0) ** 1.7
    ax_a.plot(xg2, yg2, color=C["teal"], linestyle=":", lw=1.2, alpha=0.8, zorder=1)
    ax_a.text(32000, 460, r"$\mathcal{O}(N^{1.7})$", fontsize=8.0, color="#006B4E", rotation=21, ha="center")

    # Annotate largest cluster point
    fmm_max = max([r for r in rows if r["label"] == "FMM_FGMRES_P3_CUDA" and r["status"] == "ok"],
                  key=lambda r: r["N_dof"])
    ax_a.annotate(
        f"{fmm_max['n_atoms']:,} atoms\nN={fmm_max['N_dof']:,}\n{fmm_max['wall_ms']/1000:.2f} s",
        xy=(fmm_max["N_dof"], fmm_max["wall_ms"]),
        xytext=(33000, 24000),
        ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#006B4E",
        bbox=dict(boxstyle="round,pad=0.25", fc=C["bg_teal"], ec=C["teal"], lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=C["teal"], lw=1.0, shrinkB=4),
        zorder=6,
    )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(380, 105000)
    ax_a.set_ylim(1.4, 85000)
    ax_a.set_xlabel("Degrees of Freedom  $N_{\\mathrm{dof}} = N_{\\mathrm{at}}(l_{\\max}+1)^2$")
    ax_a.set_ylabel("Wall Time  (ms, log scale)")
    ax_a.set_title("Cu(111) Cluster Scaling ($l_{\\max}=3$, 150 eV, 31 angles)", pad=10)
    ax_a.legend(loc="upper left", ncol=2, fontsize=7.4, columnspacing=0.9, handletextpad=0.4)
    style_grid(ax_a, "both")
    panel_tag(ax_a, "(a)", x=-0.12, y=1.03)

    # Secondary top axis with atom count markers for reference
    ax_a_top = ax_a.twiny()
    ax_a_top.set_xscale("log")
    ax_a_top.set_xlim(ax_a.get_xlim())
    atom_ticks = [31, 163, 569, 1592, 4649]
    ax_a_top.set_xticks([a * 16 for a in atom_ticks])
    ax_a_top.set_xticklabels([f"{a:,}" for a in atom_ticks], fontsize=7.2, color=C["slate"])
    ax_a_top.spines["top"].set_visible(True)
    ax_a_top.spines["top"].set_color(C["muted"])
    ax_a_top.spines["top"].set_linewidth(0.6)
    ax_a_top.spines["right"].set_visible(False)
    ax_a_top.set_xlabel("Atoms", fontsize=7.8, color=C["slate"], labelpad=3)

    # --- Panel (b): Peak VRAM vs N_dof ---
    for key, lbl, col, mk, ls, lw in series_spec:
        if "CPU" in key:
            continue
        pts = sorted(
            [(r["N_dof"], r["gpu_vram_mib"], r.get("R_P_vs_ref")) for r in rows if r["label"] == key and r["status"] == "ok"],
            key=lambda p: p[0],
        )
        if not pts:
            continue
        nd = np.array([p[0] for p in pts], dtype=float)
        vm = np.array([p[1] for p in pts], dtype=float)
        ax_b.plot(nd, vm, color=col, marker=mk, linestyle=ls, linewidth=lw,
                  markersize=5.6, markeredgecolor=C["ink"], markeredgewidth=0.55,
                  label=lbl, zorder=4)

    # Ceiling and B_vram budget lines + safe headroom shading
    ax_b.axhline(total_vram, color=C["vermilion"], linestyle="--", lw=1.4, zorder=2)
    ax_b.text(460, total_vram + 65, f"RTX A500 total VRAM: {total_vram:,.2f} MiB",
              fontsize=7.3, fontweight="bold", color=C["vermilion"], va="bottom")

    ax_b.axhline(b_vram, color=C["navy"], linestyle="-.", lw=1.3, zorder=2)
    ax_b.text(460, b_vram + 65, f"Dispatcher budget  $B_{{\\mathrm{{vram}}}}$: {b_vram:,.1f} MiB",
              fontsize=7.3, fontweight="bold", color=C["navy"], va="bottom")

    ax_b.axhspan(b_vram, total_vram, color=C["bg_red"], alpha=0.45, zorder=0)
    ax_b.text(98000, 3030, "safety\nreserve", ha="right", va="center", fontsize=6.9, color="#8C3A00", style="italic")

    # Annotate FMM vs PairRTR R_P values
    fmm_lookup = {r["N_dof"]: r for r in rows if r["label"] == "FMM_FGMRES_P3_CUDA" and r["status"] == "ok"}
    for ndof_t, txt_xy, ha_t in [
        (16592, (15800, 1785), "center"),
        (25472, (48000, 1885), "center"),
    ]:
        r = fmm_lookup.get(ndof_t)
        if r and r.get("R_P_vs_ref") is not None:
            ax_b.annotate(
                f"FMM vs PairRTR\n$R_P = {r['R_P_vs_ref']:.1e}$",
                xy=(ndof_t, r["gpu_vram_mib"]),
                xytext=txt_xy,
                ha=ha_t, va="bottom", fontsize=6.9, color="#006B4E", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc=C["bg_teal"], ec=C["teal"], lw=0.75),
                arrowprops=dict(arrowstyle="-|>", color=C["teal"], lw=0.9, shrinkB=4),
                zorder=6,
            )

    # Annotate peak observed VRAM
    ax_b.annotate(
        f"peak 1,602 MiB\n(42% of total)",
        xy=(36464, 1601.62), xytext=(46000, 1080),
        ha="center", va="center", fontsize=6.9, color=C["ink"],
        arrowprops=dict(arrowstyle="-|>", color=C["slate"], lw=0.85, shrinkB=4),
        zorder=6,
    )

    ax_b.set_xscale("log")
    ax_b.set_xlim(380, 105000)
    ax_b.set_ylim(720, 4200)
    ax_b.set_xlabel("Degrees of Freedom  $N_{\\mathrm{dof}}$")
    ax_b.set_ylabel("Peak GPU VRAM  (MiB)")
    ax_b.set_title("GPU Memory Footprint vs Dispatcher Ceiling", pad=10)
    ax_b.legend(loc="center left", bbox_to_anchor=(0.015, 0.725), ncol=2,
                fontsize=7.3, columnspacing=0.9, handletextpad=0.4)
    style_grid(ax_b, "both")
    panel_tag(ax_b, "(b)", x=-0.12, y=1.03)

    save_fig(fig, "fig4_cluster_scaling")


# ---------------------------------------------------------------------------
# Figure 5: Modern Ecosystem Performance (Batch HT, ML Adjoint, Descriptors)
# ---------------------------------------------------------------------------
def make_fig5_ht_ml_perf(scaling: dict[str, Any]) -> None:
    batch = scaling["batch_throughput"]
    ml = scaling["ml_torch_adjoint"]
    desc = scaling["descriptors"]

    # CSV exports
    b_rows = []
    for r in batch["runs"]:
        b_rows.append({
            "mode": f"W={r['max_workers']} (cold)",
            "max_workers": r["max_workers"], "resume": False, "n_jobs": r["n_jobs"],
            "wall_s": r["wall_s"], "throughput_jobs_per_s": r["throughput_jobs_per_s"],
            "n_ok": r["n_ok"], "n_cached": r["n_cached"], "oom_count": r["oom_count"],
        })
    rt = batch["resume_test"]
    b_rows.append({
        "mode": f"W={rt['max_workers']} (resume)",
        "max_workers": rt["max_workers"], "resume": True, "n_jobs": rt["n_jobs"],
        "wall_s": rt["wall_s"], "throughput_jobs_per_s": rt["throughput_jobs_per_s"],
        "n_ok": rt["n_ok"], "n_cached": rt["n_cached"], "oom_count": 0,
    })
    write_csv("fig5_batch_throughput.csv", list(b_rows[0].keys()), b_rows)
    write_csv("fig5_ml_adjoint.csv", list(ml["rows"][0].keys()), ml["rows"])
    write_csv("fig5_descriptors.csv", list(desc["rows"][0].keys()), desc["rows"])

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(14.6, 4.75),
        gridspec_kw={"width_ratios": [0.95, 1.15, 1.05], "wspace": 0.30},
    )

    # --- Panel (a): korringa.batch HT throughput ---
    bx = np.arange(len(b_rows))
    b_vals = [r["throughput_jobs_per_s"] for r in b_rows]
    b_cols = [C["blue"], C["sky"], C["sky"], C["teal"]]
    b_hatch = ["", "", "//", ""]
    for i, (xv, val, col, ht) in enumerate(zip(bx, b_vals, b_cols, b_hatch)):
        ax_a.bar(xv, val, 0.60, color=col, edgecolor=C["ink"], linewidth=0.8, hatch=ht, zorder=3)
        ax_a.text(xv, val * 1.24, f"{val:,.1f}\n({b_rows[i]['wall_s']:.2f} s)",
                  ha="center", va="bottom", fontsize=7.0,
                  fontweight="bold" if i in (0, 3) else "normal",
                  color="#006B4E" if i == 3 else C["ink"])

    ax_a.set_yscale("log")
    ax_a.set_ylim(4, 5200)
    ax_a.set_xticks(bx)
    ax_a.set_xticklabels(["W=1\nin-proc", "W=2\nspawn", "W=4\nspawn", "W=4\nresume"], fontsize=8.0)
    ax_a.set_ylabel("Throughput  (jobs / s, log scale)")
    ax_a.set_title("korringa.batch HT (16 Cu/Ag jobs)", pad=10)
    ax_a.text(0.03, 0.94, "0 OOMs · 0 errors\n123.3× resume vs cold W=4\n(short ~34 ms jobs:\n spawn overhead dominates)",
              transform=ax_a.transAxes, ha="left", va="top", fontsize=6.7, color=C["slate"],
              bbox=dict(boxstyle="round,pad=0.25", fc=C["bg_soft"], ec=C["grid"], lw=0.65))
    style_grid(ax_a, "y")
    panel_tag(ax_a, "(a)", x=-0.16, y=1.03)

    # --- Panel (b): korringa.ml.torch Adjoint vs Full FD ---
    mr = ml["rows"]
    mx = np.arange(len(mr))
    mw = 0.25
    fwd = [r["forward_ms"] for r in mr]
    bwd = [r["backward_ms"] for r in mr]
    fd = [r["extrapolated_full_fd_ms"] for r in mr]
    spd = [r["speedup_adjoint_vs_full_fd"] for r in mr]

    ax_b.bar(mx - mw, fwd, mw, label="Forward", color=C["sky"], edgecolor=C["ink"], linewidth=0.55, zorder=3)
    ax_b.bar(mx, bwd, mw, label="Backward (adjoint)", color=C["blue"], edgecolor=C["ink"], linewidth=0.65, zorder=3)
    ax_b.bar(mx + mw, fd, mw, label="Full FD (extrap.)", color=C["vermilion"], edgecolor=C["ink"], linewidth=0.55, zorder=3)

    for i in range(len(mr)):
        ax_b.text(mx[i] + mw, fd[i] * 1.20, f"{spd[i]:.1f}×", ha="center", va="bottom",
                  fontsize=7.6, fontweight="bold", color=C["navy"],
                  bbox=dict(boxstyle="round,pad=0.14", fc=C["bg_blue"], ec=C["blue"], lw=0.6))
        ax_b.text(mx[i], bwd[i] * 1.18, f"{bwd[i]:.1f}", ha="center", va="bottom",
                  fontsize=6.5, color=C["blue"])

    ax_b.set_yscale("log")
    ax_b.set_ylim(0.8, 16000)
    ax_b.set_xticks(mx)
    ax_b.set_xticklabels([f"{r['n_atoms']} at\n(N={r['N_dof']})" for r in mr], fontsize=8.0)
    ax_b.set_ylabel("Wall Time  (ms, log scale)")
    ax_b.set_title("korringa.ml.torch Adjoint vs Full FD", pad=10)
    ax_b.legend(loc="upper left", fontsize=7.4, handletextpad=0.35)
    ax_b.text(0.5, -0.185, f"cos_sim ≥ {min(r['cos_sim'] for r in mr):.5f}  ·  tol = {ml['solver_tol']:.0e}  ·  PyTorch {ml['torch_version'].split('+')[0]}",
              transform=ax_b.transAxes, ha="center", va="top", fontsize=6.9, color=C["slate"], style="italic")
    style_grid(ax_b, "y")
    panel_tag(ax_b, "(b)", x=-0.15, y=1.03)

    # --- Panel (c): korringa.descriptors throughput & symmetry invariance ---
    dr = desc["rows"]
    dx = np.arange(len(dr))
    ms_c = [r["ms_per_cluster"] for r in dr]
    e_so3 = [r["max_so3_err"] for r in dr]
    e_tr = [r["max_translation_err"] for r in dr]
    e_pm = [r["max_perm_err"] for r in dr]

    bars_c = ax_c.bar(dx, ms_c, 0.48, color=C["bg_teal"], edgecolor=C["teal"], linewidth=1.1,
                      label="Time (ms/cluster)", zorder=2)
    for i, val in enumerate(ms_c):
        ax_c.text(dx[i], val + 0.75, f"{val:.1f} ms", ha="center", va="bottom",
                  fontsize=6.9, fontweight="bold", color="#006B4E",
                  bbox=dict(boxstyle="round,pad=0.10", fc=C["white"], ec="none", alpha=0.82), zorder=4)

    ax_c.set_ylim(0, 42)
    ax_c.set_xticks(dx)
    ax_c.set_xticklabels([f"{r['n_atoms']} at\n({r['clusters_per_s']:.0f}/s)" for r in dr], fontsize=7.6)
    ax_c.set_ylabel("Compute Time  (ms / cluster)", color="#006B4E")
    ax_c.tick_params(axis="y", colors="#006B4E")
    ax_c.set_title(f"korringa.descriptors (dim={dr[0]['feature_dim']})", pad=10)
    style_grid(ax_c, "y")

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_color(C["slate"])
    ax_c2.spines["right"].set_linewidth(0.85)
    ax_c2.plot(dx - 0.10, e_so3, "o-", color=C["blue"], markersize=5.2, lw=1.2, label="SO(3) err", zorder=5)
    ax_c2.plot(dx, e_tr, "s--", color=C["orange"], markersize=4.8, lw=1.2, label="Translation err", zorder=5)
    ax_c2.plot(dx + 0.10, e_pm, "^:", color=C["purple"], markersize=5.2, lw=1.2, label="Permutation err", zorder=5)
    ax_c2.axhline(1e-14, color=C["vermilion"], linestyle="--", lw=0.95, alpha=0.85, zorder=3)
    ax_c2.text(-0.42, 1.25e-14, "10⁻¹⁴", fontsize=6.9, color=C["vermilion"], ha="left", va="bottom", fontweight="bold")
    ax_c2.set_yscale("log")
    ax_c2.set_ylim(1.2e-16, 1.4e-13)
    ax_c2.set_ylabel("Max Invariance Error  (log scale)", color=C["ink"])

    # Combined clean legend at top-left
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.7, ncol=2,
                 columnspacing=0.7, handletextpad=0.35)
    panel_tag(ax_c, "(c)", x=-0.16, y=1.03)

    save_fig(fig, "fig5_ht_ml_perf")


# ---------------------------------------------------------------------------
# Figure 6: Real Experimental Datasets Showcase (2x3 grid)
# ---------------------------------------------------------------------------
def make_fig6_experimental_tier_b(exp: dict[str, Any]) -> None:
    ds = exp["datasets"]

    # Summary CSV
    sum_rows = []
    for key, d in ds.items():
        fp = d.get("fp_comparison")
        sum_rows.append({
            "key": key,
            "name": d["name"],
            "reference": d["reference"],
            "axis": d["axis"],
            "input_kind": d["input_kind"],
            "n_atoms": d.get("n_atoms", ""),
            "R_P_dV0_0": d["R_P_dV0_0"],
            "R_P_dV0_opt": d["R_P_dV0_opt"],
            "RR": d.get("RR", ""),
            "fp_R_P_dV0_0": fp["R_P_dV0_0"] if fp else "",
            "fp_R_P_dV0_opt": fp["R_P_dV0_opt"] if fp else "",
        })
    write_csv("fig6_experimental_summary.csv", list(sum_rows[0].keys()), sum_rows)

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.2), gridspec_kw={"wspace": 0.23, "hspace": 0.34})
    ax_flat = axes.ravel()

    # Shared figure-level legend at top
    legend_handles = [
        Line2D([0], [0], color=C["ink"], lw=1.6, marker="o", markersize=2.6, label="Experiment"),
        Line2D([0], [0], color=C["sky"], lw=1.35, ls="--", label="Calc. initial  ($\\Delta V_0 = 0$ / MT)"),
        Line2D([0], [0], color=C["blue"], lw=1.75, ls="-", label="Calc. shifted/opt  (or FP for Osterwalder)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.992),
        ncol=3, fontsize=9.0, frameon=False, columnspacing=1.8, handlelength=2.4,
    )

    def annotate_metrics(ax: mpl.axes.Axes, text: str, loc: str = "upper right") -> None:
        pos = {
            "upper right":  (0.97, 0.96, "right", "top"),
            "upper left":   (0.03, 0.96, "left", "top"),
            "lower right":  (0.97, 0.04, "right", "bottom"),
            "lower left":   (0.03, 0.04, "left", "bottom"),
        }[loc]
        ax.text(
            pos[0], pos[1], text,
            transform=ax.transAxes, ha=pos[2], va=pos[3],
            fontsize=6.9, color=C["ink"], linespacing=1.32,
            bbox=dict(boxstyle="round,pad=0.28", fc=C["white"], ec=C["muted"], lw=0.75, alpha=0.92),
            zorder=8,
        )

    # Panel (a): h-BN/Ni(111) 1D PhD zip
    d = ds["hBN_Ni111_zip_1D_PhD"]
    cv = d["curves"]
    x, ye, yi, yo = np.array(cv["x"]), np.array(cv["exp_chi"]), np.array(cv["calc_chi_init"]), np.array(cv["calc_chi_opt"])
    write_csv("fig6_curves_hBN_Ni111.csv", ["kinetic_eV", "exp_chi", "calc_chi_init", "calc_chi_opt"],
              [{"kinetic_eV": a, "exp_chi": b, "calc_chi_init": c, "calc_chi_opt": e} for a, b, c, e in zip(x, ye, yi, yo)])
    ax = ax_flat[0]
    ax.plot(x, ye, color=C["ink"], lw=1.45, marker="o", ms=2.2, zorder=4)
    ax.plot(x, yi, color=C["sky"], lw=1.25, ls="--", zorder=3)
    ax.plot(x, yo, color=C["blue"], lw=1.65, zorder=5)
    ax.axhline(0, color=C["muted"], lw=0.6, zorder=1)
    ax.set_xlabel("Kinetic Energy  (eV)")
    ax.set_ylabel("Modulation  $\\chi(E)$")
    ax.set_title("h-BN/Ni(111) N 1s 1D PhD", pad=8)
    ax.set_ylim(min(ye.min(), yi.min(), yo.min()) - 0.10, max(ye.max(), yi.max(), yo.max()) + 0.28)
    annotate_metrics(
        ax,
        f"$R_P(\\Delta V_0=0) = {d['R_P_dV0_0']:.3f}$\n"
        f"$R_P(\\Delta V_{{0,\\mathrm{{opt}}}}) = {d['R_P_dV0_opt']:.3f}$  ($\\Delta V_0={d['dV0_opt_eV']:+.0f}$ eV)\n"
        f"$RR = {d['RR']:.3f}$",
        loc="upper right",
    )
    style_grid(ax, "y")
    panel_tag(ax, "(a)", x=-0.16, y=1.04)

    # Panel (b): h-BN Osterwalder/Muntwiler (104,110) gap MT vs FP
    d = ds["hBN_Osterwalder1995_gap"]
    cv = d["curves"]
    x, ye, ym, yf = np.array(cv["x"]), np.array(cv["exp_chi"]), np.array(cv["mt_chi"]), np.array(cv["fp_chi"])
    write_csv("fig6_curves_hBN_Osterwalder.csv", ["kinetic_eV", "exp_chi", "mt_chi", "fp_chi"],
              [{"kinetic_eV": a, "exp_chi": b, "mt_chi": c, "fp_chi": e} for a, b, c, e in zip(x, ye, ym, yf)])
    ax = ax_flat[1]
    gap0, gap1 = d["gap_eV"]
    ax.axvspan(gap0, gap1, color=C["bg_amber"], alpha=0.85, zorder=0)
    ax.text((gap0 + gap1) / 2, -0.56, "gap", ha="center", va="bottom", fontsize=6.4, color="#8A5A00", style="italic")
    ax.plot(x, ye, color=C["ink"], lw=1.45, marker="o", ms=2.4, zorder=4)
    ax.plot(x, ym, color=C["sky"], lw=1.35, ls="--", zorder=3)
    ax.plot(x, yf, color=C["blue"], lw=1.70, zorder=5)
    ax.axhline(0, color=C["muted"], lw=0.6, zorder=1)
    ax.set_xlabel("Kinetic Energy  (eV)")
    ax.set_ylabel("Modulation  $\\chi(E)$")
    ax.set_title("h-BN N 1s (Osterwalder 1995, MT vs FP)", pad=8)
    ax.set_ylim(-0.60, 1.05)
    fp = d["fp_comparison"]
    annotate_metrics(
        ax,
        f"MT: $R_P(0)={d['R_P_dV0_0']:.3f}$,  $R_P({d['dV0_opt_eV']:+.0f})={d['R_P_dV0_opt']:.3f}$\n"
        f"FP: $R_P(0)={fp['R_P_dV0_0']:.3f}$,  $R_P({fp['dV0_opt_eV']:+.0f})={fp['R_P_dV0_opt']:.3f}$\n"
        f"$RR = {d['RR']:.3f}$",
        loc="upper right",
    )
    style_grid(ax, "y")
    panel_tag(ax, "(b)", x=-0.16, y=1.04)

    # Panel (c): Sb/Ag(111) Cruguel 1997
    d = ds["Sb_Ag111_Cruguel1997"]
    cv = d["curves"]
    x, ye, yi, yo = np.array(cv["x"]), np.array(cv["exp"]), np.array(cv["calc_init"]), np.array(cv["calc_opt"])
    write_csv("fig6_curves_Sb_Ag111.csv", ["phi_deg", "exp", "calc_init", "calc_opt"],
              [{"phi_deg": a, "exp": b, "calc_init": c, "calc_opt": e} for a, b, c, e in zip(x, ye, yi, yo)])
    ax = ax_flat[2]
    ax.plot(x, ye, color=C["ink"], lw=1.45, marker="o", ms=2.1, zorder=4)
    ax.plot(x, yi, color=C["sky"], lw=1.25, ls="--", zorder=3)
    ax.plot(x, yo, color=C["blue"], lw=1.65, zorder=5)
    ax.set_xlabel("Azimuthal Angle  $\\phi$  (deg)")
    ax.set_ylabel("Normalized Intensity  (arb. u.)")
    ax.set_title("Sb/Ag(111) Sb 4d (Cruguel 1997, 80 eV)", pad=8)
    ax.set_ylim(-0.08, 1.48)
    bp = d["best_params"]
    annotate_metrics(
        ax,
        f"$R_P(\\Delta V_0=0) = {d['R_P_dV0_0']:.3f}$\n"
        f"$R_P(\\mathrm{{opt}}) = {d['R_P_dV0_opt']:.3f}$\n"
        f"$V_0={bp['V0_eV']:.2f}$ eV, $\\Delta z={bp['sb_dz']:+.2f}$ Å",
        loc="upper right",
    )
    style_grid(ax, "y")
    panel_tag(ax, "(c)", x=-0.16, y=1.04)

    # Panel (d): c(2x2)-CO/Ni(100) Hoeft 2003
    d = ds["CO_Ni100_Hoeft2003"]
    cv = d["curves"]
    x, ye, yi, yo = np.array(cv["x"]), np.array(cv["exp_chi"]), np.array(cv["calc_chi_init"]), np.array(cv["calc_chi_opt"])
    write_csv("fig6_curves_CO_Ni100.csv", ["kinetic_eV", "exp_chi", "calc_chi_init", "calc_chi_opt"],
              [{"kinetic_eV": a, "exp_chi": b, "calc_chi_init": c, "calc_chi_opt": e} for a, b, c, e in zip(x, ye, yi, yo)])
    ax = ax_flat[3]
    ax.plot(x, ye, color=C["ink"], lw=1.45, marker="o", ms=2.1, zorder=4)
    ax.plot(x, yi, color=C["sky"], lw=1.25, ls="--", zorder=3)
    ax.plot(x, yo, color=C["blue"], lw=1.65, zorder=5)
    ax.axhline(0, color=C["muted"], lw=0.6, zorder=1)
    ax.set_xlabel("Kinetic Energy  (eV)")
    ax.set_ylabel("Modulation  $\\chi(E)$")
    ax.set_title("c(2×2)-CO/Ni(100) C 1s (Hoeft 2003)", pad=8)
    ax.set_ylim(min(ye.min(), yi.min(), yo.min()) - 0.12, max(ye.max(), yi.max(), yo.max()) + 0.42)
    annotate_metrics(
        ax,
        f"$R_P(\\Delta V_0=0) = {d['R_P_dV0_0']:.3f}$\n"
        f"$R_P(\\Delta V_{{0,\\mathrm{{opt}}}}) = {d['R_P_dV0_opt']:.3f}$  ($\\Delta V_0={d['dV0_opt_eV']:+.0f}$ eV)\n"
        f"$RR = {d['RR']:.3f}$",
        loc="upper right",
    )
    style_grid(ax, "y")
    panel_tag(ax, "(d)", x=-0.16, y=1.04)

    # Panel (e): BLG/SiC(0001) Razado 2018
    d = ds["BLG_SiC0001_Razado2018"]
    cv = d["curves"]
    x, ye, yi, yo = np.array(cv["x"]), np.array(cv["exp"]), np.array(cv["calc_init"]), np.array(cv["calc_opt"])
    write_csv("fig6_curves_BLG_SiC0001.csv", ["phi_deg", "exp", "calc_init", "calc_opt"],
              [{"phi_deg": a, "exp": b, "calc_init": c, "calc_opt": e} for a, b, c, e in zip(x, ye, yi, yo)])
    ax = ax_flat[4]
    ax.plot(x, ye, color=C["ink"], lw=1.25, zorder=4)
    ax.plot(x, yi, color=C["sky"], lw=1.15, ls="--", zorder=3)
    ax.plot(x, yo, color=C["blue"], lw=1.45, zorder=5)
    ax.set_xlabel("Azimuthal Angle  $\\phi$  (deg)")
    ax.set_ylabel("Shifted Intensity  (arb. u.)")
    ax.set_title(f"BLG/SiC(0001) C 1s (Razado 2018, $\\theta={cv['trace_polar_deg']}^\\circ$)", pad=8)
    ax.set_ylim(0.32, 2.02)
    annotate_metrics(
        ax,
        f"5-polar avg: $R_P(0) = {d['R_P_dV0_0']:.3f}$\n"
        f"$R_P(\\mathrm{{opt}}) = {d['R_P_dV0_opt']:.3f}$  ($\\phi_0={d['best_phi0_deg']:.0f}^\\circ$)\n"
        f"$\\theta={cv['trace_polar_deg']}^\\circ$: {d['per_polar_R_P_init'][0]:.3f} → {d['per_polar_R_P_opt'][0]:.3f}",
        loc="upper right",
    )
    style_grid(ax, "y")
    panel_tag(ax, "(e)", x=-0.16, y=1.04)

    # Panel (f): CO/Fe(001) Saiki 1989
    d = ds["CO_Fe001_Saiki1989"]
    cv = d["curves"]
    x, ye, yi, yo = np.array(cv["x"]), np.array(cv["exp"]), np.array(cv["calc_init"]), np.array(cv["calc_opt"])
    write_csv("fig6_curves_CO_Fe001.csv", ["theta_deg", "exp", "calc_init", "calc_opt"],
              [{"theta_deg": a, "exp": b, "calc_init": c, "calc_opt": e} for a, b, c, e in zip(x, ye, yi, yo)])
    ax = ax_flat[5]
    ax.plot(x, ye, color=C["ink"], lw=1.25, zorder=4)
    ax.plot(x, yi, color=C["sky"], lw=1.15, ls="--", zorder=3)
    ax.plot(x, yo, color=C["blue"], lw=1.45, zorder=5)
    ax.set_xlabel("Polar Angle  $\\theta$  (deg)")
    ax.set_ylabel("Normalized Intensity  (arb. u.)")
    ax.set_title("CO/Fe(001) [100] Polar (Saiki 1989, 1202 eV)", pad=8)
    y_lo = min(ye.min(), yi.min(), yo.min())
    y_hi = max(ye.max(), yi.max(), yo.max())
    ax.set_ylim(y_lo - 0.10 * (y_hi - y_lo), y_hi + 0.40 * (y_hi - y_lo))
    annotate_metrics(
        ax,
        f"$R_P(\\Delta V_0=0) = {d['R_P_dV0_0']:.3f}$\n"
        f"$R_P(\\mathrm{{opt}}) = {d['R_P_dV0_opt']:.3f}$  ($\\tau={d['tau_opt_deg']:.0f}^\\circ$)\n"
        f"initial $\\tau={d['tau_init_deg']:.0f}^\\circ$ · 4 domains",
        loc="upper right",
    )
    style_grid(ax, "y")
    panel_tag(ax, "(f)", x=-0.16, y=1.04)

    # Subtitle note on fixed-potential raw benchmarks
    fig.text(
        0.5, 0.008,
        "Uniform pole-free korringa.metrics.pendry_rp; R_P(ΔV0=0) reported before ΔV0/parameter shifts. Raw fixed-potential cluster models shown verbatim (RR shown where defined on χ(E) datasets).",
        ha="center", va="bottom", fontsize=7.6, color=C["slate"], style="italic",
    )
    fig.subplots_adjust(top=0.905, bottom=0.085, left=0.055, right=0.985)
    save_fig(fig, "fig6_experimental_tier_b")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    cross = load_json(DATA_DIR_IN / "pub1_cross_code.json")
    scaling = load_json(DATA_DIR_IN / "pub1_scaling.json")
    exp = load_json(DATA_DIR_IN / "pub1_experimental.json")
    solvers = load_json(BENCH_DIR / "all_solvers_bench.json")

    make_fig1_architecture(cross, scaling)
    make_fig2_tier_a_parity(cross)
    make_fig3_solver_pareto(solvers)
    make_fig4_cluster_scaling(scaling)
    make_fig5_ht_ml_perf(scaling)
    make_fig6_experimental_tier_b(exp)
    print("All 6 CPC figures (PDF + 300 dpi PNG) and CSV tables generated.")


if __name__ == "__main__":
    main()
