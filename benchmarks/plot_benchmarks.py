#!/usr/bin/env python3
"""Generate publication-quality benchmark figures for korringa under benchmarks/figures/:
  1. fig1_tier1_parity_vs_refs.png         - Tier-1 parity: korringa vs EDAC, MsSpec, MSCD
  2. fig2_corehole_v0_arpefs.png            - Tier-2 Core-Hole (Z+1/Slater) & dynamic V0(E) ARPEFS
  3. fig3_reciprocity_vs_forward.png        - Multi-depth slab Forward vs Reciprocity parity & speedup
  4. fig4_adaptive_lmax_shellgemm.png       - Adaptive-lmax DOF compression + x86 Shell-GEMM CPU speedup
  5. fig5_dft_barrier_cohen_fano.png        - Smooth DFT/Jennings barrier vs Snell & Cohen-Fano LCAO fringes
  6. fig6_fmm_scaling_10k.png               - O(N) FMM scaling 13 -> 10,553 atoms & 4 GiB VRAM wall
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_kor_bench")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from benchmarks.analyze_results import _load_kor_arr
from benchmarks.cache_loader import edac_snell_jacobian, load_legacy_results, load_ref_array, load_ref_baseline
from benchmarks.geometries import MATERIALS
from benchmarks.metrics import normalize_curve, pendry_r_factor

DATA_DIR = BENCH_DIR / "data"
FIG_DIR = BENCH_DIR / "figures"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.3,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

TARGET_ORDER = [
    ("Cu111_3p", r"Cu(111) Cu $3p$"),
    ("Cu111_2p", r"Cu(111) Cu $2p$"),
    ("Si001_2p", r"Si(001) Si $2p$"),
    ("W110_4f", r"W(110) W $4f$"),
    ("MgO001_O1s", r"MgO(001) O $1s$"),
    ("MgO001_Mg2p", r"MgO(001) Mg $2p$"),
]


def plot_fig1_tier1(kor_db: Dict[str, Any], ref_db: Dict[str, Any], leg_db: Dict[str, Any], out_path: Path) -> None:
    del ref_db
    kc, lc = kor_db.get("cases", {}), leg_db.get("cases", {})
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.0), sharex=True)
    for ax, (mk, title) in zip(axes.ravel(), TARGET_ORDER):
        v0 = MATERIALS[mk].v0_eV
        k_rec = kc.get(f"kor__tier1__compact__{mk}__polar__gpu_p3") or kc.get(f"kor__tier1__compact__{mk}__polar__cpu_p3")
        ka = _load_kor_arr(k_rec)
        kk_rec = kc.get(f"kor__tier1_kph__compact__{mk}__polar__cpu") or k_rec
        kka = _load_kor_arr(kk_rec)
        e_rec = lc.get(f"edac_exact__tier1__compact__{mk}__polar") or lc.get(f"edac_rec__tier1__compact__{mk}__polar")
        ea = load_ref_array(e_rec)
        m_rec = lc.get(f"msspec_mi__tier2__compact__{mk}__polar")
        ma = load_ref_array(m_rec)
        c_rec = lc.get(f"mscd__tier1__compact__{mk}__polar")
        ca = load_ref_array(c_rec)

        notes = []
        if ka is not None:
            th = np.asarray(ka["theta"], dtype=np.float64).ravel()
            yk = normalize_curve(np.asarray(ka["intensity"], dtype=np.float64).ravel())
            ax.plot(th, yk, color="#0b5394", lw=2.1, label="korringa (Tier-1)")
            if ea is not None:
                te = np.asarray(ea["theta"], dtype=np.float64).ravel()
                ye = normalize_curve(np.asarray(ea["intensity"], dtype=np.float64).ravel() * edac_snell_jacobian(te, np.full_like(te, 150.0), v0))
                ax.plot(te, ye, ls="-.", color="#e6550d", lw=1.45, label="EDAC exact")
                ye_cmp = ye if len(ye) == len(th) else np.interp(th, te, ye)
                notes.append(f"EDAC: $R_P$={pendry_r_factor(th, yk, ye_cmp, 10.0):.2e}")
        if ma is not None:
            tm = np.asarray(ma["theta"], dtype=np.float64).ravel()
            ym = normalize_curve(np.asarray(ma["intensity"], dtype=np.float64).ravel())
            ax.plot(tm, ym, ls=(0, (5, 1.4, 1.2, 1.4)), color="#d62728", lw=1.35, label="MsSpec MI")
            if kka is not None:
                th_k = np.asarray(kka["theta"], dtype=np.float64).ravel()
                yk_ph = normalize_curve(np.asarray(kka["intensity"], dtype=np.float64).ravel())
                ym_cmp = ym if len(ym) == len(th_k) else np.interp(th_k, tm, ym)
                notes.append(f"MsSpec: $R_P$={pendry_r_factor(th_k, yk_ph, ym_cmp, 10.0):.2e}")
        if ca is not None:
            ax.plot(np.asarray(ca["theta"], dtype=np.float64).ravel(), normalize_curve(np.asarray(ca["intensity"], dtype=np.float64).ravel()), ls=":", color="#6a3d9a", lw=1.3, label="MSCD v1.37")
        ax.set_title(title)
        ax.set_xlim(0, 80)
        if notes:
            ax.text(0.97, 0.94, "\n".join(notes), transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.0, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.90))
    for ax in axes[1, :]:
        ax.set_xlabel(r"Polar Emission Angle $\theta_{\mathrm{ext}}$ (deg)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Normalized Intensity $I(\theta)/\langle I\rangle$")
    by_lbl: Dict[str, Any] = {}
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in by_lbl:
                by_lbl[l] = h
    if by_lbl:
        fig.legend(list(by_lbl.values()), list(by_lbl.keys()), loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=len(by_lbl), fontsize=8.0, framealpha=0.92)
    fig.suptitle(r"Tier-1 Shared-Phase Verification: korringa vs EDAC, MsSpec MI, and MSCD ($E_k=150$ eV)", fontsize=11.3, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig2_corehole_v0(kor_db: Dict[str, Any], leg_db: Dict[str, Any], out_path: Path) -> None:
    kc, lc = kor_db.get("cases", {}), leg_db.get("cases", {})
    picks = [
        ("Cu111_3p", r"Cu(111) Cu $3p$ ARPEFS"),
        ("Si001_2p", r"Si(001) Si $2p$ ARPEFS"),
        ("W110_4f", r"W(110) W $4f$ ARPEFS"),
        ("MgO001_O1s", r"MgO(001) O $1s$ ARPEFS"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.8), sharex=True)
    for ax, (mk, title) in zip(axes.ravel(), picks):
        er = lc.get(f"edac_rec__tier1__compact__{mk}__energy")
        ea = load_ref_array(er)
        notes = []
        ek_ref = None
        ye_ref = None
        if ea is not None:
            ek_src = ea.get("energies")
            if ek_src is None:
                ek_src = ea.get("energy")
            ek_ref = np.asarray(ek_src, dtype=np.float64).ravel()
            ye_ref = normalize_curve(np.asarray(ea["intensity"], dtype=np.float64).ravel())
            ax.plot(ek_ref, ye_ref, color="black", lw=1.9, ls=":", label="PHAGEN+EDAC (Tier-1 ref)")
        for tag, lbl, col, ls in [
            ("neutral_const", "Neutral + Const V0", "#6fa8dc", "--"),
            ("z1_hl_dyn", "Z+1 + Dyn HL V0(E)", "#e6550d", "-."),
            ("slater_hl_dyn", "Slater + Dyn HL V0(E)", "#0b5394", "-"),
        ]:
            rec = kc.get(f"kor__chv0__compact__{mk}__energy__{tag}")
            arr = _load_kor_arr(rec)
            if arr is not None:
                e = np.asarray(arr["energies"], dtype=np.float64).ravel()
                y = normalize_curve(np.asarray(arr["intensity"], dtype=np.float64).ravel())
                ax.plot(e, y, color=col, ls=ls, lw=1.55, label=lbl)
                if ek_ref is not None and len(e) == len(ek_ref):
                    notes.append(f"{lbl.split()[0]}: $R_P$={pendry_r_factor(e, y, ye_ref, 4.0):.3f}")
        ax.set_title(title)
        ax.set_xlim(25, 400)
        lo, hi = ax.get_ylim()
        ax.set_ylim(max(0.0, lo), hi * 1.12)
        if notes:
            ax.text(0.97, 0.94, "\n".join(notes), transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.3, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.88))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4, fontsize=8.0)
    for ax in axes[1, :]:
        ax.set_xlabel(r"Kinetic Energy $E_k$ (eV)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Normalized Intensity $I(E_k)/\langle I\rangle$")
    fig.suptitle(r"Tier-2 Core-Hole Screening & Dynamic Hedin-Lundqvist $V_0(E)$ Impact ($25\text{--}400$ eV)", fontsize=11.3, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig3_reciprocity(kor_db: Dict[str, Any], out_path: Path) -> None:
    kc = kor_db.get("cases", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    # Left: Forward vs Reciprocity curve overlap (ne=6, polar m=81)
    f_rec = next((r for c, r in kc.items() if "_ne6__m81__forward__cpu" in c and r.get("status") == "ok"), None)
    r_rec = next((r for c, r in kc.items() if "_ne6__m81__reciprocity__cpu" in c and r.get("status") == "ok"), None)
    fa, ra = _load_kor_arr(f_rec), _load_kor_arr(r_rec)
    if fa is not None and ra is not None:
        th = np.asarray(fa["theta"], dtype=np.float64).ravel()
        yf = normalize_curve(np.asarray(fa["intensity"], dtype=np.float64).ravel())
        yr = normalize_curve(np.asarray(ra["intensity"], dtype=np.float64).ravel())
        ax1.plot(th, yf, color="#0b5394", lw=2.2, label="Forward (6 emitters)")
        ax1.plot(th, yr, color="#e6550d", ls="--", lw=1.6, label="Reciprocity (81 dir)")
        rp = pendry_r_factor(th, yf, yr, 10.0)
        ax1.text(0.97, 0.94, f"6-Layer Slab ($N=429$)\n$R_P = {rp:.2e}$", transform=ax1.transAxes,
                 ha="right", va="top", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc"))
        ax1.legend(loc="lower left")
    ax1.set_title("Multi-Depth Cu(111) Slab Parity (6 Layers)")
    ax1.set_xlabel(r"Polar Angle $\theta_{\mathrm{ext}}$ (deg)")
    ax1.set_ylabel(r"Normalized Intensity $I(\theta)/\langle I\rangle$")

    # Right: Speedup crossover vs N_emitters (m=19 azimuthal)
    nes = sorted({int(r["n_emitters"]) for r in kc.values() if r.get("suite") == "reciprocity_duality" and r.get("n_emitters")})
    for dev, col, lbl in [("cpu", "#0b5394", "CPU 20T"), ("gpu", "#2ca02c", "CUDA GPU")]:
        xs, sp = [], []
        for ne in nes:
            f = next((r for c, r in kc.items() if f"_ne{ne}__m19__forward__{dev}" in c and r.get("status") == "ok"), None)
            rc = next((r for c, r in kc.items() if f"_ne{ne}__m19__reciprocity__{dev}" in c and r.get("status") == "ok"), None)
            if f and rc:
                ft = float((f.get("stages") or {}).get("total_ms", 0.0))
                rt = float((rc.get("stages") or {}).get("total_ms", 0.0))
                if ft > 0 and rt > 0:
                    xs.append(ne)
                    sp.append(ft / rt)
        if xs:
            ax2.plot(xs, sp, "-o", color=col, lw=1.8, label=lbl)
    ax2.axhline(1.0, color="#666666", ls="--", lw=1.0)
    ax2.set_title(r"Reciprocity Crossover ($M_{\mathrm{det}}=19$ vs $N_{\mathrm{emit}} \times 6$)")
    ax2.set_xlabel(r"Number of Distinct Emitter Depths $N_{\mathrm{emit}}$")
    ax2.set_ylabel(r"Speedup ($T_{\mathrm{Forward}} / T_{\mathrm{Reciprocity}}$)")
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend()
    fig.suptitle(r"Helmholtz Reciprocity vs Forward Duality ($P^T (I - T G^0)^{-1} C^0 = (C^0)^T (I - (G^0)^T T)^{-1} P$)", fontsize=11.2, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_adaptive_shell(kor_db: Dict[str, Any], ref_db: Dict[str, Any], out_path: Path) -> None:
    del ref_db
    kc = kor_db.get("cases", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Left: Adaptive l_max DOF compression & speedup
    labels, comp, speed = [], [], []
    for mk, lbl in [("WO3_001_W4f", "WO3"), ("CO_Au111_C1s", "CO/Au")]:
        b = kc.get(f"kor__adapt__{mk}__uniform__cpu")
        bt = float((b.get("stages") or {}).get("total_ms", 0.0)) if b and b.get("status") == "ok" else 0.0
        for tag in ("eps1e3", "eps1e4", "eps1e5"):
            r = kc.get(f"kor__adapt__{mk}__{tag}__cpu")
            if r and r.get("status") == "ok":
                rt = float((r.get("stages") or {}).get("total_ms", 0.0))
                cr = float((r.get("certificate") or {}).get("dof_compression_ratio", 1.0))
                labels.append(f"{lbl}\n{tag}")
                comp.append(cr)
                speed.append(bt / rt if bt > 0 and rt > 0 else 1.0)
    if labels:
        x = np.arange(len(labels))
        ax1.bar(x - 0.18, comp, width=0.35, color="#0b5394", label=r"DOF Compression ($N_{\mathrm{unif}}/N_{\mathrm{adap}}$)")
        ax1.bar(x + 0.18, speed, width=0.35, color="#e6550d", label="Solve Speedup vs Uniform")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8)
        ax1.legend()
    ax1.set_title(r"Adaptive Per-Site $l_{\max}$ Compression ($l_{\max}=12$ Baseline)")
    ax1.set_ylabel("Ratio / Speedup Factor")

    # Right: Shell-GEMM vs Pair-RTR CPU (Cu111_3p scaling)
    for key_pat, lbl, col, fmt in [
        ("kor__cpu__Cu111_3p_N{N}__pair_rtr__cpu20", "korringa Pair-RTR CPU 20T", "#2ca02c", "-s"),
        ("kor__cpu__Cu111_3p_N{N}__shell_gemm__cpu20", "korringa Shell-GEMM CPU 20T", "#0b5394", "-o"),
    ]:
        pts = []
        for cid, r in kc.items():
            if r.get("suite") == "shell_gemm_cpu" and r.get("mat_key") == "Cu111_3p" and r.get("status") == "ok":
                if key_pat.replace("{N}", str(r["n_atoms"])) == cid:
                    pts.append((int(r["n_atoms"]), float(r["stages"]["total_ms"]) / 1000.0))
        pts.sort()
        if pts:
            ax2.loglog([p[0] for p in pts], [p[1] for p in pts], fmt, color=col, lw=1.7, label=lbl)
    ax2.set_title("x86-64 AVX2/SIMD CPU: Shell-GEMM vs Pair-RTR")
    ax2.set_xlabel(r"Cluster Atoms $N_{\mathrm{at}}$")
    ax2.set_ylabel("C++ Total Time (s)")
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend()
    fig.suptitle(r"Algebraic & x86-64 SIMD Accelerations: Adaptive-$l_{\max}$ & Crystal Shell-GEMM", fontsize=11.3, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig5_dft_cohen(kor_db: Dict[str, Any], out_path: Path) -> None:
    kc = kor_db.get("cases", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for bm, lbl, col, ls in [
        ("sharp_snell", "Sharp Snell Cutoff", "#cc0000", "--"),
        ("jennings_image", "Jennings Image Barrier", "#2ca02c", "-."),
        ("smooth_dft", r"Smooth DFT $\bar{V}(z)$ Barrier", "#0b5394", "-"),
    ]:
        r = kc.get(f"kor__barrier__Cu111_full__ke40__{bm}")
        a = _load_kor_arr(r)
        if a is not None:
            th = np.asarray(a["theta"], dtype=np.float64).ravel()
            mask = th >= 55.0
            ax1.plot(th[mask], normalize_curve(np.asarray(a["intensity"], dtype=np.float64).ravel())[mask], ls=ls, color=col, lw=1.8, label=lbl)
    ax1.set_title(r"Grazing Surface Barrier Transmission ($E_k=40$ eV)")
    ax1.set_xlabel(r"Polar Angle $\theta_{\mathrm{ext}}$ (deg)")
    ax1.set_ylabel(r"Normalized Intensity $I/\langle I\rangle$")
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend()

    for cm, lbl, col, ls in [
        ("single_atom0", "Single Localized Atom 0", "#666666", ":"),
        ("incoherent_dimer", "Incoherent Sum (0 + 1)", "#2ca02c", "--"),
        ("sigma_g", r"Coherent Bonding $\sigma_g$ (+)", "#0b5394", "-"),
        ("sigma_u", r"Coherent Antibonding $\sigma_u^*$ (-)", "#e6550d", "-."),
    ]:
        r = kc.get(f"kor__cohen_fano__N2__{cm}__forward")
        a = _load_kor_arr(r)
        if a is not None:
            ax2.plot(np.asarray(a["theta"], dtype=np.float64).ravel(), normalize_curve(np.asarray(a["intensity"], dtype=np.float64).ravel()), ls=ls, color=col, lw=1.7, label=lbl)
    ax2.set_title(r"Cohen-Fano $N_2$ $1s$ Two-Center Orbital Interference")
    ax2.set_xlabel(r"Polar Angle $\theta_{\mathrm{ext}}$ (deg)")
    ax2.set_ylabel(r"Normalized Intensity $I/\langle I\rangle$")
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend()
    fig.suptitle("DFT Smooth Surface Barrier & Coherent Multi-Center LCAO Orbital Tomography", fontsize=11.3, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def _rp_pair(ka: Optional[Dict[str, np.ndarray]], ob: Optional[Dict[str, np.ndarray]], apply_snell: bool = False, v0: float = 0.0) -> Optional[float]:
    if ka is None or ob is None:
        return None
    th = np.asarray(ka["theta"], dtype=np.float64).ravel()
    yk = normalize_curve(np.asarray(ka["intensity"], dtype=np.float64).ravel())
    to = np.asarray(ob["theta"], dtype=np.float64).ravel()
    yi = np.asarray(ob["intensity"], dtype=np.float64).ravel()
    if apply_snell:
        yi = yi * edac_snell_jacobian(to, np.full_like(to, 150.0), v0)
    yo = normalize_curve(yi)
    yo_cmp = yo if len(yo) == len(th) else np.interp(th, to, yo)
    return max(float(pendry_r_factor(th, yk, yo_cmp, 10.0)), 1e-12)


def plot_fig6_fmm_scaling(kor_db: Dict[str, Any], ref_db: Dict[str, Any], leg_db: Dict[str, Any], out_path: Path) -> None:
    del ref_db
    kc, lc = kor_db.get("cases", {}), leg_db.get("cases", {})
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 7.8))
    for row_i, (mk, mat_lbl) in enumerate([("Cu111_3p", r"Cu(111) Cu $3p$"), ("Si001_2p", r"Si(001) Si $2p$")]):
        ax_t, ax_m, ax_a = axes[row_i]
        v0 = MATERIALS[mk].v0_eV
        series = [
            ("korringa GPU FMM", kc, lambda c, r: c.startswith("kor__fmm__") and r.get("mat_key") == mk and c.endswith("__fmm_octree__gpu"), "#0b5394", "-o"),
            ("korringa GPU Pair-RTR", kc, lambda c, r: c.startswith("kor__fmm__") and r.get("mat_key") == mk and c.endswith("__pair_rtr__gpu"), "#17becf", "-P"),
            ("korringa GPU Dense-LU", kc, lambda c, r: c.startswith("kor__fmm__") and r.get("mat_key") == mk and c.endswith("__dense_lu_gpu"), "#8c564b", ":D"),
            ("korringa CPU 20T FMM", kc, lambda c, r: c.startswith("kor__fmm__") and r.get("mat_key") == mk and c.endswith("__fmm_octree__cpu"), "#2ca02c", "-s"),
            ("korringa CPU 20T ShellGEMM", kc, lambda c, r: c.startswith("kor__fmm__") and r.get("mat_key") == mk and c.endswith("__shell_gemm__cpu20"), "#3d85c6", "--d"),
            ("EDAC Recursion", lc, lambda c, r: c.startswith("scaling__edac_rec__") and r.get("mat_key") == mk, "#cc0000", "-x"),
            ("MsSpec MI", lc, lambda c, r: c.startswith("scaling__msspec_mi__") and r.get("mat_key") == mk, "#6a3d9a", ":v"),
        ]
        for lbl, src, fn, col, fmt in series:
            pts = []
            for c, r in src.items():
                if r.get("status") == "ok" and fn(c, r):
                    ts = float(r["stages"]["total_ms"]) / 1000.0 if r.get("stages", {}).get("total_ms") else float(r.get("wall_s", np.nan))
                    pts.append((int(r["n_atoms"]), ts, float(r.get("peak_vram_mib", 0.0)), float(r.get("peak_rss_mib", 0.0))))
            pts.sort()
            if pts:
                ax_t.loglog([p[0] for p in pts], [p[1] for p in pts], fmt, color=col, lw=1.6, ms=4.5, label=lbl)
                if "GPU" in lbl:
                    ax_m.semilogx([p[0] for p in pts], [p[2] for p in pts], fmt, color=col, lw=1.6, ms=4.3, label=f"{lbl} VRAM")
                elif "FMM" in lbl:
                    ax_m.semilogx([p[0] for p in pts], [p[3] for p in pts], fmt, color=col, lw=1.4, ms=4.3, label=f"{lbl} RSS")
        for c, r in kc.items():
            if c.startswith("kor__fmm__") and r.get("mat_key") == mk and c.endswith("__dense_lu_gpu") and r.get("status") == "OOM":
                nat_oom = int(r.get("n_atoms") or r.get("target_n_atoms") or 0)
                if nat_oom > 0:
                    ax_m.plot(nat_oom, 4096.0, "X", color="#8c564b", ms=9)
                    ax_m.annotate("LU OOM", xy=(nat_oom, 4096.0), xytext=(6, -12), textcoords="offset points", fontsize=7.0, color="#8c564b")
        ax_m.axhline(4096.0, color="#cc0000", ls="--", lw=1.3, label="4 GiB RTX A500 Limit")

        # Column 3: FMM Accuracy across 13 -> 10,553 atoms + Largest-N Polar Inset
        gpu_fmm: Dict[int, Dict[str, np.ndarray]] = {}
        cpu_fmm: Dict[int, Dict[str, np.ndarray]] = {}
        fmm_bounds: Dict[int, float] = {}
        pair_rtr: Dict[int, Dict[str, np.ndarray]] = {}
        shell_g: Dict[int, Dict[str, np.ndarray]] = {}
        dense_lu: Dict[int, Dict[str, np.ndarray]] = {}
        for c, r in kc.items():
            if r.get("status") != "ok" or not c.startswith("kor__fmm__") or r.get("mat_key") != mk:
                continue
            nat = int(r["n_atoms"])
            arr = _load_kor_arr(r)
            if arr is None:
                continue
            if c.endswith("__fmm_octree__gpu"):
                gpu_fmm[nat] = arr
                b_raw = (r.get("certificate") or {}).get(
                    "fmm_multipole_bound",
                    (r.get("stages") or {}).get("fmm_multipole_bound", r.get("fmm_multipole_bound")),
                )
                if b_raw is not None and float(b_raw) > 0:
                    fmm_bounds[nat] = max(float(b_raw), 1e-12)
            elif c.endswith("__fmm_octree__cpu"):
                cpu_fmm[nat] = arr
            elif c.endswith("__pair_rtr__gpu"):
                pair_rtr[nat] = arr
            elif c.endswith("__shell_gemm__cpu20"):
                shell_g[nat] = arr
            elif c.endswith("__dense_lu_gpu"):
                dense_lu[nat] = arr
        edac_map = {int(r["n_atoms"]): load_ref_array(r) for c, r in lc.items() if r.get("status") == "ok" and c.startswith("scaling__edac_rec__") and r.get("mat_key") == mk}
        mss_map = {int(r["n_atoms"]): load_ref_array(r) for c, r in lc.items() if r.get("status") == "ok" and c.startswith("scaling__msspec_mi__") and r.get("mat_key") == mk}
        mscd_map = {int(r["n_atoms"]): load_ref_array(r) for c, r in lc.items() if r.get("status") == "ok" and c.startswith("scaling__mscd__") and r.get("mat_key") == mk}

        fmm_primary = gpu_fmm if gpu_fmm else cpu_fmm
        acc_specs = [
            ("vs Exact Pair-RTR", pair_rtr, False, "#17becf", "-P"),
            ("vs Shell-GEMM CPU", shell_g, False, "#3d85c6", "--d"),
            ("vs Dense-LU GPU", dense_lu, False, "#8c564b", ":D"),
            ("GPU vs CPU FMM", cpu_fmm, False, "#2ca02c", "-s"),
            ("vs EDAC Rec", edac_map, True, "#cc0000", "-x"),
            ("vs MsSpec MI", mss_map, False, "#6a3d9a", ":v"),
            ("vs MSCD v1.37", mscd_map, False, "#7f7f7f", ":*"),
        ]
        for albl, ref_map, snell, col, fmt in acc_specs:
            if albl == "GPU vs CPU FMM" and not gpu_fmm:
                continue
            apts = []
            for nat in sorted(fmm_primary):
                if nat in ref_map:
                    rp = _rp_pair(fmm_primary[nat], ref_map[nat], apply_snell=snell, v0=v0)
                    if rp is not None:
                        apts.append((nat, rp))
            if apts:
                ax_a.loglog([p[0] for p in apts], [p[1] for p in apts], fmt, color=col, lw=1.45, ms=4.2, label=albl)
        if fmm_bounds:
            bpts = sorted(fmm_bounds.items())
            ax_a.loglog([p[0] for p in bpts], [p[1] for p in bpts], "-.", color="#0b5394", lw=1.35, label="Certified FMM Bound")
        ax_a.set_ylim(3e-13, 2.0)

        # Inset: Largest-N polar I(theta) curve overlap (GPU FMM vs CPU FMM vs Exact Pair-RTR)
        shared_max = sorted(set(gpu_fmm) & (set(pair_rtr) | set(cpu_fmm)))
        if shared_max:
            nmax = shared_max[-1]
            iax = ax_a.inset_axes([0.50, 0.14, 0.47, 0.47])
            ga = gpu_fmm[nmax]
            th_g = np.asarray(ga["theta"], dtype=np.float64).ravel()
            yg = normalize_curve(np.asarray(ga["intensity"], dtype=np.float64).ravel())
            iax.plot(th_g, yg, color="#0b5394", lw=1.6, label="GPU FMM")
            if nmax in cpu_fmm:
                ca = cpu_fmm[nmax]
                iax.plot(np.asarray(ca["theta"], dtype=np.float64).ravel(), normalize_curve(np.asarray(ca["intensity"], dtype=np.float64).ravel()), ls="--", color="#2ca02c", lw=1.1, label="CPU FMM")
            if nmax in pair_rtr:
                pa = pair_rtr[nmax]
                iax.plot(np.asarray(pa["theta"], dtype=np.float64).ravel(), normalize_curve(np.asarray(pa["intensity"], dtype=np.float64).ravel()), ls=":", color="#17becf", lw=1.3, label="Pair-RTR")
            iax.set_title(f"$N={nmax:,}$ Polar $I(\\theta)$", fontsize=6.6, pad=2)
            iax.tick_params(labelsize=5.8)
            iax.set_xlim(0, 80)
            iax.grid(True, alpha=0.25)
            iax.legend(loc="upper right", fontsize=5.2, framealpha=0.85, borderpad=0.25, handlelength=1.4)

        ax_t.set_title(f"{mat_lbl}: Compute Time ($13 \\to 10{{,}}553$ Atoms)")
        ax_t.set_ylabel("Wall / C++ Time (s)")
        ax_m.set_title(f"{mat_lbl}: Memory Footprint (VRAM & Host RSS)")
        ax_m.set_ylabel("Memory (MiB)")
        ax_a.set_title(f"{mat_lbl}: FMM Accuracy ($R_P$ vs Exact & Legacy)")
        ax_a.set_ylabel(r"Pendry $R_P$ (log scale)")
        if row_i == 0:
            ax_m.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=6.5)
            ax_a.legend(loc="center left", bbox_to_anchor=(0.01, 0.58), fontsize=6.0, ncol=2, columnspacing=0.8, handletextpad=0.4, framealpha=0.92)
    for ax in axes[1, :]:
        ax.set_xlabel(r"Cluster Atoms $N_{\mathrm{at}}$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=4, fontsize=7.5)
    fig.suptitle(r"$O(N)$ Damped-Helmholtz FMM Scaling & Accuracy Across 3 Orders of Magnitude ($13 \to 10{,}553$ Atoms)", fontsize=11.4, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.855])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig7_t0_isolation(t0_db: Dict[str, Any], out_path: Path) -> None:
    tc = t0_db.get("cases", {})
    if not tc:
        return
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.0), sharex=True)
    for ax, (mk, title) in zip(axes.ravel(), TARGET_ORDER):
        v0 = MATERIALS[mk].v0_eV
        akm = _load_kor_arr(tc.get(f"t0_kor_mscd_imported__{mk}"))
        amc = _load_kor_arr(tc.get(f"t0_mscd_ra6__{mk}"))
        aed = _load_kor_arr(tc.get(f"t0_edac_exact__{mk}"))
        akp = _load_kor_arr(tc.get(f"t0_kor_phagen_per_atom__{mk}"))
        ams = _load_kor_arr(tc.get(f"t0_msspec_mi__{mk}"))

        notes = []
        if akm is not None:
            th = np.asarray(akm["theta"], dtype=np.float64).ravel()
            ykm = normalize_curve(np.asarray(akm["intensity"], dtype=np.float64).ravel())
            ax.plot(th, ykm, color="#0b5394", lw=2.1, label="korringa (MSCD/EDAC T=0)")
            if amc is not None:
                tc_a = np.asarray(amc["theta"], dtype=np.float64).ravel()
                ymc = normalize_curve(np.asarray(amc["intensity"], dtype=np.float64).ravel())
                ax.plot(tc_a, ymc, ls=":", color="#6a3d9a", lw=1.55, label="MSCD v1.37 (RA6, T=0)")
                ymc_c = ymc if len(ymc) == len(th) else np.interp(th, tc_a, ymc)
                notes.append(f"MSCD: $R_P$={pendry_r_factor(th, ykm, ymc_c, 10.0):.2e}")
            if aed is not None:
                te = np.asarray(aed["theta"], dtype=np.float64).ravel()
                yed = normalize_curve(np.asarray(aed["intensity"], dtype=np.float64).ravel() * edac_snell_jacobian(te, np.full_like(te, 150.0), v0))
                ax.plot(te, yed, ls="-.", color="#e6550d", lw=1.45, label="EDAC exact (T=0)")
                yed_c = yed if len(yed) == len(th) else np.interp(th, te, yed)
                notes.append(f"EDAC: $R_P$={pendry_r_factor(th, ykm, yed_c, 10.0):.2e}")
        if akp is not None:
            tkp = np.asarray(akp["theta"], dtype=np.float64).ravel()
            ykp = normalize_curve(np.asarray(akp["intensity"], dtype=np.float64).ravel())
            ax.plot(tkp, ykp, ls="--", color="#2ca02c", lw=1.6, label="korringa (PHAGEN tl+rad, T=0)")
            if ams is not None:
                tms = np.asarray(ams["theta"], dtype=np.float64).ravel()
                yms = normalize_curve(np.asarray(ams["intensity"], dtype=np.float64).ravel())
                ax.plot(tms, yms, ls=(0, (5, 1.4, 1.2, 1.4)), color="#d62728", lw=1.35, label="MsSpec MI (T=0)")
                yms_c = yms if len(yms) == len(tkp) else np.interp(tkp, tms, yms)
                notes.append(f"MsSpec: $R_P$={pendry_r_factor(tkp, ykp, yms_c, 10.0):.2e}")
        elif ams is not None:
            tms = np.asarray(ams["theta"], dtype=np.float64).ravel()
            yms = normalize_curve(np.asarray(ams["intensity"], dtype=np.float64).ravel())
            ax.plot(tms, yms, ls=(0, (5, 1.4, 1.2, 1.4)), color="#d62728", lw=1.35, label="MsSpec MI (T=0)")
        ax.set_title(title)
        ax.set_xlim(0, 80)
        if notes:
            ax.text(0.97, 0.94, "\n".join(notes), transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.0, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.90))
    for ax in axes[1, :]:
        ax.set_xlabel(r"Polar Emission Angle $\theta_{\mathrm{ext}}$ (deg)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Normalized Intensity $I(\theta)/\langle I\rangle$")
    by_lbl: Dict[str, Any] = {}
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in by_lbl:
                by_lbl[l] = h
    if by_lbl:
        fig.legend(list(by_lbl.values()), list(by_lbl.keys()), loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=min(len(by_lbl), 5), fontsize=7.8, framealpha=0.92)
    fig.suptitle(r"Zero-Thermal ($T = 0$ K) Convention Isolation ($E_k = 150$ eV)", fontsize=11.3, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate korringa benchmark figures.")
    ap.add_argument("--kor-json", default=str(DATA_DIR / "korringa_results.json"))
    ap.add_argument("--out-dir", default=str(FIG_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kor_db = json.loads(Path(args.kor_json).read_text()) if Path(args.kor_json).exists() else {"cases": {}}
    ref_db = load_ref_baseline()
    leg_db = load_legacy_results()
    t0_path = DATA_DIR / "t0_isolation_results.json"
    t0_db = json.loads(t0_path.read_text()) if t0_path.exists() else {"cases": {}}

    plot_fig1_tier1(kor_db, ref_db, leg_db, out_dir / "fig1_tier1_parity_vs_refs.png")
    plot_fig2_corehole_v0(kor_db, leg_db, out_dir / "fig2_corehole_v0_arpefs.png")
    plot_fig3_reciprocity(kor_db, out_dir / "fig3_reciprocity_vs_forward.png")
    plot_fig4_adaptive_shell(kor_db, ref_db, out_dir / "fig4_adaptive_lmax_shellgemm.png")
    plot_fig5_dft_cohen(kor_db, out_dir / "fig5_dft_barrier_cohen_fano.png")
    plot_fig6_fmm_scaling(kor_db, ref_db, leg_db, out_dir / "fig6_fmm_scaling_10k.png")
    plot_fig7_t0_isolation(t0_db, out_dir / "fig7_t0_convention_isolation.png")
    print(f"[plot] Generated 7 figures under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
