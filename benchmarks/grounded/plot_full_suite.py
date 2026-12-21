#!/usr/bin/env python3
"""Plot 3 high-DPI dashboards and write BENCHMARK_SCORECARD.md from full_suite/caseXX.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_OUT_DIR = Path(__file__).resolve().parent / "full_suite"


def _chi(arr: List[float]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    m = float(np.mean(a))
    return (a - m) / m if abs(m) > 1e-30 else np.zeros_like(a)


def _load_cases() -> Dict[int, Dict[str, Any]]:
    cases: Dict[int, Dict[str, Any]] = {}
    for cid in range(1, 11):
        p = _OUT_DIR / f"case{cid:02d}.json"
        if p.exists():
            cases[cid] = json.loads(p.read_text(encoding="utf-8"))
    return cases


def _plot_case_panel(ax: Any, c: Dict[str, Any], title_prefix: str) -> None:
    if c.get("status") != "ok":
        ax.text(0.5, 0.5, f"ERROR:\n{str(c.get('error', 'missing'))[:140]}", ha="center", va="center", fontsize=8, color="red", transform=ax.transAxes)
        ax.set_title(f"{title_prefix} — FAILED")
        return
    x = np.asarray(c["x"], dtype=np.float64)
    cv = c["curves"]
    m = c.get("metrics", {})
    if "edac" in cv:
        ax.plot(x, _chi(cv["edac"]), color="#2ca02c", lw=2.5, alpha=0.85, label="EDAC (internal)")
    if "k_edac" in cv:
        l1k = next((k for k in m if k.startswith("L1_edac") and isinstance(m[k], dict)), None)
        lbl = f"korringa[EDAC] (R_P={m[l1k]['pendry_rp']:.1e})" if l1k else "korringa[EDAC]"
        ax.plot(x, _chi(cv["k_edac"]), color="#1f77b4", ls="--", lw=1.6, marker="o", ms=3.0, label=lbl)
    if "k_taris" in cv:
        l2k = next((k for k in m if k.startswith("L2_taris_vs_edac") and isinstance(m[k], dict)), None)
        lbl = f"korringa+Taris (r={m[l2k]['pearson_r']:.2f})" if l2k else "korringa+Taris"
        ax.plot(x, _chi(cv["k_taris"]), color="#9467bd", ls="-", lw=1.5, alpha=0.9, label=lbl)
    if "k_feff_t" in cv:
        fk = next((k for k in m if "feff" in k and isinstance(m[k], dict)), None)
        lbl = f"korringa[FEFF t_l] (r={m[fk]['pearson_r']:.2f})" if fk else "korringa[FEFF t_l]"
        ax.plot(x, _chi(cv["k_feff_t"]), color="#d62728", ls=":", lw=1.7, label=lbl)
    if "msspec" in cv:
        ax.plot(x, _chi(cv["msspec"]), color="#ff7f0e", ls="-.", lw=1.4, alpha=0.85, label="MsSpec+Phagen")
    ax.set_xlabel(c.get("x_label", "x"))
    ax.set_ylabel("χ")
    ax.set_title(f"{title_prefix}: {c['title']} (N={c['n_atoms']})", fontsize=9.8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.8, frameon=True, loc="best")


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.8, "figure.dpi": 150, "lines.linewidth": 1.6})
    cases = _load_cases()

    # Dashboard 1: Cases 01..05 + Case 01 Azimuthal
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), constrained_layout=True)
    _plot_case_panel(axes[0, 0], cases.get(1, {}), "C01 Polar")
    c1 = cases.get(1, {})
    if c1.get("status") == "ok" and "curves_az" in c1:
        ax = axes[0, 1]
        xa = np.asarray(c1["x_az"])
        cva = c1["curves_az"]
        m1 = c1["metrics"]
        ax.plot(xa, _chi(cva["edac"]), color="#2ca02c", lw=2.5, alpha=0.85, label="EDAC")
        ax.plot(xa, _chi(cva["k_edac"]), color="#1f77b4", ls="--", marker="o", ms=2.5, label=f"korringa[EDAC] ({m1['L1_edac_az']['pendry_rp']:.1e})")
        ax.plot(xa, _chi(cva["k_taris"]), color="#9467bd", lw=1.4, label=f"korringa+Taris (r={m1['L2_taris_vs_edac_az']['pearson_r']:.2f})")
        ax.plot(xa, _chi(cva["k_feff_t"]), color="#d62728", ls=":", lw=1.6, label="korringa[FEFF t_l]")
        ax.plot(xa, _chi(cva["msspec"]), color="#ff7f0e", ls="-.", lw=1.4, label="MsSpec+Phagen")
        ax.set_xlabel("Azimuth φ (°) at θ=45°"); ax.set_ylabel("χ(φ)")
        ax.set_title("C01 Azim: Cu(111) 1s (θ_p=45°, φ_p=0°)", fontsize=9.8)
        ax.grid(True, alpha=0.3); ax.legend(fontsize=6.8, frameon=True, loc="best")
    _plot_case_panel(axes[0, 2], cases.get(2, {}), "C02")
    _plot_case_panel(axes[1, 0], cases.get(3, {}), "C03")
    _plot_case_panel(axes[1, 1], cases.get(4, {}), "C04")
    _plot_case_panel(axes[1, 2], cases.get(5, {}), "C05")
    fig.suptitle("Grounded Debug Benchmark Suite — Part 1 (3D Metals, Heavy CDAD, Oxide, 2D h-BN)", fontsize=12, fontweight="bold")
    p1 = _OUT_DIR / "suite_dashboard_part1.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # Dashboard 2: Cases 06..09 + CDAD (Case 03) + DW 300K (Case 07)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), constrained_layout=True)
    _plot_case_panel(axes[0, 0], cases.get(6, {}), "C06")
    _plot_case_panel(axes[0, 1], cases.get(7, {}), "C07 (0 K)")
    c7 = cases.get(7, {})
    if c7.get("status") == "ok" and "edac_300K" in c7.get("curves", {}):
        ax = axes[0, 2]
        x7 = np.asarray(c7["x"])
        ax.plot(x7, _chi(c7["curves"]["edac_300K"]), color="#2ca02c", lw=2.5, label="EDAC (300 K DW)")
        ax.plot(x7, _chi(c7["curves"]["k_edac_300K"]), color="#1f77b4", ls="--", marker="o", ms=3.2,
                label=f"korringa Brouder (R_P={c7['metrics']['L1_edac_300K_dw']['pendry_rp']:.1e})")
        ax.set_xlabel("Kinetic energy E_k (eV)"); ax.set_ylabel("χ(E)")
        ax.set_title("C07 300 K DW: CO/Ni(100) C 1s", fontsize=9.8)
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7.2, frameon=True)
    else:
        axes[0, 2].set_title("C07 300 K DW — N/A")
    _plot_case_panel(axes[1, 0], cases.get(8, {}), "C08")
    _plot_case_panel(axes[1, 1], cases.get(9, {}), "C09 (0 K)")
    c9 = cases.get(9, {})
    if c9.get("status") == "ok" and "edac_300K" in c9.get("curves", {}):
        ax = axes[1, 2]
        x9 = np.asarray(c9["x"])
        ax.plot(x9, _chi(c9["curves"]["edac_300K"]), color="#2ca02c", lw=2.5, label="EDAC (300 K DW)")
        ax.plot(x9, _chi(c9["curves"]["k_edac_300K"]), color="#1f77b4", ls="--", marker="o", ms=3.2,
                label=f"korringa Brouder (R_P={c9['metrics']['L1_edac_300K_dw']['pendry_rp']:.1e})")
        ax.set_xlabel("Polar θ (°)"); ax.set_ylabel("χ(θ)")
        ax.set_title("C09 300 K DW: Sb/Ag(111) Sb 3d", fontsize=9.8)
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7.2, frameon=True)
    else:
        axes[1, 2].set_title("C09 300 K DW — N/A")
    fig.suptitle("Grounded Debug Benchmark Suite — Part 2 (2D MoS₂, CO/Ni(100) DW, h-BN/Ni(111), Sb/Ag(111) DW)", fontsize=12, fontweight="bold")
    p2 = _OUT_DIR / "suite_dashboard_part2.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # Dashboard 3: Case 10 High-KE 500 eV + Scaling
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)
    _plot_case_panel(axes[0], cases.get(10, {}), "C10 (500 eV)")
    c10 = cases.get(10, {})
    ax = axes[1]
    if c10.get("status") == "ok" and c10.get("scaling"):
        sc = c10["scaling"]
        ns = [r["n_atoms"] for r in sc]
        ax.loglog(ns, [r["cpu_dense_lu_ms"] for r in sc], "o-", label="CPU DenseLU")
        pc_x = [r["n_atoms"] for r in sc if "cpu_pcocr_ms" in r]
        pc_y = [r["cpu_pcocr_ms"] for r in sc if "cpu_pcocr_ms" in r]
        if pc_x:
            ax.loglog(pc_x, pc_y, "s--", label="CPU Block_PCOCR_StarTree")
        ax.loglog(ns, [r["cpu_fgmres_ms"] for r in sc], "^-.", label="CPU FGMRES-P3")
        g_x = [r["n_atoms"] for r in sc if "gpu_fgmres_ms" in r]
        g_y = [r["gpu_fgmres_ms"] for r in sc if "gpu_fgmres_ms" in r]
        if g_x:
            ax.loglog(g_x, g_y, "d:", lw=2.0, label="GPU FGMRES-P3")
        if c10.get("peer_wall_ms"):
            ax.scatter([c10["n_atoms"]], [c10["peer_wall_ms"]["edac_exact"]], marker="*", s=160, color="#2ca02c", zorder=5, label="EDAC exact")
            ax.scatter([c10["n_atoms"]], [c10["peer_wall_ms"]["msspec_mi"]], marker="P", s=100, color="#ff7f0e", zorder=5, label="MsSpec MI")
        ax.set_xlabel("Cluster size N (atoms)")
        ax.set_ylabel("Wall time (ms)")
        ax.set_title("C10 Scaling: Cu(001) 2p, 500 eV, l_max=6")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8.0, frameon=True)
    else:
        ax.text(0.5, 0.5, "Case 10 scaling unavailable", ha="center", va="center", transform=ax.transAxes)
    fig.suptitle("Grounded Debug Benchmark Suite — Part 3 (High-KE 500 eV & Solver Scaling)", fontsize=12, fontweight="bold")
    p3 = _OUT_DIR / "suite_case10_scaling.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    # Markdown scorecard
    md_lines = [
        "# Grounded 10-Case Debug & Benchmark Scorecard",
        "",
        "> Strictly internal debugging & grounding against fresh `EDAC`, `MsSpec/Phagen`, and `FEFF6L` (NOT for manuscript).",
        "",
        "| Case | System | N | Status | L1 vs `EDAC` $R_P$ | L1 vs `MsSpec` $R_P$ | L2 `Taris` vs `EDAC` ($R_P$, $r$) | Swap `FEFF t_l` vs `Taris` ($R_P$, $r$) |",
        "|---|---|---:|---|---:|---:|---|---|",
    ]
    for cid in range(1, 11):
        c = cases.get(cid, {})
        if c.get("status") != "ok":
            md_lines.append(f"| {cid:02d} | {c.get('title', 'N/A')} | - | **FAIL** (`{str(c.get('error', 'missing'))[:60]}`) | - | - | - | - |")
            continue
        m = c["metrics"]
        l1e = next((m[k]["pendry_rp"] for k in m if k.startswith("L1_edac") and isinstance(m[k], dict)), None)
        l1m = next((m[k]["pendry_rp"] for k in m if k.startswith("L1_msspec") and isinstance(m[k], dict)), None)
        l2e = next((m[k] for k in m if k.startswith("L2_taris_vs_edac") and isinstance(m[k], dict)), None)
        sf = next((m[k] for k in m if "feff" in k and isinstance(m[k], dict)), None)
        l1e_s = f"`{l1e:.2e}`" if l1e is not None else "N/A"
        l1m_s = f"`{l1m:.2e}`" if l1m is not None else "N/A"
        l2e_s = f"`{l2e['pendry_rp']:.3f}`, `{l2e['pearson_r']:.3f}`" if l2e else "N/A"
        sf_s = f"`{sf['pendry_rp']:.3f}`, `{sf['pearson_r']:.3f}`" if sf else "N/A"
        md_lines.append(f"| {cid:02d} | {c['title']} | {c['n_atoms']} | OK | {l1e_s} | {l1m_s} | {l2e_s} | {sf_s} |")
    (_OUT_DIR / "BENCHMARK_SCORECARD.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {p1}, {p2}, {p3}, and BENCHMARK_SCORECARD.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
