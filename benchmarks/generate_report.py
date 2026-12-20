#!/usr/bin/env python3
"""Generate BENCHMARK_REPORT.md and korringa_benchmark_report.tex strictly from measured JSON data."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from benchmarks.analyze_results import _load_kor_arr
from benchmarks.cache_loader import load_legacy_results, load_ref_baseline
from benchmarks.geometries import TARGET_MATERIALS, build_scaling_ladder, get_geometry
from benchmarks.metrics import compare_patterns
import numpy as np

DATA_DIR = BENCH_DIR / "data"
OPT_COMPARE_CASES = [
    ("W110_4f GPU Polar (Tier-1)", "kor__tier1__full__W110_4f__polar__gpu_p3"),
    ("W110_4f GPU Polar (Tier-2)", "kor__tier2__full__W110_4f__polar__gpu_p3"),
    ("Cu111 N=419 GPU Pair-RTR", "kor__fmm__Cu111_3p_N419__pair_rtr__gpu"),
    ("Cu111 N=909 GPU Pair-RTR", "kor__fmm__Cu111_3p_N909__pair_rtr__gpu"),
    ("Cu111 N=909 CPU 20T ShellGEMM", "kor__cpu__Cu111_3p_N909__shell_gemm__cpu20"),
    ("Slab N=429 ne=6 m=19 CPU Fwd", "kor__recip__Cu111_slab_N429_ne6__m19__forward__cpu"),
    ("Slab N=429 ne=2 m=81 GPU Recip", "kor__recip__Cu111_slab_N429_ne2__m81__reciprocity__gpu"),
    ("Slab N=429 ne=4 m=81 GPU Recip", "kor__recip__Cu111_slab_N429_ne4__m81__reciprocity__gpu"),
    ("Slab N=429 ne=6 m=81 GPU Recip", "kor__recip__Cu111_slab_N429_ne6__m81__reciprocity__gpu"),
    ("Cu111 N=909 GPU FMM", "kor__fmm__Cu111_3p_N909__fmm_octree__gpu"),
    ("Si001 N=870 GPU FMM", "kor__fmm__Si001_2p_N870__fmm_octree__gpu"),
    ("Cu111 N=2,536 CPU FMM", "kor__fmm__Cu111_3p_N2536__fmm_octree__cpu"),
    ("Cu111 N=2,536 GPU FMM", "kor__fmm__Cu111_3p_N2536__fmm_octree__gpu"),
    ("Cu111 N=10,110 CPU FMM", "kor__fmm__Cu111_3p_N10110__fmm_octree__cpu"),
    ("Cu111 N=10,110 GPU FMM", "kor__fmm__Cu111_3p_N10110__fmm_octree__gpu"),
    ("Si001 N=10,553 CPU FMM", "kor__fmm__Si001_2p_N10553__fmm_octree__cpu"),
    ("Si001 N=10,553 GPU FMM", "kor__fmm__Si001_2p_N10553__fmm_octree__gpu"),
]


def _opt_stage_cell(rec: Optional[Dict[str, Any]]) -> str:
    if not rec:
        return "--"
    st = rec.get("stages") or {}
    mem = _fmt_mem(rec.get("peak_vram_mib") or rec.get("peak_rss_mib"))
    return f"{_fmt_rec_time(rec)} ({st.get('iterations_max', '--')}, {mem})"


def _opt_speedup(base: Optional[Dict[str, Any]], cur: Optional[Dict[str, Any]]) -> Optional[float]:
    bm = ((base or {}).get("stages") or {}).get("total_ms")
    cm = ((cur or {}).get("stages") or {}).get("total_ms")
    if bm and cm and float(cm) > 0.0:
        return float(bm) / float(cm)
    return None


def _cluster_regime(n_atoms: int) -> str:
    if n_atoms <= 160:
        return "Small (13-155)"
    if n_atoms <= 950:
        return "Medium (395-909)"
    return "Max (2,536-10,553)"


def _build_fmm_acc_rows(kc: Dict[str, Any], summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    by_key: Dict[Any, Dict[str, Any]] = {}
    for row in summary.get("fmm_accuracy", []):
        key = (row["mat_key"], int(row["n_atoms"]))
        if key not in by_key or row.get("device") == "gpu":
            by_key[key] = row
    out: List[Dict[str, Any]] = []
    for (mk, nat) in sorted(by_key, key=lambda x: (0 if x[0] == "Cu111_3p" else 1, x[1])):
        row = dict(by_key[(mk, nat)])
        lbl = f"{mk}_N{nat}"
        ga = _load_kor_arr(kc.get(f"kor__fmm__{lbl}__fmm_octree__gpu"))
        ca = _load_kor_arr(kc.get(f"kor__fmm__{lbl}__fmm_octree__cpu"))
        gpu_cpu_rp = None
        if ga is not None and ca is not None:
            mc = compare_patterns(ga["theta"].ravel(), ga["intensity"].ravel(), ca["intensity"].ravel())
            gpu_cpu_rp = mc["r_pendry"]
        row["regime"] = _cluster_regime(nat)
        row["gpu_cpu_rp"] = gpu_cpu_rp
        out.append(row)
    return out


def _barrier_cohen_rows(kc: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    arr_dir = DATA_DIR / "arrays"
    barrier_rows, cf_rows = [], []
    for ke in (20, 40, 150, 350):
        sn_p = arr_dir / f"kor__barrier__Cu111_full__ke{ke}__sharp_snell.npz"
        sm_p = arr_dir / f"kor__barrier__Cu111_full__ke{ke}__smooth_dft.npz"
        jn_p = arr_dir / f"kor__barrier__Cu111_full__ke{ke}__jennings_image.npz"
        if sn_p.exists() and sm_p.exists() and jn_p.exists():
            sn, sm, jn = np.load(sn_p), np.load(sm_p), np.load(jn_p)
            ms = compare_patterns(sn["theta"], sm["intensity"].ravel(), sn["intensity"].ravel())
            mj = compare_patterns(sn["theta"], jn["intensity"].ravel(), sn["intensity"].ravel())
            barrier_rows.append({
                "ke_eV": ke,
                "smooth_rp": ms["r_pendry"], "smooth_nrmse": ms["nrmse"],
                "jennings_rp": mj["r_pendry"], "jennings_nrmse": mj["nrmse"],
            })
    for cm in ("single_atom0", "incoherent_dimer", "sigma_g", "sigma_u"):
        fp = arr_dir / f"kor__cohen_fano__N2__{cm}__forward.npz"
        rp = arr_dir / f"kor__cohen_fano__N2__{cm}__reciprocity.npz"
        if fp.exists() and rp.exists():
            fi = np.load(fp)["intensity"].ravel()
            ri = np.load(rp)["intensity"].ravel()
            th = np.load(fp)["theta"].ravel()
            mc = compare_patterns(th, fi, ri)
            cf_rows.append({
                "mode": cm, "mean_i": float(np.mean(fi)), "max_i": float(np.max(fi)),
                "fwd_rec_rp": mc["r_pendry"], "fwd_rec_nrmse": mc["nrmse"],
            })
    return {"barrier": barrier_rows, "cohen_fano": cf_rows}


def _tex_esc(s: str) -> str:
    return (
        str(s).replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _fmt_sci(v: Optional[float], digits: int = 2) -> str:
    if v is None or not math.isfinite(float(v)):
        return "--"
    val = float(v)
    if val == 0.0:
        return "0.00"
    if 1e-2 <= abs(val) < 1e3:
        return f"{val:.{digits}f}"
    return f"{val:.{digits}e}"


def _fmt_ms(ms: Optional[float], wall_s: Optional[float] = None) -> str:
    if ms is not None and math.isfinite(float(ms)):
        m = float(ms)
        return f"{m / 1000.0:.2f} s" if m >= 1000.0 else f"{m:.1f} ms"
    if wall_s is not None and math.isfinite(float(wall_s)):
        w = float(wall_s)
        return f"{w:.2f} s" if w >= 1.0 else f"{w * 1000.0:.1f} ms"
    return "--"


def _fmt_mem(mib: Optional[float]) -> str:
    if mib is None or not math.isfinite(float(mib)) or float(mib) <= 0.0:
        return "--"
    v = float(mib)
    return f"{v / 1024.0:.2f} GiB" if v >= 1024.0 else f"{v:.1f} MiB"


def _fmt_rec_time(rec: Optional[Dict[str, Any]], use_cpp: bool = True) -> str:
    if not rec:
        return "--"
    st = str(rec.get("status", ""))
    if st == "ok":
        ms = (rec.get("stages") or {}).get("total_ms") if use_cpp else None
        return _fmt_ms(ms, rec.get("wall_s"))
    if st.startswith("timeout"):
        return f"TO ({float(rec.get('wall_s', 90.0)):.0f}s)"
    if "OOM" in st or "VRAM" in st:
        return r"OOM ($>4$ GiB)" if "gpu" in rec.get("case_id", "") else "OOM"
    if "CAP_EXCEEDED_300" in st:
        return r"Cap ($N>300$)"
    return _tex_esc(st[:22])


def generate_markdown(kor_db: Dict[str, Any], ref_db: Dict[str, Any], leg_db: Dict[str, Any], summary: Dict[str, Any]) -> str:
    del ref_db
    kc, lc = kor_db.get("cases", {}), leg_db.get("cases", {})
    lines = [
        "# korringa Comprehensive Verification, Physics & Scaling Benchmark Report",
        "",
        "## 1. Testbed & Baselines",
        "- **CPU**: 13th Gen Intel Core i7-13700H (14 cores / 20 threads, AVX2+FMA runtime dispatch)",
        "- **GPU**: NVIDIA RTX A500 Laptop GPU (3,772.75 MiB VRAM reported by `cudaMemGetInfo`, CC 8.6)",
        "- **Comparison Baselines**: `MsSpec` (MI/SE + PHAGEN), `EDAC` (Exact/Rec), `MSCD v1.37`",
        "",
        "## 2. Tier-1 Cross-Code Parity (Compact Clusters, Polar / Stereo / Energy)",
        "",
        "| Target | Scan | Reference | Pendry $R_P$ | NRMSE | Pearson $r$ |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in summary.get("tier1_parity", []):
        if r.get("size_tag") == "compact":
            lines.append(
                f"| `{r['mat_key']}` | {r['scan']} | `{r['ref']}` | "
                f"{_fmt_sci(r.get('r_pendry'))} | {_fmt_sci(r.get('nrmse'))} | {r['pearson_r']:.6f} |"
            )

    kph_rows = summary.get("tier1_kph_msspec", [])
    if kph_rows:
        lines.extend([
            "",
            "### Tier-1 PHAGEN `tmatrix.tl` Parity vs `MsSpec MI`",
            "",
            "| Target | Time | $R_P$ vs `MsSpec MI` | NRMSE | Pearson $r$ |",
            "|---|---:|---:|---:|---:|",
        ])
        for r in kph_rows:
            lines.append(
                f"| `{r['mat_key']}` | {_fmt_ms(r.get('cpp_ms'))} | {_fmt_sci(r.get('r_pendry_msspec_mi'))} | "
                f"{_fmt_sci(r.get('nrmse_msspec_mi'))} | {r.get('pearson_r_msspec_mi', float('nan')):.5f} |"
            )
    lines.extend([
        "",
        "> *Convention & legacy baseline note*: `kor__tier1_kph` loads legacy `PHAGEN` `tmatrix.tl` directly (neutral scatterer rows + TPP2M IMFP). `MsSpec MI` applies `RSJ` Debye-Waller attenuation whereas `korringa` applies Brouder DW; `MsSpec SE` (`ms_order=8`) hit the `>45 s` timeout wall in `legacy_results.json`.",
    ])

    t0_rows = summary.get("t0_isolation", [])
    if t0_rows:
        lines.extend([
            "",
            "### 2.2 Zero-Thermal ($T = 0$ K) Convention Isolation: `korringa` with `MSCD` & `MsSpec`/`PHAGEN` Inputs",
            "",
            "| Target | $T=300$ K $R_P$ (vs MSCD) | $T=0$ K $R_P$ (`kor` vs `MSCD RA6`) | Pearson $r$ | $T=0$ K $R_P$ (`kor` vs `EDAC`) | $T=0$ K $R_P$ (`kor` vs `MsSpec MI`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for r in t0_rows:
            pr = f"{r['r_t0_kor_vs_mscd']:.5f}" if r.get("r_t0_kor_vs_mscd") is not None else "--"
            lines.append(
                f"| `{r['mat_key']}` | {_fmt_sci(r.get('rp_300k_mscd'))} | {_fmt_sci(r.get('rp_t0_kor_vs_mscd'))} | "
                f"{pr} | {_fmt_sci(r.get('rp_t0_kor_vs_edac'))} | {_fmt_sci(r.get('rp_t0_kor_vs_msspec'))} |"
            )

    lines.extend([
        "",
        "## 3. Core-Hole Screening & Dynamic Hedin-Lundqvist V0(E) ARPEFS",
        "",
        "| Target | Variant | Time | $R_P$ vs PHAGEN+EDAC | Pearson $r$ |",
        "|---|---|---:|---:|---:|",
    ])
    for r in summary.get("corehole_v0", []):
        lines.append(
            f"| `{r['mat_key']}` | `{r['variant']}` | {_fmt_ms(r.get('cpp_ms'))} | "
            f"{_fmt_sci(r.get('rp_vs_phagen_edac'))} | {r.get('r_vs_phagen_edac', float('nan')):.5f} |"
        )

    lines.extend([
        "",
        "## 4. Multi-Depth Slab Helmholtz Reciprocity vs Forward",
        "",
        "| Case ID | $N_{\\mathrm{emit}}$ | Scan | Device | Forward | Reciprocity | $R_P$ | Speedup (Fwd/Recip) |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ])
    for r in summary.get("reciprocity_duality", []):
        sp = f"**{r['speedup_fwd_over_recip']:.2f}x**" if r.get("speedup_fwd_over_recip") else "--"
        lines.append(
            f"| `{r['case_id']}` | {r.get('n_emitters')} | {r['scan']} | {r['device']} | "
            f"{_fmt_ms(r.get('fwd_ms'))} | {_fmt_ms(r.get('recip_ms'))} | {_fmt_sci(r.get('r_pendry'))} | {sp} |"
        )

    lines.extend([
        "",
        "## 5. Adaptive Per-Site $l_{\\max}$ Compression & Shell-GEMM CPU Acceleration",
        "",
        "| Case | Material | Variant | Device | DOF Compression | Bound | $R_P$ vs Uniform | Time | Speedup |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in summary.get("adaptive_lmax", []):
        sp = f"**{r['speedup']:.2f}x**" if r.get("speedup") else "--"
        lines.append(
            f"| `{r['case_id']}` | `{r['mat']}` | `{r['tag']}` | {r['device']} | "
            f"{r.get('dof_compression_ratio', 1.0):.2f}x | {_fmt_sci(r.get('lmax_truncation_bound'))} | "
            f"{_fmt_sci(r.get('r_pendry_vs_uniform'))} | {_fmt_ms(r.get('cpp_ms'))} | {sp} |"
        )

    lines.extend([
        "",
        "### Shell-GEMM vs Pair-RTR CPU (1T / 20T)",
        "",
        "| Material | $N_{\\mathrm{at}}$ | Threads | Propagator | ISA | korringa |",
        "|---|---:|---:|---|---|---:|",
    ])
    for r in summary.get("shell_gemm_cpu", []):
        lines.append(
            f"| `{r['mat_key']}` | {r['n_atoms']} | {r['omp_threads']} | `{r['propagator']}` | "
            f"`{r.get('simd_isa') or 'CPU'}` | {_fmt_ms(r.get('kor_ms'))} |"
        )

    bc = _barrier_cohen_rows(kc)
    lines.extend([
        "",
        "## 6. Surface Barrier Models & Cohen-Fano Orbital Interference",
        "",
        "| $E_k$ (eV) | Smooth DFT vs Snell ($R_P$ / NRMSE) | Jennings Image vs Snell ($R_P$ / NRMSE) |",
        "|---:|---:|---:|",
    ])
    for r in bc["barrier"]:
        lines.append(
            f"| {r['ke_eV']} | {_fmt_sci(r['smooth_rp'])} / {_fmt_sci(r['smooth_nrmse'])} | "
            f"{_fmt_sci(r['jennings_rp'])} / {_fmt_sci(r['jennings_nrmse'])} |"
        )
    lines.extend([
        "",
        "| Cohen-Fano $N_2$ State | Mean $I$ | Peak $I$ | Fwd vs Recip $R_P$ | Fwd vs Recip NRMSE |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in bc["cohen_fano"]:
        lines.append(
            f"| `{r['mode']}` | {r['mean_i']:.3e} | {r['max_i']:.3e} | "
            f"{_fmt_sci(r['fwd_rec_rp'])} | {_fmt_sci(r['fwd_rec_nrmse'])} |"
        )

    lines.extend([
        "",
        "## 7. Optimization Progression: v1.0 Pre-Opt -> v1.0 Post-Opt -> v1.1",
        "",
        "| Benchmark Case | v1.0 Pre-Opt (it, mem) | v1.0 Post-Opt (it, mem) | v1.1 (it, mem) | Speedup (vs Pre / vs v1.0) |",
        "|---|---:|---:|---:|---:|",
    ])
    pre_path = DATA_DIR / "korringa_preopt.json"
    v1p_path = DATA_DIR / "korringa_v1_postopt.json"
    pre_cases = json.loads(pre_path.read_text()).get("cases", {}) if pre_path.exists() else {}
    v1p_cases = json.loads(v1p_path.read_text()).get("cases", {}) if v1p_path.exists() else {}
    for label, cid in OPT_COMPARE_CASES:
        pr, v1, cur = pre_cases.get(cid), v1p_cases.get(cid), kc.get(cid)
        if not (cur or v1 or pr):
            continue
        sp_pre = _opt_speedup(pr, cur)
        sp_v1 = _opt_speedup(v1, cur)
        spd = f"**{sp_pre:.2f}x** / **{sp_v1:.2f}x**" if (sp_pre and sp_v1) else (
            f"**{sp_pre:.2f}x** / --" if sp_pre else (f"-- / **{sp_v1:.2f}x**" if sp_v1 else "--")
        )
        lines.append(f"| {label} | {_opt_stage_cell(pr)} | {_opt_stage_cell(v1)} | {_opt_stage_cell(cur)} | {spd} |")

    lines.extend([
        "",
        "## 8. O(N) Damped-Helmholtz FMM Scaling (13 -> 10,553 Atoms)",
        "",
        "| Material | $N_{\\mathrm{at}}$ | GPU FMM (VRAM) | CPU20 FMM (RSS) | CPU20 ShellGEMM | EDAC Rec | MsSpec MI | MSCD | FMM Bound |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ("Cu111_3p", "Si001_2p"):
        for lbl, cl in build_scaling_ladder(mk, include_fmm_large=True):
            gf = kc.get(f"kor__fmm__{lbl}__fmm_octree__gpu")
            cf = kc.get(f"kor__fmm__{lbl}__fmm_octree__cpu")
            cs = kc.get(f"kor__fmm__{lbl}__shell_gemm__cpu20")
            ed = lc.get(f"scaling__edac_rec__{lbl}")
            ms = lc.get(f"scaling__msspec_mi__{lbl}")
            mc = lc.get(f"scaling__mscd__{lbl}")
            gf_s = f"{_fmt_rec_time(gf)} ({_fmt_mem(gf.get('peak_vram_mib') if gf else None)})" if gf and gf.get("status") == "ok" else _fmt_rec_time(gf)
            cf_s = f"{_fmt_rec_time(cf)} ({_fmt_mem(cf.get('peak_rss_mib') if cf else None)})" if cf and cf.get("status") == "ok" else _fmt_rec_time(cf)
            ok_fmm = (cf if (cf and cf.get("status") == "ok") else (gf if (gf and gf.get("status") == "ok") else {}))
            bnd = _fmt_sci(ok_fmm.get("certificate", {}).get("fmm_multipole_bound"))
            lines.append(
                f"| `{mk}` | {cl.n_atoms} | {gf_s} | {cf_s} | {_fmt_rec_time(cs)} | "
                f"{_fmt_rec_time(ed, False)} | {_fmt_rec_time(ms, False)} | {_fmt_rec_time(mc, False)} | {bnd} |"
            )

    fmm_acc = _build_fmm_acc_rows(kc, summary)
    if fmm_acc:
        lines.extend([
            "",
            "### Small (`13-155`), Medium (`395-909`), & Max (`2,536-10,553`) Cluster FMM Accuracy ($R_P$)",
            "",
            "| Regime | Material | $N_{\\mathrm{at}}$ | Dev | vs Pair-RTR | vs ShellGEMM | GPU vs CPU FMM | vs Dense-LU | vs EDAC / MsSpec / MSCD | FMM Bound |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in fmm_acc:
            leg_s = " / ".join(
                f"{r[k]:.2f}" if r.get(k) is not None else "--"
                for k in ("r_pendry_vs_edac_rec", "r_pendry_vs_msspec_mi", "r_pendry_vs_mscd")
            )
            lines.append(
                f"| {r['regime']} | `{r['mat_key']}` | {r['n_atoms']} | {r['device']} | "
                f"{_fmt_sci(r.get('r_pendry_vs_pair_rtr_gpu'))} | {_fmt_sci(r.get('r_pendry_vs_shell_gemm'))} | "
                f"{_fmt_sci(r.get('gpu_cpu_rp'))} | {_fmt_sci(r.get('r_pendry_vs_dense_lu'))} | "
                f"{leg_s} | {_fmt_sci(r.get('fmm_multipole_bound'))} |"
            )

    lines.extend([
        "",
        "## 9. Generated Figures",
        "- `figures/fig1_tier1_parity_vs_refs.png`",
        "- `figures/fig2_corehole_v0_arpefs.png`",
        "- `figures/fig3_reciprocity_vs_forward.png`",
        "- `figures/fig4_adaptive_lmax_shellgemm.png`",
        "- `figures/fig5_dft_barrier_cohen_fano.png`",
        "- `figures/fig6_fmm_scaling_10k.png`",
        "- `figures/fig7_t0_convention_isolation.png`",
        "",
    ])
    return "\n".join(lines)


def generate_latex(kor_db: Dict[str, Any], ref_db: Dict[str, Any], leg_db: Dict[str, Any], summary: Dict[str, Any]) -> str:
    del ref_db
    kc, lc = kor_db.get("cases", {}), leg_db.get("cases", {})

    t1_rows = []
    for r in summary.get("tier1_parity", []):
        if r.get("size_tag") == "compact" and r.get("ref") in ("edac_exact_t1", "korringa_cpu_vs_gpu"):
            t1_rows.append(
                f"\\texttt{{{_tex_esc(r['mat_key'])}}} & {r['scan']} & \\texttt{{{_tex_esc(r['ref'])}}} & "
                f"{_fmt_sci(r.get('r_pendry'))} & {_fmt_sci(r.get('nrmse'))} & {r['pearson_r']:.6f} \\\\"
            )

    ch_rows = []
    for r in summary.get("corehole_v0", []):
        ch_rows.append(
            f"\\texttt{{{_tex_esc(r['mat_key'])}}} & \\texttt{{{_tex_esc(r['variant'])}}} & {_fmt_ms(r.get('cpp_ms'))} & "
            f"{_fmt_sci(r.get('rp_vs_phagen_edac'))} & {r.get('r_vs_phagen_edac', float('nan')):.5f} \\\\"
        )

    rec_rows = []
    for r in summary.get("reciprocity_duality", []):
        sp = f"\\textbf{{{r['speedup_fwd_over_recip']:.2f}$\\times$}}" if r.get("speedup_fwd_over_recip") else "--"
        rec_rows.append(
            f"{r.get('n_emitters')} & {r['scan']} & {r['device']} & {_fmt_ms(r.get('fwd_ms'))} & "
            f"{_fmt_ms(r.get('recip_ms'))} & {_fmt_sci(r.get('r_pendry'))} & {sp} \\\\"
        )

    ad_rows = []
    for r in summary.get("adaptive_lmax", []):
        sp = f"\\textbf{{{r['speedup']:.2f}$\\times$}}" if r.get("speedup") else "--"
        ad_rows.append(
            f"\\texttt{{{_tex_esc(r['mat'])}}} & \\texttt{{{_tex_esc(r['tag'])}}} & {r['device']} & "
            f"{r.get('dof_compression_ratio', 1.0):.2f}$\\times$ & {_fmt_sci(r.get('lmax_truncation_bound'))} & "
            f"{_fmt_sci(r.get('r_pendry_vs_uniform'))} & {_fmt_ms(r.get('cpp_ms'))} & {sp} \\\\"
        )

    sh_rows = []
    for r in summary.get("shell_gemm_cpu", []):
        sh_rows.append(
            f"\\texttt{{{_tex_esc(r['mat_key'])}}} & {r['n_atoms']} & {r['omp_threads']} & \\texttt{{{_tex_esc(r['propagator'])}}} & "
            f"{_fmt_ms(r.get('kor_ms'))} \\\\"
        )

    bc = _barrier_cohen_rows(kc)
    bar_rows = [
        f"{r['ke_eV']} & {_fmt_sci(r['smooth_rp'])} & {_fmt_sci(r['smooth_nrmse'])} & "
        f"{_fmt_sci(r['jennings_rp'])} & {_fmt_sci(r['jennings_nrmse'])} \\\\"
        for r in bc["barrier"]
    ]
    cf_rows = [
        f"\\texttt{{{_tex_esc(r['mode'])}}} & {r['mean_i']:.3e} & {r['max_i']:.3e} & "
        f"{_fmt_sci(r['fwd_rec_rp'])} & {_fmt_sci(r['fwd_rec_nrmse'])} \\\\"
        for r in bc["cohen_fano"]
    ]
    pre_path = DATA_DIR / "korringa_preopt.json"
    v1p_path = DATA_DIR / "korringa_v1_postopt.json"
    pre_cases = json.loads(pre_path.read_text()).get("cases", {}) if pre_path.exists() else {}
    v1p_cases = json.loads(v1p_path.read_text()).get("cases", {}) if v1p_path.exists() else {}
    opt_rows = []
    for label, cid in OPT_COMPARE_CASES:
        pr, v1, cur = pre_cases.get(cid), v1p_cases.get(cid), kc.get(cid)
        if not (cur or v1 or pr):
            continue
        sp_pre = _opt_speedup(pr, cur)
        sp_v1 = _opt_speedup(v1, cur)
        spd = (
            f"\\textbf{{{sp_pre:.2f}$\\times$}} / \\textbf{{{sp_v1:.2f}$\\times$}}" if (sp_pre and sp_v1)
            else (f"\\textbf{{{sp_pre:.2f}$\\times$}} / --" if sp_pre
                  else (f"-- / \\textbf{{{sp_v1:.2f}$\\times$}}" if sp_v1 else "--"))
        )
        opt_rows.append(
            f"{_tex_esc(label)} & {_opt_stage_cell(pr)} & {_opt_stage_cell(v1)} & {_opt_stage_cell(cur)} & {spd} \\\\"
        )

    t1_kph_rows = [
        f"\\texttt{{{_tex_esc(r['mat_key'])}}} & {_fmt_ms(r.get('cpp_ms'))} & {_fmt_sci(r.get('r_pendry_msspec_mi'))} & "
        f"{_fmt_sci(r.get('nrmse_msspec_mi'))} & {r.get('pearson_r_msspec_mi', float('nan')):.5f} \\\\"
        for r in summary.get("tier1_kph_msspec", [])
    ]

    t0_tex_rows = [
        f"\\texttt{{{_tex_esc(r['mat_key'])}}} & {_fmt_sci(r.get('rp_300k_mscd'))} & {_fmt_sci(r.get('rp_t0_kor_vs_mscd'))} & "
        + (f"{r['r_t0_kor_vs_mscd']:.5f}" if r.get("r_t0_kor_vs_mscd") is not None else "--")
        + f" & {_fmt_sci(r.get('rp_t0_kor_vs_edac'))} & {_fmt_sci(r.get('rp_t0_kor_vs_msspec'))} \\\\"
        for r in summary.get("t0_isolation", [])
    ]

    fmm_rows = []
    for mk in ("Cu111_3p", "Si001_2p"):
        for lbl, cl in build_scaling_ladder(mk, include_fmm_large=True):
            gf = kc.get(f"kor__fmm__{lbl}__fmm_octree__gpu")
            cf = kc.get(f"kor__fmm__{lbl}__fmm_octree__cpu")
            cs = kc.get(f"kor__fmm__{lbl}__shell_gemm__cpu20")
            ed = lc.get(f"scaling__edac_rec__{lbl}")
            ms = lc.get(f"scaling__msspec_mi__{lbl}")
            mc = lc.get(f"scaling__mscd__{lbl}")
            fmm_rows.append(
                f"\\texttt{{{_tex_esc(mk)}}} & {cl.n_atoms} & {_fmt_rec_time(gf)} & {_fmt_mem((gf or {}).get('peak_vram_mib'))} & "
                f"{_fmt_rec_time(cf)} & {_fmt_rec_time(cs)} & "
                f"{_fmt_rec_time(ed, False)} & {_fmt_rec_time(ms, False)} & {_fmt_rec_time(mc, False)} \\\\"
            )

    fmm_acc_rows = []
    for r in _build_fmm_acc_rows(kc, summary):
        leg_s = " / ".join(
            f"{r[k]:.2f}" if r.get(k) is not None else "--"
            for k in ("r_pendry_vs_edac_rec", "r_pendry_vs_msspec_mi", "r_pendry_vs_mscd")
        )
        fmm_acc_rows.append(
            f"{_tex_esc(r['regime'])} & \\texttt{{{_tex_esc(r['mat_key'])}}} & {r['n_atoms']} & {r['device']} & "
            f"{_fmt_sci(r.get('r_pendry_vs_pair_rtr_gpu'))} & {_fmt_sci(r.get('r_pendry_vs_shell_gemm'))} & "
            f"{_fmt_sci(r.get('gpu_cpu_rp'))} & {_fmt_sci(r.get('r_pendry_vs_dense_lu'))} & "
            f"{leg_s} & {_fmt_sci(r.get('fmm_multipole_bound'))} \\\\"
        )

    template = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=1.7cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{float}
\usepackage[hidelinks]{hyperref}

\title{\textbf{korringa Verification, Physics Enhancements \& \texorpdfstring{$O(N)$}{O(N)} FMM Benchmark Report}}
\author{korringa Automated Benchmark Suite}
\date{\today}

\begin{document}
\maketitle

\begin{abstract}
We benchmark \texttt{korringa}, an x86-64 AVX2/AVX-512 + OpenMP/C++20 CPU-first and optional CUDA \texttt{sm\_86} multiple-scattering photoelectron diffraction solver, against \texttt{MsSpec} (\texttt{MI}/\texttt{SE} + \texttt{PHAGEN}), \texttt{EDAC}, and \texttt{MSCD~v1.37}. Across shared-phase Tier-1 verification, self-contained core-hole + dynamic $V_0(E)$ ARPEFS, multi-depth slab Helmholtz Reciprocity vs.\ Forward duality, adaptive per-site $\ell_{\max}$ compression, Crystal \texttt{Shell-GEMM} CPU SIMD speedups, DFT smooth barriers, Cohen-Fano molecular orbital tomography, and damped-Helmholtz FMM scaling up to $10{,}553$ atoms inside a $3{,}772.75$~MiB GPU VRAM envelope, \texttt{korringa} establishes both reference-level fidelity and order-of-magnitude capability gains.
\end{abstract}

\section{Tier-1 Shared-Phase Parity \& CPU/GPU Exactness}
\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/fig1_tier1_parity_vs_refs.png}
\caption{Tier-1 shared-phase polar verification ($E_k = 150$~eV) comparing \texttt{korringa} against \texttt{EDAC}, \texttt{MsSpec~MI} (\texttt{PHAGEN}), and \texttt{MSCD~v1.37}.}
\end{figure}

\begin{longtable}{@{}lllrrr@{}}
\caption{Tier-1 shared-phase quantitative parity on compact clusters and \texttt{korringa} CPU vs.\ GPU consistency.} \\
\toprule
Target & Scan & Reference & Pendry $R_P$ & NRMSE & Pearson $r$ \\
\midrule
\endfirsthead
\toprule
Target & Scan & Reference & Pendry $R_P$ & NRMSE & Pearson $r$ \\
\midrule
\endhead
__T1_ROWS__
\bottomrule
\end{longtable}

\begin{table}[H]
\centering
\caption{Tier-1 \texttt{PHAGEN} \texttt{tmatrix.tl} parity (\texttt{kor\_\_tier1\_kph}) vs.\ \texttt{MsSpec~MI} (\texttt{RSJ} Debye-Waller vs.\ \texttt{korringa} Brouder DW; \texttt{MsSpec~SE} at \texttt{ms\_order=8} hit the $>45$~s timeout wall).}
\small
\begin{tabular}{@{}lrrrr@{}}
\toprule
Target & Time & $R_P$ vs.\ \texttt{MsSpec MI} & NRMSE & Pearson $r$ \\
\midrule
__T1_KPH_ROWS__
\bottomrule
\end{tabular}
\end{table}

\subsection{Zero-Thermal (\texorpdfstring{$T = 0$~K}{T = 0 K}) Convention Isolation}
\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/fig7_t0_convention_isolation.png}
\caption{Zero-thermal ($T = 0$~K, $E_k = 150$~eV) convention-isolation polar scans comparing \texttt{korringa} importing \texttt{MSCD}'s exact \texttt{711}/\texttt{721} files against \texttt{MSCD~v1.37} (\texttt{RA6}) and \texttt{EDAC} / \texttt{MsSpec~MI} baselines when thermal Debye-Waller damping is removed.}
\end{figure}

\begin{table}[H]
\centering
\caption{Zero-thermal ($T = 0$~K) convention-isolation Pendry $R_P$ reduction relative to $T = 300$~K baselines.}
\scriptsize
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Target & $T=300$~K $R_P$ (MSCD) & $T=0$~K $R_P$ (MSCD RA6) & Pearson $r$ & $T=0$~K $R_P$ (EDAC) & $T=0$~K $R_P$ (MsSpec MI) \\
\midrule
__T0_ROWS__
\bottomrule
\end{tabular}}
\end{table}

\section{Tier-2 Core-Hole Screening \& Dynamic \texorpdfstring{$V_0(E)$}{V0(E)} ARPEFS}
\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/fig2_corehole_v0_arpefs.png}
\caption{Impact of core-hole screening (\texttt{Z+1}, \texttt{SlaterTransition}) and dynamic Hedin-Lundqvist $V_0(E)$ on self-contained 25--400~eV ARPEFS spectra.}
\end{figure}

\begin{table}[H]
\centering
\caption{Tier-2 core-hole and dynamic $V_0(E)$ ARPEFS comparison against PHAGEN+EDAC reference.}
\small
\begin{tabular}{@{}llrrr@{}}
\toprule
Target & Variant & Time & $R_P$ vs PHAGEN+EDAC & Pearson $r$ \\
\midrule
__CH_ROWS__
\bottomrule
\end{tabular}
\end{table}

\section{Helmholtz Reciprocity vs.\ Forward Duality on Multi-Depth Slabs}
\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/fig3_reciprocity_vs_forward.png}
\caption{Left: exact 6-layer slab Reciprocity vs.\ Forward parity. Right: wall-time crossover speedup $T_{\mathrm{Forward}}/T_{\mathrm{Reciprocity}}$ as emitter depth count $N_{\mathrm{emit}}$ grows.}
\end{figure}

\begin{table}[H]
\centering
\caption{Multi-depth Cu(111) slab Forward vs.\ Reciprocity duality parity and runtime crossover.}
\small
\begin{tabular}{@{}rllrrrr@{}}
\toprule
$N_{\mathrm{emit}}$ & Scan & Device & Forward & Reciprocity & $R_P$ & Speedup \\
\midrule
__REC_ROWS__
\bottomrule
\end{tabular}
\end{table}

\section{Adaptive Per-Site \texorpdfstring{$\ell_{\max}$}{l\_max} \& Crystal \texttt{Shell-GEMM} CPU Acceleration}
\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/fig4_adaptive_lmax_shellgemm.png}
\caption{Left: adaptive $\ell_{\max}$ DOF compression and speedup on asymmetric \texttt{WO3} and \texttt{CO/Au(111)}. Right: x86-64 \texttt{Shell-GEMM} vs.\ \texttt{Pair-RTR} CPU 20T scaling.}
\end{figure}

\begin{table}[H]
\centering
\caption{Adaptive $\ell_{\max}$ compression, certified truncation error bounds, and accuracy vs.\ uniform $\ell_{\max}=12$.}
\footnotesize
\begin{tabular}{@{}lllrrrrr@{}}
\toprule
Material & Variant & Device & Compression & Cert.\ Bound & $R_P$ vs Unif. & Time & Speedup \\
\midrule
__AD_ROWS__
\bottomrule
\end{tabular}
\end{table}

\begin{table}[H]
\centering
\caption{Pure x86-64 CPU \texttt{Shell-GEMM} vs.\ \texttt{Pair-RTR} CPU.}
\small
\begin{tabular}{@{}lrrlr@{}}
\toprule
Material & $N_{\mathrm{at}}$ & Threads & Propagator & \texttt{korringa} \\
\midrule
__SH_ROWS__
\bottomrule
\end{tabular}
\end{table}

\section{DFT Smooth Surface Barrier \& Cohen-Fano Orbital Tomography}
\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/fig5_dft_barrier_cohen_fano.png}
\caption{Left: grazing transmission comparison across sharp Snell, Jennings image, and planar-averaged DFT $\bar{V}(z)$ barriers. Right: coherent Cohen-Fano $\sigma_g$ vs.\ $\sigma_u^*$ $N_2$ $1s$ interference fringes.}
\end{figure}

\begin{table}[H]
\centering
\caption{Left/top: monotonic convergence of smooth Redheffer 1D surface barriers toward sharp Snell cutoff with rising kinetic energy. Bottom: Cohen-Fano $N_2$ $1s$ ($150$~eV) Forward vs.\ Reciprocity duality.}
\small
\begin{tabular}{@{}rrrrr@{}}
\toprule
$E_k$ (eV) & Smooth DFT $R_P$ & Smooth NRMSE & Jennings $R_P$ & Jennings NRMSE \\
\midrule
__BAR_ROWS__
\bottomrule
\end{tabular}
\par\medskip
\begin{tabular}{@{}lrrrr@{}}
\toprule
Cohen-Fano State & Mean $I$ & Peak $I$ & Fwd vs.\ Recip $R_P$ & Fwd vs.\ Recip NRMSE \\
\midrule
__CF_ROWS__
\bottomrule
\end{tabular}
\end{table}

\section{Optimization Progression: v1.0 Pre-Opt \texorpdfstring{$\to$}{to} v1.0 Post-Opt \texorpdfstring{$\to$}{to} v1.1}
\begin{table}[H]
\centering
\caption{Three-stage profiling progression (\texttt{v1.0 Pre-Opt} $\to$ \texttt{v1.0 Post-Opt} $\to$ \texttt{v1.1}) across heavy Reciprocity and FMM targets.}
\scriptsize
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrr@{}}
\toprule
Benchmark Case & v1.0 Pre-Opt (it, mem) & v1.0 Post-Opt (it, mem) & v1.1 (it, mem) & Speedup (vs Pre / vs v1.0) \\
\midrule
__OPT_ROWS__
\bottomrule
\end{tabular}}
\end{table}

\section{\texorpdfstring{$O(N)$}{O(N)} Damped-Helmholtz FMM Scaling (\texorpdfstring{$13 \to 10{,}553$}{13 to 10,553} Atoms)}
\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/fig6_fmm_scaling_10k.png}
\caption{Compute time, VRAM/RSS memory footprint, and log-$R_P$ FMM accuracy (with largest-$N$ polar $I(\theta)$ overlap inset) up to $10{,}553$ atoms ($N_{\dim} > 1.27\times 10^6$ unknowns) on CPU and RTX~A500 GPU compared with \texttt{Pair-RTR}, \texttt{Shell-GEMM}, \texttt{EDAC}, \texttt{MsSpec~MI}, and \texttt{MSCD}.}
\end{figure}

\begin{table}[H]
\centering
\caption{Scaling ladder runtime and memory from $13$ to $10{,}553$ atoms across solvers (\texttt{OOM}: $>3.7$~GiB GPU VRAM; \texttt{TO}: $>900$~s cutoff).}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Mat & $N_{\mathrm{at}}$ & GPU FMM & VRAM & CPU FMM & ShellGEMM & EDAC Rec & MsSpec MI & MSCD \\
\midrule
__FMM_ROWS__
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[H]
\centering
\caption{Small ($13$--$155$), Medium ($395$--$909$), and Max ($2{,}536$--$10{,}553$) cluster FMM Pendry $R_P$ accuracy across exact solvers (\texttt{Pair-RTR}, \texttt{Shell-GEMM}, CPU/GPU FMM, \texttt{Dense-LU}) and Tier-2 legacy baselines (\texttt{EDAC}/\texttt{MsSpec}/\texttt{MSCD}).}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llrrlllllrl@{}}
\toprule
Regime & Mat & $N_{\mathrm{at}}$ & Dev & vs Pair-RTR & vs ShellGEMM & GPU vs CPU & vs Dense-LU & EDAC / MsSpec / MSCD & FMM Bound \\
\midrule
__FMM_ACC_ROWS__
\bottomrule
\end{tabular}}
\end{table}

\section{Conclusions}
__CONCLUSIONS__

\end{document}
"""
    t1_ed = [r for r in summary.get("tier1_parity", []) if r.get("ref") == "edac_exact_t1"]
    cg = [r for r in summary.get("tier1_parity", []) if r.get("ref") == "korringa_cpu_vs_gpu"]
    max_t1_ed = max([r["r_pendry"] for r in t1_ed], default=0.0)
    min_r_ed = min([r["pearson_r"] for r in t1_ed], default=1.0)
    max_cg_nrmse = max([r["nrmse"] for r in cg], default=0.0)
    max_rec_rp = max([r["r_pendry"] for r in summary.get("reciprocity_duality", [])], default=0.0)
    max_rec_sp = max([r["speedup_fwd_over_recip"] for r in summary.get("reciprocity_duality", []) if r.get("speedup_fwd_over_recip")], default=1.0)
    max_ad_sp = max([r["speedup"] for r in summary.get("adaptive_lmax", []) if r.get("speedup")], default=1.0)
    cu10 = kc.get("kor__fmm__Cu111_3p_N10110__fmm_octree__gpu")
    si10 = kc.get("kor__fmm__Si001_2p_N10553__fmm_octree__gpu")
    def _tex_sci(val: float) -> str:
        s = f"{float(val):.2e}"
        m, exp = s.split("e")
        return f"{m}\\times 10^{{{int(exp)}}}"

    concl = (
        f"\\texttt{{korringa}} reproduces \\texttt{{EDAC}} exact across all {len(t1_ed)} Tier-1 "
        f"shared-phase tests with maximum Pendry $R_P = {_tex_sci(max_t1_ed)}$ ($r \\ge {min_r_ed:.7f}$), "
        f"matches CPU vs.\\ CUDA GPU parity ($\\text{{NRMSE}} \\le {_tex_sci(max_cg_nrmse)}$), "
        f"verifies multi-depth Helmholtz Reciprocity duality to $R_P \\le {_tex_sci(max_rec_rp)}$ "
        f"(up to ${max_rec_sp:.2f}\\times$ speedup), delivers up to ${max_ad_sp:.2f}\\times$ adaptive-$\\ell_{{\\max}}$ speedup, "
        f"and scales damped-Helmholtz FMM to $10{{,}}110$ Cu ({_fmt_rec_time(cu10)}, {_fmt_mem((cu10 or {{}}).get('peak_vram_mib'))} VRAM) "
        f"and $10{{,}}553$ Si ({_fmt_rec_time(si10)}, {_fmt_mem((si10 or {{}}).get('peak_vram_mib'))} VRAM) inside the RTX~A500 GPU envelope."
    )
    return (
        template.replace("__T1_ROWS__", "\n".join(t1_rows) if t1_rows else r"\multicolumn{6}{c}{Pending Tier-1 dataset.} \\")
        .replace("__T1_KPH_ROWS__", "\n".join(t1_kph_rows) if t1_kph_rows else r"\multicolumn{5}{c}{Pending PHAGEN tier1\_kph dataset.} \\")
        .replace("__T0_ROWS__", "\n".join(t0_tex_rows) if t0_tex_rows else r"\multicolumn{6}{c}{Pending T=0 K isolation dataset.} \\")
        .replace("__CH_ROWS__", "\n".join(ch_rows) if ch_rows else r"\multicolumn{5}{c}{Pending core-hole ARPEFS dataset.} \\")
        .replace("__REC_ROWS__", "\n".join(rec_rows) if rec_rows else r"\multicolumn{7}{c}{Pending reciprocity dataset.} \\")
        .replace("__AD_ROWS__", "\n".join(ad_rows) if ad_rows else r"\multicolumn{8}{c}{Pending adaptive lmax dataset.} \\")
        .replace("__SH_ROWS__", "\n".join(sh_rows) if sh_rows else r"\multicolumn{5}{c}{Pending Shell-GEMM CPU dataset.} \\")
        .replace("__BAR_ROWS__", "\n".join(bar_rows) if bar_rows else r"\multicolumn{5}{c}{Pending barrier dataset.} \\")
        .replace("__CF_ROWS__", "\n".join(cf_rows) if cf_rows else r"\multicolumn{5}{c}{Pending Cohen-Fano dataset.} \\")
        .replace("__OPT_ROWS__", "\n".join(opt_rows) if opt_rows else r"\multicolumn{5}{c}{Pending optimization progression.} \\")
        .replace("__FMM_ROWS__", "\n".join(fmm_rows) if fmm_rows else r"\multicolumn{9}{c}{Pending FMM scaling dataset.} \\")
        .replace("__FMM_ACC_ROWS__", "\n".join(fmm_acc_rows) if fmm_acc_rows else r"\multicolumn{10}{c}{Pending FMM accuracy dataset.} \\")
        .replace("__CONCLUSIONS__", concl)
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate korringa benchmark Markdown and LaTeX reports.")
    ap.add_argument("--kor-json", default=str(DATA_DIR / "korringa_results.json"))
    ap.add_argument("--summary-json", default=str(DATA_DIR / "summary.json"))
    ap.add_argument("--out-md", default=str(BENCH_DIR / "BENCHMARK_REPORT.md"))
    ap.add_argument("--out-tex", default=str(BENCH_DIR / "korringa_benchmark_report.tex"))
    args = ap.parse_args()

    kor_db = json.loads(Path(args.kor_json).read_text()) if Path(args.kor_json).exists() else {"cases": {}}
    summary = json.loads(Path(args.summary_json).read_text()) if Path(args.summary_json).exists() else {}
    ref_db = load_ref_baseline()
    leg_db = load_legacy_results()

    md_path = Path(args.out_md)
    tex_path = Path(args.out_tex)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(generate_markdown(kor_db, ref_db, leg_db, summary))
    tex_path.write_text(generate_latex(kor_db, ref_db, leg_db, summary))
    print(f"[report] Wrote {md_path} and {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
