#!/usr/bin/env python3
"""Phase 1 — HPC Profiling, Strong Scaling, Memory Ceiling & Hero-Scale Benchmarks.

Produces:
  - benchmarks/grounded/final_v050/hpc_profiling_and_hero.json
  - benchmarks/grounded/final_v050/fig_hpc_profiling_hero.png

Strictly real compiled C++/CUDA measurements (zero mocks).
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import korringa as kg
from korringa import verify

OUT_DIR = Path(__file__).resolve().parent / "final_v050"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "hpc_profiling_and_hero.json"
OUT_PNG = OUT_DIR / "fig_hpc_profiling_hero.png"
ARTIFACT_PNG = Path(_ART) / "fig_hpc_profiling_hero.png"

VRAM_CEILING_MIB = 3772.75  # RTX A500 laptop GPU


def _rss_mib() -> float:
    """Current process VmHWM/VmRSS in MiB from /proc/self/status."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float("nan")


def bench_stage_breakdown() -> list[dict[str, Any]]:
    """Panel A: RAM-to-RAM stage-by-stage timing breakdown on Cu(111) (l_max=6, 150 eV)."""
    # Untimed warm-up solve so first timed cluster (N=97) does not include one-time library/OpenMP init
    _cl_warm = kg.cu_111(radius=6.0, depth=5.0, l_max=6)
    _ = verify.verify_cluster(_cl_warm, allow_above_surface=True)
    _ = kg.Simulation(
        _cl_warm,
        solver_config=kg.SolverConfig(method="fgmres_p3_ord2", device="cpu", precision="mixed", tol=1e-4),
    ).polar_scan(energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=10.0, phi_deg=0.0)

    configs = [(8.0, 6.0), (10.5, 7.0), (12.5, 8.5)]
    rows: list[dict[str, Any]] = []
    for r, d in configs:
        t_start = time.perf_counter()
        cl = kg.cu_111(radius=r, depth=d, l_max=6)
        _ = verify.verify_cluster(cl, allow_above_surface=True)
        t_build_ms = (time.perf_counter() - t_start) * 1000.0

        t_sim0 = time.perf_counter()
        sim = kg.Simulation(
            cl,
            solver_config=kg.SolverConfig(
                method="fgmres_p3_ord2", device="cpu", precision="mixed", tol=1e-4
            ),
        )
        res = sim.polar_scan(
            energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=1.0, phi_deg=0.0
        )
        t_sim_wall_ms = (time.perf_counter() - t_sim0) * 1000.0

        tm = res.timings[0] if res.timings else {}
        pot_tmat_ms = (
            float(tm.get("potential_ms", 0.0))
            + float(tm.get("phase_shifts_ms", 0.0))
            + float(tm.get("tmatrix_ms", 0.0))
        )
        prop_pre_ms = (
            float(tm.get("propagator_build_ms", 0.0))
            + float(tm.get("fmm_build_ms", 0.0))
            + float(tm.get("preconditioner_ms", 0.0))
        )
        solve_ms = float(tm.get("solve_ms", 0.0))
        post_ms = float(tm.get("post_ms", 0.0))
        kernel_total_ms = float(tm.get("total_ms", res.total_ms))
        py_overhead_ms = max(0.0, t_sim_wall_ms - kernel_total_ms)

        row = {
            "n_atoms": int(cl.n_atoms),
            "l_max": 6,
            "n_unknowns": int(cl.n_unknowns),
            "build_verify_ms": round(t_build_ms, 2),
            "pot_tmat_ms": round(pot_tmat_ms, 2),
            "prop_pre_ms": round(prop_pre_ms, 2),
            "solve_ms": round(solve_ms, 2),
            "post_ms": round(post_ms, 2),
            "py_overhead_ms": round(py_overhead_ms, 2),
            "kernel_total_ms": round(kernel_total_ms, 2),
            "wall_total_ms": round(t_build_ms + t_sim_wall_ms, 2),
            "iterations": int(tm.get("iterations", 0)),
            "final_rel_residual": float(tm.get("final_rel_residual", 0.0)),
            "simd_isa": str(tm.get("simd_isa_used", "")),
        }
        rows.append(row)
        print(
            f"[Panel A] N={row['n_atoms']:4d} | build={row['build_verify_ms']:5.1f} ms | "
            f"pot+T={row['pot_tmat_ms']:5.1f} | prop={row['prop_pre_ms']:5.1f} | "
            f"solve={row['solve_ms']:6.1f} | post={row['post_ms']:4.1f} | "
            f"py_ovh={row['py_overhead_ms']:4.1f} ms ({100*py_overhead_ms/max(row['wall_total_ms'],1e-9):.1f}%)",
            flush=True,
        )
    return rows


def bench_strong_scaling() -> dict[str, Any]:
    """Panel B: Apples-to-apples SymLDL OpenMP strong scaling (1..20 threads) vs CUDA GPU on Cu(111) N=217."""
    threads_list = [1, 2, 4, 8, 16, 20]
    omp_rows: list[dict[str, Any]] = []
    snippet = (
        "import json, korringa as kg\n"
        "cl = kg.cu_111(radius=10.5, depth=7.0, l_max=6)\n"
        "sim = kg.Simulation(cl, solver_config=kg.SolverConfig(method='sym_ldl', device='cpu', precision='mixed', tol=1e-4))\n"
        "r = sim.polar_scan(energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=1.0, phi_deg=0.0)\n"
        "print(json.dumps({'n_atoms': int(cl.n_atoms), 'median_ms': float(r.total_ms), 'method': r.method_used, 'device': r.device_used, 'prec': r.precision_used, 'res': float(r.final_rel_residual)}))\n"
    )
    for t in threads_list:
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(t)
        env["OPENBLAS_NUM_THREADS"] = str(t)
        env["MKL_NUM_THREADS"] = str(t)
        proc = subprocess.run([sys.executable, "-c", snippet], env=env, capture_output=True, text=True, check=True, timeout=60)
        d = json.loads(proc.stdout.strip().splitlines()[-1])
        d["threads"] = t
        omp_rows.append(d)
        print(f"[Panel B] SymLDL CPU OMP={t:2d} | {d['median_ms']:8.1f} ms | res={d['res']:.2e}", flush=True)

    t1 = omp_rows[0]["median_ms"]
    for d in omp_rows:
        d["speedup_vs_1t"] = round(t1 / max(d["median_ms"], 1e-9), 3)
        d["efficiency"] = round(d["speedup_vs_1t"] / d["threads"], 3)

    # CUDA GPU benchmarks on the exact same cluster (apples-to-apples SymLDL + FP16)
    gpu_rows: list[dict[str, Any]] = []
    cl = kg.cu_111(radius=10.5, depth=7.0, l_max=6)
    for method, prec in [("sym_ldl", "mixed"), ("dense_lu_fp16", "mixed")]:
        try:
            sim = kg.Simulation(cl, solver_config=kg.SolverConfig(method=method, device="cuda", precision=prec, tol=1e-4))
            sim.polar_scan(energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=5.0, phi_deg=0.0)
            ts = []
            for _ in range(3):
                r = sim.polar_scan(energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=1.0, phi_deg=0.0)
                ts.append(float(r.total_ms))
            med = float(sorted(ts)[1])
            row = {
                "method": r.method_used,
                "requested": method,
                "device": r.device_used,
                "precision": r.precision_used,
                "median_ms": round(med, 2),
                "speedup_vs_1t": round(t1 / max(med, 1e-9), 2),
                "speedup_vs_20t": round(omp_rows[-1]["median_ms"] / max(med, 1e-9), 2),
                "res": float(r.final_rel_residual),
            }
            gpu_rows.append(row)
            print(
                f"[Panel B] GPU {row['method']:14s} ({row['precision']:10s}) | "
                f"{row['median_ms']:6.1f} ms | {row['speedup_vs_1t']:5.1f}x vs 1T | {row['speedup_vs_20t']:4.1f}x vs 20T",
                flush=True,
            )
        except Exception as exc:
            print(f"[Panel B] GPU {method} skipped: {exc}", flush=True)

    return {"omp": omp_rows, "gpu": gpu_rows}


def bench_memory_scaling() -> dict[str, Any]:
    """Panel C: Peak memory vs N (dense FP64 analytical+measured vs matrix-free FGMRES & FMM)."""
    sizes = [(6.0, 5.0), (8.0, 6.0), (10.5, 7.0), (12.5, 8.5), (14.0, 9.0)]
    l_max = 6
    bdim = (l_max + 1) ** 2
    mib = 1024.0 * 1024.0
    rows: list[dict[str, Any]] = []
    for r, d in sizes:
        cl = kg.cu_111(radius=r, depth=d, l_max=l_max)
        n_unk = int(cl.n_atoms * bdim)
        dense_fp64_mib = (n_unk * n_unk * 16.0) / mib
        dense_fp16_mib = (n_unk * n_unk * 4.0) / mib

        # Run matrix-free FGMRES in isolated subprocess for clean VmHWM measurement
        code = (
            f"import json, korringa as kg; from pathlib import Path\n"
            f"cl = kg.cu_111(radius={r}, depth={d}, l_max={l_max})\n"
            f"sim = kg.Simulation(cl, solver_config=kg.SolverConfig(method='fgmres_p3_ord2', device='cpu', precision='mixed', tol=1e-3))\n"
            f"res = sim.polar_scan(energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=5.0, phi_deg=0.0)\n"
            f"hwm = float([l for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:')][0].split()[1])/1024.0\n"
            f"print(json.dumps({{'n': int(cl.n_atoms), 'rss_mib': hwm, 'total_ms': float(res.total_ms)}}))\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        mf = json.loads(proc.stdout.strip().splitlines()[-1])

        dense_meas_mib = None
        if dense_fp64_mib < 1800.0:
            code_d = (
                f"import json, korringa as kg\n"
                f"cl = kg.cu_111(radius={r}, depth={d}, l_max={l_max})\n"
                f"sim = kg.Simulation(cl, solver_config=kg.SolverConfig(method='dense_lu', device='cuda', precision='fp64'))\n"
                f"res = sim.polar_scan(energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=5.0, phi_deg=0.0)\n"
                f"print(json.dumps({{'vram_mib': float(res.gpu_vram_mib), 'total_ms': float(res.total_ms), 'device': str(res.device_used)}}))\n"
            )
            try:
                pd = subprocess.run([sys.executable, "-c", code_d], capture_output=True, text=True, check=True, timeout=60)
                jd = json.loads(pd.stdout.strip().splitlines()[-1])
                if str(jd.get("device", "")).lower() in ("gpu", "cuda") and float(jd["vram_mib"]) > 0.0:
                    dense_meas_mib = float(jd["vram_mib"])
            except Exception:
                dense_meas_mib = None

        row = {
            "n_atoms": int(cl.n_atoms),
            "n_unknowns": n_unk,
            "dense_fp64_theory_mib": round(dense_fp64_mib, 1),
            "dense_fp16_theory_mib": round(dense_fp16_mib, 1),
            "dense_fp64_meas_vram_mib": round(dense_meas_mib, 1) if dense_meas_mib is not None else None,
            "fgmres_host_hwm_mib": round(float(mf["rss_mib"]), 1),
            "fgmres_ms": round(float(mf["total_ms"]), 1),
        }
        rows.append(row)
        print(
            f"[Panel C] N={row['n_atoms']:4d} (M={n_unk:5d}) | Dense64={row['dense_fp64_theory_mib']:7.1f} MiB | "
            f"FGMRES HWM={row['fgmres_host_hwm_mib']:6.1f} MiB | {row['fgmres_ms']:7.1f} ms",
            flush=True,
        )
    return {"vram_ceiling_mib": VRAM_CEILING_MIB, "l_max": l_max, "rows": rows}


def bench_hero_runs() -> dict[str, Any]:
    """Panel D: Hero 1 (N=1,064 Cu(111) FMM) & Hero 2 (Si(100) 5,880 eV l_max=8..20 GPU)."""
    # Hero 1: N = 1,064 Cu(111) matrix-free FMM
    cl_big = kg.cu_111(radius=18.5, depth=12.0, l_max=6)
    t0 = time.perf_counter()
    sim_big = kg.Simulation(
        cl_big,
        propagator_config=kg.PropagatorConfig(mode="fmm", device="cpu", precision="mixed"),
        solver_config=kg.SolverConfig(method="fgmres_tree", device="cpu", precision="mixed", tol=1e-3, max_iters=60),
    )
    r_big = sim_big.polar_scan(energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=5.0, phi_deg=0.0)
    h1_wall_s = time.perf_counter() - t0
    n_unk_big = int(cl_big.n_atoms * 49)
    hero1 = {
        "name": f"Cu(111) N={cl_big.n_atoms} (l_max=6, FMM)",
        "n_atoms": int(cl_big.n_atoms),
        "n_unknowns": n_unk_big,
        "dense_fp64_mib": round((n_unk_big**2 * 16.0) / (1024.0**2), 1),
        "wall_s": round(h1_wall_s, 2),
        "kernel_ms": round(float(r_big.total_ms), 1),
        "method": str(r_big.method_used),
        "device": str(r_big.device_used),
        "propagator": str(r_big.timings[0].get("propagator_used", "FMM")) if r_big.timings else "FMM",
        "iterations": int(r_big.iterations),
        "final_rel_residual": float(r_big.final_rel_residual),
        "host_rss_mib": round(float(r_big.host_rss_mib), 1),
    }
    print(
        f"[Panel D] HERO 1: N={hero1['n_atoms']} M={hero1['n_unknowns']} "
        f"(dense FP64={hero1['dense_fp64_mib']:.0f} MiB) | {hero1['wall_s']:.2f} s | "
        f"iters={hero1['iterations']} | res={hero1['final_rel_residual']:.2e}",
        flush=True,
    )

    # Hero 2: Si(100) 2p HAXPED at E = 5,880 eV (l_max = 8, 12, 16, 20)
    import ase.build

    slab = ase.build.diamond100("Si", size=(4, 4, 4), vacuum=5.0)
    pos = slab.get_positions()
    em = int(np.argmax(pos[:, 2]))
    syms = slab.get_chemical_symbols()
    hero2_rows: list[dict[str, Any]] = []
    for lmax in (8, 12, 16, 20):
        cl_si = kg.Cluster(pos - pos[em], syms, emitter_index=em, core_level="2p", l_max=lmax, z_surf=0.5, V0_eV=12.0)
        t0 = time.perf_counter()
        s_si = kg.Simulation(
            cl_si, solver_config=kg.SolverConfig(method="sym_ldl", device="cuda", precision="mixed", tol=1e-3)
        )
        rr = s_si.polar_scan(energy_eV=5880.0, theta_min_deg=0.0, theta_max_deg=60.0, step_deg=5.0, phi_deg=0.0)
        wt = time.perf_counter() - t0
        row = {
            "l_max": lmax,
            "n_atoms": int(cl_si.n_atoms),
            "n_unknowns": int(cl_si.n_atoms * (lmax + 1) ** 2),
            "wall_s": round(wt, 2),
            "kernel_ms": round(float(rr.total_ms), 1),
            "method": str(rr.method_used),
            "device": str(rr.device_used),
            "precision": str(rr.precision_used),
            "vram_mib": round(float(rr.gpu_vram_mib), 1),
            "final_rel_residual": float(rr.final_rel_residual),
        }
        hero2_rows.append(row)
        print(
            f"[Panel D] HERO 2: Si(100) 5880 eV l={lmax:2d} (M={row['n_unknowns']:5d}) | "
            f"{row['wall_s']:5.2f} s | {row['device']}/{row['precision']} | "
            f"VRAM={row['vram_mib']:.0f} MiB | res={row['final_rel_residual']:.2e}",
            flush=True,
        )

    return {"hero1_large_n": hero1, "hero2_haxped_si100": hero2_rows}


def plot_figure(data: dict[str, Any]) -> None:
    """Render publication-grade 4-panel HPC profiling & hero-scale summary figure."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=200)

    # Panel A: Stacked stage breakdown
    ax = axes[0, 0]
    sa = data["panel_a_stage_breakdown"]
    labels = [f"$N={r['n_atoms']}$\n($n={r['n_unknowns']:,}$)" for r in sa]
    x = np.arange(len(sa))
    stages = [
        ("build_verify_ms", "Build + Verify", "#64748b"),
        ("pot_tmat_ms", "MT + Phase + T-mat", "#0ea5e9"),
        ("prop_pre_ms", "Propagator + Precond", "#f59e0b"),
        ("solve_ms", "Linear Solve", "#ef4444"),
        ("post_ms", "Detector Proj", "#10b981"),
        ("py_overhead_ms", "Python Overhead", "#a855f7"),
    ]
    bottom = np.zeros(len(sa))
    for key, lbl, col in stages:
        vals = np.array([float(r[key]) for r in sa])
        ax.bar(x, vals, bottom=bottom, label=lbl, color=col, width=0.58, edgecolor="white", linewidth=0.5)
        bottom += vals
    for i, r in enumerate(sa):
        ovh_pct = 100.0 * r["py_overhead_ms"] / max(r["wall_total_ms"], 1e-9)
        ax.text(i, bottom[i] * 1.03, f"{r['wall_total_ms']:.0f} ms\n(Py {ovh_pct:.1f}%)", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Wall time [ms]")
    ax.set_ylim(0, max(bottom) * 1.24)
    ax.set_title(r"(a) Stage-by-stage wall time (Cu(111), $\ell_{\max}=6$, 71 angles)")
    ax.legend(loc="upper left", frameon=True, ncol=2)

    # Panel B: OpenMP Strong Scaling + CUDA GPU Speedup
    ax = axes[0, 1]
    sb = data["panel_b_strong_scaling"]
    th = np.array([r["threads"] for r in sb["omp"]], dtype=float)
    sp = np.array([r["speedup_vs_1t"] for r in sb["omp"]], dtype=float)
    ax.plot(th, sp, "o-", color="#0284c7", lw=2.2, ms=6, label="CPU SymLDL (BLAS/OpenMP)")
    ax.plot(th, th, "--", color="#94a3b8", lw=1.2, label="Ideal linear scaling")
    gpu_colors = ["#ef4444", "#10b981", "#f59e0b"]
    for i, gr in enumerate(sb["gpu"]):
        ax.axhline(
            gr["speedup_vs_1t"], color=gpu_colors[i % len(gpu_colors)], ls="-.", lw=1.6,
            label=f"GPU {gr['method']} ({gr['precision']}): {gr['median_ms']:.0f} ms",
        )
    ax.set_xlabel("CPU threads (OpenMP/BLAS)")
    ax.set_ylabel("Relative throughput vs. 1-thread CPU SymLDL")
    ax.set_xticks(th)
    ax.set_title(r"(b) SymLDL strong scaling: CPU threads vs. GPU ($N=217$, $\ell_{\max}=6$)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Panel C: Memory Scaling vs RTX A500 Ceiling
    ax = axes[1, 0]
    sc = data["panel_c_memory_scaling"]
    ns = np.array([r["n_atoms"] for r in sc["rows"]], dtype=float)
    d64 = np.array([r["dense_fp64_theory_mib"] for r in sc["rows"]], dtype=float)
    d16 = np.array([r["dense_fp16_theory_mib"] for r in sc["rows"]], dtype=float)
    fgm = np.array([r["fgmres_host_hwm_mib"] for r in sc["rows"]], dtype=float)
    h1 = data["panel_d_hero"]["hero1_large_n"]
    ax.semilogy(ns, d64, "s--", color="#ef4444", lw=1.8, label="Dense LU FP64 (matrix storage)")
    ax.semilogy(ns, d16, "^--", color="#f59e0b", lw=1.6, label="Dense LU FP16 (matrix storage)")
    ax.semilogy(ns, fgm, "o-", color="#0284c7", lw=2.2, label="FGMRES matrix-free (meas. VmHWM)")
    ax.scatter([h1["n_atoms"]], [h1["dense_fp64_mib"]], s=75, color="#ef4444", marker="X", zorder=5)
    ax.scatter([h1["n_atoms"]], [h1["host_rss_mib"]], s=85, color="#10b981", marker="*", zorder=6, label=f"FMM $N={h1['n_atoms']}$ ({h1['host_rss_mib']:.0f} MiB)")
    ax.axhline(VRAM_CEILING_MIB, color="#1e293b", ls=":", lw=1.8, label=f"Laptop GPU VRAM ceiling ({VRAM_CEILING_MIB:.0f} MiB)")
    ax.set_xlabel("Cluster size $N$ [atoms]")
    ax.set_ylabel("Memory footprint [MiB]")
    ax.set_title(r"(c) Memory footprint: dense $\mathcal{O}(n^2)$ vs. matrix-free/FMM ($\ell_{\max}=6$)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)

    # Panel D: High-l_max Si(100) 5,880 eV (l_max=8..20) + Large-N FMM callout
    ax = axes[1, 1]
    h2 = data["panel_d_hero"]["hero2_haxped_si100"]
    ls = np.array([r["l_max"] for r in h2], dtype=int)
    ws = np.array([r["wall_s"] for r in h2], dtype=float)
    bars = ax.bar(ls, ws, width=2.4, color=["#38bdf8", "#0284c7", "#0369a1", "#1e3a8a"], edgecolor="white")
    for b, r in zip(bars, h2):
        dev_tag = " (CPU)" if str(r.get("device", "")).upper() == "CPU" else ""
        ax.text(
            b.get_x() + b.get_width() / 2.0, b.get_height() + max(ws) * 0.025,
            f"{r['wall_s']:.2f} s{dev_tag}\n$n={r['n_unknowns']:,}$\nres={r['final_rel_residual']:.1e}",
            ha="center", va="bottom", fontsize=7.3,
        )
    ax.set_xticks(ls)
    ax.set_xticklabels([rf"$\ell_{{\max}}={l}$" for l in ls])
    ax.set_ylabel("Wall time [s]")
    ax.set_ylim(0, max(ws) * 1.32)
    ax.set_title("(d) Fixed-cluster Si(100) 5.88 keV high-cutoff SymLDL ($N=64$)")
    ax.text(
        0.03, 0.94,
        f"Large cluster: Cu(111) $N={h1['n_atoms']}$ ($n={h1['n_unknowns']:,}$, $\\ell_{{\\max}}=6$)\n"
        f"FMM/{h1['method']}: {h1['wall_s']:.1f} s | {h1['iterations']} iters | res={h1['final_rel_residual']:.1e}\n"
        f"(Dense FP64 storage: {h1['dense_fp64_mib']/1024:.1f} GiB)",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#10b981", alpha=0.95),
    )

    plt.tight_layout()
    out_pdf = OUT_DIR / "fig_hpc_profiling_hero.pdf"
    out_csv = OUT_DIR / "fig_hpc_profiling_hero.csv"
    fig.savefig(out_pdf)
    fig.savefig(OUT_PNG, dpi=200)
    ARTIFACT_PNG.parent.mkdir(parents=True, exist_ok=True)
    if ARTIFACT_PNG.resolve() != OUT_PNG.resolve():
        fig.savefig(ARTIFACT_PNG, dpi=200)
    plt.close(fig)
    import csv as _csv
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=["panel", "n_atoms", "l_max", "n_unknowns", "threads", "metric", "value"])
        w.writeheader()
        for r in sa:
            w.writerow({"panel": "a_stage", "n_atoms": r["n_atoms"], "l_max": r["l_max"], "n_unknowns": r["n_unknowns"], "threads": "", "metric": "wall_total_ms", "value": r["wall_total_ms"]})
            w.writerow({"panel": "a_stage", "n_atoms": r["n_atoms"], "l_max": r["l_max"], "n_unknowns": r["n_unknowns"], "threads": "", "metric": "py_overhead_ms", "value": r["py_overhead_ms"]})
        for r in sb["omp"]:
            w.writerow({"panel": "b_omp", "n_atoms": r["n_atoms"], "l_max": 6, "n_unknowns": r["n_atoms"] * 49, "threads": r["threads"], "metric": "median_ms", "value": r["median_ms"]})
        for r in sc["rows"]:
            w.writerow({"panel": "c_mem", "n_atoms": r["n_atoms"], "l_max": 6, "n_unknowns": r["n_unknowns"], "threads": "", "metric": "fgmres_host_hwm_mib", "value": r["fgmres_host_hwm_mib"]})
        for r in h2:
            w.writerow({"panel": "d_si100", "n_atoms": r["n_atoms"], "l_max": r["l_max"], "n_unknowns": r["n_unknowns"], "threads": "", "metric": "wall_s", "value": r["wall_s"]})
    print(f"Saved figure: {OUT_PNG}, {out_pdf}, {out_csv}", flush=True)


def main() -> None:
    import sys

    if "--replot" in sys.argv:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        plot_figure(data)
        return
    print("=== HPC Profiling & Large-Scale Benchmarks ===", flush=True)
    data = {
        "panel_a_stage_breakdown": bench_stage_breakdown(),
        "panel_b_strong_scaling": bench_strong_scaling(),
        "panel_c_memory_scaling": bench_memory_scaling(),
        "panel_d_hero": bench_hero_runs(),
    }
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Saved JSON: {OUT_JSON}", flush=True)
    plot_figure(data)


if __name__ == "__main__":
    main()
