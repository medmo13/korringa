#!/usr/bin/env python3
"""Wave C: Full Uncontended All-Solver, ShellGEMM, FMM (to 10,000+ atoms),
Low-KE (35 eV, rho>1), MSCD v1.37, and Thermal Audit Benchmark Suite.

Preserves verified EDAC and MsSpec peer rows from final_v050/solver_scaling.json
and updates solver_scaling.{json,csv}, thermal_audit.json, and fig_solver_scaling.png.
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import csv
import datetime
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_OUT_DIR = _SCRIPT_DIR / "final_v050"
_MSCD_BIN = Path(_EXT + "my_OWN_MsSpec/work/build_mscd/mscd")
_MSCD_PS = Path(_EXT + "my_OWN_MsSpec/work/run_mscd_cu/pscu.txt")
_MSCD_RM = Path(_EXT + "my_OWN_MsSpec/work/run_mscd_cu/rmcu3p.txt")
_MSCD_IN = Path(_EXT + "my_OWN_MsSpec/work/run_mscd_cu/mscdin.txt")

for _p in (str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import batch as kbatch
from korringa import metrics
from korringa import thermal_mc
import taris


def _build_cu001_slab(target_n: int, l_max: int = 6) -> kp.Cluster:
    a = 3.615
    h = a / 2.0
    max_r = max(6.0, 2.5 * (target_n ** (1.0 / 3.0)) + 2.0)
    n_lim = int(max_r / h) + 2
    # Vectorized hemisphere lattice generation (fast even for N=10,000+)
    g = np.arange(-n_lim, n_lim + 1, dtype=np.int32)
    gz = np.arange(-n_lim, 1, dtype=np.int32)
    ii, jj, kk = np.meshgrid(g, g, gz, indexing="ij")
    mask = ((ii + jj + kk) & 1) == 0
    arr = np.column_stack([ii[mask], jj[mask], kk[mask]]).astype(np.float64) * h
    d2 = np.sum(arr * arr, axis=1)
    # Use argpartition for O(N) selection on large grids
    if arr.shape[0] > target_n:
        idx = np.argpartition(d2, target_n - 1)[:target_n]
        arr = arr[idx]
        d2 = d2[idx]
    order = np.argsort(d2, kind="stable")
    arr = arr[order]
    # Guarantee emitter sits at origin
    return kp.Cluster(
        arr, ["Cu"] * len(arr), emitter_index=0, l_max=l_max,
        z_surf=1.5, V0_eV=10.5, temperature_K=0.0, core_level="2p",
    )


def _compare_rp_r(x: np.ndarray, calc: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    if c.size != r.size or not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
        return float("nan"), float("nan")
    try:
        rp = float(metrics.pendry_r_factor(x, c, r, vi=4.0))
    except Exception:
        rp = float("nan")
    cc = c - np.mean(c)
    rr = r - np.mean(r)
    den = float(np.linalg.norm(cc) * np.linalg.norm(rr))
    pear = float(np.dot(cc, rr) / den) if den > 1e-24 else 1.0
    return rp, pear


def _make_single_species_pt(base_pt: Dict[str, Any], n_at: int) -> Dict[str, Any]:
    t_pt = dict(base_pt)
    t_pt["atom_to_type"] = np.zeros(n_at, dtype=np.int32)
    dl = np.asarray(t_pt["delta_l"])
    if dl.ndim == 3 and dl.shape[1] > 1:
        t_pt["delta_l"] = dl[:, :1, :]
    return t_pt


def _run_korringa(
    cl: kp.Cluster, t_pt: Dict[str, Any], ke: float, th: np.ndarray, ph: np.ndarray,
    imfp: float, method: str, device: str, precision: str, prop_mode: str = "pair_rtr",
    fmm_eps: float = 0.0, thermal_model: str = "static", temp_k: float = 0.0,
) -> Tuple[Optional[np.ndarray], float, float, int, str, str, str]:
    form = "reciprocity" if ("pcocr" in method or method == "cocg") else "forward"
    if method in ("edgedp", "edgedp_dag"):
        form = "forward"
        prop_mode = "edgedp"
    pot = kp.PotentialConfig(
        l_max=int(cl.l_max), imfp_override_A=imfp,
        thermal_model=thermal_model, include_zpm=(temp_k > 0.0), device=device,
    )
    prop = kp.PropagatorConfig(mode=prop_mode, device=device)
    fmm_cfg = kp.FmmConfig(fmm_eps=fmm_eps, device=device) if prop_mode == "fmm_octree" else kp.FmmConfig()
    tol = 1e-5 if precision == "fp32" else 1e-8
    solv = kp.SolverConfig(
        formulation=form, method=method, precision=precision, tol=tol,
        thermal_tmatrix=(temp_k > 0.0), device=device,
    )
    post = kp.PostConfig(
        pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0,
        fixed_crystal=True, apply_snell_jacobian=False, device=device,
    )
    try:
        t0 = time.perf_counter()
        res = kp.Simulation(
            cl, external_phases=t_pt, potential_config=pot, propagator_config=prop,
            fmm_config=fmm_cfg, solver_config=solv, post_config=post,
        ).run(np.array([ke]), th, ph)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        tel = dict(res.timings[0]) if getattr(res, "timings", None) else {}
        iters = int(tel.get("iterations", -1))
        vram_mb = float(tel.get("gpu_vram_mib", 0.0))
        dev_used = str(tel.get("device_used", device))
        prec_used = str(tel.get("precision_used", precision))
        return np.asarray(res.intensity, dtype=np.float64).ravel(), wall_ms, vram_mb, iters, "ok", dev_used, prec_used
    except Exception as exc:
        msg = str(exc).replace(str(_REPO_ROOT), "<repo>").replace(str(Path.home()), "<user>")
        low_m = msg.lower()
        if "out of memory" in low_m or "cudaerrorMemoryAllocation".lower() in low_m or "vram" in low_m:
            clean_st = "oom_4gb_vram"
        else:
            clean_st = f"err:{type(exc).__name__}:{msg[:80]}"
        return None, 0.0, 0.0, -1, clean_st, device, precision


def _run_mscd_v137() -> Optional[Dict[str, Any]]:
    if not (_MSCD_BIN.is_file() and os.access(_MSCD_BIN, os.X_OK) and _MSCD_PS.is_file() and _MSCD_RM.is_file()):
        print("[Wave C] MSCD binary or phase/radial tables missing; skipping mscd_v137", flush=True)
        return None
    with tempfile.TemporaryDirectory(prefix="korringa_mscd_") as td_s:
        td = Path(td_s)
        shutil.copy2(_MSCD_PS, td / "pscu.txt")
        shutil.copy2(_MSCD_RM, td / "rmcu3p.txt")
        if _MSCD_IN.is_file():
            shutil.copy2(_MSCD_IN, td / "mscdin.txt")
        else:
            return None
        t0 = time.perf_counter()
        proc = subprocess.run([str(_MSCD_BIN)], cwd=str(td), input="\n", text=True, capture_output=True, timeout=60, check=False)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        out_p = td / "pecupk01.txt"
        status = "ok" if (proc.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 100) else f"rc={proc.returncode}"
        print(f"[Wave C] mscd_v137: status={status} wall={wall_ms:.1f} ms", flush=True)
        return {
            "n_atoms": 62,
            "matrix_dim": 62 * 49,
            "ek_eV": 150.0,
            "solver": "mscd_v137",
            "method": "mscd_v137",
            "propagator": "mscd_ra",
            "device": "cpu",
            "precision": "fp64",
            "wall_ms": round(wall_ms, 2),
            "vram_mb": 0.0,
            "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            "iters": -1,
            "rp_vs_ref": float("nan"),
            "r_vs_ref": float("nan"),
            "status": status,
        }


def _plot_scaling(rows: List[Dict[str, Any]], ht: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    series = [
        ("korringa_cpu_dense_lu", "#444444", "o-", "CPU DenseLU"),
        ("korringa_cpu_sym_ldl", "#7f7f7f", "s--", "CPU SymLDL"),
        ("korringa_cpu_pcocr_startree", "#1f77b4", "^-", "CPU Block-PCOCR StarTree (LAPACK)"),
        ("korringa_cpu_fgmres_p3_ord2", "#17becf", "D-", "CPU FGMRES-P3 (PairRTR)"),
        ("korringa_cpu_shell_gemm", "#0b5394", "d--", "CPU FGMRES-P3 (ShellGEMM)"),
        ("korringa_cuda_fgmres_p3_fp64", "#d62728", "o-", "CUDA FGMRES-P3 (FP64)"),
        ("korringa_cuda_fgmres_p3_mixed", "#e6550d", "^-", "CUDA FGMRES-P3 (MixedFP32_FP64)"),
        ("korringa_cuda_fgmres_p3_fp32", "#ff7f0e", "s--", "CUDA FGMRES-P3 (FP32)"),
        ("korringa_cpu_fmm_octree", "#2ca02c", "P-", "CPU FmmOctree (fmm_eps=1e-4)"),
        ("korringa_cuda_fmm_octree", "#006d2c", "*-.", "CUDA FmmOctree (to N=10,000)"),
        ("edac_recursion_ord6", "#74c476", "v:", "EDAC recursion (peer)"),
        ("msspec_mi", "#e377c2", "h:", "MsSpec MI (peer)"),
    ]
    for key, col, fmt, lbl in series:
        pts = sorted(
            [r for r in rows if r["solver"] == key and r["status"] == "ok" and r.get("ek_eV", 150.0) == 150.0 and r["wall_ms"] > 0],
            key=lambda r: r["n_atoms"],
        )
        if pts:
            ax1.loglog([p["n_atoms"] for p in pts], [p["wall_ms"] / 1000.0 for p in pts], fmt, color=col, ms=4.8, lw=1.5, label=lbl)
    ax1.set_xlabel("cluster size $N$ [atoms]")
    ax1.set_ylabel("wall time [s]")
    ax1.set_title("(a) Scaling: PairRTR, ShellGEMM & O(N) FmmOctree (Ek=150 eV)", fontsize=9.5)
    ax1.grid(True, which="both", alpha=0.25)

    # Panel (b): all-solver bar chart at N=75 (where all 19 solvers run cleanly)
    target_n = 75
    n75_rows = [r for r in rows if r["n_atoms"] == target_n and r["status"] == "ok" and r.get("ek_eV", 150.0) == 150.0 and r["wall_ms"] > 0]
    lu_ref = next((r["wall_ms"] for r in n75_rows if r["solver"] == "korringa_cpu_dense_lu"), None)
    if lu_ref and n75_rows:
        bar_pts = sorted(n75_rows, key=lambda r: r["wall_ms"])[:16]
        labels = [r["solver"].replace("korringa_", "") for r in bar_pts]
        vals = [lu_ref / r["wall_ms"] for r in bar_pts]
        cols = ["#ff7f0e" if "cuda" in r["solver"] else ("#2ca02c" if ("edac" in r["solver"] or "msspec" in r["solver"]) else "#1f77b4") for r in bar_pts]
        y = np.arange(len(labels))
        bars = ax2.barh(y, vals, color=cols, alpha=0.90)
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontsize=7.2)
        ax2.invert_yaxis()
        ax2.set_xscale("log")
        ax2.set_xlim(min(0.05, min(vals) * 0.5), max(vals) * 6.5)
        ax2.set_xlabel(f"speedup vs. CPU DenseLU at $N={target_n}$ [$\\times$]")
        ax2.set_title(f"(b) Multi-Solver Comparison ($N={target_n}$, $E_k=150$ eV)", fontsize=9.5)
        ax2.grid(True, axis="x", alpha=0.25)
        for b, sp in zip(bars, vals):
            ax2.text(sp * 1.12, b.get_y() + b.get_height() / 2.0, f"{sp:.1f}$\\times$", va="center", fontsize=6.6)
    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=7.0, frameon=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing_path = _OUT_DIR / "solver_scaling.json"
    peer_rows: List[Dict[str, Any]] = []
    ht_batch: Dict[str, Any] = {}
    if existing_path.is_file():
        old = json.loads(existing_path.read_text(encoding="utf-8"))
        for r in old.get("rows", []):
            if r.get("solver") in ("edac_exact", "edac_recursion_ord6", "msspec_mi"):
                r = dict(r)
                r.setdefault("ek_eV", 150.0)
                r.setdefault("propagator", "peer")
                peer_rows.append(r)
        ht_batch = old.get("ht_batch", {})

    ke = 150.0
    l_max = 6
    imfp = 5.5
    th = np.arange(0.0, 69.0, 4.0)
    ph = np.zeros_like(th)
    cuda_ok = bool(kp.gpu_info().get("cuda_available", False))

    # Precompute Taris Cu 2p phase shifts ONCE for 150 eV and 35 eV
    cl_t_src = _build_cu001_slab(75, l_max=l_max)
    t_res_150 = taris.Calculator(spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=l_max).calculate(
        cl_t_src.to_taris(), kinetic_energy=[150.0], level="2p",
    )
    _, pt_150_base = kp.from_taris((cl_t_src, t_res_150), v0_eV=10.5, imfp_A=imfp)

    t_res_35 = taris.Calculator(spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=l_max).calculate(
        cl_t_src.to_taris(), kinetic_energy=[35.0], level="2p",
    )
    _, pt_35_base = kp.from_taris((cl_t_src, t_res_35), v0_eV=10.5, imfp_A=imfp)

    # Warmup CUDA once
    if cuda_ok:
        cl_w = _build_cu001_slab(18, l_max=l_max)
        pt_w = _make_single_species_pt(pt_150_base, 18)
        _run_korringa(cl_w, pt_w, 150.0, th, ph, imfp, "fgmres_p3_ord2", "cuda", "fp64")
        _run_korringa(cl_w, pt_w, 150.0, th, ph, imfp, "fgmres_p3_ord2", "cuda", "mixed_fp32_fp64")
        _run_korringa(cl_w, pt_w, 150.0, th, ph, imfp, "block_pcocr", "cuda", "mixed_fp32_fp64")

    rows: List[Dict[str, Any]] = list(peer_rows)

    def _add(n_at: int, ek: float, solver_key: str, method: str, prop: str, dev: str, prec: str,
             wall_ms: float, vram_mb: float, iters: int, rp: float, pear: float, status: str) -> None:
        rows.append({
            "n_atoms": n_at, "matrix_dim": n_at * (l_max + 1) ** 2, "ek_eV": ek,
            "solver": solver_key, "method": method, "propagator": prop,
            "device": dev, "precision": prec,
            "wall_ms": round(wall_ms, 2), "vram_mb": round(vram_mb, 1),
            "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            "iters": iters, "rp_vs_ref": rp, "r_vs_ref": pear, "status": status,
        })
        print(f"  [{status}] N={n_at:5d} Ek={ek:5.1f} {solver_key:32s} {wall_ms:8.1f} ms | it={iters:3d} | R_P={rp:.2e}", flush=True)

    # 1. All 19 non-Auto solvers at N in {18, 40, 75, 135, 225, 369, 600, 1000} (appropriate caps)
    all_specs = [
        ("korringa_cpu_ss", "ss", "pair_rtr", "cpu", "fp64", 225),
        ("korringa_cpu_dense_lu", "dense_lu", "pair_rtr", "cpu", "fp64", 225),
        ("korringa_cpu_sym_ldl", "sym_ldl", "pair_rtr", "cpu", "fp64", 225),
        ("korringa_cpu_cocg", "cocg", "pair_rtr", "cpu", "fp64", 135),
        ("korringa_cpu_block_pcocr", "block_pcocr", "pair_rtr", "cpu", "fp64", 135),
        ("korringa_cpu_pcocr_startree", "block_pcocr_startree", "pair_rtr", "cpu", "fp64", 369),
        ("korringa_cpu_fgmres_p3_ord2", "fgmres_p3_ord2", "pair_rtr", "cpu", "fp64", 1000),
        ("korringa_cpu_fgmres_p2_core", "fgmres_p2_core", "pair_rtr", "cpu", "fp64", 225),
        ("korringa_cpu_cbs", "cbs", "pair_rtr", "cpu", "fp64", 135),
        ("korringa_cpu_bicgstab_tree", "bicgstab_tree", "pair_rtr", "cpu", "fp64", 369),
        ("korringa_cpu_fgmres_tree", "fgmres_tree", "pair_rtr", "cpu", "fp64", 135),
        ("korringa_cpu_fgmres_pmultigrid", "fgmres_pmultigrid", "pair_rtr", "cpu", "fp64", 135),
        ("korringa_cpu_outward_sweep", "outward_sweep", "pair_rtr", "cpu", "fp64", 135),
        ("korringa_cpu_fgmres_sweep", "fgmres_sweep", "pair_rtr", "cpu", "fp64", 135),
        ("korringa_cpu_renorm_omega", "renorm_series_omega", "pair_rtr", "cpu", "fp64", 135),
        ("korringa_cpu_tree_cheb4_rre", "tree_cheb4_rre", "pair_rtr", "cpu", "fp64", 135),
        ("korringa_cpu_edgedp", "edgedp", "edgedp", "cpu", "fp64", 75),
        ("korringa_cpu_edgedp_dag", "edgedp_dag", "edgedp", "cpu", "fp64", 75),
        ("korringa_cpu_shell_gemm", "fgmres_p3_ord2", "shell_gemm", "cpu", "fp64", 1000),
    ]
    if cuda_ok:
        all_specs.extend([
            ("korringa_cuda_dense_lu", "dense_lu", "pair_rtr", "cuda", "fp64", 75),
            ("korringa_cuda_dense_lu_fp16", "dense_lu_fp16", "pair_rtr", "cuda", "fp16_fp64", 75),
            ("korringa_cuda_sym_ldl_fp32", "sym_ldl", "pair_rtr", "cuda", "fp32", 75),
            ("korringa_cuda_cbs", "cbs", "pair_rtr", "cuda", "fp64", 135),
            ("korringa_cuda_block_pcocr_mixed", "block_pcocr", "pair_rtr", "cuda", "mixed_fp32_fp64", 135),
            ("korringa_cuda_fgmres_p3_fp64", "fgmres_p3_ord2", "pair_rtr", "cuda", "fp64", 1000),
            ("korringa_cuda_fgmres_p3_mixed", "fgmres_p3_ord2", "pair_rtr", "cuda", "mixed_fp32_fp64", 1000),
            ("korringa_cuda_fgmres_p3_fp32", "fgmres_p3_ord2", "pair_rtr", "cuda", "fp32", 1000),
        ])

    for n_at in [18, 40, 75, 135, 225, 369, 600, 1000]:
        print(f"\n[Wave C] === Cu(001) 2p, Ek=150 eV, N={n_at} (dim={n_at * 49}) ===", flush=True)
        cl = _build_cu001_slab(n_at, l_max=l_max)
        pt = _make_single_species_pt(pt_150_base, n_at)
        ref_arr = None
        for skey, meth, pmode, dev, prec, cap in all_specs:
            if n_at > cap:
                continue
            arr, wms, vram, it, st, dev_u, prec_u = _run_korringa(cl, pt, ke, th, ph, imfp, meth, dev, prec, prop_mode=pmode)
            if skey == "korringa_cpu_dense_lu" and st == "ok":
                ref_arr = arr
            elif ref_arr is None and skey == "korringa_cpu_fgmres_p3_ord2" and st == "ok":
                ref_arr = arr
            rp, pear = _compare_rp_r(th, arr, ref_arr) if (arr is not None and ref_arr is not None) else (float("nan"), float("nan"))
            _add(n_at, ke, skey, meth, pmode, dev_u, prec_u, wms, vram, it, rp, pear, st)

    # 2. O(N) Damped-Helmholtz FmmOctree Scaling (CPU + CUDA up to N=10,000!)
    print("\n[Wave C] === FmmOctree Scaling (fmm_eps=1e-4) to N=10,000 ===", flush=True)
    for n_at in [369, 1000, 2500, 5000, 10000]:
        cl = _build_cu001_slab(n_at, l_max=l_max)
        pt = _make_single_species_pt(pt_150_base, n_at)
        # Reference PairRTR at N=369 and 1000
        ref_fmm = None
        if n_at in (369, 1000):
            ref_row = next((r for r in rows if r["n_atoms"] == n_at and r["solver"] == "korringa_cpu_fgmres_p3_ord2"), None)
            if ref_row:
                ref_fmm, *_ = _run_korringa(cl, pt, ke, th, ph, imfp, "fgmres_p3_ord2", "cpu", "fp64", prop_mode="pair_rtr")
        if n_at <= 2500:
            arr_c, wms_c, v_c, it_c, st_c, dev_c, pr_c = _run_korringa(
                cl, pt, ke, th, ph, imfp, "fgmres_p3_ord2", "cpu", "fp64", prop_mode="fmm_octree", fmm_eps=1e-4,
            )
            rp_c, r_c = _compare_rp_r(th, arr_c, ref_fmm) if (arr_c is not None and ref_fmm is not None) else (float("nan"), float("nan"))
            _add(n_at, ke, "korringa_cpu_fmm_octree", "fgmres_p3_ord2", "fmm_octree", dev_c, pr_c, wms_c, v_c, it_c, rp_c, r_c, st_c)
        if cuda_ok:
            arr_g, wms_g, v_g, it_g, st_g, dev_g, pr_g = _run_korringa(
                cl, pt, ke, th, ph, imfp, "fgmres_p3_ord2", "cuda", "mixed_fp32_fp64", prop_mode="fmm_octree", fmm_eps=1e-4,
            )
            rp_g, r_g = _compare_rp_r(th, arr_g, ref_fmm) if (arr_g is not None and ref_fmm is not None) else (float("nan"), float("nan"))
            _add(n_at, ke, "korringa_cuda_fmm_octree", "fgmres_p3_ord2", "fmm_octree", dev_g, pr_g, wms_g, v_g, it_g, rp_g, r_g, st_g)

    # 3. Low-KE (35 eV, strong multiple scattering rho > 1) Stress Case (N=40)
    print("\n[Wave C] === Low-KE Stress Case: Cu(001) 2p, Ek=35 eV, N=40 ===", flush=True)
    cl_low = _build_cu001_slab(40, l_max=l_max)
    pt_low = _make_single_species_pt(pt_35_base, 40)
    low_ref = None
    low_specs = [
        ("korringa_cpu_dense_lu", "dense_lu", "cpu", "fp64"),
        ("korringa_cpu_fgmres_p3_ord2", "fgmres_p3_ord2", "cpu", "fp64"),
        ("korringa_cpu_block_pcocr", "block_pcocr", "cpu", "fp64"),
        ("korringa_cpu_pcocr_startree", "block_pcocr_startree", "cpu", "fp64"),
        ("korringa_cpu_tree_cheb4_rre", "tree_cheb4_rre", "cpu", "fp64"),
    ]
    if cuda_ok:
        low_specs.append(("korringa_cuda_block_pcocr_mixed", "block_pcocr", "cuda", "mixed_fp32_fp64"))
        low_specs.append(("korringa_cuda_fgmres_p3_mixed", "fgmres_p3_ord2", "cuda", "mixed_fp32_fp64"))
    for skey, meth, dev, prec in low_specs:
        arr_l, wms_l, v_l, it_l, st_l, dev_l, pr_l = _run_korringa(cl_low, pt_low, 35.0, th, ph, imfp, meth, dev, prec, prop_mode="pair_rtr")
        if skey == "korringa_cpu_dense_lu" and st_l == "ok":
            low_ref = arr_l
        rp_l, r_l = _compare_rp_r(th, arr_l, low_ref) if (arr_l is not None and low_ref is not None) else (float("nan"), float("nan"))
        _add(40, 35.0, skey, meth, "pair_rtr", dev_l, pr_l, wms_l, v_l, it_l, rp_l, r_l, st_l)

    # 4. Fresh MSCD v1.37 peer run (read-only prebuilt ELF binary)
    mscd_row = _run_mscd_v137()
    if mscd_row is not None:
        rows.append(mscd_row)

    # 5. Thermal audit (CorrelatedDebyeEdge + Brouder 300 K + frozen-phonon MC spot check)
    print("\n[Wave C] === Thermal Audit (300 K Brouder / CorrelatedDebyeEdge / MC) ===", flush=True)
    cl_th = _build_cu001_slab(18, l_max=4)
    cl_th.temperature_K = 300.0
    th_audit: Dict[str, Any] = {"temperature_K": 300.0, "n_atoms": 18, "ek_eV": 150.0}
    try:
        t_res_th = taris.Calculator(spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=4).calculate(
            cl_th.to_taris(), kinetic_energy=[150.0], level="2p",
        )
        _, pt_th = kp.from_taris((cl_th, t_res_th), v0_eV=10.5, imfp_A=imfp)
        arr_br, w_br, *_ = _run_korringa(cl_th, pt_th, 150.0, th, ph, imfp, "dense_lu", "cpu", "fp64", thermal_model="brouder", temp_k=300.0)
        arr_cd, w_cd, *_ = _run_korringa(cl_th, pt_th, 150.0, th, ph, imfp, "dense_lu", "cpu", "fp64", thermal_model="correlated_debye_edge", temp_k=300.0)
        rp_bc, r_bc = _compare_rp_r(th, arr_cd, arr_br) if (arr_cd is not None and arr_br is not None) else (float("nan"), float("nan"))
        mc_res = thermal_mc.run_mc_frozen_phonon(
            cl_th, [150.0], th, ph,
            mc_config=thermal_mc.MonteCarloThermalConfig(n_configs=8, seed=42),
            external_phases=pt_th,
        )
        mc_i = np.asarray(mc_res.intensity, dtype=np.float64).ravel() if hasattr(mc_res, "intensity") else np.asarray(mc_res.get("intensity", []), dtype=np.float64).ravel()
        rp_bm, r_bm = _compare_rp_r(th, mc_i, arr_br) if (mc_i.size == th.size and arr_br is not None) else (float("nan"), float("nan"))
        th_audit.update({
            "brouder_wall_ms": round(w_br, 2),
            "correlated_debye_wall_ms": round(w_cd, 2),
            "correlated_vs_brouder_rp": rp_bc,
            "correlated_vs_brouder_r": r_bc,
            "mc_8samples_vs_brouder_rp": rp_bm,
            "mc_8samples_vs_brouder_r": r_bm,
            "status": "ok",
        })
    except Exception as exc:
        msg_t = str(exc).replace(str(_REPO_ROOT), "<repo>").replace(str(Path.home()), "<user>")
        th_audit.update({"status": f"err:{type(exc).__name__}:{msg_t[:100]}"})
    (_OUT_DIR / "thermal_audit.json").write_text(json.dumps(th_audit, indent=2), encoding="utf-8")
    print(f"[Wave C] Thermal audit: {th_audit}", flush=True)

    # Save solver_scaling.json & CSV
    payload = {
        "generated_at": datetime.datetime.now().isoformat(),
        "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip(),
        "ek_eV": 150.0,
        "l_max": l_max,
        "imfp_A": imfp,
        "n_angles": int(th.size),
        "cuda_available": cuda_ok,
        "ht_batch": ht_batch,
        "rows": rows,
    }
    (_OUT_DIR / "solver_stress_35eV_and_fmm.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if rows:
        cols = list(rows[0].keys())
        with open(_OUT_DIR / "solver_stress_35eV_and_fmm.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in cols})

    _plot_scaling(rows, ht_batch, _OUT_DIR / "fig_solver_stress_35eV_and_fmm.png")
    print(f"\n[Wave C] Saved {len(rows)} stress rows to {_OUT_DIR / 'solver_stress_35eV_and_fmm.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
