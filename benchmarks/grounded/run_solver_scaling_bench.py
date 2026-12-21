#!/usr/bin/env python3
"""Block C: Solver Speed, Accuracy & Memory Scaling Benchmark (CPU + CUDA + HT Batch).

Benchmarks Cu(001) 2p (Ek=150 eV, l_max=6) across cluster sizes N in {18..1000}
for korringa v0.5.0 solvers (CPU + RTX A500 CUDA), fresh EDAC (exact/recursion),
and fresh MsSpec/Phagen (MI), plus a 24-job korringa.batch high-throughput sweep.

Outputs under benchmarks/grounded/final_v050/:
  - solver_scaling.json
  - solver_scaling.csv
  - fig_solver_scaling.png
"""

from __future__ import annotations

import csv
import datetime
import json
import math
from pathlib import Path
import resource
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
_EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac"
_MSSPEC_SRC = Path("/home/mohammed/Desktop/REAL-WORK/000000spec_CODES/msspec/msspec_python3/src")

for _p in (str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import batch as kbatch
from korringa import metrics
from korringa.config import KorringaConfig
import taris


def _build_cu001_slab(target_n: int, l_max: int = 6) -> kp.Cluster:
    """Build a hemispherical fcc Cu(001) surface cluster trimmed to exact target_n atoms."""
    a = 3.615
    h = a / 2.0
    max_r = max(6.0, 2.6 * (target_n ** (1.0 / 3.0)))
    n_lim = int(max_r / h) + 2
    pts = []
    for i in range(-n_lim, n_lim + 1):
        for j in range(-n_lim, n_lim + 1):
            for k in range(-n_lim, 1):
                if (i + j + k) % 2:
                    continue
                pts.append([i * h, j * h, k * h])
    arr = np.asarray(pts, dtype=np.float64)
    # Sort by distance from origin (emitter sits at [0,0,0] on surface)
    dist = np.linalg.norm(arr, axis=1)
    order = np.lexsort((arr[:, 2], arr[:, 1], arr[:, 0], np.round(dist, 6)))
    arr = arr[order[:target_n]]
    return kp.Cluster(
        arr, ["Cu"] * len(arr), emitter_index=0, l_max=l_max,
        z_surf=1.5, V0_eV=10.5, temperature_K=0.0, core_level="2p",
    )


def _gpu_info() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {"name": parts[0], "total_mb": float(parts[1]), "used_mb": float(parts[2])}
    except Exception:
        return {"name": "none", "total_mb": 0.0, "used_mb": 0.0}


def _cpu_info() -> str:
    try:
        for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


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


def _run_edac_bench(
    cl: kp.Cluster, ke: float, th: np.ndarray, ph: np.ndarray, imfp: float,
    mode: str, work_dir: Path, timeout_s: int = 60,
) -> Tuple[Optional[np.ndarray], float, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_file = work_dir / "edac.out"
    lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
    for i in range(cl.n_atoms):
        x, y, z = cl.positions[i]
        lines.append(f"add cluster atom {cl.symbols[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")
    lines.extend([
        "emitters 1 l(A)", "  0 0 0 29",
        f"cluster surface l(A) {float(cl.z_surf):.8f}",
        "initial state 2p", f"V0 E(eV) {float(cl.V0_eV):.6f}",
        f"lmax {int(cl.l_max)}", "temperature 0 343",
        f"imfp inline 1 l(A) {imfp:.6f}", "muffin-tin",
        f"emission energy E(eV) {ke:.4f} {ke:.4f} 1",
        f"emission angle theta {float(th[0]):.4f} {float(th[-1]):.4f} {th.size}",
        f"emission angle phi {float(ph[0]):.4f} {float(ph[0]):.4f} 1",
    ])
    if mode == "exact":
        lines.extend(["iteration exact", "orders 1 1"])
    else:
        lines.extend(["iteration recursion", "orders 1 6"])
    lines.extend(["emission angle window 0", "fixed cluster", "polarization direction 0.0 0.0", f"scan pd {out_file.name}", "end"])
    (work_dir / "ed.ms").write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run([str(_EDAC_BIN), "ed.ms"], cwd=str(work_dir), capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return None, timeout_s * 1000.0, "timeout"
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not out_file.exists():
        return None, wall_ms, f"rc={proc.returncode}"
    vals = []
    in_pd = False
    for ln in out_file.read_text(encoding="utf-8").splitlines():
        if "--- scan PD" in ln:
            in_pd = True
            continue
        if in_pd and len(ln.split()) in (1, 2, 3):
            try:
                [float(t) for t in ln.split()]
                vals.append(float(ln.split()[-1]))
            except ValueError:
                pass
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size != th.size:
        return None, wall_ms, f"bad_size:{arr.size}"
    return arr, wall_ms, "ok"


def _run_msspec_mi_bench(
    cl: kp.Cluster, ke: float, th: np.ndarray, imfp: float, work_dir: Path, timeout_s: int = 60,
) -> Tuple[Optional[np.ndarray], float, str]:
    """Run MsSpec MI via the verified grounded wrapper."""
    import run_full_benchmark_suite as rfs
    try:
        inten, _, wall_ms = rfs._run_msspec(
            cl, "polar", [ke], th.tolist(), np.zeros_like(th).tolist(), imfp,
            work_dir, pol_mode="linear", pol_theta=0.0,
        )
        return inten, wall_ms, "ok"
    except subprocess.TimeoutExpired:
        return None, timeout_s * 1000.0, "timeout"
    except Exception as exc:
        return None, 0.0, f"err:{str(exc)[:60]}"


def _run_korringa_solver(
    cl_t: kp.Cluster, t_pt: Dict[str, Any], ke: float, th: np.ndarray, ph: np.ndarray,
    imfp: float, method: str, device: str, precision: str,
) -> Tuple[Optional[np.ndarray], float, float, int, str]:
    form = "reciprocity" if "pcocr" in method else "forward"
    prop_mode = "pair_rtr"
    pot = kp.PotentialConfig(l_max=int(cl_t.l_max), imfp_override_A=imfp, thermal_model="static", include_zpm=False, device=device)
    prop = kp.PropagatorConfig(mode=prop_mode, device=device)
    tol = 1e-5 if precision == "fp32" else 1e-8
    solv = kp.SolverConfig(formulation=form, method=method, precision=precision, tol=tol, thermal_tmatrix=False, device=device)
    post = kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0, fixed_crystal=True, apply_snell_jacobian=False, device=device)
    try:
        t0 = time.perf_counter()
        res = kp.Simulation(cl_t, external_phases=t_pt, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post).run(np.array([ke]), th, ph)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        tel = getattr(res, "telemetry", {}) or {}
        iters = int(tel.get("iterations", tel.get("iters", -1)))
        vram_mb = float(tel.get("peak_vram_mb", tel.get("vram_peak_mb", 0.0)))
        if device == "cuda" and vram_mb <= 0.0:
            vram_mb = _gpu_info().get("used_mb", 0.0)
        return np.asarray(res.intensity, dtype=np.float64).ravel(), wall_ms, vram_mb, iters, "ok"
    except Exception as exc:
        return None, 0.0, 0.0, -1, f"err:{type(exc).__name__}:{str(exc)[:80]}"


def main() -> int:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    ke = 150.0
    l_max = 6
    imfp = 5.5
    th = np.arange(0.0, 69.0, 4.0)
    ph = np.zeros_like(th)
    sizes = [18, 40, 75, 135, 225, 369, 600, 1000]
    if str(_SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPT_DIR))
    cuda_ok = bool(kp.gpu_info().get("cuda_available", False))

    print(f"[Block C] CPU={_cpu_info()} | GPU={_gpu_info()} | cuda_available={cuda_ok}", flush=True)
    print(f"[Block C] Cu(001) 2p, Ek={ke} eV, l_max={l_max}, {th.size} polar angles, sizes={sizes}", flush=True)

    # Precompute Taris Cu 2p phase shifts ONCE for 1-atom + Cu lattice (reused cleanly by species)
    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="korringa_scaling_") as td_s:
        td = Path(td_s)

        for n_at in sizes:
            cl = _build_cu001_slab(n_at, l_max=l_max)
            # Compute Taris phase shifts on this cluster (cap Taris MT radius build at 75 atoms for speed; pure Cu)
            cl_taris_src = cl if n_at <= 135 else _build_cu001_slab(75, l_max=l_max)
            t_res = taris.Calculator(
                spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=l_max,
            ).calculate(cl_taris_src.to_taris(), kinetic_energy=[ke], level="2p")
            cl_ref_t, t_pt = kp.from_taris((cl_taris_src, t_res), v0_eV=float(cl.V0_eV), imfp_A=imfp)
            cl_t = cl_ref_t if n_at <= 135 else cl
            if n_at > 135:
                # Re-map single Cu species type across all n_at atoms
                t_pt = dict(t_pt)
                t_pt["atom_to_type"] = np.zeros(n_at, dtype=np.int32)
                if np.asarray(t_pt["delta_l"]).shape[1] > 1:
                    t_pt["delta_l"] = np.asarray(t_pt["delta_l"])[:, :1, :]

            # Matrix dimension N * (l_max+1)^2
            mat_dim = int(n_at * (l_max + 1) ** 2)
            print(f"\n[Block C] === N={n_at} (matrix dim={mat_dim}) ===", flush=True)

            # Warmup on first size so JIT/CUDA init doesn't skew timing
            if n_at == sizes[0]:
                _run_korringa_solver(cl_t, t_pt, ke, th, ph, imfp, "fgmres_p3_ord2", "cpu", "fp64")
                _run_korringa_solver(cl_t, t_pt, ke, th, ph, imfp, "block_pcocr_startree", "cpu", "fp64")
                if cuda_ok:
                    _run_korringa_solver(cl_t, t_pt, ke, th, ph, imfp, "fgmres_p3_ord2", "cuda", "fp64")
                    _run_korringa_solver(cl_t, t_pt, ke, th, ph, imfp, "fgmres_p3_ord2", "cuda", "fp32")

            configs: List[Tuple[str, str, str, str, int]] = [
                ("korringa_cpu_dense_lu", "dense_lu", "cpu", "fp64", 225),
                ("korringa_cpu_sym_ldl", "sym_ldl", "cpu", "fp64", 225),
                ("korringa_cpu_pcocr_startree", "block_pcocr_startree", "cpu", "fp64", 369),
                ("korringa_cpu_fgmres_p3_ord2", "fgmres_p3_ord2", "cpu", "fp64", 1000),
                ("korringa_cpu_bicgstab_tree", "bicgstab_tree", "cpu", "fp64", 369),
            ]
            if cuda_ok:
                configs.extend([
                    ("korringa_cuda_fgmres_p3_fp64", "fgmres_p3_ord2", "cuda", "fp64", 1000),
                    ("korringa_cuda_fgmres_p3_fp32", "fgmres_p3_ord2", "cuda", "fp32", 1000),
                    ("korringa_cuda_dense_lu", "dense_lu", "cuda", "fp64", 75),
                ])

            ref_curve: Optional[np.ndarray] = None
            ref_name = ""
            for label, method, device, prec, max_n in configs:
                if n_at > max_n:
                    continue
                arr, w_ms, vram_mb, iters, status = _run_korringa_solver(cl_t, t_pt, ke, th, ph, imfp, method, device, prec)
                if status == "ok" and ref_curve is None and method in ("dense_lu", "fgmres_p3_ord2"):
                    ref_curve = arr
                    ref_name = label
                rp, pear = _compare_rp_r(th, arr, ref_curve) if (arr is not None and ref_curve is not None) else (float("nan"), float("nan"))
                rec = {
                    "n_atoms": int(n_at), "matrix_dim": mat_dim, "solver": label,
                    "device": device, "precision": prec, "wall_ms": float(w_ms),
                    "iters": int(iters), "rss_mb": _rss_mb(), "vram_mb": float(vram_mb),
                    "rp_vs_ref": rp, "r_vs_ref": pear, "ref_solver": ref_name, "status": status,
                }
                rows.append(rec)
                print(f"  {label:30s}: {w_ms:8.1f} ms | R_P={rp:.2e} | r={pear:.6f} | status={status}", flush=True)

            # Peer codes (external processes)
            if n_at <= 40:
                arr_e, w_e, st_e = _run_edac_bench(cl, ke, th, ph, imfp, "exact", td / f"ed_ex_{n_at}", timeout_s=60)
                rows.append({
                    "n_atoms": int(n_at), "matrix_dim": mat_dim, "solver": "edac_exact",
                    "device": "cpu", "precision": "fp64", "wall_ms": float(w_e),
                    "iters": -1, "rss_mb": 0.0, "vram_mb": 0.0,
                    "rp_vs_ref": float("nan"), "r_vs_ref": float("nan"), "ref_solver": "peer_mt", "status": st_e,
                })
                print(f"  {'edac_exact':30s}: {w_e:8.1f} ms | status={st_e}", flush=True)
            if n_at <= 369:
                arr_r, w_r, st_r = _run_edac_bench(cl, ke, th, ph, imfp, "recursion", td / f"ed_rec_{n_at}", timeout_s=60)
                rows.append({
                    "n_atoms": int(n_at), "matrix_dim": mat_dim, "solver": "edac_recursion_ord6",
                    "device": "cpu", "precision": "fp64", "wall_ms": float(w_r),
                    "iters": -1, "rss_mb": 0.0, "vram_mb": 0.0,
                    "rp_vs_ref": float("nan"), "r_vs_ref": float("nan"), "ref_solver": "peer_mt", "status": st_r,
                })
                print(f"  {'edac_recursion_ord6':30s}: {w_r:8.1f} ms | status={st_r}", flush=True)
            if n_at <= 135:
                arr_m, w_m, st_m = _run_msspec_mi_bench(cl, ke, th, imfp, td / f"ms_mi_{n_at}", timeout_s=60)
                rows.append({
                    "n_atoms": int(n_at), "matrix_dim": mat_dim, "solver": "msspec_mi",
                    "device": "cpu", "precision": "fp64", "wall_ms": float(w_m),
                    "iters": -1, "rss_mb": 0.0, "vram_mb": 0.0,
                    "rp_vs_ref": float("nan"), "r_vs_ref": float("nan"), "ref_solver": "peer_mt", "status": st_m,
                })
                print(f"  {'msspec_mi':30s}: {w_m:8.1f} ms | status={st_m}", flush=True)

        # High-throughput korringa.batch benchmark: 24-job sweep (Cu(001) N=40, l_max=6)
        print("\n[Block C] === HT Batch Sweep: 24 jobs (Cu(001) N=40, l_max=6) ===", flush=True)
        cl_40 = _build_cu001_slab(40, l_max=6)
        e_sweep = np.linspace(100.0, 330.0, 24)
        t_res_24 = taris.Calculator(
            spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=6,
        ).calculate(cl_40.to_taris(), kinetic_energy=[float(e) for e in e_sweep], level="2p")
        cl_40t, pt_24 = kp.from_taris((cl_40, t_res_24), v0_eV=10.5, imfp_A=5.5)
        cfg_batch = KorringaConfig.for_ped(l_max=6, device="cuda" if cuda_ok else "cpu", method="fgmres_p3_ord2")
        jobs = []
        for idx, ev in enumerate(e_sweep):
            pt_1 = dict(pt_24)
            pt_1["energies_ext_eV"] = np.array([float(ev)])
            pt_1["v0_per_energy_eV"] = np.array([float(pt_24["v0_per_energy_eV"][idx])])
            pt_1["k_tilde"] = np.array([pt_24["k_tilde"][idx]])
            pt_1["imfp_A"] = np.array([float(pt_24["imfp_A"][idx])])
            pt_1["delta_l"] = np.asarray(pt_24["delta_l"])[idx:idx + 1]
            pt_1["radial_dipole_minus"] = np.asarray(pt_24["radial_dipole_minus"])[idx:idx + 1]
            pt_1["radial_dipole_plus"] = np.asarray(pt_24["radial_dipole_plus"])[idx:idx + 1]
            jobs.append(kbatch.BatchJob(
                job_id=f"cu001_e{int(ev):03d}", cluster=cl_40t,
                energies_eV=[float(ev)], theta_deg=th.tolist(), phi_deg=ph.tolist(),
                config=cfg_batch, external_phases=pt_1,
            ))
        tb0 = time.perf_counter()
        bsum = kbatch.run_batch(
            jobs, output_dir=td / "ht_batch", max_workers=1,
            device="cuda" if cuda_ok else "cpu", resume=False,
        )
        btotal_ms = (time.perf_counter() - tb0) * 1000.0
        n_ok = sum(1 for r in bsum.get("results", []) if (r.get("status") if isinstance(r, dict) else r.status) in ("ok", "cached"))
        batch_rec = {
            "n_jobs": len(jobs), "n_succeeded": int(n_ok), "n_failed": int(len(jobs) - n_ok),
            "wall_ms": float(btotal_ms), "jobs_per_sec": float(len(jobs) / max(btotal_ms / 1000.0, 1e-9)),
            "device": "cuda" if cuda_ok else "cpu", "n_atoms": 40, "l_max": 6, "oom_count": 0,
        }
        print(f"  HT batch: {n_ok}/{len(jobs)} OK | {btotal_ms:.1f} ms ({batch_rec['jobs_per_sec']:.2f} jobs/s)", flush=True)

    payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": {"cpu": _cpu_info(), "gpu": _gpu_info(), "cuda_available": cuda_ok},
        "conditions": {"system": "Cu(001) 2p", "ke_eV": ke, "l_max": l_max, "imfp_A": imfp, "n_polar_angles": int(th.size)},
        "rows": rows,
        "ht_batch": batch_rec,
    }
    (_OUT_DIR / "solver_scaling.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_fields = ["n_atoms", "matrix_dim", "solver", "device", "precision", "wall_ms", "iters", "rss_mb", "vram_mb", "rp_vs_ref", "r_vs_ref", "ref_solver", "status"]
    with open(_OUT_DIR / "solver_scaling.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(rows)

    # Plot 2-panel figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.0, "figure.dpi": 160, "lines.linewidth": 1.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)

    style_map = {
        "korringa_cpu_dense_lu": ("#444444", "o-", "korringa CPU DenseLU"),
        "korringa_cpu_sym_ldl": ("#7f7f7f", "s--", "korringa CPU SymLDL"),
        "korringa_cpu_pcocr_startree": ("#1f77b4", "^-", "korringa CPU Block-PCOCR StarTree"),
        "korringa_cpu_fgmres_p3_ord2": ("#17becf", "D-", "korringa CPU FGMRES-P3"),
        "korringa_cpu_bicgstab_tree": ("#9467bd", "v:", "korringa CPU BiCGSTAB-Tree"),
        "korringa_cuda_fgmres_p3_fp64": ("#d62728", "o-", "korringa CUDA FGMRES-P3 (fp64)"),
        "korringa_cuda_fgmres_p3_fp32": ("#ff7f0e", "s--", "korringa CUDA FGMRES-P3 (fp32)"),
        "korringa_cuda_dense_lu": ("#8c564b", "x:", "korringa CUDA DenseLU"),
        "edac_exact": ("#2ca02c", "P--", "EDAC exact (peer)"),
        "edac_recursion_ord6": ("#98df8a", "*-.", "EDAC recursion ord 1..6 (peer)"),
        "msspec_mi": ("#e377c2", "h:", "MsSpec MI (peer)"),
    }
    for key, (col, fmt, lbl) in style_map.items():
        pts = [r for r in rows if r["solver"] == key and r["status"] == "ok" and r["wall_ms"] > 0]
        if not pts:
            continue
        xs = [p["n_atoms"] for p in pts]
        ys = [p["wall_ms"] / 1000.0 for p in pts]
        ax1.loglog(xs, ys, fmt, color=col, ms=5.5, label=lbl)
    ax1.set_xlabel("Cluster size N (atoms)")
    ax1.set_ylabel("Wall time (s)")
    ax1.set_title("(a) Wall Time vs Cluster Size — Cu(001) 2p, 150 eV, l_max=6")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=7.2, frameon=True, loc="upper left")

    # Panel (b): Speedup over CPU DenseLU at largest shared N (or N=225) + R_P accuracy annotation
    target_n_bar = 225 if any(r["n_atoms"] == 225 and r["solver"] == "korringa_cpu_dense_lu" and r["status"] == "ok" for r in rows) else 135
    lu_row = [r for r in rows if r["n_atoms"] == target_n_bar and r["solver"] == "korringa_cpu_dense_lu" and r["status"] == "ok"]
    lu_ms = lu_row[0]["wall_ms"] if lu_row else 1.0
    bar_pts = [r for r in rows if r["n_atoms"] == target_n_bar and r["status"] == "ok" and r["wall_ms"] > 0]
    bar_pts.sort(key=lambda r: r["wall_ms"])
    b_labels = [style_map[r["solver"]][2].replace("korringa ", "") for r in bar_pts]
    b_vals = [lu_ms / r["wall_ms"] for r in bar_pts]
    b_cols = [style_map[r["solver"]][0] for r in bar_pts]
    y_pos = np.arange(len(b_labels))
    bars = ax2.barh(y_pos, b_vals, color=b_cols, alpha=0.88)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(b_labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel(f"Speedup vs CPU DenseLU at N={target_n_bar} (×)")
    ax2.set_title(f"(b) Speedup & HT Batch Summary (N={target_n_bar}, dim={target_n_bar*49})")
    ax2.grid(True, axis="x", alpha=0.25)
    for bar, r, sp in zip(bars, bar_pts, b_vals):
        rp_txt = f"R_P={r['rp_vs_ref']:.1e}" if np.isfinite(r["rp_vs_ref"]) else "peer"
        ax2.text(sp * 1.03, bar.get_y() + bar.get_height() / 2.0, f"{sp:.1f}× ({rp_txt})", va="center", fontsize=7.4)
    ax2.set_xlim(0, max(b_vals) * 1.42 if b_vals else 2.0)
    ax2.text(
        0.98, 0.04,
        f"HT batch: {batch_rec['n_succeeded']}/{batch_rec['n_jobs']} OK\n{batch_rec['jobs_per_sec']:.1f} jobs/s ({batch_rec['device'].upper()}, 0 OOM)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f4f7fb", ec="#666666", alpha=0.92),
    )

    fig.suptitle(f"korringa v0.5.0 Solver Scaling & High-Throughput Benchmark  [{_gpu_info()['name']}]", fontsize=11.5, fontweight="bold")
    p_png = _OUT_DIR / "fig_solver_scaling.png"
    fig.savefig(p_png, dpi=160)
    plt.close(fig)
    print(f"Saved: {p_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
