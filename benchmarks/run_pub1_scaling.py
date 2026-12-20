#!/usr/bin/env python3
"""Phase 3 / Publication 1 scaling, HT batch, ML adjoint & descriptor benchmarks
on korringa v0.4.0 (RTX A500 3772.75 MiB + Intel i7-13700H).

Outputs:
  - korringa/benchmarks/data/pub1_scaling.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import resource
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_BENCH_DIR = Path(__file__).resolve().parent
_KORRINGA_ROOT = _BENCH_DIR.parent
_KORRINGA_PY = _KORRINGA_ROOT / "python"
for _p in (str(_KORRINGA_PY), str(_KORRINGA_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import thresholds
import korringa as kp
import korringa.batch as kb
import korringa.descriptors as kd
from korringa import metrics


def _rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _gpu_snapshot() -> Dict[str, Any]:
    try:
        info = kp.gpu_info()
        return {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in info.items()}
    except Exception as exc:
        return {"cuda_available": False, "error": str(exc)}


def _safe_float(val: Any, ndigits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, ndigits) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_sci(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return float(f"{f:.4e}") if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _telemetry(res: Any, name: str, default: Any = None) -> Any:
    val = getattr(res, name, None)
    if val is not None:
        return val
    timings = getattr(res, "timings", None) or []
    if timings and isinstance(timings[0], dict):
        return timings[0].get(name, default)
    return default


def _build_cu111_exact(radius: float, depth: float, l_max: int, core_level: str = "2p") -> kp.Cluster:
    cl = kp.cu_111(
        radius=float(radius),
        depth=float(depth),
        emitter_depth_layers=1,
        l_max=int(l_max),
        core_level=core_level,
    )
    cl.temperature_K = 300.0
    cl.V0_eV = 10.0
    return cl


def _build_cu111_near(target_atoms: int, l_max: int, core_level: str = "2p") -> kp.Cluster:
    best_cl: Optional[kp.Cluster] = None
    best_diff = 10**9
    for r in np.linspace(3.5, 10.0, 66):
        cl = _build_cu111_exact(float(r), float(min(r * 0.78, 8.5)), l_max=l_max, core_level=core_level)
        diff = abs(cl.n_atoms - target_atoms)
        if diff < best_diff:
            best_diff = diff
            best_cl = cl
        if diff <= 1:
            break
    assert best_cl is not None
    return best_cl


def _measure_cold_cuda_init() -> Dict[str, Any]:
    g_before = _gpu_snapshot()
    cuda_avail = bool(g_before.get("cuda_available", False))
    if not cuda_avail:
        return {"cuda_available": False, "cuda_init_ms": 0.0, "gpu_before": g_before}
    t0 = time.perf_counter()
    warmup_cl = kp.Cluster.dimer(bond_vec=(0.0, 0.0, 2.55), emitter="Cu", l_max=2)
    _ = kp.polar_scan(
        warmup_cl,
        ke_eV=150.0,
        theta_deg=np.array([0.0, 30.0, 60.0], dtype=np.float64),
        phi_deg=0.0,
        solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", device="cuda"),
        propagator_config=kp.PropagatorConfig(mode="pair_rtr"),
    )
    init_ms = 1000.0 * (time.perf_counter() - t0)
    g_after = _gpu_snapshot()
    return {
        "cuda_available": True,
        "cuda_init_ms": round(init_ms, 3),
        "gpu_before": g_before,
        "gpu_after": g_after,
    }


def _safe_rp_nrmse(theta: np.ndarray, calc: np.ndarray, ref: Optional[np.ndarray]) -> Tuple[Optional[float], Optional[float]]:
    if ref is None or calc.size != ref.size or not np.all(np.isfinite(calc)) or not np.all(np.isfinite(ref)):
        return None, None
    try:
        rp = float(metrics.pendry_rp(theta, calc, ref, vi=10.0, axis="angle"))
        err = float(metrics.nrmse(calc, ref))
        return _safe_sci(rp), _safe_sci(err)
    except Exception:
        return None, None


def _run_single_scaling_point(
    cl: kp.Cluster,
    ke_eV: float,
    theta_deg: np.ndarray,
    label: str,
    solv: kp.SolverConfig,
    prop: kp.PropagatorConfig,
    fmm_cfg: Optional[kp.FmmConfig],
    b_vram_mib: float,
    est_vram_mib: float,
    ext_phases: Any,
    ref_i: Optional[np.ndarray],
    ref_solver: Optional[str],
    warmup: bool = True,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    n_atoms = int(cl.n_atoms)
    n_dof = int(n_atoms * (cl.l_max + 1) ** 2)
    row: Dict[str, Any] = {
        "label": label,
        "n_atoms": n_atoms,
        "l_max": int(cl.l_max),
        "N_dof": n_dof,
        "ke_eV": float(ke_eV),
        "method": solv.method,
        "propagator": prop.mode,
        "device": solv.device,
        "precision": solv.precision,
        "est_vram_mib": _safe_float(est_vram_mib, 2),
        "b_vram_mib": _safe_float(b_vram_mib, 2),
        "status": "ok",
        "wall_ms": None,
        "total_ms": None,
        "solve_ms": None,
        "preconditioner_ms": None,
        "n_iters": None,
        "device_used": None,
        "precision_used": None,
        "fallback_reason": None,
        "gpu_vram_mib": None,
        "gpu_vram_used_after_mib": None,
        "host_rss_mib": None,
        "R_P_vs_ref": None,
        "nrmse_vs_ref": None,
        "ref_solver": ref_solver,
        "error": None,
    }

    if solv.device == "cuda" and est_vram_mib > b_vram_mib:
        row["status"] = "skipped_vram_budget"
        row["error"] = f"est_vram={est_vram_mib:.1f} MiB > B_vram={b_vram_mib:.1f} MiB"
        return row, None

    try:
        kwargs: Dict[str, Any] = {
            "ke_eV": float(ke_eV),
            "theta_deg": theta_deg,
            "phi_deg": 0.0,
            "solver_config": solv,
            "propagator_config": prop,
            "external_phases": ext_phases,
        }
        if fmm_cfg is not None:
            kwargs["fmm_config"] = fmm_cfg

        if warmup and n_dof <= 12000:
            _ = kp.polar_scan(cl, **kwargs)

        t0 = time.perf_counter()
        res = kp.polar_scan(cl, **kwargs)
        wall_ms = 1000.0 * (time.perf_counter() - t0)

        g_now = _gpu_snapshot()
        calc_i = np.asarray(res.intensity, dtype=np.float64).ravel()
        rp, err = _safe_rp_nrmse(theta_deg, calc_i, ref_i)

        row["wall_ms"] = _safe_float(wall_ms, 3)
        row["total_ms"] = _safe_float(_telemetry(res, "total_ms"), 3)
        row["solve_ms"] = _safe_float(_telemetry(res, "solve_ms"), 3)
        row["preconditioner_ms"] = _safe_float(_telemetry(res, "preconditioner_ms"), 3)
        ni = _telemetry(res, "n_iters")
        row["n_iters"] = int(ni) if ni is not None else None
        row["device_used"] = str(_telemetry(res, "device_used", "unknown"))
        row["precision_used"] = str(_telemetry(res, "precision_used", "unknown"))
        row["fallback_reason"] = str(_telemetry(res, "fallback_reason", ""))
        row["gpu_vram_mib"] = _safe_float(_telemetry(res, "gpu_vram_mib"), 2)
        row["gpu_vram_used_after_mib"] = _safe_float(g_now.get("vram_used_mib"), 2)
        row["host_rss_mib"] = _safe_float(_rss_mib(), 2)
        row["R_P_vs_ref"] = rp
        row["nrmse_vs_ref"] = err
        return row, calc_i
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row, None
    finally:
        gc.collect()


def run_cluster_scaling(b_vram_mib: float, cuda_avail: bool) -> Dict[str, Any]:
    """Cu(111) cluster-size sweep comparing DenseLU, SymLDL, PairRTR, and FMM (CPU & CUDA)."""
    ke_eV = 150.0
    l_max = 3
    theta_deg = np.linspace(0.0, 75.0, 31, dtype=np.float64)

    # Radii spanning ~25 atoms up to ~3300+ atoms (Cu(111), l_max=3 => 16 channels/atom)
    specs = [
        (5.2, 4.0),    # ~25-31 atoms
        (7.0, 5.2),    # ~85 atoms
        (9.0, 6.8),    # ~163 atoms
        (11.5, 8.6),   # ~335 atoms
        (14.0, 10.5),  # ~569 atoms
        (17.5, 13.1),  # ~1037 atoms
        (21.0, 14.0),  # ~1592 atoms
        (25.0, 14.0),  # ~2279 atoms
        (30.0, 14.0),  # ~3290+ atoms
    ]

    # Precompute single-site Cu phases once (shared across all Cu(111) sizes -> fast & consistent!)
    cl_seed = _build_cu111_exact(5.2, 4.0, l_max=l_max, core_level="2p")
    pot_cfg = kp.PotentialConfig(l_max=l_max)
    pot_data = kp.compute_potential(cl_seed, potential_config=pot_cfg)
    ext_phases = kp.compute_phase_shifts(cl_seed, pot_data, np.array([ke_eV]), potential_config=pot_cfg)

    rows: List[Dict[str, Any]] = []
    fmm_cfg_cpu = kp.FmmConfig(leaf_max_atoms=48, multipole_order=10, mac_theta=0.55, imfp_prune_tau=1e-5, device="cpu")
    fmm_cfg_gpu = kp.FmmConfig(leaf_max_atoms=48, multipole_order=10, mac_theta=0.55, imfp_prune_tau=1e-5, device="cuda")

    for r_A, d_A in specs:
        cl = _build_cu111_exact(r_A, d_A, l_max=l_max, core_level="2p")
        n_atoms = cl.n_atoms
        n_dof = n_atoms * (l_max + 1) ** 2
        print(f"  [scaling] r={r_A:.1f} A, d={d_A:.1f} A -> n_atoms={n_atoms}, N_dof={n_dof}", flush=True)

        ref_i: Optional[np.ndarray] = None
        ref_solver: Optional[str] = None

        # Choose reference for this cluster size
        if n_dof <= 1600:
            est = kb.estimate_job_vram_mib(n_atoms, l_max, "fp64")
            row, calc = _run_single_scaling_point(
                cl, ke_eV, theta_deg, "DenseLU_FP64_CPU",
                kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu", precision="fp64"),
                kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                None, b_vram_mib, est, ext_phases, None, None, warmup=True,
            )
            row["R_P_vs_ref"] = 0.0 if row["status"] == "ok" else None
            row["nrmse_vs_ref"] = 0.0 if row["status"] == "ok" else None
            row["ref_solver"] = "self"
            rows.append(row)
            if calc is not None:
                ref_i = calc
                ref_solver = "DenseLU_FP64_CPU"

        if cuda_avail and n_dof <= 5600:
            est64 = kb.estimate_job_vram_mib(n_atoms, l_max, "fp64")
            row, calc = _run_single_scaling_point(
                cl, ke_eV, theta_deg, "DenseLU_FP64_CUDA",
                kp.SolverConfig(formulation="forward", method="dense_lu", device="cuda", precision="fp64"),
                kp.PropagatorConfig(mode="pair_rtr", device="cuda"),
                None, b_vram_mib, est64, ext_phases, ref_i, ref_solver, warmup=True,
            )
            rows.append(row)
            if ref_i is None and calc is not None:
                ref_i = calc
                ref_solver = "DenseLU_FP64_CUDA"
                row["R_P_vs_ref"] = 0.0
                row["nrmse_vs_ref"] = 0.0
                row["ref_solver"] = "self"

        if cuda_avail and n_dof <= 9200:
            est32 = kb.estimate_job_vram_mib(n_atoms, l_max, "fp32")
            row, calc = _run_single_scaling_point(
                cl, ke_eV, theta_deg, "DenseLU_FP32_CUDA",
                kp.SolverConfig(formulation="forward", method="dense_lu", device="cuda", precision="fp32"),
                kp.PropagatorConfig(mode="pair_rtr", device="cuda"),
                None, b_vram_mib, est32, ext_phases, ref_i, ref_solver, warmup=True,
            )
            rows.append(row)
            if ref_i is None and calc is not None:
                ref_i = calc
                ref_solver = "DenseLU_FP32_CUDA"
                row["R_P_vs_ref"] = 0.0
                row["nrmse_vs_ref"] = 0.0
                row["ref_solver"] = "self"

        if n_dof <= 1600:
            row, _ = _run_single_scaling_point(
                cl, ke_eV, theta_deg, "SymLDL_CPU",
                kp.SolverConfig(formulation="forward", method="sym_ldl", device="cpu"),
                kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                None, b_vram_mib, 0.0, ext_phases, ref_i, ref_solver, warmup=True,
            )
            rows.append(row)

        if cuda_avail and n_dof <= 5600:
            est_sym = kb.estimate_job_vram_mib(n_atoms, l_max, "fp32")
            row, _ = _run_single_scaling_point(
                cl, ke_eV, theta_deg, "SymLDL_CUDA",
                kp.SolverConfig(formulation="forward", method="sym_ldl", device="cuda"),
                kp.PropagatorConfig(mode="pair_rtr", device="cuda"),
                None, b_vram_mib, est_sym, ext_phases, ref_i, ref_solver, warmup=True,
            )
            rows.append(row)

        # PairRTR + FGMRES_P3_Ord2 (CPU up to ~569 atoms / N=9104)
        if n_dof <= 9200:
            row, calc = _run_single_scaling_point(
                cl, ke_eV, theta_deg, "PairRTR_FGMRES_P3_CPU",
                kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", device="cpu", tol=1e-5),
                kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                None, b_vram_mib, 0.0, ext_phases, ref_i, ref_solver, warmup=(n_dof <= 5500),
            )
            rows.append(row)
            if ref_i is None and calc is not None:
                ref_i = calc
                ref_solver = "PairRTR_FGMRES_P3_CPU"
                row["R_P_vs_ref"] = 0.0
                row["nrmse_vs_ref"] = 0.0
                row["ref_solver"] = "self"

        # PairRTR + FGMRES_P3_Ord2 (CUDA up to ~1600 atoms / N=25472 if VRAM allows)
        if cuda_avail and n_dof <= 26000:
            # Conservative PairRTR GMRES estimate (no dense n x n LU matrix)
            est_pair = kb.estimate_job_vram_mib(n_atoms, l_max, "fgmres_p3_ord2")
            # PairRTR is matrix-free on blocks, so keep explicit cap lower than dense LU
            est_pair_actual = min(est_pair, 380.0 + 0.008 * n_dof)
            row, calc = _run_single_scaling_point(
                cl, ke_eV, theta_deg, "PairRTR_FGMRES_P3_CUDA",
                kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", device="cuda", tol=1e-5),
                kp.PropagatorConfig(mode="pair_rtr", device="cuda"),
                None, b_vram_mib, est_pair_actual, ext_phases, ref_i, ref_solver, warmup=(n_dof <= 10000),
            )
            rows.append(row)
            if ref_i is None and calc is not None:
                ref_i = calc
                ref_solver = "PairRTR_FGMRES_P3_CUDA"
                row["R_P_vs_ref"] = 0.0
                row["nrmse_vs_ref"] = 0.0
                row["ref_solver"] = "self"

        # FMM + FGMRES_P3_Ord2 (CPU up to ~1592 atoms)
        if n_dof <= 26000:
            row, calc = _run_single_scaling_point(
                cl, ke_eV, theta_deg, "FMM_FGMRES_P3_CPU",
                kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", device="cpu", tol=1e-5),
                kp.PropagatorConfig(mode="fmm", device="cpu"),
                fmm_cfg_cpu, b_vram_mib, 0.0, ext_phases, ref_i, ref_solver, warmup=(n_dof <= 5500),
            )
            rows.append(row)
            if ref_i is None and calc is not None:
                ref_i = calc
                ref_solver = "FMM_FGMRES_P3_CPU"
                row["R_P_vs_ref"] = 0.0
                row["nrmse_vs_ref"] = 0.0
                row["ref_solver"] = "self"

        # FMM + FGMRES_P3_Ord2 (CUDA all the way up to ~3300+ atoms)
        if cuda_avail:
            est_fmm = 380.0 + 0.005 * n_dof
            row, calc = _run_single_scaling_point(
                cl, ke_eV, theta_deg, "FMM_FGMRES_P3_CUDA",
                kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", device="cuda", tol=1e-5),
                kp.PropagatorConfig(mode="fmm", device="cuda"),
                fmm_cfg_gpu, b_vram_mib, est_fmm, ext_phases, ref_i, ref_solver, warmup=(n_dof <= 10000),
            )
            rows.append(row)

    # Also test a ~4500-atom FMM CUDA point explicitly if previous ~3300 fit comfortably
    last_fmm_ok = any(r["label"] == "FMM_FGMRES_P3_CUDA" and r["status"] == "ok" and r["n_atoms"] >= 2000 for r in rows)
    if cuda_avail and last_fmm_ok:
        cl_xl = _build_cu111_exact(35.0, 14.0, l_max=l_max, core_level="2p")
        n_dof_xl = cl_xl.n_atoms * (l_max + 1) ** 2
        print(f"  [scaling] XL FMM probe: r=35.0 A, d=14.0 A -> n_atoms={cl_xl.n_atoms}, N_dof={n_dof_xl}", flush=True)
        row_xl, _ = _run_single_scaling_point(
            cl_xl, ke_eV, theta_deg, "FMM_FGMRES_P3_CUDA",
            kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", device="cuda", tol=1e-5),
            kp.PropagatorConfig(mode="fmm", device="cuda"),
            fmm_cfg_gpu, b_vram_mib, 380.0 + 0.005 * n_dof_xl, ext_phases, None, None, warmup=False,
        )
        rows.append(row_xl)

    return {
        "system": "Cu(111)",
        "core_level": "2p",
        "ke_eV": ke_eV,
        "l_max": l_max,
        "n_angles": int(theta_deg.size),
        "rows": rows,
    }


def run_batch_throughput(cuda_avail: bool) -> Dict[str, Any]:
    """Run 16 realistic Cu(111)/Ag(111) polar/energy jobs at max_workers=1,2,4 + resume."""
    cu_s = _build_cu111_near(45, l_max=5, core_level="2p")
    cu_m = _build_cu111_near(95, l_max=5, core_level="2p")
    ag_s = kp.ag_111(radius=6.5, depth=5.0, emitter_depth_layers=1, l_max=5, core_level="3d")
    ag_m = kp.ag_111(radius=8.5, depth=6.5, emitter_depth_layers=1, l_max=5, core_level="3d")
    for cl in (ag_s, ag_m):
        cl.temperature_K = 300.0
        cl.V0_eV = 10.0

    theta_polar = np.linspace(0.0, 70.0, 36, dtype=np.float64)
    phi_zero = np.zeros_like(theta_polar)
    cfg = kp.KorringaConfig(
        solver=kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", device="auto" if cuda_avail else "cpu", tol=1e-5),
        propagator=kp.PropagatorConfig(mode="pair_rtr"),
    )

    jobs: List[kb.BatchJob] = []
    specs = [
        ("cu_s_p120", cu_s, [120.0], theta_polar, phi_zero, None),
        ("cu_s_p150", cu_s, [150.0], theta_polar, phi_zero, None),
        ("cu_s_p180", cu_s, [180.0], theta_polar, phi_zero, None),
        ("cu_s_e5",   cu_s, [100.0, 125.0, 150.0, 175.0, 200.0], [0.0], [0.0], None),
        ("cu_m_p120", cu_m, [120.0], theta_polar, phi_zero, None),
        ("cu_m_p150", cu_m, [150.0], theta_polar, phi_zero, None),
        ("cu_m_p180", cu_m, [180.0], theta_polar, phi_zero, None),
        ("cu_m_e5",   cu_m, [100.0, 125.0, 150.0, 175.0, 200.0], [0.0], [0.0], None),
        ("ag_s_p120", ag_s, [120.0], theta_polar, phi_zero, None),
        ("ag_s_p150", ag_s, [150.0], theta_polar, phi_zero, None),
        ("ag_s_p180", ag_s, [180.0], theta_polar, phi_zero, None),
        ("ag_s_e5",   ag_s, [100.0, 125.0, 150.0, 175.0, 200.0], [0.0], [0.0], None),
        ("ag_m_p120", ag_m, [120.0], theta_polar, phi_zero, None),
        ("ag_m_p150", ag_m, [150.0], theta_polar, phi_zero, None),
        ("ag_m_p180", ag_m, [180.0], theta_polar, phi_zero, None),
        ("ag_m_e5",   ag_m, [100.0, 125.0, 150.0, 175.0, 200.0], [0.0], [0.0], None),
    ]
    for jid, cl, es, th, ph, _ext in specs:
        jobs.append(kb.BatchJob(
            job_id=jid,
            cluster=cl,
            energies_eV=es,
            theta_deg=th,
            phi_deg=ph,
            config=cfg,
            external_phases=None,  # keep jobs pickle-safe for spawn workers
            metadata={"system": jid.split("_")[0], "n_atoms": cl.n_atoms},
        ))

    runs: List[Dict[str, Any]] = []
    wall_w1: Optional[float] = None
    last_w4_wall: Optional[float] = None
    resume_run: Optional[Dict[str, Any]] = None

    with tempfile.TemporaryDirectory(prefix="korringa_pub1_batch_") as tmp_root:
        for workers in (1, 2, 4):
            out_dir = Path(tmp_root) / f"w{workers}"
            print(f"  [batch] max_workers={workers}, n_jobs={len(jobs)}", flush=True)
            t0 = time.perf_counter()
            summary = kb.run_batch(
                jobs,
                output_dir=out_dir,
                max_workers=workers,
                device="auto" if cuda_avail else "cpu",
                resume=False,
            )
            wall_s = time.perf_counter() - t0
            results = summary.get("results", [])
            def _field(obj: Any, name: str, default: Any = None) -> Any:
                return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)
            oom_count = sum(1 for r in results if _field(r, "error") and "oom" in str(_field(r, "error")).lower())
            dev_counts: Dict[str, int] = {}
            for r in results:
                d = str(_field(r, "device_used", "unknown"))
                dev_counts[d] = dev_counts.get(d, 0) + 1
            if workers == 1:
                wall_w1 = wall_s
            entry = {
                "max_workers": workers,
                "resume": False,
                "n_jobs": len(jobs),
                "wall_s": round(wall_s, 4),
                "throughput_jobs_per_s": round(len(jobs) / wall_s, 4) if wall_s > 0 else 0.0,
                "n_ok": int(summary.get("n_ok", 0)),
                "n_cached": int(summary.get("n_cached", 0)),
                "n_error": int(summary.get("n_error", 0)),
                "oom_count": oom_count,
                "speedup_vs_w1": round(wall_w1 / wall_s, 3) if (wall_w1 and wall_s > 0) else 1.0,
                "b_vram_mib": _safe_float(summary.get("b_vram_mib"), 2),
                "threads_per_worker": int(summary.get("threads_per_worker", 0)),
                "device_breakdown": dev_counts,
            }
            runs.append(entry)
            if workers == 4:
                last_w4_wall = wall_s
                # Resume run against the exact same output_dir
                t1 = time.perf_counter()
                rs = kb.run_batch(
                    jobs,
                    output_dir=out_dir,
                    max_workers=4,
                    device="auto" if cuda_avail else "cpu",
                    resume=True,
                )
                r_wall_s = time.perf_counter() - t1
                resume_run = {
                    "max_workers": 4,
                    "resume": True,
                    "n_jobs": len(jobs),
                    "wall_s": round(r_wall_s, 4),
                    "throughput_jobs_per_s": round(len(jobs) / r_wall_s, 4) if r_wall_s > 0 else 0.0,
                    "n_ok": int(rs.get("n_ok", 0)),
                    "n_cached": int(rs.get("n_cached", 0)),
                    "n_error": int(rs.get("n_error", 0)),
                    "resume_speedup_vs_cold_w4": round(last_w4_wall / r_wall_s, 2) if r_wall_s > 0 else 0.0,
                }

    return {
        "n_jobs": len(jobs),
        "cluster_sizes": {
            "cu_s": cu_s.n_atoms,
            "cu_m": cu_m.n_atoms,
            "ag_s": ag_s.n_atoms,
            "ag_m": ag_m.n_atoms,
        },
        "l_max": 5,
        "runs": runs,
        "resume_test": resume_run,
    }


def run_ml_adjoint_bench(cuda_avail: bool) -> Dict[str, Any]:
    """Measure korringa.ml.torch forward, implicit C++ adjoint backward, and central FD accuracy."""
    try:
        import torch
        from korringa.ml.torch import predict_ped_torch
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    l_max = 2
    ke_eV = 150.0
    energies = [ke_eV]
    theta = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0], dtype=np.float64)
    phi = np.zeros_like(theta)
    eps = 1e-4

    pot_cfg = kp.PotentialConfig(l_max=l_max)
    solv_cfg = kp.SolverConfig(
        formulation="forward",
        method="fgmres_p3_ord2",
        device="cpu",
        tol=1e-9,
        max_iters=300,
    )
    prop_cfg = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
    post_cfg = kp.PostConfig(pol_mode="fixed_linear", light_theta_deg=54.7356)

    cl_seed = _build_cu111_near(15, l_max=l_max)
    pot_data = kp.compute_potential(cl_seed, potential_config=pot_cfg)
    ext_phases = kp.compute_phase_shifts(cl_seed, pot_data, np.array(energies), potential_config=pot_cfg)
    tmat = kp.compute_tmatrix(ext_phases, cl_seed, temperature_K=float(cl_seed.temperature_K), thermal_enabled=True, potential_config=pot_cfg)

    rows: List[Dict[str, Any]] = []
    for target_n in (15, 45, 90):
        cl = _build_cu111_near(target_n, l_max=l_max)
        n_atoms = cl.n_atoms
        print(f"  [ml.torch] target={target_n} -> n_atoms={n_atoms}, l_max={l_max}", flush=True)

        pos0 = torch.tensor(cl.positions, dtype=torch.float64, requires_grad=True)
        # Target spectrum = slightly perturbed simulation for nontrivial gradient
        with torch.no_grad():
            pos_tgt = pos0.clone()
            pos_tgt[min(1, n_atoms - 1), 2] += 0.05
            y_tgt = predict_ped_torch(
                pos_tgt, cl, energies, theta, phi,
                potential_config=pot_cfg, solver_config=solv_cfg,
                propagator_config=prop_cfg, post_config=post_cfg,
                external_phases=ext_phases, tmat=tmat,
            ).detach()
            y_scale = float(torch.mean(torch.abs(y_tgt)).clamp_min(1e-30).item())

        # Warmup forward + backward
        y_w = predict_ped_torch(
            pos0, cl, energies, theta, phi,
            potential_config=pot_cfg, solver_config=solv_cfg,
            propagator_config=prop_cfg, post_config=post_cfg,
            external_phases=ext_phases, tmat=tmat,
        )
        loss_w = torch.mean(((y_w - y_tgt) / y_scale) ** 2)
        loss_w.backward()

        # Timed forward + backward (median of 3)
        fwd_times: List[float] = []
        bwd_times: List[float] = []
        grad_adj: Optional[np.ndarray] = None
        for _ in range(3):
            pos = torch.tensor(cl.positions, dtype=torch.float64, requires_grad=True)
            t0 = time.perf_counter()
            y = predict_ped_torch(
                pos, cl, energies, theta, phi,
                potential_config=pot_cfg, solver_config=solv_cfg,
                propagator_config=prop_cfg, post_config=post_cfg,
                external_phases=ext_phases, tmat=tmat,
            )
            loss = torch.mean(((y - y_tgt) / y_scale) ** 2)
            t1 = time.perf_counter()
            loss.backward()
            t2 = time.perf_counter()
            fwd_times.append(1000.0 * (t1 - t0))
            bwd_times.append(1000.0 * (t2 - t1))
            if pos.grad is not None:
                grad_adj = pos.grad.detach().numpy().copy()

        assert grad_adj is not None
        fwd_ms = float(np.median(fwd_times))
        bwd_ms = float(np.median(bwd_times))

        # Central FD: all atoms on smallest cluster, 6 representative atoms on larger clusters
        if n_atoms <= 20:
            atom_indices = list(range(n_atoms))
        else:
            dists = np.linalg.norm(cl.positions - cl.positions[cl.emitter_index], axis=1)
            order = np.argsort(dists)
            atom_indices = [int(order[0]), int(order[1]), int(order[2]), int(order[min(5, n_atoms - 1)]), int(order[n_atoms // 2]), int(order[-1])]
            atom_indices = sorted(set(atom_indices))

        fd_vals = []
        adj_vals = []
        t_fd0 = time.perf_counter()
        with torch.no_grad():
            for ia in atom_indices:
                for ax in range(3):
                    p_plus = cl.positions.copy()
                    p_plus[ia, ax] += eps
                    p_minus = cl.positions.copy()
                    p_minus[ia, ax] -= eps
                    yp = predict_ped_torch(
                        torch.tensor(p_plus, dtype=torch.float64), cl, energies, theta, phi,
                        potential_config=pot_cfg, solver_config=solv_cfg,
                        propagator_config=prop_cfg, post_config=post_cfg,
                        external_phases=ext_phases, tmat=tmat,
                    )
                    ym = predict_ped_torch(
                        torch.tensor(p_minus, dtype=torch.float64), cl, energies, theta, phi,
                        potential_config=pot_cfg, solver_config=solv_cfg,
                        propagator_config=prop_cfg, post_config=post_cfg,
                        external_phases=ext_phases, tmat=tmat,
                    )
                    lp = float(torch.mean(((yp - y_tgt) / y_scale) ** 2).item())
                    lm = float(torch.mean(((ym - y_tgt) / y_scale) ** 2).item())
                    fd_vals.append((lp - lm) / (2.0 * eps))
                    adj_vals.append(float(grad_adj[ia, ax]))
        measured_fd_ms = 1000.0 * (time.perf_counter() - t_fd0)
        n_dofs_checked = len(fd_vals)
        full_dofs = 3 * n_atoms
        extrap_full_fd_ms = measured_fd_ms * (full_dofs / max(1, n_dofs_checked))

        g_fd = np.array(fd_vals, dtype=np.float64)
        g_ad = np.array(adj_vals, dtype=np.float64)
        diff = g_ad - g_fd
        denom = max(float(np.linalg.norm(g_fd)), 1e-30)
        rel_err = float(np.linalg.norm(diff) / denom)
        max_abs_err = float(np.max(np.abs(diff)))
        norm_prod = float(np.linalg.norm(g_ad) * np.linalg.norm(g_fd))
        cos_sim = float(np.dot(g_ad, g_fd) / norm_prod) if norm_prod > 1e-30 else 1.0

        rows.append({
            "n_atoms": n_atoms,
            "l_max": l_max,
            "N_dof": int(n_atoms * (l_max + 1) ** 2),
            "forward_ms": round(fwd_ms, 3),
            "backward_ms": round(bwd_ms, 3),
            "fwd_plus_bwd_ms": round(fwd_ms + bwd_ms, 3),
            "n_dofs_checked": n_dofs_checked,
            "total_pos_dofs": full_dofs,
            "all_atoms_checked": (len(atom_indices) == n_atoms),
            "measured_fd_ms": round(measured_fd_ms, 3),
            "extrapolated_full_fd_ms": round(extrap_full_fd_ms, 3),
            "speedup_adjoint_vs_full_fd": round(extrap_full_fd_ms / max(bwd_ms, 1e-6), 2),
            "rel_err": _safe_sci(rel_err),
            "max_abs_err": _safe_sci(max_abs_err),
            "cos_sim": round(cos_sim, 10),
        })

    return {
        "available": True,
        "torch_version": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "fd_eps_A": eps,
        "l_max": l_max,
        "ke_eV": ke_eV,
        "solver_tol": 1e-9,
        "rows": rows,
    }


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(a)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def run_descriptor_bench() -> Dict[str, Any]:
    """Measure korringa.descriptors throughput and SO(3)/translation/permutation invariance."""
    rng = np.random.default_rng(42)
    rot = _random_so3(rng)
    shift = np.array([13.7, -4.2, 8.9], dtype=np.float64)

    rows: List[Dict[str, Any]] = []
    for target_n in (15, 45, 90, 200):
        cl = _build_cu111_near(target_n, l_max=3) if target_n <= 120 else _build_cu111_exact(9.8, 7.4, l_max=3)
        n_atoms = cl.n_atoms
        n_reps = 10 if n_atoms <= 100 else 5

        d0 = kd.compute_local_descriptors(cl, r_cut_A=8.0, n_radial=12, l_max=4, emitter_only=False)
        v0 = d0["feature_vector"]

        # Throughput
        t0 = time.perf_counter()
        for _ in range(n_reps):
            _ = kd.compute_local_descriptors(cl, r_cut_A=8.0, n_radial=12, l_max=4, emitter_only=False)
        ms_per_cluster = (1000.0 * (time.perf_counter() - t0)) / n_reps

        # SO(3) rotation invariance
        cl_rot = cl.copy()
        cl_rot.positions = cl.positions @ rot.T
        v_rot = kd.compute_local_descriptors(cl_rot, r_cut_A=8.0, n_radial=12, l_max=4, emitter_only=False)["feature_vector"]
        so3_err = float(np.max(np.abs(v_rot - v0)))

        # Translation invariance
        cl_tr = cl.copy()
        cl_tr.positions = cl.positions + shift[None, :]
        v_tr = kd.compute_local_descriptors(cl_tr, r_cut_A=8.0, n_radial=12, l_max=4, emitter_only=False)["feature_vector"]
        tr_err = float(np.max(np.abs(v_tr - v0)))

        # Permutation invariance
        perm = rng.permutation(n_atoms)
        inv_perm = int(np.where(perm == cl.emitter_index)[0][0])
        cl_p = kp.Cluster(
            positions=cl.positions[perm].copy(),
            symbols=[cl.symbols[i] for i in perm],
            emitter_index=inv_perm,
            l_max=cl.l_max,
            z_surf=cl.z_surf,
            V0_eV=cl.V0_eV,
            temperature_K=cl.temperature_K,
            core_level=str(getattr(cl, "core_level", "2p")),
        )
        v_perm = kd.compute_local_descriptors(cl_p, r_cut_A=8.0, n_radial=12, l_max=4, emitter_only=False)["feature_vector"]
        perm_err = float(np.max(np.abs(v_perm - v0)))

        rows.append({
            "n_atoms": n_atoms,
            "feature_dim": int(v0.size),
            "ms_per_cluster": round(ms_per_cluster, 3),
            "clusters_per_s": round(1000.0 / max(ms_per_cluster, 1e-6), 2),
            "max_so3_err": _safe_sci(so3_err),
            "max_translation_err": _safe_sci(tr_err),
            "max_perm_err": _safe_sci(perm_err),
        })

    return {
        "r_cut_A": 8.0,
        "n_radial": 12,
        "l_max": 4,
        "rows": rows,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="korringa v0.4.0 Pub 1 scaling/batch/ML/descriptor benchmarks")
    parser.add_argument("--out", type=str, default=str(_BENCH_DIR / "data" / "pub1_scaling.json"))
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    print("=== Phase 3: korringa v0.4.0 Scaling, Batch, ML Adjoint & Descriptors ===", flush=True)

    cold = _measure_cold_cuda_init()
    cuda_avail = bool(cold["cuda_available"])
    g_after = cold.get("gpu_after", cold.get("gpu_before", {}))
    free_mib = float(g_after.get("vram_free_mib", 0.0) or 0.0)
    reserve_mib = 256.0
    b_vram_mib = max(0.0, (free_mib - reserve_mib) / 1.15) if cuda_avail else 0.0
    print(f"Cold CUDA init: available={cuda_avail}, init_ms={cold['cuda_init_ms']:.3f}, free={free_mib:.1f} MiB, B_vram={b_vram_mib:.1f} MiB", flush=True)

    print("\n[1/4] Cluster-size scaling (Cu(111), l_max=3)...", flush=True)
    scaling = run_cluster_scaling(b_vram_mib, cuda_avail)

    print("\n[2/4] korringa.batch HT throughput (16 jobs, w=1,2,4 + resume)...", flush=True)
    batch = run_batch_throughput(cuda_avail)

    print("\n[3/4] korringa.ml.torch forward + adjoint scaling & FD check...", flush=True)
    ml_adj = run_ml_adjoint_bench(cuda_avail)

    print("\n[4/4] korringa.descriptors throughput & invariance...", flush=True)
    descs = run_descriptor_bench()

    report: Dict[str, Any] = {
        "schema": "korringa.pub1_scaling/v1",
        "korringa_version": kp.__version__,
        "numpy_version": np.__version__,
        "hardware": {
            "gpu_info": g_after,
            "cpu_info": kp.cpu_info() if hasattr(kp, "cpu_info") else {},
            "vram_reserve_mib": reserve_mib,
            "b_vram_mib": round(b_vram_mib, 2),
        },
        "cold_cuda_init": cold,
        "cluster_scaling": scaling,
        "batch_throughput": batch,
        "ml_torch_adjoint": ml_adj,
        "descriptors": descs,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
    }

    ok, checks = thresholds.check_report(report, require_all_tracks=False)
    report["global_finite_ok"] = bool(ok)
    if not ok:
        for c in checks:
            if not c.passed:
                print(f"[FAIL] {c.check_id}: {c.observed} ({c.detail})", file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {report['total_elapsed_s']:.2f}s (global_finite_ok={ok})", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
