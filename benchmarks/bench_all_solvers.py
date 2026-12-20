"""Head-to-head benchmark of all korringa solvers (CPU & CUDA) using live Taris
scattering inputs, plus optional EDAC and MsSpec baselines via ped_bench runners.

Outputs:
  - korringa/benchmarks/all_solvers_bench.json
  - korringa/benchmarks/all_solvers_bench.md
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import resource
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

_BENCH_DIR = Path(__file__).resolve().parent
_KORRINGA_ROOT = _BENCH_DIR.parent
_WS_ROOT = _KORRINGA_ROOT.parent
_KORRINGA_PY = _KORRINGA_ROOT / "python"
_TARIS_PY = Path("/home/mohammed/Desktop/REAL-WORK/MsSpec_SE_fast/Taris/python")

for _p in (str(_KORRINGA_PY), str(_KORRINGA_ROOT), str(_WS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import thresholds
import korringa as kp
from korringa import metrics


def _has_cuda() -> bool:
    try:
        info = kp.gpu_info()
        return bool(info.get("available", False) or info.get("cuda_available", False))
    except Exception:
        return False


def _measure_cold_cuda_init() -> Tuple[bool, float]:
    """Measure cold CUDA runtime/context initialization separately from warm solver timings."""
    t0 = time.perf_counter()
    has_cuda = _has_cuda()
    try:
        _ = kp.selftest()
    except Exception:
        pass
    if has_cuda:
        warmup_cl = kp.Cluster.dimer(bond_vec=(0.0, 0.0, 2.55), emitter="Cu", l_max=2)
        _ = kp.polar_scan(
            warmup_cl,
            ke_eV=150.0,
            theta_deg=np.array([0.0, 30.0, 60.0], dtype=np.float64),
            phi_deg=0.0,
            solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", device="cuda"),
            propagator_config=kp.PropagatorConfig(mode="pair_rtr"),
        )
    cuda_init_ms = round(1000.0 * (time.perf_counter() - t0), 3) if has_cuda else 0.0
    return has_cuda, cuda_init_ms


def _query_rss_mib() -> float:
    # ru_maxrss is KiB on Linux
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _build_surface_cluster(
    surface: str,
    target_atoms: int,
    core_level: str,
    l_max: int,
    ke_eV: float,
) -> kp.Cluster:
    """Build a hemispherical Cu(111) or Cu(001) cluster close to `target_atoms`."""
    builder = kp.cu_001 if surface == "Cu(001)" else kp.cu_111
    best_cl: Optional[kp.Cluster] = None
    best_diff = 10**9
    for r in np.linspace(3.5, 11.5, 81):
        cl = builder(
            radius=float(r),
            depth=float(min(r * 0.85, 8.8)),
            emitter_depth_layers=1,
            l_max=int(l_max),
            core_level=core_level,
        )
        diff = abs(cl.n_atoms - target_atoms)
        if diff < best_diff:
            best_diff = diff
            best_cl = cl
        if diff <= 1 and cl.n_atoms >= target_atoms - 1:
            break
    assert best_cl is not None
    best_cl.temperature_K = 300.0
    best_cl.V0_eV = 10.0
    best_cl.metadata["target_ke_eV"] = float(ke_eV)
    return best_cl


def _compute_taris_phases(
    cluster: kp.Cluster,
    ke_eV: float,
    l_max: int,
    core_level: str,
) -> Tuple[Any, Dict[str, Any]]:
    """Compute live Taris scattering inputs matching `cluster`."""
    added = str(_TARIS_PY) not in sys.path
    if added:
        sys.path.insert(0, str(_TARIS_PY))
    try:
        import taris  # type: ignore[import-not-found]

        tc = cluster.to_taris()
        calc = taris.Calculator(
            spectroscopy="PED",
            xc="hl",
            relativity="sr",
            lmax_mode="imposed",
            imposed_lmax=int(l_max),
        )
        t_res = calc.calculate(tc, kinetic_energy=[float(ke_eV)], level=core_level)
        pt = kp.load_taris_scattering_inputs(t_res, cluster=cluster, v0_eV=cluster.V0_eV, l_max=l_max)
        return t_res, pt
    finally:
        if added and str(_TARIS_PY) in sys.path:
            sys.path.remove(str(_TARIS_PY))


def _safe_metrics(
    theta_deg: np.ndarray,
    calc_i: np.ndarray,
    ref_i: Optional[np.ndarray],
) -> Tuple[Optional[float], Optional[float]]:
    if ref_i is None or calc_i.size != ref_i.size or not np.all(np.isfinite(calc_i)):
        return None, None
    try:
        rp = float(metrics.pendry_r_factor(theta_deg, calc_i, ref_i, vi=10.0))
        err = float(metrics.nrmse(calc_i, ref_i))
        return rp, err
    except Exception:
        return None, None


def _telemetry_field(res: Any, name: str, default: Any = None) -> Any:
    """Read a StageTimings field from `SimulationResult` property or `res.timings[0]`."""
    val = getattr(res, name, None)
    if val is not None:
        return val
    timings = getattr(res, "timings", None) or []
    if timings and isinstance(timings[0], dict):
        return timings[0].get(name, default)
    return default


def _opt_round(val: Any, ndigits: int = 3) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, ndigits) if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _opt_sci(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return float(f"{f:.3e}") if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _run_korringa_entry(
    label: str,
    cluster: kp.Cluster,
    ke_eV: float,
    theta_deg: np.ndarray,
    ext_phases: Any,
    solv: kp.SolverConfig,
    prop: kp.PropagatorConfig,
    ref_i: Optional[np.ndarray],
    warmup: bool = True,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "solver": label,
        "engine": "korringa",
        "method": solv.method,
        "formulation": solv.formulation,
        "device": solv.device,
        "propagator": prop.mode,
        "status": "ok",
        "wall_ms": None,
        "solve_ms": None,
        "total_ms": None,
        "preconditioner_ms": None,
        "propagator_build_ms": None,
        "fmm_build_ms": None,
        "post_ms": None,
        "rss_mib": None,
        "vram_mib": None,
        "r_p": None,
        "nrmse": None,
        "iters": None,
        "final_rel_residual": None,
        "estimated_spectral_radius": None,
        "simd_isa_used": None,
        "requested_method": None,
        "method_used": None,
        "device_used": None,
        "precision_used": None,
        "fallback_reason": None,
        "error": None,
    }
    try:
        if warmup:
            _ = kp.polar_scan(
                cluster,
                ke_eV=ke_eV,
                theta_deg=theta_deg,
                phi_deg=0.0,
                solver_config=solv,
                propagator_config=prop,
                external_phases=ext_phases,
            )
        t0 = time.perf_counter()
        res = kp.polar_scan(
            cluster,
            ke_eV=ke_eV,
            theta_deg=theta_deg,
            phi_deg=0.0,
            solver_config=solv,
            propagator_config=prop,
            external_phases=ext_phases,
        )
        t1 = time.perf_counter()
        rp, err = _safe_metrics(theta_deg, res.intensity, ref_i)
        row.update(
            {
                "wall_ms": round(1000.0 * (t1 - t0), 3),
                "solve_ms": round(float(res.solve_ms), 3),
                "total_ms": round(float(res.total_ms), 3),
                "preconditioner_ms": _opt_round(_telemetry_field(res, "preconditioner_ms"), 3),
                "propagator_build_ms": _opt_round(_telemetry_field(res, "propagator_build_ms"), 3),
                "fmm_build_ms": _opt_round(_telemetry_field(res, "fmm_build_ms"), 3),
                "post_ms": _opt_round(_telemetry_field(res, "post_ms"), 3),
                "rss_mib": round(max(float(res.host_rss_mib), _query_rss_mib()), 2),
                "vram_mib": round(float(res.gpu_vram_mib), 2),
                "r_p": None if rp is None else float(f"{rp:.3e}"),
                "nrmse": None if err is None else float(f"{err:.3e}"),
                "iters": int(res.iterations),
                "final_rel_residual": _opt_sci(_telemetry_field(res, "final_rel_residual")),
                "estimated_spectral_radius": _opt_round(_telemetry_field(res, "estimated_spectral_radius"), 4),
                "simd_isa_used": _telemetry_field(res, "simd_isa_used"),
                "requested_method": _telemetry_field(res, "requested_method"),
                "method_used": res.method_used,
                "device_used": _telemetry_field(res, "device_used"),
                "precision_used": _telemetry_field(res, "precision_used"),
                "fallback_reason": _telemetry_field(res, "fallback_reason"),
                "formulation_used": res.formulation_used,
                "propagator_used": res.propagator_used,
                "_intensity": res.intensity,
            }
        )
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _run_external_baselines(
    cluster: kp.Cluster,
    ke_eV: float,
    theta_deg: np.ndarray,
    pt_taris: Dict[str, Any],
    ref_i: Optional[np.ndarray],
    include_msspec: bool = True,
    timeout_s: float = 90.0,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        from ped_bench import external_runners as ext
    except Exception as exc:
        return [{"solver": "external", "engine": "external", "status": "skipped", "error": str(exc)}]

    # EDAC (exact & recursion) with shared Taris phase shifts
    for edac_mode in ("exact", "recursion"):
        label = f"EDAC ({edac_mode})"
        try:
            with tempfile.TemporaryDirectory(prefix=f"edac_{edac_mode}_") as td:
                r = ext.run_edac(
                    cluster=cluster,
                    scan="polar",
                    run_dir=td,
                    ke_eV=ke_eV,
                    theta_deg=theta_deg,
                    phi_deg=0.0,
                    mode=edac_mode,
                    ms_orders=8,
                    l_max=cluster.l_max,
                    v0_eV=cluster.V0_eV,
                    temperature_K=cluster.temperature_K,
                    pol_mode="fixed",
                    pol_theta_deg=0.0,
                    pol_phi_deg=0.0,
                    external_phases=pt_taris,
                    timeout_s=timeout_s,
                )
            inten = np.asarray(r.get("intensity", []), dtype=np.float64)
            rp, err = _safe_metrics(theta_deg, inten, ref_i) if r.get("status") == "ok" else (None, None)
            rows.append(
                {
                    "solver": label,
                    "engine": "EDAC",
                    "method": edac_mode,
                    "formulation": "edac",
                    "device": "cpu",
                    "propagator": "native",
                    "status": r.get("status", "error"),
                    "wall_ms": round(1000.0 * float(r.get("wall_s", 0.0)), 3),
                    "solve_ms": None,
                    "rss_mib": round(float(r.get("peak_rss_mib", 0.0)), 2),
                    "vram_mib": 0.0,
                    "r_p": None if rp is None else float(f"{rp:.3e}"),
                    "nrmse": None if err is None else float(f"{err:.3e}"),
                    "iters": None,
                    "method_used": f"EDAC_{edac_mode}",
                    "error": r.get("stderr", "")[:200] if r.get("status") != "ok" else None,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "solver": label,
                    "engine": "EDAC",
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    if include_msspec:
        for algo, short in (("inversion", "phd_mi"), ("expansion", "phd_se")):
            label = f"MsSpec ({short})"
            try:
                with tempfile.TemporaryDirectory(prefix=f"msspec_{short}_") as td:
                    r = ext.run_msspec(
                        cluster=cluster,
                        scan="polar",
                        run_dir=td,
                        ke_eV=ke_eV,
                        theta_deg=theta_deg,
                        phi_deg=0.0,
                        algorithm=algo,
                        l_max=cluster.l_max,
                        v0_eV=cluster.V0_eV,
                        temperature_K=cluster.temperature_K,
                        polarization="linear_qOz",
                        ms_order=6,
                        ra_order=2,
                        timeout_s=timeout_s,
                    )
                inten = np.asarray(r.get("intensity", []), dtype=np.float64)
                rp, err = _safe_metrics(theta_deg, inten, ref_i) if r.get("status") == "ok" else (None, None)
                rows.append(
                    {
                        "solver": label,
                        "engine": "MsSpec",
                        "method": short,
                        "formulation": "msspec",
                        "device": "cpu",
                        "propagator": "phagen+ra",
                        "status": r.get("status", "error"),
                        "wall_ms": round(1000.0 * float(r.get("wall_s", 0.0)), 3),
                        "solve_ms": None,
                        "rss_mib": round(float(r.get("peak_rss_mib", 0.0)), 2),
                        "vram_mib": 0.0,
                        "r_p": None if rp is None else float(f"{rp:.3e}"),
                        "nrmse": None if err is None else float(f"{err:.3e}"),
                        "iters": None,
                        "method_used": f"MsSpec_{short}",
                        "error": r.get("stderr", "")[:200] if r.get("status") != "ok" else None,
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "solver": label,
                        "engine": "MsSpec",
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    return rows


def _fmt_float(val: Optional[float], spec: str = ".2f") -> str:
    if val is None:
        return "—"
    return format(val, spec)


def _fmt_sci(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val:.2e}"


def _render_markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(
        f"# All-Solvers Benchmark (`korringa` v{payload.get('korringa_version', '0.1.6')} + Live `Taris` Inputs)"
    )
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** {payload['timestamp_utc']}")
    lines.append(f"- **CUDA Available:** {payload['cuda_available']}")
    lines.append(f"- **Cold CUDA Init (ms):** {_fmt_float(payload.get('cuda_init_ms'), '.3f')}")
    hw = payload.get("hardware", {})
    if hw:
        lines.append(
            f"- **Hardware:** threads={hw.get('omp_max_threads', hw.get('threads', '?'))}, "
            f"SIMD={hw.get('simd_isa', '?')}, GPU={hw.get('device_name', hw.get('name', 'none'))}"
        )
    lines.append(f"- **Polar Grid:** {payload['n_angles']} points, `theta in [0, 75]` deg, `phi=0` deg")
    lines.append(f"- **Taris Source:** `{_TARIS_PY}` (live `Calculator(xc='hl', relativity='sr')`)")
    lines.append("")

    for case in payload["cases"]:
        lines.append(
            f"## {case['title']} "
            f"(`{case['n_atoms']}` atoms, `{case['core_level']}`, `{case['ke_eV']:.0f} eV`, "
            f"`l_max={case['l_max']}`, `N={case['n_dof']}` DOF)"
        )
        lines.append("")
        lines.append(
            "| Solver | Dev | Form | Status | Wall (ms) | Pre (ms) | Solve (ms) | Total (ms) | RSS (MiB) | VRAM (MiB) | Iters | `R_P` vs LU | `NRMSE` vs LU | Prec / Fallback |"
        )
        lines.append("| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for r in case["results"]:
            if r.get("error"):
                note = str(r["error"])
            else:
                parts = []
                if r.get("device_used"):
                    parts.append(str(r["device_used"]))
                if r.get("precision_used"):
                    parts.append(str(r["precision_used"]))
                if r.get("fallback_reason"):
                    parts.append(f"fb={r['fallback_reason']}")
                note = " ".join(parts) if parts else (r.get("method_used") or "")
            if len(note) > 42:
                note = note[:39] + "..."
            iters_s = "—" if r.get("iters") is None else str(r["iters"])
            lines.append(
                f"| {r['solver']} | {r.get('device', '—')} | {r.get('formulation', '—')} | "
                f"{r.get('status', '—')} | {_fmt_float(r.get('wall_ms'), '.1f')} | "
                f"{_fmt_float(r.get('preconditioner_ms'), '.1f')} | "
                f"{_fmt_float(r.get('solve_ms'), '.1f')} | {_fmt_float(r.get('total_ms'), '.1f')} | "
                f"{_fmt_float(r.get('rss_mib'), '.1f')} | "
                f"{_fmt_float(r.get('vram_mib'), '.1f')} | {iters_s} | "
                f"{_fmt_sci(r.get('r_p'))} | {_fmt_sci(r.get('nrmse'))} | {note} |"
            )
        cmp_note = case.get("cocg_vs_fgmres")
        if isinstance(cmp_note, dict):
            lines.append("")
            lines.append(
                f"> **COCG vs FGMRES_P3_Ord2 (Forward CPU):** "
                f"COCG iters={cmp_note.get('cocg_iters')} (1 full matvec/iter, "
                f"~{cmp_note.get('cocg_matvecs')} matvecs) vs "
                f"FGMRES_P3_Ord2 iters={cmp_note.get('fgmres_iters')} "
                f"(1 full + {cmp_note.get('p3_order', 2)} near matvecs/iter, "
                f"~{cmp_note.get('fgmres_total_matvecs_equiv')} matvec ops)."
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _make_cases() -> List[Dict[str, Any]]:
    return [
        {
            "id": "cu111_35eV_lowke",
            "title": "Case 1 — Low-KE Strong MS",
            "surface": "Cu(111)",
            "target_atoms": 31,
            "ke_eV": 35.0,
            "l_max": 6,
            "core_level": "3p",
            "scalable_only": False,
            "run_external": True,
            "run_msspec": True,
            "ext_timeout_s": 90.0,
        },
        {
            "id": "cu001_150eV_sym",
            "title": "Case 1B — Symmetric Cu(001) 2D Reflection & COCG",
            "surface": "Cu(001)",
            "target_atoms": 53,
            "ke_eV": 150.0,
            "l_max": 8,
            "core_level": "2p",
            "scalable_only": False,
            "symmetric_showcase": True,
            "run_external": False,
            "run_msspec": False,
            "ext_timeout_s": 90.0,
        },
        {
            "id": "cu111_150eV_mid",
            "title": "Case 2A — Mid-KE Standard",
            "surface": "Cu(111)",
            "target_atoms": 55,
            "ke_eV": 150.0,
            "l_max": 8,
            "core_level": "2p",
            "scalable_only": False,
            "run_external": True,
            "run_msspec": True,
            "ext_timeout_s": 120.0,
        },
        {
            "id": "cu111_500eV_hil",
            "title": "Case 3 — High-KE High l_max",
            "surface": "Cu(111)",
            "target_atoms": 37,
            "ke_eV": 500.0,
            "l_max": 12,
            "core_level": "2p",
            "scalable_only": False,
            "run_external": True,
            "run_msspec": False,
            "ext_timeout_s": 120.0,
        },
        {
            "id": "cu111_150eV_large",
            "title": "Case 2B — Mid-KE Large Cluster",
            "surface": "Cu(111)",
            "target_atoms": 146,
            "ke_eV": 150.0,
            "l_max": 6,
            "core_level": "2p",
            "scalable_only": True,
            "run_external": False,
            "run_msspec": False,
            "ext_timeout_s": 120.0,
        },
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark all korringa solvers with live Taris inputs.")
    parser.add_argument("--skip-external", action="store_true", help="Skip EDAC and MsSpec subprocess baselines.")
    parser.add_argument("--cases", nargs="*", default=None, help="Subset of case IDs to run.")
    parser.add_argument("--out-json", default=str(_BENCH_DIR / "all_solvers_bench.json"))
    parser.add_argument("--out-md", default=str(_BENCH_DIR / "all_solvers_bench.md"))
    args = parser.parse_args()

    if not kp.is_compiled():
        raise RuntimeError("korringa C++/CUDA extension is not built.")

    has_cuda, cuda_init_ms = _measure_cold_cuda_init()
    print(f"Cold CUDA init probe: cuda_available={has_cuda}, cuda_init_ms={cuda_init_ms:.3f} ms", flush=True)
    theta_deg = np.linspace(0.0, 75.0, 31)
    hw: Dict[str, Any] = {}
    try:
        hw = kp.backend_info()
    except Exception:
        pass

    cases_spec = _make_cases()
    if args.cases:
        keep = set(args.cases)
        cases_spec = [c for c in cases_spec if c["id"] in keep]

    out_cases: List[Dict[str, Any]] = []
    for spec in cases_spec:
        surface = str(spec.get("surface", "Cu(111)"))
        cl = _build_surface_cluster(
            surface=surface,
            target_atoms=spec["target_atoms"],
            core_level=spec["core_level"],
            l_max=spec["l_max"],
            ke_eV=spec["ke_eV"],
        )
        n_dof = cl.n_atoms * (cl.l_max + 1) ** 2
        print(
            f"=== {spec['title']}: {surface} {cl.n_atoms} atoms, {spec['core_level']}, "
            f"{spec['ke_eV']:.0f} eV, l_max={spec['l_max']}, N={n_dof} ===",
            flush=True,
        )
        t_res, pt_taris = _compute_taris_phases(cl, spec["ke_eV"], spec["l_max"], spec["core_level"])

        # Reference FP64 DenseLU (CPU for small/mid, CUDA if available & large)
        ref_dev = "cuda" if (has_cuda and spec["scalable_only"]) else "cpu"
        ref_solv = kp.SolverConfig(
            formulation="forward",
            method="dense_lu",
            device=ref_dev,
            precision="fp64",
            tol=1e-6,
            refinement_tol=1e-12,
            max_refinement_steps=6,
        )
        ref_prop = kp.PropagatorConfig(mode="pair_rtr", precision="fp64")
        results: List[Dict[str, Any]] = []

        ref_row = _run_korringa_entry(
            f"DenseLU FP64 ({ref_dev.upper()})",
            cl,
            spec["ke_eV"],
            theta_deg,
            t_res,
            ref_solv,
            ref_prop,
            ref_i=None,
            warmup=not spec["scalable_only"],
        )
        ref_i = ref_row.pop("_intensity", None)
        ref_row["r_p"] = 0.0 if ref_row["status"] == "ok" else None
        ref_row["nrmse"] = 0.0 if ref_row["status"] == "ok" else None
        results.append(ref_row)
        print(
            f"  {ref_row['solver']:28s} {ref_row['status']:5s} "
            f"wall={_fmt_float(ref_row['wall_ms'], '.1f')} ms  iters={ref_row.get('iters')}",
            flush=True,
        )

        # Build solver list
        configs: List[Tuple[str, kp.SolverConfig, kp.PropagatorConfig]] = []

        def _s(method: str, form: str = "forward", dev: str = "cpu", **kw: Any) -> kp.SolverConfig:
            d: Dict[str, Any] = dict(
                formulation=form,
                method=method,
                device=dev,
                precision="mixed",
                tol=1e-5,
                gmres_restart=12,
                max_iters=250,
                max_refinement_steps=6,
                refinement_tol=1e-11,
                p2_core_atoms=min(8, max(4, cl.n_atoms // 5)),
                p3_order=2,
                sweep_max_order=12,
                omega_arnoldi_m=10,
                dag_ordering=1,
                dag_symmetric_sgs=True,
                dag_max_sweeps=10,
            )
            d.update(kw)
            return kp.SolverConfig(**d)

        def _p(mode: str = "pair_rtr", **kw: Any) -> kp.PropagatorConfig:
            d: Dict[str, Any] = dict(mode=mode, precision="mixed", ra_nu=3, max_scattering_order=6)
            d.update(kw)
            return kp.PropagatorConfig(**d)

        if spec.get("symmetric_showcase"):
            configs.extend(
                [
                    ("Reflection2D (CPU)", _s("auto", "forward", "cpu", enable_reflection_symmetry=True), _p()),
                    ("Reflection2D (Recip CPU)", _s("auto", "reciprocity", "cpu", enable_reflection_symmetry=True), _p()),
                    ("COCG (CPU)", _s("cocg", "forward", "cpu"), _p()),
                    ("COCG block=2 (CPU)", _s("cocg", "forward", "cpu", cocg_block_atoms=2), _p()),
                    ("FGMRES_P3_Ord2 (CPU)", _s("fgmres_p3_ord2", "forward", "cpu"), _p()),
                    ("SymLDL (CPU)", _s("sym_ldl", "forward", "cpu"), _p()),
                ]
            )
            if has_cuda:
                configs.extend(
                    [
                        ("Reflection2D (CUDA)", _s("auto", "forward", "cuda", enable_reflection_symmetry=True), _p()),
                        ("DenseLU (CUDA)", _s("dense_lu", "forward", "cuda"), _p()),
                        ("FGMRES_P3_Ord2 (CUDA)", _s("fgmres_p3_ord2", "forward", "cuda"), _p()),
                    ]
                )
        elif not spec["scalable_only"]:
            configs.extend(
                [
                    ("SingleScattering (CPU)", _s("single_scattering", "forward", "cpu"), _p()),
                    ("DenseLU (CPU)", _s("dense_lu", "forward", "cpu"), _p()),
                    ("DenseLU_FP16 (CPU)", _s("dense_lu_fp16", "forward", "cpu"), _p()),
                    ("SymLDL (CPU)", _s("sym_ldl", "forward", "cpu"), _p()),
                    ("COCG (CPU)", _s("cocg", "forward", "cpu"), _p()),
                    ("COCG block=2 (CPU)", _s("cocg", "forward", "cpu", cocg_block_atoms=2), _p()),
                    ("FGMRES_P3_Ord2 (CPU)", _s("fgmres_p3_ord2", "forward", "cpu"), _p()),
                    ("FGMRES_P2_Core (CPU)", _s("fgmres_p2_core", "forward", "cpu"), _p()),
                    ("FGMRES_Tree (CPU)", _s("fgmres_tree", "forward", "cpu"), _p()),
                    ("BiCGSTAB_Tree (CPU)", _s("bicgstab_tree", "forward", "cpu"), _p()),
                    ("FGMRES_PMultigrid (CPU)", _s("fgmres_pmultigrid", "forward", "cpu"), _p()),
                    ("OutwardSweep (CPU)", _s("outward_sweep", "forward", "cpu"), _p()),
                    ("FGMRES_Sweep (CPU)", _s("fgmres_sweep", "forward", "cpu"), _p()),
                    ("CBS (CPU)", _s("cbs", "forward", "cpu"), _p()),
                    ("RenormSeries_Omega (CPU)", _s("renorm_series_omega", "forward", "cpu"), _p()),
                    ("EdgeDP raw (CPU)", _s("edgedp", "forward", "cpu"), _p("edgedp", edgedp_extrap_mode=0)),
                    ("EdgeDP MPE (CPU)", _s("edgedp", "forward", "cpu"), _p("edgedp", edgedp_extrap_mode=2)),
                    ("EdgeDP RRE (CPU)", _s("edgedp", "forward", "cpu"), _p("edgedp", edgedp_extrap_mode=3)),
                    ("EdgeDP_DAG ZPlane (CPU)", _s("edgedp_dag", "forward", "cpu", dag_ordering=1), _p("edgedp", edgedp_extrap_mode=2)),
                    ("FGMRES_P3_Ord2 (Recip CPU)", _s("fgmres_p3_ord2", "reciprocity", "cpu"), _p()),
                    ("COCG (Recip CPU)", _s("cocg", "reciprocity", "cpu"), _p()),
                    ("BiCGSTAB_Tree (Recip CPU)", _s("bicgstab_tree", "reciprocity", "cpu"), _p()),
                ]
            )
        else:
            # Large ~146 atom case: scalable solvers + fast direct GPU/CPU checks
            configs.extend(
                [
                    ("SingleScattering (CPU)", _s("single_scattering", "forward", "cpu"), _p()),
                    ("COCG (CPU)", _s("cocg", "forward", "cpu"), _p()),
                    ("FGMRES_P3_Ord2 (CPU)", _s("fgmres_p3_ord2", "forward", "cpu"), _p()),
                    ("FGMRES_P2_Core (CPU)", _s("fgmres_p2_core", "forward", "cpu"), _p()),
                    ("BiCGSTAB_Tree (CPU)", _s("bicgstab_tree", "forward", "cpu"), _p()),
                    ("FGMRES_Tree (CPU)", _s("fgmres_tree", "forward", "cpu"), _p()),
                    ("FGMRES_PMultigrid (CPU)", _s("fgmres_pmultigrid", "forward", "cpu"), _p()),
                    ("FGMRES_Sweep (CPU)", _s("fgmres_sweep", "forward", "cpu"), _p()),
                    ("CBS (CPU)", _s("cbs", "forward", "cpu"), _p()),
                    ("FGMRES_P3_Ord2 (FMM CPU)", _s("fgmres_p3_ord2", "forward", "cpu"), _p("fmm")),
                ]
            )

        if has_cuda and not spec.get("symmetric_showcase"):
            configs.extend(
                [
                    ("DenseLU (CUDA)", _s("dense_lu", "forward", "cuda"), _p()),
                    ("DenseLU_FP16 (CUDA)", _s("dense_lu_fp16", "forward", "cuda"), _p()),
                    ("SymLDL (CUDA)", _s("sym_ldl", "forward", "cuda"), _p()),
                    ("FGMRES_P3_Ord2 (CUDA)", _s("fgmres_p3_ord2", "forward", "cuda"), _p()),
                    ("FGMRES_P2_Core (CUDA)", _s("fgmres_p2_core", "forward", "cuda"), _p()),
                    ("CBS (CUDA)", _s("cbs", "forward", "cuda"), _p()),
                ]
            )

        for label, solv, prop in configs:
            row = _run_korringa_entry(
                label,
                cl,
                spec["ke_eV"],
                theta_deg,
                t_res,
                solv,
                prop,
                ref_i=ref_i,
                warmup=(not spec["scalable_only"] and n_dof <= 3000),
            )
            row.pop("_intensity", None)
            results.append(row)
            print(
                f"  {row['solver']:28s} {row['status']:5s} "
                f"wall={_fmt_float(row['wall_ms'], '.1f')} ms  iters={row.get('iters')}  "
                f"R_P={_fmt_sci(row['r_p'])}  NRMSE={_fmt_sci(row['nrmse'])}",
                flush=True,
            )
            gc.collect()

        if (not args.skip_external) and spec["run_external"]:
            ext_rows = _run_external_baselines(
                cl,
                spec["ke_eV"],
                theta_deg,
                pt_taris,
                ref_i=ref_i,
                include_msspec=bool(spec["run_msspec"]),
                timeout_s=float(spec["ext_timeout_s"]),
            )
            for er in ext_rows:
                results.append(er)
                print(
                    f"  {er['solver']:28s} {er['status']:5s} "
                    f"wall={_fmt_float(er.get('wall_ms'), '.1f')} ms  "
                    f"R_P={_fmt_sci(er.get('r_p'))}  NRMSE={_fmt_sci(er.get('nrmse'))}",
                    flush=True,
                )

        cocg_row = next((r for r in results if r.get("solver") == "COCG (CPU)"), None)
        fg_row = next((r for r in results if r.get("solver") == "FGMRES_P3_Ord2 (CPU)"), None)
        cocg_vs_fgmres: Optional[Dict[str, Any]] = None
        if (
            cocg_row is not None
            and fg_row is not None
            and cocg_row.get("iters") is not None
            and fg_row.get("iters") is not None
        ):
            c_it = int(cocg_row["iters"])
            f_it = int(fg_row["iters"])
            p3_ord = 2
            cocg_vs_fgmres = {
                "cocg_iters": c_it,
                "cocg_matvecs": c_it,
                "fgmres_iters": f_it,
                "p3_order": p3_ord,
                "fgmres_total_matvecs_equiv": f_it * (1 + p3_ord),
            }

        out_cases.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "surface": surface,
                "n_atoms": int(cl.n_atoms),
                "core_level": spec["core_level"],
                "ke_eV": float(spec["ke_eV"]),
                "l_max": int(spec["l_max"]),
                "n_dof": int(n_dof),
                "cocg_vs_fgmres": cocg_vs_fgmres,
                "results": results,
            }
        )

    payload: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "korringa_version": kp.version(),
        "cuda_available": has_cuda,
        "cuda_init_ms": cuda_init_ms,
        "hardware": hw,
        "n_angles": int(theta_deg.size),
        "cases": out_cases,
    }

    passed, checks = thresholds.check_report(payload)
    print(thresholds.format_threshold_report(checks), flush=True)
    if not passed:
        print(
            "ERROR: Benchmark payload failed thresholds.check_report() global_finite gate.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    out_md.write_text(_render_markdown(payload))
    print(f"Saved JSON: {out_json}")
    print(f"Saved MD:   {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
