#!/usr/bin/env python3
"""Fresh Phase 3 Tier-A Cross-Code Benchmarks for korringa v0.4.0.

Produces ``benchmarks/data/pub1_cross_code.json`` covering:
1. Shared-phase Tier-A parity across Cu(111) 3p, Ag(111) 3d, and MgO(001) O 1s
   at 35, 150, and 500 eV (polar scan, 18 angles, 0..68 deg step 4 deg):
     - korringa CPU (pair_rtr, dense_lu, fp64) vs korringa CUDA (pair_rtr, dense_lu & fgmres_p3_ord2, fp64)
     - EDAC (exact, shared MT phases; raw & Snell-Jacobian-matched)
     - MsSpec (MI, T=0 K, shared PHAGEN tmatrix.tl / tmatrix.rad; RLIMIT_STACK raised; SE+DW/CDAD skipped)
     - MSCD v1.37 (RA=2, ms_order=8, T=0 K, shared LBNL phase/radma where in range)
2. Live Taris v0.1.7 end-to-end parity across 35, 150, 500, and 1000 eV
   (Cu(111) 1s, Cu(111) 3p, Ag(111) 3d, MgO(001) O 1s):
     - In-memory ``korringa.from_taris((cl, t_res))`` (CPU)
     - Host ``.npz`` bundle ``export_korringa(..., t_convention="edac")`` (CPU)
     - Zero-copy CUDA ``device_ptrs`` (``keep_device_ptrs=True``, ``device="gpu"``)
     - Relativistic ``k_tilde_angstrom`` HAXPES shift verification at 1000 eV
3. Finite-temperature Brouder Debye-Waller check (Cu(111) 3p at 150 & 500 eV):
     - T = 0 K static vs T = 300 K Brouder (include_zpm=False and True) vs EDAC exact (T = 0 K and T = 300 K)
4. Global finiteness validation via ``benchmarks/thresholds.py`` ``check_report``.

Read-only on all external codes, Taris/, ped_bench/, and korringa/ sources.
Never imports legacy packages.
"""

from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_BENCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCH_DIR.parent
_PY_DIR = _REPO_ROOT / "python"
_TESTS_DIR = _REPO_ROOT / "tests"
_OUT_JSON = _BENCH_DIR / "data" / "pub1_cross_code.json"

for _p in (str(_PY_DIR), str(_TESTS_DIR), str(_BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import io_legacy, metrics
from korringa.slab import tpp2m_imfp_A
import test_tier_a_parity as ttp
import thresholds

_TH_POLAR = np.arange(0.0, 69.0, 4.0, dtype=np.float64)
_PH_POLAR = np.zeros_like(_TH_POLAR)
_ENERGIES_CROSS = (35.0, 150.0, 500.0)
_ENERGIES_TARIS = (35.0, 150.0, 500.0, 1000.0)
_VI_PENDRY = 10.0
_WARM_REPEATS = 5
_EXT_TIMEOUT_S = 35.0

_C_LIGHT_AU = 137.035999084
_HARTREE_EV = 27.211386245988
_BOHR_A = 0.529177210903
_M_E_C2_EV = 510998.95000


def _rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    denom = np.maximum(np.abs(bb), 1e-30)
    return float(np.max(np.abs(aa - bb) / denom))


def _compare(x: np.ndarray, calc: np.ndarray, ref: np.ndarray, vi: float = _VI_PENDRY) -> Dict[str, float]:
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    rp = float(metrics.pendry_rp(x, c, r, vi=vi))
    nr = float(metrics.nrmse(c, r))
    pr = float(metrics.pearson_r(c, r))
    mrd = _max_rel_diff(c, r)
    # Also compute scale-normalized max_rel_diff (ratio-matched)
    scale = float(np.dot(c, r) / max(float(np.dot(c, c)), 1e-300)) if np.all(np.isfinite(c)) else 1.0
    mrd_scaled = _max_rel_diff(c * scale, r)
    return {
        "pendry_rp": rp,
        "nrmse": nr,
        "pearson_r": pr,
        "max_rel_diff": mrd,
        "max_rel_diff_scaled": mrd_scaled,
        "scale_ratio_calc_over_ref": float(np.mean(c) / max(float(np.mean(r)), 1e-300)),
    }


def _time_warm(fn: Callable[[], Any], repeats: int = _WARM_REPEATS, warmup: int = 1) -> Tuple[Any, Dict[str, Any]]:
    last: Any = None
    for _ in range(warmup):
        last = fn()
    samples: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples_sorted = sorted(samples)
    return last, {
        "min_ms": float(samples_sorted[0]),
        "median_ms": float(samples_sorted[len(samples_sorted) // 2]),
        "max_ms": float(samples_sorted[-1]),
        "repeats": int(repeats),
        "samples_ms": [float(s) for s in samples],
    }


def _run_subprocess_timed_safe(
    cmd: Sequence[str],
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
    timeout_s: float = _EXT_TIMEOUT_S,
) -> Tuple[int, str, str, float, float]:
    """Run subprocess with timeout and exact child peak RSS via /usr/bin/time or wait4 fallback."""
    time_bin = shutil.which("time")
    if time_bin:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [time_bin, "-f", "__MAXRSS_KB__=%M", *cmd],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rss_mib = 0.0
        err_lines: List[str] = []
        for ln in proc.stderr.splitlines():
            if ln.startswith("__MAXRSS_KB__="):
                try:
                    rss_mib = float(ln.split("=", 1)[1].strip()) / 1024.0
                except ValueError:
                    pass
            else:
                err_lines.append(ln)
        return proc.returncode, proc.stdout, "\n".join(err_lines), wall_ms, rss_mib
    t0 = time.perf_counter()
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, wall_ms, 0.0


def _find_mscd_local() -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    """Locate MSCD binary plus read-only Cu phase/radma files."""
    found = ttp._find_mscd_paths()
    if found is not None:
        mscd_bin, mscd_dir = found
        ps = mscd_dir / "phase" / "pscu.txt"
        rm = mscd_dir / "radma" / "rmcu3p.txt"
        if ps.is_file() and rm.is_file():
            return mscd_bin, ps, rm
    mscd_bin = Path("/home/mohammed/Desktop/REAL-WORK/my_OWN_MsSpec/work/build_mscd/mscd")
    ps = Path("/home/mohammed/Desktop/REAL-WORK/my_OWN_MsSpec/work/run_mscd_cu/pscu.txt")
    rm = Path("/home/mohammed/Desktop/REAL-WORK/my_OWN_MsSpec/work/run_mscd_cu/rmcu3p.txt")
    if mscd_bin.is_file() and os.access(mscd_bin, os.X_OK) and ps.is_file() and rm.is_file():
        return mscd_bin, ps, rm
    if mscd_bin.is_file() and os.access(mscd_bin, os.X_OK):
        return mscd_bin, None, None
    return None, None, None


def _collect_hardware_info() -> Dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    try:
        for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("model name"):
                cpu_model = ln.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_gib = 0.0
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemTotal:"):
                mem_gib = float(ln.split()[1]) / (1024.0 * 1024.0)
                break
    except OSError:
        pass
    gpu_str = "unavailable"
    driver_str = "unavailable"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
            gpu_str = ", ".join(parts[:2])
            if len(parts) >= 3:
                driver_str = parts[2]
    except Exception:
        pass
    git_sha = "unknown"
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            git_sha = out.stdout.strip()
    except Exception:
        pass
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "cpu_model": cpu_model,
        "cpu_logical_cores": int(os.cpu_count() or 1),
        "ram_gib": round(mem_gib, 2),
        "gpu": gpu_str,
        "nvidia_driver": driver_str,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "korringa_version": getattr(kp, "__version__", "unknown"),
        "korringa_git_sha": git_sha,
        "korringa_gpu_info": kp.gpu_info() if hasattr(kp, "gpu_info") else {},
    }


def _tier_a_specs() -> List[Dict[str, Any]]:
    return [
        {
            "id": "cu_111_3p",
            "material": "Cu",
            "label": "Cu(111) 3p",
            "core_level": "3p",
            "builder": lambda T=0.0: kp.cu_111(
                radius=3.0, core_level="3p", emitter_depth_layers=1, l_max=6, temperature_K=T
            ),
            "mscd_available": True,
        },
        {
            "id": "ag_111_3d",
            "material": "Ag",
            "label": "Ag(111) 3d",
            "core_level": "3d",
            "builder": lambda T=0.0: kp.ag_111(
                radius=3.4, core_level="3d", emitter_depth_layers=1, l_max=6, temperature_K=T
            ),
            "mscd_available": False,
        },
        {
            "id": "mgo_001_o1s",
            "material": "MgO",
            "label": "MgO(001) O 1s",
            "core_level": "1s",
            "builder": lambda T=0.0: kp.mgo_001(
                radius=3.5,
                emitter_symbol="O",
                core_level="1s",
                emitter_depth_layers=1,
                l_max=6,
                temperature_K=T,
            ),
            "mscd_available": False,
        },
    ]


def _run_edac_scan_timed(
    edac_bin: Path,
    cluster: kp.Cluster,
    ke_eV: float,
    theta_deg: np.ndarray,
    imfp_A: float,
    mode: str,
    temperature_K: float,
    work_dir: Path,
) -> Tuple[np.ndarray, float, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cluster.emitter_index)
    em_sp = cluster.species[int(cluster.species_ids[em_idx])]
    ex, ey, ez = cluster.positions[em_idx]
    lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
    for i in range(cluster.n_atoms):
        x, y, z = cluster.positions[i]
        lines.append(f"add cluster atom {cluster.symbols[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")
    lines.extend(
        [
            "emitters 1 l(A)",
            f"  {ex:.8f} {ey:.8f} {ez:.8f} {int(em_sp.z_atomic)}",
            f"cluster surface l(A) {float(cluster.z_surf):.8f}",
            f"initial state {cluster.emitter.core_level}",
            f"V0 E(eV) {float(cluster.V0_eV):.6f}",
            f"lmax {int(cluster.l_max)}",
            f"temperature {float(temperature_K):.2f} {float(em_sp.debye_temp_K):.2f}",
            f"imfp inline 1 l(A) {float(imfp_A):.6f}",
            "muffin-tin",
            f"emission energy E(eV) {float(ke_eV):.4f} {float(ke_eV):.4f} 1",
            f"emission angle theta {float(theta_deg[0]):.4f} {float(theta_deg[-1]):.4f} {theta_deg.size}",
            "emission angle phi 0.0000 0.0000 1",
        ]
    )
    if mode == "exact":
        lines.extend(["iteration exact", "orders 1 1"])
    else:
        lines.extend(["iteration recursion", "orders 1 8"])
    out_file = work_dir / f"edac_{mode}.out"
    lines.extend(
        [
            "emission angle window 0",
            "fixed cluster",
            "polarization direction 0.0 0.0",
            f"scan pd {out_file.name}",
            "end",
        ]
    )
    in_file = work_dir / f"edac_{mode}.ms"
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rc, out, err, wall_ms, rss_mib = _run_subprocess_timed_safe([str(edac_bin), in_file.name], cwd=work_dir)
    if rc != 0 or not out_file.exists():
        raise RuntimeError(f"EDAC ({mode}, T={temperature_K}) failed rc={rc}: {err or out}")
    vals: List[float] = []
    in_pd = False
    for ln in out_file.read_text(encoding="utf-8").splitlines():
        if "--- scan PD" in ln:
            in_pd = True
            continue
        if in_pd:
            toks = ln.split()
            if len(toks) in (1, 2, 3):
                try:
                    [float(t) for t in toks]
                    vals.append(float(toks[-1]))
                except ValueError:
                    pass
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size != theta_deg.size or not np.all(np.isfinite(arr)):
        raise RuntimeError(f"EDAC returned invalid shape/values: {arr.shape}")
    return arr, wall_ms, rss_mib


_MSSPEC_WORKER_CODE = """
import json, os, resource, shutil, sys, time
try:
    _soft, _hard = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (_hard, _hard))
except Exception:
    pass
import numpy as np
cfg = json.loads(sys.argv[1])
if cfg["msspec_src"]:
    sys.path.insert(0, cfg["msspec_src"])
from ase import Atoms
from msspec.calculator import MSSPEC
atoms = Atoms(symbols=cfg["symbols"], positions=np.asarray(cfg["positions"], dtype=float), pbc=False)
atoms.absorber = int(cfg["emitter_index"])
shutil.rmtree(cfg["folder"], ignore_errors=True)
calc = MSSPEC(spectroscopy="PED", algorithm=cfg["algorithm"], polarization="linear_qOz", folder=cfg["folder"], txt=None)
calc.set_atoms(atoms)
if cfg["scalar_rel"]:
    calc.muffintin_parameters.set_parameter("relativistic_mode", "scalar_relativistic")
calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg["v0_eV"]))
calc.tmatrix_parameters.set_parameter("exchange_correlation", "hedin_lundqvist_complex")
calc.tmatrix_parameters.set_parameter("lmax_mode", "imposed")
calc.tmatrix_parameters.set_parameter("lmaxt", 6)
calc.calculation_parameters.set_parameter("vibrational_damping", None)
calc.calculation_parameters.set_parameter("mean_free_path", float(cfg["imfp_A"]))
calc.source_parameters.set_parameter("theta", 90.0)
calc.source_parameters.set_parameter("phi", 0.0)
calc.spec_parameters.set_parameter("ped_imod", 0)
t0 = time.perf_counter()
data = calc.get_theta_scan(
    level=cfg["core_level"],
    kinetic_energy=float(cfg["ke_eV"]),
    theta=np.asarray(cfg["theta_deg"], dtype=float),
    phi=0.0,
)
wall_ms = (time.perf_counter() - t0) * 1000.0
dset = data.get_last_dset()
np.savez(cfg["out_npz"], intensity=np.asarray(dset.cross_section, dtype=float), wall_ms=np.array([wall_ms]))
"""


def _run_msspec_mi(
    msspec_src: Path,
    cluster: kp.Cluster,
    core_level: str,
    ke_eV: float,
    imfp_A: float,
    run_dir: Path,
) -> Tuple[np.ndarray, Dict[str, Any], float, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_npz = run_dir / "ms_out.npz"
    max_z = max(int(sp.z_atomic) for sp in cluster.species)
    cfg = {
        "msspec_src": str(msspec_src),
        "symbols": list(cluster.symbols),
        "positions": np.asarray(cluster.positions, dtype=np.float64).tolist(),
        "emitter_index": int(cluster.emitter_index),
        "folder": str(run_dir / "work"),
        "algorithm": "inversion",
        "scalar_rel": max_z >= 40,
        "v0_eV": float(cluster.V0_eV),
        "imfp_A": float(imfp_A),
        "core_level": core_level,
        "ke_eV": float(ke_eV),
        "theta_deg": _TH_POLAR.tolist(),
        "out_npz": str(out_npz),
    }
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(run_dir / "mpl"))
    rc, out, err, total_ms, rss_mib = _run_subprocess_timed_safe(
        [sys.executable, "-c", _MSSPEC_WORKER_CODE, json.dumps(cfg)],
        cwd=run_dir,
        env=env,
        timeout_s=_EXT_TIMEOUT_S,
    )
    if rc != 0 or not out_npz.exists():
        raise RuntimeError(f"MsSpec MI failed rc={rc}: {(err or out)[-600:]}")
    npz = np.load(out_npz)
    ms_inten = np.asarray(npz["intensity"], dtype=np.float64).ravel()
    calc_ms = float(npz["wall_ms"][0]) if "wall_ms" in npz else total_ms
    if ms_inten.size != _TH_POLAR.size or not np.all(np.isfinite(ms_inten)):
        raise RuntimeError(f"MsSpec MI returned invalid values: shape={ms_inten.shape}")
    tl_path = run_dir / "work" / "output" / "tmatrix.tl"
    rad_path = run_dir / "work" / "output" / "tmatrix.rad"
    ph_pt = io_legacy.load_phagen_scattering_inputs(
        tl_path=tl_path,
        rad_path=rad_path if rad_path.exists() else None,
        energies_ext_eV=[float(ke_eV)],
        cluster=cluster,
        v0_eV=cluster.V0_eV,
        imfp_A=imfp_A,
        l_max=6,
        per_atom=True,
    )
    return ms_inten, ph_pt, calc_ms, rss_mib


def _run_benchmark() -> Dict[str, Any]:
    hw = _collect_hardware_info()
    taris_py = ttp._find_taris_python()
    edac_bin = ttp._find_edac_bin()
    msspec_src = ttp._find_msspec_src()
    mscd_bin, mscd_ps_cu, mscd_rm_cu3p = _find_mscd_local()

    # Check MSCD Cu phase/radma energy bounds
    mscd_e_min = None
    mscd_e_max = None
    if mscd_ps_cu is not None and mscd_rm_cu3p is not None:
        ps_d = io_legacy.parse_mscd_phase_file(mscd_ps_cu)
        rm_d = io_legacy.parse_mscd_rmat_file(mscd_rm_cu3p)
        e_ps_min = float(ps_d["energies_int_eV"][0])
        e_ps_max = float(ps_d["energies_int_eV"][-1])
        # k_int_A in A^-1 -> E_int_eV = (k * BOHR_A)^2 * (HARTREE_EV / 2)
        rm_e_int = (np.asarray(rm_d["k_int_A"], dtype=np.float64) * _BOHR_A) ** 2 * (_HARTREE_EV * 0.5)
        mscd_e_min = max(e_ps_min, float(rm_e_int.min())) - 10.5
        mscd_e_max = min(e_ps_max, float(rm_e_int.max())) - 10.5

    cuda_avail = bool(kp.gpu_info().get("cuda_available", False)) if hasattr(kp, "gpu_info") else False
    cold_cuda_init_ms: Optional[float] = None
    if cuda_avail:
        cl_warm = kp.cu_111(radius=3.0, core_level="3p", emitter_depth_layers=1, l_max=6, temperature_K=0.0)
        t0 = time.perf_counter()
        kp.Simulation(
            cl_warm,
            potential_config=kp.PotentialConfig(l_max=6, thermal_model="static", include_zpm=False, device="gpu"),
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="gpu"),
            solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="gpu"),
            post_config=kp.PostConfig(device="gpu"),
        ).run([150.0], _TH_POLAR, _PH_POLAR)
        cold_cuda_init_ms = (time.perf_counter() - t0) * 1000.0

    software_versions: Dict[str, Any] = {
        "korringa": getattr(kp, "__version__", "unknown"),
        "taris": "unavailable",
        "edac_bin": str(edac_bin) if edac_bin else None,
        "msspec_src": str(msspec_src) if msspec_src else None,
        "mscd_bin": str(mscd_bin) if mscd_bin else None,
        "mscd_cu_phase": str(mscd_ps_cu) if mscd_ps_cu else None,
        "mscd_cu_radma": str(mscd_rm_cu3p) if mscd_rm_cu3p else None,
        "mscd_cu3p_ek_range_eV": [mscd_e_min, mscd_e_max] if mscd_e_min is not None else None,
    }

    report: Dict[str, Any] = {
        "schema_version": "korringa.pub1_cross_code/v1",
        "hardware": hw,
        "software": software_versions,
        "cold_cuda_init_ms": cold_cuda_init_ms,
        "scan_grid": {
            "scan": "polar",
            "theta_deg": _TH_POLAR.tolist(),
            "phi_deg": 0.0,
            "l_max": 6,
            "pendry_vi_eV": _VI_PENDRY,
        },
        "shared_phase_tier_a": {},
        "taris_e2e_parity": {},
        "finite_temp_brouder_dw": {},
    }

    with tempfile.TemporaryDirectory(prefix="kor_pub1_") as tmpd:
        tmp = Path(tmpd)

        # ------------------------------------------------------------------
        # 1. Shared-phase Tier-A parity (Cu 3p, Ag 3d, MgO O 1s @ 35/150/500 eV)
        # ------------------------------------------------------------------
        for spec in _tier_a_specs():
            sys_id = spec["id"]
            cl = spec["builder"](0.0)
            sys_entry: Dict[str, Any] = {
                "label": spec["label"],
                "n_atoms": int(cl.n_atoms),
                "core_level": spec["core_level"],
                "l_max": int(cl.l_max),
                "V0_eV": float(cl.V0_eV),
                "energies": {},
            }
            for ke in _ENERGIES_CROSS:
                imfp = float(tpp2m_imfp_A(ke, material=spec["material"]))
                e_key = f"{int(ke)}eV"
                e_rec: Dict[str, Any] = {
                    "ke_eV": float(ke),
                    "imfp_A": imfp,
                    "korringa_cpu_vs_gpu": {},
                    "edac": None,
                    "msspec_mi": None,
                    "mscd_v137_ra2": None,
                }
                pot_cpu = kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="cpu")
                prop_cpu = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
                solv_lu_cpu = kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu")
                post_cpu = kp.PostConfig(apply_snell_jacobian=False, device="cpu")

                # Native korringa CPU vs CUDA warm timing
                r_nat_cpu, t_nat_cpu = _time_warm(
                    lambda: kp.Simulation(cl, potential_config=pot_cpu, propagator_config=prop_cpu, solver_config=solv_lu_cpu, post_config=post_cpu).run([ke], _TH_POLAR, _PH_POLAR)
                )
                e_rec["korringa_native_cpu"] = {
                    "timing": t_nat_cpu,
                    "rss_mib": _rss_mib(),
                }
                if cuda_avail:
                    pot_gpu = kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="gpu")
                    prop_gpu = kp.PropagatorConfig(mode="pair_rtr", device="gpu")
                    solv_lu_gpu = kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="gpu")
                    solv_fg_gpu = kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="fp64", tol=1e-10, thermal_tmatrix=False, device="gpu")
                    post_gpu = kp.PostConfig(apply_snell_jacobian=False, device="gpu")
                    r_nat_gpu_lu, t_nat_gpu_lu = _time_warm(
                        lambda: kp.Simulation(cl, potential_config=pot_gpu, propagator_config=prop_gpu, solver_config=solv_lu_gpu, post_config=post_gpu).run([ke], _TH_POLAR, _PH_POLAR)
                    )
                    r_nat_gpu_fg, t_nat_gpu_fg = _time_warm(
                        lambda: kp.Simulation(cl, potential_config=pot_gpu, propagator_config=prop_gpu, solver_config=solv_fg_gpu, post_config=post_gpu).run([ke], _TH_POLAR, _PH_POLAR)
                    )
                    e_rec["korringa_cpu_vs_gpu"] = {
                        "dense_lu": {**_compare(_TH_POLAR, r_nat_gpu_lu.intensity, r_nat_cpu.intensity), "timing_gpu": t_nat_gpu_lu},
                        "fgmres_p3_ord2": {**_compare(_TH_POLAR, r_nat_gpu_fg.intensity, r_nat_cpu.intensity), "timing_gpu": t_nat_gpu_fg},
                        "vram_used_mib": float(kp.gpu_info().get("vram_used_mib", 0.0)),
                    }

                # 1a. EDAC (exact, shared MT phases)
                if edac_bin is not None:
                    try:
                        ed_dir = tmp / f"edac_{sys_id}_{int(ke)}"
                        ed_pt = ttp._extract_edac_mt_phases(edac_bin, cl, ke, imfp, ed_dir / "pt")
                        ed_int, ed_wall_ms, ed_rss_mib = _run_edac_scan_timed(
                            edac_bin, cl, ke, _TH_POLAR, imfp, "exact", 0.0, ed_dir / "ex"
                        )
                        k_raw, t_k_cpu = _time_warm(
                            lambda: kp.Simulation(
                                cl, external_phases=ed_pt, potential_config=pot_cpu, propagator_config=prop_cpu,
                                solver_config=solv_lu_cpu, post_config=kp.PostConfig(apply_snell_jacobian=False, device="cpu"),
                            ).run([ke], _TH_POLAR, _PH_POLAR)
                        )
                        k_jac = kp.Simulation(
                            cl, external_phases=ed_pt, potential_config=pot_cpu, propagator_config=prop_cpu,
                            solver_config=solv_lu_cpu, post_config=kp.PostConfig(apply_snell_jacobian=True, device="cpu"),
                        ).run([ke], _TH_POLAR, _PH_POLAR)
                        ed_rec: Dict[str, Any] = {
                            "status": "ok",
                            "mode": "exact",
                            "edac_wall_ms": ed_wall_ms,
                            "edac_peak_rss_mib": ed_rss_mib,
                            "korringa_cpu_timing": t_k_cpu,
                            "shared_raw_cpu": _compare(_TH_POLAR, k_raw.intensity, ed_int),
                            "shared_snell_jacobian_cpu": _compare(_TH_POLAR, k_jac.intensity, ed_int),
                        }
                        if cuda_avail:
                            k_jac_gpu, t_k_gpu = _time_warm(
                                lambda: kp.Simulation(
                                    cl, external_phases=ed_pt,
                                    potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="gpu"),
                                    propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="gpu"),
                                    solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="gpu"),
                                    post_config=kp.PostConfig(apply_snell_jacobian=True, device="gpu"),
                                ).run([ke], _TH_POLAR, _PH_POLAR)
                            )
                            ed_rec["korringa_gpu_timing"] = t_k_gpu
                            ed_rec["shared_snell_jacobian_gpu"] = _compare(_TH_POLAR, k_jac_gpu.intensity, ed_int)
                        e_rec["edac"] = ed_rec
                    except Exception as exc:
                        e_rec["edac"] = {"status": "error", "reason": str(exc)[:300]}
                else:
                    e_rec["edac"] = {"status": "skipped", "reason": "EDAC binary not found"}

                # 1b. MsSpec (MI, T=0 K, shared PHAGEN)
                if msspec_src is not None:
                    try:
                        ms_dir = tmp / f"msspec_{sys_id}_{int(ke)}"
                        ms_int, ph_pt, ms_wall_ms, ms_rss_mib = _run_msspec_mi(
                            msspec_src, cl, spec["core_level"], ke, imfp, ms_dir
                        )
                        k_ms_cpu, t_k_ms_cpu = _time_warm(
                            lambda: kp.Simulation(
                                cl, external_phases=ph_pt, potential_config=pot_cpu, propagator_config=prop_cpu,
                                solver_config=solv_lu_cpu, post_config=kp.PostConfig(device="cpu"),
                            ).run([ke], _TH_POLAR, _PH_POLAR)
                        )
                        ms_rec: Dict[str, Any] = {
                            "status": "ok",
                            "mode": "MI_T0",
                            "msspec_wall_ms": ms_wall_ms,
                            "msspec_peak_rss_mib": ms_rss_mib,
                            "korringa_cpu_timing": t_k_ms_cpu,
                            "shared_phagen_cpu": _compare(_TH_POLAR, k_ms_cpu.intensity, ms_int),
                        }
                        if cuda_avail:
                            k_ms_gpu, t_k_ms_gpu = _time_warm(
                                lambda: kp.Simulation(
                                    cl, external_phases=ph_pt,
                                    potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="gpu"),
                                    propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="gpu"),
                                    solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="gpu"),
                                    post_config=kp.PostConfig(device="gpu"),
                                ).run([ke], _TH_POLAR, _PH_POLAR)
                            )
                            ms_rec["korringa_gpu_timing"] = t_k_ms_gpu
                            ms_rec["shared_phagen_gpu"] = _compare(_TH_POLAR, k_ms_gpu.intensity, ms_int)
                        e_rec["msspec_mi"] = ms_rec
                    except Exception as exc:
                        e_rec["msspec_mi"] = {"status": "error", "reason": str(exc)[:300]}
                else:
                    e_rec["msspec_mi"] = {"status": "skipped", "reason": "MsSpec/ASE not found"}

                # 1c. MSCD v1.37 (RA=2, ms_order=8, T=0 K)
                if not spec["mscd_available"]:
                    e_rec["mscd_v137_ra2"] = {"status": "skipped", "reason": "MSCD built-in phase/radma files unavailable for this system"}
                elif mscd_bin is None or mscd_ps_cu is None or mscd_rm_cu3p is None:
                    e_rec["mscd_v137_ra2"] = {"status": "skipped", "reason": "MSCD binary or Cu phase/radma files not found"}
                elif mscd_e_min is not None and mscd_e_max is not None and (ke < mscd_e_min or ke > mscd_e_max):
                    e_rec["mscd_v137_ra2"] = {
                        "status": "skipped",
                        "reason": f"E_k={ke:.1f} eV outside pscu/rmcu3p overlap [{mscd_e_min:.1f}, {mscd_e_max:.1f}] eV",
                    }
                else:
                    try:
                        mc_dir = tmp / f"mscd_{sys_id}_{int(ke)}"
                        mc_dir.mkdir(parents=True, exist_ok=True)
                        (mc_dir / "pscu.txt").write_text(mscd_ps_cu.read_text(encoding="utf-8").replace("\r\n", "\n"), encoding="utf-8")
                        (mc_dir / "rmcu3p.txt").write_text(mscd_rm_cu3p.read_text(encoding="utf-8").replace("\r\n", "\n"), encoding="utf-8")
                        deck = io_legacy.generate_mscd_deck(
                            cl,
                            scan="polar",
                            ke_eV=ke,
                            energies_eV=[ke],
                            theta_deg=_TH_POLAR,
                            phi_deg=0.0,
                            phase_files=["pscu.txt"],
                            rmat_file="rmcu3p.txt",
                            out_file="mscd_out.txt",
                            ms_order=8,
                            ra_order=2,
                            imfp_A=imfp,
                        )
                        (mc_dir / "mscd_in.txt").write_text(deck, encoding="utf-8")
                        rc, out, err, mc_wall_ms, mc_rss_mib = _run_subprocess_timed_safe(
                            [str(mscd_bin), "mscd_in.txt"], cwd=mc_dir, timeout_s=_EXT_TIMEOUT_S
                        )
                        if rc != 0 or not (mc_dir / "mscd_out.txt").exists():
                            raise RuntimeError(f"MSCD failed rc={rc}: {(err or out)[-400:]}")
                        parsed_mc = io_legacy.parse_mscd_output(mc_dir / "mscd_out.txt")
                        mc_int = np.asarray(parsed_mc["intensity"], dtype=np.float64).ravel()
                        mc_pt = io_legacy.load_mscd_scattering_inputs(
                            phase_files={"Cu": mscd_ps_cu},
                            rmat_file=mscd_rm_cu3p,
                            energies_ext_eV=[ke],
                            cluster=cl,
                            v0_eV=cl.V0_eV,
                            imfp_A=imfp,
                            l_max=6,
                        )
                        k_mc_cpu, t_k_mc_cpu = _time_warm(
                            lambda: kp.Simulation(
                                cl, external_phases=mc_pt, potential_config=pot_cpu, propagator_config=prop_cpu,
                                solver_config=solv_lu_cpu, post_config=kp.PostConfig(device="cpu"),
                            ).run([ke], _TH_POLAR, _PH_POLAR)
                        )
                        mc_rec: Dict[str, Any] = {
                            "status": "ok",
                            "mode": "RA2_ms8_T0",
                            "mscd_wall_ms": mc_wall_ms,
                            "mscd_peak_rss_mib": mc_rss_mib,
                            "korringa_cpu_timing": t_k_mc_cpu,
                            "shared_phases_cpu": _compare(_TH_POLAR, k_mc_cpu.intensity, mc_int),
                        }
                        if cuda_avail:
                            k_mc_gpu, t_k_mc_gpu = _time_warm(
                                lambda: kp.Simulation(
                                    cl, external_phases=mc_pt,
                                    potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="gpu"),
                                    propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="gpu"),
                                    solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="gpu"),
                                    post_config=kp.PostConfig(device="gpu"),
                                ).run([ke], _TH_POLAR, _PH_POLAR)
                            )
                            mc_rec["korringa_gpu_timing"] = t_k_mc_gpu
                            mc_rec["shared_phases_gpu"] = _compare(_TH_POLAR, k_mc_gpu.intensity, mc_int)
                        e_rec["mscd_v137_ra2"] = mc_rec
                    except Exception as exc:
                        e_rec["mscd_v137_ra2"] = {"status": "error", "reason": str(exc)[:300]}

                sys_entry["energies"][e_key] = e_rec
                print(
                    f"[Tier-A] {sys_id} {e_key}: "
                    f"EDAC_Rp={e_rec['edac'].get('shared_snell_jacobian_cpu', {}).get('pendry_rp', 'N/A')} "
                    f"MsSpec_Rp={e_rec['msspec_mi'].get('shared_phagen_cpu', {}).get('pendry_rp', 'N/A')} "
                    f"MSCD_Rp={e_rec['mscd_v137_ra2'].get('shared_phases_cpu', {}).get('pendry_rp', 'N/A')}",
                    flush=True,
                )
            report["shared_phase_tier_a"][sys_id] = sys_entry

        # ------------------------------------------------------------------
        # 2. Live Taris v0.1.7 end-to-end parity (35, 150, 500, 1000 eV)
        # ------------------------------------------------------------------
        if taris_py is not None:
            added_t = bool(str(taris_py)) and str(taris_py) not in sys.path
            if added_t:
                sys.path.insert(0, str(taris_py))
            try:
                import taris  # type: ignore[import-not-found]

                software_versions["taris"] = getattr(taris, "__version__", "unknown")
                taris_gpu_ok = bool(hasattr(taris, "gpu_available") and taris.gpu_available())
                software_versions["taris_gpu_available"] = taris_gpu_ok

                taris_specs = [
                    {
                        "id": "cu_111_1s",
                        "label": "Cu(111) 1s",
                        "core_level": "1s",
                        "builder": lambda: kp.cu_111(radius=3.0, core_level="1s", emitter_depth_layers=1, l_max=6, temperature_K=0.0),
                    },
                    *_tier_a_specs(),
                ]

                calc_cpu = taris.Calculator(
                    spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=6
                )
                calc_gpu = (
                    taris.Calculator(
                        spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=6, backend="gpu"
                    )
                    if (taris_gpu_ok and cuda_avail)
                    else None
                )

                for spec in taris_specs:
                    sys_id = spec["id"]
                    cl = spec["builder"]() if sys_id == "cu_111_1s" else spec["builder"](0.0)
                    t_entry: Dict[str, Any] = {
                        "label": spec["label"],
                        "n_atoms": int(cl.n_atoms),
                        "core_level": spec["core_level"],
                        "energies": {},
                    }
                    for ke in _ENERGIES_TARIS:
                        e_key = f"{int(ke)}eV"
                        t0_t = time.perf_counter()
                        t_res = calc_cpu.calculate(cl.to_taris(), kinetic_energy=[ke], level=spec["core_level"])
                        taris_cpu_ms = (time.perf_counter() - t0_t) * 1000.0

                        cl_mem, pt_mem = kp.from_taris((cl, t_res))
                        bp = tmp / f"taris_{sys_id}_{int(ke)}.npz"
                        t_res.export_korringa(bp, t_convention="edac")
                        cl_bp, pt_bp = kp.from_taris(bp, cluster=cl)

                        pot_t = kp.PotentialConfig(l_max=6, thermal_model="static", include_zpm=False, device="cpu")
                        prop_t = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
                        solv_lu = kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu")
                        solv_rec = kp.SolverConfig(formulation="reciprocity", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu")
                        post_t = kp.PostConfig(device="cpu")

                        r_mem, t_mem = _time_warm(
                            lambda: kp.Simulation(cl_mem, external_phases=pt_mem, potential_config=pot_t, propagator_config=prop_t, solver_config=solv_lu, post_config=post_t).run([ke], _TH_POLAR, _PH_POLAR)
                        )
                        r_rec = kp.Simulation(cl_mem, external_phases=pt_mem, potential_config=pot_t, propagator_config=prop_t, solver_config=solv_rec, post_config=post_t).run([ke], _TH_POLAR, _PH_POLAR)
                        r_bp, t_bp = _time_warm(
                            lambda: kp.Simulation(cl_bp, external_phases=pt_bp, potential_config=pot_t, propagator_config=prop_t, solver_config=solv_lu, post_config=post_t).run([ke], _TH_POLAR, _PH_POLAR)
                        )

                        kt = complex(np.asarray(t_res.tmatrix.k_tilde_angstrom, dtype=np.complex128).ravel()[0])
                        v0_snell = float(np.asarray(t_res.tmatrix.v0_snell_ev, dtype=np.float64).ravel()[0])
                        e_int_eff = max(float(ke) + v0_snell, 1e-9)
                        k_nr_re = math.sqrt(2.0 * e_int_eff / _HARTREE_EV) / _BOHR_A
                        k_rel_re = math.sqrt(2.0 * e_int_eff / _HARTREE_EV * (1.0 + e_int_eff / (2.0 * _M_E_C2_EV))) / _BOHR_A

                        e_trec: Dict[str, Any] = {
                            "ke_eV": float(ke),
                            "taris_cpu_ms": taris_cpu_ms,
                            "k_tilde_angstrom_re": float(kt.real),
                            "k_tilde_angstrom_im": float(kt.imag),
                            "v0_snell_eV": v0_snell,
                            "k_nonrel_re_angstrom_inv": float(k_nr_re),
                            "k_analytic_rel_re_angstrom_inv": float(k_rel_re),
                            "rel_vs_nonrel_dk_over_k": float((kt.real - k_nr_re) / max(k_nr_re, 1e-30)),
                            "rel_vs_analytic_rel_err": float(abs(kt.real - k_rel_re) / max(k_rel_re, 1e-30)),
                            "korringa_mem_timing": t_mem,
                            "korringa_npz_timing": t_bp,
                            "in_memory_vs_npz": _compare(_TH_POLAR, r_mem.intensity, r_bp.intensity),
                            "forward_vs_reciprocity": _compare(_TH_POLAR, r_mem.intensity, r_rec.intensity),
                            "zero_copy_cuda_device_ptrs": None,
                        }

                        if calc_gpu is not None:
                            t0_tg = time.perf_counter()
                            t_res_g = calc_gpu.calculate(cl.to_taris(), kinetic_energy=[ke], level=spec["core_level"])
                            taris_gpu_ms = (time.perf_counter() - t0_tg) * 1000.0
                            if hasattr(t_res_g.tmatrix, "device_ptrs"):
                                cl_dev, pt_dev = kp.from_taris((cl, t_res_g), keep_device_ptrs=True)
                                r_dev, t_dev = _time_warm(
                                    lambda: kp.simulate(
                                        cl_dev, [ke], _TH_POLAR, _PH_POLAR,
                                        external_phases=pt_dev, device="gpu",
                                        solver_config=kp.SolverConfig(precision="fp64", thermal_tmatrix=False, tol=1e-8, device="gpu"),
                                    )
                                )
                                dev_used = bool(r_dev.metadata.get("taris_device_scan_used", False))
                                e_trec["zero_copy_cuda_device_ptrs"] = {
                                    "status": "ok",
                                    "taris_gpu_ms": taris_gpu_ms,
                                    "taris_device_scan_used": dev_used,
                                    "korringa_gpu_timing": t_dev,
                                    "vs_host_in_memory": _compare(_TH_POLAR, r_dev.intensity, r_mem.intensity),
                                }
                            else:
                                e_trec["zero_copy_cuda_device_ptrs"] = {
                                    "status": "skipped",
                                    "reason": "Taris tmatrix.device_ptrs() unavailable",
                                }
                        else:
                            e_trec["zero_copy_cuda_device_ptrs"] = {
                                "status": "skipped",
                                "reason": "Taris GPU or korringa CUDA unavailable",
                            }

                        t_entry["energies"][e_key] = e_trec
                        zc = e_trec["zero_copy_cuda_device_ptrs"] or {}
                        print(
                            f"[Taris] {sys_id} {e_key}: "
                            f"mem_vs_npz_Rp={e_trec['in_memory_vs_npz']['pendry_rp']:.2e} "
                            f"fwd_rec_Rp={e_trec['forward_vs_reciprocity']['pendry_rp']:.2e} "
                            f"zc_used={zc.get('taris_device_scan_used')} "
                            f"zc_Rp={zc.get('vs_host_in_memory', {}).get('pendry_rp', 'N/A')} "
                            f"dk/k={e_trec['rel_vs_nonrel_dk_over_k']:.3e}",
                            flush=True,
                        )
                    report["taris_e2e_parity"][sys_id] = t_entry
            finally:
                if added_t and str(taris_py) in sys.path:
                    sys.path.remove(str(taris_py))
        else:
            report["taris_e2e_parity"] = {"status": "skipped", "reason": "Taris python path not found"}

        # ------------------------------------------------------------------
        # 3. Finite-temperature Brouder Debye-Waller check (Cu(111) 3p)
        # ------------------------------------------------------------------
        cl_0 = kp.cu_111(radius=3.0, core_level="3p", emitter_depth_layers=1, l_max=6, temperature_K=0.0)
        cl_300 = kp.cu_111(radius=3.0, core_level="3p", emitter_depth_layers=1, l_max=6, temperature_K=300.0)
        for ke in (150.0, 500.0):
            imfp = float(tpp2m_imfp_A(ke, material="Cu"))
            e_key = f"{int(ke)}eV"
            r_k0 = kp.Simulation(
                cl_0,
                potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="cpu"),
                propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu"),
                post_config=kp.PostConfig(device="cpu"),
            ).run([ke], _TH_POLAR, _PH_POLAR)
            r_k300_nozpm = kp.Simulation(
                cl_300,
                potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="brouder", include_zpm=False, device="cpu"),
                propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=True, device="cpu"),
                post_config=kp.PostConfig(device="cpu"),
            ).run([ke], _TH_POLAR, _PH_POLAR)
            r_k300_zpm = kp.Simulation(
                cl_300,
                potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="brouder", include_zpm=True, device="cpu"),
                propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=True, device="cpu"),
                post_config=kp.PostConfig(device="cpu"),
            ).run([ke], _TH_POLAR, _PH_POLAR)

            dw_rec: Dict[str, Any] = {
                "ke_eV": float(ke),
                "debye_temp_K": float(cl_300.species[0].debye_temp_K),
                "imfp_A": imfp,
                "korringa_native_300_vs_0_nozpm": {
                    **_compare(_TH_POLAR, r_k300_nozpm.intensity, r_k0.intensity),
                    "mean_ratio_300_over_0": float(np.mean(r_k300_nozpm.intensity) / np.mean(r_k0.intensity)),
                },
                "korringa_native_300_vs_0_zpm": {
                    **_compare(_TH_POLAR, r_k300_zpm.intensity, r_k0.intensity),
                    "mean_ratio_300_over_0": float(np.mean(r_k300_zpm.intensity) / np.mean(r_k0.intensity)),
                },
                "edac_comparison": None,
            }
            if edac_bin is not None:
                dw_dir = tmp / f"dw_edac_cu3p_{int(ke)}"
                ed_pt = ttp._extract_edac_mt_phases(edac_bin, cl_0, ke, imfp, dw_dir / "pt")
                ed_0, ed0_ms, ed0_rss = _run_edac_scan_timed(edac_bin, cl_0, ke, _TH_POLAR, imfp, "exact", 0.0, dw_dir / "t0")
                ed_300, ed300_ms, ed300_rss = _run_edac_scan_timed(edac_bin, cl_300, ke, _TH_POLAR, imfp, "exact", 300.0, dw_dir / "t300")
                k_ed0 = kp.Simulation(
                    cl_0, external_phases=ed_pt,
                    potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="cpu"),
                    propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                    solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu"),
                    post_config=kp.PostConfig(apply_snell_jacobian=True, device="cpu"),
                ).run([ke], _TH_POLAR, _PH_POLAR)
                k_ed300_nozpm = kp.Simulation(
                    cl_300, external_phases=ed_pt,
                    potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="brouder", include_zpm=False, device="cpu"),
                    propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                    solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=True, device="cpu"),
                    post_config=kp.PostConfig(apply_snell_jacobian=True, device="cpu"),
                ).run([ke], _TH_POLAR, _PH_POLAR)
                k_ed300_zpm = kp.Simulation(
                    cl_300, external_phases=ed_pt,
                    potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="brouder", include_zpm=True, device="cpu"),
                    propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                    solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=True, device="cpu"),
                    post_config=kp.PostConfig(apply_snell_jacobian=True, device="cpu"),
                ).run([ke], _TH_POLAR, _PH_POLAR)
                dw_rec["edac_comparison"] = {
                    "edac_t0_wall_ms": ed0_ms,
                    "edac_t300_wall_ms": ed300_ms,
                    "edac_t300_rss_mib": ed300_rss,
                    "edac_300_vs_0": {
                        **_compare(_TH_POLAR, ed_300, ed_0),
                        "mean_ratio_300_over_0": float(np.mean(ed_300) / np.mean(ed_0)),
                    },
                    "korringa_shared_t0_vs_edac_t0": _compare(_TH_POLAR, k_ed0.intensity, ed_0),
                    "korringa_shared_t300_nozpm_vs_edac_t300": _compare(_TH_POLAR, k_ed300_nozpm.intensity, ed_300),
                    "korringa_shared_t300_zpm_vs_edac_t300": _compare(_TH_POLAR, k_ed300_zpm.intensity, ed_300),
                    "korringa_shared_t300_nozpm_mean_ratio": float(np.mean(k_ed300_nozpm.intensity) / np.mean(k_ed0.intensity)),
                    "korringa_shared_t300_zpm_mean_ratio": float(np.mean(k_ed300_zpm.intensity) / np.mean(k_ed0.intensity)),
                    "damping_ratio_match_nozpm": _compare(
                        _TH_POLAR,
                        k_ed300_nozpm.intensity / np.maximum(k_ed0.intensity, 1e-30),
                        ed_300 / np.maximum(ed_0, 1e-30),
                    ),
                    "damping_ratio_match_zpm": _compare(
                        _TH_POLAR,
                        k_ed300_zpm.intensity / np.maximum(k_ed0.intensity, 1e-30),
                        ed_300 / np.maximum(ed_0, 1e-30),
                    ),
                }
                print(
                    f"[DW] Cu(111) 3p {e_key}: "
                    f"EDAC(300/0)={dw_rec['edac_comparison']['edac_300_vs_0']['mean_ratio_300_over_0']:.4f} "
                    f"Kor_nozpm={dw_rec['edac_comparison']['korringa_shared_t300_nozpm_mean_ratio']:.4f} "
                    f"(Rp_vs_EDAC300={dw_rec['edac_comparison']['korringa_shared_t300_nozpm_vs_edac_t300']['pendry_rp']:.4f}) "
                    f"Kor_zpm={dw_rec['edac_comparison']['korringa_shared_t300_zpm_mean_ratio']:.4f} "
                    f"(Rp_vs_EDAC300={dw_rec['edac_comparison']['korringa_shared_t300_zpm_vs_edac_t300']['pendry_rp']:.4f})",
                    flush=True,
                )
            report["finite_temp_brouder_dw"][e_key] = dw_rec

    report["peak_rss_self_mib"] = _rss_mib()
    ok_checks, checks = thresholds.check_report(report, require_all_tracks=False)
    global_finite_check = [c for c in checks if c.check_id == "global_finite"]
    report["validation"] = {
        "global_finite_passed": bool(global_finite_check[0].passed) if global_finite_check else False,
        "global_finite_observed": global_finite_check[0].observed if global_finite_check else "missing",
        "thresholds_ok": bool(ok_checks),
    }
    if not report["validation"]["global_finite_passed"]:
        raise RuntimeError(f"Non-finite values detected: {global_finite_check[0].detail}")

    _OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    _OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {_OUT_JSON} (global_finite={report['validation']['global_finite_passed']})", flush=True)
    return report


def main() -> int:
    t0 = time.perf_counter()
    _run_benchmark()
    print(f"Total benchmark runtime: {time.perf_counter() - t0:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
