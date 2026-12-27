"""VRAM-admitted, resume-capable multi-process batch sweep runner for `korringa`.

Implements high-throughput PED/XPD/PhD parameter sweeps with:
  - Proven fitted RTX A500 device-memory admission formula:
      ``M_mib(n) = 1.15 * (1.175 * b * n^2 / 2^20 + 338.0)``
    and conservative free-VRAM budget:
      ``B_vram = max(0, (free_mib - reserve_mib) / 1.15)``
    with ``reserve_mib = KORRINGA_VRAM_RESERVE_MIB`` (default ``256`` MiB).
  - ``largest_first`` job ordering to minimize tail stragglers.
  - Per-worker OpenMP/BLAS thread capping: ``max(1, hw_threads // max_workers)``.
  - Resume-from-disk with SHA-256 content keys, atomic ``.npz`` artifacts,
    atomic ``manifest.json``, and live ``progress.json``.
  - Per-job exception isolation (one failed job never aborts sibling jobs).

Runtime dependencies: strictly Python >=3.11 stdlib + NumPy at import time.
No ``ase``, ``scipy``, or ``pandas`` imports anywhere in this module.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .cache import KorringaCache, _atomic_write_bytes, _json_safe


BATCH_MANIFEST_SCHEMA = "korringa.batch_manifest/v1"
BATCH_PROGRESS_SCHEMA = "korringa.batch_progress/v1"
BATCH_SUMMARY_SCHEMA = "korringa.batch_summary/v1"

# Fitted RTX A500 device-memory model coefficients (from research_cpu_gpu_pipeline):
#   M_bytes = margin * (alpha * b * n^2 + beta_mib * 2^20)
_VRAM_SAFETY_MARGIN: float = 1.15
_VRAM_ALPHA: float = 1.175
_VRAM_BETA_MIB: float = 338.0
_DEFAULT_RESERVE_MIB: float = 256.0
_MIB_BYTES: float = float(1024 * 1024)

_VALID_DEVICES = frozenset({"auto", "cpu", "gpu", "cuda"})
_FP32_METHODS = frozenset({"dense_lu", "lu", "fp32", "dense_lu_fp32"})
_FP64_METHODS = frozenset({"fp64", "dense_lu_fp64"})
_LIGHT_METHODS = frozenset(
    {
        "single_scattering",
        "ss",
        "edgedp",
        "cbs",
        "born",
    }
)


@dataclass
class BatchJob:
    """Specification of a single independent PED/XPD/PhD simulation job."""

    job_id: str
    cluster: Any
    energies_eV: Sequence[float]
    theta_deg: Sequence[float]
    phi_deg: Sequence[float]
    config: Optional[Any] = None
    external_phases: Optional[Any] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class BatchResult:
    """Per-job outcome record produced by :func:`run_batch`."""

    job_id: str
    status: str  # "ok" | "cached" | "error"
    wall_ms: float
    device_used: str = "unknown"
    result_path: Optional[str] = None
    error: Optional[str] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": str(self.job_id),
            "status": str(self.status),
            "wall_ms": float(self.wall_ms),
            "device_used": str(self.device_used),
            "result_path": None if self.result_path is None else str(self.result_path),
            "error": None if self.error is None else str(self.error),
            "telemetry": _json_safe(dict(self.telemetry)),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BatchResult":
        return cls(
            job_id=str(data["job_id"]),
            status=str(data["status"]),
            wall_ms=float(data.get("wall_ms", 0.0)),
            device_used=str(data.get("device_used", "unknown")),
            result_path=None if data.get("result_path") is None else str(data["result_path"]),
            error=None if data.get("error") is None else str(data["error"]),
            telemetry=dict(data.get("telemetry") or {}),
        )


def _norm_method(method: str) -> str:
    return str(method).strip().lower().replace("-", "_")


def estimate_job_vram_mib(n_atoms: int, l_max: int, method: str = "auto") -> float:
    """Estimate peak GPU VRAM [MiB] for a single job using the fitted RTX A500 model.

    Uses ``1.15 * (1.175 * b * n^2 / 2^20 + 338.0)`` where ``n = n_atoms * (l_max + 1)^2``
    and ``b`` is bytes per stored matrix element (4 for FP16-stored/``auto``, 8 for FP32,
    16 for FP64). Lightweight matrix-free methods (``ss``, ``cbs``, ``edgedp``) reserve the
    context/workspace base footprint plus a small linear term.
    """
    n_at = int(n_atoms)
    lm = int(l_max)
    if n_at <= 0:
        raise ValueError(f"n_atoms must be > 0, got {n_atoms!r}")
    if lm < 0:
        raise ValueError(f"l_max must be >= 0, got {l_max!r}")

    n = n_at * (lm + 1) ** 2
    tok = _norm_method(method)
    if tok in _LIGHT_METHODS:
        # Context + small vector/edge workspace (no dense n x n matrix)
        return float(_VRAM_SAFETY_MARGIN * (_VRAM_BETA_MIB + 64.0 * n / _MIB_BYTES))

    if tok in _FP64_METHODS:
        bytes_per_elem = 16.0
    elif tok in _FP32_METHODS:
        bytes_per_elem = 8.0
    else:
        # "auto", "dense_lu_fp16", "fgmres*", etc. default to the fitted FP16-stored curve
        bytes_per_elem = 4.0

    mat_mib = (_VRAM_ALPHA * bytes_per_elem * float(n) * float(n)) / _MIB_BYTES
    return float(_VRAM_SAFETY_MARGIN * (mat_mib + _VRAM_BETA_MIB))


def _query_gpu_state() -> Tuple[bool, float]:
    """Return ``(cuda_available, free_vram_mib)`` without hard-failing when no GPU exists."""
    try:
        from . import _C  # type: ignore[attr-defined]

        if _C is not None and hasattr(_C, "gpu_info"):
            info = _C.gpu_info()
            avail = bool(info.get("cuda_available", False))
            free = float(info.get("vram_free_mib", 0.0))
            if not math.isfinite(free) or free < 0.0:
                free = 0.0
            return avail, free
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0].strip()
            free = float(first_line.split(",")[0].strip())
            if math.isfinite(free) and free >= 0.0:
                return True, free
    except Exception:
        pass

    return False, 0.0


def _compute_vram_budget_mib(
    free_mib: Optional[float] = None,
    reserve_mib: Optional[float] = None,
) -> Tuple[bool, float, float, float]:
    """Return ``(cuda_available, b_vram_mib, free_mib, reserve_mib)``."""
    if reserve_mib is None:
        raw = os.environ.get("KORRINGA_VRAM_RESERVE_MIB", str(_DEFAULT_RESERVE_MIB))
        try:
            res = max(0.0, float(raw))
        except ValueError:
            res = _DEFAULT_RESERVE_MIB
    else:
        res = max(0.0, float(reserve_mib))

    if free_mib is None:
        cuda_avail, free = _query_gpu_state()
    else:
        free = max(0.0, float(free_mib))
        cuda_avail = free > 0.0

    b_vram = max(0.0, (free - res) / _VRAM_SAFETY_MARGIN) if cuda_avail else 0.0
    return cuda_avail, float(b_vram), float(free), float(res)


def _detect_hw_threads() -> int:
    try:
        from . import _C  # type: ignore[attr-defined]

        if _C is not None and hasattr(_C, "cpu_info"):
            info = _C.cpu_info()
            hw = int(info.get("hw_threads", 0))
            if hw > 0:
                return hw
    except Exception:
        pass
    return max(1, int(os.cpu_count() or 1))


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    return cleaned.strip("._") or "job"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(_json_safe(dict(payload)), indent=2, sort_keys=False) + "\n"
    data = text.encode("utf-8")
    _atomic_write_bytes(path, lambda fh: fh.write(data))


def _save_simulation_result_npz_atomic(sim_res: Any, target_path: Path) -> Path:
    """Atomically write a ``SimulationResult`` to ``target_path`` (``.npz``)."""
    arrays: Dict[str, Any] = {
        "schema_version": np.array("korringa.result/v1"),
        "energies_eV": np.asarray(sim_res.energies_eV, dtype=np.float64),
        "theta_deg": np.asarray(sim_res.theta_deg, dtype=np.float64),
        "phi_deg": np.asarray(sim_res.phi_deg, dtype=np.float64),
        "intensity": np.asarray(sim_res.intensity, dtype=np.float64),
        "intensity_direct": np.asarray(sim_res.intensity_direct, dtype=np.float64),
        "chi": np.asarray(sim_res.chi, dtype=np.float64),
        "metadata_json": np.array(
            json.dumps(
                _json_safe(
                    {
                        "schema_version": "korringa.result/v1",
                        "scan_type": getattr(sim_res, "scan_type", "custom"),
                        "certificates": [asdict(c) for c in getattr(sim_res, "certificates", [])],
                        "timings": getattr(sim_res, "timings", []),
                        "method_used": getattr(sim_res, "method_used", "unknown"),
                        "formulation_used": getattr(sim_res, "formulation_used", "unknown"),
                        "propagator_used": getattr(sim_res, "propagator_used", "unknown"),
                        "simd_isa_used": getattr(sim_res, "simd_isa_used", "unknown"),
                        "device_used": getattr(sim_res, "device_used", "unknown"),
                        "metadata": getattr(sim_res, "metadata", {}),
                    }
                )
            )
        ),
    }
    pe = getattr(sim_res, "per_emitter_intensity", None)
    if pe is not None:
        arrays["per_emitter_intensity"] = np.asarray(pe, dtype=np.float64)
    da = getattr(sim_res, "detector_amps", None)
    if da is not None:
        arrays["detector_amps"] = np.asarray(da, dtype=np.complex128)

    _atomic_write_bytes(target_path, lambda fh: np.savez_compressed(fh, **arrays))
    return target_path


def _load_simulation_result_npz(path: Path) -> Any:
    """Reload a ``SimulationResult`` from an ``.npz`` file written by this module."""
    from . import SimulationResult

    with np.load(str(path), allow_pickle=False) as data:
        meta_blob: Dict[str, Any] = {}
        if "metadata_json" in data.files:
            meta_blob = json.loads(str(data["metadata_json"].item()))
        per_em = np.asarray(data["per_emitter_intensity"]) if "per_emitter_intensity" in data.files else None
        det_amps = np.asarray(data["detector_amps"]) if "detector_amps" in data.files else None
        return SimulationResult(
            scan_type=str(meta_blob.get("scan_type", "custom")),
            energies_eV=np.asarray(data["energies_eV"], dtype=np.float64),
            theta_deg=np.asarray(data["theta_deg"], dtype=np.float64),
            phi_deg=np.asarray(data["phi_deg"], dtype=np.float64),
            intensity=np.asarray(data["intensity"], dtype=np.float64),
            intensity_direct=np.asarray(data["intensity_direct"], dtype=np.float64),
            chi=np.asarray(data["chi"], dtype=np.float64),
            per_emitter_intensity=per_em,
            detector_amps=det_amps,
            certificates=meta_blob.get("certificates"),
            timings=meta_blob.get("timings"),
            metadata=meta_blob.get("metadata"),
        )


def _extract_method_from_config(config: Any) -> str:
    if config is None:
        return "auto"
    if isinstance(config, Mapping):
        solv = config.get("solver")
        if isinstance(solv, Mapping) and solv.get("method"):
            return str(solv["method"])
        if config.get("method"):
            return str(config["method"])
        return "auto"
    solv = getattr(config, "solver", None)
    if solv is not None and getattr(solv, "method", None):
        return str(solv.method)
    return "auto"


def _job_size_key(job: BatchJob) -> Tuple[int, int]:
    """Return ``(n_unknowns, n_energies)`` for ``largest_first`` sorting (``(-1, -1)`` if invalid)."""
    try:
        cl = job.cluster
        n_unk = getattr(cl, "n_unknowns", None)
        if n_unk is None:
            n_at = int(cl.n_atoms)
            lm = int(cl.l_max)
            n_unk = n_at * (lm + 1) ** 2
        n_e = len(job.energies_eV)
        return int(n_unk), int(n_e)
    except Exception:
        return -1, -1


def _compute_job_key(job: BatchJob, device: str) -> str:
    """Compute a deterministic SHA-256 key from a job's physics inputs."""
    cfg_norm: Any = None
    if job.config is not None:
        if hasattr(job.config, "as_dict"):
            cfg_norm = job.config.as_dict()
        elif isinstance(job.config, Mapping):
            cfg_norm = dict(job.config)
        else:
            cfg_norm = str(job.config)

    payload = (
        "korringa.batch_job/v1",
        job.cluster,
        np.asarray(job.energies_eV, dtype=np.float64),
        np.asarray(job.theta_deg, dtype=np.float64),
        np.asarray(job.phi_deg, dtype=np.float64),
        cfg_norm,
        job.external_phases,
        str(device).strip().lower(),
    )
    return KorringaCache.compute_key(payload)


def _normalize_config_kwargs(config: Any, assigned_device: str) -> Dict[str, Any]:
    """Convert ``BatchJob.config`` into fresh ``simulate()`` config kwargs with device set."""
    if config is None:
        return {}
    from .config import (
        FmmConfig,
        KorringaConfig,
        PostConfig,
        PotentialConfig,
        PropagatorConfig,
        SolverConfig,
    )

    if isinstance(config, KorringaConfig):
        cfg = KorringaConfig.from_dict(config.as_dict())
    elif isinstance(config, Mapping):
        cfg = KorringaConfig.from_dict(config)
    else:
        raise TypeError(f"Unsupported BatchJob.config type: {type(config).__name__}")

    # Apply admitted device without mutating caller's config object
    pot = PotentialConfig(**asdict(cfg.potential))
    prop = PropagatorConfig(**asdict(cfg.propagator))
    fmm = FmmConfig(**asdict(cfg.fmm))
    solv = SolverConfig(**asdict(cfg.solver))
    post = PostConfig(**asdict(cfg.post))
    for sub in (pot, prop, fmm, solv, post):
        sub.device = str(assigned_device)
    return {
        "potential_config": pot,
        "propagator_config": prop,
        "fmm_config": fmm,
        "solver_config": solv,
        "post_config": post,
    }


def _apply_thread_env(threads_per_worker: int) -> None:
    val = str(max(1, int(threads_per_worker)))
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[var] = val


def _execute_single_job(
    job: BatchJob,
    job_key: str,
    assigned_device: str,
    threads_per_worker: int,
    result_path_str: Optional[str],
    keep_in_memory: bool,
    extra_telemetry: Dict[str, Any],
) -> Dict[str, Any]:
    """Top-level picklable worker executing one :class:`BatchJob` with exception isolation."""
    _apply_thread_env(threads_per_worker)
    t0 = time.perf_counter()
    telemetry = dict(extra_telemetry)
    telemetry["job_key"] = job_key
    telemetry["threads_per_worker"] = int(threads_per_worker)
    telemetry["assigned_device"] = str(assigned_device)

    try:
        import korringa as _kp

        energies = np.asarray(job.energies_eV, dtype=np.float64).ravel()
        theta = np.asarray(job.theta_deg, dtype=np.float64)
        phi = np.asarray(job.phi_deg, dtype=np.float64)
        if energies.size == 0 or not np.all(np.isfinite(energies)):
            raise ValueError(f"Job {job.job_id!r}: energies_eV must be non-empty and finite")
        if np.any(energies <= 0.0):
            raise ValueError(f"Job {job.job_id!r}: energies_eV must be strictly positive")
        if theta.size == 0 or phi.size == 0:
            raise ValueError(f"Job {job.job_id!r}: theta_deg and phi_deg must be non-empty")
        if not np.all(np.isfinite(theta)) or not np.all(np.isfinite(phi)):
            raise ValueError(f"Job {job.job_id!r}: theta_deg and phi_deg must be finite")

        sim_kw = _normalize_config_kwargs(job.config, assigned_device)
        if job.external_phases is not None:
            sim_kw["external_phases"] = job.external_phases

        sim_res = _kp.simulate(
            job.cluster,
            energies,
            theta,
            phi,
            device=assigned_device,
            **sim_kw,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        dev_used = str(getattr(sim_res, "device_used", assigned_device))

        saved_path: Optional[str] = None
        if result_path_str is not None:
            saved_path = str(_save_simulation_result_npz_atomic(sim_res, Path(result_path_str)))

        telemetry.update(
            {
                "n_atoms": int(getattr(job.cluster, "n_atoms", 0)),
                "l_max": int(getattr(job.cluster, "l_max", 0)),
                "n_energies": int(energies.size),
                "method_used": str(getattr(sim_res, "method_used", "unknown")),
                "formulation_used": str(getattr(sim_res, "formulation_used", "unknown")),
                "solve_ms": float(getattr(sim_res, "solve_ms", 0.0)),
                "iterations": int(getattr(sim_res, "iterations", 0)),
                "gpu_vram_mib": float(getattr(sim_res, "gpu_vram_mib", 0.0)),
                "host_rss_mib": float(getattr(sim_res, "host_rss_mib", 0.0)),
            }
        )
        if job.metadata:
            telemetry["job_metadata"] = _json_safe(dict(job.metadata))

        return {
            "job_id": str(job.job_id),
            "job_key": job_key,
            "status": "ok",
            "wall_ms": float(wall_ms),
            "device_used": dev_used,
            "result_path": saved_path,
            "error": None,
            "telemetry": telemetry,
            "result_obj": sim_res if keep_in_memory else None,
        }
    except Exception as exc:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "job_id": str(job.job_id),
            "job_key": job_key,
            "status": "error",
            "wall_ms": float(wall_ms),
            "device_used": str(assigned_device),
            "result_path": None,
            "error": f"{type(exc).__name__}: {exc}",
            "telemetry": telemetry,
            "result_obj": None,
        }


def load_batch_manifest(path: Union[str, Path]) -> Dict[str, Any]:
    """Load and lightly validate a batch ``manifest.json`` file."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in batch manifest {p}, got {type(data).__name__}")
    schema = data.get("schema")
    if schema is not None and not str(schema).startswith("korringa.batch_manifest"):
        raise ValueError(f"Unexpected batch manifest schema {schema!r} in {p}")
    return data


def _write_progress(
    progress_file: Optional[Path],
    *,
    n_total: int,
    n_ok: int,
    n_cached: int,
    n_error: int,
    n_in_flight: int,
    n_pending: int,
    t_start: float,
    b_vram_mib: float,
    free_mib: float,
    reserve_mib: float,
    in_flight_vram_mib: float,
    threads_per_worker: int,
    max_workers: int,
    completed: bool,
    last_job_id: Optional[str] = None,
    last_status: Optional[str] = None,
) -> None:
    if progress_file is None:
        return
    elapsed = max(0.0, time.perf_counter() - t_start)
    n_done = n_ok + n_cached + n_error
    payload = {
        "schema": BATCH_PROGRESS_SCHEMA,
        "n_total": int(n_total),
        "n_done": int(n_done),
        "n_ok": int(n_ok),
        "n_cached": int(n_cached),
        "n_error": int(n_error),
        "n_in_flight": int(n_in_flight),
        "n_pending": int(n_pending),
        "elapsed_s": float(elapsed),
        "throughput_jobs_per_s": float(n_done / elapsed) if elapsed > 0.0 else 0.0,
        "b_vram_mib": float(b_vram_mib),
        "free_vram_mib": float(free_mib),
        "reserve_vram_mib": float(reserve_mib),
        "in_flight_vram_mib": float(in_flight_vram_mib),
        "threads_per_worker": int(threads_per_worker),
        "max_workers": int(max_workers),
        "completed": bool(completed),
        "last_job_id": last_job_id,
        "last_status": last_status,
        "updated_at": _utc_now_iso(),
    }
    _atomic_write_json(progress_file, payload)


def _admit_device(
    requested_device: str,
    cuda_avail: bool,
    need_mib: float,
    b_vram_mib: float,
    in_flight_vram_mib: float,
    n_in_flight: int,
) -> Tuple[Optional[str], float, Optional[str]]:
    """Decide whether to launch a job now on GPU/CPU or wait for VRAM to free.

    Returns ``(assigned_device, reserved_vram_mib, note)``.
    If ``assigned_device is None``, the caller should wait for an in-flight GPU job
    to complete before retrying admission.
    """
    if requested_device == "cpu" or not cuda_avail:
        return "cpu", 0.0, None

    # Fits strictly inside remaining budget
    if (in_flight_vram_mib + need_mib) <= b_vram_mib:
        return "gpu", float(need_mib), None

    # Another GPU job is currently running: serialize instead of risking OOM
    if n_in_flight > 0 and in_flight_vram_mib > 0.0:
        return None, 0.0, "waiting_for_vram"

    # Single job alone exceeds B_vram: spill safely to CPU rather than OOMing
    return "cpu", 0.0, f"vram_spill_to_cpu (need={need_mib:.1f} MiB > B_vram={b_vram_mib:.1f} MiB)"


def run_batch(
    jobs: Sequence[BatchJob],
    *,
    output_dir: Optional[Union[str, Path]] = None,
    max_workers: Optional[int] = None,
    device: str = "auto",
    resume: bool = True,
    cache: Optional[KorringaCache] = None,
    progress_path: Optional[Union[str, Path]] = None,
    keep_results_in_memory: bool = False,
) -> Dict[str, Any]:
    """Execute a batch of independent PED simulations with VRAM admission and resume.

    Parameters
    ----------
    jobs : sequence of BatchJob
        Independent simulation jobs. Sorted internally ``largest_first`` by
        ``n_atoms * (l_max + 1)^2``.
    output_dir : path-like, optional
        Directory storing atomic ``results/*.npz``, ``manifest.json``, and
        default ``progress.json``.
    max_workers : int, optional
        Number of worker processes (``1`` runs in-process; ``> 1`` uses a
        ``spawn`` :class:`ProcessPoolExecutor` with OpenMP/BLAS threads capped to
        ``max(1, hw_threads // max_workers)``).
    device : {"auto", "cpu", "gpu", "cuda"}
        Requested execution device. Concurrent GPU jobs are admitted strictly
        within ``B_vram``; jobs exceeding the remaining budget serialize or spill
        safely to CPU.
    resume : bool
        If True, reuse verified cached results from ``manifest.json`` / disk
        ``.npz`` files or ``cache`` without recomputing.
    cache : KorringaCache, optional
        Optional shared cache queried before execution and populated on success.
    progress_path : path-like, optional
        Override path for live atomic ``progress.json`` updates.
    keep_results_in_memory : bool
        If True, populate ``summary["in_memory_results"][job_id]`` with loaded
        ``SimulationResult`` objects.
    """
    dev_norm = str(device).strip().lower()
    if dev_norm not in _VALID_DEVICES:
        raise ValueError(f"Unsupported device={device!r}; expected one of {sorted(_VALID_DEVICES)}")

    job_list = list(jobs)
    n_total = len(job_list)
    if max_workers is None:
        workers = max(1, min(n_total if n_total > 0 else 1, 4))
    else:
        workers = int(max_workers)
        if workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")

    hw_threads = _detect_hw_threads()
    threads_per_worker = max(1, hw_threads // workers)

    out_path: Optional[Path] = None if output_dir is None else Path(output_dir)
    results_dir: Optional[Path] = None
    manifest_path: Optional[Path] = None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        results_dir = out_path / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_path / "manifest.json"

    prog_file: Optional[Path]
    if progress_path is not None:
        prog_file = Path(progress_path)
    elif out_path is not None:
        prog_file = out_path / "progress.json"
    else:
        prog_file = None

    cuda_avail, b_vram_mib, free_mib, reserve_mib = _compute_vram_budget_mib()

    # Load existing manifest for resume-from-disk
    manifest_jobs: Dict[str, Dict[str, Any]] = {}
    if resume and manifest_path is not None and manifest_path.is_file():
        try:
            old_manifest = load_batch_manifest(manifest_path)
            raw_jobs = old_manifest.get("jobs")
            if isinstance(raw_jobs, dict):
                manifest_jobs = {str(k): dict(v) for k, v in raw_jobs.items() if isinstance(v, dict)}
        except Exception:
            manifest_jobs = {}

    # Sort jobs largest_first (deterministic tie-break by original index)
    indexed_jobs = list(enumerate(job_list))
    indexed_jobs.sort(key=lambda pair: (-_job_size_key(pair[1])[0], -_job_size_key(pair[1])[1], pair[0]))

    t_start = time.perf_counter()
    n_ok = 0
    n_cached = 0
    n_error = 0
    in_flight_vram_mib = 0.0
    job_order: List[str] = []
    results: List[BatchResult] = []
    in_mem_results: Dict[str, Any] = {}

    _write_progress(
        prog_file,
        n_total=n_total,
        n_ok=0,
        n_cached=0,
        n_error=0,
        n_in_flight=0,
        n_pending=n_total,
        t_start=t_start,
        b_vram_mib=b_vram_mib,
        free_mib=free_mib,
        reserve_mib=reserve_mib,
        in_flight_vram_mib=0.0,
        threads_per_worker=threads_per_worker,
        max_workers=workers,
        completed=(n_total == 0),
    )

    def _record_result(res: BatchResult, job_key: Optional[str], mem_obj: Any = None) -> None:
        nonlocal n_ok, n_cached, n_error
        results.append(res)
        if res.status == "ok":
            n_ok += 1
        elif res.status == "cached":
            n_cached += 1
        else:
            n_error += 1
        if keep_results_in_memory and mem_obj is not None:
            in_mem_results[res.job_id] = mem_obj
        if job_key is not None:
            manifest_jobs[job_key] = res.to_dict()
            if cache is not None and res.status == "ok" and res.result_path is not None:
                try:
                    loaded = (
                        mem_obj if mem_obj is not None else _load_simulation_result_npz(Path(res.result_path))
                    )
                    cache.put(
                        job_key,
                        {
                            "result_path": res.result_path,
                            "device_used": res.device_used,
                            "telemetry": res.telemetry,
                            "intensity": np.asarray(loaded.intensity, dtype=np.float64),
                            "intensity_direct": np.asarray(loaded.intensity_direct, dtype=np.float64),
                            "chi": np.asarray(loaded.chi, dtype=np.float64),
                            "energies_eV": np.asarray(loaded.energies_eV, dtype=np.float64),
                            "theta_deg": np.asarray(loaded.theta_deg, dtype=np.float64),
                            "phi_deg": np.asarray(loaded.phi_deg, dtype=np.float64),
                        },
                    )
                except Exception:
                    pass
        if manifest_path is not None:
            _atomic_write_json(
                manifest_path,
                {
                    "schema": BATCH_MANIFEST_SCHEMA,
                    "n_total": int(n_total),
                    "n_ok": int(n_ok),
                    "n_cached": int(n_cached),
                    "n_error": int(n_error),
                    "updated_at": _utc_now_iso(),
                    "jobs": manifest_jobs,
                },
            )

    def _prepare_pending(
        job: BatchJob,
    ) -> Tuple[Optional[str], Optional[str], Optional[BatchResult], Any, float, Dict[str, Any]]:
        """Validate/hash/check-resume for one job before scheduling."""
        try:
            job_key = _compute_job_key(job, dev_norm)
        except Exception as exc:
            err_res = BatchResult(
                job_id=str(getattr(job, "job_id", "unknown")),
                status="error",
                wall_ms=0.0,
                device_used=dev_norm,
                result_path=None,
                error=f"{type(exc).__name__}: {exc}",
                telemetry={"stage": "key_compute"},
            )
            return None, None, err_res, None, 0.0, {}

        # Compute deterministic .npz destination path when output_dir is set
        res_path: Optional[Path] = None
        if results_dir is not None:
            res_path = results_dir / f"{_sanitize_filename(job.job_id)}_{job_key[:12]}.npz"

        # 1. Check disk manifest resume
        if resume and job_key in manifest_jobs:
            entry = manifest_jobs[job_key]
            prev_status = entry.get("status")
            prev_path_str = entry.get("result_path")
            if prev_status in ("ok", "cached") and prev_path_str and Path(prev_path_str).is_file():
                mem_obj = None
                if keep_results_in_memory:
                    try:
                        mem_obj = _load_simulation_result_npz(Path(prev_path_str))
                    except Exception:
                        mem_obj = None
                if (not keep_results_in_memory) or (mem_obj is not None):
                    tel = dict(entry.get("telemetry") or {})
                    tel["cache_source"] = "manifest_disk"
                    tel["job_key"] = job_key
                    return (
                        job_key,
                        str(prev_path_str),
                        BatchResult(
                            job_id=str(job.job_id),
                            status="cached",
                            wall_ms=0.0,
                            device_used=str(entry.get("device_used", "unknown")),
                            result_path=str(prev_path_str),
                            error=None,
                            telemetry=tel,
                        ),
                        mem_obj,
                        0.0,
                        tel,
                    )

        # 2. Check direct .npz artifact presence on disk
        if resume and res_path is not None and res_path.is_file():
            try:
                loaded = _load_simulation_result_npz(res_path)
                tel = {"cache_source": "npz_disk", "job_key": job_key}
                return (
                    job_key,
                    str(res_path),
                    BatchResult(
                        job_id=str(job.job_id),
                        status="cached",
                        wall_ms=0.0,
                        device_used=str(getattr(loaded, "device_used", "unknown")),
                        result_path=str(res_path),
                        error=None,
                        telemetry=tel,
                    ),
                    (loaded if keep_results_in_memory else None),
                    0.0,
                    tel,
                )
            except Exception:
                pass

        # 3. Check KorringaCache if provided
        if resume and cache is not None and cache.contains(job_key):
            try:
                cached_entry = cache.get(job_key)
                if isinstance(cached_entry, Mapping):
                    c_path = cached_entry.get("result_path")
                    mem_obj = None
                    if keep_results_in_memory:
                        if c_path and Path(str(c_path)).is_file():
                            mem_obj = _load_simulation_result_npz(Path(str(c_path)))
                        elif "intensity" in cached_entry:
                            from . import SimulationResult

                            mem_obj = SimulationResult(
                                scan_type="custom",
                                energies_eV=cached_entry["energies_eV"],
                                theta_deg=cached_entry["theta_deg"],
                                phi_deg=cached_entry["phi_deg"],
                                intensity=cached_entry["intensity"],
                                intensity_direct=cached_entry["intensity_direct"],
                                chi=cached_entry["chi"],
                            )
                    tel = dict(cached_entry.get("telemetry") or {})
                    tel["cache_source"] = "korringa_cache"
                    tel["job_key"] = job_key
                    return (
                        job_key,
                        (None if c_path is None else str(c_path)),
                        BatchResult(
                            job_id=str(job.job_id),
                            status="cached",
                            wall_ms=0.0,
                            device_used=str(cached_entry.get("device_used", "unknown")),
                            result_path=None if c_path is None else str(c_path),
                            error=None,
                            telemetry=tel,
                        ),
                        mem_obj,
                        0.0,
                        tel,
                    )
            except Exception:
                pass

        # Estimate VRAM requirement for scheduling
        try:
            n_at = int(job.cluster.n_atoms)
            lm = int(job.cluster.l_max)
            method = _extract_method_from_config(job.config)
            need_mib = estimate_job_vram_mib(n_at, lm, method=method)
        except Exception as exc:
            err_res = BatchResult(
                job_id=str(job.job_id),
                status="error",
                wall_ms=0.0,
                device_used=dev_norm,
                result_path=None,
                error=f"{type(exc).__name__}: {exc}",
                telemetry={"stage": "vram_estimate", "job_key": job_key},
            )
            return job_key, None, err_res, None, 0.0, {}

        extra_tel = {
            "estimated_vram_mib": float(need_mib),
            "b_vram_mib": float(b_vram_mib),
        }
        return job_key, (None if res_path is None else str(res_path)), None, None, float(need_mib), extra_tel

    # Prepare queue in largest_first order
    pending_queue: List[Tuple[BatchJob, str, Optional[str], float, Dict[str, Any]]] = []
    for _, job in indexed_jobs:
        job_order.append(str(job.job_id))
        job_key, res_path_str, immediate_res, mem_obj, need_mib, extra_tel = _prepare_pending(job)
        if immediate_res is not None:
            _record_result(immediate_res, job_key, mem_obj=mem_obj)
            _write_progress(
                prog_file,
                n_total=n_total,
                n_ok=n_ok,
                n_cached=n_cached,
                n_error=n_error,
                n_in_flight=0,
                n_pending=max(0, n_total - (n_ok + n_cached + n_error)),
                t_start=t_start,
                b_vram_mib=b_vram_mib,
                free_mib=free_mib,
                reserve_mib=reserve_mib,
                in_flight_vram_mib=0.0,
                threads_per_worker=threads_per_worker,
                max_workers=workers,
                completed=False,
                last_job_id=immediate_res.job_id,
                last_status=immediate_res.status,
            )
        elif job_key is not None:
            pending_queue.append((job, job_key, res_path_str, need_mib, extra_tel))

    if workers == 1 or len(pending_queue) <= 1:
        # In-process serial execution (avoids spawn overhead for small batches)
        while pending_queue:
            job, job_key, res_path_str, need_mib, extra_tel = pending_queue.pop(0)
            assigned_dev, reserved, note = _admit_device(dev_norm, cuda_avail, need_mib, b_vram_mib, 0.0, 0)
            if assigned_dev is None:
                assigned_dev = "cpu"
                reserved = 0.0
            if note:
                extra_tel["vram_admission_note"] = note
                if "spill" in note:
                    extra_tel["vram_spill"] = True

            out_dict = _execute_single_job(
                job=job,
                job_key=job_key,
                assigned_device=assigned_dev,
                threads_per_worker=threads_per_worker,
                result_path_str=res_path_str,
                keep_in_memory=keep_results_in_memory,
                extra_telemetry=extra_tel,
            )
            br = BatchResult(
                job_id=out_dict["job_id"],
                status=out_dict["status"],
                wall_ms=out_dict["wall_ms"],
                device_used=out_dict["device_used"],
                result_path=out_dict["result_path"],
                error=out_dict["error"],
                telemetry=out_dict["telemetry"],
            )
            _record_result(br, job_key, mem_obj=out_dict.get("result_obj"))
            _write_progress(
                prog_file,
                n_total=n_total,
                n_ok=n_ok,
                n_cached=n_cached,
                n_error=n_error,
                n_in_flight=0,
                n_pending=len(pending_queue),
                t_start=t_start,
                b_vram_mib=b_vram_mib,
                free_mib=free_mib,
                reserve_mib=reserve_mib,
                in_flight_vram_mib=0.0,
                threads_per_worker=threads_per_worker,
                max_workers=workers,
                completed=False,
                last_job_id=br.job_id,
                last_status=br.status,
            )
    else:
        # Multi-process VRAM-admitted pool using `spawn` (CUDA-context safe!)
        mp_ctx = mp.get_context("spawn")
        active: Dict[Future[Dict[str, Any]], Tuple[str, str, float, Dict[str, Any]]] = {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
            while pending_queue or active:
                # Try to admit pending jobs strictly within B_vram (preserving largest_first order)
                idx = 0
                while idx < len(pending_queue) and len(active) < workers:
                    job, job_key, res_path_str, need_mib, extra_tel = pending_queue[idx]
                    assigned_dev, reserved, note = _admit_device(
                        dev_norm, cuda_avail, need_mib, b_vram_mib, in_flight_vram_mib, len(active)
                    )
                    if assigned_dev is None:
                        idx += 1
                        continue
                    pending_queue.pop(idx)
                    if note:
                        extra_tel = dict(extra_tel)
                        extra_tel["vram_admission_note"] = note
                        if "spill" in note:
                            extra_tel["vram_spill"] = True
                    fut = pool.submit(
                        _execute_single_job,
                        job,
                        job_key,
                        assigned_dev,
                        threads_per_worker,
                        res_path_str,
                        keep_results_in_memory,
                        extra_tel,
                    )
                    active[fut] = (str(job.job_id), job_key, float(reserved), extra_tel)
                    in_flight_vram_mib += float(reserved)

                if not active:
                    # Safety guard: should not happen because n_in_flight == 0 always admits
                    if pending_queue:
                        job, job_key, res_path_str, need_mib, extra_tel = pending_queue.pop(0)
                        extra_tel = dict(extra_tel)
                        extra_tel["vram_spill"] = True
                        extra_tel["vram_admission_note"] = "deadlock_guard_cpu_spill"
                        fut = pool.submit(
                            _execute_single_job,
                            job,
                            job_key,
                            "cpu",
                            threads_per_worker,
                            res_path_str,
                            keep_results_in_memory,
                            extra_tel,
                        )
                        active[fut] = (str(job.job_id), job_key, 0.0, extra_tel)
                    else:
                        break

                done_futs, _ = wait(list(active.keys()), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    j_id, job_key, reserved, extra_tel = active.pop(fut)
                    in_flight_vram_mib = max(0.0, in_flight_vram_mib - reserved)
                    try:
                        out_dict = fut.result()
                        br = BatchResult(
                            job_id=out_dict["job_id"],
                            status=out_dict["status"],
                            wall_ms=out_dict["wall_ms"],
                            device_used=out_dict["device_used"],
                            result_path=out_dict["result_path"],
                            error=out_dict["error"],
                            telemetry=out_dict["telemetry"],
                        )
                        mem_obj = out_dict.get("result_obj")
                    except Exception as exc:
                        br = BatchResult(
                            job_id=j_id,
                            status="error",
                            wall_ms=0.0,
                            device_used=dev_norm,
                            result_path=None,
                            error=f"{type(exc).__name__}: {exc}",
                            telemetry=dict(extra_tel),
                        )
                        mem_obj = None
                    _record_result(br, job_key, mem_obj=mem_obj)
                    _write_progress(
                        prog_file,
                        n_total=n_total,
                        n_ok=n_ok,
                        n_cached=n_cached,
                        n_error=n_error,
                        n_in_flight=len(active),
                        n_pending=len(pending_queue),
                        t_start=t_start,
                        b_vram_mib=b_vram_mib,
                        free_mib=free_mib,
                        reserve_mib=reserve_mib,
                        in_flight_vram_mib=in_flight_vram_mib,
                        threads_per_worker=threads_per_worker,
                        max_workers=workers,
                        completed=False,
                        last_job_id=br.job_id,
                        last_status=br.status,
                    )

    wall_s = max(0.0, time.perf_counter() - t_start)
    throughput = float(n_total / wall_s) if wall_s > 0.0 else 0.0

    # Ensure manifest exists even for empty/all-error batches when output_dir is given
    if manifest_path is not None:
        _atomic_write_json(
            manifest_path,
            {
                "schema": BATCH_MANIFEST_SCHEMA,
                "n_total": int(n_total),
                "n_ok": int(n_ok),
                "n_cached": int(n_cached),
                "n_error": int(n_error),
                "wall_s": float(wall_s),
                "throughput_jobs_per_s": float(throughput),
                "max_workers": int(workers),
                "threads_per_worker": int(threads_per_worker),
                "order_policy": "largest_first",
                "job_order": list(job_order),
                "updated_at": _utc_now_iso(),
                "jobs": manifest_jobs,
            },
        )

    last_id = results[-1].job_id if results else None
    last_st = results[-1].status if results else None
    _write_progress(
        prog_file,
        n_total=n_total,
        n_ok=n_ok,
        n_cached=n_cached,
        n_error=n_error,
        n_in_flight=0,
        n_pending=0,
        t_start=t_start,
        b_vram_mib=b_vram_mib,
        free_mib=free_mib,
        reserve_mib=reserve_mib,
        in_flight_vram_mib=0.0,
        threads_per_worker=threads_per_worker,
        max_workers=workers,
        completed=True,
        last_job_id=last_id,
        last_status=last_st,
    )

    return {
        "schema": BATCH_SUMMARY_SCHEMA,
        "n_total": int(n_total),
        "n_ok": int(n_ok),
        "n_cached": int(n_cached),
        "n_error": int(n_error),
        "wall_s": float(wall_s),
        "throughput_jobs_per_s": float(throughput),
        "max_workers": int(workers),
        "threads_per_worker": int(threads_per_worker),
        "order_policy": "largest_first",
        "job_order": job_order,
        "b_vram_mib": float(b_vram_mib),
        "free_vram_mib": float(free_mib),
        "reserve_vram_mib": float(reserve_mib),
        "manifest_path": None if manifest_path is None else str(manifest_path),
        "progress_path": None if prog_file is None else str(prog_file),
        "results": results,
        "in_memory_results": in_mem_results,
    }


def parse_shard_spec(spec: str) -> Tuple[int, int]:
    """Parse SLURM array-job shard spec ``"i/N"`` (0-indexed ``0 <= i < N``)."""
    parts = str(spec).strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid shard spec {spec!r}; expected 'i/N' (e.g. '0/4')")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(f"Shard spec {spec!r} out of range (require 0 <= i < N, N >= 1)")
    return idx, total


def shard_jobs(jobs: Sequence[BatchJob], shard: str) -> List[BatchJob]:
    """Partition ``jobs`` across HPC/SLURM array shards using LPT snake assignment.

    Sorting largest-first before round-robin assignment keeps total DOF balanced
    across nodes so array jobs finish together without stragglers.
    """
    idx, total = parse_shard_spec(shard)
    if total == 1:
        return list(jobs)
    ranked = sorted(jobs, key=lambda j: _estimate_job_cost(j), reverse=True)
    return [job for pos, job in enumerate(ranked) if (pos % total) == idx]


def _estimate_job_cost(job: BatchJob) -> int:
    """Rough compute weight for LPT sharding: n_atoms * (l_max + 1)^2 * n_energies."""
    cl = job.cluster
    n_at = len(getattr(cl, "atoms", [])) if hasattr(cl, "atoms") else 1
    l_max = int(getattr(cl, "l_max", 4))
    n_e = max(1, len(job.energies_eV))
    return max(1, n_at) * (l_max + 1) ** 2 * n_e


__all__ = [
    "BatchJob",
    "BatchResult",
    "estimate_job_vram_mib",
    "load_batch_manifest",
    "parse_shard_spec",
    "run_batch",
    "shard_jobs",
]
