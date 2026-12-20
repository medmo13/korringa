"""Accuracy metrics, Host RSS & GPU VRAM telemetry helpers for korringa benchmarks.

De-duplicates metric math by delegating to `korringa.metrics` while preserving
benchmark-script wrapper signatures (`compare_patterns`, `pendry_r_factor_2d`,
`normalize_curve`) and process/GPU telemetry monitors.

References:
  - J. B. Pendry, J. Phys. C 13, 937 (1980) [Pendry R-factor R_P]
"""

from __future__ import annotations

import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time
from typing import Dict, Optional
import numpy as np

_KORRINGA_PY = Path(__file__).resolve().parents[1] / "python"
if str(_KORRINGA_PY) not in sys.path:
    sys.path.insert(0, str(_KORRINGA_PY))

from korringa.metrics import (  # noqa: E402
    ALPHA_FS,
    BOHR_A,
    HARTREE_EV,
    HBAR2_2ME,
    RYDBERG_EV,
    compute_chi,
    normalize_intensity,
    nrmse,
    nrmse_metric,
    pearson_r,
    pendry_r_factor as _core_pendry_r_factor,
    pendry_r_factor_2d as _core_pendry_r_factor_2d,
    pendry_rp,
    pendry_rp_2d,
    r1_factor,
    r2_factor,
    r_chi,
)


def normalize_curve(y: np.ndarray, mode: str = "mean") -> np.ndarray:
    """Normalize a 1D/ND intensity curve via `korringa.metrics.normalize_intensity`."""
    return normalize_intensity(y, mode=mode)


def pendry_r_factor(
    x: np.ndarray,
    y_test: np.ndarray,
    y_ref: np.ndarray,
    vi: float = 4.0,
) -> float:
    """Pendry R-factor wrapper returning NaN on invalid short/mismatched shapes."""
    x_arr = np.asarray(x, dtype=np.float64)
    a = np.asarray(y_test, dtype=np.float64)
    b = np.asarray(y_ref, dtype=np.float64)
    if x_arr.ndim != 1 or a.shape != b.shape or a.size != x_arr.size or x_arr.size < 3:
        return float("nan")
    return _core_pendry_r_factor(x_arr, a, b, vi=vi)


def pendry_r_factor_2d(
    theta_1d: np.ndarray,
    phi_1d: np.ndarray,
    y_test_2d: np.ndarray,
    y_ref_2d: np.ndarray,
    vi_deg: float = 10.0,
) -> float:
    """2D polar-cut Pendry R-factor wrapper matching benchmark `vi_deg` keyword."""
    th = np.asarray(theta_1d, dtype=np.float64)
    ph = np.asarray(phi_1d, dtype=np.float64)
    a = np.asarray(y_test_2d, dtype=np.float64)
    b = np.asarray(y_ref_2d, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape or a.shape != (th.size, ph.size) or th.size < 3:
        return float("nan")
    return _core_pendry_r_factor_2d(th, ph, a, b, vi=vi_deg)


def compare_patterns(
    x: Optional[np.ndarray],
    y_test: np.ndarray,
    y_ref: np.ndarray,
    vi: float = 4.0,
    theta_1d: Optional[np.ndarray] = None,
    phi_1d: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute R_P, NRMSE, R1, R2, Pearson r, and max normalized residual."""
    a = np.asarray(y_test, dtype=np.float64).ravel()
    b = np.asarray(y_ref, dtype=np.float64).ravel()
    out = {
        "nrmse": nrmse_metric(a, b),
        "r1": r1_factor(a, b),
        "r2": r2_factor(a, b),
        "pearson_r": pearson_r(a, b),
        "max_rel_diff": float(
            np.max(np.abs(normalize_curve(a, "mean") - normalize_curve(b, "mean")))
        )
        if a.size > 0
        else 0.0,
    }
    if x is not None and np.asarray(x).ndim == 1 and len(x) == a.size:
        out["r_pendry"] = pendry_r_factor(np.asarray(x, dtype=np.float64), a, b, vi=vi)
    elif theta_1d is not None and phi_1d is not None and len(theta_1d) * len(phi_1d) == a.size:
        out["r_pendry"] = pendry_r_factor_2d(
            theta_1d,
            phi_1d,
            a.reshape(len(theta_1d), len(phi_1d)),
            b.reshape(len(theta_1d), len(phi_1d)),
            vi_deg=vi,
        )
    else:
        out["r_pendry"] = float("nan")
    return out


class GPUMemoryMonitor:
    """Background sampler for peak GPU VRAM usage (MiB) via nvidia-smi."""

    def __init__(self, interval_s: float = 0.05, pid: Optional[int] = None):
        self.interval_s = interval_s
        self.pid = os.getpid() if pid is None else int(pid)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.baseline_mib: float = 0.0
        self.peak_mib: float = 0.0
        self.peak_pid_mib: float = 0.0

    @staticmethod
    def query_used_mib() -> float:
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2, check=False,
            )
            if r.returncode == 0 and r.stdout.strip():
                return float(r.stdout.strip().splitlines()[0])
        except Exception:
            pass
        return 0.0

    @staticmethod
    def query_pid_mib(pid: int) -> float:
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2, check=False,
            )
            if r.returncode == 0 and r.stdout.strip():
                total = 0.0
                for ln in r.stdout.strip().splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                        total += float(parts[1])
                return total
        except Exception:
            pass
        return 0.0

    def __enter__(self) -> "GPUMemoryMonitor":
        self.baseline_mib = self.query_used_mib()
        self.peak_mib = self.baseline_mib
        self.peak_pid_mib = self.query_pid_mib(self.pid)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            u = self.query_used_mib()
            if u > self.peak_mib:
                self.peak_mib = u
            p = self.query_pid_mib(self.pid)
            if p > self.peak_pid_mib:
                self.peak_pid_mib = p
            self._stop.wait(self.interval_s)

    def __exit__(self, exc_type, exc, tb) -> None:
        u = self.query_used_mib()
        if u > self.peak_mib:
            self.peak_mib = u
        p = self.query_pid_mib(self.pid)
        if p > self.peak_pid_mib:
            self.peak_pid_mib = p
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    @property
    def peak_delta_mib(self) -> float:
        return max(0.0, self.peak_mib - self.baseline_mib)


def run_subprocess_measured(
    cmd: list[str],
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    timeout_s: float = 300.0,
) -> Dict[str, object]:
    """Run an isolated benchmark worker and measure wall time, Peak RSS, and Peak VRAM."""
    t0 = time.perf_counter()
    peak_rss_mib = 0.0
    timed_out = False
    returncode = -1
    stdout_txt = ""
    stderr_txt = ""

    use_gnu_time = os.path.exists("/usr/bin/time")
    actual_cmd = ["/usr/bin/time", "-v"] + cmd if use_gnu_time else cmd

    with GPUMemoryMonitor() as gpu_mon:
        try:
            proc = subprocess.run(
                actual_cmd,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            returncode = proc.returncode
            stdout_txt = proc.stdout
            stderr_txt = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout_txt = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr_txt = (exc.stderr or "") if isinstance(exc.stderr, str) else ""

    wall_s = time.perf_counter() - t0
    if use_gnu_time and stderr_txt:
        for line in stderr_txt.splitlines():
            if "Maximum resident set size (kbytes):" in line:
                try:
                    kb = float(line.split(":")[-1].strip())
                    peak_rss_mib = kb / 1024.0
                except ValueError:
                    pass
                break
    if peak_rss_mib == 0.0:
        peak_rss_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0

    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "peak_rss_mib": peak_rss_mib,
        "peak_vram_mib": gpu_mon.peak_mib,
        "delta_vram_mib": gpu_mon.peak_delta_mib,
        "stdout": stdout_txt,
        "stderr": stderr_txt,
    }


__all__ = [
    "ALPHA_FS",
    "BOHR_A",
    "HARTREE_EV",
    "HBAR2_2ME",
    "RYDBERG_EV",
    "normalize_curve",
    "normalize_intensity",
    "compute_chi",
    "pendry_r_factor",
    "pendry_r_factor_2d",
    "pendry_rp",
    "pendry_rp_2d",
    "r_chi",
    "r1_factor",
    "r2_factor",
    "nrmse",
    "nrmse_metric",
    "pearson_r",
    "compare_patterns",
    "GPUMemoryMonitor",
    "run_subprocess_measured",
]
