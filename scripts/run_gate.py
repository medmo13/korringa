#!/usr/bin/env python3
"""One-command unified verification gate for korringa.

Runs cleanroom, contract audit, CTest (all built presets), pytest, and Lean 4
proof verification in sequence and reports a single machine-verified verdict.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import List, Tuple


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_step(name: str, cmd: List[str], cwd: Path = _REPO_ROOT, env: dict | None = None) -> Tuple[str, bool, float]:
    print(f"\n>>> [{name}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    rc = subprocess.call(cmd, cwd=str(cwd), env=env)
    dt = time.perf_counter() - t0
    ok = (rc == 0)
    print(f"<<< [{name}] {'PASS' if ok else f'FAIL (rc={rc})'} ({dt:.2f}s)", flush=True)
    return name, ok, dt


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified verification gate for korringa")
    ap.add_argument("--release-gate", action="store_true", help="Require 0 open target_release items in CONTRACT.json")
    ap.add_argument("--check-host-idle", action="store_true", help="Require idle CPU/GPU before running")
    ap.add_argument("--quick", action="store_true", help="Run targeted pytest instead of full suite")
    ap.add_argument("--skip-lean", action="store_true", help="Skip Lean 4 lake build")
    ap.add_argument("--summary-contract", action="store_true", help="Run check_contract.py in --summary mode")
    args = ap.parse_args()

    results: List[Tuple[str, bool, float]] = []

    results.append(_run_step("cleanroom", [sys.executable, "scripts/check_cleanroom.py", "--audit-libs"]))

    cc_cmd = [sys.executable, "scripts/check_contract.py"]
    if args.check_host_idle:
        cc_cmd.append("--check-host-idle")
    if args.release_gate:
        cc_cmd.append("--release-gate")
    elif args.summary_contract:
        cc_cmd.append("--summary")
    results.append(_run_step("contract", cc_cmd))

    for preset in ("cpu-release", "cpu-asan-ubsan", "cuda-release"):
        bdir = _REPO_ROOT / "build" / preset
        if bdir.is_dir():
            results.append(_run_step(f"ctest:{preset}", ["ctest", "--test-dir", str(bdir), "--output-on-failure"]))

    py_env = dict(os.environ)
    py_env["PYTHONPATH"] = f"{_REPO_ROOT / 'python'}:{_REPO_ROOT / 'extern' / 'taris' / 'python'}:{_REPO_ROOT}"
    if args.quick:
        pt_cmd = [
            sys.executable, "-m", "pytest", "-q",
            "tests/test_v050_unified.py",
            "tests/test_bughunt_regressions.py",
            "tests/test_differential_gpu.py",
        ]
    else:
        pt_cmd = [sys.executable, "-m", "pytest", "-q", "tests"]
    results.append(_run_step("pytest", pt_cmd, env=py_env))

    has_lean = (_REPO_ROOT / "proofs" / "lakefile.lean").exists() or (_REPO_ROOT / "proofs" / "lakefile.toml").exists()
    if not args.skip_lean and has_lean:
        lake = shutil.which("lake") or str(Path.home() / ".elan" / "bin" / "lake")
        if Path(lake).is_file():
            results.append(_run_step("lean4", [lake, "build"], cwd=_REPO_ROOT / "proofs"))

    print("\n=== UNIFIED GATE SUMMARY ===")
    all_ok = True
    for name, ok, dt in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:24s} ({dt:.2f}s)")
        all_ok = all_ok and ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
