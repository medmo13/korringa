#!/usr/bin/env python3
"""Automated Contract & Anti-Blind-Spot Auditor for korringa.

Reads CONTRACT.json (SSoT for commitments, wiring, docs, citations, benchmark
coverage, hard bans, and host-idle guards) and verifies the live repository
deterministically using Python stdlib only.

Exit codes:
  0  All executed checks passed (or --summary mode).
  1  One or more automated checks (or --release-gate / --check-host-idle) failed.
  2  CONTRACT.json missing or malformed.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple


_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONTRACT_PATH = _REPO_ROOT / "CONTRACT.json"


def _load_contract(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"CONTRACT.json not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text(rel_or_abs: Path) -> str:
    return rel_or_abs.read_text(encoding="utf-8", errors="replace")


def _parse_enum_members(header: Path, enum_name: str) -> List[str]:
    txt = _read_text(header)
    m = re.search(rf"enum\s+class\s+{re.escape(enum_name)}\s*(?::\s*\w+)?\s*\{{(.*?)\}};", txt, re.S)
    if not m:
        return []
    members: List[str] = []
    for raw_ln in m.group(1).splitlines():
        ln = raw_ln.split("//", 1)[0].strip().rstrip(",").strip()
        if not ln:
            continue
        name = ln.split("=", 1)[0].strip()
        if name and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
            members.append(name)
    return members


def _parse_ssot_version(contract: Dict[str, Any]) -> str:
    ssot = contract.get("ssot", {})
    vf = _REPO_ROOT / ssot.get("version_file", "CMakeLists.txt")
    rx = re.compile(ssot.get("version_regex", r"project\(korringa\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)"))
    m = rx.search(_read_text(vf))
    return m.group(1) if m else "UNKNOWN"


def _parse_ssot_license(contract: Dict[str, Any]) -> str:
    ssot = contract.get("ssot", {})
    lf = _REPO_ROOT / ssot.get("license_file", "pyproject.toml")
    txt = _read_text(lf)
    m = re.search(r'license\s*=\s*(?:\{[^}]*text\s*=\s*)?["\']([^"\']+)["\']', txt)
    return m.group(1) if m else ssot.get("canonical_license", "UNKNOWN")


def check_wiring_and_antimock(contract: Dict[str, Any]) -> Dict[str, Any]:
    findings: List[Dict[str, str]] = []
    for item in contract.get("items", []):
        checks = item.get("checks") or {}
        syms = checks.get("symbols_required") or []

        for rel in checks.get("wired_in") or []:
            p = _REPO_ROOT / rel
            if not p.is_file():
                findings.append({"id": item["id"], "kind": "missing_file", "detail": rel})
                continue
            txt = _read_text(p)
            missing = [s for s in syms if not re.search(rf"\b{re.escape(s)}\b", txt)]
            if missing:
                findings.append({
                    "id": item["id"],
                    "kind": "not_wired",
                    "detail": f"{rel} missing symbol(s): {missing}",
                })

        bound_list = checks.get("bound_in") or []
        if bound_list:
            bound_found = False
            for rel in bound_list:
                p = _REPO_ROOT / rel
                if p.is_file():
                    txt = _read_text(p)
                    if all(re.search(rf"\b{re.escape(s)}\b", txt) for s in syms):
                        bound_found = True
                        break
            if not bound_found:
                findings.append({
                    "id": item["id"],
                    "kind": "unbound_cpp_symbol",
                    "detail": f"{syms} not bound in any of {bound_list}",
                })

        e2e = checks.get("e2e_test")
        if e2e and checks.get("forbid_mock_only") and "::" in e2e:
            rel_t, fn_name = e2e.split("::", 1)
            tp = _REPO_ROOT / rel_t
            if not tp.is_file():
                findings.append({"id": item["id"], "kind": "missing_test", "detail": e2e})
                continue
            try:
                tree = ast.parse(_read_text(tp), filename=str(tp))
            except SyntaxError as exc:
                findings.append({"id": item["id"], "kind": "test_syntax_err", "detail": f"{e2e}: {exc}"})
                continue
            target_fn: Optional[ast.FunctionDef] = None
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                    target_fn = node
                    break
            if target_fn is None:
                findings.append({"id": item["id"], "kind": "missing_test_fn", "detail": e2e})
                continue
            src_seg = ast.get_source_segment(_read_text(tp), target_fn) or ""
            must_call = checks.get("must_call_real") or ["Simulation", "_korringa"]
            called_real = any(re.search(rf"\b{re.escape(tok)}\b", src_seg) for tok in must_call)
            has_dummy = bool(re.search(r'["\']dummy["\']\s*:\s*True', src_seg))
            if not called_real or has_dummy:
                findings.append({
                    "id": item["id"],
                    "kind": "mock_only_test",
                    "detail": f"{e2e} lacks real call {must_call} (dummy_fixture={has_dummy})",
                })

    return {"passed": len(findings) == 0, "findings": findings}


def check_ssot_docs_and_citations(contract: Dict[str, Any]) -> Dict[str, Any]:
    ssot = contract.get("ssot", {})
    version = _parse_ssot_version(contract)
    lic = _parse_ssot_license(contract)
    types_hdr = _REPO_ROOT / ssot.get("types_header", "include/korringa/types.hpp")
    solver_members = _parse_enum_members(types_hdr, "SolverMethod")
    n_solvers_enum = len(solver_members)

    findings: List[Dict[str, str]] = []

    # Docs drift checks
    for rel in ssot.get("docs_to_sync") or []:
        p = _REPO_ROOT / rel
        if not p.is_file():
            findings.append({"kind": "missing_doc", "detail": rel})
            continue
        txt = _read_text(p)
        if rel == "README.md" and version != "UNKNOWN":
            if f"version-{version}" not in txt and f"VERSION {version}" not in txt:
                findings.append({"kind": "stale_version", "detail": f"{rel} does not match SSoT version {version}"})
        if rel in ("README.md", "docs/taris.md") and lic != "UNKNOWN":
            if "MIT License" in txt or "License-MIT" in txt:
                findings.append({"kind": "stale_license", "detail": f"{rel} claims MIT while SSoT license is {lic}"})
        if rel == "docs/verification.md" and n_solvers_enum > 0:
            for m in re.finditer(r"\b(\d+)\s+solvers\b", txt):
                cnt = int(m.group(1))
                if cnt not in (n_solvers_enum, n_solvers_enum - 1):
                    findings.append({
                        "kind": "stale_solver_count",
                        "detail": f"{rel} says '{m.group(0)}' but SolverMethod has {n_solvers_enum} entries ({n_solvers_enum - 1} non-Auto)",
                    })

    # Wiki stub check
    wiki_rel = ssot.get("wiki_home")
    wiki_min = int(ssot.get("wiki_min_bytes", 1024))
    if wiki_rel:
        wp = _REPO_ROOT / wiki_rel
        if not wp.is_file():
            findings.append({"kind": "missing_wiki", "detail": wiki_rel})
        elif wp.stat().st_size < wiki_min:
            findings.append({
                "kind": "stub_wiki",
                "detail": f"{wiki_rel} is {wp.stat().st_size} bytes (< {wiki_min} bytes minimum)",
            })

    # Scientific citation checks in C++/CUDA core sources
    cit_rx = re.compile(ssot.get("citation_regex", r"Phys\.\s*Rev\."))
    checked_sources = 0
    for pat in ssot.get("citation_required_globs") or []:
        for f_str in sorted(glob.glob(str(_REPO_ROOT / pat))):
            fp = Path(f_str)
            if not fp.is_file():
                continue
            checked_sources += 1
            if not cit_rx.search(_read_text(fp)):
                findings.append({
                    "kind": "missing_citation",
                    "detail": f"{fp.relative_to(_REPO_ROOT)} has 0 scientific reference comments",
                })

    return {
        "passed": len(findings) == 0,
        "ssot_version": version,
        "ssot_license": lic,
        "solver_method_count": n_solvers_enum,
        "sources_checked_for_citations": checked_sources,
        "findings": findings,
    }


def check_benchmark_matrix(contract: Dict[str, Any]) -> Dict[str, Any]:
    bc = contract.get("benchmark_coverage", {})
    types_hdr = _REPO_ROOT / contract.get("ssot", {}).get("types_header", "include/korringa/types.hpp")
    enum_solvers = [m for m in _parse_enum_members(types_hdr, "SolverMethod") if m != "Auto"]
    findings: List[Dict[str, str]] = []

    scaling_path = _REPO_ROOT / bc.get("scaling_json", "benchmarks/grounded/final_v050/solver_scaling.json")
    stress_path = _REPO_ROOT / bc.get("stress_json", "benchmarks/grounded/final_v050/solver_stress_35eV_and_fmm.json")
    present_solvers: set[str] = set()
    max_n = 0
    min_ek = float("inf")
    if not scaling_path.is_file():
        findings.append({"kind": "missing_scaling_json", "detail": str(scaling_path.relative_to(_REPO_ROOT))})
    else:
        json_sources = [scaling_path]
        if stress_path.is_file() and stress_path != scaling_path:
            json_sources.append(stress_path)
        for src_p in json_sources:
            data = json.loads(_read_text(src_p))
            rows = data.get("rows", [])
            for r in rows:
                if r.get("status") == "ok":
                    present_solvers.add(str(r.get("solver", "")))
                    n_val = int(r.get("n_atoms", 0) or 0)
                    if n_val > max_n:
                        max_n = n_val
                    ek_val = r.get("ek_eV") or r.get("energy_eV") or data.get("ek_eV")
                    if ek_val is not None:
                        min_ek = min(min_ek, float(ek_val))

        req_map = bc.get("required_solvers_v050") or {}
        missing_solvers = []
        for s_name in enum_solvers:
            b_key = req_map.get(s_name)
            if not b_key or b_key not in present_solvers:
                missing_solvers.append(f"{s_name} ({b_key or 'unmapped'})")
        if missing_solvers:
            findings.append({
                "kind": "missing_solvers_in_scaling",
                "detail": f"{len(missing_solvers)}/{len(enum_solvers)} non-Auto solvers missing: {missing_solvers}",
            })

        missing_extra = [k for k in (bc.get("required_extra_solver_keys") or []) if k not in present_solvers]
        if missing_extra:
            findings.append({
                "kind": "missing_extra_bench_keys",
                "detail": f"Missing required benchmark keys: {missing_extra}",
            })

        min_max_n = int(bc.get("min_max_cluster_n", 10000))
        if max_n < min_max_n:
            findings.append({
                "kind": "cluster_size_gap",
                "detail": f"Max benchmarked N={max_n} (< required N>={min_max_n})",
            })

        req_low_ke = float(bc.get("require_low_ke_regime_ev_max", 50.0))
        if min_ek > req_low_ke:
            shown = "none" if min_ek == float("inf") else f"{min_ek:g} eV"
            findings.append({
                "kind": "missing_low_ke_regime",
                "detail": f"Lowest benchmarked Ek={shown} (requires <= {req_low_ke:g} eV rho>1 case)",
            })

    exp_path = _REPO_ROOT / bc.get("experimental_json", "benchmarks/grounded/final_v050/experimental_grounded.json")
    exp_count = 0
    if exp_path.is_file():
        exp_data = json.loads(_read_text(exp_path))
        exp_count = len(exp_data.get("systems", {}))
    req_exp = int(bc.get("required_experimental_count", 14))
    if exp_count < req_exp:
        findings.append({
            "kind": "experimental_coverage_gap",
            "detail": f"{exp_count}/{req_exp} experimental datasets in final_v050/experimental_grounded.json",
        })

    return {
        "passed": len(findings) == 0,
        "enum_non_auto_solvers": len(enum_solvers),
        "benchmarked_solver_keys": sorted(present_solvers),
        "max_n_benchmarked": max_n,
        "experimental_count": exp_count,
        "findings": findings,
    }


def check_forbidden_patterns(contract: Dict[str, Any], only_paths: Optional[set[str]] = None) -> Dict[str, Any]:
    findings: List[Dict[str, str]] = []
    for rule in contract.get("forbidden_patterns") or []:
        flags = re.IGNORECASE if rule.get("ignore_case") else 0
        compiled = [(pat, re.compile(pat, flags)) for pat in rule.get("patterns") or []]
        for rel in rule.get("paths") or []:
            if only_paths is not None and rel not in only_paths:
                continue
            p = _REPO_ROOT / rel
            if not p.is_file():
                continue
            txt = _read_text(p)
            for pat_str, rx in compiled:
                hits = rx.findall(txt)
                if hits:
                    findings.append({
                        "kind": "forbidden_pattern",
                        "label": rule.get("label", ""),
                        "detail": f"{rel} matched /{pat_str}/ ({len(hits)} hit(s))",
                    })
    return {"passed": len(findings) == 0, "findings": findings}


def check_git_staging(contract: Dict[str, Any]) -> Dict[str, Any]:
    findings: List[Dict[str, str]] = []
    bans = [re.compile(p) for p in contract.get("git_staging_bans") or []]
    try:
        out = subprocess.check_output(
            ["git", "diff", "--cached", "--name-only"],
            cwd=str(_REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return {"passed": True, "staged_checked": 0, "staged_paths": [], "findings": []}

    staged = [ln.strip() for ln in out.splitlines() if ln.strip()]
    for f_rel in staged:
        for rx in bans:
            if rx.search(f_rel):
                findings.append({
                    "kind": "banned_staged_path",
                    "detail": f"Staged file '{f_rel}' violates ban /{rx.pattern}/",
                })
    return {"passed": len(findings) == 0, "staged_checked": len(staged), "staged_paths": staged, "findings": findings}


def check_host_idle(contract: Dict[str, Any]) -> Dict[str, Any]:
    cfg = contract.get("host_idle_guard", {})
    max_ratio = float(cfg.get("max_load1_ratio", 0.35))
    max_gpu_pct = float(cfg.get("max_gpu_util_pct", 20.0))

    n_cpus = os.cpu_count() or 1
    load1, load5, load15 = os.getloadavg()
    ratio = load1 / float(n_cpus)
    findings: List[Dict[str, str]] = []

    if ratio > max_ratio:
        findings.append({
            "kind": "cpu_contended",
            "detail": f"load1={load1:.2f} on {n_cpus} CPUs (ratio={ratio:.2f} > max {max_ratio:.2f})",
        })

    gpu_util: Optional[float] = None
    gpu_mem_mb: Optional[float] = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        gpu_util = float(parts[0])
        gpu_mem_mb = float(parts[1])
        if gpu_util > max_gpu_pct:
            findings.append({
                "kind": "gpu_contended",
                "detail": f"GPU util={gpu_util:.0f}% (> max {max_gpu_pct:.0f}%)",
            })
    except Exception:
        pass

    return {
        "passed": len(findings) == 0,
        "load1": round(load1, 2),
        "load5": round(load5, 2),
        "load15": round(load15, 2),
        "n_cpus": n_cpus,
        "load1_ratio": round(ratio, 3),
        "gpu_util_pct": gpu_util,
        "gpu_mem_used_mib": gpu_mem_mb,
        "findings": findings,
    }


def summarize_items(contract: Dict[str, Any]) -> Tuple[Dict[str, int], List[Dict[str, str]]]:
    items = contract.get("items", [])
    counts = Counter(str(it.get("status", "unknown")) for it in items)
    target = str(contract.get("target_release", "0.5.0"))
    open_for_release = [
        {"id": it["id"], "status": it["status"], "title": it["title"]}
        for it in items
        if str(it.get("target_release", "")) == target and it.get("status") != "verified"
    ]
    return dict(sorted(counts.items())), open_for_release


def _write_status_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# Auto-Generated Contract Verification Status",
        "",
        f"> Generated by `scripts/check_contract.py` (never edit manually). Target release: `{report['target_release']}`.",
        "",
        "## Item Tally",
        "",
        "| Status | Count |",
        "| :--- | :---: |",
    ]
    for k, v in report["item_tally"].items():
        lines.append(f"| `{k}` | **{v}** |")
    lines.extend(["", "## Automated Check Results", "", "| Check | Passed | Findings |", "| :--- | :---: | :---: |"])
    for name, res in report["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if res['passed'] else 'FAIL'} | {len(res.get('findings', []))} |")
    lines.extend(["", "## Open Items for Current Release", ""])
    for it in report["open_for_target_release"]:
        lines.append(f"- `{it['id']}` (`{it['status']}`) — {it['title']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated contract & anti-blind-spot auditor")
    ap.add_argument("--contract", type=Path, default=_CONTRACT_PATH)
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    ap.add_argument("--check-host-idle", action="store_true", help="Verify CPU & GPU are idle for benchmarking")
    ap.add_argument("--staged-only", action="store_true", help="Pre-commit mode: git staging bans + forbidden patterns")
    ap.add_argument("--release-gate", action="store_true", help="Fail if any target_release item is not verified")
    ap.add_argument("--summary", action="store_true", help="Print full report and exit 0 (CI dashboard mode)")
    ap.add_argument("--write-status", type=Path, default=None, help="Write auto-generated Markdown status file")
    args = ap.parse_args()

    try:
        contract = _load_contract(args.contract)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    checks: Dict[str, Any] = {}
    if args.check_host_idle and not args.staged_only and not args.release_gate:
        checks["host_idle"] = check_host_idle(contract)
    elif args.staged_only:
        stg = check_git_staging(contract)
        checks["git_staging"] = stg
        checks["forbidden_patterns"] = check_forbidden_patterns(contract, only_paths=set(stg.get("staged_paths", [])))
    else:
        checks["wiring_and_antimock"] = check_wiring_and_antimock(contract)
        checks["ssot_docs_and_citations"] = check_ssot_docs_and_citations(contract)
        checks["benchmark_matrix"] = check_benchmark_matrix(contract)
        checks["forbidden_patterns"] = check_forbidden_patterns(contract)
        checks["git_staging"] = check_git_staging(contract)
        if args.check_host_idle:
            checks["host_idle"] = check_host_idle(contract)

    tally, open_rel = summarize_items(contract)
    checks_passed = all(c["passed"] for c in checks.values())
    release_ok = (len(open_rel) == 0) if args.release_gate else True
    overall_passed = checks_passed and release_ok

    report = {
        "passed": overall_passed,
        "checks_passed": checks_passed,
        "target_release": contract.get("target_release", "0.5.0"),
        "item_tally": tally,
        "open_target_release_count": len(open_rel),
        "open_for_target_release": open_rel,
        "checks": checks,
    }

    if args.write_status is not None:
        _write_status_md(args.write_status, report)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        verdict = "PASS" if overall_passed else "FAIL"
        print(f"=== CONTRACT AUDIT: {verdict} (target v{report['target_release']}) ===")
        if not (args.check_host_idle and len(checks) == 1):
            print("Item tally:", ", ".join(f"{k}={v}" for k, v in tally.items()),
                  f"| open for v{report['target_release']}: {len(open_rel)}")
        for name, res in checks.items():
            tag = "PASS" if res["passed"] else "FAIL"
            extra = ""
            if name == "host_idle":
                extra = f" [load1={res['load1']}/{res['n_cpus']} ({res['load1_ratio']:.2f}), gpu={res['gpu_util_pct']}%]"
            print(f"  [{tag}] {name}{extra} ({len(res.get('findings', []))} finding(s))")
            for f in res.get("findings", []):
                prefix = f"    - [{f.get('id', f.get('kind', 'issue'))}]" if "id" in f else f"    - [{f.get('kind', 'issue')}]"
                print(f"{prefix} {f['detail']}")

    if args.summary:
        return 0
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
