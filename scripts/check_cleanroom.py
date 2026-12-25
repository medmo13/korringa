#!/usr/bin/env python3
"""Cleanroom, license, DAG, dependency, and shared-library audit for korringa."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Any


FORBIDDEN_TOKEN = "velox" + "ped"
FORBIDDEN_CUDA_LIBS = ("libcudart", "libcublas", "libcusolver")
FORBIDDEN_TARIS_LIBS = ("libtaris",)
FORBIDDEN_IMPORT_ROOTS = (
    "scipy",
    "ase",
    "h5py",
    "matplotlib",
    "torch",
    "jax",
    "taris",
    "cupy",
    "pycuda",
    "numba",
    "pandas",
    "sklearn",
)


def _check_licenses(repo_root: Path) -> dict[str, Any]:
    errors: list[str] = []

    license_path = repo_root / "LICENSE"
    license_is_gpl3 = False
    if not license_path.is_file():
        errors.append("Missing LICENSE file")
    else:
        lic_text = license_path.read_text(encoding="utf-8", errors="replace")
        license_is_gpl3 = (
            "GNU GENERAL PUBLIC LICENSE" in lic_text
            and "Version 3" in lic_text
        )
        if not license_is_gpl3:
            errors.append("LICENSE does not match GNU GPL v3 text")

    pyproject_path = repo_root / "pyproject.toml"
    pyproject_gpl3 = False
    if not pyproject_path.is_file():
        errors.append("Missing pyproject.toml")
    else:
        try:
            pdata = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
            lic_field = pdata.get("project", {}).get("license")
            if isinstance(lic_field, str):
                pyproject_gpl3 = "GPL-3" in lic_field.upper()
            elif isinstance(lic_field, dict):
                if "text" in lic_field:
                    pyproject_gpl3 = "GPL-3" in str(lic_field["text"]).upper()
                elif lic_field.get("file") == "LICENSE":
                    pyproject_gpl3 = license_is_gpl3
            if not pyproject_gpl3:
                errors.append("pyproject.toml does not specify GPL-3.0-or-later license")
        except Exception as exc:
            errors.append(f"Failed to parse pyproject.toml: {exc}")

    citation_path = repo_root / "CITATION.cff"
    citation_gpl3 = False
    if not citation_path.is_file():
        errors.append("Missing CITATION.cff")
    else:
        cff_text = citation_path.read_text(encoding="utf-8", errors="replace")
        citation_gpl3 = bool(
            re.search(r"^\s*license\s*:\s*['\"]?GPL-3\.0-or-later['\"]?\s*$", cff_text, re.MULTILINE)
        )
        if not citation_gpl3:
            errors.append("CITATION.cff does not specify 'license: GPL-3.0-or-later'")

    spdx_pat = re.compile(r"SPDX-License-Identifier:\s*([A-Za-z0-9.\-+]+)")
    spdx_mismatches: list[str] = []
    for rel_dir in ("include", "src", "python", "tests", "scripts"):
        d = repo_root / rel_dir
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix.lower() in {".so", ".pyc", ".pyo", ".o", ".a", ".png", ".pdf", ".npz"}:
                continue
            if any(part in {"__pycache__", ".pytest_cache", "build"} for part in p.parts):
                continue
            head = p.read_text(encoding="utf-8", errors="replace")[:2048]
            for m in spdx_pat.finditer(head):
                spdx_id = m.group(1).strip()
                if spdx_id != "GPL-3.0-or-later":
                    spdx_mismatches.append(f"{p.relative_to(repo_root)}: {spdx_id}")
    if spdx_mismatches:
        errors.append(f"Non-GPL-3.0-or-later SPDX headers found: {', '.join(spdx_mismatches[:10])}")

    return {
        "passed": len(errors) == 0,
        "license_gpl3": license_is_gpl3,
        "pyproject_gpl3": pyproject_gpl3,
        "citation_gpl3": citation_gpl3,
        "spdx_mismatches": spdx_mismatches,
        "errors": errors,
    }


def _iter_cleanroom_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    skip_dirs = {"__pycache__", ".pytest_cache", ".git", "build"}
    skip_suffixes = {".so", ".pyc", ".pyo", ".o", ".a", ".png", ".pdf", ".npz", ".bin"}

    for rel_dir in ("python", "src", "include", "tests", "docs", "scripts"):
        d = repo_root / rel_dir
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            if any(part in skip_dirs for part in p.parts):
                continue
            if p.suffix.lower() in skip_suffixes:
                continue
            files.append(p)

    bench_dir = repo_root / "benchmarks"
    if bench_dir.is_dir():
        for ext in ("*.py", "*.json"):
            for p in sorted(bench_dir.glob(ext)):
                if p.is_file():
                    files.append(p)

    for rel_file in ("CMakeLists.txt", "README.md", "CONTRIBUTING.md", "mkdocs.yml"):
        p = repo_root / rel_file
        if p.is_file():
            files.append(p)

    return files


def _check_cleanroom_tokens(repo_root: Path) -> dict[str, Any]:
    pattern = re.compile(re.escape(FORBIDDEN_TOKEN), re.IGNORECASE)
    hits: list[dict[str, Any]] = []
    scanned = 0

    for fpath in _iter_cleanroom_files(repo_root):
        scanned += 1
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            hits.append({"file": str(fpath.relative_to(repo_root)), "line": 0, "error": str(exc)})
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                hits.append(
                    {
                        "file": str(fpath.relative_to(repo_root)),
                        "line": lineno,
                        "snippet": line.strip()[:160],
                    }
                )

    return {
        "passed": len(hits) == 0,
        "files_scanned": scanned,
        "hits": hits,
    }


def _check_propagator_dag(repo_root: Path) -> dict[str, Any]:
    prop_cpp = repo_root / "src" / "core" / "propagator.cpp"
    if not prop_cpp.is_file():
        return {"passed": False, "error": "Missing src/core/propagator.cpp", "forbidden_includes": []}

    text = prop_cpp.read_text(encoding="utf-8", errors="replace")
    # Strip block comments before scanning #include directives.
    stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    forbidden_includes: list[str] = []
    for lineno, line in enumerate(stripped.splitlines(), start=1):
        code = line.split("//", 1)[0]
        if re.match(r'^\s*#\s*include\s*[<"]korringa/(solvers_ext|solver)\.hpp[>"]', code):
            forbidden_includes.append(f"line {lineno}: {code.strip()}")

    return {
        "passed": len(forbidden_includes) == 0,
        "forbidden_includes": forbidden_includes,
    }


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
        and test.attr == "TYPE_CHECKING"
    ):
        return True
    return False


def _check_thermal_mc_dag(repo_root: Path) -> dict[str, Any]:
    """Verify python/korringa/thermal_mc.py has zero runtime back-edges to korringa/__init__.py."""
    tmc_path = repo_root / "python" / "korringa" / "thermal_mc.py"
    if not tmc_path.is_file():
        return {
            "passed": False,
            "error": "Missing python/korringa/thermal_mc.py",
            "violations": [],
        }

    text = tmc_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text, filename=str(tmc_path))
    except SyntaxError as exc:
        return {
            "passed": False,
            "error": f"SyntaxError parsing python/korringa/thermal_mc.py: {exc}",
            "violations": [f"line {exc.lineno}: {exc.msg}"],
        }

    violations: list[str] = []
    type_checking_lines: set[int] = set()
    string_only_lines: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            start = getattr(node, "lineno", None)
            end = getattr(node, "end_lineno", None)
            if start is not None and end is not None and end > start:
                string_only_lines.update(range(start + 1, end + 1))

    def _visit(node: ast.AST, in_type_checking: bool) -> None:
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            if node.body:
                b_start = min(getattr(s, "lineno", 0) for s in node.body)
                b_end = max(getattr(s, "end_lineno", getattr(s, "lineno", 0)) for s in node.body)
                if b_start > 0 and b_end >= b_start:
                    type_checking_lines.update(range(b_start, b_end + 1))
            for child in node.body:
                _visit(child, True)
            for child in node.orelse:
                _visit(child, in_type_checking)
            return

        if not in_type_checking:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "korringa" or alias.name.startswith("korringa."):
                        violations.append(f"AST line {node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level >= 1 and node.module is None:
                    names = ", ".join(a.name for a in node.names)
                    dots = "." * node.level
                    violations.append(f"AST line {node.lineno}: from {dots} import {names}")
                elif node.level == 0 and node.module is not None and (
                    node.module == "korringa" or node.module.startswith("korringa.")
                ):
                    names = ", ".join(a.name for a in node.names)
                    violations.append(f"AST line {node.lineno}: from {node.module} import {names}")
            elif isinstance(node, ast.Call):
                func = node.func
                is_import_mod = (
                    (isinstance(func, ast.Attribute) and func.attr == "import_module")
                    or (isinstance(func, ast.Name) and func.id == "import_module")
                )
                if is_import_mod and node.args and isinstance(node.args[0], ast.Constant):
                    mod_arg = node.args[0].value
                    if isinstance(mod_arg, str) and (
                        mod_arg in ("korringa", "korringa.__init__", ".", "..")
                    ):
                        violations.append(f"AST line {node.lineno}: import_module({mod_arg!r})")

        for child in ast.iter_child_nodes(node):
            _visit(child, in_type_checking)

    _visit(tree, False)

    regex_patterns = (
        re.compile(r"^\s*from\s+\.+\s+import\b"),
        re.compile(r"^\s*from\s+korringa(?:\.[A-Za-z0-9_]+)*\s+import\b"),
        re.compile(r"^\s*import\s+korringa(?:\.[A-Za-z0-9_]+)*\b"),
    )
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if lineno in type_checking_lines or lineno in string_only_lines:
            continue
        code_line = raw_line.split("#", 1)[0]
        if any(pat.search(code_line) for pat in regex_patterns):
            msg = f"regex line {lineno}: {raw_line.strip()}"
            if not any(v.startswith(f"AST line {lineno}:") for v in violations):
                violations.append(msg)

    return {
        "passed": len(violations) == 0,
        "file": "python/korringa/thermal_mc.py",
        "violations": violations,
    }


def _check_numpy_only_import(repo_root: Path) -> dict[str, Any]:
    py_dir = str((repo_root / "python").resolve())
    probe = (
        "import json, sys\n"
        f"sys.path.insert(0, {py_dir!r})\n"
        "import korringa\n"
        "roots = sorted({m.split('.')[0] for m in sys.modules})\n"
        "print(json.dumps({"
        "'version': getattr(korringa, '__version__', ''),"
        "'compiled': bool(korringa.is_compiled()),"
        "'roots': roots"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "passed": False,
            "error": proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}",
            "forbidden_loaded": [],
        }

    try:
        info = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {
            "passed": False,
            "error": f"Failed to parse import probe JSON: {exc}",
            "raw_stdout": proc.stdout,
            "forbidden_loaded": [],
        }

    roots = set(info.get("roots", []))
    forbidden_loaded = sorted(mod for mod in FORBIDDEN_IMPORT_ROOTS if mod in roots)
    has_numpy = "numpy" in roots
    return {
        "passed": len(forbidden_loaded) == 0 and has_numpy,
        "version": info.get("version"),
        "compiled": info.get("compiled"),
        "numpy_loaded": has_numpy,
        "forbidden_loaded": forbidden_loaded,
    }


def _discover_artifacts(
    repo_root: Path,
    build_dirs: list[Path],
    expect_no_cuda: bool,
) -> list[tuple[Path, bool]]:
    """Return list of (artifact_path, expect_no_cuda_for_artifact)."""
    candidates: list[tuple[Path, bool]] = []
    seen: set[Path] = set()

    def add_dir(bdir: Path, force_no_cuda: bool) -> None:
        if not bdir.is_dir():
            return
        no_cuda = force_no_cuda or ("cpu" in bdir.name.lower())
        patterns = ("libkorringa.so*", "_korringa*.so", "test_oracles")
        for pat in patterns:
            for p in sorted(bdir.glob(pat)):
                if not p.is_file():
                    continue
                if p.name.startswith("libkorringa.so.") and p.name not in ("libkorringa.so.0", "libkorringa.so.0.5.0"):
                    continue
                resolved = p.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                candidates.append((p, no_cuda))

    if build_dirs:
        for b in build_dirs:
            add_dir(b if b.is_absolute() else (repo_root / b), expect_no_cuda)
    else:
        cpu_rel = repo_root / "build" / "cpu-release"
        cuda_rel = repo_root / "build" / "cuda-release"
        if expect_no_cuda:
            if cpu_rel.is_dir():
                add_dir(cpu_rel, True)
            else:
                add_dir(repo_root / "build", True)
        else:
            add_dir(cpu_rel, True)
            add_dir(cuda_rel, False)
            add_dir(repo_root / "build", False)
            pkg_dir = repo_root / "python" / "korringa"
            for p in sorted(pkg_dir.glob("_korringa*.so")):
                if p.is_file() and p.resolve() not in seen:
                    seen.add(p.resolve())
                    candidates.append((p, False))

    return candidates


def _audit_binary_linkage(
    repo_root: Path,
    build_dirs: list[Path],
    explicit_audit: bool,
    expect_no_cuda: bool,
) -> dict[str, Any]:
    artifacts = _discover_artifacts(repo_root, build_dirs, expect_no_cuda)
    if not artifacts:
        if explicit_audit or build_dirs or expect_no_cuda:
            return {
                "passed": False,
                "artifacts_checked": 0,
                "results": [],
                "error": "No compiled artifacts (libkorringa.so, _korringa*.so, test_oracles) found to audit",
            }
        return {
            "passed": True,
            "skipped": True,
            "artifacts_checked": 0,
            "results": [],
        }

    ldd_bin = shutil.which("ldd")
    readelf_bin = shutil.which("readelf")
    if ldd_bin is None and readelf_bin is None:
        return {
            "passed": False,
            "artifacts_checked": 0,
            "results": [],
            "error": "Neither 'ldd' nor 'readelf' found in PATH",
        }

    results: list[dict[str, Any]] = []
    all_ok = True

    for art, no_cuda_here in artifacts:
        taris_hits: list[str] = []
        cuda_hits: list[str] = []
        tool_errors: list[str] = []

        if ldd_bin is not None:
            proc = subprocess.run([ldd_bin, str(art)], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                tool_errors.append(f"ldd failed ({proc.returncode}): {proc.stderr.strip()}")
            else:
                for line in proc.stdout.splitlines():
                    low = line.lower()
                    if any(tok in low for tok in FORBIDDEN_TARIS_LIBS):
                        taris_hits.append(f"ldd: {line.strip()}")
                    if no_cuda_here and any(tok in low for tok in FORBIDDEN_CUDA_LIBS):
                        cuda_hits.append(f"ldd: {line.strip()}")

        if readelf_bin is not None:
            proc = subprocess.run(
                [readelf_bin, "-d", str(art)], capture_output=True, text=True, check=False
            )
            if proc.returncode != 0:
                tool_errors.append(f"readelf failed ({proc.returncode}): {proc.stderr.strip()}")
            else:
                for line in proc.stdout.splitlines():
                    if "(NEEDED)" not in line:
                        continue
                    low = line.lower()
                    if any(tok in low for tok in FORBIDDEN_TARIS_LIBS):
                        taris_hits.append(f"readelf: {line.strip()}")
                    if no_cuda_here and any(tok in low for tok in FORBIDDEN_CUDA_LIBS):
                        cuda_hits.append(f"readelf: {line.strip()}")

        ok = not taris_hits and not cuda_hits and not tool_errors
        if not ok:
            all_ok = False
        try:
            disp_path = str(art.relative_to(repo_root))
        except ValueError:
            disp_path = str(art)
        results.append(
            {
                "artifact": disp_path,
                "expect_no_cuda": no_cuda_here,
                "passed": ok,
                "taris_hits": taris_hits,
                "cuda_hits": cuda_hits,
                "errors": tool_errors,
            }
        )

    return {
        "passed": all_ok,
        "artifacts_checked": len(results),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run korringa cleanroom, license, DAG, dependency, and library linkage audits."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to korringa repository root",
    )
    parser.add_argument(
        "--audit-libs",
        action="store_true",
        help="Audit compiled libraries/binaries via ldd and readelf -d",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        action="append",
        default=[],
        help="Build directory containing libkorringa.so / _korringa*.so / test_oracles (repeatable)",
    )
    parser.add_argument(
        "--expect-no-cuda",
        action="store_true",
        help="Assert zero libcudart/libcublas/libcusolver entries in audited binaries",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON summary (default output format)",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    run_lib_audit = bool(args.audit_libs or args.build_dir or args.expect_no_cuda)

    checks = {
        "licenses": _check_licenses(repo_root),
        "cleanroom_tokens": _check_cleanroom_tokens(repo_root),
        "propagator_dag": _check_propagator_dag(repo_root),
        "thermal_mc_dag": _check_thermal_mc_dag(repo_root),
        "numpy_only_import": _check_numpy_only_import(repo_root),
        "library_linkage": _audit_binary_linkage(
            repo_root,
            args.build_dir,
            explicit_audit=run_lib_audit,
            expect_no_cuda=args.expect_no_cuda,
        ),
    }

    overall_passed = all(bool(section.get("passed")) for section in checks.values())
    summary = {
        "passed": overall_passed,
        "repo_root": str(repo_root),
        "checks": checks,
    }
    print(json.dumps(summary, indent=2))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
