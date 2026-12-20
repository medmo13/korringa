"""Automated threshold regression verification for korringa benchmark suite results."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a core korringa dependency
    np = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ThresholdCheck:
    """Single deterministic verification gate evaluated against suite JSON results."""

    track: str
    check_id: str
    passed: bool
    observed: str
    expected: str
    detail: str = ""


def _find_non_finite_paths(obj: Any, prefix: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, bool):
        return bad
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{prefix}={obj!r}")
    elif isinstance(obj, complex):
        if not (math.isfinite(obj.real) and math.isfinite(obj.imag)):
            bad.append(f"{prefix}={obj!r}")
    elif np is not None and isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for idx, val in np.ndenumerate(obj):
                bad.extend(_find_non_finite_paths(val, f"{prefix}{list(idx)}"))
        elif np.issubdtype(obj.dtype, np.floating) or np.issubdtype(obj.dtype, np.complexfloating):
            mask = ~np.isfinite(obj)
            if bool(np.any(mask)):
                for idx_arr in np.argwhere(mask)[:5]:
                    idx_t = tuple(int(i) for i in idx_arr)
                    bad.append(f"{prefix}{list(idx_t)}={obj[idx_t]!r}")
    elif np is not None and isinstance(obj, (np.floating, np.complexfloating)):
        if not bool(np.isfinite(obj)):
            bad.append(f"{prefix}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_non_finite_paths(v, f"{prefix}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(_find_non_finite_paths(v, f"{prefix}[{i}]"))
    return bad


def _parse_metric_rp(metric_text: str) -> float | None:
    m = re.search(r"Rp=([0-9eE+\-.]+)", metric_text)
    return float(m.group(1)) if m else None


def check_report(
    data: dict[str, Any],
    *,
    require_all_tracks: bool = False,
) -> tuple[bool, list[ThresholdCheck]]:
    """Verify quantitative physics, portability, thermal, and solver thresholds."""
    checks: list[ThresholdCheck] = []

    def add(track: str, cid: str, passed: bool, obs: str, exp: str, detail: str = "") -> None:
        checks.append(
            ThresholdCheck(
                track=track,
                check_id=cid,
                passed=bool(passed),
                observed=obs,
                expected=exp,
                detail=detail,
            )
        )

    # 0. Global NaN/Inf check across every serialized scalar/list/ndarray
    non_fin = _find_non_finite_paths(data)
    add(
        "Global",
        "global_finite",
        len(non_fin) == 0,
        f"{len(non_fin)} non-finite",
        "0 non-finite (no NaN/Inf)",
        detail="; ".join(non_fin[:3]),
    )

    # 1. Track 1 — Analytical, Cooper-Zare, Symmetry, CDAD, & Grazing Refraction
    if "track1_ground_truth" in data:
        t1_rows = data["track1_ground_truth"].get("summary_rows", [])
        n_pass = sum(1 for r in t1_rows if r.get("passed"))
        add(
            "Track 1",
            "t1_all_ground_truth_pass",
            len(t1_rows) >= 12 and n_pass == len(t1_rows),
            f"{n_pass}/{len(t1_rows)} passed",
            ">= 12 checks and 100% pass",
            detail="; ".join(r["case"] for r in t1_rows if not r.get("passed")),
        )
    elif require_all_tracks:
        add("Track 1", "t1_present", False, "missing", "present")

    # 2. Track 2 — Stratified Regimes
    if "track2_stratified_regimes" in data:
        t2_by_id = {r["id"]: r for r in data["track2_stratified_regimes"] if "id" in r}
        required_t2 = (
            "T2_lowke_cu55_25eV",
            "T2_lowke_w35_35eV",
            "T2_co_au111_adaptive_lmax",
            "T2_wo3_w4f_adaptive",
            "T2_wo3_o1s_oxide",
            "T2_cu3au_disordered_alloy",
            "T2_disordered_cu_vacancy",
            "T2_haxpes_cu55",
        )
        missing_t2 = [k for k in required_t2 if k not in t2_by_id]
        add(
            "Track 2",
            "t2_required_cases_present",
            len(missing_t2) == 0,
            f"{len(t2_by_id)} cases",
            f"all {len(required_t2)} required cases",
            detail=", ".join(missing_t2),
        )

        for lid in ("T2_lowke_cu55_25eV", "T2_lowke_w35_35eV"):
            if lid in t2_by_id:
                row = t2_by_id[lid]
                rho = row.get("rho_tg")
                metric = str(row.get("metric", ""))
                rp_v = _parse_metric_rp(metric)
                ok = (
                    rho is not None
                    and float(rho) > 1.0
                    and "SeriesDiv=True" in metric
                    and rp_v is not None
                    and rp_v < 1.0e-10
                )
                add(
                    "Track 2",
                    f"t2_strong_ms_{lid}",
                    ok,
                    f"rho={rho}, Rp={rp_v}",
                    "rho > 1.0, SeriesDiv=True, Core3D Rp < 1e-10",
                )

        for fid in ("T2_cu3au_disordered_alloy", "T2_disordered_cu_vacancy", "T2_haxpes_cu55"):
            if fid in t2_by_id:
                rp_f = _parse_metric_rp(str(t2_by_id[fid].get("metric", "")))
                add(
                    "Track 2",
                    f"t2_fmm_parity_{fid}",
                    rp_f is not None and rp_f < 1.0e-4,
                    f"Rp={rp_f}",
                    "FMM vs MF Rp < 1e-4",
                )

        for aid, limit in [("T2_co_au111_adaptive_lmax", 1.0e-2), ("T2_wo3_w4f_adaptive", 5.0e-2)]:
            if aid in t2_by_id:
                rp_a = _parse_metric_rp(str(t2_by_id[aid].get("metric", "")))
                add(
                    "Track 2",
                    f"t2_adaptive_{aid}",
                    rp_a is not None and rp_a < limit,
                    f"Rp={rp_a}",
                    f"adaptive site_lmax Rp < {limit:.0e}",
                )
    elif require_all_tracks:
        add("Track 2", "t2_present", False, "missing", "present")

    # 3. Track 3 — Cross-Code Portability Matrix
    if "track3_portability" in data:
        t3 = data["track3_portability"]
        for sys_key, ph_r_min in [("co_300", 0.995), ("cu_500", 0.950), ("ag_875", 0.975)]:
            pairs = t3.get(sys_key, {}).get("pairs", {})
            if "Shared EDAC vs EDAC" in pairs:
                m = pairs["Shared EDAC vs EDAC"]
                ok_ed = m["pearson_r"] >= 0.998 and m["pendry_rp"] <= 0.01
                add(
                    "Track 3",
                    f"t3_shared_edac_{sys_key}",
                    ok_ed,
                    f"r={m['pearson_r']:.5f}, Rp={m['pendry_rp']:.4f}",
                    "r >= 0.998, Rp <= 0.01",
                )
            else:
                add("Track 3", f"t3_shared_edac_{sys_key}", False, "missing", "present")

            if "Native vs EDAC" in pairs:
                m = pairs["Native vs EDAC"]
                add(
                    "Track 3",
                    f"t3_native_edac_{sys_key}",
                    m["pearson_r"] >= 0.990,
                    f"r={m['pearson_r']:.5f}",
                    "r >= 0.990",
                )

            if "Shared PHAGEN vs MsSpec" in pairs:
                m = pairs["Shared PHAGEN vs MsSpec"]
                add(
                    "Track 3",
                    f"t3_shared_phagen_{sys_key}",
                    m["pearson_r"] >= ph_r_min,
                    f"r={m['pearson_r']:.5f}",
                    f"r >= {ph_r_min:.3f}",
                )

        if "mscd_arpefs" in t3:
            m_ar = t3["mscd_arpefs"].get("pairs", {}).get("Shared MSCD vs MSCD")
            add(
                "Track 3",
                "t3_mscd_arpefs_chi",
                m_ar is not None and m_ar["pearson_r"] >= 0.75,
                f"r={m_ar['pearson_r']:.5f}" if m_ar else "missing",
                "chi r >= 0.75",
            )
    elif require_all_tracks:
        add("Track 3", "t3_present", False, "missing", "present")

    # 4. Track 4 — Thermal & Vibrational Physics
    if "track4_thermal" in data:
        t4 = data["track4_thermal"]
        sweep = {r["temp_label"]: r for r in t4.get("temperature_sweep", [])}
        labels_order = ("0 K (Static)", "0 K (ZPM)", "77 K", "300 K", "600 K")
        if all(lbl in sweep for lbl in labels_order):
            st_row = sweep["0 K (Static)"]
            zpm_row = sweep["0 K (ZPM)"]
            add(
                "Track 4",
                "t4_static_vs_zpm_separation",
                st_row["u_1d_angstrom"] == 0.0
                and st_row["rp_brouder_vs_static"] == 0.0
                and zpm_row["u_1d_angstrom"] > 0.03
                and zpm_row["rp_brouder_vs_static"] > 0.0,
                (
                    f"u_static={st_row['u_1d_angstrom']:.5f}, "
                    f"u_zpm={zpm_row['u_1d_angstrom']:.5f}, "
                    f"rp_zpm={zpm_row['rp_brouder_vs_static']:.4f}"
                ),
                "Static=0, ZPM u > 0.03 A & Rp > 0",
            )
            rps = [sweep[lbl]["rp_brouder_vs_static"] for lbl in labels_order]
            mono = all(rps[i] < rps[i + 1] for i in range(len(rps) - 1))
            add(
                "Track 4",
                "t4_monotonic_temp_damping",
                mono,
                " -> ".join(f"{v:.4f}" for v in rps),
                "strictly increasing Rp(T vs Static)",
            )
        else:
            add("Track 4", "t4_temperature_sweep_complete", False, f"{len(sweep)} temps", "all 5 temps")

        models = {r["model"]: r for r in t4.get("model_vs_mc_300k", [])}
        st_m = models.get("korringa Static (0 K)")
        br_m = models.get("korringa Brouder (Uniform)")
        cd_m = models.get("korringa Correlated Debye (BP)")
        ff_m = models.get("korringa Far-Field DW (Double-Count)")
        ed_m = models.get("EDAC (300 K Brouder)")

        add(
            "Track 4",
            "t4_brouder_vs_mc_uncorr",
            br_m is not None
            and st_m is not None
            and br_m["r_mc_uncorr"] >= 0.985
            and br_m["rp_mc_uncorr"] < st_m["rp_mc_uncorr"],
            f"r={br_m['r_mc_uncorr']:.5f}, Rp={br_m['rp_mc_uncorr']:.4f} vs static {st_m['rp_mc_uncorr']:.4f}"
            if (br_m and st_m)
            else "missing",
            "r >= 0.985 and Rp < Static Rp",
        )
        add(
            "Track 4",
            "t4_corr_debye_vs_mc_corr",
            cd_m is not None and cd_m["r_mc_corr"] >= 0.985 and cd_m["rp_mc_corr"] <= 0.05,
            f"r={cd_m['r_mc_corr']:.5f}, Rp={cd_m['rp_mc_corr']:.4f}" if cd_m else "missing",
            "r >= 0.985, Rp <= 0.05",
        )
        if ed_m is not None:
            add(
                "Track 4",
                "t4_edac_300k_vs_mc",
                ed_m["r_mc_corr"] >= 0.95 and ed_m["r_mc_uncorr"] >= 0.95,
                f"r_un={ed_m['r_mc_uncorr']:.5f}, r_cd={ed_m['r_mc_corr']:.5f}",
                "both r >= 0.95 (incidence aligned)",
            )
        if ff_m is not None and br_m is not None:
            add(
                "Track 4",
                "t4_double_counting_diagnostic",
                ff_m["r_mc_uncorr"] < br_m["r_mc_uncorr"] - 0.03,
                f"r_double={ff_m['r_mc_uncorr']:.5f} vs r_brouder={br_m['r_mc_uncorr']:.5f}",
                "double-count degrades r by > 0.03",
            )
    elif require_all_tracks:
        add("Track 4", "t4_present", False, "missing", "present")

    # 5. Track 5 — Multi-Solver Matrix & Scaling Ladder
    if "track5_solvers" in data:
        t5 = data["track5_solvers"]
        mat = {r["name"]: r for r in t5.get("solver_matrix_cu55", [])}
        exact_families = {"Direct", "Krylov", "Series", "Stationary", "CUDA"}
        bad_exact: list[str] = []
        n_exact_checked = 0
        for name, row in mat.items():
            if row["family"] not in exact_families or name == "SingleScattering (n=1)":
                continue
            n_exact_checked += 1
            if name == "FGMRES+TREE (SPARSE_CUTOFF)":
                ok_row = (
                    row.get("status") == "ok"
                    and row.get("pendry_rp", 1.0) <= 0.05
                    and row.get("true_rel_res", 1.0) <= 1.0e-7
                )
            else:
                ok_row = (
                    row.get("status") == "ok"
                    and row.get("pendry_rp", 1.0) <= 1.0e-8
                    and row.get("true_rel_res", 1.0) <= 1.0e-7
                )
            if not ok_row:
                bad_exact.append(f"{name}({row.get('status')},Rp={row.get('pendry_rp')})")

        add(
            "Track 5",
            "t5_korringa_solvers_exactness",
            n_exact_checked >= 12 and len(bad_exact) == 0,
            f"{n_exact_checked - len(bad_exact)}/{n_exact_checked} exact",
            ">= 12 korringa solvers ok & Rp <= 1e-8 (cutoff <= 0.05)",
            detail="; ".join(bad_exact[:4]),
        )

        if "SingleScattering (n=1)" in mat:
            ss = mat["SingleScattering (n=1)"]
            add(
                "Track 5",
                "t5_single_scattering_diff",
                ss.get("status") == "ok" and float(ss.get("pendry_rp", 0.0)) > 0.1,
                f"Rp={ss.get('pendry_rp')}",
                "status=ok & Rp > 0.1 vs multiple scattering",
            )

        if "EDAC exact" in mat:
            ed = mat["EDAC exact"]
            add(
                "Track 5",
                "t5_edac_exact_parity",
                ed.get("status") == "ok" and float(ed.get("pendry_rp", 1.0)) <= 0.05,
                f"status={ed.get('status')}, Rp={ed.get('pendry_rp')}",
                "status=ok & Rp <= 0.05",
            )

        for ms_lbl in ("MsSpec SE (ord=3)", "MsSpec MI"):
            if ms_lbl in mat:
                ms = mat[ms_lbl]
                rp_ms = ms.get("pendry_rp")
                add(
                    "Track 5",
                    f"t5_{ms_lbl.split()[0].lower()}_{ms_lbl.split()[1].lower()}_finite",
                    ms.get("status") == "ok" and rp_ms is not None and 0.0 < float(rp_ms) <= 0.25,
                    f"status={ms.get('status')}, Rp={rp_ms}",
                    "status=ok & 0 < Rp <= 0.25 (zero NaN masking)",
                )

        sc_rows = t5.get("scaling_ladder", [])
        mf_1000 = [
            r for r in sc_rows if r.get("solver") == "korringa FGMRES MatrixFree" and r.get("n_atoms") == 1000
        ]
        add(
            "Track 5",
            "t5_scaling_n1000_mf",
            bool(mf_1000)
            and mf_1000[0].get("status") == "ok"
            and float(mf_1000[0].get("peak_rss_mib", 9999.0)) < 512.0,
            f"status={mf_1000[0].get('status')}, rss={mf_1000[0].get('peak_rss_mib'):.1f} MiB"
            if mf_1000
            else "missing",
            "N=1000 MatrixFree ok & RSS < 512 MiB",
        )
        lu_350 = [
            r
            for r in sc_rows
            if r.get("solver") == "korringa DenseLU Recip (CPU)" and r.get("n_atoms", 0) >= 350
        ]
        add(
            "Track 5",
            "t5_scaling_denselu_oom_guard",
            bool(lu_350) and all(r.get("status") == "oom_guarded" for r in lu_350),
            f"{len(lu_350)} large DenseLU entries guarded",
            "status=oom_guarded for N >= 350",
        )
    elif require_all_tracks:
        add("Track 5", "t5_present", False, "missing", "present")

    all_passed = all(c.passed for c in checks)
    return all_passed, checks


def format_threshold_report(checks: list[ThresholdCheck]) -> str:
    n_pass = sum(1 for c in checks if c.passed)
    lines = [
        f"=== korringa Benchmark Threshold Verification ({n_pass}/{len(checks)} PASSED) ===",
    ]
    for c in checks:
        tag = "PASS" if c.passed else "FAIL"
        extra = f" [{c.detail}]" if c.detail else ""
        lines.append(
            f"  [{tag}] {c.track:7s} | {c.check_id:34s} | {c.observed} (expected: {c.expected}){extra}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify korringa benchmark JSON outputs against finite & regression gates."
    )
    parser.add_argument("report", type=Path, help="Path to serialized benchmark JSON report.")
    parser.add_argument(
        "--require-all-tracks",
        action="store_true",
        help="Fail if any of track1_ground_truth..track5_solvers is missing.",
    )
    args = parser.parse_args(argv)

    data = json.loads(args.report.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        print(f"ERROR: expected JSON object in {args.report}", file=sys.stderr)
        return 2

    passed, checks = check_report(data, require_all_tracks=args.require_all_tracks)
    print(format_threshold_report(checks))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
