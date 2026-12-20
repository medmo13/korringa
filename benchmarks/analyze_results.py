#!/usr/bin/env python3
"""Analyze korringa benchmark outputs against cached EDAC, MsSpec, and MSCD baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from benchmarks.cache_loader import (
    edac_snell_jacobian,
    get_cached_reference,
    load_legacy_results,
    load_ref_array,
    load_ref_baseline,
)
from benchmarks.geometries import MATERIALS, TARGET_MATERIALS
from benchmarks.metrics import compare_patterns

DATA_DIR = BENCH_DIR / "data"


def _load_kor_arr(rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, np.ndarray]]:
    if not rec or rec.get("status") != "ok" or not rec.get("array_file"):
        return None
    p = Path(rec["array_file"])
    if not p.is_absolute():
        p = BENCH_DIR / p
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _extract_x_vi(rec: Dict[str, Any], arr: Dict[str, np.ndarray], y_len: int):
    sc = rec.get("scan", "")
    if sc == "energy":
        en = arr.get("energies")
        if en is None:
            en = arr.get("energy")
        x = np.asarray(en if en is not None else np.arange(y_len, dtype=np.float64), dtype=np.float64)
        return x, 4.0, None, None
    if sc == "polar":
        x = np.asarray(arr.get("theta", np.arange(y_len, dtype=np.float64)), dtype=np.float64)
        return x, 10.0, None, None
    if sc == "azimuthal":
        x = np.asarray(arr.get("phi", np.arange(y_len, dtype=np.float64)), dtype=np.float64)
        return x, 10.0, None, None
    if sc == "stereo" and "theta_1d" in arr and "phi_1d" in arr:
        return None, 10.0, np.asarray(arr["theta_1d"], dtype=np.float64), np.asarray(arr["phi_1d"], dtype=np.float64)
    return None, 10.0, None, None


def _compare_pair(
    kor_rec: Dict[str, Any],
    kor_arr: Dict[str, np.ndarray],
    ref_rec: Dict[str, Any],
    ref_arr: Dict[str, np.ndarray],
    v0_eV: float,
) -> Optional[Dict[str, float]]:
    yk = np.asarray(kor_arr["intensity"], dtype=np.float64).ravel()
    yr = np.asarray(ref_arr["intensity"], dtype=np.float64).ravel()
    if yk.size == 0 or yr.size == 0:
        return None

    # Handle EDAC Snell Jacobian & cropped grids (e.g. MSCD E >= 40.5 eV)
    if str(ref_rec.get("code", "")).startswith("EDAC") and kor_rec.get("scan") in ("polar", "stereo"):
        th = np.asarray(kor_arr["theta"], dtype=np.float64).ravel()
        yr = yr * edac_snell_jacobian(th, np.full_like(th, 150.0), v0_eV)

    x, vi, th1d, ph1d = _extract_x_vi(kor_rec, kor_arr, yk.size)
    if yk.size != yr.size:
        if kor_rec.get("scan") == "energy" and "energies" in ref_arr and "energies" in kor_arr:
            ek = np.asarray(kor_arr["energies"], dtype=np.float64)
            er = np.asarray(ref_arr["energies"], dtype=np.float64)
            mask = (ek >= float(er.min()) - 1e-6) & (ek <= float(er.max()) + 1e-6)
            if int(mask.sum()) >= 3:
                yr_interp = np.interp(ek[mask], er, yr)
                return compare_patterns(ek[mask], yk[mask], yr_interp, vi=4.0)
        return None
    return compare_patterns(x, yk, yr, vi=vi, theta_1d=th1d, phi_1d=ph1d)


def analyze(kor_db: Dict[str, Any], ref_db: Dict[str, Any], leg_db: Dict[str, Any]) -> Dict[str, Any]:
    kc = kor_db.get("cases", {})

    summary: Dict[str, Any] = {
        "tier1_parity": [],
        "tier1_kph_msspec": [],
        "t0_isolation": [],
        "corehole_v0": [],
        "reciprocity_duality": [],
        "adaptive_lmax": [],
        "shell_gemm_cpu": [],
        "dft_barrier_cohen_fano": [],
        "fmm_scaling": [],
        "fmm_accuracy": [],
    }

    # 1. Tier-1 & Tier-2 parity + CPU vs GPU consistency
    for mk in TARGET_MATERIALS:
        v0 = MATERIALS[mk].v0_eV
        for sz in ("compact", "full"):
            for sc in ("polar", "stereo", "energy"):
                k_cpu = kc.get(f"kor__tier1__{sz}__{mk}__{sc}__cpu_p3")
                k_gpu = kc.get(f"kor__tier1__{sz}__{mk}__{sc}__gpu_p3")
                k_prim = k_gpu if (k_gpu and k_gpu.get("status") == "ok") else k_cpu
                if not k_prim or k_prim.get("status") != "ok":
                    continue
                ka = _load_kor_arr(k_prim)
                if ka is None:
                    continue

                if k_cpu and k_gpu and k_cpu.get("status") == "ok" and k_gpu.get("status") == "ok":
                    kca = _load_kor_arr(k_cpu)
                    kga = _load_kor_arr(k_gpu)
                    if kca is not None and kga is not None:
                        m_cg = _compare_pair(k_gpu, kga, k_cpu, kca, v0)
                        if m_cg:
                            summary["tier1_parity"].append({
                                "mat_key": mk, "size_tag": sz, "scan": sc, "ref": "korringa_cpu_vs_gpu", **m_cg
                            })

                refs = get_cached_reference(leg_db, ref_db, mk, sz, sc)
                for rname in ("edac_exact_t1", "edac_rec_t1", "mscd_t1"):
                    rrec, rarr = refs[rname]
                    if rrec and rarr is not None:
                        m = _compare_pair(k_prim, ka, rrec, rarr, v0)
                        if m:
                            summary["tier1_parity"].append({
                                "mat_key": mk, "size_tag": sz, "scan": sc, "ref": rname, **m
                            })

                k_t2 = kc.get(f"kor__tier2__{sz}__{mk}__{sc}__cpu20_shellgemm")
                if k_t2 and k_t2.get("status") == "ok":
                    k2a = _load_kor_arr(k_t2)
                    if k2a is not None:
                        for rname in ("edac_exact_t2", "msspec_mi_t2"):
                            rrec, rarr = refs[rname]
                            if rrec and rarr is not None:
                                m = _compare_pair(k_t2, k2a, rrec, rarr, v0)
                                if m:
                                    summary["tier1_parity"].append({
                                        "mat_key": mk, "size_tag": sz, "scan": sc, "ref": f"t2_vs_{rname}", **m
                                    })

        # PHAGEN k_tilde / tmatrix.tl parity vs MsSpec MI
        k_kph = kc.get(f"kor__tier1_kph__compact__{mk}__polar__cpu")
        if k_kph and k_kph.get("status") == "ok":
            kka = _load_kor_arr(k_kph)
            refs_c = get_cached_reference(leg_db, ref_db, mk, "compact", "polar")
            ms_rec, ms_arr = refs_c["msspec_mi_t2"]
            if kka is not None:
                kph_row: Dict[str, Any] = {
                    "mat_key": mk,
                    "cpp_ms": (k_kph.get("stages") or {}).get("total_ms"),
                }
                if ms_rec and ms_arr is not None:
                    m_ms = _compare_pair(k_kph, kka, ms_rec, ms_arr, v0)
                    if m_ms:
                        summary["tier1_parity"].append({
                            "mat_key": mk, "size_tag": "compact", "scan": "polar",
                            "ref": "tier1_kph_vs_msspec_mi", **m_ms,
                        })
                        kph_row.update({
                            "r_pendry_msspec_mi": m_ms["r_pendry"],
                            "nrmse_msspec_mi": m_ms["nrmse"],
                            "pearson_r_msspec_mi": m_ms["pearson_r"],
                        })
                summary["tier1_kph_msspec"].append(kph_row)

    # 2. Tier-2 Core-Hole + Dynamic V0(E)
    for mk in ("Cu111_3p", "Si001_2p", "W110_4f", "MgO001_O1s"):
        v0 = MATERIALS[mk].v0_eV
        refs = get_cached_reference(leg_db, ref_db, mk, "compact", "energy")
        r_edac, a_edac = refs["edac_rec_t1"]
        r_ms, a_ms = refs["msspec_mi_t2"]
        for tag in ("neutral_const", "z1_hl_dyn", "slater_hl_dyn"):
            rec = kc.get(f"kor__chv0__compact__{mk}__energy__{tag}")
            arr = _load_kor_arr(rec) if rec else None
            if not rec or arr is None:
                continue
            row: Dict[str, Any] = {
                "mat_key": mk, "variant": tag,
                "cpp_ms": (rec.get("stages") or {}).get("total_ms"),
            }
            if r_edac and a_edac is not None:
                m_ed = _compare_pair(rec, arr, r_edac, a_edac, v0)
                if m_ed:
                    row["rp_vs_phagen_edac"] = m_ed["r_pendry"]
                    row["r_vs_phagen_edac"] = m_ed["pearson_r"]
            if r_ms and a_ms is not None:
                m_ms = _compare_pair(rec, arr, r_ms, a_ms, v0)
                if m_ms:
                    row["rp_vs_msspec"] = m_ms["r_pendry"]
                    row["r_vs_msspec"] = m_ms["pearson_r"]
            summary["corehole_v0"].append(row)

    # 3. Reciprocity vs Forward Duality & Speedup
    for cid, rec in sorted(kc.items()):
        if rec.get("suite") == "reciprocity_duality" and rec.get("formulation") == "reciprocity" and rec.get("status") == "ok":
            fwd_cid = cid.replace("__reciprocity__", "__forward__")
            fwd = kc.get(fwd_cid)
            row = {
                "case_id": cid, "n_emitters": rec.get("n_emitters"), "scan": rec.get("scan"),
                "device": rec.get("device"),
                "recip_ms": (rec.get("stages") or {}).get("total_ms"),
                "fwd_ms": (fwd.get("stages") or {}).get("total_ms") if fwd and fwd.get("status") == "ok" else None,
            }
            if fwd and fwd.get("status") == "ok":
                a_r, a_f = _load_kor_arr(rec), _load_kor_arr(fwd)
                if a_r is not None and a_f is not None:
                    m = _compare_pair(rec, a_r, fwd, a_f, 10.5)
                    if m:
                        row.update({"r_pendry": m["r_pendry"], "nrmse": m["nrmse"], "max_rel_diff": m["max_rel_diff"]})
            if row["recip_ms"] and row["fwd_ms"] and row["recip_ms"] > 0:
                row["speedup_fwd_over_recip"] = float(row["fwd_ms"]) / float(row["recip_ms"])
            summary["reciprocity_duality"].append(row)

    # 4. Adaptive l_max Compression
    for cid, rec in sorted(kc.items()):
        if rec.get("suite") == "adaptive_lmax" and rec.get("status") == "ok":
            parts = cid.split("__")
            base_cid = "__".join(parts[:3] + ["uniform"] + parts[4:])
            base = kc.get(base_cid)
            cert = rec.get("certificate") or {}
            row = {
                "case_id": cid, "mat": parts[2], "tag": parts[3], "device": rec.get("device"),
                "cpp_ms": (rec.get("stages") or {}).get("total_ms"),
                "dof_compression_ratio": cert.get("dof_compression_ratio", 1.0),
                "lmax_truncation_bound": cert.get("lmax_truncation_bound", 0.0),
                "lmax_min": cert.get("lmax_min_used"),
                "lmax_max": cert.get("lmax_max_used"),
                "rss_mib": rec.get("peak_rss_mib"), "vram_mib": rec.get("peak_vram_mib"),
            }
            if base and base.get("status") == "ok" and base_cid != cid:
                ab, ar = _load_kor_arr(base), _load_kor_arr(rec)
                if ab is not None and ar is not None:
                    m = _compare_pair(rec, ar, base, ab, 11.0)
                    if m:
                        row.update({"r_pendry_vs_uniform": m["r_pendry"], "nrmse_vs_uniform": m["nrmse"]})
                bt = (base.get("stages") or {}).get("total_ms")
                if bt and row["cpp_ms"]:
                    row["speedup"] = float(bt) / float(row["cpp_ms"])
            summary["adaptive_lmax"].append(row)

    # 5. Shell-GEMM CPU vs Pair-RTR CPU
    for cid, rec in sorted(kc.items()):
        if rec.get("suite") == "shell_gemm_cpu" and rec.get("status") == "ok":
            mk = rec["mat_key"]
            nat = rec["n_atoms"]
            nt = rec["omp_threads"]
            prop = rec["propagator"]
            k_ms = (rec.get("stages") or {}).get("total_ms")
            summary["shell_gemm_cpu"].append({
                "case_id": cid, "mat_key": mk, "n_atoms": nat, "omp_threads": nt, "propagator": prop,
                "simd_isa": (rec.get("stages") or {}).get("simd_isa_used"),
                "kor_ms": k_ms,
            })

    # 6. Smooth DFT Barrier + Cohen-Fano
    for cid, rec in sorted(kc.items()):
        if rec.get("suite") == "dft_barrier_cohen_fano" and rec.get("status") == "ok":
            summary["dft_barrier_cohen_fano"].append({
                "case_id": cid, "n_atoms": rec.get("n_atoms"), "ke_eV": rec.get("ke_eV"),
                "barrier_model": rec.get("barrier_model"), "coherent_mode": rec.get("coherent_mode"),
                "formulation": rec.get("formulation"),
                "cpp_ms": (rec.get("stages") or {}).get("total_ms"),
            })

    # 7. FMM O(N) Scaling & Accuracy Across Small (13-155), Medium (395-909), and Max (2,536-10,553) Clusters
    lc = leg_db.get("cases", {})
    for cid, rec in sorted(kc.items()):
        if rec.get("suite") == "fmm_scaling":
            mk = rec["mat_key"]
            nat = rec.get("n_atoms") or rec.get("target_n_atoms")
            cert = rec.get("certificate") or {}
            st = rec.get("stages") or {}
            row = {
                "case_id": cid, "mat_key": mk, "n_atoms": nat, "status": rec.get("status"),
                "propagator": rec.get("propagator"), "method": rec.get("method"), "device": rec.get("device"),
                "cpp_ms": st.get("total_ms"), "fmm_build_ms": st.get("fmm_build_ms"),
                "wall_s": rec.get("wall_s"), "rss_mib": rec.get("peak_rss_mib"), "vram_mib": rec.get("peak_vram_mib"),
                "fmm_multipole_bound": cert.get("fmm_multipole_bound"),
                "krylov_rel_residual": cert.get("krylov_rel_residual"),
            }
            if rec.get("status") == "ok" and rec.get("propagator") == "fmm_octree" and nat:
                ak = _load_kor_arr(rec)
                if ak is not None:
                    v0_mat = MATERIALS[mk].v0_eV
                    ref_specs = [
                        ("exact_rtr", kc.get(f"kor__fmm__{mk}_N{nat}__pair_rtr__{rec.get('device')}") or kc.get(f"kor__fmm__{mk}_N{nat}__pair_rtr__gpu"), _load_kor_arr),
                        ("pair_rtr_gpu", kc.get(f"kor__fmm__{mk}_N{nat}__pair_rtr__gpu"), _load_kor_arr),
                        ("shell_gemm", kc.get(f"kor__fmm__{mk}_N{nat}__shell_gemm__cpu20"), _load_kor_arr),
                        ("dense_lu", kc.get(f"kor__fmm__{mk}_N{nat}__dense_lu_gpu"), _load_kor_arr),
                        ("edac_rec", lc.get(f"scaling__edac_rec__{mk}_N{nat}"), load_ref_array),
                        ("msspec_mi", lc.get(f"scaling__msspec_mi__{mk}_N{nat}"), load_ref_array),
                        ("mscd", lc.get(f"scaling__mscd__{mk}_N{nat}"), load_ref_array),
                    ]
                    acc_row: Dict[str, Any] = {
                        "case_id": cid, "mat_key": mk, "n_atoms": int(nat), "device": rec.get("device"),
                        "cpp_ms": st.get("total_ms"),
                        "fmm_multipole_bound": cert.get("fmm_multipole_bound"),
                        "krylov_rel_residual": cert.get("krylov_rel_residual"),
                    }
                    for alias, rrec, loader in ref_specs:
                        if rrec and rrec.get("status") == "ok":
                            ar = loader(rrec)
                            if ar is not None:
                                m = _compare_pair(rec, ak, rrec, ar, v0_mat)
                                if m:
                                    row[f"r_pendry_vs_{alias}"] = m["r_pendry"]
                                    row[f"nrmse_vs_{alias}"] = m["nrmse"]
                                    row[f"pearson_r_vs_{alias}"] = m["pearson_r"]
                                    acc_row[f"r_pendry_vs_{alias}"] = m["r_pendry"]
                                    acc_row[f"nrmse_vs_{alias}"] = m["nrmse"]
                                    acc_row[f"pearson_r_vs_{alias}"] = m["pearson_r"]
                    summary["fmm_accuracy"].append(acc_row)
            summary["fmm_scaling"].append(row)
    summary["fmm_accuracy"].sort(key=lambda r: (r["mat_key"], int(r["n_atoms"]), str(r["device"])))

    # 8. Zero-Thermal (T = 0 K) Convention-Isolation Metrics
    t0_path = DATA_DIR / "t0_isolation_results.json"
    if t0_path.exists():
        t0c = json.loads(t0_path.read_text()).get("cases", {})
        t1_mscd_300 = {r["mat_key"]: r["r_pendry"] for r in summary["tier1_parity"] if r.get("size_tag") == "compact" and r.get("scan") == "polar" and r.get("ref") == "mscd_t1"}
        t1_kph_300 = {r["mat_key"]: r["r_pendry_msspec_mi"] for r in summary["tier1_kph_msspec"]}
        for mk in TARGET_MATERIALS:
            v0 = MATERIALS[mk].v0_eV
            km_rec = t0c.get(f"t0_kor_mscd_imported__{mk}")
            mc_rec = t0c.get(f"t0_mscd_ra6__{mk}")
            ed_rec = t0c.get(f"t0_edac_exact__{mk}")
            kp_rec = t0c.get(f"t0_kor_phagen_per_atom__{mk}")
            ms_rec = t0c.get(f"t0_msspec_mi__{mk}")
            akm = _load_kor_arr(km_rec)
            amc = _load_kor_arr(mc_rec)
            aed = _load_kor_arr(ed_rec)
            akp = _load_kor_arr(kp_rec)
            ams = _load_kor_arr(ms_rec)
            row_t0: Dict[str, Any] = {
                "mat_key": mk,
                "rp_300k_mscd": t1_mscd_300.get(mk),
                "rp_300k_msspec": t1_kph_300.get(mk),
            }
            if akm is not None and amc is not None:
                km_rec_p = {**km_rec, "scan": "polar"}
                m_mc = _compare_pair(km_rec_p, akm, mc_rec, amc, v0)
                if m_mc:
                    row_t0.update({"rp_t0_kor_vs_mscd": m_mc["r_pendry"], "nrmse_t0_kor_vs_mscd": m_mc["nrmse"], "r_t0_kor_vs_mscd": m_mc["pearson_r"]})
            if akm is not None and aed is not None:
                km_rec_p = {**km_rec, "scan": "polar"}
                m_ed = _compare_pair(km_rec_p, akm, ed_rec, aed, v0)
                if m_ed:
                    row_t0.update({"rp_t0_kor_vs_edac": m_ed["r_pendry"], "nrmse_t0_kor_vs_edac": m_ed["nrmse"]})
            if akp is not None and ams is not None:
                kp_rec_p = {**kp_rec, "scan": "polar"}
                m_ms = _compare_pair(kp_rec_p, akp, ms_rec, ams, v0)
                if m_ms:
                    row_t0.update({"rp_t0_kor_vs_msspec": m_ms["r_pendry"], "nrmse_t0_kor_vs_msspec": m_ms["nrmse"]})
            if any(k.startswith("rp_t0_") for k in row_t0):
                summary["t0_isolation"].append(row_t0)

    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze korringa benchmark JSON datasets.")
    ap.add_argument("--kor-json", default=str(DATA_DIR / "korringa_results.json"))
    ap.add_argument("--out-summary", default=str(DATA_DIR / "summary.json"))
    args = ap.parse_args()

    kor_db = json.loads(Path(args.kor_json).read_text()) if Path(args.kor_json).exists() else {"cases": {}}
    ref_db = load_ref_baseline()
    leg_db = load_legacy_results()
    summary = analyze(kor_db, ref_db, leg_db)
    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_summary).write_text(json.dumps(summary, indent=2))
    print(f"[analyze] Wrote {args.out_summary} (tier1={len(summary['tier1_parity'])}, fmm={len(summary['fmm_scaling'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
