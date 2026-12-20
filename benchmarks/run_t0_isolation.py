#!/usr/bin/env python3
"""Zero-thermal (T = 0 K) convention-isolation benchmark across 6 compact materials.

Group A (EDAC / MSCD shared 711 phase + 721 radial matrix at T = 0 K):
  - edac_exact_t0        (--mode external, BypassSandbox: true)
  - mscd_t0_ra6          (--mode internal, sandboxed MSCD v1.37 RA6)
  - kor_mscd_imported_t0 (--mode internal, korringa importing MSCD ps*.txt + rm*.txt)

Group B (MsSpec / PHAGEN per-atom tmatrix.tl + tmatrix.rad at T = 0 K):
  - msspec_mi_t0         (--mode external, BypassSandbox: true)
  - kor_phagen_per_atom_t0 (--mode internal, korringa importing all N rows of tmatrix.tl + tmatrix.rad)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
KOR_DIR = BENCH_DIR.parent
WS_DIR = KOR_DIR.parent
for p in (str(KOR_DIR), str(KOR_DIR / "python"), str(WS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import korringa
from korringa import io_legacy
from benchmarks.cache_loader import load_tier1_phase_archive
from benchmarks.geometries import MATERIALS, TARGET_MATERIALS, get_geometry
from benchmarks.run_korringa import compute_tpp2m_imfp_A

DATA_DIR = BENCH_DIR / "data"
ARR_DIR = DATA_DIR / "arrays"
WORK_DIR = DATA_DIR / "t0_work"
OUT_JSON = DATA_DIR / "t0_isolation_results.json"

KE_EV = 150.0
THETA_GRID = np.arange(0.0, 80.5, 1.0, dtype=np.float64)


def _import_external_runners():
    try:
        from ped_bench.external_runners import run_edac, run_mscd, run_msspec
    except Exception as exc:
        raise RuntimeError(
            "ped_bench.external_runners is required to invoke EDAC/MSCD/MsSpec binaries."
        ) from exc
    return run_edac, run_mscd, run_msspec


def _tier1_to_phase_table(t1: Dict[str, Any], cluster: korringa.Cluster, v0_eV: float, imfp_A: float) -> Dict[str, Any]:
    e_src = np.asarray(t1["energies_eV"], dtype=np.float64)
    idx = int(np.argmin(np.abs(e_src - KE_EV)))
    return {
        "energies_ext_eV": np.array([KE_EV], dtype=np.float64),
        "k_tilde": np.asarray(t1["k_tilde"], dtype=np.complex128)[idx : idx + 1],
        "imfp_A": np.array([float(imfp_A)], dtype=np.float64),
        "delta_l": np.asarray(t1["delta_l"], dtype=np.complex128)[idx : idx + 1],
        "radial_dipole_minus": np.asarray(t1["rad_minus"], dtype=np.complex128)[idx : idx + 1],
        "radial_dipole_plus": np.asarray(t1["rad_plus"], dtype=np.complex128)[idx : idx + 1],
        "v0_eV": float(v0_eV),
        "v0_per_energy_eV": np.array([float(v0_eV)], dtype=np.float64),
        "v_mt0_eV": 0.0,
        "atom_to_type": np.ascontiguousarray(cluster.species_ids, dtype=np.int32),
        "l_max": int(t1["l_max"]),
    }


def _tpp2m_A(mk: str, ke_eV: float = KE_EV) -> float:
    mat = MATERIALS[mk]
    cl = get_geometry(mk, "compact")
    em_sid = int(cl.species_ids[cl.emitter_index])
    return float(compute_tpp2m_imfp_A(
        ke_eV,
        mat.species_density_g_cm3[em_sid],
        mat.species_mass_amu[em_sid],
        mat.species_valence[em_sid],
        mat.species_bandgap_eV[em_sid],
    ))


def _save_case(db: Dict[str, Any], cid: str, rec: Dict[str, Any], th: np.ndarray, inten: np.ndarray) -> None:
    ARR_DIR.mkdir(parents=True, exist_ok=True)
    if inten.size > 0:
        arr_rel = f"data/arrays/{cid}.npz"
        np.savez_compressed(BENCH_DIR / arr_rel, theta=np.asarray(th, dtype=np.float64), intensity=np.asarray(inten, dtype=np.float64).ravel())
        rec["array_file"] = arr_rel
    db["cases"][cid] = rec
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(db, indent=2))
    tmp.replace(OUT_JSON)


def _kor_cluster(mk: str):
    cl = get_geometry(mk, "compact")
    mat = MATERIALS[mk]
    species = [
        korringa.Species(
            symbol=sym, z_atomic=int(mat.species_z[i]), mass_amu=float(mat.species_mass_amu[i]),
            debye_temp_K=float(mat.species_debye_K[i]),
            density_g_cm3=float(mat.species_density_g_cm3[i]), n_valence=float(mat.species_valence[i]),
            bandgap_eV=float(mat.species_bandgap_eV[i]), l_max=int(mat.l_max_default),
        )
        for i, sym in enumerate(mat.species_symbols)
    ]
    return cl, korringa.Cluster(
        positions=np.asarray(cl.positions_A, dtype=np.float64),
        symbols=list(cl.symbols),
        emitter_index=int(cl.emitter_index),
        l_max=int(mat.l_max_default),
        z_surf=float(cl.z_surf_A),
        V0_eV=float(mat.v0_eV),
        temperature_K=0.0,
        species=species,
        species_ids=np.asarray(cl.species_ids, dtype=np.int32),
        core_level=mat.core_level,
    )


def run_external(db: Dict[str, Any]) -> None:
    run_edac, _run_mscd, run_msspec = _import_external_runners()
    for mk in TARGET_MATERIALS:
        mat = MATERIALS[mk]
        _cl_geom, cluster = _kor_cluster(mk)
        t1 = load_tier1_phase_archive(mk, "compact", "polar")
        imfp_A = _tpp2m_A(mk, KE_EV)
        ext_t1 = _tier1_to_phase_table(t1, cluster, float(mat.v0_eV), imfp_A)

        # 1. EDAC exact at T = 0 K
        ed_dir = WORK_DIR / mk / "edac"
        ed_res = run_edac(
            cluster, "polar", ed_dir, ke_eV=KE_EV, theta_deg=THETA_GRID, phi_deg=0.0,
            mode="exact", l_max=mat.l_max_default, v0_eV=mat.v0_eV,
            imfp_override_A=imfp_A, temperature_K=0.0, pol_mode="fixed",
            pol_theta_deg=0.0, pol_phi_deg=0.0, external_phases=ext_t1, timeout_s=180.0,
        )
        ed_cid = f"t0_edac_exact__{mk}"
        _save_case(db, ed_cid, {
            "case_id": ed_cid, "mat_key": mk, "code": "EDAC_exact", "group": "A",
            "status": ed_res.get("status"), "wall_s": ed_res.get("wall_s"),
            "n_atoms": int(cluster.n_atoms), "v0_eV": float(mat.v0_eV), "temperature_K": 0.0,
        }, np.asarray(ed_res.get("theta", THETA_GRID)), np.asarray(ed_res.get("intensity", [])))
        print(f"[t0-ext] {ed_cid}: {ed_res.get('status')} wall={float(ed_res.get('wall_s') or 0):.2f}s")

        # 2. MsSpec MI at T = 0 K (vibrational_damping=None, ped_imod=0, TPP-2M IMFP, export_phagen=True)
        ms_dir = WORK_DIR / mk / "msspec"
        ms_res = run_msspec(
            cluster, "polar", ms_dir, ke_eV=KE_EV, theta_deg=THETA_GRID, phi_deg=0.0,
            algorithm="inversion", l_max=mat.l_max_default, v0_eV=mat.v0_eV,
            imfp_override_A=imfp_A, temperature_K=0.0, polarization="linear_qOz",
            light_theta_deg=90.0, light_phi_deg=0.0, ped_imod=0, export_phagen=True, timeout_s=180.0,
        )
        ms_cid = f"t0_msspec_mi__{mk}"
        _save_case(db, ms_cid, {
            "case_id": ms_cid, "mat_key": mk, "code": "MsSpec_MI", "group": "B",
            "status": ms_res.get("status"), "wall_s": ms_res.get("wall_s"),
            "n_atoms": int(cluster.n_atoms), "v0_eV": float(mat.v0_eV), "temperature_K": 0.0,
            "tl_path": str(ms_dir / "tmatrix.tl"), "rad_path": str(ms_dir / "tmatrix.rad"),
        }, np.asarray(ms_res.get("theta", THETA_GRID)), np.asarray(ms_res.get("intensity", [])))
        print(f"[t0-ext] {ms_cid}: {ms_res.get('status')} wall={float(ms_res.get('wall_s') or 0):.2f}s")


def run_internal(db: Dict[str, Any]) -> None:
    _run_edac, run_mscd, _run_msspec = _import_external_runners()
    for mk in TARGET_MATERIALS:
        mat = MATERIALS[mk]
        t1 = load_tier1_phase_archive(mk, "compact", "polar")
        imfp_A = _tpp2m_A(mk, KE_EV)
        cl_geom, cluster = _kor_cluster(mk)
        ext_t1 = _tier1_to_phase_table(t1, cluster, float(mat.v0_eV), imfp_A)

        # 1. MSCD v1.37 RA6 at T = 0 K (exact 711 ps + 721 rm files)
        mc_dir = WORK_DIR / mk / "mscd"
        mc_res = run_mscd(
            cluster, "polar", mc_dir, ke_eV=KE_EV, theta_deg=THETA_GRID, phi_deg=0.0,
            ms_order=10, ra_order=6, l_max=mat.l_max_default, v0_eV=mat.v0_eV,
            imfp_override_A=imfp_A, temperature_K=0.0, pol_theta_deg=0.0, pol_phi_deg=0.0,
            external_phases=ext_t1, timeout_s=180.0,
        )
        mc_cid = f"t0_mscd_ra6__{mk}"
        _save_case(db, mc_cid, {
            "case_id": mc_cid, "mat_key": mk, "code": "MSCD_v137_RA6", "group": "A",
            "status": mc_res.get("status"), "wall_s": mc_res.get("wall_s"),
            "n_atoms": int(cluster.n_atoms), "v0_eV": float(mat.v0_eV), "temperature_K": 0.0,
        }, np.asarray(mc_res.get("theta", THETA_GRID)), np.asarray(mc_res.get("intensity", [])))
        print(f"[t0-int] {mc_cid}: {mc_res.get('status')} wall={float(mc_res.get('wall_s') or 0):.2f}s")

        # 2. korringa importing MSCD's exact ps_t1_*.txt + rm_t1.txt at T = 0 K
        ps_list = [io_legacy.parse_mscd_phase_file(mc_dir / f"ps_t1_{sym}.txt") for sym in mat.species_symbols]
        e_grid = np.asarray(ps_list[0]["energies_int_eV"], dtype=np.float64) - float(mat.v0_eV)
        idx = int(np.argmin(np.abs(e_grid - KE_EV)))
        dl_stack = np.stack([p["delta_l"] for p in ps_list], axis=1)
        merged_ps = {
            "energies_eV": np.array([KE_EV], dtype=np.float64),
            "energies_int_eV": np.asarray(ps_list[0]["energies_int_eV"], dtype=np.float64)[idx : idx + 1],
            "delta_l": dl_stack[idx : idx + 1],
            "l_max": int(ps_list[0]["l_max"]),
        }
        rm_parsed = None
        if mat.core_l > 0:
            rm_raw = io_legacy.parse_mscd_rmat_file(mc_dir / "rm_t1.txt")
            rm_idx = int(np.argmin(np.abs(rm_raw["k_int_A"] - ps_list[0]["k_int_A"][idx])))
            rm_parsed = {
                "k_int_A": rm_raw["k_int_A"][rm_idx : rm_idx + 1],
                "radial_dipole_plus": rm_raw["radial_dipole_plus"][rm_idx : rm_idx + 1],
                "radial_dipole_minus": rm_raw["radial_dipole_minus"][rm_idx : rm_idx + 1],
                "e_bind_eV": rm_raw["e_bind_eV"],
            }
        pt_mscd = io_legacy.to_korringa_phase_table(merged_ps, cluster=cluster, rmat=rm_parsed, v0_eV=float(mat.v0_eV), imfp_A=imfp_A)
        init = korringa.Emitter(
            atom_index=int(cl_geom.emitter_index), n_core=int(mat.core_n), l_core=int(mat.core_l),
        )
        pot_cfg = korringa.PotentialConfig(v0_model="constant", v0_override_eV=float(mat.v0_eV), imfp_model="tpp2m", imfp_override_A=imfp_A)
        prop_cfg = korringa.PropagatorConfig(mode="pair_rtr", device="cpu")
        sol_cfg = korringa.SolverConfig(method="fgmres_p3_ord2", formulation="forward", device="cpu", thermal_tmatrix=False, tol=1e-6)
        post_cfg = korringa.PostConfig(pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0, barrier_model="sharp_snell", farfield_dw=False, device="cpu")
        t0 = time.perf_counter()
        res_km = korringa.Simulation(
            cluster, initial_state=init, potential_config=pot_cfg,
            propagator_config=prop_cfg, solver_config=sol_cfg, post_config=post_cfg,
            external_phases=pt_mscd,
        ).polar_scan(ke_eV=KE_EV, theta_deg=THETA_GRID, phi_deg=0.0)
        km_cid = f"t0_kor_mscd_imported__{mk}"
        km_ms = float(sum(t.get("total_ms", 0.0) for t in res_km.timings))
        _save_case(db, km_cid, {
            "case_id": km_cid, "mat_key": mk, "code": "korringa_MSCD_imported", "group": "A",
            "status": "ok", "wall_s": time.perf_counter() - t0, "cpp_ms": km_ms,
            "n_atoms": int(cluster.n_atoms), "v0_eV": float(mat.v0_eV), "temperature_K": 0.0,
        }, np.asarray(res_km.theta_deg), np.asarray(res_km.intensity))
        print(f"[t0-int] {km_cid}: ok cpp={km_ms:.1f}ms")

        # 3. korringa importing ALL N per-atom rows of PHAGEN tmatrix.tl + tmatrix.rad at T = 0 K
        ms_dir = WORK_DIR / mk / "msspec"
        tl_path = ms_dir / "tmatrix.tl"
        rad_path = ms_dir / "tmatrix.rad"
        if tl_path.exists():
            ph_parsed = io_legacy.parse_phagen_tl(
                tl_path, n_atoms=int(cluster.n_atoms),
                rad_path_or_str=(rad_path if rad_path.exists() else None),
                energies_ext_eV=[KE_EV], v0_eV=float(mat.v0_eV),
            )
            per_atom_species = [cluster.species[int(sid)] for sid in cluster.species_ids]
            cl_per_atom = korringa.Cluster(
                positions=np.asarray(cl_geom.positions_A, dtype=np.float64),
                symbols=list(cl_geom.symbols),
                emitter_index=int(cl_geom.emitter_index),
                l_max=int(mat.l_max_default),
                z_surf=float(cl_geom.z_surf_A),
                V0_eV=float(mat.v0_eV),
                temperature_K=0.0,
                species=per_atom_species,
                species_ids=list(range(cluster.n_atoms)),
                core_level=mat.core_level,
            )
            pt_ph = io_legacy.to_korringa_phase_table(ph_parsed, cluster=cl_per_atom, v0_eV=float(mat.v0_eV), imfp_A=imfp_A)
            t0 = time.perf_counter()
            res_kp = korringa.Simulation(
                cl_per_atom, initial_state=init, potential_config=pot_cfg,
                propagator_config=prop_cfg, solver_config=sol_cfg, post_config=post_cfg,
                external_phases=pt_ph,
            ).polar_scan(ke_eV=KE_EV, theta_deg=THETA_GRID, phi_deg=0.0)
            kp_cid = f"t0_kor_phagen_per_atom__{mk}"
            kp_ms = float(sum(t.get("total_ms", 0.0) for t in res_kp.timings))
            _save_case(db, kp_cid, {
                "case_id": kp_cid, "mat_key": mk, "code": "korringa_PHAGEN_per_atom", "group": "B",
                "status": "ok", "wall_s": time.perf_counter() - t0, "cpp_ms": kp_ms,
                "n_atoms": int(cl_per_atom.n_atoms), "v0_eV": float(mat.v0_eV), "temperature_K": 0.0,
            }, np.asarray(res_kp.theta_deg), np.asarray(res_kp.intensity))
            print(f"[t0-int] {kp_cid}: ok cpp={kp_ms:.1f}ms")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run T = 0 K convention-isolation benchmark.")
    ap.add_argument("--mode", choices=["external", "internal", "all"], default="internal")
    args = ap.parse_args()

    db = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"cases": {}}
    db.setdefault("cases", {})
    if args.mode in ("external", "all"):
        run_external(db)
    if args.mode in ("internal", "all"):
        run_internal(db)
    print(f"[t0] Saved {len(db['cases'])} cases to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
