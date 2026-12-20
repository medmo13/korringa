#!/usr/bin/env python3
"""korringa benchmark & profiling runner across all 7 evaluation suites.

Suites:
  1. tier1_parity           - Shared-phase & Tier-2 verification vs cached EDAC/MsSpec/MSCD
  2. tier2_corehole_v0      - Core-hole screening (Neutral/Z+1/Slater) + Dynamic HL V0(E) ARPEFS
  3. reciprocity_duality    - Forward vs Helmholtz Reciprocity accuracy & multi-emitter crossover
  4. adaptive_lmax          - Per-site adaptive l_max DOF compression & error certificates (WO3, CO/Au)
  5. shell_gemm_cpu         - Pure x86-64 AVX2/AVX-512 Shell-GEMM vs Pair-RTR CPU (1T/20T)
  6. dft_barrier_cohen_fano - DFT .cube Level-1+Level-3 SmoothDFT/Jennings barrier & Cohen-Fano LCAO
  7. fmm_scaling            - O(N) Damped-Helmholtz FMM scaling from 13 -> 10,553 atoms (CPU & GPU)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
PY_DIR = REPO_DIR / "python"
for p in (str(REPO_DIR), str(PY_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.cache_loader import load_tier1_phase_archive
from benchmarks.geometries import (
    MATERIALS,
    TARGET_MATERIALS,
    ClusterGeometry,
    build_co_au111_cluster,
    build_cohen_fano_dimer,
    build_multidepth_slab,
    build_scaling_ladder,
    energy_scan_grid,
    get_geometry,
    polar_scan_grid,
    stereographic_scan_grid,
    write_synthetic_dft_cube,
)
from benchmarks.metrics import GPUMemoryMonitor

from korringa.metrics import HBAR2_2ME
DATA_DIR = BENCH_DIR / "data"
ARRAYS_DIR = DATA_DIR / "arrays"


def compute_tpp2m_imfp_A(
    e_kin_eV: float,
    density_g_cm3: float,
    molar_mass_g: float,
    n_valence: float,
    bandgap_eV: float = 0.0,
) -> float:
    e = max(float(e_kin_eV), 5.0)
    ep = 28.821 * math.sqrt(max(n_valence * density_g_cm3 / max(molar_mass_g, 1.0), 1e-6))
    beta = -0.0216 + 0.944 / math.sqrt(ep * ep + bandgap_eV * bandgap_eV) + 7.39e-4 * density_g_cm3
    gamma = 0.191 / math.sqrt(max(density_g_cm3, 1e-3))
    c_val = 1.97 - 1.0955e-3 * ep * ep
    d_val = 53.4 - 2.5041e-2 * ep * ep
    inv_lam = (ep * ep / e) * (beta * math.log(max(gamma * e, 1.01)) - c_val / e + d_val / (e * e))
    return 1.0 / max(inv_lam, 1e-5)


def _compute_imfp(geom: ClusterGeometry, ke_eV: float) -> float:
    mat = geom.material
    em_sid = int(geom.species_ids[geom.emitter_index])
    return compute_tpp2m_imfp_A(
        ke_eV,
        mat.species_density_g_cm3[em_sid],
        mat.species_mass_amu[em_sid],
        mat.species_valence[em_sid],
        mat.species_bandgap_eV[em_sid],
    )


def _cluster_dict(geom: ClusterGeometry, l_max_override: Optional[int] = None) -> Dict[str, Any]:
    mat = geom.material
    l_max_use = int(mat.l_max_default if l_max_override is None else l_max_override)
    species_list = []
    for i, sym in enumerate(mat.species_symbols):
        species_list.append({
            "symbol": sym,
            "z_atomic": int(mat.species_z[i]),
            "mass_amu": float(mat.species_mass_amu[i]),
            "debye_temp_K": float(mat.species_debye_K[i]),
            "u2_3d_A2": -1.0,
            "r_mt_A": -1.0,
            "density_g_cm3": float(mat.species_density_g_cm3[i]),
            "n_valence": float(mat.species_valence[i]),
            "bandgap_eV": float(mat.species_bandgap_eV[i]),
            "l_max": l_max_use,
        })
    z_arr = np.array([int(mat.species_z[sid]) for sid in geom.species_ids], dtype=np.int32)
    return {
        "positions": np.ascontiguousarray(geom.positions_A, dtype=np.float64),
        "z_atomic": z_arr,
        "species_id": np.ascontiguousarray(geom.species_ids, dtype=np.int32),
        "species": species_list,
        "emitter_index": int(geom.emitter_index),
        "l_max": l_max_use,
        "z_surf": float(geom.z_surf_A),
        "V0_eV": float(mat.v0_eV),
        "temperature_K": float(mat.temperature_K),
    }


def _build_external_phases_dict(
    geom: ClusterGeometry,
    t1_data: Dict[str, Any],
    energies_eV: np.ndarray,
    imfp_override_A: Optional[float] = None,
    k_mode: str = "edac",
) -> Dict[str, Any]:
    mat = geom.material
    e_src = np.asarray(t1_data["energies_eV"], dtype=np.float64)
    if e_src.size == energies_eV.size and np.allclose(e_src, energies_eV, atol=1e-6):
        idx = np.arange(e_src.size)
    else:
        idx = np.array([int(np.argmin(np.abs(e_src - float(e)))) for e in energies_eV])

    dl = np.asarray(t1_data["delta_l"], dtype=np.complex128)[idx]
    rp = np.asarray(t1_data["rad_plus"], dtype=np.complex128)[idx]
    rm = np.asarray(t1_data["rad_minus"], dtype=np.complex128)[idx]
    k_ph = np.asarray(t1_data["k_tilde"], dtype=np.complex128)[idx]

    imfps = np.array(
        [float(imfp_override_A) if imfp_override_A is not None else _compute_imfp(geom, float(e)) for e in energies_eV],
        dtype=np.float64,
    )
    if k_mode == "phagen":
        k_tilde = k_ph
    else:
        k_r = np.sqrt(np.maximum(energies_eV + float(mat.v0_eV), 1.0) / HBAR2_2ME)
        k_i = 1.0 / (2.0 * np.maximum(imfps, 1e-6))
        k_tilde = k_r + 1j * k_i
    v0_val = float(mat.v0_eV)
    return {
        "energies_ext_eV": np.asarray(energies_eV, dtype=np.float64),
        "k_tilde": np.asarray(k_tilde, dtype=np.complex128),
        "imfp_A": imfps,
        "delta_l": dl,
        "radial_dipole_minus": rm,
        "radial_dipole_plus": rp,
        "v0_eV": v0_val,
        "v0_per_energy_eV": np.full(energies_eV.size, v0_val, dtype=np.float64),
        "v_mt0_eV": 0.0,
        "atom_to_type": np.ascontiguousarray(geom.species_ids, dtype=np.int32),
        "l_max": int(t1_data["l_max"]),
    }


def _reconstruct_geom(spec: Dict[str, Any]) -> ClusterGeometry:
    kind = spec.get("geom_kind", "matrix")
    mk = spec["mat_key"]
    if kind == "matrix":
        return get_geometry(mk, spec["size_tag"])
    if kind == "scaling":
        ladder = build_scaling_ladder(mk, include_fmm_large=True)
        tgt_n = int(spec["target_n_atoms"])
        return next(cl for _, cl in ladder if cl.n_atoms == tgt_n)
    if kind == "slab":
        return build_multidepth_slab(
            material_key=mk,
            radius_A=float(spec.get("radius_A", 12.8)),
            n_emitter_layers=int(spec.get("n_emitter_layers", 6)),
        )
    if kind == "co_au":
        return build_co_au111_cluster(radius_A=float(spec.get("radius_A", 6.2)))
    if kind == "cohen_fano":
        return build_cohen_fano_dimer(bond_A=float(spec.get("bond_A", 1.10)))
    raise ValueError(f"Unknown geom_kind: {kind}")


def _aggregate_stages(raw_timings: Any) -> Dict[str, Any]:
    if isinstance(raw_timings, dict):
        items = [raw_timings]
    elif isinstance(raw_timings, list) and raw_timings:
        items = [dict(t) for t in raw_timings]
    else:
        return {}

    num_keys = [
        "potential_ms", "phase_shifts_ms", "tmatrix_ms", "propagator_build_ms",
        "fmm_build_ms", "preconditioner_ms", "solve_ms", "post_ms", "total_ms",
    ]
    agg: Dict[str, Any] = {}
    for k in num_keys:
        agg[k] = float(sum(float(it.get(k, 0.0)) for it in items))
    agg["host_rss_mib"] = float(max(float(it.get("host_rss_mib", 0.0)) for it in items))
    agg["gpu_vram_mib"] = float(max(float(it.get("gpu_vram_mib", 0.0)) for it in items))
    agg["iterations_max"] = int(max(int(it.get("iterations", 0)) for it in items))
    agg["iterations_total"] = int(sum(int(it.get("iterations", 0)) for it in items))
    agg["estimated_spectral_radius"] = float(max(float(it.get("estimated_spectral_radius", 0.0)) for it in items))
    for k in ("method_used", "formulation_used", "propagator_used", "simd_isa_used"):
        if items[0].get(k) is not None:
            agg[k] = str(items[0][k])
    agg["n_energies"] = len(items)
    return agg


def _aggregate_certs(raw_certs: Any) -> Dict[str, Any]:
    if isinstance(raw_certs, dict):
        items = [raw_certs]
    elif isinstance(raw_certs, list) and raw_certs:
        items = [dict(c) for c in raw_certs]
    else:
        return {}
    return {
        "krylov_rel_residual": float(max(float(c.get("krylov_rel_residual", 0.0)) for c in items)),
        "lmax_truncation_bound": float(max(float(c.get("lmax_truncation_bound", 0.0)) for c in items)),
        "fmm_multipole_bound": float(max(float(c.get("fmm_multipole_bound", 0.0)) for c in items)),
        "total_estimated_bound": float(max(float(c.get("total_estimated_bound", 0.0)) for c in items)),
        "dof_compression_ratio": float(np.mean([float(c.get("dof_compression_ratio", 1.0)) for c in items])),
        "lmax_min_used": int(min(int(c.get("lmax_min_used", 0)) for c in items)),
        "lmax_max_used": int(max(int(c.get("lmax_max_used", 0)) for c in items)),
    }


def _execute_worker(spec: Dict[str, Any]) -> int:
    import korringa._korringa as _k

    t0 = time.perf_counter()
    geom = _reconstruct_geom(spec)
    mat = geom.material
    scan = spec["scan"]
    device = spec.get("device", "auto")
    precision = spec.get("precision", "mixed_fp32_fp64")

    if scan == "polar":
        th, ph = polar_scan_grid(
            theta_max_deg=float(spec.get("theta_max_deg", 80.0)),
            step_deg=float(spec.get("step_deg", 1.0)),
            phi_deg=float(spec.get("phi_deg", 0.0)),
        )
        energies = np.array([float(spec.get("ke_eV", 150.0))], dtype=np.float64)
        imfp_ov = _compute_imfp(geom, float(energies[0])) if spec.get("use_tpp2m_imfp", True) else -1.0
    elif scan == "stereo":
        th, ph, th1d, ph1d = stereographic_scan_grid()
        energies = np.array([float(spec.get("ke_eV", 150.0))], dtype=np.float64)
        imfp_ov = _compute_imfp(geom, float(energies[0])) if spec.get("use_tpp2m_imfp", True) else -1.0
    elif scan == "energy":
        th = np.array([float(spec.get("theta_deg", 0.0))], dtype=np.float64)
        ph = np.array([float(spec.get("phi_deg", 0.0))], dtype=np.float64)
        energies = energy_scan_grid(
            e_min=float(spec.get("e_min_eV", 25.0)),
            e_max=float(spec.get("e_max_eV", 400.0)),
            step_eV=float(spec.get("step_eV", 5.0)),
        )
        imfp_ov = -1.0
    elif scan == "azimuthal":
        ph = np.linspace(0.0, 355.0, int(spec.get("n_phi", 19)), dtype=np.float64)
        th = np.full_like(ph, float(spec.get("theta_deg", 35.0)))
        energies = np.array([float(spec.get("ke_eV", 150.0))], dtype=np.float64)
        imfp_ov = _compute_imfp(geom, float(energies[0]))
    else:
        raise ValueError(f"Unknown scan: {scan}")

    ext_ph = None
    if spec.get("tier") == "tier1_kph":
        t1_data = load_tier1_phase_archive(spec["mat_key"], spec["size_tag"], scan)
        if t1_data.get("tl_path"):
            from korringa.io_legacy import parse_phagen_tl

            parsed_tl = parse_phagen_tl(
                t1_data["tl_path"],
                n_atoms=geom.n_atoms,
                rad_path_or_str=(t1_data["rad_path"] or None),
                energies_ext_eV=energies,
                v0_eV=mat.v0_eV,
            )
            sp_idx = []
            for sid in range(len(mat.species_symbols)):
                cands = np.where(geom.species_ids == sid)[0]
                pick = int(cands[1 if (cands.size > 1 and int(cands[0]) == geom.emitter_index) else 0])
                sp_idx.append(pick)
            imfp_arr = np.array(
                [float(imfp_ov) if imfp_ov > 0 else float(parsed_tl["imfp_A"][ie]) for ie in range(energies.size)],
                dtype=np.float64,
            )
            ext_ph = {
                "energies_ext_eV": np.asarray(energies, dtype=np.float64),
                "k_tilde": np.asarray(parsed_tl["k_tilde"], dtype=np.complex128),
                "imfp_A": imfp_arr,
                "delta_l": np.ascontiguousarray(parsed_tl["delta_l"][:, sp_idx, :], dtype=np.complex128),
                "radial_dipole_minus": np.asarray(parsed_tl["radial_dipole_minus"], dtype=np.complex128),
                "radial_dipole_plus": np.asarray(parsed_tl["radial_dipole_plus"], dtype=np.complex128),
                "v0_eV": float(mat.v0_eV),
                "v0_per_energy_eV": np.full(energies.size, float(mat.v0_eV), dtype=np.float64),
                "v_mt0_eV": 0.0,
                "atom_to_type": np.ascontiguousarray(geom.species_ids, dtype=np.int32),
                "l_max": int(parsed_tl["l_max"]),
            }
        else:
            ext_ph = _build_external_phases_dict(
                geom, t1_data, energies,
                imfp_override_A=(None if imfp_ov < 0 else imfp_ov),
                k_mode="phagen",
            )
    elif spec.get("tier") == "tier1":
        t1_data = load_tier1_phase_archive(spec["mat_key"], spec["size_tag"], scan)
        ext_ph = _build_external_phases_dict(
            geom, t1_data, energies,
            imfp_override_A=(None if imfp_ov < 0 else imfp_ov),
            k_mode=spec.get("k_mode", "edac"),
        )

    dft_grid = None
    if spec.get("dft_cube"):
        cube_path = write_synthetic_dft_cube(
            Path(spec["dft_cube"]),
            geom,
            v_mt0_eV=-float(mat.v0_eV),
            v_vac_eV=0.0,
        )
        parsed = _k.parse_cube_dft(str(cube_path), "")
        if spec.get("dft_level3_only", False):
            # Isolate Level-3 planar barrier V_bar(z) without overriding Cu Z=29 Dirac-Slater core
            dft_grid = {
                "z_bar_A": np.asarray(parsed["z_bar_A"], dtype=np.float64),
                "v_bar_z_eV": np.asarray(parsed["v_bar_z_eV"], dtype=np.float64),
                "v_vac_eV": float(parsed["v_vac_eV"]),
                "v_mt0_eV": 0.0,
                "v0_eV": float(mat.v0_eV),
            }
        else:
            dft_grid = parsed

    cl_dict = _cluster_dict(geom, l_max_override=spec.get("l_max"))

    n_emit_use = int(spec.get("n_emitters", 1))
    coherent_mode = spec.get("coherent_mode", "")
    init_state: Dict[str, Any] = {
        "n_core": int(mat.core_n),
        "l_core": int(mat.core_l),
        "screening": spec.get("emitter_screening", "neutral"),
    }
    if coherent_mode == "sigma_g":
        s2 = 1.0 / math.sqrt(2.0)
        init_state["coherent_terms"] = [
            {"atom_index": 0, "n_core": mat.core_n, "l_core": mat.core_l, "m_core": 0, "coeff": complex(s2, 0.0), "include_all_m": True},
            {"atom_index": 1, "n_core": mat.core_n, "l_core": mat.core_l, "m_core": 0, "coeff": complex(s2, 0.0), "include_all_m": True},
        ]
    elif coherent_mode == "sigma_u":
        s2 = 1.0 / math.sqrt(2.0)
        init_state["coherent_terms"] = [
            {"atom_index": 0, "n_core": mat.core_n, "l_core": mat.core_l, "m_core": 0, "coeff": complex(s2, 0.0), "include_all_m": True},
            {"atom_index": 1, "n_core": mat.core_n, "l_core": mat.core_l, "m_core": 0, "coeff": complex(-s2, 0.0), "include_all_m": True},
        ]
    elif coherent_mode == "single_atom0":
        init_state["emitter_indices"] = [0]
    elif n_emit_use > 1:
        idxs = list(geom.emitter_indices[:n_emit_use])
        init_state["emitter_indices"] = idxs
        init_state["emitter_weights"] = [1.0 / len(idxs)] * len(idxs)
    elif coherent_mode == "incoherent_dimer":
        init_state["emitter_indices"] = [0, 1]
        init_state["emitter_weights"] = [0.5, 0.5]

    pot_cfg = {
        "xc_model": "hedin_lundqvist_complex",
        "mt_rule": "norman",
        "imfp_model": "tpp2m",
        "v0_model": spec.get("v0_model", "constant"),
        "emitter_screening": spec.get("emitter_screening", "neutral"),
        "imfp_override_A": float(imfp_ov),
        "v0_override_eV": float(spec.get("v0_override_eV", mat.v0_eV if spec.get("v0_model", "constant") == "constant" else -1.0)),
        "scalar_relativistic": bool(max(mat.species_z) >= 40),
        "l_max": int(cl_dict["l_max"]),
        "adaptive_lmax": bool(spec.get("adaptive_lmax", False)),
        "lmax_trunc_eps": float(spec.get("lmax_trunc_eps", 1e-4)),
        "l_max_min": int(spec.get("l_max_min", 4)),
        "device": device,
    }
    prop_cfg = {
        "mode": spec.get("propagator", "pair_rtr"),
        "precision": precision,
        "device": device,
        "enable_k3_dedup": True,
        "enable_k5_prune": bool(spec.get("enable_k5_prune", False)),
        "prune_tau": float(spec.get("prune_tau", 1e-6)),
        "shell_gemm_tol_A": float(spec.get("shell_gemm_tol_A", 1e-5)),
        "shell_min_batch": int(spec.get("shell_min_batch", 4)),
        "ra_nu": int(spec.get("ra_nu", 3)),
        "max_scattering_order": int(spec.get("max_scattering_order", 10)),
    }
    fmm_cfg = {
        "leaf_max_atoms": int(spec.get("fmm_leaf_max", 48)),
        "multipole_order": int(spec.get("fmm_p", 10)),
        "mac_theta": float(spec.get("fmm_mac", 0.55)),
        "imfp_prune_tau": float(spec.get("fmm_tau", 1e-5)),
        "precision": precision,
        "device": device,
    }
    solv_cfg = {
        "formulation": spec.get("formulation", "auto"),
        "method": spec.get("method", "fgmres_p3_ord2"),
        "device": device,
        "precision": precision,
        "thermal_tmatrix": bool(spec.get("thermal", True)),
        "tol": float(spec.get("tol", 1e-4)),
        "p2_core_atoms": int(spec.get("p2_core_atoms", 8)),
        "p3_order": int(spec.get("p3_order", 2)),
        "warm_start": True,
    }
    post_cfg = {
        "pol_mode": "fixed_linear",
        "pol_theta_deg": float(spec.get("pol_theta_deg", 0.0)),
        "pol_phi_deg": float(spec.get("pol_phi_deg", 0.0)),
        "barrier_model": spec.get("barrier_model", "sharp_snell"),
        "store_per_emitter": bool(n_emit_use > 1),
        "device": device,
    }
    grid = {
        "theta_ext_deg": np.ascontiguousarray(th, dtype=np.float64),
        "phi_ext_deg": np.ascontiguousarray(ph, dtype=np.float64),
    }

    res = _k.run_ped_scan(
        cl_dict, init_state, pot_cfg, prop_cfg, fmm_cfg, solv_cfg, post_cfg,
        grid, np.ascontiguousarray(energies, dtype=np.float64), ext_ph, dft_grid,
    )
    arr_path = Path(spec["array_file"])
    arr_path.parent.mkdir(parents=True, exist_ok=True)
    save_kw: Dict[str, Any] = {
        "intensity": np.asarray(res["intensity"], dtype=np.float64),
        "intensity_direct": np.asarray(res.get("intensity_direct", []), dtype=np.float64),
        "chi": np.asarray(res.get("chi", []), dtype=np.float64),
        "energies": energies,
        "theta": th,
        "phi": ph,
    }
    if scan == "stereo":
        save_kw["theta_1d"] = th1d
        save_kw["phi_1d"] = ph1d
    if "per_emitter_intensity" in res and np.asarray(res["per_emitter_intensity"]).size > 0:
        save_kw["per_emitter_intensity"] = np.asarray(res["per_emitter_intensity"], dtype=np.float64)
    np.savez(arr_path, **save_kw)

    binfo = _k.backend_info() if hasattr(_k, "backend_info") else {}
    out = {
        "status": "ok",
        "wall_s": time.perf_counter() - t0,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "stages": _aggregate_stages(res.get("timings")),
        "certificate": _aggregate_certs(res.get("certificates")),
        "backend_info": {
            "simd_isa": binfo.get("simd_isa"),
            "cuda_compiled": binfo.get("cuda_compiled"),
            "cuda_available": binfo.get("cuda_available"),
        },
        "n_points": int(save_kw["intensity"].size),
        "n_atoms": int(geom.n_atoms),
        "array_file": str(arr_path.relative_to(BENCH_DIR)) if arr_path.is_relative_to(BENCH_DIR) else str(arr_path),
    }
    print(json.dumps(out))
    return 0


def _run_in_subprocess(
    spec: Dict[str, Any],
    db: Dict[str, Any],
    db_path: Path,
    force: bool = False,
    timeout_s: float = 120.0,
) -> None:
    cid = spec["case_id"]
    if not force and cid in db["cases"] and db["cases"][cid].get("status") == "ok":
        return

    env = os.environ.copy()
    if spec.get("omp_threads") is not None:
        nt = str(spec["omp_threads"])
        env["OMP_NUM_THREADS"] = nt
        env["KORRINGA_NUM_THREADS"] = nt
        if spec["omp_threads"] == 1:
            env["OPENBLAS_NUM_THREADS"] = "1"
        else:
            env.pop("OPENBLAS_NUM_THREADS", None)
    else:
        env.pop("OPENBLAS_NUM_THREADS", None)

    t0 = time.perf_counter()
    with GPUMemoryMonitor() as gpu_mon:
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker-json", json.dumps(spec)],
                cwd=str(BENCH_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            proc = None
            err_msg = str(exc)

    wall = time.perf_counter() - t0
    rec: Dict[str, Any] = dict(spec)
    rec.pop("array_file", None)

    if timed_out:
        rec["status"] = "timeout"
        rec["wall_s"] = wall
        rec["peak_vram_mib"] = gpu_mon.peak_mib if spec.get("device") == "gpu" else 0.0
    elif proc is not None and proc.returncode == 0 and proc.stdout.strip():
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        rec.update(payload)
        if spec.get("device") == "cpu":
            rec["peak_vram_mib"] = 0.0
        else:
            cpp_vram = float((rec.get("stages") or {}).get("gpu_vram_mib", 0.0))
            rec["peak_vram_mib"] = max(cpp_vram, gpu_mon.peak_mib)
    else:
        err = (proc.stderr.strip().splitlines()[-1] if (proc and proc.stderr.strip()) else f"rc={proc.returncode if proc else -1}")
        rec["status"] = "OOM" if ("out of memory" in err.lower() or "out of vram" in err.lower()) else f"error: {err[:220]}"
        rec["wall_s"] = wall
        rec["peak_vram_mib"] = gpu_mon.peak_mib if spec.get("device") == "gpu" else 0.0

    db["cases"][cid] = rec
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_text(json.dumps(db, indent=2))
    tot_ms = (rec.get("stages") or {}).get("total_ms")
    extra = f"cpp={tot_ms:.1f}ms rss={rec.get('peak_rss_mib',0):.1f}MiB vram={rec.get('peak_vram_mib',0):.1f}MiB" if rec["status"] == "ok" and tot_ms else rec["status"]
    print(f"[korringa] {cid}: {extra}", flush=True)


def build_specs(suite: str, has_gpu: bool = True) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    devs = ["cpu", "gpu"] if has_gpu else ["cpu"]

    def _add(s: Dict[str, Any]) -> None:
        s["array_file"] = str(ARRAYS_DIR / f"{s['case_id']}.npz")
        specs.append(s)

    if suite in ("tier1_parity", "all"):
        for mk in TARGET_MATERIALS:
            for sz in ("compact", "full"):
                for sc in ("polar", "stereo", "energy"):
                    for dev in devs:
                        omp = 20 if dev == "cpu" else None
                        _add({
                            "suite": "tier1_parity", "geom_kind": "matrix",
                            "case_id": f"kor__tier1__{sz}__{mk}__{sc}__{dev}_p3",
                            "mat_key": mk, "size_tag": sz, "scan": sc, "tier": "tier1",
                            "device": dev, "omp_threads": omp, "propagator": "pair_rtr",
                            "method": "fgmres_p3_ord2", "formulation": "auto",
                        })
                    _add({
                        "suite": "tier1_parity", "geom_kind": "matrix",
                        "case_id": f"kor__tier2__{sz}__{mk}__{sc}__cpu20_shellgemm",
                        "mat_key": mk, "size_tag": sz, "scan": sc, "tier": "tier2",
                        "device": "cpu", "omp_threads": 20, "propagator": "shell_gemm",
                        "method": "fgmres_p3_ord2", "formulation": "auto",
                    })
                    if has_gpu:
                        _add({
                            "suite": "tier1_parity", "geom_kind": "matrix",
                            "case_id": f"kor__tier2__{sz}__{mk}__{sc}__gpu_p3",
                            "mat_key": mk, "size_tag": sz, "scan": sc, "tier": "tier2",
                            "device": "gpu", "propagator": "pair_rtr",
                            "method": "fgmres_p3_ord2", "formulation": "auto",
                        })
            _add({
                "suite": "tier1_parity", "geom_kind": "matrix",
                "case_id": f"kor__tier1_kph__compact__{mk}__polar__cpu",
                "mat_key": mk, "size_tag": "compact", "scan": "polar", "tier": "tier1_kph",
                "k_mode": "phagen",
                "device": "cpu", "omp_threads": 20, "propagator": "pair_rtr",
                "method": "fgmres_p3_ord2", "formulation": "auto",
            })

    if suite in ("tier2_corehole_v0", "all"):
        for mk in ("Cu111_3p", "Si001_2p", "W110_4f", "MgO001_O1s"):
            for scr, v0m, tag in [
                ("neutral", "constant", "neutral_const"),
                ("z_plus_one", "hedin_lundqvist_dynamic", "z1_hl_dyn"),
                ("slater_transition", "hedin_lundqvist_dynamic", "slater_hl_dyn"),
            ]:
                for sc in ("polar", "energy"):
                    _add({
                        "suite": "tier2_corehole_v0", "geom_kind": "matrix",
                        "case_id": f"kor__chv0__compact__{mk}__{sc}__{tag}",
                        "mat_key": mk, "size_tag": "compact", "scan": sc, "tier": "tier2",
                        "device": "cpu", "omp_threads": 20, "propagator": "shell_gemm",
                        "method": "fgmres_p3_ord2", "emitter_screening": scr, "v0_model": v0m,
                    })

    if suite in ("reciprocity_duality", "all"):
        slab = build_multidepth_slab("Cu111_3p", radius_A=12.8, n_emitter_layers=6)
        max_e = len(slab.emitter_indices)
        for ne in [e for e in (1, 2, 4, 6) if e <= max_e]:
            for sc, m_lbl in [("azimuthal", "m19"), ("polar", "m81")]:
                for form in ("forward", "reciprocity"):
                    for dev in devs:
                        _add({
                            "suite": "reciprocity_duality", "geom_kind": "slab",
                            "case_id": f"kor__recip__Cu111_slab_N{slab.n_atoms}_ne{ne}__{m_lbl}__{form}__{dev}",
                            "mat_key": "Cu111_3p", "radius_A": 12.8, "n_emitter_layers": 6,
                            "n_emitters": ne, "scan": sc, "theta_deg": 35.0, "n_phi": 19,
                            "device": dev, "omp_threads": (20 if dev == "cpu" else None),
                            "propagator": ("shell_gemm" if dev == "cpu" else "pair_rtr"),
                            "method": "fgmres_p3_ord2", "formulation": form,
                        })
        # Auto crossover probe (ne=6, m=19 should pick Reciprocity; ne=1, m=4500 stereo should pick Forward)
        for ne, sc, m_lbl in [(6, "azimuthal", "m19"), (1, "stereo", "m4500")]:
            for dev in devs:
                _add({
                    "suite": "reciprocity_duality", "geom_kind": "slab",
                    "case_id": f"kor__recip__Cu111_slab_N{slab.n_atoms}_ne{ne}__{m_lbl}__auto__{dev}",
                    "mat_key": "Cu111_3p", "radius_A": 12.8, "n_emitter_layers": 6,
                    "n_emitters": ne, "scan": sc, "theta_deg": 35.0, "n_phi": 19,
                    "device": dev, "omp_threads": (20 if dev == "cpu" else None),
                    "propagator": ("shell_gemm" if dev == "cpu" else "pair_rtr"),
                    "method": "fgmres_p3_ord2", "formulation": "auto",
                })

    if suite in ("adaptive_lmax", "all"):
        for gkind, mk, lbl_mk, sz in [("matrix", "WO3_001_W4f", "WO3_001_W4f", "full"), ("co_au", "Cu111_3p", "CO_Au111_C1s", "full")]:
            for eps, tag in [(0.0, "uniform"), (1e-3, "eps1e3"), (1e-4, "eps1e4"), (1e-5, "eps1e5")]:
                for dev in devs:
                    _add({
                        "suite": "adaptive_lmax", "geom_kind": gkind,
                        "case_id": f"kor__adapt__{lbl_mk}__{tag}__{dev}",
                        "mat_key": mk, "size_tag": sz, "scan": "polar",
                        "l_max": 12,
                        "adaptive_lmax": (eps > 0.0), "lmax_trunc_eps": (eps if eps > 0.0 else 1e-4),
                        "l_max_min": 4, "device": dev, "omp_threads": (20 if dev == "cpu" else None),
                        "propagator": "pair_rtr", "method": "fgmres_p3_ord2", "formulation": "forward",
                    })

    if suite in ("shell_gemm_cpu", "all"):
        for mk in ("Cu111_3p", "Si001_2p"):
            for lbl, cl in build_scaling_ladder(mk, include_fmm_large=False):
                for prop in ("pair_rtr", "shell_gemm"):
                    for nt in (1, 20):
                        _add({
                            "suite": "shell_gemm_cpu", "geom_kind": "scaling",
                            "case_id": f"kor__cpu__{lbl}__{prop}__cpu{nt}",
                            "mat_key": mk, "target_n_atoms": cl.n_atoms, "scan": "polar",
                            "device": "cpu", "omp_threads": nt, "propagator": prop,
                            "method": "fgmres_p3_ord2", "formulation": "forward",
                        })

    if suite in ("dft_barrier_cohen_fano", "all"):
        cube_file = str(DATA_DIR / "tmp_Cu111_vtot.cube")
        for ke in (20.0, 40.0, 150.0, 350.0):
            for bm in ("sharp_snell", "smooth_dft", "jennings_image"):
                _add({
                    "suite": "dft_barrier_cohen_fano", "geom_kind": "matrix",
                    "case_id": f"kor__barrier__Cu111_full__ke{int(ke)}__{bm}",
                    "mat_key": "Cu111_3p", "size_tag": "full", "scan": "polar",
                    "ke_eV": ke, "theta_max_deg": 88.0, "step_deg": 1.0,
                    "barrier_model": bm,
                    "dft_cube": (cube_file if bm == "smooth_dft" else ""),
                    "dft_level3_only": (bm == "smooth_dft"),
                    "v0_model": "constant",
                    "device": "cpu", "omp_threads": 20, "propagator": "pair_rtr",
                    "method": "fgmres_p3_ord2", "formulation": "forward",
                })
        for ke in (40.0, 150.0):
            _add({
                "suite": "dft_barrier_cohen_fano", "geom_kind": "matrix",
                "case_id": f"kor__barrier__Cu111_full__ke{int(ke)}__dft_projected",
                "mat_key": "Cu111_3p", "size_tag": "full", "scan": "polar",
                "ke_eV": ke, "theta_max_deg": 88.0, "step_deg": 1.0,
                "barrier_model": "smooth_dft",
                "dft_cube": cube_file,
                "v0_model": "dft_projected",
                "device": "cpu", "omp_threads": 20, "propagator": "pair_rtr",
                "method": "fgmres_p3_ord2", "formulation": "forward",
            })
        for cm in ("single_atom0", "incoherent_dimer", "sigma_g", "sigma_u"):
            for form in ("forward", "reciprocity"):
                _add({
                    "suite": "dft_barrier_cohen_fano", "geom_kind": "cohen_fano",
                    "case_id": f"kor__cohen_fano__N2__{cm}__{form}",
                    "mat_key": "Cu111_3p", "bond_A": 1.10, "coherent_mode": cm,
                    "scan": "polar", "ke_eV": 150.0, "pol_theta_deg": 90.0,
                    "device": "cpu", "omp_threads": 4, "propagator": "pair_rtr",
                    "method": "fgmres_p3_ord2", "formulation": form, "thermal": False,
                })

    if suite in ("fmm_scaling", "all"):
        for mk in ("Cu111_3p", "Si001_2p"):
            for lbl, cl in build_scaling_ladder(mk, include_fmm_large=True):
                n = cl.n_atoms
                if n <= 1000:
                    _add({
                        "suite": "fmm_scaling", "geom_kind": "scaling",
                        "case_id": f"kor__fmm__{lbl}__pair_rtr__cpu",
                        "mat_key": mk, "target_n_atoms": n, "scan": "polar",
                        "device": "cpu", "omp_threads": 20,
                        "propagator": "pair_rtr", "method": "fgmres_p3_ord2", "formulation": "forward",
                    })
                if has_gpu:
                    _add({
                        "suite": "fmm_scaling", "geom_kind": "scaling",
                        "case_id": f"kor__fmm__{lbl}__pair_rtr__gpu",
                        "mat_key": mk, "target_n_atoms": n, "scan": "polar",
                        "device": "gpu",
                        "enable_k5_prune": (n >= 2500), "prune_tau": 1e-6,
                        "propagator": "pair_rtr", "method": "fgmres_p3_ord2", "formulation": "forward",
                    })
                _add({
                    "suite": "fmm_scaling", "geom_kind": "scaling",
                    "case_id": f"kor__fmm__{lbl}__shell_gemm__cpu20",
                    "mat_key": mk, "target_n_atoms": n, "scan": "polar",
                    "device": "cpu", "omp_threads": 20,
                    "enable_k5_prune": (n >= 2500), "prune_tau": 1e-6,
                    "propagator": "shell_gemm", "method": "fgmres_p3_ord2", "formulation": "forward",
                })
                for dev in devs:
                    _add({
                        "suite": "fmm_scaling", "geom_kind": "scaling",
                        "case_id": f"kor__fmm__{lbl}__fmm_octree__{dev}",
                        "mat_key": mk, "target_n_atoms": n, "scan": "polar",
                        "device": dev, "omp_threads": (20 if dev == "cpu" else None),
                        "propagator": "fmm_octree", "method": "fgmres_p3_ord2", "formulation": "forward",
                        "fmm_leaf_max": (48 if dev == "gpu" else 16), "fmm_p": 10, "fmm_mac": 0.55, "fmm_tau": 1e-5,
                    })
                if has_gpu and n <= 500:
                    _add({
                        "suite": "fmm_scaling", "geom_kind": "scaling",
                        "case_id": f"kor__fmm__{lbl}__dense_lu_gpu",
                        "mat_key": mk, "target_n_atoms": n, "scan": "polar",
                        "device": "gpu", "propagator": "pair_rtr", "method": "dense_lu", "formulation": "forward",
                    })
    return specs


def main() -> int:
    ap = argparse.ArgumentParser(description="Run korringa benchmarks.")
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--suite", default="all", choices=[
        "tier1_parity", "tier2_corehole_v0", "reciprocity_duality",
        "adaptive_lmax", "shell_gemm_cpu", "dft_barrier_cohen_fano",
        "fmm_scaling", "all",
    ])
    ap.add_argument("--out-json", default=str(DATA_DIR / "korringa_results.json"))
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.worker_json:
        return _execute_worker(json.loads(args.worker_json))

    db_path = Path(args.out_json)
    db = json.loads(db_path.read_text()) if db_path.exists() else {"cases": {}}
    specs = build_specs(args.suite, has_gpu=(not args.no_gpu))
    print(f"[korringa] Executing {len(specs)} benchmark configurations -> {db_path.name}", flush=True)
    for sp in specs:
        _run_in_subprocess(sp, db, db_path, force=args.force, timeout_s=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
