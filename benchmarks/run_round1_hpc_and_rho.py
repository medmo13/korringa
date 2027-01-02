#!/usr/bin/env python3
"""Round-1 reproducible benchmark suite saved under korringa/benchmarks/ (NOT paper/).

Generates three JSON outputs for @paper-editor:
  1. benchmarks/round1_openmp_scaling.json:
     - Matched CPU PairRTR vs GPU PairRTR strong scaling on Cu(111) N=217, l_max=6
       (71-pt polar scan, 150 eV, OMP_WAIT_POLICY=ACTIVE, OMP_PROC_BIND=CLOSE)
     - Explicit CPU FmmOctree strong scaling at N=217 (for diagnostic before/after comparison)
       and at N=500 (large-cluster FMM regime where N >= 400).
     - Fixed-cluster Si(100) 5.88 keV (N=64, l_max=8,12,16,20) CUDA FGMRES FP32.
  2. benchmarks/round1_spectral_radii.json:
     - Measured spectral radii rho(T G_0) via korringa._korringa.estimate_spectral_radius
       (power iteration, 12 steps) across representative benchmark regimes:
       Cu(001) 150/350/500 eV, Cu(111) 150 eV, W(110) 60/150 eV,
       c(2x2)-CO/Ni(100) 150 eV, CO/Fe(001) 1202 eV, Si(100) 5880 eV.
  3. benchmarks/round1_coni100_boss_displaced.json:
     - Displaced-start c(2x2)-CO/Ni(100) C 1s PhD (Hoeft 2003) 2D BOSS optimization
       starting at (d_C-Ni=1.60 A, d_C-O=1.18 A) with corrected Ni(100) z_surf = -d_C-Ni.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

import korringa as kg
from korringa import _korringa
from korringa import metrics as kp_metrics
from korringa.fit import FitConfig, FitParameter, FitParameterTree, run_boss_fit
from korringa.slab import tpp2m_imfp_A

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
OUT_SCALING = BENCH_DIR / "round1_openmp_scaling.json"
OUT_RHO = BENCH_DIR / "round1_spectral_radii.json"
OUT_BOSS = BENCH_DIR / "round1_coni100_boss_displaced.json"

DATA_CONI_CSV = (
    BENCH_DIR
    / "grounded"
    / "data"
    / "Full_Potential_MsSpec/03-07-2023--rad_tau/nmt_validation/solid_co_ni/digitise/fig4_C2x2_0deg_expt.csv"
)


def _run_omp_sweep(
    builder_code: str,
    prop_mode: str,
    threads_list: list[int],
    *,
    energy_eV: float = 150.0,
    repeats: int = 3,
    tol: float = 1e-4,
) -> list[dict[str, Any]]:
    snippet = f"""
import json, korringa as kg
cl = {builder_code}
sim = kg.Simulation(
    cl,
    propagator_config=kg.PropagatorConfig(mode={prop_mode!r}),
    solver_config=kg.SolverConfig(method='fgmres', device='cpu', precision='fp64', tol={tol}),
)
sim.polar_scan(energy_eV={energy_eV}, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=10.0, phi_deg=0.0)
ts = []
st = []
r = None
for _ in range({repeats}):
    r = sim.polar_scan(energy_eV={energy_eV}, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=1.0, phi_deg=0.0)
    ts.append(float(r.total_ms))
    st.append(float(r.solve_ms))
med = float(sorted(ts)[len(ts)//2])
smed = float(sorted(st)[len(st)//2])
print(json.dumps({{
    'n_atoms': int(cl.n_atoms),
    'n_unknowns': int(cl.n_atoms * (cl.l_max + 1) ** 2),
    'median_ms': round(med, 2),
    'solve_median_ms': round(smed, 2),
    'all_ms': [round(x, 2) for x in ts],
    'method': str(r.method_used),
    'propagator': str(r.propagator_used),
    'device': str(r.device_used),
    'precision': str(r.precision_used),
    'iters': int(r.iterations),
    'res': float(r.final_rel_residual),
}}))
"""
    rows: list[dict[str, Any]] = []
    for t in threads_list:
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(t)
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OMP_WAIT_POLICY"] = "ACTIVE"
        env["OMP_PROC_BIND"] = "close"
        env["OMP_PLACES"] = "cores"
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=240,
        )
        d = json.loads(proc.stdout.strip().splitlines()[-1])
        d["threads"] = t
        rows.append(d)
        print(
            f"[Scaling {prop_mode:4s}] N={d['n_atoms']} T={t:2d} | "
            f"total={d['median_ms']:7.1f} ms solve={d['solve_median_ms']:7.1f} ms | "
            f"prop={d['propagator']} it={d['iters']} res={d['res']:.2e}",
            flush=True,
        )
    t1 = rows[0]["median_ms"]
    s1 = rows[0]["solve_median_ms"]
    for d in rows:
        d["speedup_vs_1t"] = round(t1 / max(d["median_ms"], 1e-9), 3)
        d["solve_speedup_vs_1t"] = round(s1 / max(d["solve_median_ms"], 1e-9), 3)
        d["efficiency"] = round(d["speedup_vs_1t"] / d["threads"], 3)
    return rows


def bench_scaling() -> dict[str, Any]:
    threads = [1, 2, 4, 8, 12, 16, 20]
    cu217_expr = "kg.cu_111(radius=10.5, depth=7.0, l_max=6)"
    rtr_omp = _run_omp_sweep(cu217_expr, "rtr", threads, repeats=3)
    fmm_217_omp = _run_omp_sweep(cu217_expr, "fmm", [1, 4, 8, 20], repeats=3)

    # Large-cluster FMM regime (N >= 400): 9x9x6 = 486 Cu atoms, l_max=5
    cu486_expr = (
        "(lambda a=2.55: kg.Cluster("
        "__import__('numpy').stack(__import__('numpy').meshgrid("
        "(__import__('numpy').arange(9)-4.0)*a, "
        "(__import__('numpy').arange(9)-4.0)*a, "
        "-__import__('numpy').arange(6)*a, indexing='ij'), axis=-1).reshape(-1, 3), "
        "['Cu']*486, emitter_index=0, core_level='2p', l_max=5, z_surf=0.5))()"
    )
    fmm_486_omp = _run_omp_sweep(cu486_expr, "fmm", [1, 4, 8, 20], energy_eV=200.0, repeats=1)

    cl = kg.cu_111(radius=10.5, depth=7.0, l_max=6)
    gpu_rows: list[dict[str, Any]] = []
    t1_rtr = rtr_omp[0]["median_ms"]
    t20_rtr = rtr_omp[-1]["median_ms"]
    for label, prec in [
        ("CUDA FGMRES (PairRTR, FP64)", "fp64"),
        ("CUDA FGMRES (PairRTR, FP32)", "fp32"),
    ]:
        sim = kg.Simulation(
            cl,
            propagator_config=kg.PropagatorConfig(mode="rtr"),
            solver_config=kg.SolverConfig(method="fgmres", device="cuda", precision=prec, tol=1e-4),
        )
        sim.polar_scan(energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=10.0, phi_deg=0.0)
        ts = []
        r = None
        for _ in range(3):
            r = sim.polar_scan(
                energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=70.0, step_deg=1.0, phi_deg=0.0
            )
            ts.append(float(r.total_ms))
        assert r is not None
        med = float(sorted(ts)[1])
        row = {
            "label": label,
            "method": str(r.method_used),
            "propagator": str(r.propagator_used),
            "device": str(r.device_used),
            "precision": str(r.precision_used),
            "median_ms": round(med, 2),
            "speedup_vs_1t_rtr": round(t1_rtr / max(med, 1e-9), 2),
            "speedup_vs_20t_rtr": round(t20_rtr / max(med, 1e-9), 2),
            "iters": int(r.iterations),
            "res": float(r.final_rel_residual),
        }
        gpu_rows.append(row)
        print(
            f"[GPU] {label:28s} | {row['median_ms']:6.1f} ms | "
            f"{row['speedup_vs_1t_rtr']:5.1f}x vs 1T | {row['speedup_vs_20t_rtr']:4.1f}x vs 20T | "
            f"res={row['res']:.2e}",
            flush=True,
        )

    # Fixed-cluster Si(100) 5.88 keV high-l_max
    import ase.build

    slab = ase.build.diamond100("Si", size=(4, 4, 4), vacuum=5.0)
    pos = slab.get_positions()
    em = int(np.argmax(pos[:, 2]))
    syms = slab.get_chemical_symbols()
    haxped_rows: list[dict[str, Any]] = []
    for lmax in (8, 12, 16, 20):
        cl_si = kg.Cluster(
            pos - pos[em], syms, emitter_index=em, core_level="2p", l_max=lmax, z_surf=0.5, V0_eV=12.0
        )
        s_si = kg.Simulation(
            cl_si,
            propagator_config=kg.PropagatorConfig(mode="rtr"),
            solver_config=kg.SolverConfig(method="fgmres", device="cuda", precision="fp32", tol=1e-3),
        )
        s_si.polar_scan(energy_eV=5880.0, theta_min_deg=0.0, theta_max_deg=60.0, step_deg=30.0, phi_deg=0.0)
        t0 = time.perf_counter()
        rr = s_si.polar_scan(
            energy_eV=5880.0, theta_min_deg=0.0, theta_max_deg=60.0, step_deg=5.0, phi_deg=0.0
        )
        wt = time.perf_counter() - t0
        haxped_rows.append(
            {
                "l_max": lmax,
                "n_atoms": int(cl_si.n_atoms),
                "n_unknowns": int(cl_si.n_atoms * (lmax + 1) ** 2),
                "wall_s": round(wt, 3),
                "kernel_ms": round(float(rr.total_ms), 2),
                "method": str(rr.method_used),
                "propagator": str(rr.propagator_used),
                "device": str(rr.device_used),
                "precision": str(rr.precision_used),
                "vram_mib": round(float(rr.gpu_vram_mib), 1),
                "iterations": int(rr.iterations),
                "final_rel_residual": float(rr.final_rel_residual),
            }
        )
        print(
            f"[Si100 5880eV] l={lmax:2d} n={cl_si.n_atoms * (lmax + 1) ** 2:5d} | "
            f"{wt:.3f}s | res={rr.final_rel_residual:.2e}",
            flush=True,
        )

    return {
        "env": {
            "OMP_WAIT_POLICY": "ACTIVE",
            "OMP_PROC_BIND": "close",
            "OMP_PLACES": "cores",
            "OPENBLAS_NUM_THREADS": "1",
        },
        "cu111_n217_l6_rtr_omp": rtr_omp,
        "cu111_n217_l6_fmm_omp": fmm_217_omp,
        "cu_n486_l5_fmm_omp": fmm_486_omp,
        "cu111_n217_l6_gpu": gpu_rows,
        "si100_5880eV_cuda_fp32": haxped_rows,
    }


def _build_coni100_geom(d_c_ni: float, d_c_o: float, *, radius_A: float = 6.8, l_max: int = 7) -> kg.Cluster:
    a = 3.524
    h = a / 2.0
    c_pos = np.array([0.0, 0.0, float(d_c_ni)])
    o_pos = c_pos + np.array([0.0, 0.0, float(d_c_o)])
    pos, sym = [c_pos, o_pos], ["C", "O"]
    for dx, dy in ((a, 0.0), (-a, 0.0), (0.0, a), (0.0, -a)):
        pos.append(c_pos + np.array([dx, dy, 0.0]))
        sym.append("C")
        pos.append(o_pos + np.array([dx, dy, 0.0]))
        sym.append("O")
    n = int(radius_A / h) + 2
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            for k in range(-2 * n, 1):
                if (i + j + k) % 2:
                    continue
                p = np.array([i * h, j * h, k * h])
                if np.linalg.norm(p - c_pos) <= radius_A:
                    pos.append(p)
                    sym.append("Ni")
    pos_arr = np.asarray(pos, dtype=np.float64) - c_pos
    return kg.Cluster(
        pos_arr,
        sym,
        emitter_index=0,
        l_max=l_max,
        z_surf=float(d_c_o),  # Matches run_boss_structure_fit.py IMFP attenuation plane above CO overlayer.
        V0_eV=10.5,
        temperature_K=300.0,
        debye_temp_K=450.0,
        core_level="1s",
    )


def _measure_rho(label: str, cluster: kg.Cluster, energy_eV: float, *, n_steps: int = 12) -> dict[str, Any]:
    cl_d = cluster.to_c_dict()
    init_d = {
        "n_core": 1,
        "l_core": 0,
        "emitter_indices": [int(cluster.emitter_index)],
        "emitter_weights": [1.0],
    }
    pot_cfg = kg.PotentialConfig(l_max=cluster.l_max, device="cpu").to_c_dict()
    prop_cfg = kg.PropagatorConfig(mode="rtr").to_c_dict()
    pot_data = _korringa.compute_potential(cl_d, init_d, pot_cfg, None)
    e_arr = np.array([float(energy_eV)], dtype=np.float64)
    phases = _korringa.compute_phase_shifts(cl_d, pot_data, init_d, e_arr, pot_cfg)
    tmat = _korringa.compute_tmatrix(phases, cl_d, pot_cfg)
    k_tilde = complex(np.asarray(phases["k_tilde"])[0])
    rtr_plan = _korringa.build_rtr_plan(cl_d, k_tilde, prop_cfg, tmat, 0)
    rho_3 = float(_korringa.estimate_spectral_radius(rtr_plan, tmat, 0, True, 3, None))
    rho_n = float(_korringa.estimate_spectral_radius(rtr_plan, tmat, 0, True, n_steps, None))
    row = {
        "system": label,
        "n_atoms": int(cluster.n_atoms),
        "l_max": int(cluster.l_max),
        "n_unknowns": int(cluster.n_atoms * (cluster.l_max + 1) ** 2),
        "energy_eV": float(energy_eV),
        "k_re_A_inv": round(k_tilde.real, 4),
        "k_im_A_inv": round(k_tilde.imag, 4),
        "rho_3step": round(rho_3, 4),
        f"rho_{n_steps}step": round(rho_n, 4),
        "neumann_convergent": bool(rho_n < 1.0),
    }
    print(
        f"[rho] {label:26s} E={energy_eV:6.0f} eV N={cluster.n_atoms:3d} l={cluster.l_max:2d} | "
        f"rho_3={rho_3:.3f} rho_{n_steps}={rho_n:.3f} ({'conv' if rho_n < 1.0 else 'DIV'})",
        flush=True,
    )
    return row


def bench_spectral_radii() -> list[dict[str, Any]]:
    import ase.build

    cu001 = ase.build.fcc100("Cu", size=(4, 4, 4), vacuum=5.0)
    pos_cu = cu001.get_positions()
    em_cu = int(np.argsort(pos_cu[:, 2])[len(pos_cu) // 2])
    cl_cu001_6 = kg.Cluster(
        pos_cu - pos_cu[em_cu],
        cu001.get_chemical_symbols(),
        emitter_index=em_cu,
        core_level="2p",
        l_max=6,
        z_surf=float(pos_cu[:, 2].max() - pos_cu[em_cu, 2]),
        V0_eV=10.5,
    )
    cl_cu001_10 = kg.Cluster(
        pos_cu - pos_cu[em_cu],
        cu001.get_chemical_symbols(),
        emitter_index=em_cu,
        core_level="2p",
        l_max=10,
        z_surf=float(pos_cu[:, 2].max() - pos_cu[em_cu, 2]),
        V0_eV=10.5,
    )

    cu111 = kg.cu_111(radius=10.5, depth=7.0, l_max=6)

    w110 = ase.build.bcc110("W", a=3.165, size=(4, 4, 4), vacuum=5.0)
    pos_w = w110.get_positions()
    em_w = int(np.argsort(pos_w[:, 2])[len(pos_w) // 2])
    cl_w110_6 = kg.Cluster(
        pos_w - pos_w[em_w],
        w110.get_chemical_symbols(),
        emitter_index=em_w,
        core_level="4f",
        l_max=6,
        z_surf=float(pos_w[:, 2].max() - pos_w[em_w, 2]),
        V0_eV=12.0,
    )

    co_ni = _build_coni100_geom(1.73, 1.13, radius_A=6.8, l_max=7)

    fe001 = ase.build.bcc100("Fe", a=2.866, size=(4, 4, 4), vacuum=5.0)
    pos_fe = fe001.get_positions()
    # Add atop CO above central Fe
    cx, cy = np.mean(pos_fe[:, 0]), np.mean(pos_fe[:, 1])
    top_z = float(pos_fe[:, 2].max())
    c_pos = np.array([[cx, cy, top_z + 1.80]])
    o_pos = np.array([[cx, cy, top_z + 2.95]])
    pos_cofe = np.vstack([c_pos, o_pos, pos_fe]) - c_pos
    syms_cofe = ["C", "O"] + fe001.get_chemical_symbols()
    cl_cofe = kg.Cluster(
        pos_cofe, syms_cofe, emitter_index=0, core_level="1s", l_max=10, z_surf=-1.80, V0_eV=11.0
    )

    si100 = ase.build.diamond100("Si", size=(4, 4, 4), vacuum=5.0)
    pos_si = si100.get_positions()
    em_si = int(np.argmax(pos_si[:, 2]))
    cl_si = kg.Cluster(
        pos_si - pos_si[em_si],
        si100.get_chemical_symbols(),
        emitter_index=em_si,
        core_level="2p",
        l_max=8,
        z_surf=0.5,
        V0_eV=12.0,
    )

    return [
        _measure_rho("Cu(001) N=64 l=6", cl_cu001_6, 150.0),
        _measure_rho(
            "Cu(001) N=64 l=8",
            kg.Cluster(
                cl_cu001_6.positions,
                cl_cu001_6.symbols,
                emitter_index=em_cu,
                core_level="2p",
                l_max=8,
                z_surf=cl_cu001_6.z_surf,
                V0_eV=10.5,
            ),
            350.0,
        ),
        _measure_rho("Cu(001) N=64 l=10", cl_cu001_10, 500.0),
        _measure_rho("Cu(111) N=217 l=6", cu111, 150.0),
        _measure_rho("W(110) N=64 l=6", cl_w110_6, 60.0),
        _measure_rho("W(110) N=64 l=6", cl_w110_6, 150.0),
        _measure_rho("CO/Ni(100) N=56 l=7", co_ni, 150.0),
        _measure_rho("CO/Fe(001) N=66 l=10", cl_cofe, 1202.0),
        _measure_rho("Si(100) N=64 l=8", cl_si, 5880.0),
    ]


def _phd_chi(energies: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    vals = np.maximum(np.asarray(intensity, dtype=np.float64), 1e-30)
    log_i = np.log(vals)
    coeffs = np.polyfit(energies, log_i, 3)
    i0 = np.exp(np.polyval(coeffs, energies))
    return (vals - i0) / np.maximum(i0, 1e-30)


def _best_dv0_rp_and_r(
    e_sim: np.ndarray,
    e_pad: np.ndarray,
    chi_pad: np.ndarray,
    chi_exp: np.ndarray,
    *,
    vi: float = 4.0,
) -> tuple[float, float, float, np.ndarray]:
    best_rp = float("inf")
    best_dv = 0.0
    best_r = -1.0
    best_shifted = np.interp(e_sim, e_pad, chi_pad)
    for dv in np.arange(-16.0, 16.5, 1.0):
        c_sh = np.interp(e_sim, e_pad + float(dv), chi_pad)
        rp = float(kp_metrics.pendry_rp(e_sim, c_sh, chi_exp, vi=vi, axis="energy", input_kind="chi"))
        if np.isfinite(rp) and rp < best_rp:
            best_rp = rp
            best_dv = float(dv)
            best_shifted = c_sh
            if np.std(c_sh) > 1e-12 and np.std(chi_exp) > 1e-12:
                best_r = float(np.corrcoef(c_sh, chi_exp)[0, 1])
    return best_dv, best_rp, best_r, best_shifted


def bench_boss_coni100_displaced() -> dict[str, Any]:
    import taris

    d1_start, d2_start = 1.60, 1.18
    rows = [
        r for r in csv.reader(ln for ln in open(DATA_CONI_CSV, encoding="utf-8") if not ln.startswith("#"))
    ]
    arr = np.array(rows[1:], dtype=np.float64)
    e_exp, chi_exp_raw = arr[:, 0], arr[:, 1]
    e_sim = np.arange(72.0, 305.0, 6.0)
    e_pad = np.arange(54.0, 325.0, 6.0)
    chi_exp = np.interp(e_sim, e_exp, chi_exp_raw)
    imfp_co = np.asarray([float(tpp2m_imfp_A(float(e), material="Ni")) for e in e_pad], dtype=np.float64)

    def _eval(d1: float, d2: float) -> np.ndarray:
        cl = _build_coni100_geom(d1, d2, radius_A=6.8, l_max=7)
        t_res = taris.Calculator(
            spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=7
        ).calculate(cl.to_taris(), kinetic_energy=[float(e) for e in e_pad], level="1s")
        cl_t, t_pt = kg.from_taris((cl, t_res), v0_eV=10.5, imfp_A=imfp_co)
        for sp in cl_t.species:
            sp.debye_temp_K = 450.0
        pot = kg.PotentialConfig(
            l_max=7, imfp_override_A=-1.0, thermal_model="brouder", include_zpm=True, device="cpu"
        )
        solv = kg.SolverConfig(
            method="fgmres", device="cpu", precision="fp64", tol=1e-6, thermal_tmatrix=True
        )
        post = kg.PostConfig(
            pol_mode="fixed_linear",
            pol_theta_deg=30.0,
            pol_phi_deg=0.0,
            fixed_crystal=True,
            apply_snell_jacobian=False,
            cone_sigma_deg=2.5,
            device="cpu",
        )
        res = kg.Simulation(
            cl_t, external_phases=t_pt, potential_config=pot, solver_config=solv, post_config=post
        ).run(e_pad, np.array([0.0]), np.array([0.0]))
        return _phd_chi(e_pad, np.asarray(res.intensity, dtype=np.float64).ravel())

    cache: dict[tuple[float, float], tuple[float, float, float, np.ndarray]] = {}
    trace: list[dict[str, Any]] = []

    def _obj(x: np.ndarray) -> float:
        d1, d2 = float(x[0]), float(x[1])
        key = (round(d1, 4), round(d2, 4))
        if key in cache:
            return cache[key][0]
        t0 = time.perf_counter()
        chi_pad = _eval(d1, d2)
        dt = time.perf_counter() - t0
        dv, rp, r_p, chi_sh = _best_dv0_rp_and_r(e_sim, e_pad, chi_pad, chi_exp, vi=4.0)
        cache[key] = (rp, dv, r_p, chi_sh)
        trace.append(
            {
                "eval": len(trace) + 1,
                "d_C_Ni": round(d1, 5),
                "d_C_O": round(d2, 5),
                "rp": round(rp, 5),
                "r": round(r_p, 5),
                "dv0_eV": round(dv, 2),
                "wall_s": round(dt, 3),
            }
        )
        print(
            f"[BOSS displaced] eval {len(trace):2d}: ({d1:.3f}, {d2:.3f}) -> "
            f"R_P={rp:.3f} r={r_p:.3f} dV0={dv:+.1f} ({dt:.2f}s)",
            flush=True,
        )
        return rp

    # Evaluate displaced start first so trace[0] is genuinely displaced.
    rp_init_val = _obj(np.array([d1_start, d2_start]))
    tree = FitParameterTree(
        [
            FitParameter("d_C_Ni", value=d1_start, bounds=(1.55, 1.95), is_spatial=True),
            FitParameter("d_C_O", value=d2_start, bounds=(1.08, 1.22), is_spatial=True),
        ]
    )
    cfg = FitConfig(
        loss_mode="pendry_rp",
        use_boss=True,
        use_lbfgs=False,
        boss_initpts=8,
        boss_iterpts=18,
        boss_yrange=(0.0, 1.6),
        enforce_wavelength_step_cap=False,
        seed=42,
    )
    t_b0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t_b0

    rp_init, dv_init, r_init, chi_init_sh = cache[(round(d1_start, 4), round(d2_start, 4))]
    d1_opt = float(res.best_params["d_C_Ni"])
    d2_opt = float(res.best_params["d_C_O"])
    key_opt = (round(d1_opt, 4), round(d2_opt, 4))
    if key_opt not in cache:
        _obj(np.array([d1_opt, d2_opt]))
    rp_opt, dv_opt, r_opt, chi_best_sh = cache[key_opt]
    vi = 4.0
    rr_var = math.sqrt(8.0 * vi / max(float(e_sim[-1] - e_sim[0]), 1.0))

    surr = res.boss_surrogate or {}
    return {
        "system": "c(2x2)-CO/Ni(100) C 1s PhD (Hoeft 2003, displaced start)",
        "n_atoms": 56,
        "z_surf_convention": "IMFP attenuation plane at z_surf = +d_C_O (top of CO overlayer, matching run_boss_structure_fit.py)",
        "d_C_Ni_start": d1_start,
        "d_C_O_start": d2_start,
        "d_C_Ni_opt": round(d1_opt, 5),
        "d_C_O_opt": round(d2_opt, 5),
        "d_C_Ni_lit": 1.73,
        "d_C_O_lit": 1.13,
        "rp_init": round(float(rp_init), 5),
        "rp_opt": round(float(rp_opt), 5),
        "r_init": round(float(r_init), 5),
        "r_opt": round(float(r_opt), 5),
        "dv0_init_eV": round(float(dv_init), 2),
        "dv0_opt_eV": round(float(dv_opt), 2),
        "rr_pendry": round(float(rr_var), 5),
        "boss_wall_s": round(float(wall_s), 2),
        "n_evals": len(trace),
        "eval_trace": trace,
        "energies_eV": [float(e) for e in e_sim],
        "chi_exp": [float(x) for x in chi_exp],
        "chi_init": [float(x) for x in chi_init_sh],
        "chi_boss_best": [float(x) for x in chi_best_sh],
        "boss_surrogate_axes": surr.get("grid_2d_axes", []),
        "boss_surrogate_mu": surr.get("mu_2d", []),
        "rp_init_sanity": float(rp_init_val),
    }


def main() -> None:
    which = set(sys.argv[1:]) or {"scaling", "rho", "boss"}
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    if "scaling" in which:
        data = bench_scaling()
        OUT_SCALING.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Wrote {OUT_SCALING}", flush=True)
    if "rho" in which:
        data = bench_spectral_radii()
        OUT_RHO.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Wrote {OUT_RHO}", flush=True)
    if "boss" in which:
        data = bench_boss_coni100_displaced()
        OUT_BOSS.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Wrote {OUT_BOSS}", flush=True)


if __name__ == "__main__":
    main()
