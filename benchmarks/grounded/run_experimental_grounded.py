#!/usr/bin/env python3
"""Grounded 4-Code Experimental Benchmark (Experiment vs korringa+Taris vs EDAC vs MsSpec vs FEFF6L t_l).

Runs ALL 4 real experimental datasets side-by-side against:
  1. korringa v0.5.0 + bundled Taris v0.2.0 (real muffin-tin H-L SR + Brouder DW)
  2. Fresh compiled EDAC (internal MT, recursion orders 1..8, matching geometry/T/pol)
  3. Fresh MsSpec (MI on small clusters; RA order 4 on CO/Fe(001), H-L complex + DW)
  4. korringa v0.5.0 with fresh FEFF6L t_l phase shifts + Taris radial dipole integrals
  5. Author published simulation where available (CO/Ni(100), h-BN/Ni(111))

Datasets (read-only):
  1. c(2x2)-CO/Ni(100) C 1s normal-emission PhD (Hoeft 2003, 70-300 eV)
  2. h-BN/Ni(111) N 1s 1D PhD (hbnni-data.zip, exact 50-atom cluster + author calc)
  3. Sb/Ag(111) Sb 4d azimuthal LEPD (Cruguel 1997, Ek=45 eV, theta=40 deg)
  4. CO/Fe(001) C 1s polar XPD (Saiki 1989, Ek=1202 eV, tilt tau=55 deg, 4 domains)

Outputs under benchmarks/grounded/experimental_grounded/:
  - experimental_grounded.json
  - experimental_grounded_4systems.png
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import csv
import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple
import zipfile

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_OUT_DIR = _SCRIPT_DIR / "experimental_grounded"
_EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac"

for _p in (str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import metrics
from korringa.slab import tpp2m_imfp_A
import taris
from korringa import io_legacy

_FEFF6L_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "feff" / "feff6l"
_MSSPEC_SRC_CANDIDATES = [
    Path(_os.environ.get("KORRINGA_MSSPEC_SRC", "")),
    Path.home() / "Desktop/REAL-WORK/000000spec_CODES/msspec/msspec_python3/src",
    Path(_EXT) / "000000spec_CODES/msspec/msspec_python3/src",
]
_ATOMIC_Z = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "Mg": 12, "Si": 14, "S": 16, "Fe": 26, "Ni": 28, "Cu": 29, "Mo": 42, "Ag": 47, "Sb": 51, "W": 74}
_FEFF_HOLE = {"1s": "1 1.0", "2p": "4 1.0", "3p": "4 1.0", "3d": "1 1.0", "4d": "1 1.0", "4f": "1 1.0"}


def _find_msspec_src() -> Path:
    for p in _MSSPEC_SRC_CANDIDATES:
        if str(p) and (p / "msspec" / "calculator.py").is_file():
            return p
    raise FileNotFoundError("MsSpec source tree not found (set KORRINGA_MSSPEC_SRC)")


_MSSPEC_EXP_WORKER = """
import json, resource, shutil, sys, time
try:
    _s, _h = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (_h, _h))
except Exception:
    pass
import numpy as np
cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["msspec_src"])
from ase import Atoms
from msspec.calculator import MSSPEC
atoms = Atoms(symbols=cfg["symbols"], positions=np.asarray(cfg["positions"], dtype=float), pbc=False)
atoms.absorber = int(cfg["emitter_index"])
shutil.rmtree(cfg["folder"], ignore_errors=True)
pol_arg = None if cfg["pol_mode"] == "unpolarized" else "linear_qOz"
calc = MSSPEC(spectroscopy="PED", algorithm=cfg["algorithm"], polarization=pol_arg, folder=cfg["folder"], txt=None)
calc.set_atoms(atoms)
if cfg.get("scalar_rel", False):
    calc.muffintin_parameters.set_parameter("relativistic_mode", "scalar_relativistic")
calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg["v0_eV"]))
calc.tmatrix_parameters.set_parameter("exchange_correlation", "hedin_lundqvist_complex")
calc.tmatrix_parameters.set_parameter("lmax_mode", "imposed")
calc.tmatrix_parameters.set_parameter("lmaxt", int(cfg["l_max"]))
if cfg["algorithm"] == "expansion":
    calc.calculation_parameters.set_parameter("scattering_order", int(cfg.get("scattering_order", 4)))
    calc.calculation_parameters.set_parameter("RA_cutoff", int(cfg.get("ra_cutoff", 2)))
if cfg.get("temperature_K", 0.0) > 0.0 and cfg.get("debye_temp_K", 0.0) > 0.0:
    calc.calculation_parameters.set_parameter("vibrational_damping", cfg.get("vib_mode", "debye_waller"))
    calc.calculation_parameters.set_parameter("use_debye_model", True)
    calc.calculation_parameters.set_parameter("temperature", float(cfg["temperature_K"]))
    calc.calculation_parameters.set_parameter("debye_temperature", float(cfg["debye_temp_K"]))
    calc.calculation_parameters.set_parameter("vibration_scaling", 1.0)
else:
    calc.calculation_parameters.set_parameter("vibrational_damping", None)
calc.calculation_parameters.set_parameter("mean_free_path", float(cfg["imfp_A"]))
calc.source_parameters.set_parameter("theta", float(cfg["thlum"]))
calc.source_parameters.set_parameter("phi", 0.0)
calc.spec_parameters.set_parameter("ped_imod", 0)
t0 = time.perf_counter()
if cfg["scan"] == "energy":
    _es = np.asarray(cfg["energies"], dtype=float)
    if _es.size == 1:
        _ke = float(_es[0])
    elif _es.size >= 2 and np.allclose(np.diff(_es), _es[1] - _es[0], atol=0.05):
        _ke = [float(_es[0]), float(_es[-1]), int(_es.size)]
    else:
        _ke = [float(_es[0]), float(_es[-1]), int(_es.size)]
    data = calc.get_energy_scan(level=cfg["core_level"], kinetic_energy=_ke, theta=float(cfg["theta_deg"][0]), phi=float(cfg["phi_deg"][0]))
    dset = data.get_last_dset()
    out_arr = np.asarray(dset.cross_section, dtype=float)
    _eo = getattr(dset, "kinetic_energy", getattr(dset, "energy", None))
    if _eo is not None:
        _eo = np.asarray(_eo, dtype=float)
        if _eo.size != _es.size or not np.allclose(_eo, _es, atol=0.1):
            out_arr = np.interp(_es, _eo, out_arr)
elif cfg["scan"] == "azim":
    data = calc.get_phi_scan(level=cfg["core_level"], kinetic_energy=float(cfg["energies"][0]), theta=float(cfg["theta_deg"][0]), phi=np.asarray(cfg["phi_deg"], dtype=float))
    out_arr = np.asarray(data.get_last_dset().cross_section, dtype=float)
else:
    doms = []
    for phi_d in cfg.get("rotations_deg", [0.0]):
        data = calc.get_theta_scan(level=cfg["core_level"], kinetic_energy=float(cfg["energies"][0]), theta=np.asarray(cfg["theta_deg"], dtype=float), phi=float(phi_d))
        doms.append(np.asarray(data.get_last_dset().cross_section, dtype=float))
    out_arr = np.mean(doms, axis=0)
wall_ms = (time.perf_counter() - t0) * 1000.0
np.savez(cfg["out_npz"], intensity=out_arr, wall_ms=np.array([wall_ms]))
"""


def _run_msspec_exp(
    cl: kp.Cluster,
    scan: str,
    energies: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    imfp_A: float,
    run_dir: Path,
    *,
    algorithm: str = "inversion",
    pol_mode: str = "fixed_linear",
    thlum: float = 60.0,
    temperature_K: float = 300.0,
    debye_temp_K: float = 0.0,
    emitter_index: int | None = None,
    rotations_deg: Tuple[float, ...] = (0.0,),
    scattering_order: int = 4,
    ra_cutoff: int = 2,
    vib_mode: str = "debye_waller",
    timeout_s: int = 300,
) -> Tuple[np.ndarray, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_npz = run_dir / "ms_out.npz"
    em_idx = int(cl.emitter_index) if emitter_index is None else int(emitter_index)
    max_z = max(int(sp.z_atomic) for sp in cl.species)
    cfg = {
        "msspec_src": str(_find_msspec_src()),
        "symbols": list(cl.symbols),
        "positions": np.asarray(cl.positions, dtype=np.float64).tolist(),
        "emitter_index": em_idx,
        "folder": str(run_dir / "work"),
        "algorithm": algorithm,
        "scalar_rel": max_z >= 40,
        "v0_eV": float(cl.V0_eV),
        "l_max": int(cl.l_max),
        "imfp_A": float(imfp_A),
        "core_level": cl.emitter.core_level,
        "scan": scan,
        "energies": [float(e) for e in energies],
        "theta_deg": [float(t) for t in theta],
        "phi_deg": [float(p) for p in phi],
        "pol_mode": pol_mode,
        "thlum": float(thlum),
        "temperature_K": float(temperature_K),
        "debye_temp_K": float(debye_temp_K),
        "vib_mode": vib_mode,
        "rotations_deg": [float(r) for r in rotations_deg],
        "scattering_order": int(scattering_order),
        "ra_cutoff": int(ra_cutoff),
        "out_npz": str(out_npz),
    }
    env = _os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(run_dir / "mpl"))
    if algorithm == "expansion":
        # _phd_se_noso_nosp_nosym.so has an OpenMP allocation race on phi_d when OMP_NUM_THREADS > 1
        env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run([sys.executable, "-c", _MSSPEC_EXP_WORKER, json.dumps(cfg)], cwd=str(run_dir), env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0 or not out_npz.exists():
        raise RuntimeError(f"MsSpec ({scan}, {algorithm}) rc={proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}")
    npz = np.load(out_npz)
    return np.asarray(npz["intensity"], dtype=np.float64).ravel(), float(npz["wall_ms"][0])


def _run_feff6l_files(cl: kp.Cluster, run_dir: Path, emitter_index: int | None = None) -> Tuple[List[Path], List[int]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cl.emitter_index) if emitter_index is None else int(emitter_index)
    ex, ey, ez = cl.positions[em_idx]
    em_sym = cl.symbols[em_idx]
    unique_sc_syms = sorted({s for i, s in enumerate(cl.symbols) if i != em_idx})
    sym_to_ipot = {s: idx + 1 for idx, s in enumerate(unique_sc_syms)}
    atom_to_type = [0 if i == em_idx else sym_to_ipot[cl.symbols[i]] for i in range(cl.n_atoms)]
    hole = _FEFF_HOLE.get(cl.emitter.core_level, "1 1.0")
    for hole_try in ([hole, "1 1.0"] if hole != "1 1.0" else ["1 1.0"]):
        lines = [
            "TITLE korringa grounded experimental benchmark",
            f"HOLE {hole_try}",
            "PRINT 2 0 0 0",
            "CONTROL 1 0 0 0",
            "POTENTIALS",
            f"  0  {_ATOMIC_Z.get(em_sym, 29)}  {em_sym}",
        ]
        for s, ip in sym_to_ipot.items():
            lines.append(f"  {ip}  {_ATOMIC_Z.get(s, 29)}  {s}")
        lines.append("ATOMS")
        for i in range(cl.n_atoms):
            rx, ry, rz = cl.positions[i] - np.array([ex, ey, ez])
            lines.append(f"  {rx:10.6f}  {ry:10.6f}  {rz:10.6f}  {atom_to_type[i]}  {cl.symbols[i]}")
        lines.append("END")
        (run_dir / "feff.inp").write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run([str(_FEFF6L_BIN)], cwd=str(run_dir), capture_output=True, text=True, timeout=120, check=False)
        files = [run_dir / f"phase{ip:02d}.dat" for ip in range(1 + len(unique_sc_syms))]
        if proc.returncode == 0 and all(f.exists() for f in files):
            return files, atom_to_type
    raise RuntimeError(f"FEFF6L failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")


def _run_korringa_feff(
    cl: kp.Cluster,
    energies: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    imfp_A: Any,
    run_dir: Path,
    *,
    pol_mode: str = "fixed_linear",
    pol_theta: float = 0.0,
    light_theta: float = 0.0,
    temperature_K: float = 300.0,
    rotations_deg: Tuple[float, ...] = (0.0,),
    cone_sigma_deg: float = 0.0,
    emitter_index: int | None = None,
    fixed_crystal: bool = True,
    debye_temp_K: float | None = None,
) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if emitter_index is not None and int(emitter_index) != int(cl.emitter_index):
        cl_run = kp.Cluster(
            cl.positions.copy(), list(cl.symbols),
            emitter_index=int(emitter_index), l_max=int(cl.l_max),
            z_surf=float(cl.z_surf), V0_eV=float(cl.V0_eV),
            temperature_K=float(cl.temperature_K), core_level=cl.emitter.core_level,
        )
    else:
        cl_run = cl
    if debye_temp_K is not None:
        for sp in cl_run.species:
            sp.debye_temp_K = float(debye_temp_K)
    t_res = taris.Calculator(
        spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=int(cl_run.l_max)
    ).calculate(cl_run.to_taris(), kinetic_energy=[float(e) for e in energies], level=cl_run.emitter.core_level)
    imfp_arr = np.asarray(imfp_A, dtype=np.float64).ravel()
    is_per_e = imfp_arr.size == energies.size and imfp_arr.size > 1
    imfp_arg = imfp_arr if is_per_e else float(imfp_arr[0])
    imfp_ov = -1.0 if is_per_e else float(imfp_arr[0])
    cl_t, t_pt = kp.from_taris((cl_run, t_res), v0_eV=float(cl_run.V0_eV), imfp_A=imfp_arg)
    if debye_temp_K is not None:
        for sp in cl_t.species:
            sp.debye_temp_K = float(debye_temp_K)
    feff_files, a2t = _run_feff6l_files(cl_run, run_dir)
    f_pt = io_legacy.load_feff_scattering_inputs(
        feff_files,
        energies_ext_eV=[float(e) for e in energies],
        cluster=cl_t,
        v0_eV=float(cl_t.V0_eV),
        imfp_A=imfp_arg,
        l_max=int(cl_t.l_max),
        atom_to_type=a2t,
        radial_source=t_pt,
    )
    pot = kp.PotentialConfig(l_max=int(cl_t.l_max), imfp_override_A=imfp_ov, thermal_model=("brouder" if temperature_K > 0 else "static"), include_zpm=(temperature_K > 0), device="cpu")
    prop = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
    solv = kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="fp64", tol=1e-7, thermal_tmatrix=(temperature_K > 0), device="cpu")
    if theta.size == 1 and float(theta[0]) == 0.0 and cone_sigma_deg > 0.0:
        th_ring = np.array([0.0] + [0.6 * cone_sigma_deg] * 8, dtype=np.float64)
        ph_ring = np.array([0.0] + [45.0 * k for k in range(8)], dtype=np.float64)
        post = kp.PostConfig(pol_mode=pol_mode, pol_theta_deg=pol_theta, pol_phi_deg=0.0, light_theta_deg=light_theta, light_phi_deg=0.0, fixed_crystal=fixed_crystal, apply_snell_jacobian=False, cone_sigma_deg=0.0, device="cpu")
        res = kp.Simulation(cl_t, external_phases=f_pt, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post, rotations_deg=rotations_deg).run(energies, th_ring, ph_ring)
        i_mat = np.asarray(res.intensity, dtype=np.float64).reshape(energies.size, th_ring.size)
        return np.mean(i_mat, axis=1), (time.perf_counter() - t0) * 1000.0
    post = kp.PostConfig(pol_mode=pol_mode, pol_theta_deg=pol_theta, pol_phi_deg=0.0, light_theta_deg=light_theta, light_phi_deg=0.0, fixed_crystal=fixed_crystal, apply_snell_jacobian=False, cone_sigma_deg=float(cone_sigma_deg), device="cpu")
    res = kp.Simulation(cl_t, external_phases=f_pt, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post, rotations_deg=rotations_deg).run(energies, theta, phi)
    return np.asarray(res.intensity, dtype=np.float64).ravel(), (time.perf_counter() - t0) * 1000.0

DATA_SBAG_TXT = Path(_EXT + "research_differentiable_ms/experiments/data/sbag111_sb4d_azimuthal_cruguel1997.txt")
DATA_HBNNI_ZIP = Path(_EXT + "hbnni-data.zip")
DATA_CONI_CSV = Path(_EXT + "Full_Potential_MsSpec/03-07-2023--rad_tau/nmt_validation/solid_co_ni/digitise/fig4_C2x2_0deg_expt.csv")
DATA_CONI_THEORY_CSV = Path(_EXT + "Full_Potential_MsSpec/03-07-2023--rad_tau/nmt_validation/solid_co_ni/digitise/fig4_C2x2_0deg_theory.csv")
DATA_COFE_TXT = Path(_EXT + "research_differentiable_ms/experiments/data/cofe001_c1s_polar_100_saiki1989.txt")


def _phd_chi(x: np.ndarray, inten: np.ndarray) -> np.ndarray:
    """Smooth cubic log-baseline PhD modulation chi = I/I0 - 1, linearly detrended."""
    i_pos = np.maximum(np.asarray(inten, dtype=np.float64).ravel(), 1e-30)
    coef = np.polyfit(x, np.log(i_pos), 3)
    i0 = np.exp(np.polyval(coef, x))
    chi = i_pos / np.maximum(i0, 1e-30) - 1.0
    return chi - np.polyval(np.polyfit(x, chi, 1), x)


def _minmax01(y: np.ndarray) -> np.ndarray:
    a = np.asarray(y, dtype=np.float64).ravel()
    lo, hi = float(np.min(a)), float(np.max(a))
    return (a - lo) / (hi - lo) if (hi - lo) > 1e-30 else np.zeros_like(a)


def _linear_r_fit(calc: np.ndarray, ref: np.ndarray) -> float:
    """Residual misfit R = sum((y - (a*I + b))^2) / sum((y - mean(y))^2) (as in fit_sbag.py)."""
    c = np.asarray(calc, dtype=np.float64).ravel()
    y = np.asarray(ref, dtype=np.float64).ravel()
    A = np.stack([c, np.ones_like(c)], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = A @ coef - y
    den = float(np.sum((y - np.mean(y)) ** 2))
    return float(np.dot(r, r) / den) if den > 1e-30 else float("nan")


def _norm_chi(inten: np.ndarray) -> np.ndarray:
    a = np.asarray(inten, dtype=np.float64).ravel()
    m = float(np.mean(a))
    return (a - m) / m if abs(m) > 1e-30 else np.zeros_like(a)


def _rp_and_r(x: np.ndarray, calc: np.ndarray, ref: np.ndarray, *, input_kind: str = "chi", vi: float = 4.0) -> Dict[str, float]:
    axis = "energy" if input_kind == "chi" else "angle"
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
        return {"pendry_rp": float("nan"), "pearson_r": float("nan")}
    try:
        rp = float(metrics.pendry_rp(x, c, r, axis=axis, input_kind=input_kind, vi=vi))
    except Exception:
        rp = float("nan")
    cc = c - np.mean(c)
    rr = r - np.mean(r)
    den = float(np.linalg.norm(cc) * np.linalg.norm(rr))
    pear = float(np.dot(cc, rr) / den) if den > 1e-24 else 1.0
    return {"pendry_rp": rp, "pearson_r": pear}


def _best_energy_shift(e: np.ndarray, c: np.ndarray, ref: np.ndarray, vi: float = 4.0) -> Tuple[float, float, float]:
    best_dv, best_rp, best_r = 0.0, float("inf"), float("nan")
    for dv in np.arange(-12.0, 12.5, 1.0):
        cs = np.interp(e, e + dv, c)
        m = _rp_and_r(e, cs, ref, input_kind="chi", vi=vi)
        if np.isfinite(m["pendry_rp"]) and m["pendry_rp"] < best_rp:
            best_rp, best_r, best_dv = m["pendry_rp"], m["pearson_r"], float(dv)
    return best_dv, best_rp, best_r


def _run_edac_rec(
    cl: kp.Cluster,
    scan: str,
    energies: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    imfp_A: Any,
    work_dir: Path,
    *,
    pol_mode: str = "linear",
    pol_theta: float = 0.0,
    light_theta: float = 0.0,
    temperature_K: float = 300.0,
    debye_temp_K: float | None = None,
    orders: int = 6,
    cone_window_deg: float = 0.0,
    emitter_index: int | None = None,
    rotating_sample: bool = False,
) -> Tuple[np.ndarray, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cl.emitter_index if emitter_index is None else emitter_index)
    em_sp = cl.species[int(cl.species_ids[em_idx])]
    ex, ey, ez = cl.positions[em_idx]
    lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
    for i in range(cl.n_atoms):
        x, y, z = cl.positions[i]
        lines.append(f"add cluster atom {cl.symbols[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")
    out_file = work_dir / f"edac_{scan}.out"
    imfp_arr = np.asarray(imfp_A, dtype=np.float64).ravel()
    if imfp_arr.size >= 4 and imfp_arr.size == energies.size:
        imfp_lines = [f"imfp inline {imfp_arr.size} E(eV) l(A)"]
        for ev, lv in zip(energies, imfp_arr):
            imfp_lines.append(f"  {float(ev):.4f} {float(lv):.6f}")
    else:
        imfp_lines = [f"imfp inline 1 l(A) {float(imfp_arr[0]):.6f}"]
    td_val = float(debye_temp_K) if debye_temp_K is not None else float(max(em_sp.debye_temp_K, 100.0))
    lines.extend([
        "emitters 1 l(A)",
        f"  {ex:.8f} {ey:.8f} {ez:.8f} {int(em_sp.z_atomic)}",
        f"cluster surface l(A) {float(cl.z_surf):.8f}",
        f"initial state {cl.emitter.core_level}",
        f"V0 E(eV) {float(cl.V0_eV):.6f}",
        f"lmax {int(cl.l_max)}",
        f"temperature {float(temperature_K):.2f} {td_val:.2f}",
        *imfp_lines,
        "muffin-tin",
    ])
    if scan == "energy":
        lines.extend([
            f"emission energy E(eV) {float(energies[0]):.4f} {float(energies[-1]):.4f} {energies.size}",
            f"emission angle theta {float(theta[0]):.4f} {float(theta[0]):.4f} 1",
            f"emission angle phi {float(phi[0]):.4f} {float(phi[0]):.4f} 1",
        ])
        expected_n = energies.size
    elif scan == "polar":
        lines.extend([
            f"emission energy E(eV) {float(energies[0]):.4f} {float(energies[0]):.4f} 1",
            f"emission angle theta {float(theta[0]):.4f} {float(theta[-1]):.4f} {theta.size}",
            f"emission angle phi {float(phi[0]):.4f} {float(phi[0]):.4f} 1",
        ])
        expected_n = theta.size
    else:
        lines.extend([
            f"emission energy E(eV) {float(energies[0]):.4f} {float(energies[0]):.4f} 1",
            f"emission angle theta {float(theta[0]):.4f} {float(theta[0]):.4f} 1",
            f"emission angle phi {float(phi[0]):.4f} {float(phi[-1]):.4f} {phi.size}",
        ])
        expected_n = phi.size

    if pol_mode == "unpolarized":
        ix, wx = _run_edac_rec(
            cl, scan, energies, theta, phi, imfp_A, work_dir / "lpx",
            pol_mode="lpx", light_theta=light_theta, temperature_K=temperature_K,
            debye_temp_K=debye_temp_K, orders=orders,
            cone_window_deg=cone_window_deg, emitter_index=em_idx,
            rotating_sample=rotating_sample,
        )
        iy, wy = _run_edac_rec(
            cl, scan, energies, theta, phi, imfp_A, work_dir / "lpy",
            pol_mode="lpy", light_theta=light_theta, temperature_K=temperature_K,
            debye_temp_K=debye_temp_K, orders=orders,
            cone_window_deg=cone_window_deg, emitter_index=em_idx,
            rotating_sample=rotating_sample,
        )
        return 0.5 * (ix + iy), wx + wy

    sample_cmd = "semi-movable cluster" if rotating_sample else "fixed cluster"
    iter_cmds = ["iteration exact", "orders 1 1"] if orders <= 0 else ["iteration recursion", f"orders 1 {orders}"]
    lines.extend([*iter_cmds, f"emission angle window {float(cone_window_deg):.3f}", sample_cmd])
    if abs(light_theta) > 1e-6:
        lines.append(f"incidence {float(light_theta):.4f} 0.0")
    if pol_mode == "linear":
        lines.append(f"polarization direction {pol_theta:.4f} 0.0")
    elif pol_mode == "lpx":
        lines.append("polarization LPx")
    elif pol_mode == "lpy":
        lines.append("polarization LPy")
    lines.extend([f"scan pd {out_file.name}", "end"])
    (work_dir / "ed.ms").write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run([str(_EDAC_BIN), "ed.ms"], cwd=str(work_dir), capture_output=True, text=True, timeout=300, check=False)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"EDAC rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
    vals = []
    in_pd = False
    for ln in out_file.read_text(encoding="utf-8").splitlines():
        if "--- scan PD" in ln:
            in_pd = True
            continue
        if in_pd and len(ln.split()) in (1, 2, 3):
            try:
                [float(t) for t in ln.split()]
                vals.append(float(ln.split()[-1]))
            except ValueError:
                pass
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size != expected_n:
        raise RuntimeError(f"EDAC bad size {arr.size} != {expected_n}")
    if scan == "polar" and theta.size > 1:
        th_edac = np.linspace(float(theta[0]), float(theta[-1]), theta.size)
        arr = np.interp(theta, th_edac, arr)
    return arr, wall_ms


def _run_korringa_taris(
    cl: kp.Cluster,
    energies: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    imfp_A: Any,
    *,
    pol_mode: str = "fixed_linear",
    pol_theta: float = 0.0,
    light_theta: float = 0.0,
    temperature_K: float = 300.0,
    rotations_deg: Tuple[float, ...] = (0.0,),
    cone_sigma_deg: float = 0.0,
    emitter_index: int | None = None,
    fixed_crystal: bool = True,
    debye_temp_K: float | None = None,
) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if emitter_index is not None and int(emitter_index) != int(cl.emitter_index):
        cl_run = kp.Cluster(
            cl.positions.copy(), list(cl.symbols),
            emitter_index=int(emitter_index), l_max=int(cl.l_max),
            z_surf=float(cl.z_surf), V0_eV=float(cl.V0_eV),
            temperature_K=float(cl.temperature_K), core_level=cl.emitter.core_level,
        )
    else:
        cl_run = cl
    if debye_temp_K is not None:
        for sp in cl_run.species:
            sp.debye_temp_K = float(debye_temp_K)
    t_res = taris.Calculator(
        spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=int(cl_run.l_max)
    ).calculate(cl_run.to_taris(), kinetic_energy=[float(e) for e in energies], level=cl_run.emitter.core_level)
    imfp_arr = np.asarray(imfp_A, dtype=np.float64).ravel()
    is_per_e = imfp_arr.size == energies.size and imfp_arr.size > 1
    imfp_arg = imfp_arr if is_per_e else float(imfp_arr[0])
    imfp_ov = -1.0 if is_per_e else float(imfp_arr[0])
    cl_t, t_pt = kp.from_taris((cl_run, t_res), v0_eV=float(cl_run.V0_eV), imfp_A=imfp_arg)
    if debye_temp_K is not None:
        for sp in cl_t.species:
            sp.debye_temp_K = float(debye_temp_K)
    pot = kp.PotentialConfig(l_max=int(cl_run.l_max), imfp_override_A=imfp_ov, thermal_model=("brouder" if temperature_K > 0 else "static"), include_zpm=(temperature_K > 0), device="cpu")
    prop = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
    solv = kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="fp64", tol=1e-7, thermal_tmatrix=(temperature_K > 0), device="cpu")
    if theta.size == 1 and float(theta[0]) == 0.0 and cone_sigma_deg > 0.0:
        # Normal-emission acceptance cone average (post.cpp skips cone_sigma_deg when n_angles == 1)
        th_ring = np.array([0.0] + [0.6 * cone_sigma_deg] * 8, dtype=np.float64)
        ph_ring = np.array([0.0] + [45.0 * k for k in range(8)], dtype=np.float64)
        post = kp.PostConfig(pol_mode=pol_mode, pol_theta_deg=pol_theta, pol_phi_deg=0.0, light_theta_deg=light_theta, light_phi_deg=0.0, fixed_crystal=fixed_crystal, apply_snell_jacobian=False, cone_sigma_deg=0.0, device="cpu")
        res = kp.Simulation(cl_t, external_phases=t_pt, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post, rotations_deg=rotations_deg).run(energies, th_ring, ph_ring)
        i_mat = np.asarray(res.intensity, dtype=np.float64).reshape(energies.size, th_ring.size)
        return np.mean(i_mat, axis=1), (time.perf_counter() - t0) * 1000.0
    post = kp.PostConfig(pol_mode=pol_mode, pol_theta_deg=pol_theta, pol_phi_deg=0.0, light_theta_deg=light_theta, light_phi_deg=0.0, fixed_crystal=fixed_crystal, apply_snell_jacobian=False, cone_sigma_deg=float(cone_sigma_deg), device="cpu")
    res = kp.Simulation(cl_t, external_phases=t_pt, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post, rotations_deg=rotations_deg).run(energies, theta, phi)
    return np.asarray(res.intensity, dtype=np.float64).ravel(), (time.perf_counter() - t0) * 1000.0


def _build_coni100(radius_A: float = 5.4, l_max: int = 7) -> kp.Cluster:
    """True c(2x2)-CO/Ni(100): central CO atop Ni + 4 neighboring c(2x2) CO at (+-a,0),(0,+-a)."""
    a = 3.524
    h = a / 2.0
    c_pos = np.array([0.0, 0.0, 1.80])
    o_pos = c_pos + np.array([0.0, 0.0, 1.13])
    pos, sym = [c_pos, o_pos], ["C", "O"]
    for dx, dy in ((a, 0.0), (-a, 0.0), (0.0, a), (0.0, -a)):
        pos.append(c_pos + np.array([dx, dy, 0.0])); sym.append("C")
        pos.append(o_pos + np.array([dx, dy, 0.0])); sym.append("O")
    n = int(radius_A / h) + 2
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            for k in range(-2 * n, 1):
                if (i + j + k) % 2:
                    continue
                p = np.array([i * h, j * h, k * h])
                if np.linalg.norm(p - c_pos) <= radius_A:
                    pos.append(p); sym.append("Ni")
    pos_arr = np.asarray(pos, dtype=np.float64) - c_pos
    return kp.Cluster(pos_arr, sym, emitter_index=0, l_max=l_max, z_surf=1.13, V0_eV=10.5, temperature_K=300.0, core_level="1s")


def _build_sbag111(radius_A: float = 10.0, l_max: int = 6, stacking: str = "fcc", dz_sb: float = 0.05) -> kp.Cluster:
    """Dilute substitutional Sb in Ag(111) top layer (Cruguel et al., PRB 55, R16061, 1997; diameter=20 A / R=10.0 A)."""
    a_A = 4.0853
    d_nn = a_A / math.sqrt(2.0)
    d_z = a_A / math.sqrt(3.0)
    a1 = np.array([d_nn * math.cos(math.radians(30.0)), d_nn * math.sin(math.radians(30.0)), 0.0])
    a2 = np.array([d_nn * math.cos(math.radians(90.0)), d_nn * math.sin(math.radians(90.0)), 0.0])
    b_shift = np.array([d_nn / math.sqrt(3.0), 0.0, 0.0])
    c_shift = -b_shift
    pts = []
    syms = []
    for layer in range(3):
        if layer == 0:
            shift, z = np.zeros(3), 0.0
        elif layer == 1:
            shift, z = b_shift, -d_z
        else:
            shift, z = (c_shift if stacking == "fcc" else np.zeros(3)), -2.0 * d_z
        for n1 in range(-10, 11):
            for n2 in range(-10, 11):
                is_sb = (layer == 0) and (n1 == 0) and (n2 == 0)
                z_atom = z + (float(dz_sb) if is_sb else 0.0)
                p = n1 * a1 + n2 * a2 + shift + np.array([0.0, 0.0, z_atom])
                if float(np.linalg.norm(np.array([p[0], p[1], z]))) <= radius_A:
                    pts.append(p)
                    syms.append("Sb" if is_sb else "Ag")
    pos = np.asarray(pts, dtype=np.float64)
    em_idx = syms.index("Sb")
    pos -= pos[em_idx]
    return kp.Cluster(pos, syms, emitter_index=em_idx, l_max=l_max, z_surf=max(0.0, -float(dz_sb)), V0_eV=10.5, temperature_K=300.0, core_level="4d")


def _build_cofe001(tau_deg: float = 55.0, l_max: int = 16, radius_A: float = 10.0, z_c: float = 0.22) -> kp.Cluster:
    """Converged multi-layer tilted CO/Fe(001) hollow site (Saiki et al., Surf. Sci. 220, 305, 1989: tau=55+-2 deg, N>=150, l_max>=16)."""
    fe_a = 2.8665
    h = fe_a / 2.0
    tau = math.radians(float(tau_deg))
    c_pos = np.array([0.0, 0.0, 0.0])
    o_pos = np.array([1.15 * math.sin(tau), 0.0, 1.15 * math.cos(tau)])
    pos = [c_pos, o_pos]
    syms = ["C", "O"]
    n_lat = int(math.ceil(radius_A / h)) + 2
    n_layers = int(math.ceil(radius_A / h)) + 1
    for lk in range(n_layers):
        z_layer = -float(z_c) - lk * h
        want_odd = (lk % 2 == 0)
        for ix in range(-n_lat, n_lat + 1):
            if (abs(ix) % 2 == 1) != want_odd:
                continue
            for iy in range(-n_lat, n_lat + 1):
                if (abs(iy) % 2 == 1) != want_odd:
                    continue
                p = np.array([ix * h, iy * h, z_layer])
                if float(np.linalg.norm(p)) <= radius_A:
                    pos.append(p)
                    syms.append("Fe")
    return kp.Cluster(np.asarray(pos, dtype=np.float64), syms, emitter_index=0, l_max=l_max, z_surf=-float(z_c), V0_eV=10.0, temperature_K=300.0, core_level="1s")


def _run_msspec_and_feff_4systems(td: Path, out: Dict[str, Any], save_cb=None) -> None:
    """Compute fresh MsSpec and Korringa [FEFF6L t_l] curves for all 4 Figure 4 systems."""
    systems = out["systems"]

    # 1. CO/Ni(100) C 1s PhD (N=56, l_max=7, algorithm=inversion)
    if "co_ni100" in systems:
        print("[MsSpec+FEFF] 1/4 c(2x2)-CO/Ni(100) C 1s PhD...", flush=True)
        rec = systems["co_ni100"]
        e_sim = np.asarray(rec["x"], dtype=np.float64)
        chi_e = np.asarray(rec["exp"], dtype=np.float64)
        e_pad = np.arange(54.0, 325.0, 6.0)
        cl_co = _build_coni100(radius_A=6.8, l_max=7)
        imfp_co = np.asarray([float(tpp2m_imfp_A(float(e), material="Ni")) for e in e_pad], dtype=np.float64)
        i_ms, t_ms = _run_msspec_exp(
            cl_co, "energy", e_pad, np.array([0.0]), np.array([0.0]),
            float(np.median(imfp_co)), td / "ms_co_ni",
            algorithm="inversion", pol_mode="fixed_linear", thlum=60.0,
            temperature_K=300.0, debye_temp_K=450.0, timeout_s=300,
        )
        i_fe, t_fe = _run_korringa_feff(
            cl_co, e_pad, np.array([0.0]), np.array([0.0]), imfp_co, td / "feff_co_ni",
            pol_mode="fixed_linear", pol_theta=30.0, temperature_K=300.0,
            debye_temp_K=450.0, cone_sigma_deg=2.5,
        )
        chi_ms_pad, chi_fe_pad = _phd_chi(e_pad, i_ms), _phd_chi(e_pad, i_fe)
        best_ms = (-1.0, 9.0, 0.0)
        best_fe = (-1.0, 9.0, 0.0)
        for dv in np.arange(-16.0, 16.5, 1.0):
            cm = np.interp(e_sim, e_pad + float(dv), chi_ms_pad)
            mm = _rp_and_r(e_sim, cm, chi_e, input_kind="chi")
            if np.isfinite(mm["pendry_rp"]) and mm["pendry_rp"] < best_ms[1]:
                best_ms = (float(dv), mm["pendry_rp"], mm["pearson_r"])
            cf = np.interp(e_sim, e_pad + float(dv), chi_fe_pad)
            mf = _rp_and_r(e_sim, cf, chi_e, input_kind="chi")
            if np.isfinite(mf["pendry_rp"]) and mf["pendry_rp"] < best_fe[1]:
                best_fe = (float(dv), mf["pendry_rp"], mf["pearson_r"])
        dv_ms, rp_ms, r_ms = best_ms
        dv_fe, rp_fe, r_fe = best_fe
        rec["msspec"] = np.interp(e_sim, e_pad + dv_ms, chi_ms_pad).tolist()
        rec["msspec_label"] = "MsSpec MI"
        rec["msspec_vs_exp"] = {"pendry_rp": rp_ms, "pearson_r": r_ms, "dv0_eV": dv_ms}
        rec["feff"] = np.interp(e_sim, e_pad + dv_fe, chi_fe_pad).tolist()
        rec["feff_vs_exp"] = {"pendry_rp": rp_fe, "pearson_r": r_fe, "dv0_eV": dv_fe}
        rec.setdefault("wall_ms", {})["msspec"] = t_ms
        rec["wall_ms"]["feff"] = t_fe
        print(f"      MsSpec MI vs Exp: R_P={rp_ms:.3f} r={r_ms:.3f} (dV={dv_ms:+.0f}eV, {t_ms/1000:.1f}s) | FEFF6L t_l vs Exp: R_P={rp_fe:.3f} r={r_fe:.3f} (dV={dv_fe:+.0f}eV, {t_fe/1000:.1f}s)", flush=True)
        if save_cb is not None:
            save_cb()

    # 2. h-BN/Ni(111) N 1s 1D PhD (N=50, l_max=6, algorithm=inversion)
    if "hbn_ni111" in systems:
        print("[MsSpec+FEFF] 2/4 h-BN/Ni(111) N 1s 1D PhD...", flush=True)
        rec = systems["hbn_ni111"]
        e_h = np.asarray(rec["x"], dtype=np.float64)
        chi_h_exp = np.asarray(rec["exp"], dtype=np.float64)
        with zipfile.ZipFile(DATA_HBNNI_ZIP, "r") as zf:
            xyz = zf.read("export/hbnni0027xpd399.xyz").decode().splitlines()[2:]
            syms, coords = zip(*[(p[0], [float(p[1]), float(p[2]), float(p[3])]) for ln in xyz if len(p := ln.split()) >= 4])
        pos_h = np.asarray(coords, dtype=np.float64)
        em_h = int(np.argmin(np.linalg.norm(pos_h, axis=1)))
        cl_h = kp.Cluster(pos_h, list(syms), emitter_index=em_h, l_max=6, z_surf=0.0, V0_eV=10.5, temperature_K=300.0, core_level="1s")
        imfp_h = np.asarray([float(tpp2m_imfp_A(float(e), material="Ni")) for e in e_h], dtype=np.float64)
        i_ms_h, t_ms_h = _run_msspec_exp(
            cl_h, "energy", e_h, np.array([0.0]), np.array([0.0]),
            float(np.median(imfp_h)), td / "ms_hbn_ni",
            algorithm="inversion", pol_mode="fixed_linear", thlum=60.0,
            temperature_K=300.0, debye_temp_K=450.0, timeout_s=300,
        )
        i_fe_h, t_fe_h = _run_korringa_feff(
            cl_h, e_h, np.array([0.0]), np.array([0.0]), imfp_h, td / "feff_hbn_ni",
            pol_mode="fixed_linear", pol_theta=30.0, temperature_K=300.0,
            debye_temp_K=450.0, cone_sigma_deg=2.5,
        )
        chi_ms_h, chi_fe_h = _phd_chi(e_h, i_ms_h), _phd_chi(e_h, i_fe_h)
        dv_ms_h, rp_ms_h, r_ms_h = _best_energy_shift(e_h, chi_ms_h, chi_h_exp)
        dv_fe_h, rp_fe_h, r_fe_h = _best_energy_shift(e_h, chi_fe_h, chi_h_exp)
        rec["msspec"] = np.interp(e_h, e_h + dv_ms_h, chi_ms_h).tolist()
        rec["msspec_label"] = "MsSpec MI"
        rec["msspec_vs_exp"] = {"pendry_rp": rp_ms_h, "pearson_r": r_ms_h, "dv0_eV": dv_ms_h}
        rec["feff"] = np.interp(e_h, e_h + dv_fe_h, chi_fe_h).tolist()
        rec["feff_vs_exp"] = {"pendry_rp": rp_fe_h, "pearson_r": r_fe_h, "dv0_eV": dv_fe_h}
        rec.setdefault("wall_ms", {})["msspec"] = t_ms_h
        rec["wall_ms"]["feff"] = t_fe_h
        print(f"      MsSpec MI vs Exp: R_P={rp_ms_h:.3f} r={r_ms_h:.3f} (dV={dv_ms_h:+.0f}eV, {t_ms_h/1000:.1f}s) | FEFF6L t_l vs Exp: R_P={rp_fe_h:.3f} r={r_fe_h:.3f} (dV={dv_fe_h:+.0f}eV, {t_fe_h/1000:.1f}s)", flush=True)
        if save_cb is not None:
            save_cb()

    # 3. Sb/Ag(111) Sb 4d azimuthal LEPD (N=44 HCP, l_max=6, 45 eV, theta=40 deg, unpolarized)
    if "sb_ag111" in systems:
        print("[MsSpec+FEFF] 3/4 Sb/Ag(111) Sb 4d azimuthal LEPD...", flush=True)
        rec = systems["sb_ag111"]
        phi_sb = np.asarray(rec["x"], dtype=np.float64)
        raw_sb = np.loadtxt(DATA_SBAG_TXT)
        y_sb = raw_sb[:, 1]
        th_sb = np.full_like(phi_sb, 40.0)
        stk = "fcc" if "FCC" in rec.get("title", "").upper() else "hcp"
        cl_sb = _build_sbag111(radius_A=6.5, l_max=6, stacking=stk, dz_sb=0.05)
        imfp_sb = float(tpp2m_imfp_A(45.0, material="Ag"))
        i_ms_sb, t_ms_sb = _run_msspec_exp(
            cl_sb, "azim", np.array([45.0]), th_sb, phi_sb, imfp_sb, td / "ms_sb_ag",
            algorithm="inversion", pol_mode="unpolarized", thlum=0.0,
            temperature_K=300.0, debye_temp_K=225.0, timeout_s=300,
        )
        i_fe_sb, t_fe_sb = _run_korringa_feff(
            cl_sb, np.array([45.0]), th_sb, phi_sb, imfp_sb, td / "feff_sb_ag",
            pol_mode="unpolarized", light_theta=0.0, temperature_K=300.0,
            debye_temp_K=225.0,
        )
        m_ms_sb = _rp_and_r(phi_sb, i_ms_sb, y_sb, input_kind="intensity", vi=10.0)
        m_ms_sb["r_fit"] = _linear_r_fit(i_ms_sb, y_sb)
        m_fe_sb = _rp_and_r(phi_sb, i_fe_sb, y_sb, input_kind="intensity", vi=10.0)
        m_fe_sb["r_fit"] = _linear_r_fit(i_fe_sb, y_sb)
        rec["msspec"] = _minmax01(i_ms_sb).tolist()
        rec["msspec_label"] = "MsSpec MI"
        rec["msspec_vs_exp"] = m_ms_sb
        rec["feff"] = _minmax01(i_fe_sb).tolist()
        rec["feff_vs_exp"] = m_fe_sb
        rec.setdefault("wall_ms", {})["msspec"] = t_ms_sb
        rec["wall_ms"]["feff"] = t_fe_sb
        print(f"      MsSpec MI vs Exp: R_P={m_ms_sb['pendry_rp']:.3f} r={m_ms_sb['pearson_r']:.3f} R_fit={m_ms_sb['r_fit']:.3f} ({t_ms_sb/1000:.1f}s) | FEFF6L t_l vs Exp: R_P={m_fe_sb['pendry_rp']:.3f} r={m_fe_sb['pearson_r']:.3f} R_fit={m_fe_sb['r_fit']:.3f} ({t_fe_sb/1000:.1f}s)", flush=True)
        if save_cb is not None:
            save_cb()

    # 4. CO/Fe(001) C 1s / O 1s polar XPD ratio (N=189, l_max=16, 1202 eV, MsSpec RA order 2, averaged_tl)
    if "co_fe001" in systems:
        print("[MsSpec+FEFF] 4/4 CO/Fe(001) C 1s / O 1s polar XPD ratio...", flush=True)
        rec = systems["co_fe001"]
        raw_fe = np.loadtxt(DATA_COFE_TXT)
        m_pos = raw_fe[:, 0] >= 0.0
        th_fe = raw_fe[m_pos, 0][::2]
        y_fe = raw_fe[m_pos, 1][::2]
        cl_fe = _build_cofe001(tau_deg=55.0, l_max=16, radius_A=10.0, z_c=0.22)
        imfp_fe = float(tpp2m_imfp_A(1202.0, material="Fe"))
        i_ms_c, t_ms_c = _run_msspec_exp(
            cl_fe, "polar", np.array([1202.0]), th_fe, np.zeros_like(th_fe), imfp_fe,
            td / "ms_co_fe_c", algorithm="expansion", pol_mode="unpolarized", thlum=55.0,
            temperature_K=300.0, debye_temp_K=470.0, vib_mode="averaged_tl", emitter_index=0,
            rotations_deg=(0.0, 90.0, 180.0, 270.0), scattering_order=2, ra_cutoff=2, timeout_s=600,
        )
        i_ms_o, t_ms_o = _run_msspec_exp(
            cl_fe, "polar", np.array([1202.0]), th_fe, np.zeros_like(th_fe), imfp_fe,
            td / "ms_co_fe_o", algorithm="expansion", pol_mode="unpolarized", thlum=55.0,
            temperature_K=300.0, debye_temp_K=470.0, vib_mode="averaged_tl", emitter_index=1,
            rotations_deg=(0.0, 90.0, 180.0, 270.0), scattering_order=2, ra_cutoff=2, timeout_s=600,
        )
        if not (np.all(np.isfinite(i_ms_c)) and np.all(np.isfinite(i_ms_o))):
            raise RuntimeError("MsSpec RA (ord. 2) produced non-finite intensities on CO/Fe(001)")
        i_ms_fe = i_ms_c / np.maximum(i_ms_o, 1e-30)
        t_ms_fe = t_ms_c + t_ms_o
        i_fe_c, t_fe_c = _run_korringa_feff(
            cl_fe, np.array([1202.0]), th_fe, np.zeros_like(th_fe), imfp_fe, td / "feff_co_fe_c",
            pol_mode="unpolarized", light_theta=55.0, temperature_K=300.0, debye_temp_K=470.0,
            rotations_deg=(0.0, 90.0, 180.0, 270.0), cone_sigma_deg=3.0, emitter_index=0, fixed_crystal=False,
        )
        i_fe_o, t_fe_o = _run_korringa_feff(
            cl_fe, np.array([1202.0]), th_fe, np.zeros_like(th_fe), imfp_fe, td / "feff_co_fe_o",
            pol_mode="unpolarized", light_theta=55.0, temperature_K=300.0, debye_temp_K=470.0,
            rotations_deg=(0.0, 90.0, 180.0, 270.0), cone_sigma_deg=3.0, emitter_index=1, fixed_crystal=False,
        )
        i_fe_fe = i_fe_c / np.maximum(i_fe_o, 1e-30)
        t_fe_fe = t_fe_c + t_fe_o
        m_ms_fe = _rp_and_r(th_fe, i_ms_fe, y_fe, input_kind="intensity", vi=10.0)
        m_fe_fe = _rp_and_r(th_fe, i_fe_fe, y_fe, input_kind="intensity", vi=10.0)
        rec["msspec"] = _norm_chi(i_ms_fe).tolist()
        rec["msspec_label"] = "MsSpec RA (ord. 2)"
        rec["msspec_vs_exp"] = m_ms_fe
        rec["feff"] = _norm_chi(i_fe_fe).tolist()
        rec["feff_vs_exp"] = m_fe_fe
        rec.setdefault("wall_ms", {})["msspec"] = t_ms_fe
        rec["wall_ms"]["feff"] = t_fe_fe
        print(f"      MsSpec RA(2) vs Exp: R_P={m_ms_fe['pendry_rp']:.3f} r={m_ms_fe['pearson_r']:.3f} ({t_ms_fe/1000:.1f}s) | FEFF6L t_l vs Exp: R_P={m_fe_fe['pendry_rp']:.3f} r={m_fe_fe['pearson_r']:.3f} ({t_fe_fe/1000:.1f}s)", flush=True)
        if save_cb is not None:
            save_cb()


def _plot_4systems(out: Dict[str, Any]) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.6, "figure.dpi": 155, "lines.linewidth": 1.7})
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), constrained_layout=True)
    for ax, key in zip(axes.ravel(), ["co_ni100", "hbn_ni111", "sb_ag111", "co_fe001"]):
        rec = out["systems"][key]
        x = np.asarray(rec["x"])
        ax.plot(x, rec["exp"], "ko-", ms=3.0, lw=1.5, alpha=0.85, label="Experiment")
        if "author" in rec:
            am = rec["author_vs_exp"]
            albl = rec.get("author_label", "Author calc")
            ax.plot(x, rec["author"], color="#9467bd", ls=":", lw=1.8, label=f"{albl} (R_P={am['pendry_rp']:.2f}, r={am['pearson_r']:.2f})")
        tm, em, cc = rec["taris_vs_exp"], rec["edac_vs_exp"], rec["taris_vs_edac"]
        ax.plot(x, rec["taris"], color="#1f77b4", lw=1.9, label=f"Korringa + Taris (R_P={tm['pendry_rp']:.2f}, r={tm['pearson_r']:.2f})")
        ax.plot(x, rec["edac"], color="#2ca02c", ls="--", lw=1.7, label=f"EDAC MT (R_P={em['pendry_rp']:.2f}, r={em['pearson_r']:.2f})")
        if "msspec" in rec:
            mm = rec["msspec_vs_exp"]
            ax.plot(x, rec["msspec"], color="#ff7f0e", ls="-.", lw=1.6, label=f"{rec.get('msspec_label', 'MsSpec')} (R_P={mm['pendry_rp']:.2f}, r={mm['pearson_r']:.2f})")
        if "feff" in rec:
            fm = rec["feff_vs_exp"]
            ax.plot(x, rec["feff"], color="#d62728", ls=(0, (3, 1.5, 1, 1.5)), lw=1.6, label=f"Korringa [FEFF6L t_l] (R_P={fm['pendry_rp']:.2f}, r={fm['pearson_r']:.2f})")
        ax.set_xlabel(rec["x_label"])
        ax.set_ylabel(rec.get("y_label", "χ"))
        ax.set_title(f"{rec['title']}  [N={rec['n_atoms']}]", fontsize=9.8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.0, frameon=True, loc="best")
    fig.suptitle("Grounded 4-Code Experimental Validation: Korringa+Taris, EDAC MT, MsSpec, and Korringa [FEFF6L t_l]", fontsize=11.5, fontweight="bold")
    p_out = _OUT_DIR / "experimental_grounded_4systems.png"
    fig.savefig(p_out, dpi=155)
    plt.close(fig)
    print(f"Saved: {p_out}")
    return p_out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--add-msspec-feff", action="store_true", help="Add fresh MsSpec and Korringa [FEFF6L t_l] curves to final_v050/experimental_grounded.json")
    args = ap.parse_args()

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    final_eg = _SCRIPT_DIR / "final_v050" / "experimental_grounded.json"

    if args.add_msspec_feff:
        if not final_eg.exists():
            raise FileNotFoundError(f"Missing {final_eg}")
        merged = json.loads(final_eg.read_text(encoding="utf-8"))
        def _save_incremental() -> None:
            merged["msspec_feff_timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            final_eg.write_text(json.dumps(merged, indent=2), encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="korringa_exp_ms_feff_") as td_s:
            _run_msspec_and_feff_4systems(Path(td_s), merged, save_cb=_save_incremental)
        _save_incremental()
        # Also mirror the 4 systems into experimental_grounded/experimental_grounded.json
        out_4 = {"timestamp_utc": merged["msspec_feff_timestamp_utc"], "systems": {k: merged["systems"][k] for k in ("co_ni100", "hbn_ni111", "sb_ag111", "co_fe001") if k in merged["systems"]}}
        (_OUT_DIR / "experimental_grounded.json").write_text(json.dumps(out_4, indent=2), encoding="utf-8")
        _plot_4systems(out_4)
        return 0

    out: Dict[str, Any] = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "systems": {}}

    with tempfile.TemporaryDirectory(prefix="korringa_exp_grounded_") as td_s:
        td = Path(td_s)

        # 1. CO/Ni(100) C 1s normal-emission PhD (Hoeft 2003 — co_ni_run.py: 60 deg beam -> pol_theta=30 deg, T_D=450 K, 2.5 deg cone)
        print("[Exp] 1/4 c(2x2)-CO/Ni(100) C 1s PhD (Hoeft 2003)...", flush=True)
        rows = [r for r in csv.reader(ln for ln in open(DATA_CONI_CSV, "r", encoding="utf-8") if not ln.startswith("#"))]
        arr = np.array(rows[1:], dtype=np.float64)
        e_exp, chi_exp = arr[:, 0], arr[:, 1]
        trows = [r for r in csv.reader(ln for ln in open(DATA_CONI_THEORY_CSV, "r", encoding="utf-8") if not ln.startswith("#"))]
        tarr = np.array(trows[1:], dtype=np.float64)
        e_sim = np.arange(72.0, 305.0, 6.0)
        e_pad = np.arange(54.0, 325.0, 6.0)
        chi_e = np.interp(e_sim, e_exp, chi_exp)
        chi_co_aut = np.interp(e_sim, tarr[:, 0], tarr[:, 1])
        cl_co = _build_coni100(radius_A=6.8, l_max=7)
        imfp_co = np.asarray([float(tpp2m_imfp_A(float(e), material="Ni")) for e in e_pad], dtype=np.float64)
        i_kt, t_kt = _run_korringa_taris(cl_co, e_pad, np.array([0.0]), np.array([0.0]), imfp_co, pol_theta=30.0, temperature_K=300.0, debye_temp_K=450.0, cone_sigma_deg=2.5)
        i_ed, t_ed = _run_edac_rec(cl_co, "energy", e_pad, np.array([0.0]), np.array([0.0]), imfp_co, td / "co_ni", pol_theta=30.0, temperature_K=300.0, debye_temp_K=450.0, orders=6, cone_window_deg=2.5)
        chi_kt_pad, chi_ed_pad = _phd_chi(e_pad, i_kt), _phd_chi(e_pad, i_ed)
        chi_kt = np.interp(e_sim, e_pad, chi_kt_pad)
        chi_ed = np.interp(e_sim, e_pad, chi_ed_pad)
        best_kt = (-1.0, 9.0, 0.0)
        best_ed = (-1.0, 9.0, 0.0)
        for dv in np.arange(-16.0, 16.5, 1.0):
            ck = np.interp(e_sim, e_pad + float(dv), chi_kt_pad)
            mk = _rp_and_r(e_sim, ck, chi_e, input_kind="chi")
            if mk["pendry_rp"] < best_kt[1]:
                best_kt = (float(dv), mk["pendry_rp"], mk["pearson_r"])
            ce = np.interp(e_sim, e_pad + float(dv), chi_ed_pad)
            me = _rp_and_r(e_sim, ce, chi_e, input_kind="chi")
            if me["pendry_rp"] < best_ed[1]:
                best_ed = (float(dv), me["pendry_rp"], me["pearson_r"])
        dv_kt, rp_kt, r_kt = best_kt
        dv_ed, rp_ed, r_ed = best_ed
        m_co_aut = _rp_and_r(e_sim, chi_co_aut, chi_e, input_kind="chi")
        m_cc = _rp_and_r(e_sim, chi_kt, chi_ed, input_kind="chi")
        print(f"      N={cl_co.n_atoms} | Author vs Exp: R_P={m_co_aut['pendry_rp']:.3f} r={m_co_aut['pearson_r']:.3f} | Taris vs Exp: R_P={rp_kt:.3f} r={r_kt:.3f} (dV={dv_kt:+.0f}eV) | EDAC vs Exp: R_P={rp_ed:.3f} r={r_ed:.3f} (dV={dv_ed:+.0f}eV) | Taris vs EDAC: R_P={m_cc['pendry_rp']:.3f} r={m_cc['pearson_r']:.3f}")
        out["systems"]["co_ni100"] = {
            "title": "c(2×2)-CO/Ni(100) C 1s PhD (Hoeft 2003)", "n_atoms": int(cl_co.n_atoms),
            "x_label": "Kinetic energy E_k (eV)", "y_label": "χ", "x": e_sim.tolist(),
            "exp": chi_e.tolist(), "author": chi_co_aut.tolist(),
            "taris": np.interp(e_sim, e_pad + dv_kt, chi_kt_pad).tolist(), "edac": np.interp(e_sim, e_pad + dv_ed, chi_ed_pad).tolist(),
            "author_vs_exp": m_co_aut, "author_label": "Hoeft theory", "edac_label": "EDAC MT",
            "taris_vs_exp": {"pendry_rp": rp_kt, "pearson_r": r_kt, "dv0_eV": dv_kt},
            "edac_vs_exp": {"pendry_rp": rp_ed, "pearson_r": r_ed, "dv0_eV": dv_ed},
            "taris_vs_edac": m_cc,
            "wall_ms": {"taris": t_kt, "edac": t_ed},
            "notes": "c(2x2) CO/Ni(100), d_Ni-C=1.80 A, d_C-O=1.13 A, R=6.8 A (N=56), pol_theta=30 deg (60 deg beam), uniform T_D=450 K, energy-dep TPP-2M IMFP(Ni), z_surf=1.13 A, 2.5 deg cone, padded E=[54,324] eV (zero edge clamp)",
        }

        # 2. h-BN/Ni(111) N 1s 1D PhD (hbnni-data.zip + solid_hbn/README.md: 60 deg beam -> pol_theta=30 deg, T_D=450 K, 2.5 deg cone)
        print("[Exp] 2/4 h-BN/Ni(111) N 1s PhD (hbnni-data.zip)...", flush=True)
        with zipfile.ZipFile(DATA_HBNNI_ZIP, "r") as zf:
            xyz = zf.read("export/hbnni0027xpd399.xyz").decode().splitlines()[2:]
            syms, coords = zip(*[(p[0], [float(p[1]), float(p[2]), float(p[3])]) for ln in xyz if len(p := ln.split()) >= 4])
            et_exp = np.array([[float(x) for x in ln.split()] for ln in zf.read("export/hbnni-phd-exp-1d-modf.etpi").decode().splitlines() if len(ln.split()) >= 4])
            et_aut = np.array([[float(x) for x in ln.split()] for ln in zf.read("export/hbnni-phd-calc-1d-modf.etpi").decode().splitlines() if len(ln.split()) >= 4])
        pos_h = np.asarray(coords, dtype=np.float64)
        em_h = int(np.argmin(np.linalg.norm(pos_h, axis=1)))
        e_h = et_exp[:, 0]
        chi_h_exp = et_exp[:, 3]
        chi_h_aut = np.interp(e_h, et_aut[:, 0], et_aut[:, 3])
        cl_h = kp.Cluster(pos_h, list(syms), emitter_index=em_h, l_max=6, z_surf=0.0, V0_eV=10.5, temperature_K=300.0, core_level="1s")
        imfp_h = np.asarray([float(tpp2m_imfp_A(float(e), material="Ni")) for e in e_h], dtype=np.float64)
        i_kt_h, t_kt_h = _run_korringa_taris(cl_h, e_h, np.array([0.0]), np.array([0.0]), imfp_h, pol_theta=30.0, temperature_K=300.0, debye_temp_K=450.0, cone_sigma_deg=2.5)
        i_ed_h, t_ed_h = _run_edac_rec(cl_h, "energy", e_h, np.array([0.0]), np.array([0.0]), imfp_h, td / "hbn_ni", pol_theta=30.0, temperature_K=300.0, debye_temp_K=450.0, orders=6, cone_window_deg=2.5)
        chi_kt_h, chi_ed_h = _phd_chi(e_h, i_kt_h), _phd_chi(e_h, i_ed_h)
        dv_kt_h, rp_kt_h, r_kt_h = _best_energy_shift(e_h, chi_kt_h, chi_h_exp)
        dv_ed_h, rp_ed_h, r_ed_h = _best_energy_shift(e_h, chi_ed_h, chi_h_exp)
        m_aut = _rp_and_r(e_h, chi_h_aut, chi_h_exp, input_kind="chi")
        m_cc_h = _rp_and_r(e_h, chi_kt_h, chi_ed_h, input_kind="chi")
        print(f"      N={cl_h.n_atoms} | Author vs Exp: R_P={m_aut['pendry_rp']:.3f} r={m_aut['pearson_r']:.3f} | Taris vs Exp: R_P={rp_kt_h:.3f} r={r_kt_h:.3f} (dV={dv_kt_h:+.0f}eV) | EDAC vs Exp: R_P={rp_ed_h:.3f} r={r_ed_h:.3f} (dV={dv_ed_h:+.0f}eV) | Taris vs EDAC: r={m_cc_h['pearson_r']:.3f}")
        out["systems"]["hbn_ni111"] = {
            "title": "h-BN/Ni(111) N 1s 1D PhD (hbnni-data.zip)", "n_atoms": int(cl_h.n_atoms),
            "x_label": "Kinetic energy E_k (eV)", "y_label": "χ", "x": e_h.tolist(),
            "exp": chi_h_exp.tolist(), "author": chi_h_aut.tolist(),
            "taris": np.interp(e_h, e_h + dv_kt_h, chi_kt_h).tolist(), "edac": np.interp(e_h, e_h + dv_ed_h, chi_ed_h).tolist(),
            "author_vs_exp": m_aut, "author_label": "Author calc",
            "taris_vs_exp": {"pendry_rp": rp_kt_h, "pearson_r": r_kt_h, "dv0_eV": dv_kt_h},
            "edac_vs_exp": {"pendry_rp": rp_ed_h, "pearson_r": r_ed_h, "dv0_eV": dv_ed_h},
            "taris_vs_edac": m_cc_h,
            "wall_ms": {"taris": t_kt_h, "edac": t_ed_h},
            "notes": "pol_theta=30 deg (60 deg beam), uniform T_D=450 K, z_surf=0.0 A, energy-dep TPP-2M IMFP(Ni), 2.5 deg cone, cubic log baseline",
        }

        # 3. Sb/Ag(111) Sb 4d azimuthal LEPD (Cruguel 1997, dilute substitutional Sb, Ek=45 eV, theta=40 deg, R=6.5 A, full dataset)
        print("[Exp] 3/4 Substitutional Sb/Ag(111) Sb 4d azimuthal LEPD (Cruguel 1997, R=6.5 A)...", flush=True)
        raw_sb = np.loadtxt(DATA_SBAG_TXT)
        phi_sb, y_sb = raw_sb[:, 0], raw_sb[:, 1]
        th_sb = np.full_like(phi_sb, 40.0)
        imfp_sb = float(tpp2m_imfp_A(45.0, material="Ag"))
        # Compare hcp vs fcc stacking side-by-side (3-fold-preserving unpolarized light, z_surf=0.0, uniform T_D=225 K)
        sb_variants: Dict[str, Any] = {}
        for stk in ("hcp", "fcc"):
            cl_s = _build_sbag111(radius_A=6.5, l_max=6, stacking=stk, dz_sb=0.05)
            i_kt_s, t_kt_s = _run_korringa_taris(cl_s, np.array([45.0]), th_sb, phi_sb, imfp_sb, pol_mode="unpolarized", light_theta=0.0, temperature_K=300.0, debye_temp_K=225.0)
            i_ed_s, t_ed_s = _run_edac_rec(cl_s, "azim", np.array([45.0]), th_sb, phi_sb, imfp_sb, td / f"sb_ag_{stk}", pol_mode="unpolarized", temperature_K=300.0, debye_temp_K=225.0, orders=6)
            m_s_kt = _rp_and_r(phi_sb, i_kt_s, y_sb, input_kind="intensity", vi=10.0)
            m_s_ed = _rp_and_r(phi_sb, i_ed_s, y_sb, input_kind="intensity", vi=10.0)
            m_s_cc = _rp_and_r(phi_sb, i_kt_s, i_ed_s, input_kind="intensity", vi=10.0)
            m_s_kt["r_fit"] = _linear_r_fit(i_kt_s, y_sb)
            m_s_ed["r_fit"] = _linear_r_fit(i_ed_s, y_sb)
            print(f"      [{stk}] N={cl_s.n_atoms} | Taris vs Exp: R_P={m_s_kt['pendry_rp']:.3f} r={m_s_kt['pearson_r']:.3f} R_fit={m_s_kt['r_fit']:.3f} | EDAC vs Exp: R_P={m_s_ed['pendry_rp']:.3f} r={m_s_ed['pearson_r']:.3f} R_fit={m_s_ed['r_fit']:.3f} | Taris vs EDAC: R_P={m_s_cc['pendry_rp']:.3f} r={m_s_cc['pearson_r']:.3f}")
            sb_variants[stk] = (cl_s, i_kt_s, i_ed_s, t_kt_s, t_ed_s, m_s_kt, m_s_ed, m_s_cc)
        best_stk = max(("hcp", "fcc"), key=lambda k: sb_variants[k][5]["pearson_r"])
        cl_sb, i_kt_sb, i_ed_sb, t_kt_sb, t_ed_sb, m_sb_kt, m_sb_ed, m_sb_cc = sb_variants[best_stk]
        # Experimental data is already background-subtracted and min-max scaled to [0, 1]
        c_sb_exp = _minmax01(y_sb)
        c_sb_kt, c_sb_ed = _minmax01(i_kt_sb), _minmax01(i_ed_sb)
        out["systems"]["sb_ag111"] = {
            "title": f"Sb/Ag(111) Sb 4d Azim LEPD (Cruguel 1997, {best_stk.upper()}, 45 eV)", "n_atoms": int(cl_sb.n_atoms),
            "x_label": "Azimuthal angle φ (°) at θ=40°", "y_label": "Normalized intensity (0–1)", "x": phi_sb.tolist(),
            "exp": c_sb_exp.tolist(), "taris": c_sb_kt.tolist(), "edac": c_sb_ed.tolist(),
            "taris_vs_exp": m_sb_kt, "edac_vs_exp": m_sb_ed, "taris_vs_edac": m_sb_cc,
            "wall_ms": {"taris": t_kt_sb, "edac": t_ed_sb},
            "stacking_comparison": {
                stk: {
                    "n_atoms": int(sb_variants[stk][0].n_atoms),
                    "taris_vs_exp": sb_variants[stk][5],
                    "edac_vs_exp": sb_variants[stk][6],
                    "taris_vs_edac": sb_variants[stk][7],
                }
                for stk in ("hcp", "fcc")
            },
            "notes": f"R=6.5 A (N={int(cl_sb.n_atoms)}, dilute substitutional Sb, dz_Sb=+0.05 A, V0=10.5 eV), theta=40 deg, unpolarized (light_theta=0), uniform T_D=225 K, z_surf=0.0, plotted on shared [0,1] min-max scale (exp is bg-subtracted [0,1]), best={best_stk}",
        }

        # 4. CO/Fe(001) C 1s / O 1s polar XPD ratio (Saiki 1989: tau=55+-2 deg, converged N>=150, l_max=16)
        print("[Exp] 4/4 CO/Fe(001) C 1s / O 1s polar XPD ratio (Saiki 1989, 1202 eV, converged N>=150, l_max=16)...", flush=True)
        raw_fe = np.loadtxt(DATA_COFE_TXT)
        m_pos = raw_fe[:, 0] >= 0.0
        th_fe = raw_fe[m_pos, 0][::2]
        y_fe = raw_fe[m_pos, 1][::2]
        cl_fe = _build_cofe001(tau_deg=55.0, l_max=16, radius_A=10.0, z_c=0.22)
        imfp_fe = float(tpp2m_imfp_A(1202.0, material="Fe"))
        i_kt_c, t_kt_c = _run_korringa_taris(
            cl_fe, np.array([1202.0]), th_fe, np.zeros_like(th_fe), imfp_fe,
            pol_mode="unpolarized", light_theta=55.0, temperature_K=300.0, debye_temp_K=470.0,
            rotations_deg=(0.0, 90.0, 180.0, 270.0), cone_sigma_deg=3.0, emitter_index=0,
            fixed_crystal=False,
        )
        i_kt_o, t_kt_o = _run_korringa_taris(
            cl_fe, np.array([1202.0]), th_fe, np.zeros_like(th_fe), imfp_fe,
            pol_mode="unpolarized", light_theta=55.0, temperature_K=300.0, debye_temp_K=470.0,
            rotations_deg=(0.0, 90.0, 180.0, 270.0), cone_sigma_deg=3.0, emitter_index=1,
            fixed_crystal=False,
        )
        i_kt_fe = i_kt_c / np.maximum(i_kt_o, 1e-30)
        t_kt_fe = t_kt_c + t_kt_o
        # EDAC 4-domain average for both C 1s and O 1s (cone_window_deg=0 to avoid edac.cpp 1/cos(theta) bug near 90 deg)
        ed_c_doms, ed_o_doms = [], []
        t_ed_fe = 0.0
        for rot_d in (0.0, 90.0, 180.0, 270.0):
            rc_d, wc_d = _run_edac_rec(
                cl_fe, "polar", np.array([1202.0]), th_fe, np.full_like(th_fe, rot_d),
                imfp_fe, td / f"co_fe_c_{int(rot_d)}", pol_mode="unpolarized",
                light_theta=55.0, temperature_K=300.0, debye_temp_K=470.0,
                orders=4, cone_window_deg=0.0, emitter_index=0, rotating_sample=True,
            )
            ro_d, wo_d = _run_edac_rec(
                cl_fe, "polar", np.array([1202.0]), th_fe, np.full_like(th_fe, rot_d),
                imfp_fe, td / f"co_fe_o_{int(rot_d)}", pol_mode="unpolarized",
                light_theta=55.0, temperature_K=300.0, debye_temp_K=470.0,
                orders=4, cone_window_deg=0.0, emitter_index=1, rotating_sample=True,
            )
            ed_c_doms.append(rc_d); ed_o_doms.append(ro_d); t_ed_fe += wc_d + wo_d
        i_ed_c = np.mean(ed_c_doms, axis=0)
        i_ed_o = np.mean(ed_o_doms, axis=0)
        i_ed_fe = i_ed_c / np.maximum(i_ed_o, 1e-30)
        c_fe_exp, c_fe_kt, c_fe_ed = _norm_chi(y_fe), _norm_chi(i_kt_fe), _norm_chi(i_ed_fe)
        m_fe_kt = _rp_and_r(th_fe, i_kt_fe, y_fe, input_kind="intensity", vi=10.0)
        m_fe_ed = _rp_and_r(th_fe, i_ed_fe, y_fe, input_kind="intensity", vi=10.0)
        m_fe_cc = _rp_and_r(th_fe, i_kt_fe, i_ed_fe, input_kind="intensity", vi=10.0)
        print(f"      N={cl_fe.n_atoms} (C/O ratio) | Taris vs Exp: R_P={m_fe_kt['pendry_rp']:.3f} r={m_fe_kt['pearson_r']:.3f} | EDAC vs Exp: R_P={m_fe_ed['pendry_rp']:.3f} r={m_fe_ed['pearson_r']:.3f} | Taris vs EDAC: R_P={m_fe_cc['pendry_rp']:.3f} r={m_fe_cc['pearson_r']:.3f}")
        out["systems"]["co_fe001"] = {
            "title": "CO/Fe(001) C 1s / O 1s Polar XPD (Saiki 1989, 1202 eV)", "n_atoms": int(cl_fe.n_atoms),
            "x_label": "Polar angle θ (°) [100]", "y_label": "Relative modulation (ratio/mean − 1)", "x": th_fe.tolist(),
            "exp": c_fe_exp.tolist(), "taris": c_fe_kt.tolist(), "edac": c_fe_ed.tolist(),
            "taris_vs_exp": m_fe_kt, "edac_vs_exp": m_fe_ed, "taris_vs_edac": m_fe_cc,
            "wall_ms": {"taris": t_kt_fe, "edac": t_ed_fe},
            "notes": "Saiki 1989 literature tilt tau=55 deg, z_C=0.22 A, d_CO=1.15 A, converged R=10.0 A multi-layer Fe(001) hemisphere (N>=150, l_max=16), z_surf=-0.22 A, uniform T_D=470 K, rotating-sample goniometer (light_theta=55 deg)",
        }

        _run_msspec_and_feff_4systems(td, out)

    (_OUT_DIR / "experimental_grounded.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if final_eg.exists():
        merged = json.loads(final_eg.read_text(encoding="utf-8"))
        merged["timestamp_utc"] = out["timestamp_utc"]
        merged.setdefault("systems", {}).update(out["systems"])
        final_eg.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    elif final_eg.parent.exists():
        final_eg.write_text(json.dumps(out, indent=2), encoding="utf-8")

    _plot_4systems(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
