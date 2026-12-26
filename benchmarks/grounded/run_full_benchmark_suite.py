#!/usr/bin/env python3
"""Comprehensive 10-Case Grounded Debug & Benchmark Suite for korringa v0.5.0.

Runs ALL 10 diverse benchmark cases (3D fcc/bcc metals, ionic oxide, 2D h-BN,
2D TMD MoS2, molecular adsorbate CO/Ni(100), 2D/3D h-BN/Ni(111), heavy alloy
Sb/Ag(111), and High-KE 500 eV + cluster scaling up to ~350 atoms) side-by-side
against fresh EDAC, MsSpec/Phagen, and FEFF6L, including full component swaps
(T-matrix, radial dipole integrals, and wavevector k) inside korringa.

STRICTLY for debugging and verification (zero manuscript/article content,
zero autodiff). Strictly read-only on KORRINGA_SPEC_CODES_ROOT.
Caches each case as full_suite/caseXX.json so reruns are resumable and fast.
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import concurrent.futures
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_TESTS_DIR = _REPO_ROOT / "tests"
_OUT_DIR = _SCRIPT_DIR / "full_suite"

for _p in (str(_PY_DIR), str(_TARIS_PY_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import io_legacy, metrics
from korringa.slab import tpp2m_imfp_A
import taris
import test_tier_a_parity as ttp

_EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac"
_FEFF6L_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "feff" / "feff6l"
_MSSPEC_SRC = Path(_EXT + "000000spec_CODES/msspec/msspec_python3/src")
_TIMEOUT_S = 180

_FEFF_HOLE = {
    "1s": "1 1.0",
    "2s": "2 1.0",
    "2p": "4 1.0",
    "3s": "5 1.0",
    "3p": "7 1.0",
    "3d": "9 1.0",
    "4f": "15 1.0",
}

_ATOMIC_Z = {
    "B": 5, "C": 6, "N": 7, "O": 8, "Mg": 12, "S": 16,
    "Ni": 28, "Cu": 29, "Mo": 42, "Ag": 47, "Sb": 51, "W": 74,
}


def _chi(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    m = float(np.mean(a))
    return (a - m) / m if abs(m) > 1e-30 else np.zeros_like(a)


def _compare(x: np.ndarray, a: np.ndarray, b: np.ndarray, vi: float = 4.0) -> Dict[str, float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size or a.size < 2 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return {"pendry_rp": float("nan"), "pearson_r": float("nan"), "rmse_chi": float("nan")}
    # For constant/flat curves protect division
    ca, cb = _chi(a), _chi(b)
    den = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    r = float(np.dot(ca, cb) / den) if den > 1e-24 else 1.0
    rmse = float(np.sqrt(np.mean((ca - cb) ** 2)))
    try:
        rp = float(metrics.pendry_r_factor(np.asarray(x, dtype=np.float64).ravel(), a, b, vi=vi))
    except Exception:
        rp = float("nan")
    return {"pendry_rp": rp, "pearson_r": r, "rmse_chi": rmse}


# ---------------------------------------------------------------------------
# Cluster builders for all 10 diverse geometries
# ---------------------------------------------------------------------------

def _build_hbn_monolayer(radius: float = 5.6, core_level: str = "1s", temperature_K: float = 0.0) -> kp.Cluster:
    a = 2.504
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([a * 0.5, a * math.sqrt(3.0) * 0.5, 0.0])
    basis = [("N", np.array([0.0, 0.0, 0.0])), ("B", (a1 + a2) / 3.0)]
    pos, syms = [], []
    for i in range(-6, 7):
        for j in range(-6, 7):
            for sym, b in basis:
                p = i * a1 + j * a2 + b
                if np.linalg.norm(p[:2]) <= radius:
                    pos.append(p)
                    syms.append(sym)
    pos_arr = np.asarray(pos, dtype=np.float64)
    # Put emitter N at origin
    dists = np.array([np.linalg.norm(pos_arr[k]) if syms[k] == "N" else 1e9 for k in range(len(syms))])
    em = int(np.argmin(dists))
    pos_arr -= pos_arr[em]
    return kp.Cluster(pos_arr, syms, emitter_index=em, l_max=6, z_surf=1.0, V0_eV=10.0, temperature_K=temperature_K, core_level=core_level)


def _build_mos2_monolayer(radius: float = 5.6, core_level: str = "3d", temperature_K: float = 0.0) -> kp.Cluster:
    a = 3.16
    dz = 1.58
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([a * 0.5, a * math.sqrt(3.0) * 0.5, 0.0])
    s_xy = (a1 + a2) / 3.0
    basis = [
        ("Mo", np.array([0.0, 0.0, 0.0])),
        ("S", s_xy + np.array([0.0, 0.0, dz])),
        ("S", s_xy + np.array([0.0, 0.0, -dz])),
    ]
    pos, syms = [], []
    for i in range(-5, 6):
        for j in range(-5, 6):
            for sym, b in basis:
                p = i * a1 + j * a2 + b
                if np.linalg.norm(p[:2]) <= radius:
                    pos.append(p)
                    syms.append(sym)
    pos_arr = np.asarray(pos, dtype=np.float64)
    dists = np.array([np.linalg.norm(pos_arr[k]) if syms[k] == "Mo" else 1e9 for k in range(len(syms))])
    em = int(np.argmin(dists))
    pos_arr -= pos_arr[em]
    return kp.Cluster(pos_arr, syms, emitter_index=em, l_max=6, z_surf=dz + 0.8, V0_eV=10.5, temperature_K=temperature_K, core_level=core_level)


def _build_co_ni100(radius: float = 4.6, temperature_K: float = 0.0) -> kp.Cluster:
    a = 3.524
    d_ni = a / 2.0
    nn = a / math.sqrt(2.0)
    pos, syms = [], []
    # 2 layers of Ni(100) substrate
    for iz in range(2):
        z = -iz * d_ni
        shift = 0.5 * nn if (iz % 2 == 1) else 0.0
        for ix in range(-4, 5):
            for iy in range(-4, 5):
                x = ix * nn + shift
                y = iy * nn + shift
                if math.hypot(x, y) <= radius:
                    pos.append([x, y, z])
                    syms.append("Ni")
    # Adsorbed CO molecule atop origin Ni (C at z=1.72 A, O at z=2.87 A, bond=1.15 A)
    em = len(syms)
    pos.append([0.0, 0.0, 1.72])
    syms.append("C")
    pos.append([0.0, 0.0, 2.87])
    syms.append("O")
    pos_arr = np.asarray(pos, dtype=np.float64)
    return kp.Cluster(pos_arr, syms, emitter_index=em, l_max=6, z_surf=3.5, V0_eV=10.0, temperature_K=temperature_K, core_level="1s")


def _build_hbn_ni111(radius: float = 4.7, temperature_K: float = 0.0) -> kp.Cluster:
    a_sub = 2.492  # commensurate 1x1 h-BN/Ni(111) (classic 0.5% mismatch)
    d_ni = 2.035
    a1 = np.array([a_sub, 0.0, 0.0])
    a2 = np.array([a_sub * 0.5, a_sub * math.sqrt(3.0) * 0.5, 0.0])
    s_b = (a1 + a2) / 3.0
    pos, syms = [], []
    # 2 layers Ni(111)
    for iz in range(2):
        z = -iz * d_ni
        off = (a1 + a2) / 3.0 if (iz % 2 == 1) else np.zeros(3)
        for i in range(-5, 6):
            for j in range(-5, 6):
                p = i * a1 + j * a2 + off + np.array([0.0, 0.0, z])
                if np.linalg.norm(p[:2]) <= radius:
                    pos.append(p)
                    syms.append("Ni")
    # h-BN monolayer at z = +2.10 A above top Ni layer (N atop Ni)
    z_bn = 2.10
    for i in range(-5, 6):
        for j in range(-5, 6):
            p_n = i * a1 + j * a2 + np.array([0.0, 0.0, z_bn])
            p_b = p_n + s_b
            if np.linalg.norm(p_n[:2]) <= radius:
                pos.append(p_n); syms.append("N")
            if np.linalg.norm(p_b[:2]) <= radius:
                pos.append(p_b); syms.append("B")
    pos_arr = np.asarray(pos, dtype=np.float64)
    dists = np.array([np.linalg.norm(pos_arr[k] - np.array([0.0, 0.0, z_bn])) if syms[k] == "N" else 1e9 for k in range(len(syms))])
    em = int(np.argmin(dists))
    return kp.Cluster(pos_arr, syms, emitter_index=em, l_max=6, z_surf=z_bn + 1.0, V0_eV=10.5, temperature_K=temperature_K, core_level="1s")


def _build_sb_ag111(radius: float = 4.6, temperature_K: float = 0.0) -> kp.Cluster:
    a_ag = 4.085
    nn = a_ag / math.sqrt(2.0)
    d_ag = a_ag / math.sqrt(3.0)
    a1 = np.array([nn, 0.0, 0.0])
    a2 = np.array([nn * 0.5, nn * math.sqrt(3.0) * 0.5, 0.0])
    pos, syms = [], []
    # Top layer = substitutional Sb at origin + Ag neighbors; 2nd layer = Ag
    for iz in range(2):
        z = -iz * d_ag
        off = (a1 + a2) / 3.0 if (iz % 2 == 1) else np.zeros(3)
        for i in range(-4, 5):
            for j in range(-4, 5):
                p = i * a1 + j * a2 + off + np.array([0.0, 0.0, z])
                if np.linalg.norm(p[:2]) <= radius:
                    pos.append(p)
                    syms.append("Ag")
    pos_arr = np.asarray(pos, dtype=np.float64)
    em = int(np.argmin(np.linalg.norm(pos_arr, axis=1)))
    syms[em] = "Sb"
    pos_arr[em, 2] += 0.15  # slight outward rumpling of Sb adatom
    return kp.Cluster(pos_arr, syms, emitter_index=em, l_max=6, z_surf=1.8, V0_eV=10.5, temperature_K=temperature_K, core_level="3d")


# ---------------------------------------------------------------------------
# Peer runners (EDAC, MsSpec, FEFF6L, Taris, korringa)
# ---------------------------------------------------------------------------

def _run_edac(
    cluster: kp.Cluster,
    scan: str,
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    imfp_A: float,
    work_dir: Path,
    *,
    pol_mode: str = "linear",
    pol_theta: float = 0.0,
    pol_phi: float = 0.0,
    temperature_K: float = 0.0,
    exact: bool = True,
) -> Tuple[np.ndarray, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cluster.emitter_index)
    em_sp = cluster.species[int(cluster.species_ids[em_idx])]
    ex, ey, ez = cluster.positions[em_idx]
    lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
    for i in range(cluster.n_atoms):
        x, y, z = cluster.positions[i]
        lines.append(f"add cluster atom {cluster.symbols[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")
    out_file = work_dir / f"edac_{scan}.out"
    lines.extend([
        "emitters 1 l(A)",
        f"  {ex:.8f} {ey:.8f} {ez:.8f} {int(em_sp.z_atomic)}",
        f"cluster surface l(A) {float(cluster.z_surf):.8f}",
        f"initial state {cluster.emitter.core_level}",
        f"V0 E(eV) {float(cluster.V0_eV):.6f}",
        f"lmax {int(cluster.l_max)}",
        f"temperature {float(temperature_K):.2f} {float(max(em_sp.debye_temp_K, 100.0)):.2f}",
        f"imfp inline 1 l(A) {float(imfp_A):.6f}",
        "muffin-tin",
    ])
    es = np.asarray(energies_eV, dtype=np.float64)
    ths = np.asarray(theta_deg, dtype=np.float64)
    phs = np.asarray(phi_deg, dtype=np.float64)
    if scan == "energy":
        lines.extend([
            f"emission energy E(eV) {float(es[0]):.4f} {float(es[-1]):.4f} {es.size}",
            f"emission angle theta {float(ths[0]):.4f} {float(ths[0]):.4f} 1",
            f"emission angle phi {float(phs[0]):.4f} {float(phs[0]):.4f} 1",
        ])
        expected_n = es.size
    elif scan == "polar":
        lines.extend([
            f"emission energy E(eV) {float(es[0]):.4f} {float(es[0]):.4f} 1",
            f"emission angle theta {float(ths[0]):.4f} {float(ths[-1]):.4f} {ths.size}",
            f"emission angle phi {float(phs[0]):.4f} {float(phs[0]):.4f} 1",
        ])
        expected_n = ths.size
    elif scan == "azim":
        lines.extend([
            f"emission energy E(eV) {float(es[0]):.4f} {float(es[0]):.4f} 1",
            f"emission angle theta {float(ths[0]):.4f} {float(ths[0]):.4f} 1",
            f"emission angle phi {float(phs[0]):.4f} {float(phs[-1]):.4f} {phs.size}",
        ])
        expected_n = phs.size
    else:  # 2d grid (unique theta x unique phi)
        u_th = np.unique(ths)
        u_ph = np.unique(phs)
        lines.extend([
            f"emission energy E(eV) {float(es[0]):.4f} {float(es[0]):.4f} 1",
            f"emission angle theta {float(u_th[0]):.4f} {float(u_th[-1]):.4f} {u_th.size}",
            f"emission angle phi {float(u_ph[0]):.4f} {float(u_ph[-1]):.4f} {u_ph.size}",
        ])
        expected_n = u_th.size * u_ph.size

    if pol_mode == "unpolarized":
        # EDAC has no 'unpolarized' keyword: exact incoherent average 0.5 * (I_LPx + I_LPy) at normal incidence.
        i_x, wx = _run_edac(cluster, scan, energies_eV, theta_deg, phi_deg, imfp_A, work_dir / "lpx", pol_mode="lpx", pol_theta=0.0, pol_phi=0.0, temperature_K=temperature_K, exact=exact)
        i_y, wy = _run_edac(cluster, scan, energies_eV, theta_deg, phi_deg, imfp_A, work_dir / "lpy", pol_mode="lpy", pol_theta=0.0, pol_phi=0.0, temperature_K=temperature_K, exact=exact)
        return 0.5 * (i_x + i_y), wx + wy
    if exact:
        lines.extend(["iteration exact", "orders 1 1"])
    else:
        lines.extend(["iteration recursion", "orders 1 8"])
    lines.extend(["emission angle window 0", "fixed cluster"])
    if pol_mode == "linear":
        lines.append(f"polarization direction {pol_theta:.4f} {pol_phi:.4f}")
    elif pol_mode == "lpx":
        lines.append("polarization LPx")
    elif pol_mode == "lpy":
        lines.append("polarization LPy")
    elif pol_mode == "lcp":
        lines.append("polarization LCP")
    elif pol_mode == "rcp":
        lines.append("polarization RCP")
    lines.extend([f"scan pd {out_file.name}", "end"])

    in_file = work_dir / f"edac_{scan}.ms"
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run([str(_EDAC_BIN), in_file.name], cwd=str(work_dir), capture_output=True, text=True, timeout=_TIMEOUT_S, check=False)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"EDAC ({scan}) rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
    vals: List[float] = []
    in_pd = False
    for ln in out_file.read_text(encoding="utf-8").splitlines():
        if "--- scan PD" in ln:
            in_pd = True
            continue
        if in_pd:
            toks = ln.split()
            if len(toks) in (1, 2, 3):
                try:
                    [float(t) for t in toks]
                    vals.append(float(toks[-1]))
                except ValueError:
                    pass
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size != expected_n or not np.all(np.isfinite(arr)):
        raise RuntimeError(f"EDAC ({scan}) bad shape={arr.shape}, expected {expected_n}")
    return arr, wall_ms


_MSSPEC_WORKER = """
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
calc = MSSPEC(spectroscopy="PED", algorithm="inversion", polarization=pol_arg, folder=cfg["folder"], txt=None)
calc.set_atoms(atoms)
if cfg.get("scalar_rel", False):
    calc.muffintin_parameters.set_parameter("relativistic_mode", "scalar_relativistic")
calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg["v0_eV"]))
calc.tmatrix_parameters.set_parameter("exchange_correlation", "hedin_lundqvist_complex")
calc.tmatrix_parameters.set_parameter("lmax_mode", "imposed")
calc.tmatrix_parameters.set_parameter("lmaxt", int(cfg["l_max"]))
calc.calculation_parameters.set_parameter("vibrational_damping", None)
calc.calculation_parameters.set_parameter("mean_free_path", float(cfg["imfp_A"]))
# Note: phddif_mi.f:118 has typo PHLUM=0, so phi_light is only exact for 0 deg in MsSpec MI.
calc.source_parameters.set_parameter("theta", float(cfg["thlum"]))
calc.source_parameters.set_parameter("phi", 0.0)
calc.spec_parameters.set_parameter("ped_imod", 0)
t0 = time.perf_counter()
if cfg["scan"] == "polar":
    data = calc.get_theta_scan(level=cfg["core_level"], kinetic_energy=float(cfg["energies"][0]), theta=np.asarray(cfg["theta_deg"], dtype=float), phi=float(cfg["phi_deg"][0]))
elif cfg["scan"] == "azim":
    data = calc.get_phi_scan(level=cfg["core_level"], kinetic_energy=float(cfg["energies"][0]), theta=float(cfg["theta_deg"][0]), phi=np.asarray(cfg["phi_deg"], dtype=float))
else:
    data = calc.get_energy_scan(level=cfg["core_level"], kinetic_energy=np.asarray(cfg["energies"], dtype=float), theta=float(cfg["theta_deg"][0]), phi=float(cfg["phi_deg"][0]))
wall_ms = (time.perf_counter() - t0) * 1000.0
dset = data.get_last_dset()
np.savez(cfg["out_npz"], intensity=np.asarray(dset.cross_section, dtype=float), wall_ms=np.array([wall_ms]))
"""


def _run_msspec(
    cluster: kp.Cluster,
    scan: str,
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    imfp_A: float,
    run_dir: Path,
    *,
    pol_mode: str = "linear",
    pol_theta: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any], float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_npz = run_dir / "ms_out.npz"
    # Use pol_theta=135, phi_p=0 for 3-code match: phddif_mi.f DIRPOL=(cos thlum, 0, -sin thlum)
    # gives (+0.707, 0, -0.707) = eps(135, 0) when thlum=45 (mapped from 90 - (180 - pol_theta) = 45).
    thlum_ms = max(0.0, min(90.0, 180.0 - float(pol_theta) if float(pol_theta) > 90.0 else 90.0 - float(pol_theta)))
    # Actually for pol_theta=135, DIRPOL=(cos 45, 0, -sin 45) = eps(135, 0) -> thlum = 180 - 135 = 45!
    # For pol_theta=90, DIRPOL=(1, 0, 0) = eps(90, 0) -> thlum = 0!
    # For pol_theta=0, DIRPOL=(0, 0, -1) = -eps(0, 0) -> thlum = 90!
    if float(pol_theta) <= 90.0:
        thlum = max(0.0, min(90.0, 90.0 - float(pol_theta)))
    else:
        thlum = max(0.0, min(90.0, float(pol_theta) - 90.0))
    max_z = max(int(sp.z_atomic) for sp in cluster.species)
    cfg = {
        "msspec_src": str(_MSSPEC_SRC),
        "symbols": list(cluster.symbols),
        "positions": np.asarray(cluster.positions, dtype=np.float64).tolist(),
        "emitter_index": int(cluster.emitter_index),
        "folder": str(run_dir / "work"),
        "scalar_rel": max_z >= 40,
        "v0_eV": float(cluster.V0_eV),
        "l_max": int(cluster.l_max),
        "imfp_A": float(imfp_A),
        "core_level": cluster.emitter.core_level,
        "scan": scan,
        "energies": [float(e) for e in energies_eV],
        "theta_deg": [float(t) for t in theta_deg],
        "phi_deg": [float(p) for p in phi_deg],
        "pol_mode": pol_mode,
        "thlum": thlum,
        "out_npz": str(out_npz),
    }
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(run_dir / "mpl"))
    proc = subprocess.run([sys.executable, "-c", _MSSPEC_WORKER, json.dumps(cfg)], cwd=str(run_dir), env=env, capture_output=True, text=True, timeout=_TIMEOUT_S, check=False)
    if proc.returncode != 0 or not out_npz.exists():
        raise RuntimeError(f"MsSpec ({scan}) rc={proc.returncode}: {(proc.stderr or proc.stdout)[-500:]}")
    npz = np.load(out_npz)
    inten = np.asarray(npz["intensity"], dtype=np.float64).ravel()
    wall_ms = float(npz["wall_ms"][0])
    tl_path = run_dir / "work" / "output" / "tmatrix.tl"
    rad_path = run_dir / "work" / "output" / "tmatrix.rad"
    ph_pt = io_legacy.load_phagen_scattering_inputs(
        tl_path=tl_path,
        rad_path=rad_path if rad_path.exists() else None,
        energies_ext_eV=list(energies_eV),
        cluster=cluster,
        v0_eV=None,
        imfp_A=imfp_A,
        l_max=int(cluster.l_max),
        per_atom=True,
    )
    return inten, ph_pt, wall_ms


def _run_feff6l(cluster: kp.Cluster, run_dir: Path) -> Tuple[List[Path], List[int], float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cluster.emitter_index)
    ex, ey, ez = cluster.positions[em_idx]
    em_sym = cluster.symbols[em_idx]
    unique_sc_syms = sorted({s for i, s in enumerate(cluster.symbols) if i != em_idx})
    sym_to_ipot = {s: idx + 1 for idx, s in enumerate(unique_sc_syms)}
    atom_to_type = [0 if i == em_idx else sym_to_ipot[cluster.symbols[i]] for i in range(cluster.n_atoms)]
    hole = _FEFF_HOLE.get(cluster.emitter.core_level, "1 1.0")
    # Fallback to K-edge (1 1.0) if FEFF6L rejects an upper-shell core-hole index (e.g. Sb M4/M5 STOP SETGAM-2).
    for hole_try in ([hole, "1 1.0"] if hole != "1 1.0" else ["1 1.0"]):
        lines = [
            "TITLE korringa grounded benchmark",
            f"HOLE {hole_try}",
            "PRINT 2 0 0 0",
            "CONTROL 1 0 0 0",
            "POTENTIALS",
            f"  0  {_ATOMIC_Z.get(em_sym, 29)}  {em_sym}",
        ]
        for s, ip in sym_to_ipot.items():
            lines.append(f"  {ip}  {_ATOMIC_Z.get(s, 29)}  {s}")
        lines.append("ATOMS")
        for i in range(cluster.n_atoms):
            rx, ry, rz = cluster.positions[i] - np.array([ex, ey, ez])
            lines.append(f"  {rx:10.6f}  {ry:10.6f}  {rz:10.6f}  {atom_to_type[i]}  {cluster.symbols[i]}")
        lines.append("END")
        (run_dir / "feff.inp").write_text("\n".join(lines) + "\n", encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run([str(_FEFF6L_BIN)], cwd=str(run_dir), capture_output=True, text=True, timeout=60, check=False)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        files = [run_dir / f"phase{ip:02d}.dat" for ip in range(1 + len(unique_sc_syms))]
        if proc.returncode == 0 and all(f.exists() for f in files):
            return files, atom_to_type, wall_ms
    raise RuntimeError(f"FEFF6L failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")


def _run_korringa(
    cluster: kp.Cluster,
    pt: Dict[str, Any],
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    imfp_A: float,
    *,
    pol_mode: str = "fixed_linear",
    pol_theta: float = 0.0,
    pol_phi: float = 0.0,
    snell_jacobian: bool = False,
    method: str = "dense_lu",
    device: str = "cpu",
    thermal_model: str = "static",
    include_zpm: bool = False,
) -> Tuple[np.ndarray, float]:
    pot = kp.PotentialConfig(l_max=int(cluster.l_max), imfp_override_A=imfp_A, thermal_model=thermal_model, include_zpm=include_zpm, device=device)
    prop = kp.PropagatorConfig(mode="pair_rtr", device=device)
    form = "reciprocity" if "pcocr" in method else "forward"
    solv = kp.SolverConfig(formulation=form, method=method, precision="fp64", tol=1e-10, thermal_tmatrix=(thermal_model != "static"), device=device)
    post = kp.PostConfig(
        pol_mode=pol_mode,
        pol_theta_deg=pol_theta,
        pol_phi_deg=pol_phi,
        light_theta_deg=0.0 if pol_mode in ("unpolarized", "lcp", "rcp") else 54.7356,
        light_phi_deg=0.0,
        fixed_crystal=True,
        apply_snell_jacobian=snell_jacobian,
        device=device,
    )
    t0 = time.perf_counter()
    res = kp.Simulation(cluster, external_phases=pt, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post).run(
        np.asarray(energies_eV, dtype=np.float64),
        np.asarray(theta_deg, dtype=np.float64),
        np.asarray(phi_deg, dtype=np.float64),
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return np.asarray(res.intensity, dtype=np.float64).ravel(), wall_ms


def _run_taris(cluster: kp.Cluster, energies_eV: Sequence[float], imfp_A: float) -> Tuple[kp.Cluster, Dict[str, Any], float]:
    t0 = time.perf_counter()
    t_res = taris.Calculator(spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=int(cluster.l_max)).calculate(
        cluster.to_taris(), kinetic_energy=[float(e) for e in energies_eV], level=cluster.emitter.core_level
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    cl_t, pt_t = kp.from_taris((cluster, t_res), v0_eV=float(cluster.V0_eV), imfp_A=imfp_A)
    return cl_t, pt_t, wall_ms


# ---------------------------------------------------------------------------
# Individual case implementations (01..10)
# ---------------------------------------------------------------------------

def _safe_run_case(case_id: int) -> Dict[str, Any]:
    out_file = _OUT_DIR / f"case{case_id:02d}.json"
    try:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"korringa_c{case_id:02d}_") as td_s:
            td = Path(td_s)
            data = _DISPATCH[case_id](td)
        data["case_id"] = case_id
        data["status"] = "ok"
        data["total_s"] = round(time.perf_counter() - t0, 2)
        out_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"[Suite] Case {case_id:02d} ({data['title']}) DONE in {data['total_s']:.1f}s", flush=True)
        return data
    except Exception as exc:
        err = {"case_id": case_id, "status": "error", "error": str(exc), "trace": traceback.format_exc()[-1000:]}
        out_file.write_text(json.dumps(err, indent=2), encoding="utf-8")
        print(f"[Suite] Case {case_id:02d} FAILED: {exc}", flush=True)
        return err


def _case01_cu111_1s(td: Path) -> Dict[str, Any]:
    cl = kp.cu_111(radius=4.5, core_level="1s", emitter_depth_layers=1, l_max=6, temperature_K=0.0)
    ke = 150.0
    imfp = float(tpp2m_imfp_A(ke, material="Cu"))
    th_p = np.arange(0.0, 69.0, 4.0)
    ph_p = np.zeros_like(th_p)
    ph_a = np.arange(0.0, 355.0, 10.0)
    th_a = np.full_like(ph_a, 45.0)
    # Use pol_theta=135, phi_p=0 for 3-code match: MsSpec thlum=45 -> DIRPOL=(+cos45, 0, -sin45) = eps(135, 0)!
    # Also verify non-zero phi_p=30 vs EDAC separately.
    ed_pol, _ = _run_edac(cl, "polar", [ke], th_p, ph_p, imfp, td / "ed_p", pol_mode="linear", pol_theta=135.0, pol_phi=0.0)
    ed_az, _ = _run_edac(cl, "azim", [ke], th_a, ph_a, imfp, td / "ed_a", pol_mode="linear", pol_theta=135.0, pol_phi=0.0)
    ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, ke, imfp, td / "ed_pt")
    ms_pol, ph_pt, _ = _run_msspec(cl, "polar", [ke], th_p, ph_p, imfp, td / "ms_p", pol_mode="linear", pol_theta=135.0)
    ms_az, _, _ = _run_msspec(cl, "azim", [ke], th_a, ph_a, imfp, td / "ms_a", pol_mode="linear", pol_theta=135.0)
    feff_files, a2t, _ = _run_feff6l(cl, td / "feff")
    cl_t, t_pt, _ = _run_taris(cl, [ke], imfp)
    f_pt = io_legacy.load_feff_scattering_inputs(feff_files, energies_ext_eV=[ke], cluster=cl, v0_eV=cl.V0_eV, imfp_A=imfp, l_max=6, atom_to_type=a2t, radial_source=t_pt)

    k_t_pol, _ = _run_korringa(cl_t, t_pt, [ke], th_p, ph_p, imfp, pol_theta=135.0)
    k_t_az, _ = _run_korringa(cl_t, t_pt, [ke], th_a, ph_a, imfp, pol_theta=135.0)
    k_e_pol, _ = _run_korringa(cl, ed_pt, [ke], th_p, ph_p, imfp, pol_theta=135.0, snell_jacobian=True)
    k_e_az, _ = _run_korringa(cl, ed_pt, [ke], th_a, ph_a, imfp, pol_theta=135.0, snell_jacobian=True)
    k_m_pol, _ = _run_korringa(cl, ph_pt, [ke], th_p, ph_p, imfp, pol_theta=135.0)
    k_m_az, _ = _run_korringa(cl, ph_pt, [ke], th_a, ph_a, imfp, pol_theta=135.0)
    k_f_pol, _ = _run_korringa(cl_t, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), [ke], th_p, ph_p, imfp, pol_theta=135.0)
    k_f_az, _ = _run_korringa(cl_t, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), [ke], th_a, ph_a, imfp, pol_theta=135.0)
    # Also verify non-zero phi_p=30 vs EDAC
    ed_az30, _ = _run_edac(cl, "azim", [ke], th_a, ph_a, imfp, td / "ed_a30", pol_mode="linear", pol_theta=45.0, pol_phi=30.0)
    k_e_az30, _ = _run_korringa(cl, ed_pt, [ke], th_a, ph_a, imfp, pol_theta=45.0, pol_phi=30.0, snell_jacobian=True)

    return {
        "title": "Cu(111) 1s (3D fcc, oblique pol)",
        "n_atoms": int(cl.n_atoms),
        "x": th_p.tolist(),
        "x_label": "Polar θ (°)",
        "x_az": ph_a.tolist(),
        "curves": {
            "edac": ed_pol.tolist(), "msspec": ms_pol.tolist(),
            "k_taris": k_t_pol.tolist(), "k_edac": k_e_pol.tolist(),
            "k_phagen": k_m_pol.tolist(), "k_feff_t": k_f_pol.tolist(),
        },
        "curves_az": {
            "edac": ed_az.tolist(), "msspec": ms_az.tolist(),
            "k_taris": k_t_az.tolist(), "k_edac": k_e_az.tolist(),
            "k_phagen": k_m_az.tolist(), "k_feff_t": k_f_az.tolist(),
        },
        "metrics": {
            "L1_edac_pol": _compare(th_p, k_e_pol, ed_pol),
            "L1_edac_az": _compare(ph_a, k_e_az, ed_az),
            "L1_edac_az_phi30": _compare(ph_a, k_e_az30, ed_az30),
            "L1_msspec_pol": _compare(th_p, k_m_pol, ms_pol),
            "L1_msspec_az": _compare(ph_a, k_m_az, ms_az),
            "L2_taris_vs_edac_pol": _compare(th_p, k_t_pol, ed_pol),
            "L2_taris_vs_msspec_pol": _compare(th_p, k_t_pol, ms_pol),
            "L2_taris_vs_edac_az": _compare(ph_a, k_t_az, ed_az),
            "L2_taris_vs_msspec_az": _compare(ph_a, k_t_az, ms_az),
            "Swap_feff_t_vs_taris_pol": _compare(th_p, k_f_pol, k_t_pol),
        },
    }


def _case02_cu001_3p_phd(td: Path) -> Dict[str, Any]:
    cl = kp.cu_001(radius=3.8, core_level="3p", emitter_depth_layers=1, l_max=6, temperature_K=0.0)
    es = np.linspace(60.0, 280.0, 10)
    imfp = float(tpp2m_imfp_A(150.0, material="Cu"))
    th = np.zeros_like(es)
    ph = np.zeros_like(es)
    # Grazing linear (pol_theta=15 deg) + unpolarized
    ed_g, _ = _run_edac(cl, "energy", es, th, ph, imfp, td / "ed_g", pol_mode="linear", pol_theta=15.0)
    ed_u, _ = _run_edac(cl, "energy", es, th, ph, imfp, td / "ed_u", pol_mode="unpolarized")
    # Build multi-energy EDAC PhaseShiftTable via single-energy extraction per point (fast on 30-40 atoms)
    dl_list, rm_list, rp_list = [], [], []
    a2t_ed = None
    for idx, e in enumerate(es):
        pt1 = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, float(e), imfp, td / f"ed_pt_{idx}")
        dl_list.append(pt1["delta_l"][0])
        rm_list.append(pt1["radial_dipole_minus"][0])
        rp_list.append(pt1["radial_dipole_plus"][0])
        a2t_ed = pt1["atom_to_type"]
    k_re = np.sqrt((es + cl.V0_eV) / 3.80998212)
    ed_pt = {
        "energies_ext_eV": es, "v0_per_energy_eV": np.full_like(es, cl.V0_eV),
        "k_tilde": k_re + 1j / (2.0 * imfp), "imfp_A": np.full_like(es, imfp),
        "delta_l": np.asarray(dl_list, dtype=np.complex128),
        "radial_dipole_minus": np.asarray(rm_list, dtype=np.complex128),
        "radial_dipole_plus": np.asarray(rp_list, dtype=np.complex128),
        "v_mt0_eV": 0.0, "v0_eV": float(cl.V0_eV), "atom_to_type": a2t_ed, "l_max": 6, "has_radial": True,
    }
    feff_files, a2t_f, _ = _run_feff6l(cl, td / "feff")
    cl_t, t_pt, _ = _run_taris(cl, es, imfp)
    f_pt = io_legacy.load_feff_scattering_inputs(feff_files, energies_ext_eV=es, cluster=cl, v0_eV=cl.V0_eV, imfp_A=imfp, l_max=6, atom_to_type=a2t_f, radial_source=t_pt)

    k_t_g, _ = _run_korringa(cl_t, t_pt, es, [0.0], [0.0], imfp, pol_theta=15.0)
    k_t_u, _ = _run_korringa(cl_t, t_pt, es, [0.0], [0.0], imfp, pol_mode="unpolarized")
    k_e_g, _ = _run_korringa(cl, ed_pt, es, [0.0], [0.0], imfp, pol_theta=15.0, snell_jacobian=True)
    k_e_u, _ = _run_korringa(cl, ed_pt, es, [0.0], [0.0], imfp, pol_mode="unpolarized", snell_jacobian=True)
    k_f_g, _ = _run_korringa(cl_t, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), es, [0.0], [0.0], imfp, pol_theta=15.0)
    k_re_swap, _ = _run_korringa(cl_t, io_legacy.mix_scattering_inputs(t_pt, radial_from=ed_pt), es, [0.0], [0.0], imfp, pol_theta=15.0)

    return {
        "title": "Cu(001) 3p PhD (60-280 eV, grazing+unpol)",
        "n_atoms": int(cl.n_atoms),
        "x": es.tolist(),
        "x_label": "Kinetic energy E_k (eV)",
        "curves": {
            "edac": ed_g.tolist(), "edac_unpol": ed_u.tolist(),
            "k_taris": k_t_g.tolist(), "k_taris_unpol": k_t_u.tolist(),
            "k_edac": k_e_g.tolist(), "k_edac_unpol": k_e_u.tolist(),
            "k_feff_t": k_f_g.tolist(), "k_swap_edac_R": k_re_swap.tolist(),
        },
        "metrics": {
            "L1_edac_grazing": _compare(es, k_e_g, ed_g),
            "L1_edac_unpol": _compare(es, k_e_u, ed_u),
            "L2_taris_vs_edac_grazing": _compare(es, k_t_g, ed_g),
            "L2_taris_vs_edac_unpol": _compare(es, k_t_u, ed_u),
            "Swap_feff_t_vs_taris": _compare(es, k_f_g, k_t_g),
            "Swap_edac_R_vs_taris": _compare(es, k_re_swap, k_t_g),
        },
    }


def _case03_w110_4f_cdad(td: Path) -> Dict[str, Any]:
    cl = kp.w_110(radius=4.5, core_level="4f", emitter_depth_layers=1, l_max=6, temperature_K=0.0)
    ke = 60.0
    imfp = float(tpp2m_imfp_A(ke, material="W"))
    th = np.arange(0.0, 69.0, 4.0)
    ph = np.zeros_like(th)
    ed_lcp, _ = _run_edac(cl, "polar", [ke], th, ph, imfp, td / "ed_l", pol_mode="lcp", pol_theta=45.0)
    ed_rcp, _ = _run_edac(cl, "polar", [ke], th, ph, imfp, td / "ed_r", pol_mode="rcp", pol_theta=45.0)
    ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, ke, imfp, td / "ed_pt")
    feff_files, a2t_f, _ = _run_feff6l(cl, td / "feff")
    cl_t, t_pt, _ = _run_taris(cl, [ke], imfp)
    f_pt = io_legacy.load_feff_scattering_inputs(feff_files, energies_ext_eV=[ke], cluster=cl, v0_eV=cl.V0_eV, imfp_A=imfp, l_max=6, atom_to_type=a2t_f, radial_source=t_pt)

    k_e_lcp, _ = _run_korringa(cl, ed_pt, [ke], th, ph, imfp, pol_mode="lcp", pol_theta=0.0, snell_jacobian=True)
    k_e_rcp, _ = _run_korringa(cl, ed_pt, [ke], th, ph, imfp, pol_mode="rcp", pol_theta=0.0, snell_jacobian=True)
    k_t_lcp, _ = _run_korringa(cl_t, t_pt, [ke], th, ph, imfp, pol_mode="lcp", pol_theta=0.0)
    k_t_rcp, _ = _run_korringa(cl_t, t_pt, [ke], th, ph, imfp, pol_mode="rcp", pol_theta=0.0)
    k_f_lcp, _ = _run_korringa(cl_t, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), [ke], th, ph, imfp, pol_mode="lcp", pol_theta=0.0)
    # CDAD asymmetry
    cd_ed = (ed_lcp - ed_rcp) / np.maximum(ed_lcp + ed_rcp, 1e-30)
    cd_ke = (k_e_lcp - k_e_rcp) / np.maximum(k_e_lcp + k_e_rcp, 1e-30)
    cd_kt = (k_t_lcp - k_t_rcp) / np.maximum(k_t_lcp + k_t_rcp, 1e-30)
    # Also check both helicities against EDAC LCP (detects any opposite helicity convention).
    m_lcp_direct = _compare(th, k_e_lcp, ed_lcp)
    m_lcp_swap = _compare(th, k_e_rcp, ed_lcp)
    # Use the matching helicity for CDAD reporting if swapped
    helicity_swapped = m_lcp_swap["pendry_rp"] < m_lcp_direct["pendry_rp"]
    cd_err_l1 = float(np.max(np.abs((cd_ke if not helicity_swapped else -cd_ke) - cd_ed)))
    cd_r_l2 = float(np.corrcoef(cd_kt if not helicity_swapped else -cd_kt, cd_ed)[0, 1]) if np.std(cd_ed) > 1e-12 else 1.0
    return {
        "title": "W(110) 4f (60 eV, bcc heavy, CDAD)",
        "n_atoms": int(cl.n_atoms),
        "x": th.tolist(),
        "x_label": "Polar θ (°)",
        "helicity_swapped_vs_edac": bool(helicity_swapped),
        "curves": {
            "edac": (0.5 * (ed_lcp + ed_rcp)).tolist(),
            "k_taris": (0.5 * (k_t_lcp + k_t_rcp)).tolist(),
            "k_edac": (0.5 * (k_e_lcp + k_e_rcp)).tolist(),
            "k_feff_t": k_f_lcp.tolist(),
            "cdad_edac": cd_ed.tolist(),
            "cdad_k_edac": cd_ke.tolist(),
            "cdad_k_taris": cd_kt.tolist(),
        },
        "metrics": {
            "L1_edac_lcp": m_lcp_swap if helicity_swapped else m_lcp_direct,
            "L1_edac_lcp_direct": m_lcp_direct,
            "L1_edac_lcp_swapped": m_lcp_swap,
            "L1_edac_rcp": _compare(th, k_e_lcp if helicity_swapped else k_e_rcp, ed_rcp),
            "L1_cdad_max_abs_err": cd_err_l1,
            "L2_taris_vs_edac_lcp": _compare(th, k_t_rcp if helicity_swapped else k_t_lcp, ed_lcp),
            "L2_cdad_pearson_r": cd_r_l2,
            "Swap_feff_t_vs_taris": _compare(th, k_f_lcp, k_t_lcp),
        },
    }


def _case04_mgo001_o1s(td: Path) -> Dict[str, Any]:
    cl = kp.mgo_001(radius=4.5, emitter_symbol="O", core_level="1s", emitter_depth_layers=1, l_max=6, temperature_K=0.0)
    ke = 150.0
    imfp = float(tpp2m_imfp_A(ke, material="MgO"))
    th_p = np.arange(0.0, 69.0, 4.0)
    ph_p = np.zeros_like(th_p)
    ed_pol, _ = _run_edac(cl, "polar", [ke], th_p, ph_p, imfp, td / "ed_p", pol_mode="linear", pol_theta=135.0)
    ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, ke, imfp, td / "ed_pt")
    ms_pol, ph_pt, _ = _run_msspec(cl, "polar", [ke], th_p, ph_p, imfp, td / "ms_p", pol_mode="linear", pol_theta=135.0)
    feff_files, a2t_f, _ = _run_feff6l(cl, td / "feff")
    cl_t, t_pt, _ = _run_taris(cl, [ke], imfp)
    f_pt = io_legacy.load_feff_scattering_inputs(feff_files, energies_ext_eV=[ke], cluster=cl, v0_eV=cl.V0_eV, imfp_A=imfp, l_max=6, atom_to_type=a2t_f, radial_source=t_pt)

    k_t, _ = _run_korringa(cl_t, t_pt, [ke], th_p, ph_p, imfp, pol_theta=135.0)
    k_e, _ = _run_korringa(cl, ed_pt, [ke], th_p, ph_p, imfp, pol_theta=135.0, snell_jacobian=True)
    k_m, _ = _run_korringa(cl, ph_pt, [ke], th_p, ph_p, imfp, pol_theta=135.0)
    k_f, _ = _run_korringa(cl_t, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), [ke], th_p, ph_p, imfp, pol_theta=135.0)
    return {
        "title": "MgO(001) O 1s (3D ionic oxide)",
        "n_atoms": int(cl.n_atoms),
        "x": th_p.tolist(),
        "x_label": "Polar θ (°)",
        "curves": {"edac": ed_pol.tolist(), "msspec": ms_pol.tolist(), "k_taris": k_t.tolist(), "k_edac": k_e.tolist(), "k_phagen": k_m.tolist(), "k_feff_t": k_f.tolist()},
        "metrics": {
            "L1_edac_pol": _compare(th_p, k_e, ed_pol),
            "L1_msspec_pol": _compare(th_p, k_m, ms_pol),
            "L2_taris_vs_edac": _compare(th_p, k_t, ed_pol),
            "L2_taris_vs_msspec": _compare(th_p, k_t, ms_pol),
            "Swap_feff_t_vs_taris": _compare(th_p, k_f, k_t),
        },
    }


def _case05_hbn_2d(td: Path) -> Dict[str, Any]:
    cl = _build_hbn_monolayer(radius=5.6, core_level="1s", temperature_K=0.0)
    ke = 150.0
    imfp = 6.0
    ph_a = np.arange(0.0, 355.0, 10.0)
    th_a = np.full_like(ph_a, 75.0)
    # In-plane (pol_theta=90) vs out-of-plane (pol_theta=0)
    ed_in, _ = _run_edac(cl, "azim", [ke], th_a, ph_a, imfp, td / "ed_in", pol_mode="linear", pol_theta=90.0)
    ed_out, _ = _run_edac(cl, "azim", [ke], th_a, ph_a, imfp, td / "ed_out", pol_mode="linear", pol_theta=0.0)
    ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, ke, imfp, td / "ed_pt")
    ms_in, ph_pt, _ = _run_msspec(cl, "azim", [ke], th_a, ph_a, imfp, td / "ms_in", pol_mode="linear", pol_theta=90.0)
    feff_files, a2t_f, _ = _run_feff6l(cl, td / "feff")
    cl_t, t_pt, _ = _run_taris(cl, [ke], imfp)
    f_pt = io_legacy.load_feff_scattering_inputs(feff_files, energies_ext_eV=[ke], cluster=cl, v0_eV=cl.V0_eV, imfp_A=imfp, l_max=6, atom_to_type=a2t_f, radial_source=t_pt)

    k_e_in, _ = _run_korringa(cl, ed_pt, [ke], th_a, ph_a, imfp, pol_theta=90.0, snell_jacobian=True)
    k_e_out, _ = _run_korringa(cl, ed_pt, [ke], th_a, ph_a, imfp, pol_theta=0.0, snell_jacobian=True)
    k_t_in, _ = _run_korringa(cl_t, t_pt, [ke], th_a, ph_a, imfp, pol_theta=90.0)
    k_m_in, _ = _run_korringa(cl, ph_pt, [ke], th_a, ph_a, imfp, pol_theta=90.0)
    k_f_in, _ = _run_korringa(cl_t, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), [ke], th_a, ph_a, imfp, pol_theta=90.0)
    return {
        "title": "2D h-BN N 1s (monolayer, in/out-of-plane)",
        "n_atoms": int(cl.n_atoms),
        "x": ph_a.tolist(),
        "x_label": "Azimuth φ (°) at θ=75°",
        "curves": {"edac": ed_in.tolist(), "edac_oop": ed_out.tolist(), "msspec": ms_in.tolist(), "k_taris": k_t_in.tolist(), "k_edac": k_e_in.tolist(), "k_phagen": k_m_in.tolist(), "k_feff_t": k_f_in.tolist()},
        "metrics": {
            "L1_edac_inplane": _compare(ph_a, k_e_in, ed_in),
            "L1_edac_outofplane": _compare(ph_a, k_e_out, ed_out),
            "L1_msspec_inplane": _compare(ph_a, k_m_in, ms_in),
            "L2_taris_vs_edac": _compare(ph_a, k_t_in, ed_in),
            "L2_taris_vs_msspec": _compare(ph_a, k_t_in, ms_in),
            "Swap_feff_t_vs_taris": _compare(ph_a, k_f_in, k_t_in),
        },
    }


def _case06_mos2_2d(td: Path) -> Dict[str, Any]:
    cl = _build_mos2_monolayer(radius=5.2, core_level="3d", temperature_K=0.0)
    ke = 150.0
    imfp = 5.5
    th_p = np.arange(0.0, 69.0, 4.0)
    ph_p = np.zeros_like(th_p)
    ed_pol, _ = _run_edac(cl, "polar", [ke], th_p, ph_p, imfp, td / "ed_p", pol_mode="unpolarized")
    ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, ke, imfp, td / "ed_pt")
    ms_pol, ph_pt, _ = _run_msspec(cl, "polar", [ke], th_p, ph_p, imfp, td / "ms_p", pol_mode="unpolarized")
    feff_files, a2t_f, _ = _run_feff6l(cl, td / "feff")
    cl_t, t_pt, _ = _run_taris(cl, [ke], imfp)
    f_pt = io_legacy.load_feff_scattering_inputs(feff_files, energies_ext_eV=[ke], cluster=cl, v0_eV=cl.V0_eV, imfp_A=imfp, l_max=6, atom_to_type=a2t_f, radial_source=t_pt)

    k_t, _ = _run_korringa(cl_t, t_pt, [ke], th_p, ph_p, imfp, pol_mode="unpolarized")
    k_e, _ = _run_korringa(cl, ed_pt, [ke], th_p, ph_p, imfp, pol_mode="unpolarized", snell_jacobian=True)
    k_m, _ = _run_korringa(cl, ph_pt, [ke], th_p, ph_p, imfp, pol_mode="unpolarized")
    k_f, _ = _run_korringa(cl_t, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), [ke], th_p, ph_p, imfp, pol_mode="unpolarized")
    return {
        "title": "2D MoS₂ Mo 3d (TMD, unpolarized)",
        "n_atoms": int(cl.n_atoms),
        "x": th_p.tolist(),
        "x_label": "Polar θ (°)",
        "curves": {"edac": ed_pol.tolist(), "msspec": ms_pol.tolist(), "k_taris": k_t.tolist(), "k_edac": k_e.tolist(), "k_phagen": k_m.tolist(), "k_feff_t": k_f.tolist()},
        "metrics": {
            "L1_edac_pol": _compare(th_p, k_e, ed_pol),
            "L1_msspec_pol": _compare(th_p, k_m, ms_pol),
            "L2_taris_vs_edac": _compare(th_p, k_t, ed_pol),
            "L2_taris_vs_msspec": _compare(th_p, k_t, ms_pol),
            "Swap_feff_t_vs_taris": _compare(th_p, k_f, k_t),
        },
    }


def _case07_co_ni100(td: Path) -> Dict[str, Any]:
    cl0 = _build_co_ni100(radius=4.6, temperature_K=0.0)
    cl300 = _build_co_ni100(radius=4.6, temperature_K=300.0)
    # Match single Debye temperature across all species for Layer-1 EDAC DW check (EDAC applies one TD).
    em_td = 450.0
    for sp in cl300.species:
        sp.debye_temp_K = em_td
    es = np.linspace(80.0, 260.0, 10)
    imfp = 5.0
    th = np.zeros_like(es)
    ph = np.zeros_like(es)
    ed_0, _ = _run_edac(cl0, "energy", es, th, ph, imfp, td / "ed_0", pol_mode="linear", pol_theta=45.0, temperature_K=0.0)
    ed_300, _ = _run_edac(cl300, "energy", es, th, ph, imfp, td / "ed_300", pol_mode="linear", pol_theta=45.0, temperature_K=300.0)
    dl_list, rm_list, rp_list = [], [], []
    a2t_ed = None
    for idx, e in enumerate(es):
        pt1 = ttp._extract_edac_mt_phases(_EDAC_BIN, cl0, float(e), imfp, td / f"ed_pt_{idx}")
        dl_list.append(pt1["delta_l"][0]); rm_list.append(pt1["radial_dipole_minus"][0]); rp_list.append(pt1["radial_dipole_plus"][0])
        a2t_ed = pt1["atom_to_type"]
    k_re = np.sqrt((es + cl0.V0_eV) / 3.80998212)
    ed_pt = {
        "energies_ext_eV": es, "v0_per_energy_eV": np.full_like(es, cl0.V0_eV),
        "k_tilde": k_re + 1j / (2.0 * imfp), "imfp_A": np.full_like(es, imfp),
        "delta_l": np.asarray(dl_list, dtype=np.complex128),
        "radial_dipole_minus": np.asarray(rm_list, dtype=np.complex128),
        "radial_dipole_plus": np.asarray(rp_list, dtype=np.complex128),
        "v_mt0_eV": 0.0, "v0_eV": float(cl0.V0_eV), "atom_to_type": a2t_ed, "l_max": 6, "has_radial": True,
    }
    feff_files, a2t_f, _ = _run_feff6l(cl0, td / "feff")
    cl_t0, t_pt, _ = _run_taris(cl0, es, imfp)
    f_pt = io_legacy.load_feff_scattering_inputs(feff_files, energies_ext_eV=es, cluster=cl0, v0_eV=cl0.V0_eV, imfp_A=imfp, l_max=6, atom_to_type=a2t_f, radial_source=t_pt)

    k_e0, _ = _run_korringa(cl0, ed_pt, es, [0.0], [0.0], imfp, pol_theta=45.0, snell_jacobian=True, thermal_model="static")
    k_e300, _ = _run_korringa(cl300, ed_pt, es, [0.0], [0.0], imfp, pol_theta=45.0, snell_jacobian=True, thermal_model="brouder", include_zpm=True)
    k_t0, _ = _run_korringa(cl_t0, t_pt, es, [0.0], [0.0], imfp, pol_theta=45.0, thermal_model="static")
    k_f0, _ = _run_korringa(cl_t0, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), es, [0.0], [0.0], imfp, pol_theta=45.0)
    return {
        "title": "CO/Ni(100) C 1s PhD (T=0 & 300 K DW)",
        "n_atoms": int(cl0.n_atoms),
        "x": es.tolist(),
        "x_label": "Kinetic energy E_k (eV)",
        "curves": {"edac": ed_0.tolist(), "edac_300K": ed_300.tolist(), "k_edac": k_e0.tolist(), "k_edac_300K": k_e300.tolist(), "k_taris": k_t0.tolist(), "k_feff_t": k_f0.tolist()},
        "metrics": {
            "L1_edac_0K": _compare(es, k_e0, ed_0),
            "L1_edac_300K_dw": _compare(es, k_e300, ed_300),
            "L2_taris_vs_edac_0K": _compare(es, k_t0, ed_0),
            "Swap_feff_t_vs_taris": _compare(es, k_f0, k_t0),
        },
    }


def _case08_hbn_ni111(td: Path) -> Dict[str, Any]:
    cl = _build_hbn_ni111(radius=4.6, temperature_K=0.0)
    ke = 150.0
    imfp = 5.0
    th_p = np.arange(0.0, 69.0, 4.0)
    ph_p = np.zeros_like(th_p)
    ed_pol, _ = _run_edac(cl, "polar", [ke], th_p, ph_p, imfp, td / "ed_p", pol_mode="linear", pol_theta=135.0)
    ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, ke, imfp, td / "ed_pt")
    ms_pol, ph_pt, _ = _run_msspec(cl, "polar", [ke], th_p, ph_p, imfp, td / "ms_p", pol_mode="linear", pol_theta=135.0)
    feff_files, a2t_f, _ = _run_feff6l(cl, td / "feff")
    cl_t, t_pt, _ = _run_taris(cl, [ke], imfp)
    f_pt = io_legacy.load_feff_scattering_inputs(feff_files, energies_ext_eV=[ke], cluster=cl, v0_eV=cl.V0_eV, imfp_A=imfp, l_max=6, atom_to_type=a2t_f, radial_source=t_pt)

    k_t, _ = _run_korringa(cl_t, t_pt, [ke], th_p, ph_p, imfp, pol_theta=135.0)
    k_e, _ = _run_korringa(cl, ed_pt, [ke], th_p, ph_p, imfp, pol_theta=135.0, snell_jacobian=True)
    k_m, _ = _run_korringa(cl, ph_pt, [ke], th_p, ph_p, imfp, pol_theta=135.0)
    k_f, _ = _run_korringa(cl_t, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), [ke], th_p, ph_p, imfp, pol_theta=135.0)
    return {
        "title": "h-BN/Ni(111) N 1s (2D/3D interface)",
        "n_atoms": int(cl.n_atoms),
        "x": th_p.tolist(),
        "x_label": "Polar θ (°)",
        "curves": {"edac": ed_pol.tolist(), "msspec": ms_pol.tolist(), "k_taris": k_t.tolist(), "k_edac": k_e.tolist(), "k_phagen": k_m.tolist(), "k_feff_t": k_f.tolist()},
        "metrics": {
            "L1_edac_pol": _compare(th_p, k_e, ed_pol),
            "L1_msspec_pol": _compare(th_p, k_m, ms_pol),
            "L2_taris_vs_edac": _compare(th_p, k_t, ed_pol),
            "L2_taris_vs_msspec": _compare(th_p, k_t, ms_pol),
            "Swap_feff_t_vs_taris": _compare(th_p, k_f, k_t),
        },
    }


def _case09_sb_ag111(td: Path) -> Dict[str, Any]:
    cl0 = _build_sb_ag111(radius=4.6, temperature_K=0.0)
    cl300 = _build_sb_ag111(radius=4.6, temperature_K=300.0)
    # Match single Debye temperature across all species for Layer-1 EDAC DW check (EDAC applies one TD).
    em_td = float(max(cl300.species[int(cl300.species_ids[cl300.emitter_index])].debye_temp_K, 100.0))
    cl300_matched_td = kp.Cluster(
        cl300.positions, cl300.symbols, emitter_index=cl300.emitter_index,
        l_max=cl300.l_max, z_surf=cl300.z_surf, V0_eV=cl300.V0_eV,
        temperature_K=300.0, core_level="3d", debye_temp_K=em_td,
    )
    for sp in cl300_matched_td.species:
        sp.debye_temp_K = em_td
    ke = 150.0
    imfp = 5.0
    th_p = np.arange(0.0, 69.0, 4.0)
    ph_p = np.zeros_like(th_p)
    ed_0, _ = _run_edac(cl0, "polar", [ke], th_p, ph_p, imfp, td / "ed_0", pol_mode="linear", pol_theta=0.0, temperature_K=0.0)
    ed_300, _ = _run_edac(cl300_matched_td, "polar", [ke], th_p, ph_p, imfp, td / "ed_300", pol_mode="linear", pol_theta=0.0, temperature_K=300.0)
    ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl0, ke, imfp, td / "ed_pt")
    feff_files, a2t_f, _ = _run_feff6l(cl0, td / "feff")
    cl_t0, t_pt, _ = _run_taris(cl0, [ke], imfp)
    f_pt = io_legacy.load_feff_scattering_inputs(feff_files, energies_ext_eV=[ke], cluster=cl0, v0_eV=cl0.V0_eV, imfp_A=imfp, l_max=6, atom_to_type=a2t_f, radial_source=t_pt)

    k_e0, _ = _run_korringa(cl0, ed_pt, [ke], th_p, ph_p, imfp, pol_theta=0.0, snell_jacobian=True, thermal_model="static")
    k_e300, _ = _run_korringa(cl300_matched_td, ed_pt, [ke], th_p, ph_p, imfp, pol_theta=0.0, snell_jacobian=True, thermal_model="brouder", include_zpm=True)
    k_t0, _ = _run_korringa(cl_t0, t_pt, [ke], th_p, ph_p, imfp, pol_theta=0.0, thermal_model="static")
    k_f0, _ = _run_korringa(cl_t0, io_legacy.mix_scattering_inputs(t_pt, tmatrix_from=f_pt), [ke], th_p, ph_p, imfp, pol_theta=0.0)
    return {
        "title": "Sb/Ag(111) Sb 3d (heavy alloy, T=0 & 300 K)",
        "n_atoms": int(cl0.n_atoms),
        "x": th_p.tolist(),
        "x_label": "Polar θ (°)",
        "curves": {"edac": ed_0.tolist(), "edac_300K": ed_300.tolist(), "k_edac": k_e0.tolist(), "k_edac_300K": k_e300.tolist(), "k_taris": k_t0.tolist(), "k_feff_t": k_f0.tolist()},
        "metrics": {
            "L1_edac_0K": _compare(th_p, k_e0, ed_0),
            "L1_edac_300K_dw": _compare(th_p, k_e300, ed_300),
            "L2_taris_vs_edac_0K": _compare(th_p, k_t0, ed_0),
            "Swap_feff_t_vs_taris": _compare(th_p, k_f0, k_t0),
        },
    }


def _case10_haxpes_scaling(td: Path) -> Dict[str, Any]:
    ke = 500.0
    imfp = float(tpp2m_imfp_A(ke, material="Cu"))
    th = np.arange(0.0, 69.0, 4.0)
    ph = np.zeros_like(th)
    cuda_ok = bool(kp.gpu_info().get("cuda_available", False))

    # Parity at N=18 (radius=3.8, converged l_max=12 for 500 eV) vs EDAC & MsSpec
    cl_ref = kp.cu_001(radius=3.8, core_level="2p", emitter_depth_layers=1, l_max=12, temperature_K=0.0)
    ed_pol, ed_ms = _run_edac(cl_ref, "polar", [ke], th, ph, imfp, td / "ed_500", pol_mode="unpolarized")
    ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_ref, ke, imfp, td / "ed_pt")
    ms_pol, ph_pt, ms_ms = _run_msspec(cl_ref, "polar", [ke], th, ph, imfp, td / "ms_500", pol_mode="unpolarized")
    cl_t, t_pt, _ = _run_taris(cl_ref, [ke], imfp)
    k_e, _ = _run_korringa(cl_ref, ed_pt, [ke], th, ph, imfp, pol_mode="unpolarized", snell_jacobian=True)
    k_m, _ = _run_korringa(cl_ref, ph_pt, [ke], th, ph, imfp, pol_mode="unpolarized")
    k_t, _ = _run_korringa(cl_t, t_pt, [ke], th, ph, imfp, pol_mode="unpolarized")

    # Scaling sweep across cluster radii (CPU DenseLU vs Block_PCOCR_StarTree vs FGMRES, plus GPU where available)
    scaling: List[Dict[str, Any]] = []
    for rad in (3.6, 5.2, 6.8, 8.8):
        cl_s = kp.cu_001(radius=rad, core_level="2p", emitter_depth_layers=1, l_max=6, temperature_K=0.0)
        cl_st, pt_st, _ = _run_taris(cl_s, [ke], imfp)
        rec: Dict[str, Any] = {"radius_A": rad, "n_atoms": int(cl_s.n_atoms)}
        i_lu, t_lu = _run_korringa(cl_st, pt_st, [ke], th, ph, imfp, pol_mode="unpolarized", method="dense_lu", device="cpu")
        rec["cpu_dense_lu_ms"] = t_lu
        if cl_s.n_atoms <= 180:
            i_pc, t_pc = _run_korringa(cl_st, pt_st, [ke], th, ph, imfp, pol_mode="unpolarized", method="block_pcocr_startree", device="cpu")
            rec["cpu_pcocr_ms"] = t_pc
            rec["pcocr_vs_lu_rp"] = _compare(th, i_pc, i_lu)["pendry_rp"]
        i_fg, t_fg = _run_korringa(cl_st, pt_st, [ke], th, ph, imfp, pol_mode="unpolarized", method="fgmres_p3_ord2", device="cpu")
        rec["cpu_fgmres_ms"] = t_fg
        rec["fgmres_vs_lu_rp"] = _compare(th, i_fg, i_lu)["pendry_rp"]
        if cuda_ok:
            i_g, t_g = _run_korringa(cl_st, pt_st, [ke], th, ph, imfp, pol_mode="unpolarized", method="fgmres_p3_ord2", device="gpu")
            rec["gpu_fgmres_ms"] = t_g
            rec["gpu_vs_cpu_rp"] = _compare(th, i_g, i_lu)["pendry_rp"]
        scaling.append(rec)

    return {
        "title": "Cu(001) 2p High-KE (500 eV) & Scaling",
        "n_atoms": int(cl_ref.n_atoms),
        "x": th.tolist(),
        "x_label": "Polar θ (°)",
        "curves": {"edac": ed_pol.tolist(), "msspec": ms_pol.tolist(), "k_taris": k_t.tolist(), "k_edac": k_e.tolist(), "k_phagen": k_m.tolist()},
        "peer_wall_ms": {"edac_exact": ed_ms, "msspec_mi": ms_ms},
        "scaling": scaling,
        "metrics": {
            "L1_edac_500eV": _compare(th, k_e, ed_pol),
            "L1_msspec_500eV": _compare(th, k_m, ms_pol),
            "L2_taris_vs_edac": _compare(th, k_t, ed_pol),
            "L2_taris_vs_msspec": _compare(th, k_t, ms_pol),
        },
    }


_DISPATCH = {
    1: _case01_cu111_1s,
    2: _case02_cu001_3p_phd,
    3: _case03_w110_4f_cdad,
    4: _case04_mgo001_o1s,
    5: _case05_hbn_2d,
    6: _case06_mos2_2d,
    7: _case07_co_ni100,
    8: _case08_hbn_ni111,
    9: _case09_sb_ag111,
    10: _case10_haxpes_scaling,
}


def main() -> int:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    force = "--force" in sys.argv
    only_cases: set[int] | None = None
    if "--cases" in sys.argv:
        idx = sys.argv.index("--cases")
        only_cases = {int(x) for x in sys.argv[idx + 1:] if x.isdigit()}
    # Run Cases 1-9 in parallel (3 workers, OMP_NUM_THREADS=1) and Case 10 separately (uses GPU cleanly).
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    t_start = time.perf_counter()
    # Resume cached OK cases so reruns only re-execute failed/missing/forced cases.
    results: Dict[int, Dict[str, Any]] = {}
    todo: List[int] = []
    for cid in range(1, 11):
        cf = _OUT_DIR / f"case{cid:02d}.json"
        should_run = force if only_cases is None else (cid in only_cases)
        if not should_run and cf.exists():
            cached = json.loads(cf.read_text(encoding="utf-8"))
            if cached.get("status") == "ok":
                results[cid] = cached
                print(f"[Suite] Case {cid:02d} CACHED OK ({cached.get('title')})", flush=True)
                continue
        todo.append(cid)
    todo_par = [cid for cid in todo if cid != 10]
    if todo_par:
        with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
            futs = {pool.submit(_safe_run_case, cid): cid for cid in todo_par}
            for fut in concurrent.futures.as_completed(futs):
                cid = futs[fut]
                results[cid] = fut.result()
    if 10 in todo:
        results[10] = _safe_run_case(10)

    # Build summary scorecard
    scorecard = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "cases": {f"case{cid:02d}": {"status": results[cid].get("status"), "title": results[cid].get("title"), "n_atoms": results[cid].get("n_atoms"), "metrics": results[cid].get("metrics"), "error": results[cid].get("error")} for cid in sorted(results)},
    }
    (_OUT_DIR / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    final_dir = _SCRIPT_DIR / "final_v050"
    if final_dir.exists():
        (final_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(f"\n=== ALL 10 CASES FINISHED IN {scorecard['total_wall_s']:.1f}s ===", flush=True)
    for cid in sorted(results):
        r = results[cid]
        if r.get("status") != "ok":
            print(f"  Case {cid:02d}: ERROR -> {r.get('error')}")
            continue
        m = r["metrics"]
        l1_key = next((k for k in m if k.startswith("L1_edac")), None)
        l2_key = next((k for k in m if k.startswith("L2_taris_vs_edac")), None)
        l1_s = f"{l1_key}: R_P={m[l1_key]['pendry_rp']:.2e}" if l1_key and isinstance(m[l1_key], dict) else ""
        l2_s = f"{l2_key}: R_P={m[l2_key]['pendry_rp']:.3f}, r={m[l2_key]['pearson_r']:.3f}" if l2_key and isinstance(m[l2_key], dict) else ""
        print(f"  Case {cid:02d} ({r['n_atoms']:3d} at) | {r['title']:42s} | {l1_s} | {l2_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
