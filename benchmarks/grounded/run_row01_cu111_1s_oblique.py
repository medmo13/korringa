#!/usr/bin/env python3
"""Debug/Benchmark Row #1: Cu(111) 1s at Ek = 150 eV with Polar + Azimuthal scans
and oblique linear light polarization (theta_p = 45 deg, phi_p = 30 deg).

Includes full component-by-component swap decomposition inside korringa using
T-matrix, radial dipole integrals, and wavevector k from:
  - Taris v0.2.0 (bundled)
  - EDAC (compiled fresh from KORRINGA_SPEC_CODES_ROOT)
  - MsSpec/Phagen (fresh from KORRINGA_SPEC_CODES_ROOT)
  - FEFF6L (compiled fresh from KORRINGA_SPEC_CODES_ROOT)

Strictly debug/grounding output (NOT part of any manuscript).
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import csv
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_TESTS_DIR = _REPO_ROOT / "tests"
_OUT_DIR = _SCRIPT_DIR / "row01_cu111_1s_oblique"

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

# Shared physics parameters for Row #1
_RADIUS_A = 4.5
_CORE_LEVEL = "1s"
_KE_EV = 150.0
_L_MAX = 6
_POL_THETA_DEG = 45.0
_POL_PHI_DEG = 30.0
_MSSPEC_THLUM_DEG = 45.0   # phddif_mi.f: DIRPOL=(cos th cos ph, cos th sin ph, -sin th) -> -eps(45, 30)
_MSSPEC_PHILUM_DEG = -150.0

_TH_POLAR = np.arange(0.0, 69.0, 4.0, dtype=np.float64)
_PH_POLAR = np.zeros_like(_TH_POLAR)
_PH_AZIM = np.arange(0.0, 355.0, 10.0, dtype=np.float64)
_TH_AZIM = np.full_like(_PH_AZIM, 45.0, dtype=np.float64)


def _chi(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    m = float(np.mean(a))
    return (a - m) / m if abs(m) > 1e-30 else np.zeros_like(a)


def _compare(x: np.ndarray, a: np.ndarray, b: np.ndarray, vi: float = 4.0) -> Dict[str, float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    rp = float(metrics.pendry_r_factor(x, a, b, vi=vi))
    ca, cb = _chi(a), _chi(b)
    den = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    r = float(np.dot(ca, cb) / den) if den > 0.0 else 1.0
    rmse = float(np.sqrt(np.mean((ca - cb) ** 2)))
    max_norm = float(np.max(np.abs(a / np.mean(a) - b / np.mean(b))))
    return {"pendry_rp": rp, "pearson_r": r, "rmse_chi": rmse, "max_norm_diff": max_norm}


def _run_edac_oblique(
    cluster: kp.Cluster,
    scan: str,
    ke_eV: float,
    imfp_A: float,
    work_dir: Path,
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
        f"temperature 0.00 {float(em_sp.debye_temp_K):.2f}",
        f"imfp inline 1 l(A) {float(imfp_A):.6f}",
        "muffin-tin",
        f"emission energy E(eV) {float(ke_eV):.4f} {float(ke_eV):.4f} 1",
    ])
    if scan == "polar":
        lines.extend([
            f"emission angle theta {float(_TH_POLAR[0]):.4f} {float(_TH_POLAR[-1]):.4f} {_TH_POLAR.size}",
            "emission angle phi 0.0000 0.0000 1",
        ])
        expected_n = _TH_POLAR.size
    else:
        lines.extend([
            f"emission angle theta {float(_TH_AZIM[0]):.4f} {float(_TH_AZIM[0]):.4f} 1",
            f"emission angle phi {float(_PH_AZIM[0]):.4f} {float(_PH_AZIM[-1]):.4f} {_PH_AZIM.size}",
        ])
        expected_n = _PH_AZIM.size
    lines.extend([
        "iteration exact",
        "orders 1 1",
        "emission angle window 0",
        "fixed cluster",
        f"polarization direction {_POL_THETA_DEG:.4f} {_POL_PHI_DEG:.4f}",
        f"scan pd {out_file.name}",
        "end",
    ])
    in_file = work_dir / f"edac_{scan}.ms"
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run([str(_EDAC_BIN), in_file.name], cwd=str(work_dir), capture_output=True, text=True, check=False)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"EDAC ({scan}) failed rc={proc.returncode}: {proc.stderr or proc.stdout}")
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
        raise RuntimeError(f"EDAC ({scan}) invalid shape={arr.shape}, expected {expected_n}")
    return arr, wall_ms


_MSSPEC_WORKER = """
import json, resource, shutil, sys, time
try:
    _soft, _hard = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (_hard, _hard))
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
calc = MSSPEC(spectroscopy="PED", algorithm="inversion", polarization="linear_qOz", folder=cfg["folder"], txt=None)
calc.set_atoms(atoms)
calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg["v0_eV"]))
calc.tmatrix_parameters.set_parameter("exchange_correlation", "hedin_lundqvist_complex")
calc.tmatrix_parameters.set_parameter("lmax_mode", "imposed")
calc.tmatrix_parameters.set_parameter("lmaxt", int(cfg["l_max"]))
calc.calculation_parameters.set_parameter("vibrational_damping", None)
calc.calculation_parameters.set_parameter("mean_free_path", float(cfg["imfp_A"]))
calc.source_parameters.set_parameter("theta", float(cfg["thlum"]))
calc.source_parameters.set_parameter("phi", float(cfg["philum"]))
calc.spec_parameters.set_parameter("ped_imod", 0)
t0 = time.perf_counter()
if cfg["scan"] == "polar":
    data = calc.get_theta_scan(
        level=cfg["core_level"],
        kinetic_energy=float(cfg["ke_eV"]),
        theta=np.asarray(cfg["theta_deg"], dtype=float),
        phi=0.0,
    )
else:
    data = calc.get_phi_scan(
        level=cfg["core_level"],
        kinetic_energy=float(cfg["ke_eV"]),
        theta=float(cfg["theta_fixed"]),
        phi=np.asarray(cfg["phi_deg"], dtype=float),
    )
wall_ms = (time.perf_counter() - t0) * 1000.0
dset = data.get_last_dset()
np.savez(cfg["out_npz"], intensity=np.asarray(dset.cross_section, dtype=float), wall_ms=np.array([wall_ms]))
"""


def _run_msspec_oblique(
    cluster: kp.Cluster,
    scan: str,
    ke_eV: float,
    imfp_A: float,
    run_dir: Path,
) -> Tuple[np.ndarray, Dict[str, Any], float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_npz = run_dir / "ms_out.npz"
    cfg = {
        "msspec_src": str(_MSSPEC_SRC),
        "symbols": list(cluster.symbols),
        "positions": np.asarray(cluster.positions, dtype=np.float64).tolist(),
        "emitter_index": int(cluster.emitter_index),
        "folder": str(run_dir / "work"),
        "v0_eV": float(cluster.V0_eV),
        "l_max": int(cluster.l_max),
        "imfp_A": float(imfp_A),
        "core_level": _CORE_LEVEL,
        "ke_eV": float(ke_eV),
        "scan": scan,
        "theta_deg": _TH_POLAR.tolist(),
        "theta_fixed": float(_TH_AZIM[0]),
        "phi_deg": _PH_AZIM.tolist(),
        "thlum": _MSSPEC_THLUM_DEG,
        "philum": _MSSPEC_PHILUM_DEG,
        "out_npz": str(out_npz),
    }
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(run_dir / "mpl"))
    proc = subprocess.run(
        [sys.executable, "-c", _MSSPEC_WORKER, json.dumps(cfg)],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0 or not out_npz.exists():
        raise RuntimeError(f"MsSpec ({scan}) failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}")
    npz = np.load(out_npz)
    inten = np.asarray(npz["intensity"], dtype=np.float64).ravel()
    wall_ms = float(npz["wall_ms"][0])
    tl_path = run_dir / "work" / "output" / "tmatrix.tl"
    rad_path = run_dir / "work" / "output" / "tmatrix.rad"
    ph_pt = io_legacy.load_phagen_scattering_inputs(
        tl_path=tl_path,
        rad_path=rad_path if rad_path.exists() else None,
        energies_ext_eV=[float(ke_eV)],
        cluster=cluster,
        v0_eV=cluster.V0_eV,
        imfp_A=imfp_A,
        l_max=int(cluster.l_max),
        per_atom=True,
    )
    return inten, ph_pt, wall_ms


def _run_feff6l_k_edge(cluster: kp.Cluster, run_dir: Path) -> Tuple[Path, Path, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cluster.emitter_index)
    ex, ey, ez = cluster.positions[em_idx]
    lines = [
        "TITLE Cu(111) 1s Row01",
        "HOLE 1 1.0",
        "PRINT 2 0 0 0",
        "CONTROL 1 0 0 0",
        "POTENTIALS",
        "  0  29  Cu",
        "  1  29  Cu",
        "ATOMS",
    ]
    for i in range(cluster.n_atoms):
        rx, ry, rz = cluster.positions[i] - np.array([ex, ey, ez])
        ipot = 0 if i == em_idx else 1
        lines.append(f"  {rx:10.6f}  {ry:10.6f}  {rz:10.6f}  {ipot}  Cu")
    lines.append("END")
    (run_dir / "feff.inp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run([str(_FEFF6L_BIN)], cwd=str(run_dir), capture_output=True, text=True, check=False)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    p0 = run_dir / "phase00.dat"
    p1 = run_dir / "phase01.dat"
    if proc.returncode != 0 or not p0.exists() or not p1.exists():
        raise RuntimeError(f"FEFF6L failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
    return p0, p1, wall_ms


def _run_korringa(
    cluster: kp.Cluster,
    pt: Dict[str, Any],
    imfp_A: float,
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    *,
    method: str = "dense_lu",
    snell_jacobian: bool = False,
) -> Tuple[np.ndarray, float]:
    pot = kp.PotentialConfig(l_max=_L_MAX, imfp_override_A=imfp_A, thermal_model="static", include_zpm=False, device="cpu")
    prop = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
    formulation = "reciprocity" if "pcocr" in method else "forward"
    solv = kp.SolverConfig(formulation=formulation, method=method, precision="fp64", tol=1e-11, thermal_tmatrix=False, device="cpu")
    post = kp.PostConfig(
        pol_mode="fixed_linear",
        pol_theta_deg=_POL_THETA_DEG,
        pol_phi_deg=_POL_PHI_DEG,
        fixed_crystal=True,
        apply_snell_jacobian=snell_jacobian,
        device="cpu",
    )
    t0 = time.perf_counter()
    res = kp.Simulation(
        cluster,
        external_phases=pt,
        potential_config=pot,
        propagator_config=prop,
        solver_config=solv,
        post_config=post,
    ).run([_KE_EV], theta_deg, phi_deg)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return np.asarray(res.intensity, dtype=np.float64).ravel(), wall_ms


def _plot_row01(
    out_png: Path,
    pol_curves: Dict[str, np.ndarray],
    az_curves: Dict[str, np.ndarray],
    pol_metrics: Dict[str, Dict[str, float]],
    az_metrics: Dict[str, Dict[str, float]],
    n_atoms: int,
    imfp_A: float,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.6,
        "lines.linewidth": 1.8,
        "figure.dpi": 160,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), constrained_layout=True)

    # (a) Layer-1 Polar
    ax = axes[0, 0]
    ax.plot(_TH_POLAR, _chi(pol_curves["edac_exact"]), color="#2ca02c", lw=2.8, alpha=0.85, label="EDAC exact (ref)")
    ax.plot(_TH_POLAR, _chi(pol_curves["k_edac_snell"]), color="#1f77b4", ls="--", marker="o", ms=3.5,
            label=f"korringa [EDAC t+R+k, Snell] (R_P={pol_metrics['k_edac_vs_edac']['pendry_rp']:.1e})")
    ax.plot(_TH_POLAR, _chi(pol_curves["msspec_mi"]), color="#ff7f0e", lw=2.2, alpha=0.8, label="MsSpec MI (ref)")
    ax.plot(_TH_POLAR, _chi(pol_curves["k_phagen"]), color="#9467bd", ls=":", marker="x", ms=4.2,
            label=f"korringa [Phagen t+R+k] (R_P={pol_metrics['k_phagen_vs_ms']['pendry_rp']:.1e})")
    ax.set_xlabel("Polar angle θ (°)")
    ax.set_ylabel("χ(θ)")
    ax.set_title("(a) Layer 1: Polar Scan (θ_p=45°, φ_p=30°)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, loc="best")

    # (b) Layer-1 Azimuthal
    ax = axes[0, 1]
    ax.plot(_PH_AZIM, _chi(az_curves["edac_exact"]), color="#2ca02c", lw=2.8, alpha=0.85, label="EDAC exact (ref)")
    ax.plot(_PH_AZIM, _chi(az_curves["k_edac_snell"]), color="#1f77b4", ls="--", marker="o", ms=3.0,
            label=f"korringa [EDAC t+R+k, Snell] (R_P={az_metrics['k_edac_vs_edac']['pendry_rp']:.1e})")
    ax.plot(_PH_AZIM, _chi(az_curves["msspec_mi"]), color="#ff7f0e", lw=2.2, alpha=0.8, label="MsSpec MI (ref)")
    ax.plot(_PH_AZIM, _chi(az_curves["k_phagen"]), color="#9467bd", ls=":", marker="x", ms=3.8,
            label=f"korringa [Phagen t+R+k] (R_P={az_metrics['k_phagen_vs_ms']['pendry_rp']:.1e})")
    ax.set_xlabel("Azimuthal angle φ (°) at θ=45°")
    ax.set_ylabel("χ(φ)")
    ax.set_title("(b) Layer 1: Azimuthal Scan (θ_p=45°, φ_p=30°)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, loc="best")

    # (c) Layer-2 + Component Swap Polar
    ax = axes[1, 0]
    ax.plot(_TH_POLAR, _chi(pol_curves["k_taris_pcocr"]), color="#1f77b4", lw=2.2, marker="o", ms=3.5, label="korringa + Taris v0.2.0")
    ax.plot(_TH_POLAR, _chi(pol_curves["k_feff_t_taris_k"]), color="#d62728", ls=":", lw=2.1, marker="d", ms=3.5,
            label=f"korringa [FEFF6L t_l + Taris k] (vs Taris R_P={pol_metrics['feff_t_vs_taris']['pendry_rp']:.3f})")
    ax.plot(_TH_POLAR, _chi(pol_curves["edac_exact"]), color="#2ca02c", ls="-.", lw=1.9,
            label=f"EDAC internal (vs Taris R_P={pol_metrics['taris_vs_edac']['pendry_rp']:.3f}, r={pol_metrics['taris_vs_edac']['pearson_r']:.3f})")
    ax.plot(_TH_POLAR, _chi(pol_curves["msspec_mi"]), color="#ff7f0e", ls="--", lw=1.9,
            label=f"MsSpec + Phagen (vs Taris R_P={pol_metrics['taris_vs_ms']['pendry_rp']:.3f}, r={pol_metrics['taris_vs_ms']['pearson_r']:.3f})")
    ax.set_xlabel("Polar angle θ (°)")
    ax.set_ylabel("χ(θ)")
    ax.set_title("(c) Layer 2 & T-Matrix Swap: Polar Scan")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, loc="best")

    # (d) Layer-2 + Component Swap Azimuthal
    ax = axes[1, 1]
    ax.plot(_PH_AZIM, _chi(az_curves["k_taris_pcocr"]), color="#1f77b4", lw=2.2, marker="o", ms=3.0, label="korringa + Taris v0.2.0")
    ax.plot(_PH_AZIM, _chi(az_curves["k_feff_t_taris_k"]), color="#d62728", ls=":", lw=2.1, marker="d", ms=3.0,
            label=f"korringa [FEFF6L t_l + Taris k] (vs Taris R_P={az_metrics['feff_t_vs_taris']['pendry_rp']:.3f})")
    ax.plot(_PH_AZIM, _chi(az_curves["edac_exact"]), color="#2ca02c", ls="-.", lw=1.9,
            label=f"EDAC internal (vs Taris R_P={az_metrics['taris_vs_edac']['pendry_rp']:.3f}, r={az_metrics['taris_vs_edac']['pearson_r']:.3f})")
    ax.plot(_PH_AZIM, _chi(az_curves["msspec_mi"]), color="#ff7f0e", ls="--", lw=1.9,
            label=f"MsSpec + Phagen (vs Taris R_P={az_metrics['taris_vs_ms']['pendry_rp']:.3f}, r={az_metrics['taris_vs_ms']['pearson_r']:.3f})")
    ax.set_xlabel("Azimuthal angle φ (°) at θ=45°")
    ax.set_ylabel("χ(φ)")
    ax.set_title("(d) Layer 2 & T-Matrix Swap: Azimuthal Scan")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, loc="best")

    fig.suptitle(
        f"Row #1 (Debug Grounding) — Cu(111) 1s, E_k = {_KE_EV:.0f} eV, {n_atoms} atoms (r={_RADIUS_A} Å), "
        f"l_max={_L_MAX}, V_0=10.5 eV, IMFP={imfp_A:.2f} Å, Oblique Linear ε̂(θ_p=45°, φ_p=30°)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    cl = kp.cu_111(radius=_RADIUS_A, core_level=_CORE_LEVEL, emitter_depth_layers=1, l_max=_L_MAX, temperature_K=0.0)
    imfp_A = float(tpp2m_imfp_A(_KE_EV, material="Cu"))
    print(f"[Row01] Cu(111) 1s | n_atoms={cl.n_atoms} | Ek={_KE_EV} eV | V0={cl.V0_eV} eV | IMFP={imfp_A:.4f} A | pol=(45, 30) deg")

    with tempfile.TemporaryDirectory(prefix="korringa_row01_") as tmp_s:
        tmp = Path(tmp_s)

        # 1. Peer references (fresh)
        print("[Row01] Running fresh EDAC (polar + azimuthal)...")
        ed_pol, ed_pol_ms = _run_edac_oblique(cl, "polar", _KE_EV, imfp_A, tmp / "ed_pol")
        ed_az, ed_az_ms = _run_edac_oblique(cl, "azim", _KE_EV, imfp_A, tmp / "ed_az")
        ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, _KE_EV, imfp_A, tmp / "ed_pt")
        print(f"        EDAC done (polar={ed_pol_ms:.0f} ms, azim={ed_az_ms:.0f} ms)")

        print("[Row01] Running fresh MsSpec + Phagen (polar + azimuthal)...")
        ms_pol, ph_pt, ms_pol_ms = _run_msspec_oblique(cl, "polar", _KE_EV, imfp_A, tmp / "ms_pol")
        ms_az, _, ms_az_ms = _run_msspec_oblique(cl, "azim", _KE_EV, imfp_A, tmp / "ms_az")
        print(f"        MsSpec done (polar={ms_pol_ms:.0f} ms, azim={ms_az_ms:.0f} ms)")

        print("[Row01] Running fresh FEFF6L (K-edge, phase00 + phase01)...")
        p0, p1, feff_ms = _run_feff6l_k_edge(cl, tmp / "feff")
        print(f"        FEFF6L done ({feff_ms:.1f} ms)")

        print("[Row01] Running bundled Taris v0.2.0...")
        t0 = time.perf_counter()
        t_res = taris.Calculator(spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=_L_MAX).calculate(
            cl.to_taris(), kinetic_energy=[_KE_EV], level=_CORE_LEVEL
        )
        taris_ms = (time.perf_counter() - t0) * 1000.0
        cl_t, taris_pt = kp.from_taris((cl, t_res), v0_eV=float(cl.V0_eV), imfp_A=imfp_A)
        print(f"        Taris done ({taris_ms:.1f} ms)")

        # Build FEFF PhaseShiftTable using our new loader!
        feff_pt = io_legacy.load_feff_scattering_inputs(
            [p0, p1],
            energies_ext_eV=[_KE_EV],
            cluster=cl,
            v0_eV=float(cl.V0_eV),
            imfp_A=imfp_A,
            l_max=_L_MAX,
            interp_mode="k_re",
            radial_source=taris_pt,
        )

        # Component swaps inside korringa using mix_scattering_inputs
        swaps = {
            "k_taris_lu": (taris_pt, "dense_lu", False),
            "k_taris_pcocr": (taris_pt, "block_pcocr_startree", False),
            "k_edac_snell": (ed_pt, "dense_lu", True),
            "k_phagen": (ph_pt, "dense_lu", False),
            "k_feff_t_taris_k": (io_legacy.mix_scattering_inputs(taris_pt, tmatrix_from=feff_pt), "dense_lu", False),
            "k_edac_t_taris_k": (io_legacy.mix_scattering_inputs(taris_pt, tmatrix_from=ed_pt), "dense_lu", False),
            "k_taris_t_edac_k": (io_legacy.mix_scattering_inputs(taris_pt, k_from=ed_pt), "dense_lu", False),
            "k_phagen_t_taris_k": (io_legacy.mix_scattering_inputs(taris_pt, tmatrix_from=ph_pt), "dense_lu", False),
            "k_feff_t_edac_k": (io_legacy.mix_scattering_inputs(ed_pt, tmatrix_from=feff_pt), "dense_lu", False),
        }

        pol_curves: Dict[str, np.ndarray] = {"edac_exact": ed_pol, "msspec_mi": ms_pol}
        az_curves: Dict[str, np.ndarray] = {"edac_exact": ed_az, "msspec_mi": ms_az}
        wall_ms: Dict[str, float] = {
            "edac_polar": ed_pol_ms,
            "edac_azim": ed_az_ms,
            "msspec_polar": ms_pol_ms,
            "msspec_azim": ms_az_ms,
            "feff6l": feff_ms,
            "taris": taris_ms,
        }
        print("[Row01] Running korringa native + all component swaps...")
        for name, (pt_s, meth, snell) in swaps.items():
            c_use = cl_t if name.startswith("k_taris_") else cl
            ip, tp = _run_korringa(c_use, pt_s, imfp_A, _TH_POLAR, _PH_POLAR, method=meth, snell_jacobian=snell)
            ia, ta = _run_korringa(c_use, pt_s, imfp_A, _TH_AZIM, _PH_AZIM, method=meth, snell_jacobian=snell)
            pol_curves[name] = ip
            az_curves[name] = ia
            wall_ms[f"{name}_polar"] = tp
            wall_ms[f"{name}_azim"] = ta

    def _compute_metrics(x: np.ndarray, c: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
        return {
            "k_pcocr_vs_lu": _compare(x, c["k_taris_pcocr"], c["k_taris_lu"]),
            "k_edac_vs_edac": _compare(x, c["k_edac_snell"], c["edac_exact"]),
            "k_phagen_vs_ms": _compare(x, c["k_phagen"], c["msspec_mi"]),
            "taris_vs_edac": _compare(x, c["k_taris_pcocr"], c["edac_exact"]),
            "taris_vs_ms": _compare(x, c["k_taris_pcocr"], c["msspec_mi"]),
            "ms_vs_edac": _compare(x, c["msspec_mi"], c["edac_exact"]),
            "feff_t_vs_taris": _compare(x, c["k_feff_t_taris_k"], c["k_taris_pcocr"]),
            "feff_t_vs_edac": _compare(x, c["k_feff_t_edac_k"], c["edac_exact"]),
            "edac_t_taris_k_vs_taris": _compare(x, c["k_edac_t_taris_k"], c["k_taris_pcocr"]),
            "taris_t_edac_k_vs_taris": _compare(x, c["k_taris_t_edac_k"], c["k_taris_pcocr"]),
            "phagen_t_taris_k_vs_taris": _compare(x, c["k_phagen_t_taris_k"], c["k_taris_pcocr"]),
        }

    pol_metrics = _compute_metrics(_TH_POLAR, pol_curves)
    az_metrics = _compute_metrics(_PH_AZIM, az_curves)

    # Save CSVs
    for tag, x_name, x_arr, cmap in [
        ("polar", "theta_deg", _TH_POLAR, pol_curves),
        ("azim", "phi_deg", _PH_AZIM, az_curves),
    ]:
        keys = list(cmap.keys())
        with (_OUT_DIR / f"curves_{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([x_name] + keys)
            for i in range(x_arr.size):
                w.writerow([f"{x_arr[i]:.2f}"] + [f"{cmap[k][i]:.10e}" for k in keys])

    manifest = {
        "row": "row01_cu111_1s_oblique",
        "purpose": "debug_and_grounding_only_not_for_manuscript",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "system": "Cu(111) 1s",
        "n_atoms": int(cl.n_atoms),
        "radius_A": _RADIUS_A,
        "ke_eV": _KE_EV,
        "V0_eV": float(cl.V0_eV),
        "imfp_A": imfp_A,
        "l_max": _L_MAX,
        "pol_theta_deg": _POL_THETA_DEG,
        "pol_phi_deg": _POL_PHI_DEG,
        "msspec_thlum_philum_deg": [_MSSPEC_THLUM_DEG, _MSSPEC_PHILUM_DEG],
        "wall_ms": wall_ms,
        "polar_metrics": pol_metrics,
        "azim_metrics": az_metrics,
    }
    (_OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    out_png = _OUT_DIR / "row01_cu111_1s_oblique.png"
    _plot_row01(out_png, pol_curves, az_curves, pol_metrics, az_metrics, cl.n_atoms, imfp_A)

    print("\n=== ROW #1 SUMMARY: Cu(111) 1s, Ek=150 eV, Oblique (45, 30) deg ===")
    for label, key in [
        ("PCOCR_StarTree vs DenseLU (Taris)", "k_pcocr_vs_lu"),
        ("L1: korringa[EDAC,Snell] vs EDAC", "k_edac_vs_edac"),
        ("L1: korringa[Phagen] vs MsSpec MI", "k_phagen_vs_ms"),
        ("L2: korringa+Taris vs EDAC int   ", "taris_vs_edac"),
        ("L2: korringa+Taris vs MsSpec+Phag", "taris_vs_ms"),
        ("L2: MsSpec+Phag vs EDAC int      ", "ms_vs_edac"),
        ("Swap: FEFF6L t_l + Taris k vs Tar", "feff_t_vs_taris"),
        ("Swap: FEFF6L t_l + EDAC k vs EDAC", "feff_t_vs_edac"),
        ("Swap: EDAC t_l + Taris k vs Taris", "edac_t_taris_k_vs_taris"),
        ("Swap: Taris t_l + EDAC k vs Taris", "taris_t_edac_k_vs_taris"),
        ("Swap: Phagen t_l + Taris k vs Tar", "phagen_t_taris_k_vs_taris"),
    ]:
        pm, am = pol_metrics[key], az_metrics[key]
        print(f"{label} | POLAR R_P={pm['pendry_rp']:.3e} r={pm['pearson_r']:.6f} | AZIM R_P={am['pendry_rp']:.3e} r={am['pearson_r']:.6f}")
    print(f"Figure: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
