#!/usr/bin/env python3
"""Calculation #1 (Strict One-by-One Grounding): Clean Cu(111) 3p at Ek = 150 eV.

Runs ONE canonical calculation side-by-side across:
  - korringa v0.5.0 (CPU DenseLU & Block_PCOCR_StarTree, plus bundled Taris v0.2.0)
  - EDAC (compiled fresh from KORRINGA_SPEC_CODES_ROOT)
  - MsSpec/Phagen (fresh MI + Phagen from KORRINGA_SPEC_CODES_ROOT)
  - FEFF6L (compiled fresh from KORRINGA_SPEC_CODES_ROOT, phase shifts & |f(theta)|)

Produces inside benchmarks/grounded/calc01_cu_150eV/:
  - manifest.json                  (full provenance, parameters, timings, R-factors, phase shifts)
  - curves.csv                     (all polar curves on identical theta grid)
  - calc01_cu_150eV_grounding.png  (3-panel comparison: phase shifts/|f|, Layer-1 matched, Layer-2 independent)

Read-only on KORRINGA_SPEC_CODES_ROOT.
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
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure korringa + bundled Taris v0.2.0 + test helpers are importable
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_TESTS_DIR = _REPO_ROOT / "tests"
_OUT_DIR = _SCRIPT_DIR / "calc01_cu_150eV"

for _p in (str(_PY_DIR), str(_TARIS_PY_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import io_legacy, metrics
from korringa.slab import tpp2m_imfp_A
import taris
import test_tier_a_parity as ttp

# Reference oracle binaries/sources (strictly read-only upstream)
_EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac"
_FEFF6L_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "feff" / "feff6l"
_MSSPEC_SRC = Path(_EXT + "000000spec_CODES/msspec/msspec_python3/src")

# Calculation #1 canonical parameters (shared across ALL codes)
_CLUSTER_RADIUS_A = 4.5
_CORE_LEVEL = "3p"
_KE_EV = 150.0
_L_MAX = 6
_TEMPERATURE_K = 0.0
_THETA_DEG = np.arange(0.0, 69.0, 4.0, dtype=np.float64)
_PHI_DEG = np.zeros_like(_THETA_DEG)
_HARTREE_EV = 27.211386245988
_RYDBERG_EV = 13.605693122994
_BOHR_A = 0.529177210903


def _chi(inten: np.ndarray) -> np.ndarray:
    """Normalized anisotropy chi(theta) = (I - <I>) / <I>."""
    arr = np.asarray(inten, dtype=np.float64).ravel()
    mean_v = float(np.mean(arr))
    if abs(mean_v) < 1e-30:
        return np.zeros_like(arr)
    return (arr - mean_v) / mean_v


def _compare(theta: np.ndarray, a: np.ndarray, b: np.ndarray, vi_eV: float = 4.0) -> Dict[str, float]:
    """Compare two polar intensity curves via Pendry R_P, Pearson r, normalized MAE, and max rel diff."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    rp = float(metrics.pendry_r_factor(theta, a, b, vi=vi_eV))
    # Pearson r on mean-subtracted curves (chi)
    ca = _chi(a)
    cb = _chi(b)
    denom = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    pear = float(np.dot(ca, cb) / denom) if denom > 0.0 else 1.0
    # Normalized I/<I> max abs diff and RMSE
    na = a / float(np.mean(a))
    nb = b / float(np.mean(b))
    max_norm_diff = float(np.max(np.abs(na - nb)))
    rmse_chi = float(np.sqrt(np.mean((ca - cb) ** 2)))
    return {
        "pendry_rp": rp,
        "pearson_r": pear,
        "max_norm_diff": max_norm_diff,
        "rmse_chi": rmse_chi,
    }


def _scattering_amplitude_from_deltas(deltas: np.ndarray, k_ang_inv: float, theta_deg: np.ndarray) -> np.ndarray:
    """Compute partial-wave scattering amplitude |f(theta)| = |(1/2ik) sum (2l+1)(exp(2i delta_l)-1) P_l(cos th)|."""
    x = np.cos(np.deg2rad(theta_deg))
    f = np.zeros(theta_deg.size, dtype=np.complex128)
    for ell in range(len(deltas)):
        pl = np.polynomial.legendre.Legendre.basis(ell)(x)
        f += (2 * ell + 1) * (np.exp(2j * deltas[ell]) - 1.0) * pl
    f /= (2j * k_ang_inv)
    return np.abs(f)


def _run_edac_internal(
    edac_bin: Path,
    cluster: kp.Cluster,
    ke_eV: float,
    theta_deg: np.ndarray,
    imfp_A: float,
    work_dir: Path,
) -> Tuple[np.ndarray, float]:
    """Run EDAC exact solver with EDAC's own internal MT potential & phase shifts."""
    work_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cluster.emitter_index)
    em_sp = cluster.species[int(cluster.species_ids[em_idx])]
    ex, ey, ez = cluster.positions[em_idx]
    lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
    for i in range(cluster.n_atoms):
        x, y, z = cluster.positions[i]
        lines.append(f"add cluster atom {cluster.symbols[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")
    out_file = work_dir / "edac_exact.out"
    lines.extend(
        [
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
            f"emission angle theta {float(theta_deg[0]):.4f} {float(theta_deg[-1]):.4f} {theta_deg.size}",
            "emission angle phi 0.0000 0.0000 1",
            "iteration exact",
            "orders 1 1",
            "emission angle window 0",
            "fixed cluster",
            "polarization direction 0.0 0.0",
            f"scan pd {out_file.name}",
            "end",
        ]
    )
    in_file = work_dir / "edac_exact.ms"
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run([str(edac_bin), in_file.name], cwd=str(work_dir), capture_output=True, text=True, check=False)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"EDAC failed rc={proc.returncode}: {proc.stderr or proc.stdout}")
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
    if arr.size != theta_deg.size or not np.all(np.isfinite(arr)):
        raise RuntimeError(f"EDAC invalid output shape={arr.shape}")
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
calc.source_parameters.set_parameter("theta", 90.0)
calc.source_parameters.set_parameter("phi", 0.0)
calc.spec_parameters.set_parameter("ped_imod", 0)
t0 = time.perf_counter()
data = calc.get_theta_scan(
    level=cfg["core_level"],
    kinetic_energy=float(cfg["ke_eV"]),
    theta=np.asarray(cfg["theta_deg"], dtype=float),
    phi=0.0,
)
wall_ms = (time.perf_counter() - t0) * 1000.0
dset = data.get_last_dset()
np.savez(cfg["out_npz"], intensity=np.asarray(dset.cross_section, dtype=float), wall_ms=np.array([wall_ms]))
"""


def _run_msspec_fresh(
    cluster: kp.Cluster,
    ke_eV: float,
    theta_deg: np.ndarray,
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
        "theta_deg": theta_deg.tolist(),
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
        raise RuntimeError(f"MsSpec MI failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}")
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


def _run_feff6l_phases(
    cluster: kp.Cluster,
    ke_eV: float,
    l_max: int,
    run_dir: Path,
) -> Dict[str, Any]:
    """Run compiled FEFF6L on the exact same Cu cluster and extract complex scatterer phase shifts."""
    run_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cluster.emitter_index)
    ex, ey, ez = cluster.positions[em_idx]
    lines = [
        "TITLE Cu(111) 3p grounding Calc01",
        "HOLE 4 1.0",  # M3 (3p3/2) core hole
        "PRINT 2 0 0 0",
        "CONTROL 1 0 0 0",
        "POTENTIALS",
        "  0  29  Cu",
        "  1  29  Cu",
        "ATOMS",
    ]
    # Shift emitter to origin for FEFF
    for i in range(cluster.n_atoms):
        rx, ry, rz = cluster.positions[i] - np.array([ex, ey, ez])
        ipot = 0 if i == em_idx else 1
        lines.append(f"  {rx:10.6f}  {ry:10.6f}  {rz:10.6f}  {ipot}  Cu")
    lines.append("END")
    (run_dir / "feff.inp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run([str(_FEFF6L_BIN)], cwd=str(run_dir), capture_output=True, text=True, check=False)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not (run_dir / "phase01.dat").exists():
        raise RuntimeError(f"FEFF6L failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")

    # Parse phase01.dat (scatterer complex phase shifts)
    txt = (run_dir / "phase01.dat").read_text(encoding="utf-8").splitlines()
    # Header has Mu, kf, Vint
    vint_ev = None
    mu_ev = None
    for ln in txt[:8]:
        if "Vint=" in ln:
            toks = ln.replace("=", " ").split()
            for j, tk in enumerate(toks):
                if tk == "Vint":
                    vint_ev = float(toks[j + 1])
                elif tk == "Mu":
                    mu_ev = float(toks[j + 1])
    # Find 'unique pot, lmax, ne' line
    hdr_idx = None
    for idx, ln in enumerate(txt):
        if "unique pot" in ln:
            hdr_idx = idx
            break
    assert hdr_idx is not None
    toks_hdr = txt[hdr_idx].split()
    ne = int(toks_hdr[2])
    energies_ev = []
    re_p = []
    im_p = []
    deltas_all = []
    cur = hdr_idx + 1
    while cur < len(txt) and len(energies_ev) < ne:
        if "energy" in txt[cur] and "eref" in txt[cur]:
            cur += 1
            vals = txt[cur].split()
            e_ry = float(vals[1])
            energies_ev.append(e_ry * _RYDBERG_EV)
            re_p.append(float(vals[4]) / _BOHR_A)
            im_p.append(float(vals[5]) / _BOHR_A)
            cur += 1
            # Read float tokens until next 'ie' header or EOF
            ph_floats: List[float] = []
            while cur < len(txt) and "energy" not in txt[cur]:
                ph_floats.extend(float(x) for x in txt[cur].split())
                cur += 1
            ph_c = [complex(ph_floats[2 * l], ph_floats[2 * l + 1]) for l in range(min(l_max + 1, len(ph_floats) // 2))]
            deltas_all.append(ph_c)
        else:
            cur += 1

    energies_ev_arr = np.asarray(energies_ev, dtype=np.float64)
    # In FEFF6L phase01.dat, 'energy' is relative to Ef (Mu).
    # For photoemission at Ek = 150 eV above vacuum, internal E_int = Ek + V0_eV (vs Vint).
    # Compare on E_int above muffin-tin zero: E_above_Vint = E_feff + (Mu - Vint).
    e_above_vint = energies_ev_arr + (float(mu_ev or 0.0) - float(vint_ev or 0.0))
    target_e_int = ke_eV + float(cluster.V0_eV)
    # Also evaluate at exact matching Re(k)
    k_feff = np.asarray(re_p, dtype=np.float64)
    target_k = math.sqrt(max(target_e_int, 1e-6) / (_HARTREE_EV * 0.5)) / _BOHR_A
    deltas_arr = np.asarray(deltas_all, dtype=np.complex128)
    delta_interp_e = np.array(
        [
            np.interp(target_e_int, e_above_vint, deltas_arr[:, l].real)
            + 1j * np.interp(target_e_int, e_above_vint, deltas_arr[:, l].imag)
            for l in range(l_max + 1)
        ],
        dtype=np.complex128,
    )
    delta_interp_k = np.array(
        [
            np.interp(target_k, k_feff, deltas_arr[:, l].real)
            + 1j * np.interp(target_k, k_feff, deltas_arr[:, l].imag)
            for l in range(l_max + 1)
        ],
        dtype=np.complex128,
    )
    k_im_at_target = float(np.interp(target_k, k_feff, np.asarray(im_p, dtype=np.float64)))
    return {
        "wall_ms": wall_ms,
        "vint_eV": vint_ev,
        "mu_eV": mu_ev,
        "e_above_vint_min_eV": float(e_above_vint.min()),
        "e_above_vint_max_eV": float(e_above_vint.max()),
        "target_e_int_eV": target_e_int,
        "target_k_ang_inv": target_k,
        "k_im_ang_inv": k_im_at_target,
        "delta_l_by_e_int": delta_interp_e,
        "delta_l_by_k": delta_interp_k,
    }


def _plot_grounding(
    out_png: Path,
    theta_deg: np.ndarray,
    deltas: Dict[str, np.ndarray],
    f_amps: Dict[str, np.ndarray],
    layer1_curves: Dict[str, np.ndarray],
    layer1_metrics: Dict[str, Dict[str, float]],
    layer2_curves: Dict[str, np.ndarray],
    layer2_metrics: Dict[str, Dict[str, float]],
    meta: Dict[str, Any],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.8,
        "figure.dpi": 160,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)

    # Panel (a): Scattering amplitude |f(theta)| (and inset/annotation of phase shift Re(delta_l))
    ax = axes[0]
    f_styles = [
        ("Taris (korringa)", "#1f77b4", "-", "o", 4),
        ("Phagen (MsSpec)", "#ff7f0e", "--", "s", 4),
        ("EDAC (internal)", "#2ca02c", "-.", "^", 4),
        ("FEFF6L (H-L)", "#d62728", ":", "d", 4),
    ]
    th_f = np.linspace(0.0, 180.0, 181)
    for label, col, ls, mk, ms in f_styles:
        if label in f_amps:
            ax.plot(th_f, f_amps[label], color=col, linestyle=ls, label=label)
    ax.set_xlabel("Scattering angle θ (°)")
    ax.set_ylabel("|f(θ)| (Å)")
    ax.set_title("(a) Cu Scatterer |f(θ)| at E_int = 160.5 eV")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, loc="upper right")
    # Small inset bar chart for Re(delta_l) l=0..6
    inset = ax.inset_axes([0.36, 0.36, 0.58, 0.35])
    ells = np.arange(_L_MAX + 1)
    width = 0.2
    for idx, (label, col, _ls, _mk, _ms) in enumerate(f_styles):
        if label in deltas:
            inset.bar(ells + (idx - 1.5) * width, np.real(deltas[label]), width=width, color=col, alpha=0.9)
    inset.set_xticks(ells)
    inset.set_title("Re(δ_ℓ) [rad]", fontsize=8)
    inset.tick_params(labelsize=7)
    inset.grid(True, axis="y", alpha=0.3)

    # Panel (b): Layer-1 Matched-Input Polar PED chi(theta)
    ax = axes[1]
    ax.plot(theta_deg, _chi(layer1_curves["MsSpec (MI)"]), color="#ff7f0e", lw=2.8, alpha=0.85, label="MsSpec MI (ref)")
    ax.plot(theta_deg, _chi(layer1_curves["korringa DenseLU [Phagen]"]), color="#1f77b4", ls="--", lw=1.8, marker="o", ms=3.5,
            label=f"korringa DenseLU (R_P={layer1_metrics['k_lu_vs_ms']['pendry_rp']:.1e})")
    ax.plot(theta_deg, _chi(layer1_curves["korringa Block_PCOCR_StarTree [Phagen]"]), color="#9467bd", ls=":", lw=1.9, marker="x", ms=4.5,
            label=f"Block_PCOCR_StarTree (R_P={layer1_metrics['k_pcocr_vs_ms']['pendry_rp']:.1e})")
    ax.plot(theta_deg, _chi(layer1_curves["EDAC exact [Snell-matched]"]), color="#2ca02c", ls="-.", lw=1.8,
            label=f"EDAC exact (vs k_EDAC R_P={layer1_metrics['k_lu_vs_edac_snell']['pendry_rp']:.1e})")
    ax.set_xlabel("Polar emission angle θ (°)")
    ax.set_ylabel("χ(θ) = (I − ⟨I⟩) / ⟨I⟩")
    ax.set_title("(b) Layer 1: Matched-Input Propagator Parity")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, fontsize=7.6, loc="best")

    # Panel (c): Layer-2 Independent Peer Polar PED chi(theta)
    ax = axes[2]
    ax.plot(theta_deg, _chi(layer2_curves["korringa + Taris v0.2.0"]), color="#1f77b4", lw=2.2, marker="o", ms=3.8,
            label="korringa + Taris (Block_PCOCR)")
    ax.plot(theta_deg, _chi(layer2_curves["MsSpec + Phagen (H-L)"]), color="#ff7f0e", lw=2.0, ls="--", marker="s", ms=3.5,
            label=f"MsSpec + Phagen (R_P={layer2_metrics['taris_vs_msspec']['pendry_rp']:.3f}, r={layer2_metrics['taris_vs_msspec']['pearson_r']:.3f})")
    ax.plot(theta_deg, _chi(layer2_curves["EDAC (internal MT)"]), color="#2ca02c", lw=2.0, ls="-.", marker="^", ms=3.5,
            label=f"EDAC internal (R_P={layer2_metrics['taris_vs_edac']['pendry_rp']:.3f}, r={layer2_metrics['taris_vs_edac']['pearson_r']:.3f})")
    ax.set_xlabel("Polar emission angle θ (°)")
    ax.set_ylabel("χ(θ) = (I − ⟨I⟩) / ⟨I⟩")
    ax.set_title("(c) Layer 2: Independent Peer Codes")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, fontsize=7.8, loc="best")
    ax.annotate(
        "Phagen R+/R−\n180° sign flip",
        xy=(0.0, _chi(layer2_curves["MsSpec + Phagen (H-L)"])[0]),
        xytext=(10.0, -0.68),
        fontsize=7.3,
        color="#c05a00",
        arrowprops=dict(arrowstyle="->", color="#c05a00", lw=1.0),
    )

    fig.suptitle(
        f"Calculation #1 — Clean Cu(111) 3p, E_k = {meta['ke_eV']:.0f} eV, "
        f"{meta['n_atoms']} atoms (r={meta['radius_A']} Å), l_max={meta['l_max']}, "
        f"V_0={meta['V0_eV']} eV, IMFP={meta['imfp_A']:.2f} Å, T=0 K",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    cl = kp.cu_111(radius=_CLUSTER_RADIUS_A, core_level=_CORE_LEVEL, emitter_depth_layers=1, l_max=_L_MAX, temperature_K=_TEMPERATURE_K)
    imfp_A = float(tpp2m_imfp_A(_KE_EV, material="Cu"))
    e_int_ev = _KE_EV + float(cl.V0_eV)
    k_re_ang = math.sqrt(e_int_ev / (_HARTREE_EV * 0.5)) / _BOHR_A
    k_im_ang = 1.0 / (2.0 * imfp_A)

    print(f"[Calc01] Cu(111) {_CORE_LEVEL} | n_atoms={cl.n_atoms} | Ek={_KE_EV} eV | E_int={e_int_ev} eV | V0={cl.V0_eV} eV | IMFP={imfp_A:.4f} A | l_max={_L_MAX}")

    with tempfile.TemporaryDirectory(prefix="korringa_calc01_") as tmp_s:
        tmp = Path(tmp_s)

        # 1. Fresh MsSpec + Phagen (Layer-2 independent + shared Phagen inputs for Layer-1)
        print("[Calc01] Running fresh MsSpec + Phagen (hedin_lundqvist_complex, MI)...")
        ms_int, ph_pt, ms_wall_ms = _run_msspec_fresh(cl, _KE_EV, _THETA_DEG, imfp_A, tmp / "msspec")
        print(f"         done in {ms_wall_ms:.1f} ms")

        # 2. Fresh EDAC (Layer-2 internal + Layer-1 extracted MT phases)
        print("[Calc01] Running fresh EDAC (internal MT + exact)...")
        ed_int_internal, ed_wall_ms = _run_edac_internal(_EDAC_BIN, cl, _KE_EV, _THETA_DEG, imfp_A, tmp / "edac_internal")
        ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, _KE_EV, imfp_A, tmp / "edac_pt")
        print(f"         done in {ed_wall_ms:.1f} ms")

        # 3. Fresh FEFF6L (complex scatterer phase shifts & |f(theta)|)
        print("[Calc01] Running fresh FEFF6L (M3 3p hole, H-L exch)...")
        feff_res = _run_feff6l_phases(cl, _KE_EV, _L_MAX, tmp / "feff6l")
        print(f"         done in {feff_res['wall_ms']:.1f} ms (Vint={feff_res['vint_eV']} eV, Mu={feff_res['mu_eV']} eV)")

        # 4. Bundled Taris v0.2.0 (Layer-2 independent korringa + Taris)
        print("[Calc01] Running bundled Taris v0.2.0 (xc=hl, relativity=sr, lmax=6)...")
        t0 = time.perf_counter()
        t_calc = taris.Calculator(spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=_L_MAX)
        t_res = t_calc.calculate(
            cl.to_taris(),
            kinetic_energy=[_KE_EV],
            level=_CORE_LEVEL,
        )
        taris_wall_ms = (time.perf_counter() - t0) * 1000.0
        taris_native_v0 = float(np.asarray(t_res.tmatrix.v0_snell_ev).ravel()[0])
        cl_t, pt_t = kp.from_taris((cl, t_res), v0_eV=float(cl.V0_eV), imfp_A=imfp_A)
        print(f"         done in {taris_wall_ms:.1f} ms (taris v{taris.__version__}, native v0_snell={taris_native_v0:.3f} eV -> aligned to {cl.V0_eV:.1f} eV)")

        # Record exact radial dipole ratios (R_plus / R_minus) for transparency
        dipole_ratios: Dict[str, Dict[str, float]] = {}
        for _dname, _dpt in [("Taris (korringa)", pt_t), ("Phagen (MsSpec)", ph_pt), ("EDAC (internal)", ed_pt)]:
            _rm = complex(_dpt["radial_dipole_minus"][0])
            _rp = complex(_dpt["radial_dipole_plus"][0])
            _rat = _rp / _rm if abs(_rm) > 0.0 else complex(float("nan"), float("nan"))
            dipole_ratios[_dname] = {
                "abs_ratio": float(abs(_rat)),
                "phase_deg": float(np.angle(_rat, deg=True)),
                "rm_re": float(_rm.real),
                "rm_im": float(_rm.imag),
                "rp_re": float(_rp.real),
                "rp_im": float(_rp.imag),
            }

        # Direct-wave (IMFP = 0.3 A) Cooper-Zare orientation check
        _th_dir = np.array([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
        _ph_dir = np.zeros_like(_th_dir)
        _ed0, _ = _run_edac_internal(_EDAC_BIN, cl, _KE_EV, _th_dir, 0.3, tmp / "ed_dir")
        _ms0, _ph0, _ = _run_msspec_fresh(cl, _KE_EV, _th_dir, 0.3, tmp / "ms_dir")
        _cl_td, _pt_td = kp.from_taris((cl, t_res), v0_eV=float(cl.V0_eV), imfp_A=0.3)
        _pot_dir = kp.PotentialConfig(l_max=_L_MAX, imfp_override_A=0.3, thermal_model="static", include_zpm=False, device="cpu")
        _prop_dir = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
        _solv_dir = kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu")
        _post_dir = kp.PostConfig(apply_snell_jacobian=False, device="cpu")
        _kt0 = kp.Simulation(cl_t, external_phases=_pt_td, potential_config=_pot_dir, propagator_config=_prop_dir, solver_config=_solv_dir, post_config=_post_dir).run([_KE_EV], _th_dir, _ph_dir).intensity.ravel()
        _kp0 = kp.Simulation(cl, external_phases=_ph0, potential_config=_pot_dir, propagator_config=_prop_dir, solver_config=_solv_dir, post_config=_post_dir).run([_KE_EV], _th_dir, _ph_dir).intensity.ravel()
        direct_wave_norm = {
            "theta_deg": _th_dir.tolist(),
            "EDAC_internal": (_ed0 / _ed0[0]).tolist(),
            "korringa_Taris": (_kt0 / _kt0[0]).tolist(),
            "MsSpec_Phagen": (_ms0 / _ms0[0]).tolist(),
            "korringa_Phagen": (_kp0 / _kp0[0]).tolist(),
        }

        # Common korringa configs (CPU FP64, strictly identical parameters)
        pot_cpu = kp.PotentialConfig(l_max=_L_MAX, imfp_override_A=imfp_A, thermal_model="static", include_zpm=False, device="cpu")
        prop_cpu = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
        solv_lu = kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu")
        solv_pcocr = kp.SolverConfig(formulation="reciprocity", method="block_pcocr_startree", precision="fp64", tol=1e-11, thermal_tmatrix=False, device="cpu")
        post_raw = kp.PostConfig(apply_snell_jacobian=False, device="cpu")
        post_snell = kp.PostConfig(apply_snell_jacobian=True, device="cpu")

        # 5. Layer-1 Matched-Input korringa runs (Phagen inputs + EDAC inputs)
        print("[Calc01] Running Layer-1 korringa DenseLU & Block_PCOCR_StarTree on shared Phagen and EDAC inputs...")
        t0 = time.perf_counter()
        r_k_ph_lu = kp.Simulation(cl, external_phases=ph_pt, potential_config=pot_cpu, propagator_config=prop_cpu, solver_config=solv_lu, post_config=post_raw).run([_KE_EV], _THETA_DEG, _PHI_DEG)
        k_ph_lu_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        r_k_ph_pcocr = kp.Simulation(cl, external_phases=ph_pt, potential_config=pot_cpu, propagator_config=prop_cpu, solver_config=solv_pcocr, post_config=post_raw).run([_KE_EV], _THETA_DEG, _PHI_DEG)
        k_ph_pcocr_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        r_k_ed_lu = kp.Simulation(cl, external_phases=ed_pt, potential_config=pot_cpu, propagator_config=prop_cpu, solver_config=solv_lu, post_config=post_snell).run([_KE_EV], _THETA_DEG, _PHI_DEG)
        k_ed_lu_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        r_k_ed_pcocr = kp.Simulation(cl, external_phases=ed_pt, potential_config=pot_cpu, propagator_config=prop_cpu, solver_config=solv_pcocr, post_config=post_snell).run([_KE_EV], _THETA_DEG, _PHI_DEG)
        k_ed_pcocr_ms = (time.perf_counter() - t0) * 1000.0

        # 6. Layer-2 Independent korringa + Taris v0.2.0
        print("[Calc01] Running Layer-2 korringa + Taris v0.2.0 (DenseLU & Block_PCOCR_StarTree)...")
        t0 = time.perf_counter()
        r_k_taris_lu = kp.Simulation(cl_t, external_phases=pt_t, potential_config=pot_cpu, propagator_config=prop_cpu, solver_config=solv_lu, post_config=post_raw).run([_KE_EV], _THETA_DEG, _PHI_DEG)
        k_taris_lu_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        r_k_taris_pcocr = kp.Simulation(cl_t, external_phases=pt_t, potential_config=pot_cpu, propagator_config=prop_cpu, solver_config=solv_pcocr, post_config=post_raw).run([_KE_EV], _THETA_DEG, _PHI_DEG)
        k_taris_pcocr_ms = (time.perf_counter() - t0) * 1000.0

    # Extract scatterer phase shifts (non-emitter atom index = 1)
    def _extract_scatterer_delta(pt: Dict[str, Any]) -> np.ndarray:
        dl = np.asarray(pt["delta_l"], dtype=np.complex128)
        if dl.ndim == 3:
            # shape (nE, n_species_or_atoms, l_max+1)
            idx = 1 if dl.shape[1] > 1 else 0
            return dl[0, idx, : _L_MAX + 1]
        return dl[0, : _L_MAX + 1]

    deltas = {
        "Taris (korringa)": _extract_scatterer_delta(pt_t),
        "Phagen (MsSpec)": _extract_scatterer_delta(ph_pt),
        "EDAC (internal)": _extract_scatterer_delta(ed_pt),
        "FEFF6L (H-L)": feff_res["delta_l_by_k"],
    }
    th_f = np.linspace(0.0, 180.0, 181)
    f_amps = {k: _scattering_amplitude_from_deltas(v, k_re_ang, th_f) for k, v in deltas.items()}

    # Compute Layer-1 and Layer-2 metrics
    k_ph_lu = np.asarray(r_k_ph_lu.intensity, dtype=np.float64).ravel()
    k_ph_pcocr = np.asarray(r_k_ph_pcocr.intensity, dtype=np.float64).ravel()
    k_ed_lu = np.asarray(r_k_ed_lu.intensity, dtype=np.float64).ravel()
    k_ed_pcocr = np.asarray(r_k_ed_pcocr.intensity, dtype=np.float64).ravel()
    k_t_lu = np.asarray(r_k_taris_lu.intensity, dtype=np.float64).ravel()
    k_t_pcocr = np.asarray(r_k_taris_pcocr.intensity, dtype=np.float64).ravel()

    layer1_metrics = {
        "k_lu_vs_ms": _compare(_THETA_DEG, k_ph_lu, ms_int),
        "k_pcocr_vs_ms": _compare(_THETA_DEG, k_ph_pcocr, ms_int),
        "k_pcocr_vs_k_lu_phagen": _compare(_THETA_DEG, k_ph_pcocr, k_ph_lu),
        "k_lu_vs_edac_snell": _compare(_THETA_DEG, k_ed_lu, ed_int_internal),
        "k_pcocr_vs_edac_snell": _compare(_THETA_DEG, k_ed_pcocr, ed_int_internal),
        "k_pcocr_vs_k_lu_edac": _compare(_THETA_DEG, k_ed_pcocr, k_ed_lu),
    }
    layer2_metrics = {
        "taris_pcocr_vs_lu": _compare(_THETA_DEG, k_t_pcocr, k_t_lu),
        "taris_vs_msspec": _compare(_THETA_DEG, k_t_pcocr, ms_int),
        "taris_vs_edac": _compare(_THETA_DEG, k_t_pcocr, ed_int_internal),
        "msspec_vs_edac": _compare(_THETA_DEG, ms_int, ed_int_internal),
    }

    # Save CSV curves
    csv_path = _OUT_DIR / "curves.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "theta_deg",
            "korringa_phagen_dense_lu",
            "korringa_phagen_block_pcocr_startree",
            "msspec_mi_phagen",
            "korringa_edac_dense_lu_snell",
            "korringa_edac_block_pcocr_startree_snell",
            "edac_internal_exact",
            "korringa_taris_dense_lu",
            "korringa_taris_block_pcocr_startree",
        ])
        for i, th in enumerate(_THETA_DEG):
            w.writerow([
                f"{th:.2f}",
                f"{k_ph_lu[i]:.10e}",
                f"{k_ph_pcocr[i]:.10e}",
                f"{ms_int[i]:.10e}",
                f"{k_ed_lu[i]:.10e}",
                f"{k_ed_pcocr[i]:.10e}",
                f"{ed_int_internal[i]:.10e}",
                f"{k_t_lu[i]:.10e}",
                f"{k_t_pcocr[i]:.10e}",
            ])

    # Save manifest JSON
    meta = {
        "calculation": "calc01_cu_111_3p_150eV",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "system": "Cu(111) 3p",
        "n_atoms": int(cl.n_atoms),
        "radius_A": _CLUSTER_RADIUS_A,
        "z_surf_A": float(cl.z_surf),
        "emitter_index": int(cl.emitter_index),
        "core_level": _CORE_LEVEL,
        "ke_eV": _KE_EV,
        "V0_eV": float(cl.V0_eV),
        "E_int_eV": e_int_ev,
        "k_Re_ang_inv": k_re_ang,
        "k_Im_ang_inv": k_im_ang,
        "imfp_A": imfp_A,
        "l_max": _L_MAX,
        "temperature_K": _TEMPERATURE_K,
        "polarization": "linear_qOz (0, 0)",
        "theta_deg": _THETA_DEG.tolist(),
        "phi_deg": 0.0,
        "codes": {
            "korringa": {"version": kp.__version__, "device": "cpu", "precision": "fp64"},
            "taris_bundled": {"version": taris.__version__, "path": str(_TARIS_PY_DIR), "xc": "hl", "relativity": "sr", "native_v0_snell_eV": taris_native_v0},
            "edac": {"binary": str(_EDAC_BIN), "mode": "exact", "xc": "internal_mt"},
            "msspec": {"src": str(_MSSPEC_SRC), "algorithm": "inversion", "xc": "hedin_lundqvist_complex"},
            "feff6l": {"binary": str(_FEFF6L_BIN), "hole": "M3 (4 1.0)", "xc": "H-L", "vint_eV": feff_res["vint_eV"], "mu_eV": feff_res["mu_eV"], "interp": "by_k_Re"},
        },
        "dipole_ratios": dipole_ratios,
        "direct_wave_norm_imfp0p3": direct_wave_norm,
        "diagnostics": {
            "msspec_layer1_note": "phddif_mi.f (IPOTC=1) uses H-L k_Im=0.0570 A^-1 in propagator G and separate XLPM0=4.69 A in surface escape EXP(-z/(2*XLPM0*cos th)); korringa uses k_Im consistently.",
            "phagen_rad_sign_note": "tmatrix.rad has ~180 deg relative sign flip between R_minus and R_plus (arg(R+/R-) = -64.8 deg vs EDAC +117.4 deg and Taris +109.9 deg), inverting the 3p normal-emission lobe.",
        },
        "wall_ms": {
            "msspec_mi_plus_phagen": ms_wall_ms,
            "edac_internal_exact": ed_wall_ms,
            "feff6l_phases": feff_res["wall_ms"],
            "taris_bundled_tmatrix": taris_wall_ms,
            "korringa_phagen_dense_lu": k_ph_lu_ms,
            "korringa_phagen_block_pcocr_startree": k_ph_pcocr_ms,
            "korringa_edac_dense_lu": k_ed_lu_ms,
            "korringa_edac_block_pcocr_startree": k_ed_pcocr_ms,
            "korringa_taris_dense_lu": k_taris_lu_ms,
            "korringa_taris_block_pcocr_startree": k_taris_pcocr_ms,
        },
        "phase_shifts_scatterer": {
            name: [[float(z.real), float(z.imag)] for z in arr]
            for name, arr in deltas.items()
        },
        "layer1_metrics": layer1_metrics,
        "layer2_metrics": layer2_metrics,
    }
    ( _OUT_DIR / "manifest.json" ).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Plot 3-panel figure
    out_png = _OUT_DIR / "calc01_cu_150eV_grounding.png"
    _plot_grounding(
        out_png=out_png,
        theta_deg=_THETA_DEG,
        deltas=deltas,
        f_amps=f_amps,
        layer1_curves={
            "MsSpec (MI)": ms_int,
            "korringa DenseLU [Phagen]": k_ph_lu,
            "korringa Block_PCOCR_StarTree [Phagen]": k_ph_pcocr,
            "EDAC exact [Snell-matched]": ed_int_internal,
        },
        layer1_metrics=layer1_metrics,
        layer2_curves={
            "korringa + Taris v0.2.0": k_t_pcocr,
            "MsSpec + Phagen (H-L)": ms_int,
            "EDAC (internal MT)": ed_int_internal,
        },
        layer2_metrics=layer2_metrics,
        meta=meta,
    )

    print("\n=== CALCULATION #1 SUMMARY ===")
    print(f"Layer-1 (Matched-Input)  korringa DenseLU              vs MsSpec MI    : R_P={layer1_metrics['k_lu_vs_ms']['pendry_rp']:.3e}, r={layer1_metrics['k_lu_vs_ms']['pearson_r']:.8f}")
    print(f"Layer-1 (Matched-Input)  korringa Block_PCOCR_StarTree vs MsSpec MI    : R_P={layer1_metrics['k_pcocr_vs_ms']['pendry_rp']:.3e}, r={layer1_metrics['k_pcocr_vs_ms']['pearson_r']:.8f}")
    print(f"Layer-1 (Matched-Input)  Block_PCOCR_StarTree          vs DenseLU (Ph) : R_P={layer1_metrics['k_pcocr_vs_k_lu_phagen']['pendry_rp']:.3e}, r={layer1_metrics['k_pcocr_vs_k_lu_phagen']['pearson_r']:.8f}")
    print(f"Layer-1 (Matched-Input)  korringa DenseLU [Snell]      vs EDAC exact   : R_P={layer1_metrics['k_lu_vs_edac_snell']['pendry_rp']:.3e}, r={layer1_metrics['k_lu_vs_edac_snell']['pearson_r']:.8f}")
    print(f"Layer-1 (Matched-Input)  korringa Block_PCOCR [Snell]  vs EDAC exact   : R_P={layer1_metrics['k_pcocr_vs_edac_snell']['pendry_rp']:.3e}, r={layer1_metrics['k_pcocr_vs_edac_snell']['pearson_r']:.8f}")
    print(f"Layer-2 (Independent)    Block_PCOCR_StarTree          vs DenseLU (Ta) : R_P={layer2_metrics['taris_pcocr_vs_lu']['pendry_rp']:.3e}, r={layer2_metrics['taris_pcocr_vs_lu']['pearson_r']:.8f}")
    print(f"Layer-2 (Independent)    korringa + Taris v0.2.0       vs MsSpec+Phagen: R_P={layer2_metrics['taris_vs_msspec']['pendry_rp']:.4f}, r={layer2_metrics['taris_vs_msspec']['pearson_r']:.6f}")
    print(f"Layer-2 (Independent)    korringa + Taris v0.2.0       vs EDAC internal: R_P={layer2_metrics['taris_vs_edac']['pendry_rp']:.4f}, r={layer2_metrics['taris_vs_edac']['pearson_r']:.6f}")
    print(f"Layer-2 (Independent)    MsSpec + Phagen               vs EDAC internal: R_P={layer2_metrics['msspec_vs_edac']['pendry_rp']:.4f}, r={layer2_metrics['msspec_vs_edac']['pearson_r']:.6f}")
    print(f"Outputs: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
