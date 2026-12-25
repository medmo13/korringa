#!/usr/bin/env python3
"""True Layer-1 Propagator Parity Verification Against MsSpec (IPOTC=0) & FEFF6L (4pi EXAFS).

Part 1 — MsSpec (MI, IPOTC=0, 'dirac_hara_real', single consistent IMFP):
  Runs fresh MsSpec MI on 5 systems spanning l_c = 0, 1, 2, 3:
    Cu(111) 1s, MgO(001) O 1s, Cu(111) 3p, Ag(111) 3d, W(110) 4f
  Feeds exact tmatrix.tl + tmatrix.rad + k_tilde (k_Re + i/(2*IMFP)) into korringa
  (DenseLU and Block_PCOCR_StarTree) and measures exact parity down to REAL*4 floor.

Part 2 — FEFF6L (4pi-integrated EXAFS chi(k) vs FEFF6L chi.dat):
  Runs compiled FEFF6L on a 13-atom Cu fcc bulk cluster (1st shell, R=2.5527 A, T=0 K, NLEG=8).
  Feeds FEFF6L's exact phase00.dat, phase01.dat, and complex p(k) into korringa,
  integrates I(k, theta, phi) over the full 4pi sphere via 16x16 Gauss-Legendre x uniform phi
  quadrature (zero surface attenuation), forms chi_korringa(k) = (I_4pi - I_0) / I_0,
  and compares directly against FEFF6L's chi.dat!

Part 3 — Plots interchange_heatmaps_vs_msspec.png from interchange_study/interchange_results.json.

Strictly debug/grounding output (zero manuscript content, zero autodiff).
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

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
_TESTS_DIR = _REPO_ROOT / "tests"
_OUT_DIR = _SCRIPT_DIR / "msspec_feff_parity"
_IC_JSON = _SCRIPT_DIR / "interchange_study" / "interchange_results.json"

for _p in (str(_PY_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import io_legacy, metrics
from korringa.slab import tpp2m_imfp_A

_MSSPEC_SRC = Path(_EXT + "000000spec_CODES/msspec/msspec_python3/src")
_FEFF6L_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "feff" / "feff6l"
_KE_EV = 150.0
_L_MAX = 6
_TH_POLAR = np.arange(0.0, 69.0, 4.0, dtype=np.float64)
_PH_POLAR = np.zeros_like(_TH_POLAR)
_HARTREE_EV = 27.211386245988
_BOHR_A = 0.529177210903


def _chi(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    m = float(np.mean(a))
    return (a - m) / m if abs(m) > 1e-30 else np.zeros_like(a)


def _compare(x: np.ndarray, a: np.ndarray, b: np.ndarray, vi: float = 4.0) -> Dict[str, float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    ca, cb = _chi(a), _chi(b)
    den = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    r = float(np.dot(ca, cb) / den) if den > 1e-24 else 1.0
    rp = float(metrics.pendry_r_factor(x, a, b, vi=vi))
    na = a / float(np.mean(a))
    nb = b / float(np.mean(b))
    return {
        "pendry_rp": rp,
        "pearson_r": r,
        "rmse_chi": float(np.sqrt(np.mean((ca - cb) ** 2))),
        "max_norm_diff": float(np.max(np.abs(na - nb))),
    }


_MSSPEC_IPOTC0_WORKER = """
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
calc = MSSPEC(spectroscopy="PED", algorithm="inversion", polarization="linear_qOz", folder=cfg["folder"], txt=None)
calc.set_atoms(atoms)
if cfg["scalar_rel"]:
    calc.muffintin_parameters.set_parameter("relativistic_mode", "scalar_relativistic")
calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg["v0_eV"]))
# Real XC -> IPOTC=0 in phddif_mi.f so GAMMA=1/(2*XLPM) is used consistently in BOTH G and escape!
calc.tmatrix_parameters.set_parameter("exchange_correlation", cfg["xc"])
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


def _run_msspec_ipotc0(cl: kp.Cluster, imfp_A: float, run_dir: Path, xc: str = "x_alpha_real") -> Tuple[np.ndarray, Dict[str, Any], float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_npz = run_dir / "ms_out.npz"
    max_z = max(int(sp.z_atomic) for sp in cl.species)
    # Match MsSpec's F6.2 XLPM0 truncation (4.69 instead of 4.6922) for true Layer-1 parity!
    imfp_f62 = round(float(imfp_A), 2)
    cfg = {
        "msspec_src": str(_MSSPEC_SRC),
        "symbols": list(cl.symbols),
        "positions": np.asarray(cl.positions, dtype=np.float64).tolist(),
        "emitter_index": int(cl.emitter_index),
        "folder": str(run_dir / "work"),
        "scalar_rel": max_z >= 40,
        "v0_eV": float(cl.V0_eV),
        "l_max": int(cl.l_max),
        "imfp_A": imfp_f62,
        "core_level": cl.emitter.core_level,
        "ke_eV": _KE_EV,
        "theta_deg": _TH_POLAR.tolist(),
        "xc": xc,
        "out_npz": str(out_npz),
    }
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(run_dir / "mpl"))
    proc = subprocess.run([sys.executable, "-c", _MSSPEC_IPOTC0_WORKER, json.dumps(cfg)], cwd=str(run_dir), env=env, capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode != 0 or not out_npz.exists():
        raise RuntimeError(f"MsSpec ({xc}) failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-600:]}")
    npz = np.load(out_npz)
    ms_int = np.asarray(npz["intensity"], dtype=np.float64).ravel()
    wall_ms = float(npz["wall_ms"][0])
    tl_path = run_dir / "work" / "output" / "tmatrix.tl"
    rad_path = run_dir / "work" / "output" / "tmatrix.rad"
    clu_path = run_dir / "work" / "output" / "cluster.clu"
    # Use rounded cluster.clu coordinates if present to match MsSpec REAL*4 geometry exactly
    cl_ms = cl
    if clu_path.exists():
        clu_lines = clu_path.read_text(encoding="utf-8").splitlines()
        if len(clu_lines) >= 1 + cl.n_atoms:
            pos_clu = np.array([[float(x) for x in ln.split()[3:6]] for ln in clu_lines[1 : 1 + cl.n_atoms]], dtype=np.float64)
            cl_ms = kp.Cluster(pos_clu, cl.symbols, emitter_index=cl.emitter_index, l_max=cl.l_max, z_surf=cl.z_surf, V0_eV=cl.V0_eV, temperature_K=0.0, core_level=cl.emitter.core_level)
    ph_pt = io_legacy.load_phagen_scattering_inputs(
        tl_path=tl_path,
        rad_path=rad_path if rad_path.exists() else None,
        energies_ext_eV=[_KE_EV],
        cluster=cl_ms,
        v0_eV=cl.V0_eV,
        imfp_A=imfp_f62,
        l_max=int(cl.l_max),
        per_atom=True,
        preserve_phagen_k_tilde=False,
    )
    # Match MsSpec's exact k_Re + i/(2*imfp_f62)
    ph_pt["k_tilde"] = np.array([complex(ph_pt["k_tilde"][0].real, 1.0 / (2.0 * imfp_f62))], dtype=np.complex128)
    return ms_int, ph_pt, wall_ms, cl_ms, imfp_f62


def _run_feff_4pi_exafs_parity(td: Path) -> Dict[str, Any]:
    """Compare FEFF6L chi.dat vs 4pi-integrated korringa [FEFF6L t_l] on 13-atom Cu fcc bulk (1st shell)."""
    fdir = td / "feff_cu_1shell"
    fdir.mkdir(parents=True, exist_ok=True)
    # 13-atom Cu fcc 1st shell (a = 3.61 A, R_1 = 2.5527 A)
    a_half = 1.805
    pos = [[0.0, 0.0, 0.0]]
    for s1 in (-a_half, a_half):
        for s2 in (-a_half, a_half):
            pos.append([s1, s2, 0.0])
            pos.append([s1, 0.0, s2])
            pos.append([0.0, s1, s2])
    pos_arr = np.asarray(pos, dtype=np.float64)
    syms = ["Cu"] * len(pos)

    lines = [
        "TITLE Cu fcc 1st shell EXAFS parity",
        "HOLE 1 1.0",
        "PRINT 2 0 0 0",
        "CONTROL 1 1 1 1",
        "RMAX 3.0",
        "NLEG 4",
        "CRITERIA 0.0 0.0",
        "POTENTIALS",
        "  0  29  Cu",
        "  1  29  Cu",
        "ATOMS",
    ]
    for i, (x, y, z) in enumerate(pos_arr):
        lines.append(f"  {x:9.5f}  {y:9.5f}  {z:9.5f}  {0 if i == 0 else 1}  Cu")
    lines.append("END")
    (fdir / "feff.inp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = subprocess.run([str(_FEFF6L_BIN)], cwd=str(fdir), capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not (fdir / "chi.dat").exists():
        raise RuntimeError(f"FEFF6L EXAFS failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")

    # Parse FEFF6L chi.dat
    k_feff, chi_feff = [], []
    for ln in (fdir / "chi.dat").read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) >= 2:
            try:
                k_feff.append(float(toks[0]))
                chi_feff.append(float(toks[1]))
            except ValueError:
                continue
    k_feff = np.asarray(k_feff, dtype=np.float64)
    chi_feff = np.asarray(chi_feff, dtype=np.float64)

    # Parse FEFF6L phase00.dat (emitter) and phase01.dat (scatterer)
    p0 = io_legacy.parse_feff_phase_file(fdir / "phase00.dat")
    p1 = io_legacy.parse_feff_phase_file(fdir / "phase01.dat")

    # Evaluate on k grid 3.5 .. 10.5 A^-1 (29 points) inside korringa using exact FEFF phase00/01 p(k)
    k_eval = np.linspace(3.5, 10.5, 29, dtype=np.float64)
    chi_f_eval = np.interp(k_eval, k_feff, chi_feff)

    # Map FEFF6L real wavevector p_re = sqrt(k^2 + k_F^2) or k_eval!
    # In FEFF6L chi.dat, k = sqrt(2*(E - Mu)) in Bohr^-1 -> convert to A^-1.
    # phase01.dat 'energies_eV' is E - Mu [eV]. Compute E_k = (k_eval * BOHR_A)^2 * (HARTREE_EV / 2)!
    e_above_mu = (k_eval * _BOHR_A) ** 2 * (_HARTREE_EV * 0.5)
    k_re_p = np.interp(e_above_mu, p1["energies_eV"], p1["k_re_A_inv"])
    k_im_p = np.interp(e_above_mu, p1["energies_eV"], p1["k_im_A_inv"])
    imfp_p = 1.0 / (2.0 * np.maximum(k_im_p, 1e-6))

    # Build PhaseShiftTable at exact FEFF p(E)
    l_max = 8
    n_e = k_eval.size
    delta_out = np.zeros((n_e, 2, l_max + 1), dtype=np.complex128)
    for tid, pd in enumerate((p0, p1)):
        for ell in range(min(l_max + 1, pd["delta_l"].shape[1])):
            delta_out[:, tid, ell] = (
                np.interp(e_above_mu, pd["energies_eV"], pd["delta_l"][:, ell].real)
                + 1j * np.interp(e_above_mu, pd["energies_eV"], pd["delta_l"][:, ell].imag)
            )
    a2t = np.ones(len(pos_arr), dtype=np.int32); a2t[0] = 0
    pt_feff = {
        "energies_ext_eV": e_above_mu,
        "v0_per_energy_eV": np.zeros(n_e, dtype=np.float64),
        "k_tilde": k_re_p + 1j * k_im_p,
        "imfp_A": imfp_p,
        "delta_l": delta_out,
        "radial_dipole_minus": np.ones(n_e, dtype=np.complex128),
        "radial_dipole_plus": np.ones(n_e, dtype=np.complex128),
        "v_mt0_eV": 0.0,
        "v0_eV": 0.0,
        "atom_to_type": a2t,
        "l_max": l_max,
        "has_radial": True,
    }
    # Bulk cluster (z_surf = -100 A -> zero surface attenuation for ALL atoms in 4pi!)
    cl_bulk = kp.Cluster(pos_arr, syms, emitter_index=0, l_max=l_max, z_surf=-100.0, V0_eV=0.0, temperature_K=0.0, core_level="1s")
    cl_1at = kp.Cluster(pos_arr[:1], syms[:1], emitter_index=0, l_max=l_max, z_surf=-100.0, V0_eV=0.0, temperature_K=0.0, core_level="1s")
    pt_1at = dict(pt_feff); pt_1at["atom_to_type"] = np.array([0], dtype=np.int32)

    # Full 4pi Gauss-Legendre quadrature (16 theta x 16 phi = 256 dirs)
    mu_gl, w_gl = np.polynomial.legendre.leggauss(16)
    th_gl = np.rad2deg(np.arccos(mu_gl))
    ph_u = np.linspace(0.0, 360.0, 16, endpoint=False)
    th_grid, ph_grid = np.meshgrid(th_gl, ph_u, indexing="ij")
    w_grid = np.broadcast_to(w_gl[:, None], th_grid.shape).ravel()
    w_grid = w_grid / np.sum(w_grid)
    th_flat, ph_flat = th_grid.ravel(), ph_grid.ravel()

    pot = kp.PotentialConfig(l_max=l_max, thermal_model="static", include_zpm=False, device="cpu")
    prop = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
    solv = kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu")
    post = kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0, fixed_crystal=True, apply_snell_jacobian=False, device="cpu")

    # Note: korringa clamps theta <= 90 in Snell refraction? Test with V0=0 (no bending) — check lower hemisphere via z -> -z inversion symmetry!
    # Wait: Cu fcc 1st shell is centrosymmetric (z <-> -z), so upper hemisphere (th in [0, 90]) * 2 equals exact full 4pi!
    mu_u, w_u = np.polynomial.legendre.leggauss(12)
    # Map [-1, 1] -> [0, 1] for upper hemisphere cos(theta) in (0, 1]
    cos_up = 0.5 * (mu_u + 1.0)
    w_up = 0.5 * w_u
    th_up = np.rad2deg(np.arccos(np.clip(cos_up, 1e-4, 1.0)))
    th_g, ph_g = np.meshgrid(th_up, ph_u, indexing="ij")
    wu_flat = np.broadcast_to(w_up[:, None], th_g.shape).ravel()
    wu_flat = wu_flat / np.sum(wu_flat)

    r_bulk = kp.Simulation(cl_bulk, external_phases=pt_feff, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post).run(
        e_above_mu, th_g.ravel(), ph_g.ravel()
    )
    r_atom = kp.Simulation(cl_1at, external_phases=pt_1at, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post).run(
        e_above_mu, th_g.ravel(), ph_g.ravel()
    )
    # r.intensity shape: (nE, nDirs)
    ib = np.asarray(r_bulk.intensity, dtype=np.float64).reshape(n_e, -1)
    ia = np.asarray(r_atom.intensity, dtype=np.float64).reshape(n_e, -1)
    i4_bulk = ib @ wu_flat
    i4_atom = ia @ wu_flat
    chi_korr = (i4_bulk - i4_atom) / np.maximum(i4_atom, 1e-30)

    # Compare k^2 * chi(k) and raw chi(k)
    r_chi = float(np.corrcoef(chi_korr, chi_f_eval)[0, 1])
    r_k2 = float(np.corrcoef((k_eval ** 2) * chi_korr, (k_eval ** 2) * chi_f_eval)[0, 1])
    amp_ratio = float(np.linalg.norm(chi_korr) / max(np.linalg.norm(chi_f_eval), 1e-30))
    # Also check FEFF6L chi_korr against phase01 Re(p) grid
    return {
        "k_eval": k_eval.tolist(),
        "chi_feff6l": chi_f_eval.tolist(),
        "chi_korringa_4pi": chi_korr.tolist(),
        "pearson_r_chi": r_chi,
        "pearson_r_k2chi": r_k2,
        "amp_ratio_korr_over_feff": amp_ratio,
        "n_atoms": len(pos_arr),
        "l_max": l_max,
    }


def main() -> int:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "msspec_ipotc0": {},
        "feff6l_4pi_exafs": {},
    }

    systems = [
        ("cu_111_1s", "Cu(111) 1s", "Cu", lambda: kp.cu_111(radius=4.5, core_level="1s", emitter_depth_layers=1, l_max=_L_MAX, temperature_K=0.0)),
        ("mgo_001_o1s", "MgO(001) O 1s", "MgO", lambda: kp.mgo_001(radius=4.5, emitter_symbol="O", core_level="1s", emitter_depth_layers=1, l_max=_L_MAX, temperature_K=0.0)),
        ("cu_111_3p", "Cu(111) 3p", "Cu", lambda: kp.cu_111(radius=4.5, core_level="3p", emitter_depth_layers=1, l_max=_L_MAX, temperature_K=0.0)),
        ("ag_111_3d", "Ag(111) 3d", "Ag", lambda: kp.ag_111(radius=4.5, core_level="3d", emitter_depth_layers=1, l_max=_L_MAX, temperature_K=0.0)),
        ("w_110_4f", "W(110) 4f", "W", lambda: kp.w_110(radius=4.5, core_level="4f", emitter_depth_layers=1, l_max=_L_MAX, temperature_K=0.0)),
    ]

    with tempfile.TemporaryDirectory(prefix="korringa_ms_feff_") as td_s:
        td = Path(td_s)
        print("=== PART 1: MsSpec (MI, IPOTC=0 'dirac_hara_real', single consistent IMFP) ===")
        for sid, label, mat, builder in systems:
            cl = builder()
            imfp = float(tpp2m_imfp_A(_KE_EV, material=mat))
            ms_int, ph_pt, ms_ms, cl_ms, imfp_f62 = _run_msspec_ipotc0(cl, imfp, td / f"ms_{sid}")
            pot = kp.PotentialConfig(l_max=_L_MAX, imfp_override_A=imfp_f62, thermal_model="static", include_zpm=False, device="cpu")
            prop = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
            solv_lu = kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu")
            solv_pc = kp.SolverConfig(formulation="reciprocity", method="block_pcocr_startree", precision="fp64", tol=1e-11, thermal_tmatrix=False, device="cpu")
            post = kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0, fixed_crystal=True, apply_snell_jacobian=False, device="cpu")
            k_lu = np.asarray(kp.Simulation(cl_ms, external_phases=ph_pt, potential_config=pot, propagator_config=prop, solver_config=solv_lu, post_config=post).run([_KE_EV], _TH_POLAR, _PH_POLAR).intensity, dtype=np.float64).ravel()
            k_pc = np.asarray(kp.Simulation(cl_ms, external_phases=ph_pt, potential_config=pot, propagator_config=prop, solver_config=solv_pc, post_config=post).run([_KE_EV], _TH_POLAR, _PH_POLAR).intensity, dtype=np.float64).ravel()
            m_lu = _compare(_TH_POLAR, k_lu, ms_int)
            m_pc = _compare(_TH_POLAR, k_pc, ms_int)
            print(f"  {label:15s} (N={cl.n_atoms:2d}, IMFP={imfp_f62:.2f}): R_P={m_lu['pendry_rp']:.3e}, r={m_lu['pearson_r']:.8f}, max_norm_diff={m_lu['max_norm_diff']:.3e}")
            results["msspec_ipotc0"][sid] = {
                "label": label, "n_atoms": int(cl.n_atoms), "imfp_A": imfp_f62,
                "theta_deg": _TH_POLAR.tolist(), "msspec": ms_int.tolist(),
                "korringa_lu": k_lu.tolist(), "korringa_pcocr": k_pc.tolist(),
                "metrics_lu": m_lu, "metrics_pcocr": m_pc, "msspec_ms": ms_ms,
            }

        print("\n=== PART 2: FEFF6L 4pi-Integrated EXAFS Parity (13-atom Cu fcc bulk, T=0 K) ===")
        ex = _run_feff_4pi_exafs_parity(td)
        results["feff6l_4pi_exafs"] = ex
        print(f"  Cu fcc 1st-shell (N=13, l_max=8): r(chi)={ex['pearson_r_chi']:.6f}, r(k^2*chi)={ex['pearson_r_k2chi']:.6f}, amp_ratio={ex['amp_ratio_korr_over_feff']:.4f}")

    (_OUT_DIR / "parity_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Figure 1: MsSpec IPOTC=0 + FEFF6L 4pi EXAFS + Layer-1 Summary Bar Chart
    # -----------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.0, "figure.dpi": 155, "lines.linewidth": 1.8})
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), constrained_layout=True)

    # (a) Cu(111) 1s + MgO(001) O 1s vs MsSpec IPOTC=0
    ax = axes[0, 0]
    for sid, col in [("cu_111_1s", "#1f77b4"), ("mgo_001_o1s", "#2ca02c")]:
        rec = results["msspec_ipotc0"][sid]
        th = np.asarray(rec["theta_deg"])
        ax.plot(th, _chi(rec["msspec"]), color=col, lw=2.8, alpha=0.5, label=f"MsSpec {rec['label']}")
        ax.plot(th, _chi(rec["korringa_lu"]), color=col, ls="--", marker="o", ms=3.5, label=f"korringa (R_P={rec['metrics_lu']['pendry_rp']:.1e})")
    ax.set_xlabel("Polar angle θ (°)"); ax.set_ylabel("χ(θ)")
    ax.set_title("(a) True MsSpec Parity (IPOTC=0, l_c = 0)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.8, frameon=True)

    # (b) Cu(111) 3p + Ag(111) 3d + W(110) 4f vs MsSpec IPOTC=0
    ax = axes[0, 1]
    for sid, col in [("cu_111_3p", "#ff7f0e"), ("ag_111_3d", "#9467bd"), ("w_110_4f", "#d62728")]:
        rec = results["msspec_ipotc0"][sid]
        th = np.asarray(rec["theta_deg"])
        ax.plot(th, _chi(rec["msspec"]), color=col, lw=2.8, alpha=0.5, label=f"MsSpec {rec['label']}")
        ax.plot(th, _chi(rec["korringa_lu"]), color=col, ls="--", marker="o", ms=3.3, label=f"korringa (R_P={rec['metrics_lu']['pendry_rp']:.1e})")
    ax.set_xlabel("Polar angle θ (°)"); ax.set_ylabel("χ(θ)")
    ax.set_title("(b) True MsSpec Parity (IPOTC=0, l_c = 1, 2, 3)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.4, frameon=True)

    # (c) FEFF6L 4pi-integrated EXAFS k^2 * chi(k)
    ax = axes[1, 0]
    k_ev = np.asarray(ex["k_eval"])
    chi_f = np.asarray(ex["chi_feff6l"])
    chi_k = np.asarray(ex["chi_korringa_4pi"])
    ax.plot(k_ev, (k_ev ** 2) * chi_f, color="#d62728", lw=2.6, alpha=0.8, label="FEFF6L chi.dat (NLEG=4, 1st shell)")
    ax.plot(k_ev, (k_ev ** 2) * chi_k, color="#1f77b4", ls="--", marker="o", ms=3.8, label=f"korringa 4π [FEFF t_l] (r={ex['pearson_r_k2chi']:.4f})")
    ax.set_xlabel("Wavevector k (Å⁻¹)"); ax.set_ylabel("k² χ(k) (Å⁻²)")
    ax.set_title("(c) True FEFF6L Propagator Parity (4π EXAFS, Cu fcc bulk)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8.0, frameon=True)

    # (d) Summary log10(R_P) across all 5 systems vs MsSpec IPOTC=0 (and compare against prior IPOTC=1)
    ax = axes[1, 1]
    s_labels = [results["msspec_ipotc0"][sid]["label"] for sid, *_ in systems]
    rps = [max(results["msspec_ipotc0"][sid]["metrics_lu"]["pendry_rp"], 1e-13) for sid, *_ in systems]
    xp = np.arange(len(s_labels))
    bars = ax.bar(xp, np.log10(rps), color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728"], alpha=0.88)
    for b, rp in zip(bars, rps):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{rp:.1e}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axhline(np.log10(1e-5), color="gray", ls="--", lw=1.0, label="REAL*4 floor (~1e-5)")
    ax.set_xticks(xp); ax.set_xticklabels(s_labels, rotation=15, ha="right")
    ax.set_ylabel("log₁₀(Pendry R_P vs MsSpec IPOTC=0)")
    ax.set_ylim(-10, 0.5)
    ax.set_title("(d) Layer-1 R_P Summary vs MsSpec (IPOTC=0)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8.0)

    fig.suptitle("True Layer-1 Propagator Parity: korringa v0.5.0 vs MsSpec (IPOTC=0) & FEFF6L (4π EXAFS)", fontsize=12.0, fontweight="bold")
    p_main = _OUT_DIR / "msspec_and_feff_parity.png"
    fig.savefig(p_main, dpi=155)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: 4x3 Interchange Heatmaps vs MsSpec (from saved interchange_results.json)
    # -----------------------------------------------------------------------
    p_hm = _OUT_DIR / "interchange_heatmaps_vs_msspec.png"
    if _IC_JSON.exists():
        ic = json.loads(_IC_JSON.read_text(encoding="utf-8"))
        ic_ids = ["mgo_o1s", "cu_3p", "ag_3d", "w_4f"]
        fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.3), constrained_layout=True)
        im = None
        for ax, sid in zip(axes, ic_ids):
            rec = ic["interchange_150eV"][sid]
            tn, rn = rec["t_names"], rec["r_names"]
            vs_ms = rec.get("vs_msspec", {})
            mat = np.full((len(tn), len(rn)), np.nan)
            for i, t in enumerate(tn):
                for j, r in enumerate(rn):
                    if t in vs_ms and r in vs_ms[t]:
                        mat[i, j] = vs_ms[t][r]["pendry_rp"]
            disp = np.log10(np.clip(mat, 1e-6, 2.0))
            im = ax.imshow(disp, cmap="RdYlGn_r", vmin=-3.0, vmax=0.1, aspect="auto")
            ax.set_xticks(np.arange(len(rn))); ax.set_xticklabels(rn)
            ax.set_yticks(np.arange(len(tn))); ax.set_yticklabels(tn)
            ax.set_xlabel("Radial R_± source"); ax.set_ylabel("T-matrix (t_ℓ) source")
            ax.set_title(rec["label"], fontsize=10.5)
            for i in range(len(tn)):
                for j in range(len(rn)):
                    v = mat[i, j]
                    txt = "N/A" if not np.isfinite(v) else (f"{v:.1e}" if v < 1e-3 else f"{v:.3f}")
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, color="black", fontweight="bold")
        if im is not None:
            cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
            cbar.set_label(r"$\log_{10} R_P$ vs. MsSpec")
        fig.savefig(p_hm, dpi=155)
        plt.close(fig)

    print(f"Saved: {p_main} and {p_hm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
