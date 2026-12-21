#!/usr/bin/env python3
"""Extensive T-Matrix & Radial-Integral Interchange Bug-Hunting Study.

Cross-tests korringa v0.5.0 with every combination of T-matrix (phase shifts),
radial dipole integrals (R_-, R_+), and wavevector k from:
  - Taris v0.2.0 (bundled)
  - EDAC (fresh compiled binary)
  - MsSpec / Phagen (fresh run, hedin_lundqvist_complex)
  - FEFF6L (fresh compiled binary, H-L exchange)

Covers l_c = 0, 1, 2, 3 and light/mid/heavy Z:
  - MgO(001) O 1s   (l_c = 0, Z = 8/12)
  - Cu(111) 2p      (l_c = 1, Z = 29)
  - Cu(111) 3p      (l_c = 1, Z = 29)
  - Ag(111) 3d      (l_c = 2, Z = 47)
  - Sb/Ag(111) 3d   (l_c = 2, Z = 51/47)
  - W(110) 4f       (l_c = 3, Z = 74)
across kinetic energies E_k = 60, 150, 350 eV.

Strictly internal bug-hunting/debug output (zero manuscript content, zero autodiff).
"""

from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_TESTS_DIR = _REPO_ROOT / "tests"
_OUT_DIR = _SCRIPT_DIR / "interchange_study"

for _p in (str(_PY_DIR), str(_TARIS_PY_DIR), str(_TESTS_DIR), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import io_legacy, metrics
from korringa.slab import tpp2m_imfp_A
import taris
import test_tier_a_parity as ttp
import run_full_benchmark_suite as rfs

_EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac"
_ENERGIES = [60.0, 150.0, 350.0]
_TH_POLAR = np.arange(0.0, 69.0, 4.0, dtype=np.float64)
_PH_POLAR = np.zeros_like(_TH_POLAR)
_TH_DIR = np.array([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
_PH_DIR = np.zeros_like(_TH_DIR)


def _systems() -> List[Dict[str, Any]]:
    return [
        {"id": "mgo_o1s", "label": "MgO(001) O 1s", "mat": "MgO", "lc": 0, "interchange": True,
         "builder": lambda: kp.mgo_001(radius=3.5, emitter_symbol="O", core_level="1s", emitter_depth_layers=1, l_max=6, temperature_K=0.0)},
        {"id": "cu_2p", "label": "Cu(111) 2p", "mat": "Cu", "lc": 1, "interchange": False,
         "builder": lambda: kp.cu_111(radius=3.8, core_level="2p", emitter_depth_layers=1, l_max=6, temperature_K=0.0)},
        {"id": "cu_3p", "label": "Cu(111) 3p", "mat": "Cu", "lc": 1, "interchange": True,
         "builder": lambda: kp.cu_111(radius=3.8, core_level="3p", emitter_depth_layers=1, l_max=6, temperature_K=0.0)},
        {"id": "ag_3d", "label": "Ag(111) 3d", "mat": "Ag", "lc": 2, "interchange": True,
         "builder": lambda: kp.ag_111(radius=3.8, core_level="3d", emitter_depth_layers=1, l_max=6, temperature_K=0.0)},
        {"id": "sb_ag_3d", "label": "Sb/Ag(111) Sb 3d", "mat": "Ag", "lc": 2, "interchange": False,
         "builder": lambda: rfs._build_sb_ag111(radius=4.0, temperature_K=0.0)},
        {"id": "w_4f", "label": "W(110) 4f", "mat": "W", "lc": 3, "interchange": True,
         "builder": lambda: kp.w_110(radius=3.8, core_level="4f", emitter_depth_layers=1, l_max=6, temperature_K=0.0)},
    ]


def _dipole_stats(pt: Dict[str, Any]) -> Dict[str, float]:
    rm = complex(np.asarray(pt["radial_dipole_minus"]).ravel()[0])
    rp = complex(np.asarray(pt["radial_dipole_plus"]).ravel()[0])
    ratio = rp / rm if abs(rm) > 1e-30 else complex(float("nan"), float("nan"))
    return {
        "rm_re": float(rm.real), "rm_im": float(rm.imag), "rm_abs": float(abs(rm)),
        "rp_re": float(rp.real), "rp_im": float(rp.imag), "rp_abs": float(abs(rp)),
        "abs_ratio": float(abs(ratio)),
        "phase_deg": float(np.angle(ratio, deg=True)) if np.isfinite(ratio.real) else float("nan"),
    }


def _fit_beta(theta_deg: np.ndarray, intensity: np.ndarray) -> float:
    """Fit isolated-atom linear-polarization angular distribution I(th) = A * (1 + beta * P2(cos th))."""
    p2 = 0.5 * (3.0 * np.cos(np.deg2rad(theta_deg)) ** 2 - 1.0)
    x = np.column_stack([np.ones_like(p2), p2])
    coef, *_ = np.linalg.lstsq(x, np.asarray(intensity, dtype=np.float64), rcond=None)
    return float(coef[1] / coef[0]) if abs(coef[0]) > 1e-30 else float("nan")


def _free_atom_beta(cl: kp.Cluster, pt: Dict[str, Any], ke: float) -> float:
    """Isolated single-atom free-space dipole asymmetry beta from I(theta) = A (1 + beta P2(cos theta))."""
    em_idx = int(cl.emitter_index)
    cl_1 = kp.Cluster(
        np.zeros((1, 3), dtype=np.float64), [cl.symbols[em_idx]],
        emitter_index=0, l_max=int(cl.l_max), z_surf=0.0,
        V0_eV=0.0, temperature_K=0.0, core_level=cl.emitter.core_level,
    )
    a2t = np.asarray(pt.get("atom_to_type", np.zeros(cl.n_atoms, dtype=np.int32))).ravel()
    em_tid = int(a2t[em_idx]) if em_idx < a2t.size else 0
    dl = np.asarray(pt["delta_l"], dtype=np.complex128)
    dl_1 = dl[:, em_tid:em_tid + 1, :] if dl.ndim == 3 else dl[:, None, :]
    pt_1 = dict(pt)
    pt_1["atom_to_type"] = np.array([0], dtype=np.int32)
    pt_1["delta_l"] = dl_1
    pt_1["v0_eV"] = 0.0
    pt_1["v0_per_energy_eV"] = np.array([0.0], dtype=np.float64)
    pt_1["imfp_A"] = np.array([100.0], dtype=np.float64)
    k_re = float(np.real(pt["k_tilde"][0]))
    pt_1["k_tilde"] = np.array([k_re + 1.0j / 200.0], dtype=np.complex128)
    return _fit_beta(_TH_DIR, _run_k_fast(cl_1, pt_1, ke, 100.0, _TH_DIR, _PH_DIR))


def _scatterer_delta(pt: Dict[str, Any], cl: kp.Cluster) -> np.ndarray:
    dl = np.asarray(pt["delta_l"], dtype=np.complex128)
    a2t = np.asarray(pt.get("atom_to_type", np.zeros(cl.n_atoms, dtype=np.int32))).ravel()
    # Pick first non-emitter atom
    sc_idx = 1 if cl.emitter_index == 0 and cl.n_atoms > 1 else 0
    tid = int(a2t[sc_idx]) if sc_idx < a2t.size else 0
    if dl.ndim == 3:
        return dl[0, min(tid, dl.shape[1] - 1), :7]
    return dl[0, :7]


def _run_k_fast(cl: kp.Cluster, pt: Dict[str, Any], ke: float, imfp: float, th: np.ndarray, ph: np.ndarray, snell_jac: bool = False) -> np.ndarray:
    pot = kp.PotentialConfig(l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="cpu")
    prop = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
    solv = kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu")
    post = kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0, fixed_crystal=True, apply_snell_jacobian=snell_jac, device="cpu")
    res = kp.Simulation(cl, external_phases=pt, potential_config=pot, propagator_config=prop, solver_config=solv, post_config=post).run([ke], th, ph)
    return np.asarray(res.intensity, dtype=np.float64).ravel()


def _compare(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    ca = (a - np.mean(a)) / max(abs(float(np.mean(a))), 1e-30)
    cb = (b - np.mean(b)) / max(abs(float(np.mean(b))), 1e-30)
    den = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    r = float(np.dot(ca, cb) / den) if den > 1e-24 else 1.0
    try:
        rp = float(metrics.pendry_r_factor(x, a, b, vi=4.0))
    except Exception:
        rp = float("nan")
    return {"pendry_rp": rp, "pearson_r": r, "rmse_chi": float(np.sqrt(np.mean((ca - cb) ** 2)))}


def main() -> int:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    t_start = time.perf_counter()

    results: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "energies_eV": _ENERGIES,
        "radial_and_phase_audit": {},
        "interchange_150eV": {},
        "bugs_detected": [],
    }

    with tempfile.TemporaryDirectory(prefix="korringa_interchange_") as td_s:
        td = Path(td_s)

        for spec in _systems():
            sid = spec["id"]
            cl = spec["builder"]()
            print(f"\n[Interchange] === {spec['label']} (N={cl.n_atoms}, lc={spec['lc']}) ===", flush=True)
            sys_audit: Dict[str, Any] = {"label": spec["label"], "lc": spec["lc"], "n_atoms": int(cl.n_atoms), "energies": {}}

            # Run FEFF6L once per system (covers full energy grid)
            feff_files = None
            feff_a2t = None
            try:
                feff_files, feff_a2t, _ = rfs._run_feff6l(cl, td / f"feff_{sid}")
            except Exception as exc:
                print(f"  FEFF6L skipped: {exc}", flush=True)

            for ke in _ENERGIES:
                e_key = f"{int(ke)}eV"
                imfp = float(tpp2m_imfp_A(ke, material=spec["mat"]))
                e_rec: Dict[str, Any] = {"ke_eV": ke, "imfp_A": imfp, "dipole": {}, "beta": {}, "delta_l_sc": {}, "unitarity_im_delta_range": {}}

                # 1. Taris v0.2.0
                cl_t, t_pt, _ = rfs._run_taris(cl, [ke], imfp)
                e_rec["dipole"]["Taris"] = _dipole_stats(t_pt)
                d_t = _scatterer_delta(t_pt, cl)
                e_rec["delta_l_sc"]["Taris"] = [[float(z.real), float(z.imag)] for z in d_t]
                e_rec["unitarity_im_delta_range"]["Taris"] = [float(np.min(d_t.imag)), float(np.max(d_t.imag))]
                e_rec["beta"]["Taris"] = _free_atom_beta(cl_t, t_pt, ke)

                # 2. EDAC
                ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl, ke, imfp, td / f"ed_pt_{sid}_{int(ke)}")
                e_rec["dipole"]["EDAC"] = _dipole_stats(ed_pt)
                d_e = _scatterer_delta(ed_pt, cl)
                e_rec["delta_l_sc"]["EDAC"] = [[float(z.real), float(z.imag)] for z in d_e]
                e_rec["unitarity_im_delta_range"]["EDAC"] = [float(np.min(d_e.imag)), float(np.max(d_e.imag))]
                e_rec["beta"]["EDAC"] = _free_atom_beta(cl, ed_pt, ke)

                # 3. MsSpec / Phagen
                ph_pt: Optional[Dict[str, Any]] = None
                ms_pol: Optional[np.ndarray] = None
                try:
                    ms_pol, ph_pt, _ = rfs._run_msspec(cl, "polar", [ke], _TH_POLAR, _PH_POLAR, imfp, td / f"ms_{sid}_{int(ke)}", pol_mode="linear", pol_theta=0.0)
                    e_rec["dipole"]["Phagen"] = _dipole_stats(ph_pt)
                    d_p = _scatterer_delta(ph_pt, cl)
                    e_rec["delta_l_sc"]["Phagen"] = [[float(z.real), float(z.imag)] for z in d_p]
                    e_rec["unitarity_im_delta_range"]["Phagen"] = [float(np.min(d_p.imag)), float(np.max(d_p.imag))]
                    e_rec["beta"]["Phagen"] = _free_atom_beta(cl, ph_pt, ke)
                except Exception as exc:
                    print(f"  MsSpec {sid} {ke} eV skipped: {exc}", flush=True)

                # 4. FEFF6L
                f_pt: Optional[Dict[str, Any]] = None
                if feff_files is not None:
                    f_pt = io_legacy.load_feff_scattering_inputs(
                        feff_files, energies_ext_eV=[ke], cluster=cl, v0_eV=cl.V0_eV,
                        imfp_A=imfp, l_max=6, atom_to_type=feff_a2t, radial_source=t_pt,
                    )
                    d_f = _scatterer_delta(f_pt, cl)
                    e_rec["delta_l_sc"]["FEFF6L"] = [[float(z.real), float(z.imag)] for z in d_f]
                    e_rec["unitarity_im_delta_range"]["FEFF6L"] = [float(np.min(d_f.imag)), float(np.max(d_f.imag))]

                # Print concise line + auto-flag anomalies
                if spec["lc"] >= 1:
                    bt, be = e_rec["beta"]["Taris"], e_rec["beta"]["EDAC"]
                    bp = e_rec["beta"].get("Phagen", float("nan"))
                    pt_deg = e_rec["dipole"]["Taris"]["phase_deg"]
                    pe_deg = e_rec["dipole"]["EDAC"]["phase_deg"]
                    pp_deg = e_rec["dipole"].get("Phagen", {}).get("phase_deg", float("nan"))
                    print(f"  {e_key:5s} | arg(R+/R-): Taris={pt_deg:+6.1f}°, EDAC={pe_deg:+6.1f}°, Phagen={pp_deg:+6.1f}° | beta: T={bt:+.2f}, E={be:+.2f}, P={bp:+.2f}", flush=True)
                    # Wrapped angle diff
                    d_te = abs((pt_deg - pe_deg + 180.0) % 360.0 - 180.0)
                    if d_te > 30.0:
                        results["bugs_detected"].append(f"Taris vs EDAC dipole phase diff = {d_te:.1f} deg on {spec['label']} @ {e_key}")
                    if np.isfinite(pp_deg):
                        d_pe = abs((pp_deg - pe_deg + 180.0) % 360.0 - 180.0)
                        if d_pe > 90.0:
                            results["bugs_detected"].append(f"Phagen vs EDAC ~180 deg dipole sign flip ({d_pe:.1f} deg) on {spec['label']} @ {e_key}")
                else:
                    print(f"  {e_key:5s} | l_c=0 (single dipole channel) | beta: T={e_rec['beta']['Taris']:+.2f}, E={e_rec['beta']['EDAC']:+.2f}", flush=True)

                sys_audit["energies"][e_key] = e_rec

                # Full Cartesian 4 x 3 Interchange Matrix at 150 eV on selected systems
                if spec["interchange"] and int(ke) == 150:
                    ed_ref, _ = rfs._run_edac(cl, "polar", [ke], _TH_POLAR, _PH_POLAR, imfp, td / f"ed_ref_{sid}", pol_mode="linear", pol_theta=0.0)
                    t_sources: Dict[str, Dict[str, Any]] = {"Taris": t_pt, "EDAC": ed_pt}
                    r_sources: Dict[str, Dict[str, Any]] = {"Taris": t_pt, "EDAC": ed_pt}
                    if ph_pt is not None:
                        t_sources["Phagen"] = ph_pt
                        r_sources["Phagen"] = ph_pt
                    if f_pt is not None:
                        t_sources["FEFF6L"] = f_pt

                    base_k = ed_pt  # lock k and V0 to EDAC so matrix isolates purely T-matrix vs Radial!
                    mat_vs_edac: Dict[str, Dict[str, Dict[str, float]]] = {}
                    mat_vs_taris: Dict[str, Dict[str, Dict[str, float]]] = {}
                    mat_vs_ms: Dict[str, Dict[str, Dict[str, float]]] = {}
                    ref_taris_locked = _run_k_fast(cl, io_legacy.mix_scattering_inputs(base_k, tmatrix_from=t_pt, radial_from=t_pt), ke, imfp, _TH_POLAR, _PH_POLAR, snell_jac=True)

                    for tname, tpt in t_sources.items():
                        mat_vs_edac[tname] = {}
                        mat_vs_taris[tname] = {}
                        mat_vs_ms[tname] = {}
                        for rname, rpt in r_sources.items():
                            mixed = io_legacy.mix_scattering_inputs(base_k, tmatrix_from=tpt, radial_from=rpt)
                            curve = _run_k_fast(cl, mixed, ke, imfp, _TH_POLAR, _PH_POLAR, snell_jac=True)
                            mat_vs_edac[tname][rname] = _compare(_TH_POLAR, curve, ed_ref)
                            mat_vs_taris[tname][rname] = _compare(_TH_POLAR, curve, ref_taris_locked)
                            if ms_pol is not None:
                                mat_vs_ms[tname][rname] = _compare(_TH_POLAR, curve, ms_pol)

                    # Also check pure Layer-1 EDAC exact and pure Layer-1 MsSpec MI
                    l1_ed = mat_vs_edac["EDAC"]["EDAC"]
                    print(f"  [4x3 Interchange @ 150 eV] L1 (EDAC_t, EDAC_R) vs EDAC = R_P={l1_ed['pendry_rp']:.2e}", flush=True)
                    results["interchange_150eV"][sid] = {
                        "label": spec["label"],
                        "t_names": list(t_sources.keys()),
                        "r_names": list(r_sources.keys()),
                        "vs_edac": mat_vs_edac,
                        "vs_taris_locked_k": mat_vs_taris,
                        "vs_msspec": mat_vs_ms,
                    }

            results["radial_and_phase_audit"][sid] = sys_audit

    results["total_wall_s"] = round(time.perf_counter() - t_start, 2)
    (_OUT_DIR / "interchange_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Plot 1: Radial Dipole & Cooper-Zare beta Audit
    # -----------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.8, "figure.dpi": 155, "lines.linewidth": 1.8})
    shells = ["cu_2p", "cu_3p", "ag_3d", "sb_ag_3d", "w_4f"]
    labels = ["Cu 2p", "Cu 3p", "Ag 3d", "Sb 3d", "W 4f"]
    codes = [("Taris", "#1f77b4", "o-"), ("EDAC", "#2ca02c", "s--"), ("Phagen", "#ff7f0e", "^:")]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)
    x_pos = np.arange(len(shells))
    for ci, (cname, col, fmt) in enumerate(codes):
        ratios, phases, betas = [], [], []
        for sid in shells:
            e150 = results["radial_and_phase_audit"][sid]["energies"]["150eV"]
            d = e150["dipole"].get(cname)
            ratios.append(d["abs_ratio"] if d else np.nan)
            phases.append(d["phase_deg"] if d else np.nan)
            betas.append(e150["beta"].get(cname, np.nan))
        axes[0].plot(x_pos, ratios, fmt, color=col, ms=6, label=cname)
        axes[1].plot(x_pos, phases, fmt, color=col, ms=6, label=cname)
        axes[2].plot(x_pos, betas, fmt, color=col, ms=6, label=cname)

    axes[0].set_title("(a) |R_+ / R_-| at E_k = 150 eV")
    axes[0].set_ylabel("|R_+ / R_-|")
    axes[1].set_title("(b) arg(R_+ / R_-) [deg] at E_k = 150 eV")
    axes[1].set_ylabel("Phase difference (deg)")
    axes[1].set_ylim(-195, 195)
    axes[1].axhline(0, color="gray", lw=0.7, ls="--")
    axes[2].set_title("(c) Direct-Wave Cooper-Zare β at E_k = 150 eV")
    axes[2].set_ylabel("β")
    axes[2].set_ylim(-1.2, 2.2)
    axes[2].axhline(0, color="gray", lw=0.7, ls="--")
    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True)
    fig.suptitle("Radial Dipole Integral & Cooper-Zare β Audit Across Shells (l_c = 1, 2, 3)", fontsize=11.5, fontweight="bold")
    p_rad = _OUT_DIR / "radial_dipole_cooper_zare_audit.png"
    fig.savefig(p_rad, dpi=155)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Plot 2: 4 x 3 Cartesian Interchange R_P Heatmaps (vs EDAC)
    # -----------------------------------------------------------------------
    ic_ids = ["mgo_o1s", "cu_3p", "ag_3d", "w_4f"]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.3), constrained_layout=True)
    for ax, sid in zip(axes, ic_ids):
        rec = results["interchange_150eV"][sid]
        tn, rn = rec["t_names"], rec["r_names"]
        mat = np.zeros((len(tn), len(rn)))
        for i, t in enumerate(tn):
            for j, r in enumerate(rn):
                mat[i, j] = rec["vs_edac"][t][r]["pendry_rp"]
        disp = np.log10(np.clip(mat, 1e-12, 2.0))
        im = ax.imshow(disp, cmap="RdYlGn_r", vmin=-3.5, vmax=0.1, aspect="auto")
        ax.set_xticks(np.arange(len(rn))); ax.set_xticklabels(rn)
        ax.set_yticks(np.arange(len(tn))); ax.set_yticklabels(tn)
        ax.set_xlabel("Radial R_± source")
        ax.set_ylabel("T-matrix (t_ℓ) source")
        ax.set_title(rec["label"], fontsize=10.5)
        for i in range(len(tn)):
            for j in range(len(rn)):
                v = mat[i, j]
                txt = f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, color="black", fontweight="bold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    cbar.set_label("log10(Pendry R_P vs EDAC internal)")
    fig.suptitle("4×3 T-Matrix × Radial-Integral Interchange Matrix Inside korringa (E_k = 150 eV, matched k & V_0)", fontsize=11.5, fontweight="bold")
    p_hm = _OUT_DIR / "interchange_heatmaps.png"
    fig.savefig(p_hm, dpi=155)
    plt.close(fig)

    # Markdown report
    lines = [
        "# Extensive T-Matrix & Radial-Integral Interchange Bug Report",
        "",
        f"> Runtime: `{results['total_wall_s']:.1f} s` | Strictly internal debug/bug-hunting output (NOT for manuscript).",
        "",
        "## Bugs / Anomalies Automatically Flagged",
    ]
    if results["bugs_detected"]:
        for b in results["bugs_detected"]:
            lines.append(f"- {b}")
    else:
        lines.append("- None flagged.")
    lines.extend(["", "## Radial Dipole Phase & Cooper–Zare β Summary (60, 150, 350 eV)", "",
                  "| System | E_k (eV) | arg(R+/R-) Taris | arg(R+/R-) EDAC | arg(R+/R-) Phagen | β Taris | β EDAC | β Phagen |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for sid in shells:
        sr = results["radial_and_phase_audit"][sid]
        for ke in _ENERGIES:
            er = sr["energies"][f"{int(ke)}eV"]
            dt = er["dipole"].get("Taris", {}).get("phase_deg", float("nan"))
            de = er["dipole"].get("EDAC", {}).get("phase_deg", float("nan"))
            dp = er["dipole"].get("Phagen", {}).get("phase_deg", float("nan"))
            bt, be, bp = er["beta"].get("Taris", float("nan")), er["beta"].get("EDAC", float("nan")), er["beta"].get("Phagen", float("nan"))
            lines.append(f"| {sr['label']} | {int(ke)} | {dt:+.1f}° | {de:+.1f}° | {dp:+.1f}° | {bt:+.2f} | {be:+.2f} | {bp:+.2f} |")
    (_OUT_DIR / "INTERCHANGE_BUG_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n[Interchange] DONE in {results['total_wall_s']:.1f}s | Bugs flagged: {len(results['bugs_detected'])}")
    for b in results["bugs_detected"]:
        print("  FLAG:", b)
    print(f"Outputs: {p_rad}, {p_hm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
