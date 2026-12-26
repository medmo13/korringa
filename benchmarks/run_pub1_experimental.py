import os
#!/usr/bin/env python3
"""Phase 3 / Publication 1 real experimental benchmarks on korringa v0.4.0.

Uses uniform pole-free `korringa.metrics.pendry_rp`, ALWAYS reporting:
  - R_P(dV0 = 0) FIRST
  - R_P(dV0_opt) SECOND
  - RR (Pendry reliability factor) alongside for energy scans

Datasets (read-only; zip read strictly in memory via `zipfile`):
  1. Sb/Ag(111) azimuthal LEPD (Cruguel 1997, sbag111_sb4d_azimuthal_cruguel1997.txt)
  2. h-BN/Ni(111) 1D PhD (hbnni-data.zip + Osterwalder 1995 / Muntwiler 2017 JSON w/ (104,110) eV gap)
  3. c(2x2)-CO/Ni(100) normal-emission PhD (Hoeft 2003, fig4_C2x2_0deg_expt.csv)
  4. CO/Fe(001) C1s/O1s polar scan (Saiki 1989, cofe001_c1s_polar_100_saiki1989.txt)
  5. BLG/SiC(0001) 5-polar azimuthal scans (Razado-Colambo 2018, blg_razado2018_fig6.txt)

Outputs:
  - korringa/benchmarks/data/pub1_experimental.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np

_BENCH_DIR = Path(__file__).resolve().parent
_KORRINGA_ROOT = _BENCH_DIR.parent
_KORRINGA_PY = _KORRINGA_ROOT / "python"
for _p in (str(_KORRINGA_PY), str(_KORRINGA_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import thresholds
import korringa as kp
from korringa import metrics

DATA_SBAG_TXT = Path(__file__).resolve().parent / "grounded/data/research_differentiable_ms/experiments/data/sbag111_sb4d_azimuthal_cruguel1997.txt"
DATA_HBNNI_ZIP = Path(__file__).resolve().parent / "grounded/data/hbnni-data.zip"
DATA_HBN_OSTER_JSON = Path(os.environ.get("KORRINGA_EXT_ROOT", str(Path(__file__).resolve().parent / "grounded/data"))) / "Full_Potential_MsSpec/03-07-2023--rad_tau/nmt_validation/solid_hbn/score_hbn_kept_step3.json"
DATA_CONI_CSV = Path(__file__).resolve().parent / "grounded/data/Full_Potential_MsSpec/03-07-2023--rad_tau/nmt_validation/solid_co_ni/digitise/fig4_C2x2_0deg_expt.csv"
DATA_COFE_TXT = Path(__file__).resolve().parent / "grounded/data/research_differentiable_ms/experiments/data/cofe001_c1s_polar_100_saiki1989.txt"
DATA_BLG_TXT = Path(__file__).resolve().parent / "grounded/data/research_differentiable_ms/experiments/data/blg_razado2018_fig6.txt"


def _rfloat(val: Any, nd: int = 5) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, nd) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _rlist(arr: np.ndarray, nd: int = 5) -> List[float]:
    return [round(float(x), nd) for x in np.asarray(arr, dtype=np.float64).ravel()]


def _best_device() -> str:
    try:
        info = kp.gpu_info()
        return "cuda" if bool(info.get("cuda_available", False)) else "cpu"
    except Exception:
        return "cpu"


def _energy_shift_scan(
    e_calc: np.ndarray,
    y_calc: np.ndarray,
    e_exp: np.ndarray,
    y_exp: np.ndarray,
    *,
    input_kind: str = "chi",
    vi: float = 4.0,
    shifts: np.ndarray = np.arange(-12.0, 12.5, 1.0),
    gap_eV: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Return (R_P_dV0_0, R_P_dV0_opt, dV0_opt_eV, RR)."""
    def _eval_at(dv: float) -> Tuple[float, float]:
        ec_s = e_calc + float(dv)
        lo = max(float(ec_s.min()), float(e_exp.min()))
        hi = min(float(ec_s.max()), float(e_exp.max()))
        if hi - lo < 20.0:
            return float("nan"), float("nan")
        m = (e_exp >= lo) & (e_exp <= hi)
        if np.sum(m) < 8:
            return float("nan"), float("nan")
        es = e_exp[m]
        ye = y_exp[m]
        yc = np.interp(es, ec_s, y_calc)
        if gap_eV is not None and es.min() < gap_eV < es.max():
            gi = int(np.searchsorted(es, gap_eV))
            es = np.insert(es, gi, gap_eV)
            ye = np.insert(ye, gi, np.nan)
            yc = np.insert(yc, gi, np.nan)
        rp, rr = metrics.pendry_rp(
            es, yc, ye,
            axis="energy", input_kind=input_kind, vi=vi, return_rr=True,
        )
        return float(rp), float(rr)

    rp0, rr0 = _eval_at(0.0)
    best_rp = float(rp0)
    best_dv = 0.0
    for dv in shifts:
        rp_s, _ = _eval_at(float(dv))
        if math.isfinite(rp_s) and rp_s < best_rp:
            best_rp = rp_s
            best_dv = float(dv)

    return float(rp0), float(best_rp), float(best_dv), float(rr0)


def _quad_chi(x: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    """Strictly positive log-quadratic smooth baseline chi = I / I0_smooth - 1."""
    i_pos = np.maximum(np.asarray(intensity, dtype=np.float64), 1e-30)
    coef = np.polyfit(x, np.log(i_pos), 2)
    i0 = np.exp(np.polyval(coef, x))
    return i_pos / np.maximum(i0, 1e-30) - 1.0


# ---------------------------------------------------------------------------
# 1. Sb/Ag(111) (Cruguel 1997)
# ---------------------------------------------------------------------------
def _build_sbag111_cluster(radius_A: float = 7.5, l_max: int = 5, v0_eV: float = 10.0, a_A: float = 4.0853) -> Tuple[kp.Cluster, int]:
    a1 = np.array([a_A / math.sqrt(2.0), 0.0, 0.0], dtype=np.float64)
    a2 = np.array([a_A / (2.0 * math.sqrt(2.0)), a_A * math.sqrt(3.0) / (2.0 * math.sqrt(2.0)), 0.0], dtype=np.float64)
    a3 = np.array([a_A / (2.0 * math.sqrt(2.0)), a_A / (2.0 * math.sqrt(6.0)), -a_A / math.sqrt(3.0)], dtype=np.float64)
    pts = []
    for n3 in range(4):
        for n1 in range(-6, 7):
            for n2 in range(-6, 7):
                p = n1 * a1 + n2 * a2 + n3 * a3
                if p[2] < 1e-6 and float(np.linalg.norm(p)) <= radius_A:
                    pts.append(p)
    pos = np.array(pts, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos, axis=1)))
    pos -= pos[em_idx]
    l2 = np.where((pos[:, 2] < -1.5) & (pos[:, 2] > -3.0))[0]
    j0 = int(l2[int(np.argmin(np.hypot(pos[l2, 0], pos[l2, 1])))])
    ang = math.atan2(float(pos[j0, 1]), float(pos[j0, 0]))
    ca, sa = math.cos(-ang), math.sin(-ang)
    rot_z = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pos = pos @ rot_z.T
    syms = ["Ag"] * len(pos)
    syms[em_idx] = "Sb"
    cl = kp.Cluster(
        positions=pos, symbols=syms, emitter_index=em_idx,
        l_max=l_max, z_surf=0.0, V0_eV=v0_eV, temperature_K=300.0, core_level="4d",
    )
    return cl, em_idx


def bench_sbag111(dev: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw = np.loadtxt(DATA_SBAG_TXT)
    # Stride by 2 to keep fit brisk while preserving full 360-deg periodic range
    phi_all = raw[:, 0]
    i_all = raw[:, 1]
    stride = 2 if phi_all.size > 100 else 1
    phi_exp = phi_all[::stride]
    y_exp = i_all[::stride]
    ek = 45.0  # hv=80 eV Sb 4d (E_kin ~ 45 eV per Cruguel 1997 / Masterclass SOURCES.md)
    th_arr = np.full_like(phi_exp, 40.0)
    cl, em_idx = _build_sbag111_cluster(radius_A=7.5, l_max=5, v0_eV=10.0)
    pot_cfg = kp.PotentialConfig(l_max=5, v0_override_eV=10.0)
    solv_cfg = kp.SolverConfig(method="fgmres_p3_ord2", device=dev, tol=1e-6)
    post_cfg = kp.PostConfig(pol_mode="fixed_linear", light_theta_deg=45.0)

    sim0 = kp.simulate(cl, ek, th_arr, phi_exp, potential_config=pot_cfg, solver_config=solv_cfg, post_config=post_cfg)
    calc0 = np.asarray(sim0.intensity, dtype=np.float64).ravel()
    rp_dv0_0 = float(metrics.pendry_rp(phi_exp, calc0, y_exp, vi=10.0, axis="angle", input_kind="intensity"))

    fit_res = kp.fit_structure(
        cl,
        phi_exp,
        y_exp,
        [
            {"name": "V0_eV", "value": 10.0, "bounds": (5.0, 22.0)},
            {"name": "sb_dz", "atom_index": em_idx, "axis": "z", "bounds": (-0.25, 0.25)},
        ],
        energies_eV=ek,
        theta_deg=40.0,
        scan="azimuthal",
        potential_config=pot_cfg,
        solver_config=solv_cfg,
        post_config=post_cfg,
        config=kp.FitConfig(
            loss_mode="pendry_rp", vi=10.0, kinetic_energy_eV=ek, v0_eV=10.0,
            cma_max_evals=10, lbfgs_max_iters=6,
        ),
    )
    rp_dv0_opt = float(fit_res.pendry_rp if fit_res.pendry_rp is not None else fit_res.loss)
    best_p = dict(fit_res.best_params)

    # Re-evaluate best-fit curve for plotting
    cl_opt = cl.copy()
    pos_opt = cl_opt.positions.copy()
    pos_opt[em_idx, 2] += float(best_p.get("sb_dz", 0.0))
    cl_opt.positions = pos_opt
    v0_opt = float(best_p.get("V0_eV", 10.0))
    cl_opt.V0_eV = v0_opt
    sim_opt = kp.simulate(
        cl_opt, ek, th_arr, phi_exp,
        potential_config=kp.PotentialConfig(l_max=5, v0_override_eV=v0_opt),
        solver_config=solv_cfg, post_config=post_cfg,
    )
    calc_opt = np.asarray(sim_opt.intensity, dtype=np.float64).ravel()

    return {
        "name": "Sb/Ag(111) Sb 4d azimuthal (hv=80 eV)",
        "reference": "Cruguel et al., PRB 55, R16061 (1997)",
        "dataset": str(DATA_SBAG_TXT),
        "axis": "angle",
        "input_kind": "intensity",
        "vi": 10.0,
        "n_atoms": int(cl.n_atoms),
        "n_points": int(phi_exp.size),
        "exp_min": _rfloat(np.min(y_exp), 6),
        "exp_max": _rfloat(np.max(y_exp), 6),
        "R_P_dV0_0": _rfloat(rp_dv0_0, 5),
        "R_P_dV0_opt": _rfloat(rp_dv0_opt, 5),
        "RR": None,
        "best_params": {k: _rfloat(v, 5) for k, v in best_p.items()},
        "n_idp": _rfloat(fit_res.n_idp, 3),
        "elapsed_s": _rfloat(time.perf_counter() - t0, 3),
        "curves": {
            "x_label": "phi_deg",
            "x": _rlist(phi_exp, 2),
            "exp": _rlist(y_exp, 5),
            "calc_init": _rlist(calc0 / max(np.mean(calc0), 1e-30) * np.mean(y_exp), 5),
            "calc_opt": _rlist(calc_opt / max(np.mean(calc_opt), 1e-30) * np.mean(y_exp), 5),
        },
    }


# ---------------------------------------------------------------------------
# 2. h-BN/Ni(111) 1D PhD (hbnni-data.zip + Osterwalder 1995 / Muntwiler 2017)
# ---------------------------------------------------------------------------
def bench_hbnni_zip(dev: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with zipfile.ZipFile(DATA_HBNNI_ZIP, "r") as zf:
        xyz_lines = zf.read("export/hbnni0027xpd399.xyz").decode("utf-8").splitlines()[2:]
        syms, coords = [], []
        for ln in xyz_lines:
            p = ln.split()
            if len(p) >= 4:
                syms.append(p[0])
                coords.append([float(p[1]), float(p[2]), float(p[3])])
        etpi_lines = zf.read("export/hbnni-phd-exp-1d-modf.etpi").decode("utf-8").splitlines()
        es, chis = [], []
        for ln in etpi_lines:
            p = ln.split()
            if len(p) >= 4:
                es.append(float(p[0]))
                chis.append(float(p[3]))

    pos = np.array(coords, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos, axis=1)))
    e_all = np.array(es, dtype=np.float64)
    chi_all = np.array(chis, dtype=np.float64)

    cl = kp.Cluster(
        positions=pos, symbols=syms, emitter_index=em_idx,
        l_max=5, z_surf=0.0, V0_eV=10.0, temperature_K=300.0, core_level="1s",
    )
    pot_cfg = kp.PotentialConfig(l_max=5, v0_override_eV=10.0)
    solv_cfg = kp.SolverConfig(method="fgmres_p3_ord2", device=dev, tol=1e-6)

    # Simulate over full native range (strided nicely to ~35 energies)
    stride = max(1, e_all.size // 36)
    e_sim = e_all[::stride]
    sim = kp.simulate(cl, e_sim, [0.0], [0.0], potential_config=pot_cfg, solver_config=solv_cfg)
    chi_calc = _quad_chi(e_sim, np.asarray(sim.intensity, dtype=np.float64).ravel())
    chi_exp_on_sim = np.interp(e_sim, e_all, chi_all)

    # Keep signed chi within safe bounds check (input_kind="chi" accepts negative modulation)
    rp0, rp_opt, dv_opt, rr = _energy_shift_scan(
        e_sim, chi_calc, e_all, chi_all,
        input_kind="chi", vi=4.0, shifts=np.arange(-12.0, 12.5, 1.0),
    )
    # Build shifted curve for plotting
    calc_opt = np.interp(e_sim, e_sim + dv_opt, chi_calc)

    return {
        "name": "h-BN/Ni(111) N 1s 1D PhD (hbnni-data.zip)",
        "reference": "hbnni-data.zip export/hbnni-phd-exp-1d-modf.etpi (read-only zipfile)",
        "dataset": str(DATA_HBNNI_ZIP),
        "axis": "energy",
        "input_kind": "chi",
        "vi": 4.0,
        "n_atoms": int(cl.n_atoms),
        "n_points_exp": int(e_all.size),
        "n_points_sim": int(e_sim.size),
        "R_P_dV0_0": _rfloat(rp0, 5),
        "R_P_dV0_opt": _rfloat(rp_opt, 5),
        "dV0_opt_eV": _rfloat(dv_opt, 2),
        "RR": _rfloat(rr, 5),
        "elapsed_s": _rfloat(time.perf_counter() - t0, 3),
        "curves": {
            "x_label": "kinetic_eV",
            "x": _rlist(e_sim, 2),
            "exp_chi": _rlist(chi_exp_on_sim, 5),
            "calc_chi_init": _rlist(chi_calc, 5),
            "calc_chi_opt": _rlist(calc_opt, 5),
        },
    }


def bench_hbn_osterwalder_gap() -> Dict[str, Any]:
    """Score Osterwalder/Muntwiler solid h-BN JSON with explicit (104, 110) eV gap segmented."""
    t0 = time.perf_counter()
    d = json.loads(DATA_HBN_OSTER_JSON.read_text(encoding="utf-8"))
    c = d["curves"]
    e_raw = np.array(c["E"], dtype=np.float64)
    exp_raw = np.array(c["exp"], dtype=np.float64)
    fp_raw = np.array(c["fp"], dtype=np.float64)
    mt_raw = np.array(c["mt"], dtype=np.float64)

    # Insert explicit NaN at missing 107.0 eV so uniform pendry_rp segments [26..104] and [110..119] cleanly!
    gap_idx = int(np.searchsorted(e_raw, 107.0))
    e_seg = np.insert(e_raw, gap_idx, 107.0)
    exp_seg = np.insert(exp_raw, gap_idx, np.nan)
    fp_seg = np.insert(fp_raw, gap_idx, np.nan)
    mt_seg = np.insert(mt_raw, gap_idx, np.nan)

    rp_mt0, rr_mt = metrics.pendry_rp(e_seg, mt_seg, exp_seg, axis="energy", input_kind="chi", vi=4.0, return_rr=True)
    rp_fp0, rr_fp = metrics.pendry_rp(e_seg, fp_seg, exp_seg, axis="energy", input_kind="chi", vi=4.0, return_rr=True)

    # Also test dV0 shift symmetrically with explicit (104, 110) eV gap segmentation
    _, rp_mt_opt, dv_mt, _ = _energy_shift_scan(
        e_raw, mt_raw, e_raw, exp_raw, input_kind="chi", vi=4.0,
        shifts=np.arange(-20.0, 20.5, 1.0), gap_eV=107.0,
    )
    _, rp_fp_opt, dv_fp, _ = _energy_shift_scan(
        e_raw, fp_raw, e_raw, exp_raw, input_kind="chi", vi=4.0,
        shifts=np.arange(-20.0, 20.5, 1.0), gap_eV=107.0,
    )

    return {
        "name": "h-BN N 1s PhD (Osterwalder/Muntwiler, (104,110) eV gap)",
        "reference": "score_hbn_kept_step3.json (Muntwiler 2017 / Osterwalder 1995 protocol)",
        "dataset": str(DATA_HBN_OSTER_JSON),
        "axis": "energy",
        "input_kind": "chi",
        "vi": 4.0,
        "gap_eV": [104.0, 110.0],
        "n_points": int(e_raw.size),
        "R_P_dV0_0": _rfloat(rp_mt0, 5),
        "R_P_dV0_opt": _rfloat(rp_mt_opt, 5),
        "dV0_opt_eV": _rfloat(dv_mt, 2),
        "RR": _rfloat(rr_mt, 5),
        "fp_comparison": {
            "R_P_dV0_0": _rfloat(rp_fp0, 5),
            "R_P_dV0_opt": _rfloat(rp_fp_opt, 5),
            "dV0_opt_eV": _rfloat(dv_fp, 2),
            "RR": _rfloat(rr_fp, 5),
        },
        "source_r_chi_mt": _rfloat(d.get("R_mt"), 5),
        "source_r_chi_fp": _rfloat(d.get("R_fp"), 5),
        "elapsed_s": _rfloat(time.perf_counter() - t0, 3),
        "curves": {
            "x_label": "kinetic_eV",
            "x": _rlist(e_raw, 2),
            "exp_chi": _rlist(exp_raw, 5),
            "mt_chi": _rlist(mt_raw, 5),
            "fp_chi": _rlist(fp_raw, 5),
        },
    }


# ---------------------------------------------------------------------------
# 3. c(2x2)-CO/Ni(100) (Hoeft 2003)
# ---------------------------------------------------------------------------
def _build_coni100_atop(radius_A: float = 5.0, l_max: int = 6) -> kp.Cluster:
    a = 3.524
    h = a / 2.0
    c_pos = np.array([0.0, 0.0, 1.73], dtype=np.float64)
    o_pos = c_pos + np.array([0.0, 0.0, 1.13], dtype=np.float64)
    n = int(radius_A / h) + 3
    pos = [c_pos, o_pos]
    sym = ["C", "O"]
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            for k in range(-2 * n, 1):
                if (i + j + k) % 2:
                    continue
                p = np.array([i * h, j * h, k * h], dtype=np.float64)
                pos.append(p)
                sym.append("Ni")
    pos_arr = np.array(pos, dtype=np.float64)
    keep = np.linalg.norm(pos_arr - c_pos, axis=1) <= radius_A + 1e-9
    pos_arr = pos_arr[keep] - c_pos
    sym = [s for s, k in zip(sym, keep) if k]
    order = np.argsort(np.linalg.norm(pos_arr, axis=1), kind="stable")
    pos_arr = pos_arr[order]
    sym = [sym[k] for k in order]
    assert sym[0] == "C"
    return kp.Cluster(
        positions=pos_arr, symbols=sym, emitter_index=0,
        l_max=l_max, z_surf=-1.73, V0_eV=10.0, temperature_K=300.0, core_level="1s",
    )


def bench_coni100(dev: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rows = [r for r in csv.reader(ln for ln in open(DATA_CONI_CSV, "r", encoding="utf-8") if not ln.startswith("#"))]
    arr = np.array(rows[1:], dtype=np.float64)
    e_exp, chi_exp = arr[:, 0], arr[:, 1]

    cl = _build_coni100_atop(radius_A=5.0, l_max=6)
    e_sim = np.arange(70.0, 311.0, 4.0, dtype=np.float64)
    pot_cfg = kp.PotentialConfig(l_max=6, v0_override_eV=10.0)
    solv_cfg = kp.SolverConfig(method="fgmres_p3_ord2", device=dev, tol=1e-6)
    post_cfg = kp.PostConfig(pol_mode="fixed_linear", light_theta_deg=0.0, light_phi_deg=0.0)

    sim = kp.simulate(cl, e_sim, [0.0], [0.0], potential_config=pot_cfg, solver_config=solv_cfg, post_config=post_cfg)
    chi_calc = _quad_chi(e_sim, np.asarray(sim.intensity, dtype=np.float64).ravel())
    chi_exp_on_sim = np.interp(e_sim, e_exp, chi_exp)

    rp0, rp_opt, dv_opt, rr = _energy_shift_scan(
        e_sim, chi_calc, e_exp, chi_exp,
        input_kind="chi", vi=4.0, shifts=np.arange(-12.0, 12.5, 1.0),
    )
    chi_opt = np.interp(e_sim, e_sim + dv_opt, chi_calc)

    return {
        "name": "c(2x2)-CO/Ni(100) C 1s normal-emission PhD",
        "reference": "Hoeft et al., Surf. Sci. 540 (2003) 441, Fig. 4",
        "dataset": str(DATA_CONI_CSV),
        "axis": "energy",
        "input_kind": "chi",
        "vi": 4.0,
        "n_atoms": int(cl.n_atoms),
        "n_points_exp": int(e_exp.size),
        "n_points_sim": int(e_sim.size),
        "energy_range_eV": [_rfloat(e_exp.min(), 2), _rfloat(e_exp.max(), 2)],
        "R_P_dV0_0": _rfloat(rp0, 5),
        "R_P_dV0_opt": _rfloat(rp_opt, 5),
        "dV0_opt_eV": _rfloat(dv_opt, 2),
        "RR": _rfloat(rr, 5),
        "elapsed_s": _rfloat(time.perf_counter() - t0, 3),
        "curves": {
            "x_label": "kinetic_eV",
            "x": _rlist(e_sim, 2),
            "exp_chi": _rlist(chi_exp_on_sim, 5),
            "calc_chi_init": _rlist(chi_calc, 5),
            "calc_chi_opt": _rlist(chi_opt, 5),
        },
    }


# ---------------------------------------------------------------------------
# 4. CO/Fe(001) C1s/O1s polar scan (Saiki 1989)
# ---------------------------------------------------------------------------
def _build_cofe001_cluster(tau_deg: float = 55.0, z_C: float = 0.40, d_CO: float = 1.15, l_max: int = 8) -> kp.Cluster:
    fe_a = 2.8665
    tau = math.radians(tau_deg)
    c_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    o_pos = np.array([d_CO * math.sin(tau), 0.0, d_CO * math.cos(tau)], dtype=np.float64)
    # Fourfold hollow: 4 top-layer Fe at (+-a/2, +-a/2, -z_C) + 1 second-layer Fe directly below at (0, 0, -z_C - a/2)
    h = fe_a / 2.0
    fe_pos = [
        [h, h, -z_C],
        [-h, h, -z_C],
        [-h, -h, -z_C],
        [h, -h, -z_C],
        [0.0, 0.0, -z_C - h],
    ]
    pos = np.vstack([c_pos[None, :], o_pos[None, :], np.array(fe_pos, dtype=np.float64)])
    syms = ["C", "O", "Fe", "Fe", "Fe", "Fe", "Fe"]
    return kp.Cluster(
        positions=pos, symbols=syms, emitter_index=0,
        l_max=l_max, z_surf=-z_C, V0_eV=10.0, temperature_K=300.0, core_level="1s",
    )


def bench_cofe001(dev: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw = np.loadtxt(DATA_COFE_TXT)
    th_all, y_all = raw[:, 0], raw[:, 1]
    # Keep positive polar branch (0..max) for korringa's standard theta >= 0 convention
    m_pos = th_all >= 0.0
    th_exp = th_all[m_pos]
    y_exp = y_all[m_pos]
    ek = 1202.0

    pot_cfg = kp.PotentialConfig(l_max=8, v0_override_eV=10.0)
    solv_cfg = kp.SolverConfig(method="dense_lu", device=dev, tol=1e-6)
    post_cfg = kp.PostConfig(pol_mode="unpolarized", light_theta_deg=55.0, light_phi_deg=0.0)
    doms = [0.0, 90.0, 180.0, 270.0]

    def _eval_tau(tau_deg: float) -> Tuple[np.ndarray, float]:
        cl = _build_cofe001_cluster(tau_deg=tau_deg, z_C=0.40, d_CO=1.15, l_max=8)
        sim = kp.simulate(
            cl, ek, th_exp, np.zeros_like(th_exp),
            potential_config=pot_cfg, solver_config=solv_cfg, post_config=post_cfg,
            rotations_deg=doms,
        )
        i_tot = np.asarray(sim.intensity, dtype=np.float64).ravel()
        i_dir = np.asarray(sim.intensity_direct, dtype=np.float64).ravel()
        ratio = i_tot / np.where(i_dir > 1e-30, i_dir, np.mean(i_tot))
        rp = float(metrics.pendry_rp(th_exp, ratio, y_exp, axis="angle", input_kind="intensity", vi=10.0))
        return ratio, rp

    r_init, rp_init = _eval_tau(55.0)
    best_tau, best_rp, best_r = 55.0, rp_init, r_init
    for tau in np.arange(40.0, 70.5, 5.0):
        r_t, rp_t = _eval_tau(float(tau))
        if math.isfinite(rp_t) and rp_t < best_rp:
            best_tau, best_rp, best_r = float(tau), rp_t, r_t

    return {
        "name": "CO/Fe(001) C 1s / O 1s polar scan [100] (1202 eV)",
        "reference": "Saiki et al., PRL 63, 283 (1989)",
        "dataset": str(DATA_COFE_TXT),
        "axis": "angle",
        "input_kind": "intensity",
        "vi": 10.0,
        "polar_start_raw_deg": _rfloat(th_all.min(), 3),
        "n_atoms": 7,
        "n_points_raw": int(th_all.size),
        "n_points_scored": int(th_exp.size),
        "R_P_dV0_0": _rfloat(rp_init, 5),
        "R_P_dV0_opt": _rfloat(best_rp, 5),
        "tau_init_deg": 55.0,
        "tau_opt_deg": _rfloat(best_tau, 2),
        "RR": None,
        "elapsed_s": _rfloat(time.perf_counter() - t0, 3),
        "curves": {
            "x_label": "theta_deg",
            "x": _rlist(th_exp, 2),
            "exp": _rlist(y_exp, 5),
            "calc_init": _rlist(r_init / max(np.mean(r_init), 1e-30) * np.mean(y_exp), 5),
            "calc_opt": _rlist(best_r / max(np.mean(best_r), 1e-30) * np.mean(y_exp), 5),
        },
    }


# ---------------------------------------------------------------------------
# 5. BLG/SiC(0001) 5-polar azimuthal (Razado-Colambo 2018)
# ---------------------------------------------------------------------------
def _build_blg_cluster(radius_A: float = 6.5, emitter_layer: str = "top", sublattice: str = "A", l_max: int = 5) -> kp.Cluster:
    """Construct AB-stacked bilayer graphene cluster centered on emitter C atom."""
    a = 2.46
    d_layer = 3.48
    a1 = np.array([a, 0.0, 0.0], dtype=np.float64)
    a2 = np.array([a * 0.5, a * math.sqrt(3.0) * 0.5, 0.0], dtype=np.float64)
    b_shift = (a1 + a2) / 3.0  # C-C bond vector (length a/sqrt(3) = 1.42 A)
    pts = []
    for n1 in range(-5, 6):
        for n2 in range(-5, 6):
            r_cell = n1 * a1 + n2 * a2
            # Top layer (z = 0): A at r_cell, B at r_cell + b_shift
            pts.append((r_cell + np.array([0.0, 0.0, 0.0]), "top", "A"))
            pts.append((r_cell + b_shift, "top", "B"))
            # Bottom AB layer (z = -d_layer): A directly below top A, B shifted by -b_shift
            pts.append((r_cell + np.array([0.0, 0.0, -d_layer]), "bot", "A"))
            pts.append((r_cell - b_shift + np.array([0.0, 0.0, -d_layer]), "bot", "B"))

    # Find emitter matching (emitter_layer, sublattice) nearest origin
    z_target = 0.0 if emitter_layer == "top" else -d_layer
    em_origin = np.array([0.0, 0.0, z_target])
    if sublattice == "B":
        em_origin += b_shift if emitter_layer == "top" else (-b_shift)

    kept = []
    em_idx = 0
    best_d = 1e9
    for p, _lay, _sub in pts:
        rel = p - em_origin
        d = float(np.linalg.norm(rel))
        if d <= radius_A:
            if d < best_d:
                best_d = d
                em_idx = len(kept)
            kept.append(rel)

    pos = np.array(kept, dtype=np.float64)
    syms = ["C"] * len(pos)
    return kp.Cluster(
        positions=pos, symbols=syms, emitter_index=em_idx,
        l_max=l_max, z_surf=0.0 if emitter_layer == "top" else -d_layer,
        V0_eV=10.0, temperature_K=300.0, core_level="1s",
    )


def bench_blg_sic(dev: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw = np.loadtxt(DATA_BLG_TXT)
    az_exp = raw[:, 0]
    y_raw = raw[:, 1:]  # 5 strictly negative columns!
    polar_angles = np.array([37.5, 32.7, 26.7, 20.2, 12.2], dtype=np.float64)
    ek = 326.1
    v0 = 10.0
    lam_A = 7.0
    d_layer = 3.48

    # Normalize each negative trace cleanly into positive [0.5, 1.5] centered at 1.0
    # (preserves exact modulation phase & relative derivative without negative intensities!)
    y_pos = np.empty_like(y_raw)
    raw_ranges = []
    for k in range(5):
        col = y_raw[:, k]
        c_min, c_max = float(col.min()), float(col.max())
        span = max(c_max - c_min, 1e-12)
        y_pos[:, k] = 1.0 + 0.5 * ((col - float(np.mean(col))) / (0.5 * span))
        raw_ranges.append([round(c_min, 2), round(c_max, 2)])

    # Simulate periodic 0..119 deg (1 deg step) once per emitter type for all 5 polar angles
    phi_per = np.arange(0.0, 120.0, 1.0, dtype=np.float64)
    pot_cfg = kp.PotentialConfig(l_max=5, v0_override_eV=v0)
    solv_cfg = kp.SolverConfig(method="fgmres_p3_ord2", device=dev, tol=1e-5)
    post_cfg = kp.PostConfig(pol_mode="fixed_linear", light_theta_deg=45.0)

    # Sum over A & B sublattices of top layer + IMFP-attenuated bottom layer
    p_total = np.zeros((5, phi_per.size), dtype=np.float64)
    u = v0 / (ek + v0)
    th_int = np.arcsin(np.sqrt(np.clip(np.sin(np.radians(polar_angles)) ** 2 * (1.0 - u), 0.0, 1.0)))
    rho = np.exp(-d_layer / (lam_A * np.cos(th_int)))

    cl_ref_n = 0
    for lay, weight_vec in (("top", np.ones(5)), ("bot", rho)):
        for sub in ("A", "B"):
            cl = _build_blg_cluster(radius_A=6.0, emitter_layer=lay, sublattice=sub, l_max=5)
            cl_ref_n = cl.n_atoms
            th_grid = np.repeat(polar_angles, phi_per.size)
            ph_grid = np.tile(phi_per, polar_angles.size)
            sim = kp.simulate(cl, ek, th_grid, ph_grid, potential_config=pot_cfg, solver_config=solv_cfg, post_config=post_cfg)
            inten = np.asarray(sim.intensity, dtype=np.float64).reshape(5, phi_per.size)
            p_total += weight_vec[:, None] * inten

    # Compare at phi0 = 0 first, then scan best azimuthal alignment phi0 in [0, 120) deg
    def _score_phi0(phi0: float, mirror: float = 1.0) -> Tuple[float, List[float]]:
        rps = []
        for k in range(5):
            psi = (mirror * (az_exp - phi0)) % 120.0
            calc_k = np.interp(psi, phi_per, p_total[k], period=120.0)
            rp_k = float(metrics.pendry_rp(az_exp, calc_k, y_pos[:, k], axis="angle", input_kind="intensity", vi=10.0))
            rps.append(rp_k)
        return float(np.mean(rps)), rps

    rp0_mean, rp0_list = _score_phi0(0.0, 1.0)
    best_rp, best_phi0, best_mir, best_list = rp0_mean, 0.0, 1.0, rp0_list
    for mir in (1.0, -1.0):
        for phi0 in np.arange(0.0, 120.0, 2.0):
            rm, rl = _score_phi0(float(phi0), mir)
            if math.isfinite(rm) and rm < best_rp:
                best_rp, best_phi0, best_mir, best_list = rm, float(phi0), mir, rl

    # Save representative trace (37.5 deg) for plotting
    psi_opt = (best_mir * (az_exp - best_phi0)) % 120.0
    calc_37_init = np.interp(az_exp % 120.0, phi_per, p_total[0], period=120.0)
    calc_37_opt = np.interp(psi_opt, phi_per, p_total[0], period=120.0)

    return {
        "name": "BLG/SiC(0001) C 1s azimuthal (326.1 eV, 5 polar)",
        "reference": "Razado-Colambo et al., Sci. Rep. 8, 10190 (2018), Fig. 6",
        "dataset": str(DATA_BLG_TXT),
        "axis": "angle",
        "input_kind": "intensity",
        "normalization": "baseline-shifted per trace: 1.0 + 0.5 * (y - mean(y)) / (0.5 * (max - min)) -> [0.5, 1.5]",
        "raw_col_ranges": raw_ranges,
        "polar_angles_deg": polar_angles.tolist(),
        "vi": 10.0,
        "n_atoms": int(cl_ref_n),
        "n_points_per_trace": int(az_exp.size),
        "R_P_dV0_0": _rfloat(rp0_mean, 5),
        "R_P_dV0_opt": _rfloat(best_rp, 5),
        "best_phi0_deg": _rfloat(best_phi0, 2),
        "best_mirror": float(best_mir),
        "per_polar_R_P_init": [_rfloat(x, 5) for x in rp0_list],
        "per_polar_R_P_opt": [_rfloat(x, 5) for x in best_list],
        "RR": None,
        "elapsed_s": _rfloat(time.perf_counter() - t0, 3),
        "curves": {
            "x_label": "phi_deg",
            "trace_polar_deg": 37.5,
            "x": _rlist(az_exp, 2),
            "exp": _rlist(y_pos[:, 0], 5),
            "calc_init": _rlist(calc_37_init / max(np.mean(calc_37_init), 1e-30), 5),
            "calc_opt": _rlist(calc_37_opt / max(np.mean(calc_37_opt), 1e-30), 5),
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="korringa v0.4.0 Pub 1 real experimental benchmarks")
    parser.add_argument("--out", type=str, default=str(_BENCH_DIR / "data" / "pub1_experimental.json"))
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    dev = _best_device()
    print(f"=== Phase 3: korringa v0.4.0 Real Experimental Benchmarks (device={dev}) ===", flush=True)

    datasets: Dict[str, Any] = {}
    for key, fn in (
        ("Sb_Ag111_Cruguel1997", lambda: bench_sbag111(dev)),
        ("hBN_Ni111_zip_1D_PhD", lambda: bench_hbnni_zip(dev)),
        ("hBN_Osterwalder1995_gap", bench_hbn_osterwalder_gap),
        ("CO_Ni100_Hoeft2003", lambda: bench_coni100(dev)),
        ("CO_Fe001_Saiki1989", lambda: bench_cofe001(dev)),
        ("BLG_SiC0001_Razado2018", lambda: bench_blg_sic(dev)),
    ):
        print(f"  [exp] Running {key}...", flush=True)
        try:
            res = fn()
            datasets[key] = res
            print(
                f"    -> R_P(dV0=0)={res['R_P_dV0_0']} | R_P(dV0_opt)={res['R_P_dV0_opt']} | "
                f"RR={res.get('RR')} | {res['elapsed_s']:.2f}s",
                flush=True,
            )
        except Exception as exc:
            datasets[key] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            print(f"    [ERROR] {key}: {exc}", file=sys.stderr, flush=True)

    report: Dict[str, Any] = {
        "schema": "korringa.pub1_experimental/v1",
        "korringa_version": kp.__version__,
        "device_requested": dev,
        "metric": "uniform pole-free korringa.metrics.pendry_rp (R_P(dV0=0) first, R_P(dV0_opt) second, RR alongside for energy scans)",
        "datasets": datasets,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
    }

    ok, checks = thresholds.check_report(report, require_all_tracks=False)
    report["global_finite_ok"] = bool(ok)
    if not ok:
        for c in checks:
            if not c.passed:
                print(f"[FAIL] {c.check_id}: {c.observed} ({c.detail})", file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {report['total_elapsed_s']:.2f}s (global_finite_ok={ok})", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
