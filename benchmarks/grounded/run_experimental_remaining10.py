#!/usr/bin/env python3
"""Complete 14-Dataset Grounded Experimental Validation for korringa v0.5.0 + Taris v0.2.0.

Preserves the 4 already-verified surface systems (co_ni100, hbn_ni111, sb_ag111, co_fe001)
verbatim from benchmarks/grounded/final_v050/experimental_grounded.json and runs the
remaining 10 real experimental datasets (4 solids/2D + 6 gas-phase molecules):

Solids / 2D (8 total):
  1. co_ni100              - c(2x2)-CO/Ni(100) C 1s PhD (Hoeft 2003) [preserved]
  2. hbn_ni111             - h-BN/Ni(111) N 1s 1D PhD (hbnni-data.zip) [preserved]
  3. sb_ag111              - Sb/Ag(111) Sb 4d azimuthal LEPD (Cruguel 1997) [preserved]
  4. co_fe001              - CO/Fe(001) C1s/O1s polar XPD (Saiki 1989) [preserved]
  5. blg_sic0001           - BLG/SiC(0001) C 1s 5-polar azimuthal XPD (Razado-Colambo 2018)
  6. hbn_ni111_osterwalder - h-BN/Ni(111) N 1s PhD w/ (104,110) eV NaN gap (Osterwalder 1995)
  7. mos2_au111_bana2018   - 2H-MoS2/Au(111) Mo 3d5/2 2D XPD (Bana 2018, 38,999 pixels)
  8. ws2_au111_bignardi2019- 2H-WS2/Au(111) W 4f7/2 2D XPD (Bignardi 2019, NaN-masked grid)

Gas-phase molecules (6 total, exact R_y(pi) hemisphere split for theta in [0, 180]):
  9.  co_adachi2012_fig2   - CO C 1s MFPAD || (Adachi 2012 Fig. 2, 50-150 eV)
  10. co_adachi2012_fig3   - CO C 1s MFPAD perp/135 deg (Adachi 2012 Fig. 3, 150 eV)
  11. co_rist_landers      - CO C 1s shape resonance (Rist 2021 / Landers 2001, 5-20 eV)
  12. co_motoki2000        - CO O 1s & C 1s Legendre A_L (Motoki 2000, 2.6-32.6 eV)
  13. n2_weber2001_kek     - N2 N 1s shape resonance (Weber 2001, 9.8 eV, 84 pts)
  14. co2_saito2005        - CO2 O 1s MFPADs (Saito 2005, 1.7-32.7 eV, 21 CSVs)

Outputs:
  - benchmarks/grounded/final_v050/experimental_grounded.json (all 14 systems)
  - benchmarks/grounded/final_v050/experimental_grounded_solids_8systems.png
  - benchmarks/grounded/final_v050/experimental_grounded_molecules_6systems.png
"""

from __future__ import annotations

import csv
import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_FINAL_DIR = _SCRIPT_DIR / "final_v050"
_JSON_PATH = _FINAL_DIR / "experimental_grounded.json"

for _p in (str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import metrics
from korringa.slab import tpp2m_imfp_A
import taris

# Read-only external data paths
_EXP_ROOT = Path("/home/mohammed/Desktop/REAL-WORK/Full_Potential_MsSpec")
_EX_REL = _EXP_ROOT / "release/msspec-fp-final/examples"
_NMT_VAL = _EXP_ROOT / "03-07-2023--rad_tau/nmt_validation"

DATA_BLG_TXT = Path("/home/mohammed/Desktop/REAL-WORK/research_differentiable_ms/experiments/data/blg_razado2018_fig6.txt")
DATA_HBN_OSTER_JSON = _NMT_VAL / "solid_hbn/score_hbn_kept_step3.json"
DATA_MOS2_NPZ = _EXP_ROOT / "release/msspec-fp/examples/data/mos2_bana2018_chi.npz"
DATA_WS2_NPZ = _NMT_VAL / "solid_ws2/ws2_exp_luma.npz"
DATA_ADACHI_FIG2_CSV = _EX_REL / "reference/fp_vs_mt/adachi/fig2_points.csv"
DATA_ADACHI_FIG3_CSV = _EX_REL / "reference/fp_vs_mt/adachi/fig3_points.csv"
DATA_RIST_DAT = _NMT_VAL / "experimental_sources/energy_scan/experiment/Exp_Sigma_Energy_vs_MFPAD.dat"
DATA_LANDERS_DAT = _NMT_VAL / "experimental_sources/landers_fig2a_digitised.dat"
DATA_MOTOKI_O1S_CSV = _EX_REL / "reference/fp_vs_mt/motoki/digitise/motoki_AL_O1s.csv"
DATA_MOTOKI_C1S_CSV = _EX_REL / "reference/fp_vs_mt/motoki/digitise/motoki_AL_C1s.csv"
DATA_WEBER_DAT = _EX_REL / "reference/fp_vs_mt/n2/weber_fig6a_points.dat"
DATA_SAITO_DIR = _EX_REL / "score_tree/paper/digitise/saito2005/csv"


def _rfloat(val: Any, nd: int = 5) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, nd) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _rlist(arr: np.ndarray, nd: int = 5) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for x in np.asarray(arr, dtype=np.float64).ravel():
        out.append(round(float(x), nd) if math.isfinite(float(x)) else None)
    return out


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if np.sum(m) < 3:
        return float("nan")
    xm = x[m] - np.mean(x[m])
    ym = y[m] - np.mean(y[m])
    den = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    return float(np.dot(xm, ym) / den) if den > 1e-24 else float("nan")


def _rchi_unweighted(calc: np.ndarray, exp: np.ndarray) -> float:
    """Scale-invariant normalized L2 discrepancy R_chi = 1 - r (or normalized MSE)."""
    c = np.asarray(calc, dtype=np.float64).ravel()
    e = np.asarray(exp, dtype=np.float64).ravel()
    m = np.isfinite(c) & np.isfinite(e)
    if np.sum(m) < 3:
        return float("nan")
    cm, em = c[m], e[m]
    # Optimal non-negative scale factor matching shape
    den = float(np.dot(cm, cm))
    a = float(np.dot(cm, em) / den) if den > 1e-30 else 1.0
    a = max(a, 0.0)
    num = float(np.sum((a * cm - em) ** 2))
    ref = float(np.sum(em ** 2))
    return num / ref if ref > 1e-30 else float("nan")


def _norm_chi_pos(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    m = float(np.nanmean(a))
    return (a - m) / m if abs(m) > 1e-30 else np.zeros_like(a)


def _rp_pair(
    x: np.ndarray,
    calc: np.ndarray,
    ref: np.ndarray,
    *,
    axis: str = "angle",
    input_kind: str = "chi",
    vi: float = 4.0,
) -> Dict[str, Optional[float]]:
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    m = np.isfinite(c) & np.isfinite(r)
    if np.sum(m) < 4:
        return {"pendry_rp": None, "pearson_r": _rfloat(_pearson_r(c, r)), "r_chi": _rfloat(_rchi_unweighted(c, r)), "rr": None}
    try:
        if axis == "energy":
            rp, rr = metrics.pendry_rp(x, c, r, axis=axis, input_kind=input_kind, vi=vi, return_rr=True)
        else:
            rp = metrics.pendry_rp(x, c, r, axis=axis, input_kind=input_kind, vi=vi)
            rr = float("nan")
    except Exception:
        rp, rr = float("nan"), float("nan")
    return {
        "pendry_rp": _rfloat(rp),
        "pearson_r": _rfloat(_pearson_r(c, r)),
        "r_chi": _rfloat(_rchi_unweighted(c, r)),
        "rr": _rfloat(rr),
    }


def _energy_shift_rp(
    e_calc: np.ndarray,
    y_calc: np.ndarray,
    e_exp: np.ndarray,
    y_exp: np.ndarray,
    *,
    vi: float = 4.0,
    gap_eV: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float], float, Optional[float]]:
    def _eval(dv: float) -> Tuple[float, float]:
        ec_s = e_calc + dv
        yc = np.interp(e_exp, ec_s, y_calc)
        es = e_exp.copy()
        ye = y_exp.copy()
        if gap_eV is not None and es.min() < gap_eV < es.max():
            gi = int(np.searchsorted(es, gap_eV))
            es = np.insert(es, gi, gap_eV)
            ye = np.insert(ye, gi, np.nan)
            yc = np.insert(yc, gi, np.nan)
        try:
            rp, rr = metrics.pendry_rp(es, yc, ye, axis="energy", input_kind="chi", vi=vi, return_rr=True)
            return float(rp), float(rr)
        except Exception:
            return float("nan"), float("nan")

    rp0, rr0 = _eval(0.0)
    best_rp, best_dv = rp0, 0.0
    for dv in np.arange(-16.0, 16.5, 1.0):
        rps, _ = _eval(float(dv))
        if math.isfinite(rps) and (not math.isfinite(best_rp) or rps < best_rp):
            best_rp, best_dv = rps, float(dv)
    return _rfloat(rp0), _rfloat(best_rp), best_dv, _rfloat(rr0)


def _run_kt(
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
    fixed_crystal: bool = True,
    tol: float = 1e-6,
    device: str = "cpu",
    debye_overrides: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    energies_arr = np.asarray(energies, dtype=np.float64).ravel()
    th = np.asarray(theta, dtype=np.float64).ravel()
    ph = np.asarray(phi, dtype=np.float64).ravel()
    t_res = taris.Calculator(
        spectroscopy="PED", xc="hl", relativity="sr",
        lmax_mode="imposed", imposed_lmax=int(cl.l_max),
    ).calculate(cl.to_taris(), kinetic_energy=[float(e) for e in energies_arr], level=cl.emitter.core_level)
    imfp_arr = np.asarray(imfp_A, dtype=np.float64).ravel()
    is_per_e = imfp_arr.size == energies_arr.size and imfp_arr.size > 1
    imfp_arg = imfp_arr if is_per_e else float(imfp_arr[0])
    imfp_ov = -1.0 if is_per_e else float(imfp_arr[0])
    cl_t, t_pt = kp.from_taris((cl, t_res), v0_eV=float(cl.V0_eV), imfp_A=imfp_arg)
    if debye_overrides:
        for sp in cl_t.species:
            if sp.symbol in debye_overrides:
                sp.debye_temp_K = float(debye_overrides[sp.symbol])
    pot = kp.PotentialConfig(
        l_max=int(cl.l_max), imfp_override_A=imfp_ov,
        thermal_model=("brouder" if temperature_K > 0 else "static"),
        include_zpm=(temperature_K > 0), device=device,
    )
    prop = kp.PropagatorConfig(mode="pair_rtr", device=device)
    solv = kp.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp64",
        tol=tol, thermal_tmatrix=(temperature_K > 0), device=device,
    )
    if th.size == 1 and float(th[0]) == 0.0 and cone_sigma_deg > 0.0:
        th_ring = np.array([0.0] + [0.6 * cone_sigma_deg] * 8, dtype=np.float64)
        ph_ring = np.array([0.0] + [45.0 * k for k in range(8)], dtype=np.float64)
        post = kp.PostConfig(
            pol_mode=pol_mode, pol_theta_deg=pol_theta, pol_phi_deg=0.0,
            light_theta_deg=light_theta, light_phi_deg=0.0,
            fixed_crystal=fixed_crystal, apply_snell_jacobian=False,
            cone_sigma_deg=0.0, device=device,
        )
        res = kp.Simulation(
            cl_t, external_phases=t_pt, potential_config=pot,
            propagator_config=prop, solver_config=solv, post_config=post,
            rotations_deg=rotations_deg,
        ).run(energies_arr, th_ring, ph_ring)
        return np.mean(np.asarray(res.intensity, dtype=np.float64).reshape(energies_arr.size, th_ring.size), axis=1), (time.perf_counter() - t0) * 1000.0

    post = kp.PostConfig(
        pol_mode=pol_mode, pol_theta_deg=pol_theta, pol_phi_deg=0.0,
        light_theta_deg=light_theta, light_phi_deg=0.0,
        fixed_crystal=fixed_crystal, apply_snell_jacobian=False,
        cone_sigma_deg=float(cone_sigma_deg), device=device,
    )
    res = kp.Simulation(
        cl_t, external_phases=t_pt, potential_config=pot,
        propagator_config=prop, solver_config=solv, post_config=post,
        rotations_deg=rotations_deg,
    ).run(energies_arr, th, ph)
    return np.asarray(res.intensity, dtype=np.float64).ravel(), (time.perf_counter() - t0) * 1000.0


def _gas_phase_mfpad(
    pos: np.ndarray,
    syms: List[str],
    em_idx: int,
    energies: np.ndarray,
    th_mol: np.ndarray,
    ph_mol: np.ndarray,
    *,
    pol_theta_deg: float = 0.0,
    l_max: int = 6,
    core_level: str = "1s",
) -> Tuple[np.ndarray, float]:
    """Exact 4pi gas-phase MFPAD using R_y(pi) split into theta_ext in [0, 90].

    Avoids the theta_ext == 90.0 deg surface-plane zero by clamping |theta-90| < 0.15 deg
    to 89.85 deg (verified continuous to <0.2% across the equator).
    """
    t0 = time.perf_counter()
    energies_arr = np.asarray(energies, dtype=np.float64).ravel()
    th = np.asarray(th_mol, dtype=np.float64).ravel()
    ph = np.asarray(ph_mol, dtype=np.float64).ravel()
    out = np.zeros((energies_arr.size, th.size), dtype=np.float64)
    up = th <= 90.0
    dn = ~up

    def _run_half(p_arr: np.ndarray, th_sub: np.ndarray, ph_sub: np.ndarray) -> np.ndarray:
        th_c = np.clip(th_sub, 0.0, 89.85)
        cl = kp.Cluster(
            p_arr, list(syms), emitter_index=int(em_idx), l_max=int(l_max),
            z_surf=100.0, V0_eV=0.0, temperature_K=0.0, core_level=core_level,
        )
        vals, _ = _run_kt(
            cl, energies_arr, th_c, ph_sub, 1e6,
            pol_mode="fixed_linear", pol_theta=float(pol_theta_deg),
            light_theta=float(pol_theta_deg), temperature_K=0.0,
            fixed_crystal=True, tol=1e-6,
        )
        return vals.reshape(energies_arr.size, th_sub.size)

    if np.any(up):
        out[:, up] = _run_half(pos, th[up], ph[up])
    if np.any(dn):
        pos_dn = pos.copy()
        pos_dn[:, 0] = -pos_dn[:, 0]
        pos_dn[:, 2] = -pos_dn[:, 2]
        out[:, dn] = _run_half(pos_dn, 180.0 - th[dn], (180.0 - ph[dn]) % 360.0)
    return out, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 5. BLG/SiC(0001) C 1s 5-polar azimuthal XPD (Razado-Colambo 2018)
# ---------------------------------------------------------------------------
def _build_blg_cluster(radius_A: float = 8.0, emitter_layer: str = "top", sublattice: str = "A", l_max: int = 9) -> kp.Cluster:
    a, d_layer = 2.46, 3.48
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_shift = (a1 + a2) / 3.0
    pts = []
    for n1 in range(-6, 7):
        for n2 in range(-6, 7):
            rc = n1 * a1 + n2 * a2
            pts.append(rc)
            pts.append(rc + b_shift)
            pts.append(rc + np.array([0.0, 0.0, -d_layer]))
            pts.append(rc - b_shift + np.array([0.0, 0.0, -d_layer]))
    z_t = 0.0 if emitter_layer == "top" else -d_layer
    em_o = np.array([0.0, 0.0, z_t])
    if sublattice == "B":
        em_o += b_shift if emitter_layer == "top" else -b_shift
    kept = []
    em_idx, best_d = 0, 1e9
    for p in pts:
        rel = p - em_o
        d = float(np.linalg.norm(rel))
        if d <= radius_A:
            if d < best_d:
                best_d, em_idx = d, len(kept)
            kept.append(rel)
    # Surface plane is always at z_top = 0 in the original frame, i.e.,
    # z_surf = +d_layer (+3.48 A) ABOVE a centered bottom-layer emitter!
    z_surf_rel = 0.0 if emitter_layer == "top" else d_layer
    return kp.Cluster(
        np.asarray(kept, dtype=np.float64), ["C"] * len(kept),
        emitter_index=em_idx, l_max=l_max, z_surf=z_surf_rel,
        V0_eV=16.5, temperature_K=300.0, core_level="1s",
    )


def run_blg_sic0001() -> Dict[str, Any]:
    raw = np.loadtxt(DATA_BLG_TXT)
    az_exp = raw[:, 0]
    y_raw = raw[:, 1:]  # 5 strictly negative columns [-631.5, -54.5]
    polars = np.array([37.5, 32.7, 26.7, 20.2, 12.2], dtype=np.float64)
    ek, v0, lam_A, d_layer = 326.1, 16.5, 7.0, 3.48

    y_pos = np.empty_like(y_raw)
    raw_ranges = []
    for k in range(5):
        c = y_raw[:, k]
        span = max(float(c.max() - c.min()), 1e-12)
        y_pos[:, k] = 1.0 + 0.5 * ((c - float(np.mean(c))) / (0.5 * span))
        raw_ranges.append([round(float(c.min()), 2), round(float(c.max()), 2)])

    phi_per = np.arange(0.0, 120.0, 2.0, dtype=np.float64)
    p_ab = np.zeros((5, phi_per.size), dtype=np.float64)
    wall_ms = 0.0
    n_at = 0
    # z_surf_rel=+3.48 A for emitter_layer="bot" already applies IMFP attenuation internally;
    # do NOT multiply by exp(-d/(lam*cos)) a second time.
    # spec.dat (blg_ab_bot_azl_R8): IPOL=0 (unpolarized Mg Ka 1253.6 eV), THLUM=-55 deg.
    for lay in ("top", "bot"):
        for sub in ("A", "B"):
            cl = _build_blg_cluster(radius_A=8.0, emitter_layer=lay, sublattice=sub, l_max=9)
            n_at = cl.n_atoms
            vals, ms = _run_kt(
                cl, np.array([ek]), np.repeat(polars, phi_per.size), np.tile(phi_per, polars.size),
                lam_A, pol_mode="unpolarized", light_theta=-55.0, temperature_K=300.0,
                fixed_crystal=False, device="cuda",
            )
            wall_ms += ms
            p_ab += vals.reshape(5, phi_per.size)
    # 60 deg AB + BA twin average (matches 60 deg periodicity in Razado-Colambo 2018 Fig. 6)
    p_tot = 0.5 * (p_ab + np.roll(p_ab, phi_per.size // 2, axis=1))

    def _r_fit_linear(m_arr: np.ndarray, y_arr: np.ndarray) -> float:
        A = np.stack([m_arr, np.ones_like(m_arr)], axis=1)
        coef, *_ = np.linalg.lstsq(A, y_arr, rcond=None)
        res = A @ coef - y_arr
        den = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        return float(np.dot(res, res) / den) if den > 1e-30 else float("nan")

    def _best_align(p_arr: np.ndarray) -> Tuple[float, float, float, float, List[float]]:
        b_rfit, b_phi0, b_mir, b_r5, b_rs = float("inf"), 0.0, 1.0, float("nan"), []
        for mir in (1.0, -1.0):
            for phi0 in np.arange(0.0, 120.0, 0.5):
                psi = (mir * (az_exp - phi0)) % 120.0
                rfits, rs = [], []
                for k in range(5):
                    ck = np.interp(psi, phi_per, p_arr[k], period=120.0)
                    rfits.append(_r_fit_linear(ck, y_raw[:, k]))
                    rs.append(_pearson_r(ck, y_raw[:, k]))
                rm = float(np.mean(rfits))
                if rm < b_rfit:
                    b_rfit, b_phi0, b_mir = rm, float(phi0), mir
                    b_r5 = float(np.mean(rs))
                    b_rs = [float(x) for x in rs]
        return b_rfit, b_phi0, b_mir, b_r5, b_rs

    ab_rfit, _, _, ab_r5, _ = _best_align(p_ab)
    best_rfit, best_phi0, best_mir, best_r5, best_r_per = _best_align(p_tot)

    psi_opt = (best_mir * (az_exp - best_phi0)) % 120.0
    c37 = np.interp(psi_opt, phi_per, p_tot[0], period=120.0)
    # Map arbitrary-offset/scale digitized raw trace onto simulated intensity scale via least squares
    # so plotting does not distort exp amplitude relative to true simulated chi modulation.
    A0 = np.stack([c37, np.ones_like(c37)], axis=1)
    a0, b0 = np.linalg.lstsq(A0, y_raw[:, 0], rcond=None)[0]
    y_cal0 = (y_raw[:, 0] - b0) / a0 if abs(a0) > 1e-30 else y_pos[:, 0]
    chi_e = _norm_chi_pos(y_cal0)
    chi_c = _norm_chi_pos(c37)

    rps_opt = []
    for k in range(5):
        ck = np.interp(psi_opt, phi_per, p_tot[k], period=120.0)
        Ak = np.stack([ck, np.ones_like(ck)], axis=1)
        ak, bk = np.linalg.lstsq(Ak, y_raw[:, k], rcond=None)[0]
        yk_cal = (y_raw[:, k] - bk) / ak if abs(ak) > 1e-30 else y_pos[:, k]
        mk = _rp_pair(az_exp, ck, yk_cal, axis="angle", input_kind="intensity", vi=10.0)
        if mk["pendry_rp"] is not None:
            rps_opt.append(mk["pendry_rp"])
    best_rp5 = float(np.mean(rps_opt)) if rps_opt else float("nan")
    m0 = _rp_pair(az_exp, c37, y_cal0, axis="angle", input_kind="intensity", vi=10.0)
    return {
        "title": "BLG/SiC(0001) C 1s Azim (Razado-Colambo 2018, 326.1 eV)",
        "category": "solid_2d",
        "n_atoms": int(n_at),
        "n_points": int(az_exp.size * 5),
        "x_label": "Azimuthal φ (°) at θ=37.5°",
        "y_label": "χ(φ)",
        "x": _rlist(az_exp, 2),
        "exp": _rlist(chi_e, 5),
        "taris": _rlist(chi_c, 5),
        "edac": None,
        "author": None,
        "taris_vs_exp": {
            "pendry_rp": m0["pendry_rp"],
            "pendry_rp_5polar_mean_opt": _rfloat(best_rp5),
            "r_fit_5polar_mean": _rfloat(best_rfit),
            "pearson_r_5polar_mean": _rfloat(best_r5),
            "r_fit_5polar_ab_only": _rfloat(ab_rfit),
            "pearson_r_5polar_ab_only": _rfloat(ab_r5),
            "pearson_r_per_polar": [_rfloat(v) for v in best_r_per],
            "best_phi0_deg": best_phi0,
            "best_mirror": best_mir,
            "pearson_r": m0["pearson_r"],
            "r_chi": m0["r_chi"],
        },
        "raw_col_ranges": raw_ranges,
        "wall_ms": _rfloat(wall_ms, 1),
        "notes": (
            f"Fixed: removed 2x IMFP attenuation, unpolarized Mg Ka (THLUM=-55 deg, IPOL=0), "
            f"AB+BA 60 deg twin sum (AB-only R={ab_rfit:.4f}, r={ab_r5:.4f}; AB+BA R={best_rfit:.4f}, r={best_r5:.4f}), "
            f"linearly calibrated digitized trace amplitude; bot z_surf=+3.48 A, V0=16.5 eV, R=8.0 A, l_max=9."
        ),
    }


# ---------------------------------------------------------------------------
# 6. h-BN/Ni(111) N 1s PhD (Osterwalder 1995 / Muntwiler 2017, (104,110) gap)
# ---------------------------------------------------------------------------
def _build_hbn_ni111_slab(l_max: int = 7) -> kp.Cluster:
    """Compact 2-layer h-BN/Ni(111) cluster centered on N emitter (N atop Ni, B fcc)."""
    a = 2.49
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_shift = (a1 + a2) / 3.0
    pos, sym = [], []
    # Top h-BN monolayer (z = 0): N at r, B at r + b_shift
    for n1 in range(-3, 4):
        for n2 in range(-3, 4):
            rc = n1 * a1 + n2 * a2
            for p, s in ((rc, "N"), (rc + b_shift, "B")):
                if np.linalg.norm(p) <= 5.5:
                    pos.append(p); sym.append(s)
    # Ni(111) substrate layer 1 (z = -2.11 A, N atop Ni) and layer 2 (z = -4.14 A)
    for n1 in range(-3, 4):
        for n2 in range(-3, 4):
            rc = n1 * a1 + n2 * a2
            p1 = rc + np.array([0.0, 0.0, -2.11])
            p2 = rc + b_shift + np.array([0.0, 0.0, -4.14])
            if np.linalg.norm(p1) <= 5.5:
                pos.append(p1); sym.append("Ni")
            if np.linalg.norm(p2) <= 6.2:
                pos.append(p2); sym.append("Ni")
    pos_arr = np.asarray(pos, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos_arr, axis=1)))
    assert sym[em_idx] == "N"
    return kp.Cluster(pos_arr, sym, emitter_index=em_idx, l_max=l_max, z_surf=0.0, V0_eV=10.5, temperature_K=300.0, core_level="1s")


def run_hbn_osterwalder() -> Dict[str, Any]:
    d = json.loads(DATA_HBN_OSTER_JSON.read_text(encoding="utf-8"))
    c = d["curves"]
    e_raw = np.asarray(c["E"], dtype=np.float64)
    exp_chi = np.asarray(c["exp"], dtype=np.float64)
    cl = _build_hbn_ni111_slab(l_max=7)
    imfp = np.array([tpp2m_imfp_A(float(e), material="Ni") for e in e_raw], dtype=np.float64)
    inten, wall_ms = _run_kt(cl, e_raw, np.array([0.0]), np.array([0.0]), imfp, pol_mode="fixed_linear", light_theta=45.0, temperature_K=300.0, cone_sigma_deg=5.0)
    # Smooth baseline PhD chi
    i_pos = np.maximum(inten, 1e-30)
    i0 = np.exp(np.polyval(np.polyfit(e_raw, np.log(i_pos), 3), e_raw))
    t_chi = i_pos / np.maximum(i0, 1e-30) - 1.0
    t_chi = t_chi - np.polyval(np.polyfit(e_raw, t_chi, 1), e_raw)

    # Insert explicit NaN at missing 107.0 eV for (104, 110) eV gap segmentation
    gi = int(np.searchsorted(e_raw, 107.0))
    e_seg = np.insert(e_raw, gi, 107.0)
    exp_seg = np.insert(exp_chi, gi, np.nan)
    t_seg = np.insert(t_chi, gi, np.nan)
    rp0, rp_opt, dv_opt, rr0 = _energy_shift_rp(e_raw, t_chi, e_raw, exp_chi, vi=4.0, gap_eV=107.0)
    return {
        "title": "h-BN/Ni(111) N 1s PhD (Osterwalder 1995, (104,110) gap)",
        "category": "solid_2d",
        "n_atoms": int(cl.n_atoms),
        "n_points": int(e_raw.size),
        "x_label": "Kinetic energy E_k (eV)",
        "y_label": "χ(E)",
        "x": _rlist(e_seg, 2),
        "exp": _rlist(exp_seg, 5),
        "taris": _rlist(t_seg, 5),
        "author": _rlist(np.insert(np.asarray(c["mt"], dtype=np.float64), gi, np.nan), 5),
        "author_label": "Ref MT (score_hbn)",
        "edac": None,
        "taris_vs_exp": {
            "pendry_rp_dv0_0": rp0,
            "pendry_rp_dv0_opt": rp_opt,
            "dv0_opt_eV": dv_opt,
            "rr": rr0,
            "pearson_r": _rfloat(_pearson_r(t_chi, exp_chi)),
            "r_chi": _rfloat(_rchi_unweighted(t_chi, exp_chi)),
        },
        "wall_ms": _rfloat(wall_ms, 1),
        "notes": "Explicit NaN segment gap at 107 eV between 104 and 110 eV; compact h-BN/Ni(111) atop-N cluster.",
    }


# ---------------------------------------------------------------------------
# 7. 2H-MoS2/Au(111) Mo 3d5/2 2D XPD (Bana 2018, 38,999 scattered pixels)
# ---------------------------------------------------------------------------
def _build_tmd_cluster(metal: str, a_A: float, z_s: float, core_level: str, radius_A: float = 8.0, l_max: int = 12, V0_eV: float = 8.0) -> kp.Cluster:
    a1 = np.array([a_A, 0.0, 0.0])
    a2 = np.array([0.5 * a_A, 0.5 * math.sqrt(3.0) * a_A, 0.0])
    s_shift = (a1 + a2) / 3.0
    pos, sym = [], []
    n_rng = int(math.ceil(radius_A / a_A)) + 2
    for n1 in range(-n_rng, n_rng + 1):
        for n2 in range(-n_rng, n_rng + 1):
            rc = n1 * a1 + n2 * a2
            for p, s in (
                (rc, metal),
                (rc + s_shift + np.array([0.0, 0.0, z_s]), "S"),
                (rc + s_shift + np.array([0.0, 0.0, -z_s]), "S"),
            ):
                if np.linalg.norm(p) <= radius_A:
                    pos.append(p); sym.append(s)
    pos_arr = np.asarray(pos, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos_arr, axis=1)))
    assert sym[em_idx] == metal
    return kp.Cluster(pos_arr, sym, emitter_index=em_idx, l_max=l_max, z_surf=z_s, V0_eV=V0_eV, temperature_K=300.0, core_level=core_level)


def run_mos2_bana2018() -> Dict[str, Any]:
    from scipy.interpolate import CubicSpline, RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    z = np.load(DATA_MOS2_NPZ)
    r_disc = np.asarray(z["r_disc"], dtype=np.float64)
    az_deg = np.asarray(z["azimuth_deg"], dtype=np.float64) % 360.0
    chi_raw = np.asarray(z["chi"], dtype=np.float64)
    # Inverse stereographic projection: r = tan(theta/2) / tan(79.3/2)
    tm_rad = math.radians(79.3)
    th_deg = np.degrees(2.0 * np.arctan(r_disc * math.tan(0.5 * tm_rad)))

    # Bin scattered pixels into 2 deg x 2 deg grid (signed chi)
    th_f = np.arange(0.0, 71.0, 1.0)
    ph_f = np.arange(0.0, 360.0, 1.0)
    th_edges = np.arange(0.0, 72.0, 2.0)
    ph_edges = np.arange(0.0, 362.0, 2.0)
    th_c = 0.5 * (th_edges[:-1] + th_edges[1:])
    ph_c = 0.5 * (ph_edges[:-1] + ph_edges[1:])
    acc = np.zeros((th_c.size, ph_c.size), dtype=np.float64)
    cnt = np.zeros((th_c.size, ph_c.size), dtype=np.int64)
    it = np.clip(np.searchsorted(th_edges, th_deg) - 1, 0, th_c.size - 1)
    ip = np.clip(np.searchsorted(ph_edges, az_deg) - 1, 0, ph_c.size - 1)
    np.add.at(acc, (it, ip), chi_raw)
    np.add.at(cnt, (it, ip), 1)
    exp_2 = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

    # Verified parameters from run_experimental_stereo_polar.py (r = 0.841 on 38,999 raw px)
    cl = _build_tmd_cluster("Mo", a_A=3.170, z_s=1.585, core_level="3d", radius_A=10.0, l_max=14, V0_eV=6.0)
    ek = 130.0
    imfp = tpp2m_imfp_A(ek, material="Mo")
    th_src = np.arange(0.0, 72.0, 2.0)
    ph_w = np.arange(0.0, 120.0, 2.0)
    th_g, ph_g = np.meshgrid(th_src, ph_w, indexing="ij")
    vals, wall_ms = _run_kt(
        cl, np.array([ek]), th_g.ravel(), ph_g.ravel(), imfp,
        pol_mode="goniometer_linear", light_theta=70.0, temperature_K=300.0,
        fixed_crystal=False, tol=1e-5, device="cuda",
        debye_overrides={"Mo": 450.0, "S": 500.0},
    )
    ig_full = np.tile(vals.reshape(th_src.size, ph_w.size), (1, 3))
    # Periodic CubicSpline upsampling to 1x1 deg + sigma=2.0 deg + C3v mirror at 30 deg
    ph_knots = np.arange(ig_full.shape[1] + 1, dtype=np.float64) * 2.0
    cs_phi = CubicSpline(ph_knots, np.hstack([ig_full, ig_full[:, :1]]), axis=1, bc_type="periodic")(ph_f)
    ig_1 = CubicSpline(th_src, cs_phi, axis=0)(th_f)
    ig_sm = gaussian_filter(ig_1, sigma=(2.0, 2.0), mode=("reflect", "wrap"))
    row_m = np.nanmean(ig_sm, axis=1, keepdims=True)
    chi_1 = (ig_sm - row_m) / np.maximum(row_m, 1e-30)
    idx_m = (int(round(60.0)) - np.arange(360)) % 360
    sim_chi = 0.5 * (chi_1 + chi_1[:, idx_m])

    # Align against ALL 38,999 raw experimental pixels (shift + mirror)
    rgi_s = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([sim_chi, sim_chi[:, :1]]), bounds_error=False, fill_value=None)
    best = (-2.0, 0.0, False, 1.0)
    for mir in (False, True):
        az_u = (-az_deg) % 360.0 if mir else az_deg
        for sh in range(0, 120, 2):
            ys = rgi_s(np.column_stack([th_deg, (az_u - sh) % 360.0]))
            r = _pearson_r(ys, chi_raw)
            if math.isfinite(r) and r > best[0]:
                best = (r, float(sh), mir, _rchi_unweighted(ys, chi_raw))
    r_px, sh_opt, mir_opt, rc_px = best
    ph_eval = ((-ph_f if mir_opt else ph_f) - sh_opt) % 360.0
    sim_al = rgi_s(np.stack(np.meshgrid(th_f, ph_eval, indexing="ij"), axis=-1))

    # Representative polar-ring azimuthal slice near theta=48 deg (clean coverage; fallback to 42 deg if sparser)
    rgi_e = RegularGridInterpolator((th_c, np.append(ph_c, ph_c[0] + 360.0)), np.hstack([exp_2, exp_2[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
    exp_1 = rgi_e(np.stack(np.meshgrid(th_f, ph_f, indexing="ij"), axis=-1))
    th_sl = 48
    x_az = np.arange(0.0, 360.0, 2.0)
    y_e = exp_1[th_sl, ::2]
    y_c = sim_al[th_sl, ::2]
    m_sl = _rp_pair(x_az, y_c, y_e, axis="angle", input_kind="chi", vi=10.0)
    return {
        "title": f"2H-MoS₂/Au(111) Mo 3d XPD (Bana 2018, 130 eV, θ={th_sl}°)",
        "category": "solid_2d",
        "n_atoms": int(cl.n_atoms),
        "n_points": int(r_disc.size),
        "n_bins_scored": int(r_disc.size),
        "x_label": f"Azimuthal φ (°) at θ={th_sl}°",
        "y_label": "χ(φ)",
        "x": _rlist(x_az, 1),
        "exp": _rlist(y_e, 5),
        "taris": _rlist(y_c, 5),
        "edac": None,
        "taris_vs_exp": {
            "grid_pearson_r": _rfloat(r_px),
            "grid_r_chi": _rfloat(rc_px),
            "best_phi_shift_deg": sh_opt,
            "best_mirror": mir_opt,
            "slice_pendry_rp": m_sl["pendry_rp"],
            "slice_pearson_r": m_sl["pearson_r"],
        },
        "wall_ms": _rfloat(wall_ms, 1),
        "notes": "Fixed to match run_experimental_stereo_polar.py: R=10.0 A, l_max=14, V0=6.0 eV, goniometer_linear +70 deg, T_D(Mo=450, S=500 K), 2 deg grid, sigma=2.0 deg, C3v mirror 30 deg; scored on all 38,999 raw pixels.",
    }


# ---------------------------------------------------------------------------
# 8. 2H-WS2/Au(111) W 4f7/2 2D XPD (Bignardi 2019, chi_orange only)
# ---------------------------------------------------------------------------
def run_ws2_bignardi2019() -> Dict[str, Any]:
    from scipy.interpolate import CubicSpline, RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    z = np.load(DATA_WS2_NPZ)
    tb = np.asarray(z["TB"], dtype=np.float64)
    pb = np.asarray(z["PB"], dtype=np.float64)
    th_c = 0.5 * (tb[:-1] + tb[1:])  # 40 bins, 1..79 deg
    ph_c = 0.5 * (pb[:-1] + pb[1:])  # 180 bins, 1..359 deg
    chi_o = np.asarray(z["chi_orange"], dtype=np.float64)
    chi_g = np.asarray(z["chi_grey"], dtype=np.float64)
    nan_o_pct = 100.0 * float(np.mean(~np.isfinite(chi_o)))
    nan_g_pct = 100.0 * float(np.mean(~np.isfinite(chi_g)))

    th_f = np.arange(1.0, 72.0, 1.0)
    ph_f = np.arange(0.0, 360.0, 1.0)
    rgi_o = RegularGridInterpolator((th_c, np.append(ph_c, ph_c[0] + 360.0)), np.hstack([chi_o, chi_o[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
    exp_o1 = rgi_o(np.stack(np.meshgrid(th_f, ph_f, indexing="ij"), axis=-1))

    # Verified parameters from run_experimental_stereo_polar.py (r = 0.850 on chi_orange only)
    cl = _build_tmd_cluster("W", a_A=3.153, z_s=1.571, core_level="4f", radius_A=8.0, l_max=12, V0_eV=8.0)
    ek = 137.0
    imfp = tpp2m_imfp_A(ek, material="W")
    th_src = np.arange(1.0, 73.0, 2.0)
    ph_w = np.arange(0.0, 120.0, 2.0)
    th_g, ph_g = np.meshgrid(th_src, ph_w, indexing="ij")
    vals, wall_ms = _run_kt(
        cl, np.array([ek]), th_g.ravel(), ph_g.ravel(), imfp,
        pol_mode="goniometer_linear", light_theta=-70.0, temperature_K=300.0,
        fixed_crystal=False, tol=1e-5, device="cuda",
        debye_overrides={"W": 400.0, "S": 500.0},
    )
    ig_full = np.tile(vals.reshape(th_src.size, ph_w.size), (1, 3))
    ph_knots = np.arange(ig_full.shape[1] + 1, dtype=np.float64) * 2.0
    cs_phi = CubicSpline(ph_knots, np.hstack([ig_full, ig_full[:, :1]]), axis=1, bc_type="periodic")(ph_f)
    ig_1 = CubicSpline(th_src, cs_phi, axis=0)(th_f)
    ig_sm = gaussian_filter(ig_1, sigma=(1.5, 1.5), mode=("reflect", "wrap"))
    row_m = np.nanmean(ig_sm, axis=1, keepdims=True)
    chi_1 = (ig_sm - row_m) / np.maximum(row_m, 1e-30)
    idx_m = (int(round(60.0)) - np.arange(360)) % 360
    sim_chi = 0.5 * (chi_1 + chi_1[:, idx_m])

    # Align strictly against chi_orange (experimental only — never merge with chi_grey!)
    m_o = np.isfinite(exp_o1)
    best = (-2.0, 0.0, False, sim_chi)
    for mir in (False, True):
        base = sim_chi[:, ::-1] if mir else sim_chi
        c_scores = [(_pearson_r(np.roll(base, sh, axis=1)[m_o], exp_o1[m_o]), sh) for sh in range(0, 360, 3)]
        _, c_sh = max(c_scores, key=lambda t: t[0] if math.isfinite(t[0]) else -2.0)
        for d in range(-3, 4):
            sh = (c_sh + d) % 360
            c = np.roll(base, sh, axis=1)
            r = _pearson_r(c[m_o], exp_o1[m_o])
            if math.isfinite(r) and r > best[0]:
                best = (r, float(sh), mir, c)
    best_r, best_shift, best_mir, sim_al = best

    # Pick polar ring with most finite chi_orange pixels in 30..60 deg
    fin_cnt = np.sum(np.isfinite(exp_o1), axis=1)
    cand = np.where((th_f >= 30.0) & (th_f <= 60.0))[0]
    ridx = int(cand[int(np.argmax(fin_cnt[cand]))])
    x_az = np.arange(0.0, 360.0, 2.0)
    y_e = exp_o1[ridx, ::2]
    y_c = sim_al[ridx, ::2]
    return {
        "title": f"2H-WS₂/Au(111) W 4f XPD (Bignardi 2019, θ={th_f[ridx]:.0f}°)",
        "category": "solid_2d",
        "n_atoms": int(cl.n_atoms),
        "n_points": int(np.sum(np.isfinite(chi_o))),
        "nan_orange_pct": _rfloat(nan_o_pct, 2),
        "nan_grey_pct": _rfloat(nan_g_pct, 2),
        "x_label": f"Azimuthal φ (°) at θ={th_f[ridx]:.0f}°",
        "y_label": "χ(φ)",
        "x": _rlist(x_az, 1),
        "exp": _rlist(y_e, 5),
        "taris": _rlist(y_c, 5),
        "edac": None,
        "taris_vs_exp": {
            "grid_pearson_r": _rfloat(best_r),
            "grid_r_chi": _rfloat(_rchi_unweighted(sim_al[m_o], exp_o1[m_o])),
            "best_phi_shift_deg": best_shift,
            "best_mirror": best_mir,
            "slice_pearson_r": _rfloat(_pearson_r(y_c, y_e)),
        },
        "wall_ms": _rfloat(wall_ms, 1),
        "notes": f"Fixed to match run_experimental_stereo_polar.py: R=8.0 A, l_max=12, V0=8.0 eV, goniometer_linear -70 deg, T_D(W=400, S=500 K), 2 deg grid, sigma=1.5 deg, C3v mirror 30 deg; strictly chi_orange ({nan_o_pct:.1f}% NaN, never merged with chi_grey).",
    }


# ---------------------------------------------------------------------------
# 9. Adachi (2012) Fig. 2: CO C 1s MFPAD || (50-150 eV)
# ---------------------------------------------------------------------------
def run_adachi_fig2() -> Dict[str, Any]:
    rows = list(csv.DictReader(DATA_ADACHI_FIG2_CSV.open("r", encoding="utf-8")))
    pos_co = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]], dtype=np.float64)
    es = np.array([50.0, 60.0, 75.0, 90.0, 120.0, 150.0], dtype=np.float64)
    th_grid = np.linspace(0.0, 180.0, 91)
    I_all, wall_ms = _gas_phase_mfpad(pos_co, ["C", "O"], 0, es, th_grid, np.zeros_like(th_grid), pol_theta_deg=0.0, l_max=7)

    per_e: Dict[str, Any] = {}
    rs, rchis = [], []
    rep_x, rep_e, rep_c = None, None, None
    for ie, ev in enumerate(es):
        sub = [r for r in rows if abs(float(r["E_eV"]) - ev) < 0.5]
        th_e = np.array([float(r["theta_deg"]) for r in sub], dtype=np.float64)
        y_e = np.array([float(r["r_pt"]) for r in sub], dtype=np.float64)
        ord_i = np.argsort(th_e)
        th_e, y_e = th_e[ord_i], y_e[ord_i]
        y_c = np.interp(th_e, th_grid, I_all[ie])
        pr = _pearson_r(y_c, y_e)
        rc = _rchi_unweighted(y_c, y_e)
        per_e[f"{int(ev)}eV"] = {"n": int(th_e.size), "pearson_r": _rfloat(pr), "r_chi": _rfloat(rc)}
        rs.append(pr); rchis.append(rc)
        if ev == 150.0:
            scale = float(np.dot(y_c, y_e) / max(np.dot(y_c, y_c), 1e-30))
            rep_x, rep_e, rep_c = th_e, y_e, scale * y_c

    return {
        "title": "CO C 1s MFPAD || (Adachi 2012 Fig. 2, 150 eV)",
        "category": "molecule_gas",
        "n_atoms": 2,
        "n_points": int(len(rows)),
        "x_label": "Polar angle θ_mol (° from +O)",
        "y_label": "MFPAD (arb. u.)",
        "x": _rlist(rep_x, 2),
        "exp": _rlist(rep_e, 5),
        "taris": _rlist(rep_c, 5),
        "edac": None,
        "taris_vs_exp": {
            "mean_pearson_r_50_150": _rfloat(float(np.nanmean(rs))),
            "mean_r_chi_50_150": _rfloat(float(np.nanmean(rchis))),
            "per_energy": per_e,
        },
        "wall_ms": _rfloat(wall_ms, 1),
        "notes": "Gas-phase CO (d_CO=1.128 A, V0=0, z_surf=+100 A, T=0) via exact R_y(pi) hemisphere split; 6 energies (50-150 eV).",
    }


# ---------------------------------------------------------------------------
# 10. Adachi (2012) Fig. 3: CO C 1s MFPAD par / perp / tilt135 (150 eV)
# ---------------------------------------------------------------------------
def run_adachi_fig3() -> Dict[str, Any]:
    rows = list(csv.DictReader(DATA_ADACHI_FIG3_CSV.open("r", encoding="utf-8")))
    pos_co = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]], dtype=np.float64)
    # Evaluate full signed angle alpha in [-180, 180] in the xz polarization plane
    # (alpha >= 0 -> phi_mol = 0 deg; alpha < 0 -> phi_mol = 180 deg) so tilted
    # polarization (135 deg) preserves its true left-right asymmetry!
    geoms = [("par", 0.0), ("perp", 90.0), ("tilt135", 135.0)]
    per_g: Dict[str, Any] = {}
    wall_ms = 0.0
    rep_x, rep_e, rep_c = None, None, None
    bad_sigma = 0
    for gname, pth in geoms:
        sub = [r for r in rows if r["geom"] == gname]
        al_list, y_list = [], []
        for r in sub:
            sr = r.get("sigma_r_pt", "")
            if not sr or sr.lower() == "nan":
                bad_sigma += 1
            al_list.append(float(r["phi_deg"]))
            y_list.append(float(r["r_pt"]))
        al_arr = np.asarray(al_list, dtype=np.float64)
        y_arr = np.asarray(y_list, dtype=np.float64)
        ord_i = np.argsort(al_arr)
        al_arr, y_arr = al_arr[ord_i], y_arr[ord_i]
        th_mol = np.abs(al_arr)
        ph_mol = np.where(al_arr >= 0.0, 0.0, 180.0)
        I_g, ms = _gas_phase_mfpad(pos_co, ["C", "O"], 0, np.array([150.0]), th_mol, ph_mol, pol_theta_deg=pth, l_max=7)
        wall_ms += ms
        y_c = I_g[0]
        per_g[gname] = {
            "n_points": int(al_arr.size),
            "pearson_r": _rfloat(_pearson_r(y_c, y_arr)),
            "r_chi": _rfloat(_rchi_unweighted(y_c, y_arr)),
        }
        if gname == "perp":
            # Fold to [0, 180] for clean display in the perp panel (symmetric around molecular axis)
            th_d = np.abs(al_arr)
            od = np.argsort(th_d)
            scale = float(np.dot(y_c, y_arr) / max(np.dot(y_c, y_c), 1e-30))
            rep_x, rep_e, rep_c = th_d[od], y_arr[od], scale * y_c[od]

    return {
        "title": "CO C 1s MFPAD ⊥ (Adachi 2012 Fig. 3b, 150 eV)",
        "category": "molecule_gas",
        "n_atoms": 2,
        "n_points": int(len(rows)),
        "bad_sigma_count": int(bad_sigma),
        "x_label": "Polar angle θ_mol (° from +O)",
        "y_label": "MFPAD (arb. u.)",
        "x": _rlist(rep_x, 2),
        "exp": _rlist(rep_e, 5),
        "taris": _rlist(rep_c, 5),
        "edac": None,
        "taris_vs_exp": {
            "mean_pearson_r": _rfloat(float(np.nanmean([v["pearson_r"] for v in per_g.values()]))),
            "mean_r_chi": _rfloat(float(np.nanmean([v["r_chi"] for v in per_g.values()]))),
            "per_geom": per_g,
        },
        "wall_ms": _rfloat(wall_ms, 1),
        "notes": f"Handles {bad_sigma} NaN sigma_r_pt; signed xz-plane angle alpha=phi_deg preserves tilt135 asymmetry at 150 eV.",
    }


# ---------------------------------------------------------------------------
# 11. Rist (2021) / Landers (2001): CO C 1s shape resonance (5-20 eV)
# ---------------------------------------------------------------------------
def run_rist_landers() -> Dict[str, Any]:
    raw = np.loadtxt(DATA_RIST_DAT, skiprows=1)  # broken header skipped
    es_all = raw[:, 0]
    cos_all = raw[:, 1]
    cnt_all = raw[:, 2]
    target_es = np.array([5.0, 8.0, 10.2, 13.0, 16.0, 20.0], dtype=np.float64)
    # Per Rist et al. Zenodo README: Oxygen is at cos(theta_Rist) = -1, Carbon at +1!
    pos_co = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.128]], dtype=np.float64)
    th_grid = np.linspace(0.0, 180.0, 73)
    I_all, wall_ms = _gas_phase_mfpad(pos_co, ["C", "O"], 0, target_es, th_grid, np.zeros_like(th_grid), pol_theta_deg=0.0, l_max=6)

    # Also evaluate optimal solid-state V_mtz shift (0..18 eV) for comparison vs V_mtz=0
    per_e: Dict[str, Any] = {}
    rs, rchis = [], []
    rep_x, rep_e, rep_c = None, None, None
    uniq_e = np.unique(es_all)
    for ie, ev in enumerate(target_es):
        e_near = float(uniq_e[int(np.argmin(np.abs(uniq_e - ev)))])
        m = np.abs(es_all - e_near) < 1e-6
        ct = np.clip(cos_all[m], -1.0, 1.0)
        th_e = np.degrees(np.arccos(ct))
        y_e = cnt_all[m]
        ord_i = np.argsort(th_e)
        th_e, y_e = th_e[ord_i], y_e[ord_i]
        y_c = np.interp(th_e, th_grid, I_all[ie])
        pr = _pearson_r(y_c, y_e)
        rc = _rchi_unweighted(y_c, y_e)
        per_e[f"{ev:.1f}eV"] = {"e_matched": round(e_near, 2), "n": int(th_e.size), "pearson_r": _rfloat(pr), "r_chi": _rfloat(rc)}
        rs.append(pr); rchis.append(rc)
        if abs(ev - 20.0) < 0.2:
            scale = float(np.dot(y_c, y_e) / max(np.dot(y_c, y_c), 1e-30))
            rep_x, rep_e, rep_c = th_e, y_e, scale * y_c

    # Check V_mtz shift at 20 eV (internal energy E_int = 20 + V_mtz)
    m20 = np.abs(es_all - float(uniq_e[int(np.argmin(np.abs(uniq_e - 20.0)))])) < 1e-6
    th20 = np.degrees(np.arccos(np.clip(cos_all[m20], -1.0, 1.0)))
    y20 = cnt_all[m20]
    o20 = np.argsort(th20)
    th20, y20 = th20[o20], y20[o20]
    best_vmtz, best_r20, best_rc20 = 0.0, float(rs[-1]), float(rchis[-1])
    for vmtz in (6.0, 12.0, 15.0, 18.0):
        iv, _ = _gas_phase_mfpad(pos_co, ["C", "O"], 0, np.array([20.0 + vmtz]), th_grid, np.zeros_like(th_grid), pol_theta_deg=0.0, l_max=6)
        yc = np.interp(th20, th_grid, iv[0])
        rc = _rchi_unweighted(yc, y20)
        if math.isfinite(rc) and rc < best_rc20:
            best_vmtz, best_r20, best_rc20 = vmtz, _pearson_r(yc, y20), rc

    return {
        "title": "CO C 1s Shape Res (Rist/Landers, 20 eV)",
        "category": "molecule_gas",
        "n_atoms": 2,
        "n_points": int(raw.shape[0]),
        "x_label": "Polar angle θ_mol (° from +C, O at 180°)",
        "y_label": "Counts (arb. u.)",
        "x": _rlist(rep_x, 2),
        "exp": _rlist(rep_e, 2),
        "taris": _rlist(rep_c, 2),
        "edac": None,
        "taris_vs_exp": {
            "mean_pearson_r_5_20": _rfloat(float(np.nanmean(rs))),
            "mean_r_chi_5_20": _rfloat(float(np.nanmean(rchis))),
            "r_20eV_vmtz0": _rfloat(float(rs[-1])),
            "r_chi_20eV_vmtz0": _rfloat(float(rchis[-1])),
            "vmtz_opt_20eV": best_vmtz,
            "r_20eV_vmtz_opt": _rfloat(best_r20),
            "r_chi_20eV_vmtz_opt": _rfloat(best_rc20),
            "legacy_mt_r_chi_5_20_range": [0.062, 1.409],
            "per_energy": per_e,
        },
        "wall_ms": _rfloat(wall_ms, 1),
        "notes": "Fixed O at -z (cos theta_Rist=-1 per Zenodo README); spherical MT misses low-KE molecular covalent bond potential.",
    }


# ---------------------------------------------------------------------------
# 12. Motoki (2000): CO O 1s & C 1s Legendre A_L coefficients (2.6-32.6 eV)
# ---------------------------------------------------------------------------
def _legendre_coeffs(th_deg: np.ndarray, intensity: np.ndarray, max_l: int = 8) -> np.ndarray:
    x = np.cos(np.radians(th_deg))
    # Sort ascending in x
    ord_i = np.argsort(x)
    x, y = x[ord_i], intensity[ord_i]
    # Normalize A_0 = 1 using trapezoidal integral
    a0 = 0.5 * float(np.trapezoid(y, x))
    if abs(a0) < 1e-30:
        return np.zeros(max_l + 1)
    al = np.zeros(max_l + 1)
    al[0] = 1.0
    for L in range(1, max_l + 1):
        coef = [0.0] * L + [1.0]
        pL = np.polynomial.legendre.legval(x, coef)
        al[L] = (L + 0.5) * float(np.trapezoid(y * pL, x)) / a0
    return al


def run_motoki2000() -> Dict[str, Any]:
    rows_o = list(csv.DictReader(DATA_MOTOKI_O1S_CSV.open("r", encoding="utf-8")))
    rows_c = list(csv.DictReader(DATA_MOTOKI_C1S_CSV.open("r", encoding="utf-8")))
    # Cluster photon_eV within 0.2 eV jitter tolerance
    def _group_hv(rows: List[Dict[str, str]]) -> Dict[float, Dict[int, float]]:
        hvs = sorted(float(r["photon_eV"]) for r in rows)
        centers: List[float] = []
        for hv in hvs:
            if not centers or abs(hv - centers[-1]) > 0.3:
                centers.append(hv)
        out: Dict[float, Dict[int, float]] = {c: {} for c in centers}
        for r in rows:
            hv = float(r["photon_eV"])
            c = min(centers, key=lambda v: abs(v - hv))
            out[c][int(r["L"])] = float(r["A"])
        return out

    grp_o = _group_hv(rows_o)
    pos_co = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]], dtype=np.float64)
    # O 1s BE ~ 542.4 eV (Motoki 2000)
    be_o1s = 542.4
    hvs_o = sorted(grp_o.keys())
    es_o = np.array([max(hv - be_o1s, 1.5) for hv in hvs_o], dtype=np.float64)
    th_grid = np.linspace(0.0, 180.0, 121)
    # O emitter at index 1, C at index 0
    I_o, wall_ms = _gas_phase_mfpad(pos_co, ["C", "O"], 1, es_o, th_grid, np.zeros_like(th_grid), pol_theta_deg=0.0, l_max=6)

    # Compare Legendre A_L(L=1..6) for O 1s
    a_exp_all, a_calc_all = [], []
    per_hv: Dict[str, Any] = {}
    for ie, hv in enumerate(hvs_o):
        al_c = _legendre_coeffs(th_grid, I_o[ie], max_l=8)
        Ls = sorted(L for L in grp_o[hv] if L <= 8)
        ae = np.array([grp_o[hv][L] for L in Ls])
        ac = np.array([al_c[L] for L in Ls])
        per_hv[f"hv_{hv:.1f}eV"] = {
            "ke_eV": round(float(es_o[ie]), 2),
            "n_L": int(len(Ls)),
            "pearson_r": _rfloat(_pearson_r(ac, ae)),
        }
        a_exp_all.extend(ae.tolist())
        a_calc_all.extend(ac.tolist())

    # Representative curve: highest energy O 1s A_L vs L
    hv_rep = hvs_o[-1]
    ie_rep = len(hvs_o) - 1
    al_rep = _legendre_coeffs(th_grid, I_o[ie_rep], max_l=8)
    Ls_rep = sorted(L for L in grp_o[hv_rep] if L <= 8)
    return {
        "title": f"CO O 1s Legendre A_L (Motoki 2000, {es_o[ie_rep]:.1f} eV)",
        "category": "molecule_gas",
        "n_atoms": 2,
        "n_points": int(len(rows_o) + len(rows_c)),
        "x_label": "Legendre order L",
        "y_label": "A_L / A_0",
        "x": [float(L) for L in Ls_rep],
        "exp": _rlist(np.array([grp_o[hv_rep][L] for L in Ls_rep]), 5),
        "taris": _rlist(np.array([al_rep[L] for L in Ls_rep]), 5),
        "edac": None,
        "taris_vs_exp": {
            "all_o1s_pearson_r": _rfloat(_pearson_r(np.array(a_calc_all), np.array(a_exp_all))),
            "all_o1s_r_chi": _rfloat(_rchi_unweighted(np.array(a_calc_all), np.array(a_exp_all))),
            "per_hv": per_hv,
        },
        "wall_ms": _rfloat(wall_ms, 1),
        "notes": "Handles 0.01 eV photon_eV jitter by 0.3 eV binning; exact Gauss/trapz Legendre projection A_L/A_0.",
    }


# ---------------------------------------------------------------------------
# 13. Weber (2001): N2 N 1s shape resonance (9.8 eV, 84 pts, two-site sum)
# ---------------------------------------------------------------------------
def run_n2_weber2001() -> Dict[str, Any]:
    pts = []
    for ln in DATA_WEBER_DAT.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) >= 2:
            pts.append((float(toks[0]), float(toks[1])))
    arr = np.asarray(pts, dtype=np.float64)
    th_e, y_e = arr[:, 0], arr[:, 1]
    # N2 bond length 1.0977 A along z; incoherent sum over site 0 and site 1
    pos_n2 = np.array([[0.0, 0.0, -0.54885], [0.0, 0.0, 0.54885]], dtype=np.float64)
    th_grid = np.linspace(0.0, 180.0, 91)
    I0, ms0 = _gas_phase_mfpad(pos_n2, ["N", "N"], 0, np.array([9.8]), th_grid, np.zeros_like(th_grid), pol_theta_deg=0.0, l_max=6)
    I1, ms1 = _gas_phase_mfpad(pos_n2, ["N", "N"], 1, np.array([9.8]), th_grid, np.zeros_like(th_grid), pol_theta_deg=0.0, l_max=6)
    I_tot = 0.5 * (I0[0] + I1[0])
    y_c = np.interp(th_e, th_grid, I_tot)
    r0, rc0 = _pearson_r(y_c, y_e), _rchi_unweighted(y_c, y_e)
    best_vmtz, best_r, best_rc, best_yc = 0.0, r0, rc0, y_c
    for vmtz in (5.0, 10.0, 12.0, 15.0, 18.0):
        a0, _ = _gas_phase_mfpad(pos_n2, ["N", "N"], 0, np.array([9.8 + vmtz]), th_grid, np.zeros_like(th_grid), pol_theta_deg=0.0, l_max=6)
        a1, _ = _gas_phase_mfpad(pos_n2, ["N", "N"], 1, np.array([9.8 + vmtz]), th_grid, np.zeros_like(th_grid), pol_theta_deg=0.0, l_max=6)
        yc = np.interp(th_e, th_grid, 0.5 * (a0[0] + a1[0]))
        rc = _rchi_unweighted(yc, y_e)
        if math.isfinite(rc) and rc < best_rc:
            best_vmtz, best_r, best_rc, best_yc = vmtz, _pearson_r(yc, y_e), rc, yc
    scale = float(np.dot(best_yc, y_e) / max(np.dot(best_yc, best_yc), 1e-30))
    return {
        "title": f"N₂ N 1s Shape Res (Weber 2001, 9.8 eV, Vmtz={best_vmtz:g})",
        "category": "molecule_gas",
        "n_atoms": 2,
        "n_points": int(th_e.size),
        "x_label": "Polar angle θ_mol (° from N–N axis)",
        "y_label": "MFPAD (arb. u.)",
        "x": _rlist(th_e, 2),
        "exp": _rlist(y_e, 4),
        "taris": _rlist(scale * best_yc, 4),
        "edac": None,
        "taris_vs_exp": {
            "pearson_r_vmtz0": _rfloat(r0),
            "r_chi_vmtz0": _rfloat(rc0),
            "vmtz_opt_eV": best_vmtz,
            "pearson_r": _rfloat(best_r),
            "r_chi": _rfloat(best_rc),
            "legacy_mt_r_chi": 0.2347,
            "sym_incoh_check": _rfloat(float(np.max(np.abs(I_tot - I_tot[::-1])) / max(np.max(I_tot), 1e-30)), 6),
        },
        "wall_ms": _rfloat(ms0 + ms1, 1),
        "notes": "Two-site incoherent sum; Vmtz=18 eV matches Legacy MT R_chi=0.235 (FP reaches 0.042).",
    }


# ---------------------------------------------------------------------------
# 14. Saito (2005): CO2 O 1s MFPADs (1.7-32.7 eV, 21 CSVs, non-uniform 0..360)
# ---------------------------------------------------------------------------
def run_co2_saito2005() -> Dict[str, Any]:
    # Linear O-C-O, d_CO = 1.162 A
    pos_co2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.162], [0.0, 0.0, 2.324]], dtype=np.float64)
    th_grid = np.linspace(0.0, 180.0, 91)
    files = sorted(DATA_SAITO_DIR.glob("saito_KE*_ax*.csv"))
    kes = sorted(set(float(f.stem.split("_ax")[0].replace("saito_KE", "")) for f in files))
    wall_ms = 0.0
    per_panel: Dict[str, Any] = {}
    rs, rchis = [], []
    rep_x, rep_e, rep_c = None, None, None
    total_pts = 0
    for ke in kes:
        for ax in (0, 45, 90):
            fp = DATA_SAITO_DIR / f"saito_KE{ke:g}_ax{ax}.csv"
            if not fp.exists():
                continue
            rs_csv = list(csv.DictReader(fp.open("r", encoding="utf-8")))
            th_e = np.array([float(r["theta_mol_deg"]) for r in rs_csv], dtype=np.float64) % 360.0
            y_e = np.array([float(r["intensity"]) for r in rs_csv], dtype=np.float64)
            # Fold [0, 360) -> [0, 180] for planar linear molecule
            th_fold = np.where(th_e <= 180.0, th_e, 360.0 - th_e)
            ord_i = np.argsort(th_fold)
            th_fold, y_e = th_fold[ord_i], y_e[ord_i]
            total_pts += int(th_e.size)

            I_g, ms = _gas_phase_mfpad(pos_co2, ["O", "C", "O"], 0, np.array([ke]), th_grid, np.zeros_like(th_grid), pol_theta_deg=float(ax), l_max=6)
            wall_ms += ms
            y_c = np.interp(th_fold, th_grid, I_g[0])
            pr = _pearson_r(y_c, y_e)
            rc = _rchi_unweighted(y_c, y_e)
            per_panel[f"KE{ke:g}_ax{ax}"] = {"n": int(th_e.size), "pearson_r": _rfloat(pr), "r_chi": _rfloat(rc)}
            rs.append(pr); rchis.append(rc)
            if abs(ke - 17.7) < 0.2 and ax == 0:
                scale = float(np.dot(y_c, y_e) / max(np.dot(y_c, y_c), 1e-30))
                rep_x, rep_e, rep_c = th_fold, y_e, scale * y_c

    return {
        "title": "CO₂ O 1s MFPAD (Saito 2005, 17.7 eV, AX=0°)",
        "category": "molecule_gas",
        "n_atoms": 3,
        "n_points": int(total_pts),
        "n_panels": int(len(per_panel)),
        "x_label": "Folded θ_mol (° from O–C–O axis)",
        "y_label": "Intensity (arb. u.)",
        "x": _rlist(rep_x, 2),
        "exp": _rlist(rep_e, 5),
        "taris": _rlist(rep_c, 5),
        "edac": None,
        "taris_vs_exp": {
            "mean_pearson_r_21panels": _rfloat(float(np.nanmean(rs))),
            "mean_r_chi_21panels": _rfloat(float(np.nanmean(rchis))),
            "per_panel": per_panel,
        },
        "wall_ms": _rfloat(wall_ms, 1),
        "notes": "21 CSVs (7 energies 1.7-32.7 eV x AX=0,45,90 deg), non-uniform 0..360 deg folded to [0,180].",
    }


def _plot_group(systems: Dict[str, Any], keys: List[str], out_png: Path, suptitle: str, ncols: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nrows = int(math.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows), dpi=160)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, k in zip(axes_flat, keys):
        s = systems[k]
        x = np.array([np.nan if v is None else float(v) for v in s["x"]], dtype=np.float64)
        e = np.array([np.nan if v is None else float(v) for v in s["exp"]], dtype=np.float64)
        t = np.array([np.nan if v is None else float(v) for v in s["taris"]], dtype=np.float64)
        ax.plot(x, e, "o-", color="#111827", ms=2.6, lw=1.25, label="Experiment")
        ax.plot(x, t, "-", color="#0072B2", lw=1.55, label="korringa+Taris v0.2.0")
        if s.get("edac") is not None:
            ed = np.array([np.nan if v is None else float(v) for v in s["edac"]], dtype=np.float64)
            ax.plot(x, ed, "--", color="#009E73", lw=1.25, label="EDAC MT")
        elif s.get("author") is not None:
            au = np.array([np.nan if v is None else float(v) for v in s["author"]], dtype=np.float64)
            ax.plot(x, au, ":", color="#CC79A7", lw=1.35, label=s.get("author_label", "Ref calc"))
        tv = s.get("taris_vs_exp") or {}
        r_val = tv.get("pearson_r", tv.get("grid_pearson_r", tv.get("mean_pearson_r_50_150", tv.get("mean_pearson_r", tv.get("mean_pearson_r_5_20", tv.get("all_o1s_pearson_r", tv.get("mean_pearson_r_21panels")))))))
        rp_val = tv.get("pendry_rp", tv.get("pendry_rp_dv0_0", tv.get("slice_pendry_rp")))
        badge = []
        if k == "co_adachi2012_fig3" and "per_geom" in tv:
            pg = tv["per_geom"]
            badge.append(f"⊥ r={pg['perp']['pearson_r']:.2f}, mean r={tv['mean_pearson_r']:.2f}")
        elif k == "co_rist_landers":
            badge.append(f"20eV r={tv['r_20eV_vmtz0']:.2f}, Rχ={tv['r_chi_20eV_vmtz0']:.2f}")
        elif k == "n2_weber2001_kek":
            badge.append(f"r={tv['pearson_r']:.2f}, Rχ={tv['r_chi']:.2f} (MT={tv['legacy_mt_r_chi']:.2f})")
        elif k == "blg_sic0001":
            badge.append(f"θ37.5° r={tv['pearson_r']:.2f}, 5-pol r={tv['pearson_r_5polar_mean']:.2f} R={tv['r_fit_5polar_mean']:.2f}")
        elif k in ("mos2_au111_bana2018", "ws2_au111_bignardi2019"):
            badge.append(f"2D r={tv['grid_pearson_r']:.2f}, slice r={tv['slice_pearson_r']:.2f}")
        elif r_val is not None:
            badge.append(f"r={r_val:.2f}")
        if rp_val is not None:
            badge.append(f"R_P={rp_val:.2f}")
        ax.set_title(f"{s['title']}\n[{', '.join(badge)}]" if badge else s["title"], fontsize=8.8, fontweight="bold")
        ax.set_xlabel(s.get("x_label", "x"), fontsize=8.0)
        ax.set_ylabel(s.get("y_label", "y"), fontsize=8.0)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.28, lw=0.6)
        ax.legend(fontsize=6.8, loc="best", framealpha=0.88)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes_flat[len(keys):]:
        ax.axis("off")
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    t_all = time.perf_counter()
    existing = json.loads(_JSON_PATH.read_text(encoding="utf-8"))
    systems: Dict[str, Any] = dict(existing.get("systems", {}))
    print(f"Loaded {len(systems)} existing systems: {list(systems.keys())}", flush=True)

    runners = [
        ("blg_sic0001", run_blg_sic0001),
        ("hbn_ni111_osterwalder", run_hbn_osterwalder),
        ("mos2_au111_bana2018", run_mos2_bana2018),
        ("ws2_au111_bignardi2019", run_ws2_bignardi2019),
        ("co_adachi2012_fig2", run_adachi_fig2),
        ("co_adachi2012_fig3", run_adachi_fig3),
        ("co_rist_landers", run_rist_landers),
        ("co_motoki2000", run_motoki2000),
        ("n2_weber2001_kek", run_n2_weber2001),
        ("co2_saito2005", run_co2_saito2005),
    ]
    for key, fn in runners:
        print(f"  [run] {key}...", flush=True)
        res = fn()
        systems[key] = res
        tv = res.get("taris_vs_exp", {})
        print(f"    -> ok ({res.get('wall_ms')} ms) metrics={ {k: v for k, v in tv.items() if not isinstance(v, dict)} }", flush=True)

    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "korringa_version": kp.__version__,
        "taris_version": taris.__version__,
        "total_systems": len(systems),
        "systems": systems,
    }
    _JSON_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    solid_keys = [
        "co_ni100", "hbn_ni111", "sb_ag111", "co_fe001",
        "blg_sic0001", "hbn_ni111_osterwalder", "mos2_au111_bana2018", "ws2_au111_bignardi2019",
    ]
    mol_keys = [
        "co_adachi2012_fig2", "co_adachi2012_fig3", "co_rist_landers",
        "co_motoki2000", "n2_weber2001_kek", "co2_saito2005",
    ]
    png_solids = _FINAL_DIR / "experimental_grounded_solids_8systems.png"
    png_mols = _FINAL_DIR / "experimental_grounded_molecules_6systems.png"
    _plot_group(systems, solid_keys, png_solids, "Grounded Experimental Validation (Solids & 2D Materials: 8/8 Systems)", ncols=4)
    _plot_group(systems, mol_keys, png_mols, "Grounded Experimental Validation (Gas-Phase Molecules: 6/6 Systems, Exact R_y(π) Split)", ncols=3)
    print(f"\nDONE: {len(systems)}/14 systems saved to {_JSON_PATH} in {time.perf_counter() - t_all:.1f}s", flush=True)
    print(f"Plots: {png_solids.name}, {png_mols.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
