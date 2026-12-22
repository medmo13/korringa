#!/usr/bin/env python3
"""2D Stereographic XPD & Polar (theta) Experimental Validation for korringa v0.5.0 + Taris v0.2.0.

Compares Experiment vs korringa v0.5.0 + bundled Taris v0.2.0 (plus published EDAC
where available) across:

5 Real 2D Stereographic XPD Maps:
  1. Ag(001) Ag 3d5/2 (1118.7 eV, Liang et al. J. Appl. Cryst. 51, 935, 2018)
  2. h-BN/Rh(111) Pore N 1s (162.0 eV, de Lima et al. 2D Mater. 7, 035006, 2020)
  3. h-BN/Rh(111) Wire N 1s (162.7 eV, de Lima et al. 2D Mater. 7, 035006, 2020)
  4. 2H-MoS2/Au(111) Mo 3d5/2 (130.0 eV, Bana et al. 2D Mater. 5, 035012, 2018)
  5. 2H-WS2/Au(111) W 4f7/2 (137.0 eV, Bignardi et al. 2019, chi_grey + chi_orange)

6 Real Polar (theta) Scans:
  1. CO/Fe(001) C1s/O1s [100] (1202 eV, Saiki et al. PRL 63, 283, 1989)
  2. Ag(001) [100] polar cut (1118.7 eV, Liang 2018)
  3. Ag(001) [110] polar cut (1118.7 eV, Liang 2018)
  4. h-BN/Rh(111) Pore polar cut (162.0 eV, de Lima 2020, + published EDAC)
  5. h-BN/Rh(111) Wire polar cut (162.7 eV, de Lima 2020, + published EDAC)
  6. 2H-MoS2/Au(111) polar cut (130.0 eV, Bana 2018)

Outputs:
  - benchmarks/grounded/final_v050/experimental_stereo_polar.json
  - benchmarks/grounded/final_v050/experimental_stereographic_4systems.png
  - benchmarks/grounded/final_v050/experimental_polar_theta_scans.png
  - Merges ag001_stereo and hbn_rh111_delima2020 into experimental_grounded.json (16/14 systems)
"""

from __future__ import annotations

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

for _p in (str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import metrics
from korringa.slab import tpp2m_imfp_A
import taris

DATA_AG001_NPZ = Path("/home/mohammed/Desktop/REAL-WORK/Conv_EYE/results/exp_ag001/exp_ag001_processed.npz")
DATA_DELIMA_NPZ = Path("/home/mohammed/Desktop/REAL-WORK/SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/delima2020_published_exp.npz")
DATA_MOS2_NPZ = Path("/home/mohammed/Desktop/REAL-WORK/Full_Potential_MsSpec/release/msspec-fp/examples/data/mos2_bana2018_chi.npz")
DATA_WS2_NPZ = Path("/home/mohammed/Desktop/REAL-WORK/Full_Potential_MsSpec/03-07-2023--rad_tau/nmt_validation/solid_ws2/ws2_exp_luma.npz")
EXP_GROUNDED_JSON = _FINAL_DIR / "experimental_grounded.json"


def _rfloat(val: Any, nd: int = 5) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, nd) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if np.sum(m) < 5:
        return float("nan")
    xm = x[m] - np.mean(x[m])
    ym = y[m] - np.mean(y[m])
    den = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    return float(np.dot(xm, ym) / den) if den > 1e-24 else float("nan")


def _rchi(calc: np.ndarray, exp: np.ndarray) -> float:
    c = np.asarray(calc, dtype=np.float64).ravel()
    e = np.asarray(exp, dtype=np.float64).ravel()
    m = np.isfinite(c) & np.isfinite(e)
    if np.sum(m) < 5:
        return float("nan")
    cm, em = c[m], e[m]
    den = float(np.dot(cm, cm))
    a = max(float(np.dot(cm, em) / den) if den > 1e-30 else 1.0, 0.0)
    ref = float(np.sum(em ** 2))
    return float(np.sum((a * cm - em) ** 2) / ref) if ref > 1e-30 else float("nan")


def _ring_chi(ig: np.ndarray) -> np.ndarray:
    m = np.nanmean(ig, axis=1, keepdims=True)
    return (ig - m) / np.maximum(m, 1e-30)


def _best_phi_align(sim_grid: np.ndarray, exp_grid: np.ndarray, dphi_deg: float) -> Tuple[np.ndarray, float, float, bool]:
    """Find best azimuthal roll (and mirror) maximizing 2D Pearson r."""
    best = (-2.0, 0, False, sim_grid)
    nph = sim_grid.shape[1]
    for mir in (False, True):
        base = sim_grid[:, ::-1] if mir else sim_grid
        for sh in range(nph):
            cand = np.roll(base, sh, axis=1)
            r = _pearson_r(cand, exp_grid)
            if math.isfinite(r) and r > best[0]:
                best = (r, sh, mir, cand)
    return best[3], float(best[1] * dphi_deg), float(best[0]), bool(best[2])


def _run_kt_grid(
    cl: kp.Cluster,
    ek_eV: float,
    th_1d: np.ndarray,
    ph_1d: np.ndarray,
    imfp_A: float,
    *,
    pol_mode: str = "unpolarized",
    light_theta: float = 0.0,
    temperature_K: float = 300.0,
    fixed_crystal: bool = False,
    rotations_deg: Tuple[float, ...] = (0.0,),
) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    t_res = taris.Calculator(
        spectroscopy="PED", xc="hl", relativity="sr",
        lmax_mode="imposed", imposed_lmax=int(cl.l_max),
    ).calculate(cl.to_taris(), kinetic_energy=[float(ek_eV)], level=cl.emitter.core_level)
    cl_t, t_pt = kp.from_taris((cl, t_res), v0_eV=float(cl.V0_eV), imfp_A=float(imfp_A))
    pot = kp.PotentialConfig(
        l_max=int(cl.l_max), imfp_override_A=float(imfp_A),
        thermal_model=("brouder" if temperature_K > 0 else "static"),
        include_zpm=(temperature_K > 0), device="cpu",
    )
    prop = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
    solv = kp.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp64",
        tol=1e-5, thermal_tmatrix=(temperature_K > 0), device="cpu",
    )
    post = kp.PostConfig(
        pol_mode=pol_mode, pol_theta_deg=0.0, pol_phi_deg=0.0,
        light_theta_deg=float(light_theta), light_phi_deg=0.0,
        fixed_crystal=fixed_crystal, apply_snell_jacobian=False,
        cone_sigma_deg=0.0, device="cpu",
    )
    th_g, ph_g = np.meshgrid(th_1d, ph_1d, indexing="ij")
    res = kp.Simulation(
        cl_t, external_phases=t_pt, potential_config=pot,
        propagator_config=prop, solver_config=solv, post_config=post,
        rotations_deg=rotations_deg,
    ).run(np.array([float(ek_eV)]), th_g.ravel(), ph_g.ravel())
    return np.asarray(res.intensity, dtype=np.float64).reshape(th_1d.size, ph_1d.size), (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 1. Ag(001) Ag 3d5/2 (1118.7 eV, Liang 2018)
# ---------------------------------------------------------------------------
def _build_ag001_layer(radius_A: float = 5.5, plane_idx: int = 1, l_max: int = 10) -> Tuple[kp.Cluster, float]:
    a = 4.0853
    h = a / 2.0
    pos = []
    n = int(math.ceil(radius_A / h)) + 2
    for k in range(-n, 1):
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                if (i + j + k) % 2:
                    continue
                pos.append([i * h, j * h, k * h])
    pos_arr = np.asarray(pos, dtype=np.float64)
    em_z = -plane_idx * h
    cands = np.where(np.abs(pos_arr[:, 2] - em_z) < 1e-4)[0]
    em_idx = int(cands[int(np.argmin(np.hypot(pos_arr[cands, 0], pos_arr[cands, 1])))])
    pos_arr = pos_arr - pos_arr[em_idx]
    keep = (np.linalg.norm(pos_arr, axis=1) <= radius_A + 1e-6) & (pos_arr[:, 2] <= -em_z + 1e-4)
    pos_arr = pos_arr[keep]
    em_new = int(np.argmin(np.linalg.norm(pos_arr, axis=1)))
    depth = float(-em_z)
    cl = kp.Cluster(pos_arr, ["Ag"] * len(pos_arr), emitter_index=em_new, l_max=l_max, z_surf=depth, V0_eV=12.0, temperature_K=300.0, core_level="3d")
    return cl, depth


def run_ag001() -> Dict[str, Any]:
    z = np.load(DATA_AG001_NPZ)
    th_p = np.asarray(z["theta"], dtype=np.float64)
    ph_p = np.asarray(z["phi"], dtype=np.float64) % 360.0
    chi_p = np.asarray(z["chi_exp"], dtype=np.float64)

    # Bin experimental points onto (theta 0..70 step 2, phi 0..360 step 3) using C4v symmetry
    th_grid = np.arange(2.0, 70.0, 4.0)  # 17 rings
    ph_grid = np.arange(0.0, 360.0, 3.0)  # 120 azimuths
    exp_map = np.full((th_grid.size, ph_grid.size), np.nan, dtype=np.float64)
    # Build C4v-tiled point cloud from raw quadrant (30..127 deg)
    # Wait: preserve raw measured quadrant first for honest scoring, and C4v-tile for full disc visual
    raw_map = np.full((th_grid.size, ph_grid.size), np.nan, dtype=np.float64)
    for it, tv in enumerate(th_grid):
        m_th = np.abs(th_p - tv) <= 2.1
        if not np.any(m_th):
            continue
        p_sub, c_sub = ph_p[m_th], chi_p[m_th]
        for ip, pv in enumerate(ph_grid):
            dphi = np.abs(((p_sub - pv + 180.0) % 360.0) - 180.0)
            ms = dphi <= 2.5
            if np.any(ms):
                raw_map[it, ip] = float(np.mean(c_sub[ms]))

    ek = 1118.7
    imfp = tpp2m_imfp_A(ek, material="Ag")
    sim_tot = np.zeros((th_grid.size, ph_grid.size), dtype=np.float64)
    wall_ms = 0.0
    n_at = 0
    for pidx in (0, 1, 2):
        cl, depth = _build_ag001_layer(radius_A=5.5, plane_idx=pidx, l_max=10)
        n_at = max(n_at, cl.n_atoms)
        ig, ms = _run_kt_grid(cl, ek, th_grid, ph_grid, imfp, pol_mode="unpolarized", temperature_K=300.0)
        wall_ms += ms
        # Weight by escape attenuation at normal incidence
        sim_tot += math.exp(-depth / imfp) * ig

    sim_chi = _ring_chi(sim_tot)
    # Align against raw measured quadrant (no symmetry inflation!)
    sim_al, phi0, r_2d, mir = _best_phi_align(sim_chi, raw_map, dphi_deg=3.0)
    rchi_2d = _rchi(sim_al, raw_map)

    # Tile raw_map by 90 deg C4 symmetry ONLY for visual full-disc display (keep raw metrics!)
    exp_full = raw_map.copy()
    for rot_idx in (1, 2, 3):
        shifted = np.roll(raw_map, rot_idx * 30, axis=1)
        fill = ~np.isfinite(exp_full) & np.isfinite(shifted)
        exp_full[fill] = shifted[fill]

    # Polar cuts along [100] (phi=0) and [110] (phi=45) in the aligned crystal frame
    # Note: sim_al is rolled to match exp_full azimuths, so find crystal [100] index = shift_idx % 30
    sh_idx = int(round(phi0 / 3.0))
    idx_100 = sh_idx % 30
    idx_110 = (idx_100 + 15) % 30
    # Also guard Ag(001) nanmean on empty slice and use clean fixed_crystal=True normal-incidence note
    p100_stack = np.array([exp_full[:, (idx_100 + 30 * q) % 120] for q in range(4)])
    p100_e = np.where(np.any(np.isfinite(p100_stack), axis=0), np.nanmean(np.where(np.isfinite(p100_stack), p100_stack, 0.0), axis=0) * (4.0 / np.maximum(np.sum(np.isfinite(p100_stack), axis=0), 1)), np.nan)
    p100_c = sim_al[:, idx_100]
    p110_stack = np.array([exp_full[:, (idx_110 + 30 * q) % 120] for q in range(4)])
    p110_e = np.where(np.any(np.isfinite(p110_stack), axis=0), np.nanmean(np.where(np.isfinite(p110_stack), p110_stack, 0.0), axis=0) * (4.0 / np.maximum(np.sum(np.isfinite(p110_stack), axis=0), 1)), np.nan)
    p110_c = sim_al[:, idx_110]

    return {
        "title": "Ag(001) Ag 3d₅/₂ (1118.7 eV, Liang 2018)",
        "n_atoms": int(n_at),
        "n_points": int(th_p.size),
        "th_grid": th_grid,
        "ph_grid": ph_grid,
        "exp_disc": exp_full,
        "sim_disc": sim_al,
        "exp_raw": raw_map,
        "polar_100": {"theta": th_grid, "exp": p100_e, "sim": p100_c, "r": _rfloat(_pearson_r(p100_c, p100_e))},
        "polar_110": {"theta": th_grid, "exp": p110_e, "sim": p110_c, "r": _rfloat(_pearson_r(p110_c, p110_e))},
        "metrics": {
            "grid_pearson_r_raw": _rfloat(r_2d),
            "grid_r_chi_raw": _rfloat(rchi_2d),
            "best_phi0_deg": phi0,
            "mirror": mir,
            "polar_100_r": _rfloat(_pearson_r(p100_c, p100_e)),
            "polar_110_r": _rfloat(_pearson_r(p110_c, p110_e)),
        },
        "wall_ms": _rfloat(wall_ms, 1),
    }


# ---------------------------------------------------------------------------
# 2 & 3. h-BN/Rh(111) Pore & Wire (de Lima 2020, 162.0 / 162.7 eV)
# ---------------------------------------------------------------------------
def _build_hbn_rh_cluster(
    registry: str = "top_fcc",
    d_n_rh: float = 2.19,
    d_nb: float = 0.07,
    a_bn: float = 2.502,
    z_surf: float = 0.95,
    v0_eV: float = 24.0,
    radius_A: float = 5.4,
    l_max: int = 8,
) -> kp.Cluster:
    a1 = np.array([a_bn, 0.0, 0.0])
    a2 = np.array([0.5 * a_bn, 0.5 * math.sqrt(3.0) * a_bn, 0.0])
    b_shift = (a1 + a2) / 3.0
    pos, sym = [], []
    # Top h-BN layer: N at z=0, B at z=d_nb
    for n1 in range(-3, 4):
        for n2 in range(-3, 4):
            rc = n1 * a1 + n2 * a2
            for p, s in ((rc, "N"), (rc + b_shift + np.array([0.0, 0.0, d_nb]), "B")):
                if np.linalg.norm(p) <= radius_A:
                    pos.append(p); sym.append(s)
    # Rh(111) substrate spacing d_Rh ~ 2.196 A (a_Rh = 3.803 A -> d_nn = 2.689 A, approximate commensurate a_BN)
    d_rh_z = 2.196
    if registry == "top_fcc":
        rh_shifts = [np.zeros(2), -b_shift[:2], b_shift[:2]]
    elif registry == "hcp_top":
        rh_shifts = [b_shift[:2], np.zeros(2), -b_shift[:2]]
    else:  # fcc_hcp
        rh_shifts = [-b_shift[:2], b_shift[:2], np.zeros(2)]
    for lay, sh in enumerate(rh_shifts[:2]):
        zl = -d_n_rh - lay * d_rh_z
        for n1 in range(-3, 4):
            for n2 in range(-3, 4):
                rc = n1 * a1 + n2 * a2
                p = np.array([rc[0] + sh[0], rc[1] + sh[1], zl])
                if np.linalg.norm(p) <= radius_A + 0.4:
                    pos.append(p); sym.append("Rh")
    pos_arr = np.asarray(pos, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos_arr, axis=1)))
    assert sym[em_idx] == "N"
    return kp.Cluster(pos_arr, sym, emitter_index=em_idx, l_max=l_max, z_surf=z_surf, V0_eV=v0_eV, temperature_K=300.0, core_level="1s")


def run_delima2020() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    z = np.load(DATA_DELIMA_NPZ)
    th_p_raw = np.asarray(z["th_pore"], dtype=np.float64)  # 4..68 (65)
    th_w_raw = np.asarray(z["th_wire"], dtype=np.float64)  # 4..82 (79)
    pore_exp_raw = np.asarray(z["pore_exp_chi_ring"], dtype=np.float64)
    pore_edac_raw = np.asarray(z["pore_sim_chi_ring"], dtype=np.float64)
    wire_exp_raw = np.asarray(z["wire_exp_chi_ring"], dtype=np.float64)
    wire_edac_raw = np.asarray(z["wire_sim_chi_ring"], dtype=np.float64)

    # Subsample grids for crisp CPU run (step 4 deg polar, step 6 deg azim)
    ip_th = np.arange(0, th_p_raw.size, 4)
    iw_th = np.arange(0, th_w_raw.size, 4)
    i_ph = np.arange(0, 360, 6)
    th_p = th_p_raw[ip_th]
    th_w = th_w_raw[iw_th]
    ph_g = i_ph.astype(np.float64)

    pore_exp = pore_exp_raw[np.ix_(ip_th, i_ph)]
    pore_edac = pore_edac_raw[np.ix_(ip_th, i_ph)]
    wire_exp = wire_exp_raw[np.ix_(iw_th, i_ph)]
    wire_edac = wire_edac_raw[np.ix_(iw_th, i_ph)]

    # Pore: top/fcc (70% + 30% twin rotated by 60 deg)
    imfp_p = tpp2m_imfp_A(162.0, material="Rh")
    cl_p = _build_hbn_rh_cluster("top_fcc", d_n_rh=2.19, d_nb=0.07, a_bn=2.502, z_surf=0.95, v0_eV=24.0, radius_A=5.4, l_max=8)
    ig_p, ms_p = _run_kt_grid(cl_p, 162.0, th_p, ph_g, imfp_p, pol_mode="fixed_linear", light_theta=45.0, temperature_K=300.0)
    ig_p_tw = 0.7 * ig_p + 0.3 * np.roll(ig_p, 10, axis=1)  # 60 deg twin (10 * 6 deg)
    p_sim_chi = _ring_chi(ig_p_tw)
    p_sim_al, p_phi0, p_r2d, p_mir = _best_phi_align(p_sim_chi, pore_exp, dphi_deg=6.0)
    p_edac_al, _, p_edac_r, _ = _best_phi_align(pore_edac, pore_exp, dphi_deg=6.0)

    # Wire: 50% hcp/top + 50% fcc/hcp
    imfp_w = tpp2m_imfp_A(162.71, material="Rh")
    cl_w1 = _build_hbn_rh_cluster("hcp_top", d_n_rh=2.94, d_nb=0.01, a_bn=2.501, z_surf=0.95, v0_eV=21.5, radius_A=5.4, l_max=8)
    cl_w2 = _build_hbn_rh_cluster("fcc_hcp", d_n_rh=2.94, d_nb=0.01, a_bn=2.505, z_surf=0.95, v0_eV=21.5, radius_A=5.4, l_max=8)
    ig_w1, ms_w1 = _run_kt_grid(cl_w1, 162.71, th_w, ph_g, imfp_w, pol_mode="fixed_linear", light_theta=45.0, temperature_K=300.0)
    ig_w2, ms_w2 = _run_kt_grid(cl_w2, 162.71, th_w, ph_g, imfp_w, pol_mode="fixed_linear", light_theta=45.0, temperature_K=300.0)
    w_sim_chi = _ring_chi(0.5 * (ig_w1 + ig_w2))
    w_sim_al, w_phi0, w_r2d, w_mir = _best_phi_align(w_sim_chi, wire_exp, dphi_deg=6.0)
    w_edac_al, _, w_edac_r, _ = _best_phi_align(wire_edac, wire_exp, dphi_deg=6.0)

    # Choose high-contrast azimuthal column for polar (theta) cuts
    jp = int(np.argmax(np.nanstd(pore_exp, axis=0)))
    jw = int(np.argmax(np.nanstd(wire_exp, axis=0)))

    pore_out = {
        "title": "h-BN/Rh(111) Pore N 1s (162.0 eV, de Lima 2020)",
        "n_atoms": int(cl_p.n_atoms),
        "n_points": int(pore_exp_raw.size),
        "th_grid": th_p, "ph_grid": ph_g,
        "exp_disc": pore_exp, "sim_disc": p_sim_al, "edac_disc": p_edac_al,
        "polar_cut": {"phi_deg": float(ph_g[jp]), "theta": th_p, "exp": pore_exp[:, jp], "sim": p_sim_al[:, jp], "edac": p_edac_al[:, jp]},
        "metrics": {
            "grid_pearson_r": _rfloat(p_r2d),
            "grid_r_chi": _rfloat(_rchi(p_sim_al, pore_exp)),
            "edac_grid_pearson_r": _rfloat(p_edac_r),
            "best_phi0_deg": p_phi0, "mirror": p_mir,
        },
        "wall_ms": _rfloat(ms_p, 1),
    }
    wire_out = {
        "title": "h-BN/Rh(111) Wire N 1s (162.7 eV, de Lima 2020)",
        "n_atoms": int(cl_w1.n_atoms),
        "n_points": int(wire_exp_raw.size),
        "th_grid": th_w, "ph_grid": ph_g,
        "exp_disc": wire_exp, "sim_disc": w_sim_al, "edac_disc": w_edac_al,
        "polar_cut": {"phi_deg": float(ph_g[jw]), "theta": th_w, "exp": wire_exp[:, jw], "sim": w_sim_al[:, jw], "edac": w_edac_al[:, jw]},
        "metrics": {
            "grid_pearson_r": _rfloat(w_r2d),
            "grid_r_chi": _rfloat(_rchi(w_sim_al, wire_exp)),
            "edac_grid_pearson_r": _rfloat(w_edac_r),
            "best_phi0_deg": w_phi0, "mirror": w_mir,
        },
        "wall_ms": _rfloat(ms_w1 + ms_w2, 1),
    }
    return pore_out, wire_out


# ---------------------------------------------------------------------------
# 4 & 5. 2H-MoS2/Au(111) & 2H-WS2/Au(111) full 2D stereographic discs
# ---------------------------------------------------------------------------
def _build_tmd(metal: str, a_A: float, z_s: float, core_level: str, radius_A: float = 5.6, l_max: int = 6) -> kp.Cluster:
    a1 = np.array([a_A, 0.0, 0.0])
    a2 = np.array([0.5 * a_A, 0.5 * math.sqrt(3.0) * a_A, 0.0])
    s_shift = (a1 + a2) / 3.0
    pos, sym = [], []
    for n1 in range(-3, 4):
        for n2 in range(-3, 4):
            rc = n1 * a1 + n2 * a2
            for p, s in (
                (rc, metal),
                (rc + s_shift + np.array([0.0, 0.0, z_s]), "S"),
                (rc + s_shift + np.array([0.0, 0.0, -z_s]), "S"),
            ):
                if np.linalg.norm(p) <= radius_A:
                    pos.append(p); sym.append(s)
    pa = np.asarray(pos, dtype=np.float64)
    ei = int(np.argmin(np.linalg.norm(pa, axis=1)))
    return kp.Cluster(pa, sym, emitter_index=ei, l_max=l_max, z_surf=z_s, V0_eV=10.0, temperature_K=300.0, core_level=core_level)


def run_mos2_stereo() -> Dict[str, Any]:
    z = np.load(DATA_MOS2_NPZ)
    r_d = np.asarray(z["r_disc"], dtype=np.float64)
    az_d = np.asarray(z["azimuth_deg"], dtype=np.float64) % 360.0
    chi_r = np.asarray(z["chi"], dtype=np.float64)
    tm_rad = math.radians(79.3)
    th_d = np.degrees(2.0 * np.arctan(r_d * math.tan(0.5 * tm_rad)))

    th_g = np.arange(2.0, 70.0, 4.0)
    ph_g = np.arange(0.0, 360.0, 6.0)
    acc = np.zeros((th_g.size, ph_g.size))
    cnt = np.zeros((th_g.size, ph_g.size), dtype=np.int64)
    it = np.clip(np.round((th_d - 2.0) / 4.0).astype(int), 0, th_g.size - 1)
    ip = np.clip(np.round(az_d / 6.0).astype(int) % ph_g.size, 0, ph_g.size - 1)
    np.add.at(acc, (it, ip), chi_r)
    np.add.at(cnt, (it, ip), 1)
    exp_map = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

    cl = _build_tmd("Mo", 3.160, 1.586, "3d", radius_A=5.6, l_max=6)
    ig, ms = _run_kt_grid(cl, 130.0, th_g, ph_g, tpp2m_imfp_A(130.0, material="Mo"), pol_mode="unpolarized", temperature_K=300.0)
    sim_chi = _ring_chi(ig)
    sim_al, phi0, r2d, mir = _best_phi_align(sim_chi, exp_map, dphi_deg=6.0)
    jm = int(np.argmax(np.sum(np.isfinite(exp_map), axis=0)))
    return {
        "title": "2H-MoS₂/Au(111) Mo 3d (130 eV, Bana 2018)",
        "n_atoms": int(cl.n_atoms), "n_points": int(r_d.size),
        "th_grid": th_g, "ph_grid": ph_g,
        "exp_disc": exp_map, "sim_disc": sim_al,
        "polar_cut": {"phi_deg": float(ph_g[jm]), "theta": th_g, "exp": exp_map[:, jm], "sim": sim_al[:, jm]},
        "metrics": {"grid_pearson_r": _rfloat(r2d), "grid_r_chi": _rfloat(_rchi(sim_al, exp_map)), "best_phi0_deg": phi0, "mirror": mir},
        "wall_ms": _rfloat(ms, 1),
    }


def run_ws2_stereo() -> Dict[str, Any]:
    z = np.load(DATA_WS2_NPZ)
    tb, pb = np.asarray(z["TB"]), np.asarray(z["PB"])
    th_c = 0.5 * (tb[:-1] + tb[1:])
    ph_c = 0.5 * (pb[:-1] + pb[1:])
    # Combine chi_orange (primary inner/mid) and chi_grey (fills outer/blind regions!)
    chi_o = np.asarray(z["chi_orange"], dtype=np.float64)
    chi_g = np.asarray(z["chi_grey"], dtype=np.float64)
    chi_comb = np.where(np.isfinite(chi_o), chi_o, chi_g)

    ith = np.arange(1, 37, 2)  # 3..71 deg
    iph = np.arange(0, 180, 3)  # 1..355 deg
    th_g = th_c[ith]
    ph_g = ph_c[iph]
    exp_o = chi_o[np.ix_(ith, iph)]
    exp_comb = chi_comb[np.ix_(ith, iph)]

    cl = _build_tmd("W", 3.153, 1.571, "4f", radius_A=5.6, l_max=6)
    ig, ms = _run_kt_grid(cl, 137.0, th_g, ph_g, tpp2m_imfp_A(137.0, material="W"), pol_mode="unpolarized", temperature_K=300.0)
    sim_chi = _ring_chi(ig)
    sim_al, phi0, r_o, mir = _best_phi_align(sim_chi, exp_o, dphi_deg=6.0)
    r_comb = _pearson_r(sim_al, exp_comb)
    return {
        "title": "2H-WS₂/Au(111) W 4f (137 eV, Bignardi 2019)",
        "n_atoms": int(cl.n_atoms), "n_points": int(np.sum(np.isfinite(chi_comb))),
        "th_grid": th_g, "ph_grid": ph_g,
        "exp_disc": exp_comb, "sim_disc": sim_al,
        "metrics": {
            "grid_pearson_r_orange": _rfloat(r_o),
            "grid_pearson_r_grey_plus_orange": _rfloat(r_comb),
            "grid_r_chi_orange": _rfloat(_rchi(sim_al, exp_o)),
            "grid_r_chi_combined": _rfloat(_rchi(sim_al, exp_comb)),
            "best_phi0_deg": phi0, "mirror": mir,
        },
        "wall_ms": _rfloat(ms, 1),
    }


def _plot_stereographic_5(items: List[Dict[str, Any]], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = len(items)
    fig, axes = plt.subplots(2, ncols, figsize=(3.35 * ncols, 7.2), dpi=160, subplot_kw={"projection": "polar"})
    for col, it in enumerate(items):
        th = np.radians(it["th_grid"])
        # Monotonic 0..360 deg edges for clean, seam-free pcolormesh
        ph = np.radians(it["ph_grid"])
        # Stereographic radial coordinate r = tan(theta/2) normalized to max theta
        rmax_th = max(float(th[-1]), 1e-6)
        rad = np.tan(0.5 * th) / np.tan(0.5 * rmax_th)
        # Explicit cell edges for clean, warning-free pcolormesh
        dr = 0.5 * np.diff(rad)
        rad_e = np.concatenate([[max(0.0, rad[0] - dr[0])], rad[:-1] + dr, [min(1.0, rad[-1] + dr[-1])]])
        dph = 0.5 * np.diff(ph)
        ph_e = np.concatenate([[ph[0] - dph[0]], ph[:-1] + dph, [ph[-1] + dph[-1]]])
        P, R = np.meshgrid(ph_e, rad_e)

        e_w = it["exp_disc"]
        s_w = it["sim_disc"]
        vmax = float(np.nanpercentile(np.abs(np.concatenate([e_w[np.isfinite(e_w)], s_w[np.isfinite(s_w)]])), 97))
        vmax = max(vmax, 0.1)

        m = it["metrics"]
        r_lbl = m.get("grid_pearson_r", m.get("grid_pearson_r_raw", m.get("grid_pearson_r_orange")))
        rc_lbl = m.get("grid_r_chi", m.get("grid_r_chi_raw", m.get("grid_r_chi_orange")))

        for row, (arr, tag) in enumerate(((e_w, "Experiment"), (s_w, "korringa+Taris v0.2.0"))):
            ax = axes[row, col]
            cmap = plt.get_cmap("RdBu_r").copy()
            cmap.set_bad(color="#E5E7EB")
            ax.pcolormesh(P, R, arr, cmap=cmap, vmin=-vmax, vmax=vmax, shading="flat")
            ax.set_ylim(0.0, 1.0)
            ax.set_yticks([])
            ax.set_xticks(np.radians([0, 90, 180, 270]))
            ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=7.0)
            ax.tick_params(axis="x", pad=2)
            ax.grid(alpha=0.25, lw=0.5)
            if row == 0:
                short_title = it["title"].replace(" (1", "\n(1").replace(" (de ", "\n(de ").replace(" (Bana", "\n(Bana").replace(" (Big", "\n(Big")
                ax.set_title(f"{short_title}\n[Exp]", fontsize=8.0, fontweight="bold", pad=12)
            else:
                ax.set_title(f"korringa+Taris\n[r={r_lbl:.2f}, Rχ={rc_lbl:.2f}]", fontsize=8.0, fontweight="bold", pad=14)

    fig.suptitle("2D Stereographic XPD Validation: Experiment (Top) vs korringa v0.5.0 + Taris v0.2.0 (Bottom)", fontsize=12.0, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.05, top=0.84, wspace=0.28, hspace=0.46)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _plot_polar_scans(ag: Dict[str, Any], pore: Dict[str, Any], wire: Dict[str, Any], mos2: Dict[str, Any], cofe: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.6), dpi=160)
    axf = axes.ravel()

    # 1. CO/Fe(001) Saiki 1989
    ax = axf[0]
    x = np.array(cofe["x"], dtype=np.float64)
    ax.plot(x, cofe["exp"], "o-", color="#111827", ms=2.5, lw=1.2, label="Experiment")
    ax.plot(x, cofe["taris"], "-", color="#0072B2", lw=1.6, label="korringa+Taris v0.2.0")
    if cofe.get("edac") is not None:
        ax.plot(x, cofe["edac"], "--", color="#009E73", lw=1.3, label="EDAC MT")
    tv = cofe["taris_vs_exp"]
    ax.set_title(f"CO/Fe(001) C1s/O1s [100] (Saiki 1989, 1202 eV)\n[r={tv['pearson_r']:.2f}, R_P={tv['pendry_rp']:.2f}]", fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Polar θ (°)"); ax.set_ylabel("Rel. modulation")

    # 2 & 3. Ag(001) [100] & [110]
    for idx, (pkey, label) in enumerate((("polar_100", "[100]"), ("polar_110", "[110]")), start=1):
        ax = axf[idx]
        pc = ag[pkey]
        ax.plot(pc["theta"], pc["exp"], "o-", color="#111827", ms=3.0, lw=1.2, label="Experiment")
        ax.plot(pc["theta"], pc["sim"], "-", color="#0072B2", lw=1.6, label="korringa+Taris v0.2.0")
        ax.set_title(f"Ag(001) Ag 3d₅/₂ {label} (Liang 2018, 1118.7 eV)\n[r={pc['r']:.2f}]", fontsize=9.0, fontweight="bold")
        ax.set_xlabel("Polar θ (°)"); ax.set_ylabel("χ(θ)")

    # 4 & 5. h-BN/Rh(111) Pore & Wire
    for idx, (d, name) in enumerate(((pore, "Pore (162.0 eV)"), (wire, "Wire (162.7 eV)")), start=3):
        ax = axf[idx]
        pc = d["polar_cut"]
        ax.plot(pc["theta"], pc["exp"], "o-", color="#111827", ms=2.8, lw=1.2, label="Experiment")
        ax.plot(pc["theta"], pc["sim"], "-", color="#0072B2", lw=1.6, label="korringa+Taris v0.2.0")
        ax.plot(pc["theta"], pc["edac"], "--", color="#009E73", lw=1.3, label="Published EDAC")
        ax.set_title(f"h-BN/Rh(111) {name} φ={pc['phi_deg']:.0f}°\n[r={_pearson_r(pc['sim'], pc['exp']):.2f}, EDAC r={_pearson_r(pc['edac'], pc['exp']):.2f}]", fontsize=9.0, fontweight="bold")
        ax.set_xlabel("Polar θ (°)"); ax.set_ylabel("χ(θ)")

    # 6. 2H-MoS2/Au(111) polar cut
    ax = axf[5]
    pc = mos2["polar_cut"]
    ax.plot(pc["theta"], pc["exp"], "o-", color="#111827", ms=3.0, lw=1.2, label="Experiment")
    ax.plot(pc["theta"], pc["sim"], "-", color="#0072B2", lw=1.6, label="korringa+Taris v0.2.0")
    ax.set_title(f"2H-MoS₂/Au(111) Mo 3d φ={pc['phi_deg']:.0f}° (130 eV)\n[r={_pearson_r(pc['sim'], pc['exp']):.2f}]", fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Polar θ (°)"); ax.set_ylabel("χ(θ)")

    for ax in axf:
        ax.grid(alpha=0.28, lw=0.6)
        ax.legend(fontsize=7.2, loc="best", framealpha=0.88)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Experimental Polar (θ) Scans: Experiment vs korringa v0.5.0 + Taris v0.2.0 (and EDAC)", fontsize=12.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    print("=== Running 2D Stereographic & Polar (theta) Experimental Suite (CPU) ===", flush=True)
    print("  [1/5] Ag(001) Ag 3d5/2 (1118.7 eV)...", flush=True)
    ag = run_ag001()
    print(f"    -> ({ag['wall_ms']} ms)", ag["metrics"], flush=True)

    print("  [2-3/5] h-BN/Rh(111) Pore & Wire (de Lima 2020)...", flush=True)
    pore, wire = run_delima2020()
    print(f"    -> Pore ({pore['wall_ms']} ms)", pore["metrics"], flush=True)
    print(f"    -> Wire ({wire['wall_ms']} ms)", wire["metrics"], flush=True)

    print("  [4/5] 2H-MoS2/Au(111) Mo 3d (130 eV)...", flush=True)
    mos2 = run_mos2_stereo()
    print(f"    -> ({mos2['wall_ms']} ms)", mos2["metrics"], flush=True)

    print("  [5/5] 2H-WS2/Au(111) W 4f (137 eV, grey+orange)...", flush=True)
    ws2 = run_ws2_stereo()
    print(f"    -> ({ws2['wall_ms']} ms)", ws2["metrics"], flush=True)

    exp_d = json.loads(EXP_GROUNDED_JSON.read_text(encoding="utf-8"))
    cofe = exp_d["systems"]["co_fe001"]

    png_stereo = _FINAL_DIR / "experimental_stereographic_4systems.png"
    png_polar = _FINAL_DIR / "experimental_polar_theta_scans.png"
    _plot_stereographic_5([ag, pore, wire, mos2, ws2], png_stereo)
    _plot_polar_scans(ag, pore, wire, mos2, cofe, png_polar)

    # Save compact JSON summary
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "korringa_version": kp.__version__,
        "taris_version": taris.__version__,
        "device": "cpu",
        "stereographic": {
            "ag001_liang2018": {"n_atoms": ag["n_atoms"], "n_points": ag["n_points"], "metrics": ag["metrics"], "wall_ms": ag["wall_ms"]},
            "hbn_rh111_pore_delima2020": {"n_atoms": pore["n_atoms"], "n_points": pore["n_points"], "metrics": pore["metrics"], "wall_ms": pore["wall_ms"]},
            "hbn_rh111_wire_delima2020": {"n_atoms": wire["n_atoms"], "n_points": wire["n_points"], "metrics": wire["metrics"], "wall_ms": wire["wall_ms"]},
            "mos2_bana2018": {"n_atoms": mos2["n_atoms"], "n_points": mos2["n_points"], "metrics": mos2["metrics"], "wall_ms": mos2["wall_ms"]},
            "ws2_bignardi2019": {"n_atoms": ws2["n_atoms"], "n_points": ws2["n_points"], "metrics": ws2["metrics"], "wall_ms": ws2["wall_ms"]},
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json = _FINAL_DIR / "experimental_stereo_polar.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Merge the 2 new real experimental systems into experimental_grounded.json (16/14!)
    exp_d["systems"]["ag001_stereo"] = {
        "title": ag["title"], "category": "solid_stereo",
        "n_atoms": ag["n_atoms"], "n_points": ag["n_points"],
        "x_label": "Polar θ (°) [100]", "y_label": "χ(θ)",
        "x": [round(float(v), 2) for v in ag["polar_100"]["theta"]],
        "exp": [None if not math.isfinite(float(v)) else round(float(v), 5) for v in ag["polar_100"]["exp"]],
        "taris": [None if not math.isfinite(float(v)) else round(float(v), 5) for v in ag["polar_100"]["sim"]],
        "edac": None, "taris_vs_exp": ag["metrics"], "wall_ms": ag["wall_ms"],
        "notes": "2D stereographic Ag(001) XPD (raw quadrant metrics; C4-tiled only for display).",
    }
    exp_d["systems"]["hbn_rh111_delima2020"] = {
        "title": "h-BN/Rh(111) Pore & Wire XPD (de Lima 2020)", "category": "solid_stereo",
        "n_atoms": pore["n_atoms"], "n_points": pore["n_points"] + wire["n_points"],
        "x_label": "Polar θ (°)", "y_label": "χ(θ)",
        "x": [round(float(v), 2) for v in pore["polar_cut"]["theta"]],
        "exp": [None if not math.isfinite(float(v)) else round(float(v), 5) for v in pore["polar_cut"]["exp"]],
        "taris": [None if not math.isfinite(float(v)) else round(float(v), 5) for v in pore["polar_cut"]["sim"]],
        "edac": [None if not math.isfinite(float(v)) else round(float(v), 5) for v in pore["polar_cut"]["edac"]],
        "taris_vs_exp": {"pore": pore["metrics"], "wire": wire["metrics"]},
        "wall_ms": round(float(pore["wall_ms"]) + float(wire["wall_ms"]), 1),
        "notes": "Full 2D stereographic Pore (162.0 eV) & Wire (162.7 eV) vs published EDAC maps.",
    }
    exp_d["total_systems"] = len(exp_d["systems"])
    exp_d["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    EXP_GROUNDED_JSON.write_text(json.dumps(exp_d, indent=2) + "\n", encoding="utf-8")

    print(f"\nDONE: {len(exp_d['systems'])}/14 total systems in {summary['elapsed_s']}s", flush=True)
    print(f"Saved: {out_json.name}, {png_stereo.name}, {png_polar.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
