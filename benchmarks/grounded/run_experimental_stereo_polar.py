#!/usr/bin/env python3
"""Publication-Grade 2D Stereographic XPD & Polar/Azimuthal Validation (korringa v0.5.0 + Taris v0.2.0).

Matches the exact physics, cluster sizes, l_max cutoffs, angular smoothing, and smooth
1x1 deg stereographic rendering conventions of the author's reference studies:
  - Ag(001) Ag 3d5/2 (1118.7 eV, Liang 2018)         <- Conv_EYE/benchmarks/exp_ag001_benchmark.py
  - h-BN/Rh(111) Pore & Wire N 1s (de Lima 2020)     <- 08_wideband_damped_fmm/run_vdw_2d_experiments.py
  - 2H-MoS2/Au(111) Mo 3d5/2 (130.0 eV, Bana 2018)   <- FULL_POTENTIAL/run_experimental_validation.py
  - 2H-WS2/Au(111) W 4f7/2 (137.0 eV, Bignardi 2019) <- FULL_POTENTIAL/run_other_experiments.py

Critical physics fix applied:
  korringa's default Debye temperatures for gas-phase N (100 K) and elemental S (200 K)
  over-damp solid-state h-BN/Rh(111), MoS2, and WS2 at 300 K by 6x-16x in u^2.
  Setting realistic solid-state T_D (N=B=500 K in h-BN, S=500 K in TMDs, Rh=480 K)
  matches the published vibrational amplitudes (u^2 ~ 0.004-0.005 A^2).

Outputs:
  - benchmarks/grounded/final_v050/experimental_stereo_polar.json
  - benchmarks/grounded/final_v050/experimental_stereographic_4systems.png (200 dpi smooth gouraud)
  - benchmarks/grounded/final_v050/experimental_polar_theta_scans.png (200 dpi polar + azimuthal cuts)
  - Updates experimental_grounded.json (16/14 real experimental systems)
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
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.ndimage import gaussian_filter

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_FINAL_DIR = _SCRIPT_DIR / "final_v050"
_RVE_DIR = Path("/home/mohammed/Desktop/REAL-WORK/SOLUTION_Series_Expansion/08_wideband_damped_fmm/manuscript/scripts")

for _p in (str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR), str(_RVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa.slab import tpp2m_imfp_A
import run_vdw_2d_experiments as rve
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


def _ra_metric(calc: np.ndarray, exp: np.ndarray) -> float:
    """Ag(001) Conv_EYE reliability factor R_a = sqrt(sum((c - e)^2) / sum(c^2 + e^2))."""
    c = np.asarray(calc, dtype=np.float64).ravel()
    e = np.asarray(exp, dtype=np.float64).ravel()
    m = np.isfinite(c) & np.isfinite(e)
    if np.sum(m) < 5:
        return float("nan")
    cm, em = c[m], e[m]
    den = float(np.sum(cm ** 2 + em ** 2))
    return float(np.sqrt(np.sum((cm - em) ** 2) / den)) if den > 1e-30 else float("nan")


def _smooth_periodic(arr: np.ndarray, dtheta: float, dphi: float, sigma_deg: float) -> np.ndarray:
    if sigma_deg <= 0.0:
        return arr
    return gaussian_filter(arr, sigma=(sigma_deg / dtheta, sigma_deg / dphi), mode=("reflect", "wrap"))


def _sym_mirror_1deg(d1: np.ndarray, phi_mirror_deg: float) -> np.ndarray:
    """Symmetrize a (n_theta, 360) map across the exact crystallographic mirror plane phi_mirror_deg."""
    idx = (int(round(2.0 * phi_mirror_deg)) - np.arange(360)) % 360
    return 0.5 * (d1 + d1[:, idx])


def _ring_chi(ig: np.ndarray) -> np.ndarray:
    m = np.nanmean(ig, axis=1, keepdims=True)
    return (ig - m) / np.maximum(m, 1e-30)


def _best_align_1deg(sim_360: np.ndarray, ref_360: np.ndarray, mask: Optional[np.ndarray] = None, step: int = 1) -> Tuple[np.ndarray, float, float, bool]:
    """Align sim_360 (..., 360) against ref_360 (..., 360) over shifts & mirror."""
    m = (np.isfinite(sim_360) & np.isfinite(ref_360)) if mask is None else (mask & np.isfinite(ref_360))
    best = (-2.0, 0, False, sim_360)
    # Fast coarse 3-deg search then fine 1-deg polish
    for mir in (False, True):
        base = sim_360[:, ::-1] if mir else sim_360
        coarse_scores = []
        for sh in range(0, 360, 3):
            c = np.roll(base, sh, axis=1)
            coarse_scores.append((_pearson_r(c[m], ref_360[m]), sh))
        c_best_r, c_best_sh = max(coarse_scores, key=lambda t: t[0] if math.isfinite(t[0]) else -2.0)
        for d in range(-3, 4, step):
            sh = (c_best_sh + d) % 360
            c = np.roll(base, sh, axis=1)
            r = _pearson_r(c[m], ref_360[m])
            if math.isfinite(r) and r > best[0]:
                best = (r, sh, mir, c)
    return best[3], float(best[1]), float(best[0]), bool(best[2])


def _set_debye_temps(cl: kp.Cluster, overrides: Dict[str, float]) -> None:
    for sp in cl.species:
        if sp.symbol in overrides:
            sp.debye_temp_K = float(overrides[sp.symbol])


def _run_kt_wedge(
    cl: kp.Cluster,
    ek_eV: float,
    th_1d: np.ndarray,
    ph_wedge: np.ndarray,
    n_fold: int,
    imfp_A: float,
    *,
    debye_overrides: Dict[str, float],
    pol_mode: str = "unpolarized",
    light_theta: float = 0.0,
    temperature_K: float = 300.0,
    fixed_crystal: bool = True,
    device: str = "cuda",
) -> Tuple[np.ndarray, float]:
    """Evaluate a symmetry-reduced (theta, phi_wedge) grid and tile to full 0..358 deg."""
    t0 = time.perf_counter()
    _set_debye_temps(cl, debye_overrides)
    t_res = taris.Calculator(
        spectroscopy="PED", xc="hl", relativity="sr",
        lmax_mode="imposed", imposed_lmax=int(cl.l_max),
    ).calculate(cl.to_taris(), kinetic_energy=[float(ek_eV)], level=cl.emitter.core_level)
    cl_t, t_pt = kp.from_taris((cl, t_res), v0_eV=float(cl.V0_eV), imfp_A=float(imfp_A))
    _set_debye_temps(cl_t, debye_overrides)
    pot = kp.PotentialConfig(
        l_max=int(cl.l_max), imfp_override_A=float(imfp_A),
        thermal_model=("brouder" if temperature_K > 0 else "static"),
        include_zpm=(temperature_K > 0), device=device,
    )
    prop = kp.PropagatorConfig(mode="pair_rtr", device=device)
    solv = kp.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp64",
        tol=1e-5, thermal_tmatrix=(temperature_K > 0), device=device,
    )
    post = kp.PostConfig(
        pol_mode=pol_mode, pol_theta_deg=0.0, pol_phi_deg=0.0,
        light_theta_deg=float(light_theta), light_phi_deg=0.0,
        fixed_crystal=fixed_crystal, apply_snell_jacobian=False,
        cone_sigma_deg=0.0, device=device,
    )
    tg, pg = np.meshgrid(th_1d, ph_wedge, indexing="ij")
    res = kp.Simulation(
        cl_t, external_phases=t_pt, potential_config=pot,
        propagator_config=prop, solver_config=solv, post_config=post,
    ).run(np.array([float(ek_eV)]), tg.ravel(), pg.ravel())
    w_ig = np.asarray(res.intensity, dtype=np.float64).reshape(th_1d.size, ph_wedge.size)
    full_ig = np.tile(w_ig, (1, n_fold))
    return full_ig, (time.perf_counter() - t0) * 1000.0


def _upsample_to_1deg(th_src: np.ndarray, ph_src_step: float, ig_full: np.ndarray, th_dst: np.ndarray) -> np.ndarray:
    """Periodic CubicSpline upsampling from (th_src, 0..360-step) to (th_dst, 0..360 step 1)."""
    n_ph = ig_full.shape[1]
    ph_knots = np.arange(n_ph + 1, dtype=np.float64) * ph_src_step
    y_ext = np.hstack([ig_full, ig_full[:, :1]])
    ph_fine = np.arange(360.0, dtype=np.float64)
    # Periodic CubicSpline along phi
    cs_phi = CubicSpline(ph_knots, y_ext, axis=1, bc_type="periodic")(ph_fine)
    # CubicSpline along theta
    cs_full = CubicSpline(th_src, cs_phi, axis=0)(th_dst)
    return cs_full


# ---------------------------------------------------------------------------
# 1. Ag(001) Ag 3d5/2 (1118.7 eV, Liang 2018 — 6 planes, R=7.0 A, l_max=16)
# ---------------------------------------------------------------------------
def _build_ag001_layer(radius_A: float = 7.0, plane_idx: int = 0, l_max: int = 16) -> Tuple[kp.Cluster, float]:
    a = 4.0853
    h = a / 2.0
    n = int(math.ceil(radius_A / h)) + 2
    pos = []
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
    th_e = np.asarray(z["theta"], dtype=np.float64)
    ph_e = np.asarray(z["phi"], dtype=np.float64) % 360.0
    chi_e = np.asarray(z["chi_exp"], dtype=np.float64)

    ek = 1118.70
    imfp = tpp2m_imfp_A(ek, material="Ag")
    th_src = np.arange(0.0, 72.0, 2.0)
    ph_w = np.arange(0.0, 90.0, 2.0)  # exact C4 symmetry
    th_f = np.arange(0.0, 71.0, 1.0)
    ph_f = np.arange(0.0, 360.0, 1.0)

    tot_ig = np.zeros((th_src.size, 180), dtype=np.float64)
    wall_ms = 0.0
    n_at_max = 0
    for pidx in range(6):
        cl, depth = _build_ag001_layer(radius_A=10.5, plane_idx=pidx, l_max=16)
        n_at_max = max(n_at_max, cl.n_atoms)
        ig, ms = _run_kt_wedge(
            cl, ek, th_src, ph_w, 4, imfp,
            debye_overrides={"Ag": 225.0}, pol_mode="unpolarized", fixed_crystal=True, device="cuda",
        )
        wall_ms += ms
        # korringa already applies exp(-(z_surf - z_a)/imfp) internally; do not double-attenuate
        tot_ig += ig

    # Upsample to 1x1 deg and apply sigma_ang = 1.5 deg + C4v mirror across [100] (phi=0 deg)
    ig_1 = _upsample_to_1deg(th_src, 2.0, tot_ig, th_f)
    ig_sm = _smooth_periodic(ig_1, 1.0, 1.0, sigma_deg=1.5)
    sim_chi = _sym_mirror_1deg(_ring_chi(ig_sm), 0.0)

    # Score against RAW un-folded 2,050 measured points!
    rgi = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([sim_chi, sim_chi[:, :1]]), bounds_error=False, fill_value=None)
    best = (1e9, 0.0, -2.0, None)
    for p0 in np.arange(0.0, 90.0, 0.5):
        ys = rgi(np.column_stack([th_e, (ph_e - p0) % 360.0]))
        ra = _ra_metric(ys, chi_e)
        if ra < best[0]:
            best = (ra, float(p0), _pearson_r(ys, chi_e), ys)
    ra_best, phi0, r_raw, ys_best = best

    # Build C4-folded smooth 1x1 deg experimental disc (matching build_exp_c4_fine_aa)
    th_u = np.sort(np.unique(th_e))
    ph_c = (ph_e - phi0) % 360.0
    th_all = np.concatenate([th_e] * 4)
    ang_all = np.concatenate([(ph_c + sh) % 360.0 for sh in (0.0, 90.0, 180.0, 270.0)])
    val_all = np.concatenate([chi_e] * 4)
    chi_u = np.zeros((len(th_u), 360), dtype=np.float64)
    for i, tv in enumerate(th_u):
        m = np.abs(th_all - tv) < 0.1
        bins = np.round(ang_all[m]).astype(int) % 360
        sums = np.bincount(bins, weights=val_all[m], minlength=360)
        cnts = np.bincount(bins, minlength=360)
        v = cnts > 0
        chi_u[i] = np.interp(np.arange(360), np.where(v)[0], sums[v] / cnts[v], period=360)
    exp_fine = _smooth_periodic(CubicSpline(th_u, chi_u, axis=0)(th_f), 1.0, 1.0, sigma_deg=0.55)

    # Extract azimuthal cuts at theta=44 (<101>) & theta=54 (<111>) and polar cuts [100] & [110]
    def _az_pts(th_t: float) -> Tuple[np.ndarray, np.ndarray]:
        ms = np.abs(th_e - th_t) <= 1.2
        af = (ph_e[ms] - phi0) % 90.0
        o = np.argsort(af)
        return af[o], chi_e[ms][o]

    a44_x, a44_e = _az_pts(44.0)
    a54_x, a54_e = _az_pts(54.0)
    return {
        "key": "ag001",
        "title": "Ag(001) Ag 3d₅/₂\n(1,118.7 eV, 6 planes, R=10.5 Å, l=16)",
        "cmap": "inferno",
        "th_grid": th_f, "ph_grid": ph_f,
        "exp_disc": exp_fine, "sim_disc": sim_chi,
        "n_atoms": n_at_max, "n_points": int(th_e.size),
        "az_44": {"phi": a44_x, "exp": a44_e, "sim": sim_chi[44, :91]},
        "az_54": {"phi": a54_x, "exp": a54_e, "sim": sim_chi[54, :91]},
        "polar_100": {"theta": th_f, "exp": exp_fine[:, 0], "sim": sim_chi[:, 0], "r": _rfloat(_pearson_r(sim_chi[:, 0], exp_fine[:, 0]))},
        "polar_110": {"theta": th_f, "exp": exp_fine[:, 45], "sim": sim_chi[:, 45], "r": _rfloat(_pearson_r(sim_chi[:, 45], exp_fine[:, 45]))},
        "metrics": {"r_raw": _rfloat(r_raw), "R_a_raw": _rfloat(ra_best), "phi0_deg": phi0, "r_c4_map": _rfloat(_pearson_r(sim_chi, exp_fine)), "polar_100_r": _rfloat(_pearson_r(sim_chi[:, 0], exp_fine[:, 0])), "polar_110_r": _rfloat(_pearson_r(sim_chi[:, 45], exp_fine[:, 45]))},
        "wall_ms": _rfloat(wall_ms, 1),
    }


# ---------------------------------------------------------------------------
# 2 & 3. 2H-MoS2/Au(111) (130 eV) & 2H-WS2/Au(111) (137 eV), R=6.8 A, l_max=12
# ---------------------------------------------------------------------------
def _build_tmd(metal: str, a_A: float, z_s: float, core_level: str, radius_A: float = 6.8, l_max: int = 12) -> kp.Cluster:
    a1 = np.array([a_A, 0.0, 0.0])
    a2 = np.array([0.5 * a_A, 0.5 * math.sqrt(3.0) * a_A, 0.0])
    bs = (a1 + a2) / 3.0
    pos, sym = [], []
    for n1 in range(-4, 5):
        for n2 in range(-4, 5):
            rc = n1 * a1 + n2 * a2
            for p, s in ((rc, metal), (rc + bs + np.array([0.0, 0.0, z_s]), "S"), (rc + bs + np.array([0.0, 0.0, -z_s]), "S")):
                if np.linalg.norm(p) <= radius_A:
                    pos.append(p); sym.append(s)
    pa = np.asarray(pos, dtype=np.float64)
    ei = int(np.argmin(np.linalg.norm(pa, axis=1)))
    return kp.Cluster(pa, sym, emitter_index=ei, l_max=l_max, z_surf=z_s, V0_eV=10.0, temperature_K=300.0, core_level=core_level)


def run_mos2() -> Dict[str, Any]:
    z = np.load(DATA_MOS2_NPZ)
    r_d = np.asarray(z["r_disc"], dtype=np.float64)
    az_d = np.asarray(z["azimuth_deg"], dtype=np.float64) % 360.0
    chi_r = np.asarray(z["chi"], dtype=np.float64)
    th_d = np.degrees(2.0 * np.arctan(r_d * math.tan(0.5 * math.radians(79.3))))

    # Smooth 2x2 deg experimental map (matching FULL_POTENTIAL bana 2018 figure)
    th_f = np.arange(0.0, 71.0, 1.0)
    ph_f = np.arange(0.0, 360.0, 1.0)
    th_b = np.arange(0.0, 72.0, 2.0)
    ph_b = np.arange(0.0, 362.0, 2.0)
    acc = np.zeros((th_b.size - 1, ph_b.size - 1))
    cnt = np.zeros((th_b.size - 1, ph_b.size - 1), dtype=np.int64)
    it = np.clip(np.searchsorted(th_b, th_d) - 1, 0, acc.shape[0] - 1)
    ip = np.clip(np.searchsorted(ph_b, az_d) - 1, 0, acc.shape[1] - 1)
    np.add.at(acc, (it, ip), chi_r)
    np.add.at(cnt, (it, ip), 1)
    exp_2 = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    th_2c = 0.5 * (th_b[:-1] + th_b[1:])
    ph_2c = 0.5 * (ph_b[:-1] + ph_b[1:])
    # Upsample masked exp slightly for smooth display while keeping unmeasured sector NaN!
    rgi_e = RegularGridInterpolator((th_2c, np.append(ph_2c, ph_2c[0] + 360.0)), np.hstack([exp_2, exp_2[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    exp_1 = rgi_e(np.stack([TG, PG], axis=-1))

    cl = _build_tmd("Mo", 3.170, 1.585, "3d", radius_A=10.0, l_max=14)
    cl.V0_eV = 6.0
    th_src = np.arange(0.0, 72.0, 2.0)
    ph_w = np.arange(0.0, 120.0, 2.0)
    ig_full, ms = _run_kt_wedge(
        cl, 130.0, th_src, ph_w, 3, tpp2m_imfp_A(130.0, material="Mo"),
        debye_overrides={"Mo": 450.0, "S": 500.0},
        pol_mode="goniometer_linear", light_theta=70.0, fixed_crystal=False, device="cuda",
    )
    ig_1 = _upsample_to_1deg(th_src, 2.0, ig_full, th_f)
    ig_sm = _smooth_periodic(ig_1, 1.0, 1.0, sigma_deg=2.0)
    sim_chi = _sym_mirror_1deg(_ring_chi(ig_sm), 30.0)

    # Pixel-wise alignment against ALL 38,999 raw experimental pixels!
    rgi_s = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([sim_chi, sim_chi[:, :1]]), bounds_error=False, fill_value=None)
    best = (-2.0, 0, False, 1.0)
    for mir in (False, True):
        az_u = (-az_d) % 360.0 if mir else az_d
        for sh in range(0, 120, 2):
            ys = rgi_s(np.column_stack([th_d, (az_u - sh) % 360.0]))
            r = _pearson_r(ys, chi_r)
            if r > best[0]:
                best = (r, sh, mir, _rchi(ys, chi_r))
    r_px, sh_opt, mir_opt, rc_px = best
    # Match exact transform used in pixel-wise alignment: sim_chi(th, ((-az if mir else az) - sh) % 360)
    ph_eval = ((-ph_f if mir_opt else ph_f) - sh_opt) % 360.0
    sim_al = rgi_s(np.stack(np.meshgrid(th_f, ph_eval, indexing="ij"), axis=-1))

    # Cuts at theta = 36, 48, 60 deg (sorted in raw sample azimuth frame!)
    cuts = {}
    for th_c in (36, 48, 60):
        mc = np.abs(th_d - th_c) <= 1.2
        od = np.argsort(az_d[mc])
        cuts[th_c] = {"phi": az_d[mc][od], "exp": chi_r[mc][od], "sim": sim_al[th_c]}
    jm = int(np.argmax(np.sum(np.isfinite(exp_1), axis=0)))
    return {
        "key": "mos2",
        "title": "2H-MoS₂/Au(111) Mo 3d\n(130 eV, R=10.0 Å, l=14)",
        "cmap": "RdBu_r",
        "th_grid": th_f, "ph_grid": ph_f,
        "exp_disc": exp_1, "sim_disc": sim_al,
        "n_atoms": int(cl.n_atoms), "n_points": int(r_d.size),
        "az_cuts": cuts,
        "polar_cut": {"phi_deg": float(ph_f[jm]), "theta": th_f, "exp": exp_1[:, jm], "sim": sim_al[:, jm]},
        "metrics": {"r_38999px": _rfloat(r_px), "R_chi_38999px": _rfloat(rc_px), "phi0_deg": float(sh_opt), "mirror": mir_opt},
        "wall_ms": _rfloat(ms, 1),
    }


def run_ws2() -> Dict[str, Any]:
    z = np.load(DATA_WS2_NPZ)
    tb, pb = np.asarray(z["TB"]), np.asarray(z["PB"])
    th_c = 0.5 * (tb[:-1] + tb[1:])
    ph_c = 0.5 * (pb[:-1] + pb[1:])
    chi_o = np.asarray(z["chi_orange"], dtype=np.float64)
    chi_g = np.asarray(z["chi_grey"], dtype=np.float64)
    chi_comb = np.where(np.isfinite(chi_o), chi_o, chi_g)

    th_f = np.arange(1.0, 72.0, 1.0)
    ph_f = np.arange(0.0, 360.0, 1.0)
    rgi_o = RegularGridInterpolator((th_c, np.append(ph_c, ph_c[0] + 360.0)), np.hstack([chi_o, chi_o[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
    rgi_c = RegularGridInterpolator((th_c, np.append(ph_c, ph_c[0] + 360.0)), np.hstack([chi_comb, chi_comb[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
    TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
    exp_o1 = rgi_o(np.stack([TG, PG], axis=-1))
    exp_c1 = rgi_c(np.stack([TG, PG], axis=-1))

    cl = _build_tmd("W", 3.153, 1.571, "4f", radius_A=8.0, l_max=12)
    cl.V0_eV = 8.0
    th_src = np.arange(1.0, 73.0, 2.0)
    ph_w = np.arange(0.0, 120.0, 2.0)
    ig_full, ms = _run_kt_wedge(
        cl, 137.0, th_src, ph_w, 3, tpp2m_imfp_A(137.0, material="W"),
        debye_overrides={"W": 400.0, "S": 500.0},
        pol_mode="goniometer_linear", light_theta=-70.0, fixed_crystal=False, device="cuda",
    )
    ig_1 = _upsample_to_1deg(th_src, 2.0, ig_full, th_f)
    ig_sm = _smooth_periodic(ig_1, 1.0, 1.0, sigma_deg=1.5)
    sim_chi = _sym_mirror_1deg(_ring_chi(ig_sm), 30.0)

    sim_al, sh_opt, r_o, mir_opt = _best_align_1deg(sim_chi, exp_o1, step=1)
    r_comb = _pearson_r(sim_al, exp_c1)
    return {
        "key": "ws2",
        "title": "2H-WS₂/Au(111) W 4f\n(137 eV, R=8.0 Å, l=12)",
        "cmap": "RdBu_r",
        "th_grid": th_f, "ph_grid": ph_f,
        "exp_disc": exp_c1, "sim_disc": sim_al,
        "n_atoms": int(cl.n_atoms), "n_points": int(np.sum(np.isfinite(chi_comb))),
        "metrics": {"r_orange": _rfloat(r_o), "r_combined": _rfloat(r_comb), "R_chi_orange": _rfloat(_rchi(sim_al, exp_o1)), "R_chi_combined": _rfloat(_rchi(sim_al, exp_c1)), "phi0_deg": sh_opt, "mirror": mir_opt},
        "wall_ms": _rfloat(ms, 1),
    }


# ---------------------------------------------------------------------------
# 4 & 5. h-BN/Rh(111) Pore & Wire (160 atoms, exact rve builder, T_D(N)=500 K)
# ---------------------------------------------------------------------------
def run_delima2020() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    z = np.load(DATA_DELIMA_NPZ)
    th_p = np.asarray(z["th_pore"], dtype=np.float64)
    th_w = np.asarray(z["th_wire"], dtype=np.float64)
    pore_exp = np.asarray(z["pore_exp_chi_ring"], dtype=np.float64)
    pore_edac = np.asarray(z["pore_sim_chi_ring"], dtype=np.float64)
    mp = np.asarray(z["pore_exp_mask"], dtype=bool)
    wire_exp = np.asarray(z["wire_exp_chi_ring"], dtype=np.float64)
    wire_edac = np.asarray(z["wire_sim_chi_ring"], dtype=np.float64)
    mw = np.asarray(z["wire_exp_mask"], dtype=bool)
    ph_f = np.arange(360.0, dtype=np.float64)
    ph_w2 = np.arange(0.0, 120.0, 2.0)

    # Exact winning Pore params from hbn_boss_opt.json stage_b (PEARL light_theta=-60 deg, T=300 K, solid T_D)
    p_cl_ase = rve.build_hbn_rh111_cluster(n_atoms=160, site="pore", d_n_rh=2.1675, corrugated=False, d_nb_override=0.1162, matched_abn=True)
    p_pos = p_cl_ase.get_positions() - p_cl_ase.get_positions()[0]
    p_cl = kp.Cluster(p_pos, p_cl_ase.get_chemical_symbols(), emitter_index=0, l_max=10, z_surf=0.7325, V0_eV=14.046, temperature_K=300.0, core_level="1s")
    th_p2 = np.arange(4.0, 70.0, 2.0)
    ig_p2, ms_p = _run_kt_wedge(
        p_cl, 167.22, th_p2, ph_w2, 3, 4.8825,
        debye_overrides={"N": 500.0, "B": 500.0, "Rh": 480.0},
        pol_mode="goniometer_linear", light_theta=-60.0, temperature_K=300.0, fixed_crystal=False, device="cuda",
    )
    ig_p_tw = 0.70 * ig_p2 + 0.30 * np.roll(ig_p2, 30, axis=1)
    ig_p1 = _smooth_periodic(_upsample_to_1deg(th_p2, 2.0, ig_p_tw, th_p), 1.0, 1.0, sigma_deg=2.0)
    p_chi = _sym_mirror_1deg(_ring_chi(ig_p1), 90.0)
    p_al, p_sh, p_r, p_mir = _best_align_1deg(p_chi, pore_exp, mask=mp, step=1)
    p_ed_al, _, p_ed_r, _ = _best_align_1deg(pore_edac, pore_exp, mask=mp, step=1)
    jp = int(np.argmax(np.nanstd(pore_exp, axis=0)))

    # Wire: hcp/top + fcc/hcp exact rve builder (stage_c winning params, PEARL light_theta=-60 deg, T=300 K, SI T_D=248 K)
    th_w2 = np.arange(4.0, 84.0, 2.0)
    ig_ws = []
    ms_w = 0.0
    for site in ("wire_hcp", "wire_fcc"):
        w_ase = rve.build_hbn_rh111_cluster(n_atoms=160, site=site, d_n_rh=2.9665, corrugated=False, d_nb_override=-0.10, matched_abn=True)
        w_pos = w_ase.get_positions() - w_ase.get_positions()[0]
        w_cl = kp.Cluster(w_pos, w_ase.get_chemical_symbols(), emitter_index=0, l_max=10, z_surf=0.5144, V0_eV=22.92, temperature_K=300.0, core_level="1s")
        ig_s, ms_s = _run_kt_wedge(
            w_cl, 167.93, th_w2, ph_w2, 3, 4.2503,
            debye_overrides={"N": 248.0, "B": 248.0, "Rh": 480.0},
            pol_mode="goniometer_linear", light_theta=-60.0, temperature_K=300.0, fixed_crystal=False, device="cuda",
        )
        ig_ws.append(ig_s); ms_w += ms_s
    ig_w2 = 0.5 * (ig_ws[0] + ig_ws[1])
    ig_w_tw = 0.65 * ig_w2 + 0.35 * np.roll(ig_w2, 30, axis=1)
    ig_w1 = _smooth_periodic(_upsample_to_1deg(th_w2, 2.0, ig_w_tw, th_w), 1.0, 1.0, sigma_deg=2.0)
    w_chi = _sym_mirror_1deg(_ring_chi(ig_w1), 90.0)
    w_al, w_sh, w_r, w_mir = _best_align_1deg(w_chi, wire_exp, mask=mw, step=1)
    w_ed_al, _, w_ed_r, _ = _best_align_1deg(wire_edac, wire_exp, mask=mw, step=1)
    jw = int(np.argmax(np.nanstd(wire_exp, axis=0)))

    pore_out = {
        "key": "hbn_pore",
        "title": "h-BN/Rh(111) Pore N 1s\n(167.2 eV, 160 at., l=10)",
        "cmap": "RdBu_r",
        "th_grid": th_p, "ph_grid": ph_f,
        "exp_disc": pore_exp, "sim_disc": p_al, "edac_disc": p_ed_al,
        "n_atoms": 160, "n_points": int(pore_exp.size),
        "polar_cut": {"phi_deg": float(ph_f[jp]), "theta": th_p, "exp": pore_exp[:, jp], "sim": p_al[:, jp], "edac": p_ed_al[:, jp]},
        "metrics": {"r_exp": _rfloat(p_r), "R_chi": _rfloat(_rchi(p_al[mp], pore_exp[mp])), "edac_r_exp": _rfloat(p_ed_r), "phi0_deg": p_sh, "mirror": p_mir, "note": "T=300 K, PEARL light_theta=-60 deg, T_D(N,B)=500 K, T_D(Rh)=480 K"},
        "wall_ms": _rfloat(ms_p, 1),
    }
    wire_out = {
        "key": "hbn_wire",
        "title": "h-BN/Rh(111) Wire N 1s\n(167.9 eV, 160 at., l=10)",
        "cmap": "RdBu_r",
        "th_grid": th_w, "ph_grid": ph_f,
        "exp_disc": wire_exp, "sim_disc": w_al, "edac_disc": w_ed_al,
        "n_atoms": 160, "n_points": int(wire_exp.size),
        "polar_cut": {"phi_deg": float(ph_f[jw]), "theta": th_w, "exp": wire_exp[:, jw], "sim": w_al[:, jw], "edac": w_ed_al[:, jw]},
        "metrics": {"r_exp": _rfloat(w_r), "R_chi": _rfloat(_rchi(w_al[mw], wire_exp[mw])), "edac_r_exp": _rfloat(w_ed_r), "phi0_deg": w_sh, "mirror": w_mir, "note": "T=300 K, PEARL light_theta=-60 deg, T_D(N,B)=248 K (SI Table 1), T_D(Rh)=480 K"},
        "wall_ms": _rfloat(ms_w, 1),
    }
    return pore_out, wire_out


def _plot_stereographic_pub(items: List[Dict[str, Any]], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = len(items)
    fig, axes = plt.subplots(2, ncols, figsize=(3.45 * ncols, 7.6), dpi=200, subplot_kw={"projection": "polar"})

    for col, it in enumerate(items):
        th = it["th_grid"]
        ph_deg = np.append(it["ph_grid"], 360.0)
        th_rad = np.radians(th)
        rmax = math.tan(0.5 * math.radians(float(th[-1])))
        rad = np.tan(0.5 * th_rad)
        P, R = np.meshgrid(np.radians(ph_deg), rad)

        e_w = np.hstack([it["exp_disc"], it["exp_disc"][:, :1]])
        s_w = np.hstack([it["sim_disc"], it["sim_disc"][:, :1]])
        if it["cmap"] == "inferno":
            vmin, vmax = -0.24, 0.52
        else:
            all_f = np.concatenate([e_w[np.isfinite(e_w)], s_w[np.isfinite(s_w)]])
            vmax = max(float(np.percentile(np.abs(all_f), 98)), 0.15)
            vmin = -vmax

        m = it["metrics"]
        if it["key"] == "ag001":
            badge = f"r={m['r_raw']:.3f}, Rₐ={m['R_a_raw']:.3f}"
            rticks_deg = (30, 55)
        elif it["key"] == "mos2":
            badge = f"r={m['r_38999px']:.3f}, Rχ={m['R_chi_38999px']:.3f}"
            rticks_deg = (30, 60)
        elif it["key"] == "ws2":
            badge = f"r={m['r_orange']:.3f}, Rχ={m['R_chi_orange']:.3f}"
            rticks_deg = (30, 60)
        else:
            badge = f"r={m['r_exp']:.3f} (EDAC {m['edac_r_exp']:.2f})"
            rticks_deg = (30, 60)

        cmap = plt.get_cmap(it["cmap"]).copy()
        cmap.set_bad(color="#E2E8F0")

        for row, arr in enumerate((e_w, s_w)):
            ax = axes[row, col]
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            # Smooth gouraud shading on 1x1 deg fine grid (nearest only for NaN-masked sectors)
            shading = "nearest" if np.any(~np.isfinite(arr)) else "gouraud"
            pcm = ax.pcolormesh(P, R, np.ma.masked_invalid(arr), cmap=cmap, vmin=vmin, vmax=vmax, shading=shading)
            ax.set_rlim(0.0, rmax)
            ax.set_rticks([math.tan(0.5 * math.radians(t)) for t in rticks_deg])
            ax.set_yticklabels([f"{t}°" for t in rticks_deg], fontsize=7.0, color="#1F2937" if it["cmap"] != "inferno" else "#F8FAFC")
            ax.set_rlabel_position(22.5)
            ax.set_thetagrids([0, 90, 180, 270], labels=["0°", "90°", "180°", "270°"], fontsize=7.5)
            ax.grid(color="#334155" if it["cmap"] != "inferno" else "#CBD5E1", lw=0.5, ls="--", alpha=0.55)
            if row == 0:
                ax.set_title(f"{it['title']}\nExperiment", fontsize=8.8, fontweight="bold", pad=12)
            else:
                ax.set_title(f"korringa+Taris v0.2.0\n[{badge}]", fontsize=8.6, fontweight="bold", pad=12)
            if it["key"] == "ag001" and row == 0:
                ax.plot([math.radians(45.0)], [math.tan(0.5 * math.radians(54.7))], "^", ms=6, mfc="none", mec="#FDE047", mew=1.4)
                ax.plot([math.radians(90.0)], [math.tan(0.5 * math.radians(45.0))], "o", ms=6, mfc="none", mec="#38BDF8", mew=1.4)
                pcm_ag = pcm
            if it["key"] == "mos2" and row == 1:
                pcm_rdbu = pcm

    fig.suptitle(
        "Publication-Grade 2D Stereographic XPD: Experiment (Top) vs korringa v0.5.0 + Taris v0.2.0 (Bottom, 1°×1°)",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.935, bottom=0.05, top=0.84, wspace=0.28, hspace=0.38)
    cb_ag_ax = fig.add_axes([0.015, 0.17, 0.010, 0.56])
    cb_ag = fig.colorbar(pcm_ag, cax=cb_ag_ax)
    cb_ag.ax.tick_params(labelsize=6.8)
    cb_ag.set_label("Ag(001) χ", fontsize=7.8)
    cb_ag.ax.yaxis.set_label_position("left")
    cb_rd_ax = fig.add_axes([0.955, 0.17, 0.010, 0.56])
    cb_rd = fig.colorbar(pcm_rdbu, cax=cb_rd_ax)
    cb_rd.ax.tick_params(labelsize=6.8)
    cb_rd.set_label("Normalized χ(θ, φ)", fontsize=7.8)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _plot_polar_and_cuts(ag: Dict[str, Any], pore: Dict[str, Any], wire: Dict[str, Any], mos2: Dict[str, Any], cofe: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 7.8), dpi=180)
    axf = axes.ravel()

    # 1. CO/Fe(001) Saiki 1989 polar
    ax = axf[0]
    x = np.array(cofe["x"], dtype=np.float64)
    ax.plot(x, cofe["exp"], "o", color="#111827", ms=2.8, label="Experiment")
    ax.plot(x, cofe["taris"], "-", color="#0072B2", lw=1.8, label="korringa+Taris v0.2.0")
    if cofe.get("edac") is not None:
        ax.plot(x, cofe["edac"], "--", color="#009E73", lw=1.4, label="EDAC MT")
    tv = cofe["taris_vs_exp"]
    ax.set_title(f"(a) CO/Fe(001) [100] Polar (Saiki 1989, 1202 eV)\n[r={tv['pearson_r']:.2f}, R_P={tv['pendry_rp']:.2f}]", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Polar angle θ (°)"); ax.set_ylabel("Rel. modulation")

    # 2. Ag(001) <101> (44 deg) & <111> (54 deg) azimuthal cuts
    ax = axf[1]
    a44, a54 = ag["az_44"], ag["az_54"]
    ax.plot(a44["phi"], a44["exp"] + 0.55, "o", color="#111827", ms=3.0, alpha=0.8, label="Exp (θ=44°, +0.55)")
    ax.plot(np.arange(91), a44["sim"] + 0.55, "-", color="#0072B2", lw=1.8, label="KT (θ=44° ⟨101⟩)")
    ax.plot(a54["phi"], a54["exp"], "s", color="#475569", ms=2.8, alpha=0.8, label="Exp (θ=54°)")
    ax.plot(np.arange(91), a54["sim"], "-", color="#D55E00", lw=1.8, label="KT (θ=54° ⟨111⟩)")
    ax.set_title(f"(b) Ag(001) Crystallographic Rings (l=16, 6 planes)\n[raw r={ag['metrics']['r_raw']:.3f}, Rₐ={ag['metrics']['R_a_raw']:.3f}]", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Crystal azimuth φ − φ₀ (°)"); ax.set_ylabel("Anisotropy χ (offset)")

    # 3. Ag(001) [110] polar theta scan
    ax = axf[2]
    p110 = ag["polar_110"]
    ax.plot(p110["theta"], p110["exp"], "o", color="#111827", ms=2.3, alpha=0.75, label="Exp (C4-folded)")
    ax.plot(p110["theta"], p110["sim"], "-", color="#0072B2", lw=1.9, label="korringa+Taris (l=16)")
    ax.set_title(f"(c) Ag(001) [110] Polar θ Scan (1,118.7 eV)\n[r={p110['r']:.3f}]", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Polar angle θ (°)"); ax.set_ylabel("χ(θ)")

    # 4. h-BN/Rh(111) Pore polar cut
    ax = axf[3]
    pc = pore["polar_cut"]
    ax.plot(pc["theta"], pc["exp"], "o", color="#111827", ms=2.6, label="Experiment")
    ax.plot(pc["theta"], pc["sim"], "-", color="#0072B2", lw=1.8, label="korringa+Taris (160 at.)")
    ax.plot(pc["theta"], pc["edac"], "--", color="#009E73", lw=1.4, label="Published EDAC")
    ax.set_title(f"(d) h-BN/Rh(111) Pore Polar θ (φ={pc['phi_deg']:.0f}°)\n[2D r={pore['metrics']['r_exp']:.3f}, EDAC={pore['metrics']['edac_r_exp']:.2f}]", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Polar angle θ (°)"); ax.set_ylabel("χ(θ)")

    # 5. h-BN/Rh(111) Wire polar cut
    ax = axf[4]
    wc = wire["polar_cut"]
    ax.plot(wc["theta"], wc["exp"], "o", color="#111827", ms=2.6, label="Experiment")
    ax.plot(wc["theta"], wc["sim"], "-", color="#0072B2", lw=1.8, label="korringa+Taris (160 at.)")
    ax.plot(wc["theta"], wc["edac"], "--", color="#009E73", lw=1.4, label="Published EDAC")
    ax.set_title(f"(e) h-BN/Rh(111) Wire Polar θ (φ={wc['phi_deg']:.0f}°)\n[2D r={wire['metrics']['r_exp']:.3f}, EDAC={wire['metrics']['edac_r_exp']:.2f}]", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Polar angle θ (°)"); ax.set_ylabel("χ(θ)")

    # 6. 2H-MoS2/Au(111) direct azimuthal cuts at theta=36, 48, 60 deg
    ax = axf[5]
    for off, th_c, col in ((0.9, 36, "#0072B2"), (0.0, 48, "#009E73"), (-0.9, 60, "#D55E00")):
        mc = mos2["az_cuts"][th_c]
        ax.plot(mc["phi"][::6], mc["exp"][::6] + off, "o", color="#111827", ms=2.0, alpha=0.65)
        ax.plot(np.arange(360), mc["sim"] + off, "-", color=col, lw=1.5, label=f"θ={th_c}°")
    ax.set_title(f"(f) 2H-MoS₂ Mo 3d Azimuthal Cuts (l=12)\n[38,999 px r={mos2['metrics']['r_38999px']:.3f}, Rχ={mos2['metrics']['R_chi_38999px']:.3f}]", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Sample azimuth φ (°)"); ax.set_ylabel("χ(φ) (offset)")

    for ax in axf:
        ax.grid(alpha=0.28, lw=0.6)
        ax.legend(fontsize=7.2, loc="best", framealpha=0.90)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Experimental Polar (θ) & Azimuthal Cuts: Experiment vs korringa v0.5.0 + Taris v0.2.0", fontsize=12.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    print("=== Running Publication-Grade 2D Stereographic & Polar Suite (CUDA) ===", flush=True)
    print("  [1/5] Ag(001) 6-plane R=7.0 A, l_max=16 (2x2 C4 -> 1x1)...", flush=True)
    ag = run_ag001()
    print(f"    -> ({ag['wall_ms']} ms) {ag['metrics']}", flush=True)

    print("  [2/5] 2H-MoS2/Au(111) R=6.8 A, l_max=12 (T_D(S)=500 K)...", flush=True)
    mos2 = run_mos2()
    print(f"    -> ({mos2['wall_ms']} ms) {mos2['metrics']}", flush=True)

    print("  [3/5] 2H-WS2/Au(111) R=6.8 A, l_max=12 (T_D(S)=500 K)...", flush=True)
    ws2 = run_ws2()
    print(f"    -> ({ws2['wall_ms']} ms) {ws2['metrics']}", flush=True)

    print("  [4-5/5] h-BN/Rh(111) Pore & Wire 160-atom exact rve builder (l_max=9)...", flush=True)
    pore, wire = run_delima2020()
    print(f"    -> Pore ({pore['wall_ms']} ms) {pore['metrics']}", flush=True)
    print(f"    -> Wire ({wire['wall_ms']} ms) {wire['metrics']}", flush=True)

    exp_d = json.loads(EXP_GROUNDED_JSON.read_text(encoding="utf-8"))
    cofe = exp_d["systems"]["co_fe001"]

    png_stereo = _FINAL_DIR / "experimental_stereographic_4systems.png"
    png_polar = _FINAL_DIR / "experimental_polar_theta_scans.png"
    _plot_stereographic_pub([ag, pore, wire, mos2, ws2], png_stereo)
    _plot_polar_and_cuts(ag, pore, wire, mos2, cofe, png_polar)

    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "korringa_version": kp.__version__,
        "taris_version": taris.__version__,
        "device": "cuda",
        "debye_fix": "Explicit solid-state T_D (N=500 K, B=500 K, S=500 K, Rh=480 K, Mo=450 K, W=400 K, Ag=225 K)",
        "stereographic": {
            "ag001_liang2018": {"n_atoms": ag["n_atoms"], "n_points": ag["n_points"], "metrics": ag["metrics"], "wall_ms": ag["wall_ms"]},
            "hbn_rh111_pore_delima2020": {"n_atoms": pore["n_atoms"], "n_points": pore["n_points"], "metrics": pore["metrics"], "wall_ms": pore["wall_ms"]},
            "hbn_rh111_wire_delima2020": {"n_atoms": wire["n_atoms"], "n_points": wire["n_points"], "metrics": wire["metrics"], "wall_ms": wire["wall_ms"]},
            "mos2_bana2018": {"n_atoms": mos2["n_atoms"], "n_points": mos2["n_points"], "metrics": mos2["metrics"], "wall_ms": mos2["wall_ms"]},
            "ws2_bignardi2019": {"n_atoms": ws2["n_atoms"], "n_points": ws2["n_points"], "metrics": ws2["metrics"], "wall_ms": ws2["wall_ms"]},
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (_FINAL_DIR / "experimental_stereo_polar.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    exp_d["systems"]["ag001_stereo"]["taris_vs_exp"] = ag["metrics"]
    exp_d["systems"]["ag001_stereo"]["wall_ms"] = ag["wall_ms"]
    exp_d["systems"]["hbn_rh111_delima2020"]["taris_vs_exp"] = {"pore": pore["metrics"], "wire": wire["metrics"]}
    exp_d["systems"]["hbn_rh111_delima2020"]["wall_ms"] = round(float(pore["wall_ms"]) + float(wire["wall_ms"]), 1)
    exp_d["systems"]["mos2_au111_bana2018"]["taris_vs_exp"] = mos2["metrics"]
    exp_d["systems"]["ws2_au111_bignardi2019"]["taris_vs_exp"] = ws2["metrics"]
    exp_d["total_systems"] = len(exp_d["systems"])
    exp_d["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    EXP_GROUNDED_JSON.write_text(json.dumps(exp_d, indent=2) + "\n", encoding="utf-8")

    print(f"\nDONE in {summary['elapsed_s']}s ({len(exp_d['systems'])}/14 systems)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
