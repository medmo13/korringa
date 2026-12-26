#!/usr/bin/env python3
"""Complete 8-System Real-Experiment BOSS + MACE-MP-0+D3 Optimization Suite.

Runs the 5 remaining scan modalities (all 4 regimes: Init, MACE-Only, Exp-Only BOSS,
Joint BOSS + MACE-MP-0+D3), reusing the exact verified loaders/evaluators from the
existing plain-BOSS benchmark scripts (zero copy-paste drift):
  1. ``ws2``   — 2H-WS2/Au(111) W 4f (Bignardi 2019, 137 eV, 2D Stereo)
  2. ``mos2``  — 2H-MoS2/Au(111) Mo 3d (Bana 2018, 130 eV, 2D Stereo)
  3. ``coni``  — c(2x2)-CO/Ni(100) C 1s (Hoeft 2003, 1D Energy PhD)
  4. ``cofe``  — CO/Fe(001) C 1s / O 1s (Saiki 1989, 1202 eV, 1D Polar theta)
  5. ``sbag``  — Sb/Ag(111) Sb 4d (Cruguel 1997, 45 eV, 1D Azimuthal phi)

Then combines them with the 3 already-verified BOSS + MACE-MP-0+D3 systems:
  6. ``hbn_moire`` — Corrugated 3.2 nm h-BN/Rh(111) (de Lima 2020, 1,000 at.)
  7. ``taskin``    — Ni_x Fe_{3-x} O_4 / Fe_3 O_4(001) (Taskin 2023, 56-at. Fd-3m)
  8. ``frezza``    — 2D beta-SnSe / Au(111) (Frezza 2023, 50/50 0+60 twin)

Outputs (in ``final_v050/`` + mirrored PNGs to ART_DIR):
  - ``boss_mlip_5modalities.json`` + ``fig_boss_mlip_5modalities.png``
  - ``boss_mlip_8systems_master.json`` + ``fig_boss_mlip_8systems_master.png``

Usage:
  python3 benchmarks/grounded/run_boss_mlip_all_modalities.py
  python3 benchmarks/grounded/run_boss_mlip_all_modalities.py --replot
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import argparse
import csv
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kg
from korringa import metrics as kp_metrics, viz_studio as kvs
from korringa.fit import FitConfig, FitParameter, FitParameterTree, run_boss_fit
from korringa.mlip import pareto_frontier
from korringa.slab import tpp2m_imfp_A

import run_boss_structure_fit as b_phd
import run_boss_polar_and_stereo as b_ps
import run_boss_extended_suite as b_ext
import run_boss_mlip_modern_3papers as m3p

OUT_DIR = _SCRIPT_DIR / "final_v050"
ART_DIR = Path(_ART)
MAPS_CACHE = OUT_DIR / "boss_mlip_5modalities_maps.npz"


def _clear_cuda() -> None:
    m3p._clear_cuda()
    gc.collect()


def _tmdc_periodic_energy(metal: str, a_A: float, z_s: float) -> float:
    """Periodic 2x2 hexagonal 2H-MS2 monolayer energy per formula unit (MACE-MP-0+D3)."""
    a = float(a_A)
    zs = float(z_s)
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    bs = (a1 + a2) / 3.0
    cell = np.vstack([2.0 * a1, 2.0 * a2, np.array([0.0, 0.0, 20.0])])
    pos, syms = [], []
    for i in range(2):
        for j in range(2):
            base = i * a1 + j * a2
            pos.append(base); syms.append(metal)
            pos.append(base + bs + np.array([0.0, 0.0, zs])); syms.append("S")
            pos.append(base + bs + np.array([0.0, 0.0, -zs])); syms.append("S")
    _, e_per_fu = m3p._mace_energy(
        np.asarray(pos, dtype=np.float64), syms,
        norm_count=4, cell=cell, pbc=(True, True, False),
    )
    return float(e_per_fu)


def _coni_periodic_slab_energy(d_c_ni: float, d_c_o: float) -> float:
    """Exact c(2x2) fcc Ni(100) 4-layer periodic slab + atop CO (constant 10 atoms)."""
    a = 3.524
    cell = np.array([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, 22.0]], dtype=np.float64)
    pos = [
        [0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.0],
        [0.5 * a, 0.0, -0.5 * a], [0.0, 0.5 * a, -0.5 * a],
        [0.0, 0.0, -a], [0.5 * a, 0.5 * a, -a],
        [0.5 * a, 0.0, -1.5 * a], [0.0, 0.5 * a, -1.5 * a],
        [0.0, 0.0, float(d_c_ni)],
        [0.0, 0.0, float(d_c_ni) + float(d_c_o)],
    ]
    syms = ["Ni"] * 8 + ["C", "O"]
    assert len(syms) == 10
    e_tot, _ = m3p._mace_energy(
        np.asarray(pos, dtype=np.float64), syms,
        norm_count=1, cell=cell, pbc=(True, True, False),
    )
    return float(e_tot)


def _cofe_periodic_slab_energy(tau_deg: float, z_c: float, d_co: float = 1.15) -> float:
    """Exact 2x2 bcc Fe(001) 4-layer periodic slab + hollow-site tilted CO (constant 18 atoms)."""
    a = 2.866
    cell = np.array([[2.0 * a, 0.0, 0.0], [0.0, 2.0 * a, 0.0], [0.0, 0.0, 22.0]], dtype=np.float64)
    pos: list[list[float]] = []
    for lyr in range(4):
        z = -0.5 * a * lyr
        sh = 0.0 if (lyr % 2 == 0) else 0.5 * a
        for i in range(2):
            for j in range(2):
                pos.append([i * a + sh, j * a + sh, z])
    tr = math.radians(float(tau_deg))
    cx, cy, cz = 0.5 * a, 0.5 * a, float(z_c)
    pos.append([cx, cy, cz])
    pos.append([cx + d_co * math.sin(tr), cy, cz + d_co * math.cos(tr)])
    syms = ["Fe"] * 16 + ["C", "O"]
    assert len(syms) == 18
    e_tot, _ = m3p._mace_energy(
        np.asarray(pos, dtype=np.float64), syms,
        norm_count=1, cell=cell, pbc=(True, True, False),
    )
    return float(e_tot)


def _sbag_periodic_slab_energy(dz_sb: float) -> float:
    """Periodic 3x3x4 Ag(111) slab with 1 substitutional surface Sb atom (constant 36 atoms)."""
    a_A = 4.0853
    d_nn = a_A / math.sqrt(2.0)
    d_z = a_A / math.sqrt(3.0)
    a1 = np.array([d_nn, 0.0, 0.0])
    a2 = np.array([0.5 * d_nn, 0.5 * math.sqrt(3.0) * d_nn, 0.0])
    b_sh = (a1 + a2) / 3.0
    c_sh = 2.0 * (a1 + a2) / 3.0
    cell = np.vstack([3.0 * a1, 3.0 * a2, np.array([0.0, 0.0, 24.0])])
    pos: list[np.ndarray] = []
    syms: list[str] = []
    shifts = (np.zeros(3), b_sh, c_sh, np.zeros(3))
    for lyr, sh in enumerate(shifts):
        z = -lyr * d_z
        for i in range(3):
            for j in range(3):
                is_sb = (lyr == 0 and i == 1 and j == 1)
                p = i * a1 + j * a2 + sh + np.array([0.0, 0.0, z + (float(dz_sb) if is_sb else 0.0)])
                pos.append(p)
                syms.append("Sb" if is_sb else "Ag")
    assert len(syms) == 36
    e_tot, _ = m3p._mace_energy(
        np.asarray(pos, dtype=np.float64), syms,
        norm_count=1, cell=cell, pbc=(True, True, False),
    )
    return float(e_tot)


def _cluster_energy_eV(cl: kg.Cluster) -> float:
    """Total MACE-MP-0+D3 cluster energy in eV (for ΔE per adsorbate with fixed substrate)."""
    e_tot, _ = m3p._mace_energy(
        np.asarray(cl.positions, dtype=np.float64), list(cl.symbols), norm_count=1,
    )
    return float(e_tot)


def _load_plain_boss_refs() -> dict[str, Any]:
    s1 = json.loads((OUT_DIR / "boss_structure_determination.json").read_text(encoding="utf-8"))
    s2 = json.loads((OUT_DIR / "boss_polar_and_stereo.json").read_text(encoding="utf-8"))
    s3 = json.loads((OUT_DIR / "boss_extended_suite.json").read_text(encoding="utf-8"))
    return {
        "coni": s1["demo1_co_ni100"],
        "cofe": s2["demo_a_polar_cofe001"],
        "mos2": s2["demo_b_stereo_mos2"],
        "ws2": s3["suite_c_ws2"],
        "sbag": s3["suite_e_sbag111"],
    }


def _run_tmdc(kind: str, ref: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from scipy.optimize import minimize
    is_ws2 = kind == "ws2"
    metal = "W" if is_ws2 else "Mo"
    a_lit, zs_lit = (3.170, 1.585)  # Bignardi 2019 (WS2) & Bana 2018 (MoS2) XPD monolayer values
    a_init, zs_init = 2.95, 1.35
    e_scale, lam = 0.15, 0.25
    print(f"\n=== [{kind.upper()}] 1H-{metal}S2 (2D Stereo, continuous periodic 2x2 MACE-MP-0+D3) ===", flush=True)

    # 1. Build 7x7 MACE-MP-0+D3 periodic energy surface for contour display + continuous optimization for true e_min
    a_grid = np.linspace(2.85, 3.45, 7)
    z_grid = np.linspace(1.25, 1.90, 7)
    e_mat = np.zeros((a_grid.size, z_grid.size), dtype=np.float64)
    for i, aa in enumerate(a_grid):
        for j, zz in enumerate(z_grid):
            e_mat[i, j] = _tmdc_periodic_energy(metal, float(aa), float(zz))
    im, jm = np.unravel_index(int(np.argmin(e_mat)), e_mat.shape)
    opt_m = minimize(
        lambda x: _tmdc_periodic_energy(metal, float(x[0]), float(x[1])),
        x0=np.array([float(a_grid[im]), float(z_grid[jm])]),
        method="Powell", bounds=[(2.85, 3.45), (1.25, 1.90)],
        options={"xtol": 2e-3, "ftol": 1e-4, "maxiter": 30},
    )
    a_mlip, zs_mlip = float(opt_m.x[0]), float(opt_m.x[1])
    e_min = float(min(np.min(e_mat), float(opt_m.fun)))
    print(f"  MACE continuous min: a={a_mlip:.3f} A (lit {a_lit:.3f}), z_S={zs_mlip:.3f} A (lit {zs_lit:.3f})", flush=True)

    # 2. Setup exact experimental data & azimuthal alignment matching plain-BOSS script
    if is_ws2:
        th_f = np.arange(1.0, 72.0, 1.0)
        ph_f = np.arange(0.0, 360.0, 1.0)
        th_src = np.arange(1.0, 74.0, 4.0)
        ph_w = np.arange(0.0, 120.0, 4.0)
        imfp_m = float(tpp2m_imfp_A(137.0, material="W"))
        exp_map = b_ext._load_ws2_exp(th_f, ph_f)
        mask = np.isfinite(exp_map)
        chi_lit, _ = b_ext._sim_ws2_chi(a_lit, zs_lit, th_src, ph_w, th_f, imfp_m)
        best_al = (-2.0, 0, False)
        for mir in (False, True):
            cu = chi_lit[:, ::-1] if mir else chi_lit
            for sh in range(0, 120, 2):
                rp = b_ext._pearson(np.roll(cu, sh, axis=1)[mask], exp_map[mask])
                if rp > best_al[0]:
                    best_al = (rp, sh, mir)
        _, sh_opt, mir_opt = best_al

        def _eval_sim(aa: float, zz: float) -> tuple[float, float, np.ndarray, bool]:
            cm, ok = b_ext._sim_ws2_chi(aa, zz, th_src, ph_w, th_f, imfp_m)
            if not ok:
                return 1.5, -1.0, np.zeros_like(exp_map), False
            cu = cm[:, ::-1] if mir_opt else cm
            ma = np.roll(cu, sh_opt, axis=1)
            rc = b_ext._rchi(ma[mask], exp_map[mask])
            rp = b_ext._pearson(ma[mask], exp_map[mask])
            return float(rc), float(rp), ma, True

        def _loss_from(rc: float, rp: float) -> float:
            return 0.5 * rc + 0.5 * (1.0 - rp)
    else:
        z = np.load(b_ps.DATA_MOS2_NPZ)
        r_d = np.asarray(z["r_disc"], dtype=np.float64)
        az_d = np.asarray(z["azimuth_deg"], dtype=np.float64) % 360.0
        chi_r = np.asarray(z["chi"], dtype=np.float64)
        th_d = np.degrees(2.0 * np.arctan(r_d * math.tan(0.5 * math.radians(79.3))))
        th_f = np.arange(0.0, 71.0, 1.0)
        ph_f = np.arange(0.0, 360.0, 1.0)
        th_src = np.arange(0.0, 72.0, 4.0)
        ph_w = np.arange(0.0, 120.0, 4.0)
        imfp_m = float(tpp2m_imfp_A(130.0, material="Mo"))
        th_b = np.arange(0.0, 72.0, 2.0)
        ph_b = np.arange(0.0, 362.0, 2.0)
        acc = np.zeros((th_b.size - 1, ph_b.size - 1))
        cnt = np.zeros((th_b.size - 1, ph_b.size - 1), dtype=np.int64)
        it = np.clip(np.searchsorted(th_b, th_d) - 1, 0, acc.shape[0] - 1)
        ip = np.clip(np.searchsorted(ph_b, az_d) - 1, 0, acc.shape[1] - 1)
        np.add.at(acc, (it, ip), chi_r); np.add.at(cnt, (it, ip), 1)
        exp_2 = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
        th_2c, ph_2c = 0.5 * (th_b[:-1] + th_b[1:]), 0.5 * (ph_b[:-1] + ph_b[1:])
        rgi_e = RegularGridInterpolator(
            (th_2c, np.concatenate([[ph_2c[-1] - 360.0], ph_2c, [ph_2c[0] + 360.0]])),
            np.hstack([exp_2[:, -1:], exp_2, exp_2[:, :1]]),
            method="nearest", bounds_error=False, fill_value=np.nan,
        )
        TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
        exp_map = rgi_e(np.stack([TG, PG], axis=-1))
        chi_lit, _ = b_ps._sim_mos2_chi(a_lit, zs_lit, th_src, ph_w, th_f, imfp_m)
        rgi_l = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([chi_lit, chi_lit[:, :1]]), bounds_error=False, fill_value=None)
        best_al = (-2.0, 0, False)
        for mir in (False, True):
            az_u = (-az_d) % 360.0 if mir else az_d
            for sh in range(0, 120, 2):
                ys = rgi_l(np.column_stack([th_d, (az_u - sh) % 360.0]))
                rp = b_ps._pearson(ys, chi_r)
                if rp > best_al[0]:
                    best_al = (rp, sh, mir)
        _, sh_opt, mir_opt = best_al
        az_eval = ((-az_d if mir_opt else az_d) - sh_opt) % 360.0
        ph_eval = ((-ph_f if mir_opt else ph_f) - sh_opt) % 360.0

        def _eval_sim(aa: float, zz: float) -> tuple[float, float, np.ndarray, bool]:
            cm, ok = b_ps._sim_mos2_chi(aa, zz, th_src, ph_w, th_f, imfp_m)
            if not ok:
                return 1.5, -1.0, np.zeros_like(exp_map), False
            rgi_s = RegularGridInterpolator((th_f, np.arange(361.0)), np.hstack([cm, cm[:, :1]]), bounds_error=False, fill_value=None)
            ys = rgi_s(np.column_stack([th_d, az_eval]))
            rc = b_ps._rchi(ys, chi_r)
            rp = b_ps._pearson(ys, chi_r)
            ma = rgi_s(np.stack(np.meshgrid(th_f, ph_eval, indexing="ij"), axis=-1))
            return float(rc), float(rp), ma, True

        def _loss_from(rc: float, rp: float) -> float:
            return float(rc)

    # 3. Evaluate Init, MACE-Only, Exp-Only ref
    rc_i, rp_i, map_i, _ = _eval_sim(a_init, zs_init)
    rc_m, rp_m, _, _ = _eval_sim(a_mlip, zs_mlip)
    a_exp, zs_exp = float(ref["a_opt"]), float(ref["zs_opt"])
    e_exp = _tmdc_periodic_energy(metal, a_exp, zs_exp)
    rc_e, rp_e = float(ref["rchi_opt"]), float(ref["r_opt"])

    # 4. Joint BOSS + MACE-MP-0+D3
    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        aa, zz = float(x[0]), float(x[1])
        t0 = time.perf_counter()
        ep = _tmdc_periodic_energy(metal, aa, zz)
        de = max(0.0, ep - e_min)
        pen = lam * de / e_scale
        rc, rp, _, ok = _eval_sim(aa, zz)
        dt = time.perf_counter() - t0
        if not ok:
            return 2.0
        r_exp = _loss_from(rc, rp)
        j = r_exp + pen
        trace.append({
            "a": round(aa, 4), "z_s": round(zz, 4),
            "r_exp": round(rc, 4), "r": round(rp, 4),
            "e_val": round(ep, 6), "delta_e": round(de, 6), "pen": round(pen, 4), "j": round(j, 4),
        })
        print(f"  eval {len(trace):2d}: a={aa:.3f} z_S={zz:.3f} -> R_chi={rc:.3f} r={rp:+.3f} dE={de*1000:+.1f}meV pen={pen:.3f} J={j:.3f} ({dt:.2f}s)", flush=True)
        return j

    tree = FitParameterTree([
        FitParameter("a_A", value=a_init, bounds=(2.85, 3.45), is_spatial=True),
        FitParameter("z_S_A", value=zs_init, bounds=(1.25, 1.90), is_spatial=True),
    ])
    cfg = FitConfig(loss_mode="r_chi", use_boss=True, use_lbfgs=True, lbfgs_max_iters=6, boss_initpts=6, boss_iterpts=12, boss_yrange=(0.0, 1.8), enforce_wavelength_step_cap=False, seed=42)
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t0
    a_opt, zs_opt = float(res.best_params["a_A"]), float(res.best_params["z_S_A"])
    rc_o, rp_o, map_o, _ = _eval_sim(a_opt, zs_opt)
    e_opt = _tmdc_periodic_energy(metal, a_opt, zs_opt)
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_val")
    surr_xt = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_t = int(len(surr_xt)) if len(surr_xt) > 0 else min(len(trace), 18)
    _clear_cuda()
    print(f"  [VER] Joint: a={a_opt:.3f} (exp {a_exp:.3f}, mace {a_mlip:.3f}, lit {a_lit:.3f}) | z_S={zs_opt:.3f} (exp {zs_exp:.3f}, mace {zs_mlip:.3f}, lit {zs_lit:.3f}) | R_chi {rc_i:.3f}->{rc_o:.3f}, r {rp_i:+.3f}->{rp_o:+.3f}", flush=True)

    return {
        "system": f"1H-{metal}S2 (2D Stereo)",
        "modality": "2D Stereo",
        "params": ["a_A", "z_S_A"],
        "units": ["Å", "Å"],
        "lit": [a_lit, zs_lit],
        "init": [a_init, zs_init],
        "mace_only": [round(a_mlip, 4), round(zs_mlip, 4)],
        "exp_only": [round(a_exp, 4), round(zs_exp, 4)],
        "joint": [round(a_opt, 4), round(zs_opt, 4)],
        "exp_only_de": round(max(0.0, e_exp - e_min), 6),
        "joint_de": round(max(0.0, e_opt - e_min), 6),
        "scores": {
            "init": {"r_loss": round(rc_i, 4), "r_corr": round(rp_i, 4)},
            "mace_only": {"r_loss": round(rc_m, 4), "r_corr": round(rp_m, 4)},
            "exp_only": {"r_loss": round(rc_e, 4), "r_corr": round(rp_e, 4)},
            "joint": {"r_loss": round(rc_o, 4), "r_corr": round(rp_o, 4)},
        },
        "loss_name": "R_chi",
        "energy_unit": "eV/f.u.",
        "energy_scale_eV": e_scale,
        "lambda_e": lam,
        "mlip_grid": {"x": a_grid.tolist(), "y": z_grid.tolist(), "de": np.maximum(0.0, e_mat - e_min).tolist()},
        "boss_wall_s": round(wall_s, 1),
        "n_evals": n_boss_t,
        "n_total_evals": len(trace),
        "pareto_indices": pf_idx,
        "trace": trace,
        "boss_surrogate": res.boss_surrogate,
    }, {
        f"{kind}_th": th_f, f"{kind}_ph": ph_f,
        f"{kind}_exp": exp_map, f"{kind}_init": map_i, f"{kind}_opt": map_o,
    }


def _run_coni(ref: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    print("\n=== [CONI] c(2x2)-CO/Ni(100) C 1s PhD (Hoeft 2003, 1D Energy PhD) ===", flush=True)
    d1_lit, d2_lit = 1.73, 1.13
    d1_init, d2_init = 1.80, 1.18
    e_scale, lam = 0.50, 0.25

    rows = [r for r in csv.reader(ln for ln in open(b_phd.DATA_CONI_CSV, "r", encoding="utf-8") if not ln.startswith("#"))]
    arr = np.array(rows[1:], dtype=np.float64)
    e_sim = np.arange(72.0, 305.0, 8.0)
    chi_exp = np.interp(e_sim, arr[:, 0], arr[:, 1])
    imfp_co = np.asarray([float(tpp2m_imfp_A(float(e), material="Ni")) for e in e_sim], dtype=np.float64)

    # 1. 7x7 MACE-MP-0+D3 periodic c(2x2) Ni(100) slab energy surface + continuous optimization
    from scipy.optimize import minimize
    g1 = np.linspace(1.55, 2.00, 7)
    g2 = np.linspace(1.00, 1.32, 7)
    e_mat = np.zeros((g1.size, g2.size), dtype=np.float64)
    for i, d1 in enumerate(g1):
        for j, d2 in enumerate(g2):
            e_mat[i, j] = _coni_periodic_slab_energy(float(d1), float(d2))
    im, jm = np.unravel_index(int(np.argmin(e_mat)), e_mat.shape)
    opt_mc = minimize(
        lambda x: _coni_periodic_slab_energy(float(x[0]), float(x[1])),
        x0=np.array([float(g1[im]), float(g2[jm])]),
        method="Powell", bounds=[(1.55, 2.00), (1.00, 1.32)],
        options={"xtol": 2e-3, "ftol": 1e-4, "maxiter": 30},
    )
    d1_mlip, d2_mlip = float(opt_mc.x[0]), float(opt_mc.x[1])
    e_min = float(min(np.min(e_mat), float(opt_mc.fun)))
    print(f"  MACE continuous slab min: d_CNi={d1_mlip:.3f} A (lit {d1_lit:.2f}), d_CO={d2_mlip:.3f} A (lit {d2_lit:.2f}), span={float(np.max(e_mat)-e_min):.2f} eV", flush=True)

    def _eval(d1: float, d2: float) -> tuple[float, float, np.ndarray, bool]:
        _, _, _, chi, ok = b_phd._eval_coni_phd(d1, d2, e_sim, imfp_co)
        if not ok:
            return 2.0, -1.0, np.zeros_like(e_sim), False
        _, rp, r_p, chi_sh = b_phd._best_dv0_rp_and_r(e_sim, chi, chi_exp, vi=4.0)
        return float(rp), float(r_p), chi_sh, True

    rp_i, r_i, chi_i, _ = _eval(d1_init, d2_init)
    rp_m, r_m, chi_m, _ = _eval(d1_mlip, d2_mlip)
    d1_exp, d2_exp = float(ref["d_C_Ni_opt"]), float(ref["d_C_O_opt"])
    e_exp = _coni_periodic_slab_energy(d1_exp, d2_exp)
    rp_e, r_e, chi_e, _ = _eval(d1_exp, d2_exp)

    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        d1, d2 = float(x[0]), float(x[1])
        t0 = time.perf_counter()
        ep = _coni_periodic_slab_energy(d1, d2)
        de = max(0.0, ep - e_min)
        pen = lam * de / e_scale
        rp, r_p, _, ok = _eval(d1, d2)
        dt = time.perf_counter() - t0
        if not ok:
            return 2.5
        j = rp + pen
        trace.append({
            "d_C_Ni": round(d1, 4), "d_C_O": round(d2, 4),
            "r_exp": round(rp, 4), "r": round(r_p, 4),
            "e_val": round(ep, 6), "delta_e": round(de, 6), "pen": round(pen, 4), "j": round(j, 4),
        })
        print(f"  eval {len(trace):2d}: d_CNi={d1:.3f} d_CO={d2:.3f} -> R_P={rp:.3f} r={r_p:+.3f} dE={de:+.3f}eV pen={pen:.3f} J={j:.3f} ({dt:.2f}s)", flush=True)
        return j

    tree = FitParameterTree([
        FitParameter("d_C_Ni", value=d1_init, bounds=(1.55, 2.00), is_spatial=True),
        FitParameter("d_C_O", value=d2_init, bounds=(1.00, 1.32), is_spatial=True),
    ])
    cfg = FitConfig(loss_mode="pendry_rp", use_boss=True, use_lbfgs=True, lbfgs_max_iters=6, boss_initpts=6, boss_iterpts=12, boss_yrange=(0.0, 2.2), enforce_wavelength_step_cap=False, seed=42)
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t0
    d1_opt, d2_opt = float(res.best_params["d_C_Ni"]), float(res.best_params["d_C_O"])
    rp_o, r_o, chi_o, _ = _eval(d1_opt, d2_opt)
    e_opt = _coni_periodic_slab_energy(d1_opt, d2_opt)
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_val")
    surr_xco = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_co = int(len(surr_xco)) if len(surr_xco) > 0 else min(len(trace), 18)
    _clear_cuda()
    print(f"  [VER] Joint: d_CNi={d1_opt:.3f} (exp {d1_exp:.3f}, mace {d1_mlip:.3f}, lit {d1_lit:.2f}) | d_CO={d2_opt:.3f} (exp {d2_exp:.3f}, mace {d2_mlip:.3f}, lit {d2_lit:.2f}) | R_P {rp_i:.3f}->{rp_o:.3f}", flush=True)

    return {
        "system": "c(2×2)-CO/Ni(100) (1D PhD)",
        "modality": "1D PhD",
        "params": ["d_C_Ni", "d_C_O"],
        "units": ["Å", "Å"],
        "lit": [d1_lit, d2_lit],
        "init": [d1_init, d2_init],
        "mace_only": [round(d1_mlip, 4), round(d2_mlip, 4)],
        "exp_only": [round(d1_exp, 4), round(d2_exp, 4)],
        "joint": [round(d1_opt, 4), round(d2_opt, 4)],
        "exp_only_de": round(max(0.0, e_exp - e_min), 6),
        "joint_de": round(max(0.0, e_opt - e_min), 6),
        "scores": {
            "init": {"r_loss": round(rp_i, 4), "r_corr": round(r_i, 4)},
            "mace_only": {"r_loss": round(rp_m, 4), "r_corr": round(r_m, 4)},
            "exp_only": {"r_loss": round(rp_e, 4), "r_corr": round(r_e, 4)},
            "joint": {"r_loss": round(rp_o, 4), "r_corr": round(r_o, 4)},
        },
        "loss_name": "R_P",
        "energy_unit": "eV/CO",
        "energy_scale_eV": e_scale,
        "lambda_e": lam,
        "mlip_grid": {"x": g1.tolist(), "y": g2.tolist(), "de": np.maximum(0.0, e_mat - e_min).tolist()},
        "boss_wall_s": round(wall_s, 1),
        "n_evals": n_boss_co,
        "n_total_evals": len(trace),
        "pareto_indices": pf_idx,
        "trace": trace,
        "boss_surrogate": res.boss_surrogate,
    }, {
        "coni_x": e_sim, "coni_exp": chi_exp, "coni_init": chi_i, "coni_exp_opt": chi_e, "coni_opt": chi_o,
    }


def _run_cofe(ref: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from scipy.optimize import minimize
    print("\n=== [COFE] CO/Fe(001) C 1s / O 1s Polar XPD (Saiki 1989, 1202 eV, converged N>=150, l_max=16) ===", flush=True)
    tau_lit, zc_lit = 55.0, 0.22
    tau_init, zc_init = 10.0, 0.50
    e_scale, lam = 1.00, 0.05

    if not b_ps.DATA_COFE_TXT.exists():
        eg = json.loads((OUT_DIR / "experimental_grounded.json").read_text(encoding="utf-8"))
        th_fe = np.asarray(eg["systems"]["co_fe001"]["x"], dtype=np.float64)
        y_fe = np.asarray(eg["systems"]["co_fe001"]["exp"], dtype=np.float64) + 1.0
    else:
        raw_fe = np.loadtxt(b_ps.DATA_COFE_TXT)
        mp = raw_fe[:, 0] >= 0.0
        th_fe = raw_fe[mp, 0][::2]
        y_fe = raw_fe[mp, 1][::2]
    imfp_fe = float(tpp2m_imfp_A(1202.0, material="Fe"))

    # 1. 7x7 MACE-MP-0+D3 periodic 2x2 Fe(001) slab energy surface + continuous optimization
    g_tau = np.linspace(0.0, 75.0, 7)
    g_zc = np.linspace(0.05, 0.70, 7)
    e_mat = np.zeros((g_tau.size, g_zc.size), dtype=np.float64)
    for i, td in enumerate(g_tau):
        for j, zc in enumerate(g_zc):
            e_mat[i, j] = _cofe_periodic_slab_energy(float(td), float(zc))
    im, jm = np.unravel_index(int(np.argmin(e_mat)), e_mat.shape)
    opt_mf = minimize(
        lambda x: _cofe_periodic_slab_energy(float(x[0]), float(x[1])),
        x0=np.array([float(g_tau[im]), float(g_zc[jm])]),
        method="Powell", bounds=[(0.0, 75.0), (0.05, 0.70)],
        options={"xtol": 1e-2, "ftol": 1e-4, "maxiter": 30},
    )
    tau_mlip, zc_mlip = float(opt_mf.x[0]), float(opt_mf.x[1])
    e_min = float(min(np.min(e_mat), float(opt_mf.fun)))
    print(f"  MACE continuous slab min (non-magnetic failure mode): tau={tau_mlip:.1f} deg (lit {tau_lit:.1f}), z_C={zc_mlip:.3f} A (lit {zc_lit:.2f}), span={float(np.max(e_mat)-e_min):.2f} eV", flush=True)

    def _eval(td: float, zc: float) -> tuple[float, float, np.ndarray, bool]:
        ratio, ok = b_ps._eval_cofe_polar(td, zc, th_fe, imfp_fe)
        if not ok:
            return 2.0, -1.0, np.zeros_like(th_fe), False
        rp = float(kp_metrics.pendry_rp(th_fe, ratio, y_fe, vi=10.0, axis="angle"))
        rr = float(b_ps._pearson(b_ps._norm_chi(ratio), b_ps._norm_chi(y_fe)))
        return rp, rr, b_ps._norm_chi(ratio), True

    rp_i, r_i, chi_i, _ = _eval(tau_init, zc_init)
    rp_m, r_m, chi_m, _ = _eval(tau_mlip, zc_mlip)
    tau_exp, zc_exp = float(ref["tau_opt"]), float(ref["zc_opt"])
    e_exp = _cofe_periodic_slab_energy(tau_exp, zc_exp)
    rp_e, r_e, chi_e, _ = _eval(tau_exp, zc_exp)

    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        td, zc = float(x[0]), float(x[1])
        t0 = time.perf_counter()
        ep = _cofe_periodic_slab_energy(td, zc)
        de = max(0.0, ep - e_min)
        pen = lam * de / e_scale
        rp, rr, _, ok = _eval(td, zc)
        dt = time.perf_counter() - t0
        if not ok:
            return 2.5
        j = rp + pen
        trace.append({
            "tau_deg": round(td, 3), "z_c_A": round(zc, 4),
            "r_exp": round(rp, 4), "r": round(rr, 4),
            "e_val": round(ep, 6), "delta_e": round(de, 6), "pen": round(pen, 4), "j": round(j, 4),
        })
        print(f"  eval {len(trace):2d}: tau={td:5.1f} z_C={zc:.3f} -> R_P={rp:.3f} r={rr:+.3f} dE={de:+.3f}eV pen={pen:.3f} J={j:.3f} ({dt:.2f}s)", flush=True)
        return j

    tree = FitParameterTree([
        FitParameter("tau_deg", value=tau_init, bounds=(0.0, 75.0)),
        FitParameter("z_c_A", value=zc_init, bounds=(0.05, 0.70), is_spatial=True),
    ])
    cfg = FitConfig(loss_mode="pendry_rp", use_boss=True, use_lbfgs=True, lbfgs_max_iters=6, boss_initpts=6, boss_iterpts=12, boss_yrange=(0.0, 2.5), enforce_wavelength_step_cap=False, seed=42)
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t0
    tau_opt, zc_opt = float(res.best_params["tau_deg"]), float(res.best_params["z_c_A"])
    rp_o, r_o, chi_o, _ = _eval(tau_opt, zc_opt)
    e_opt = _cofe_periodic_slab_energy(tau_opt, zc_opt)
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_val")
    surr_xcf = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_cf = int(len(surr_xcf)) if len(surr_xcf) > 0 else min(len(trace), 18)
    _clear_cuda()
    print(f"  [VER] Joint: tau={tau_opt:.1f} (exp {tau_exp:.1f}, mace {tau_mlip:.1f}, lit {tau_lit:.1f}) | z_C={zc_opt:.3f} (exp {zc_exp:.3f}, mace {zc_mlip:.3f}, lit {zc_lit:.2f}) | R_P {rp_i:.3f}->{rp_o:.3f}", flush=True)

    return {
        "system": "CO/Fe(001) (1D Polar θ)",
        "modality": "1D Polar",
        "params": ["tau_deg", "z_c_A"],
        "units": ["°", "Å"],
        "lit": [tau_lit, zc_lit],
        "init": [tau_init, zc_init],
        "mace_only": [round(tau_mlip, 2), round(zc_mlip, 4)],
        "exp_only": [round(tau_exp, 2), round(zc_exp, 4)],
        "joint": [round(tau_opt, 2), round(zc_opt, 4)],
        "exp_only_de": round(max(0.0, e_exp - e_min), 6),
        "joint_de": round(max(0.0, e_opt - e_min), 6),
        "scores": {
            "init": {"r_loss": round(rp_i, 4), "r_corr": round(r_i, 4)},
            "mace_only": {"r_loss": round(rp_m, 4), "r_corr": round(r_m, 4)},
            "exp_only": {"r_loss": round(rp_e, 4), "r_corr": round(r_e, 4)},
            "joint": {"r_loss": round(rp_o, 4), "r_corr": round(r_o, 4)},
        },
        "loss_name": "R_P",
        "energy_unit": "eV/CO",
        "energy_scale_eV": e_scale,
        "lambda_e": lam,
        "mlip_grid": {"x": g_tau.tolist(), "y": g_zc.tolist(), "de": np.maximum(0.0, e_mat - e_min).tolist()},
        "boss_wall_s": round(wall_s, 1),
        "n_evals": n_boss_cf,
        "n_total_evals": len(trace),
        "pareto_indices": pf_idx,
        "trace": trace,
        "boss_surrogate": res.boss_surrogate,
    }, {
        "cofe_x": th_fe, "cofe_exp": b_ps._norm_chi(y_fe), "cofe_init": chi_i, "cofe_exp_opt": chi_e, "cofe_opt": chi_o,
    }


def _run_sbag(ref: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from scipy.optimize import minimize_scalar
    print("\n=== [SBAG] Substitutional Sb/Ag(111) Sb 4d Azimuthal LEPD (Cruguel 1997, 45 eV, R=10.0 A, N=109, V0=10.5 eV locked) ===", flush=True)
    dz_lit, v0_locked = 0.05, 10.5
    dz_init = 0.45
    e_scale, lam = 0.50, 0.25

    eg = json.loads(b_ext.EXP_GROUNDED_JSON.read_text(encoding="utf-8"))["systems"]["sb_ag111"]
    ph = np.asarray(eg["x"], dtype=np.float64)
    y_exp = np.asarray(eg["exp"], dtype=np.float64)
    imfp_ag = float(tpp2m_imfp_A(45.0, material="Ag"))

    # 1. 11-point 1D MACE-MP-0+D3 periodic 3x3x4 Ag(111)+Sb slab curve + continuous minimum over dz_Sb (V0=10.5 eV locked)
    g_dz = np.linspace(-0.30, 0.60, 11)
    e_1d = np.array([_sbag_periodic_slab_energy(float(dz)) for dz in g_dz], dtype=np.float64)
    opt_ms = minimize_scalar(
        lambda dz: _sbag_periodic_slab_energy(float(dz)),
        bounds=(-0.30, 0.60), method="bounded", options={"xatol": 2e-3},
    )
    dz_mlip = float(opt_ms.x)
    e_min = float(min(np.min(e_1d), float(opt_ms.fun)))
    print(f"  MACE continuous periodic-slab min: dz_Sb={dz_mlip:+.3f} A (lit {dz_lit:+.2f}, V0={v0_locked:.1f} locked)", flush=True)

    def _eval(dz: float) -> tuple[float, float, np.ndarray]:
        ys = b_ext._sim_sbag_azim(dz, v0_locked, ph, imfp_ag)
        return float(b_ext._rchi(ys, y_exp)), float(b_ext._pearson(ys, y_exp)), ys

    rc_i, r_i, yi = _eval(dz_init)
    rc_m, r_m, ym = _eval(dz_mlip)
    dz_exp = float(ref["dz_opt"])
    e_exp = _sbag_periodic_slab_energy(dz_exp)
    rc_e, r_e, ye = _eval(dz_exp)

    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        dz = float(x[0])
        t0 = time.perf_counter()
        ep = _sbag_periodic_slab_energy(dz)
        de = max(0.0, ep - e_min)
        pen = lam * de / e_scale
        rc, rr, _ = _eval(dz)
        dt = time.perf_counter() - t0
        j = rc + pen
        trace.append({
            "dz_Sb": round(dz, 4), "V0_eV": v0_locked,
            "r_exp": round(rc, 4), "r": round(rr, 4),
            "e_val": round(ep, 6), "delta_e": round(de, 6), "pen": round(pen, 4), "j": round(j, 4),
        })
        print(f"  eval {len(trace):2d}: dz={dz:+.3f} (V0=10.5 locked) -> R_I={rc:.3f} r={rr:+.3f} dE={de:+.3f}eV pen={pen:.3f} J={j:.3f} ({dt:.2f}s)", flush=True)
        return j

    tree = FitParameterTree([
        FitParameter("dz_Sb_A", value=dz_init, bounds=(-0.30, 0.60), is_spatial=True),
    ])
    cfg = FitConfig(loss_mode="r_chi", use_boss=True, use_lbfgs=True, lbfgs_max_iters=6, boss_initpts=6, boss_iterpts=12, boss_yrange=(0.0, 1.5), enforce_wavelength_step_cap=False, seed=42)
    t0 = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    wall_s = time.perf_counter() - t0
    dz_opt = float(res.best_params["dz_Sb_A"])
    rc_o, r_o, yo = _eval(dz_opt)
    e_opt = _sbag_periodic_slab_energy(dz_opt)
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_val")
    surr_xsb = np.asarray((res.boss_surrogate or {}).get("X_obs", []), dtype=np.float64)
    n_boss_sb = int(len(surr_xsb)) if len(surr_xsb) > 0 else min(len(trace), 18)
    _clear_cuda()
    print(f"  [VER] Joint: dz_Sb={dz_opt:+.3f} (exp {dz_exp:+.3f}, mace {dz_mlip:+.3f}, lit {dz_lit:+.2f}, V0=10.5 locked) | R_I {rc_i:.3f}->{rc_o:.3f}, r {r_i:+.3f}->{r_o:+.3f}", flush=True)

    return {
        "system": "Sb/Ag(111) (1D Azimuthal φ)",
        "modality": "1D Azim",
        "params": ["dz_Sb_A"],
        "units": ["Å"],
        "lit": [dz_lit],
        "init": [dz_init],
        "mace_only": [round(dz_mlip, 4)],
        "exp_only": [round(dz_exp, 4)],
        "joint": [round(dz_opt, 4)],
        "v0_locked_eV": v0_locked,
        "exp_only_de": round(max(0.0, e_exp - e_min), 6),
        "joint_de": round(max(0.0, e_opt - e_min), 6),
        "scores": {
            "init": {"r_loss": round(rc_i, 4), "r_corr": round(r_i, 4)},
            "mace_only": {"r_loss": round(rc_m, 4), "r_corr": round(r_m, 4)},
            "exp_only": {"r_loss": round(rc_e, 4), "r_corr": round(r_e, 4)},
            "joint": {"r_loss": round(rc_o, 4), "r_corr": round(r_o, 4)},
        },
        "loss_name": "R_I",
        "energy_unit": "eV/Sb",
        "energy_scale_eV": e_scale,
        "lambda_e": lam,
        "mlip_curve": {"x": g_dz.tolist(), "de": np.maximum(0.0, e_1d - e_min).tolist()},
        "boss_wall_s": round(wall_s, 1),
        "n_evals": n_boss_sb,
        "n_total_evals": len(trace),
        "pareto_indices": pf_idx,
        "trace": trace,
        "boss_surrogate": res.boss_surrogate,
    }, {
        "sbag_x": ph, "sbag_exp": y_exp, "sbag_init": yi, "sbag_exp_opt": ye, "sbag_opt": yo,
    }


def _build_tmdc_on_au111_vesta(
    metal: str,
    a_A: float,
    z_s: float,
    *,
    z_m_au: float = 3.20,
    radius_A: float = 6.0,
) -> dict[str, Any]:
    """Build the simulated MS2 monolayer cluster (no substrate atoms; matches the Korringa and MACE models 1:1)."""
    a_au = 4.078
    d_nn = a_au / math.sqrt(2.0)
    d_z = a_au / math.sqrt(3.0)
    a1_au = np.array([d_nn, 0.0, 0.0])
    a2_au = np.array([0.5 * d_nn, 0.5 * math.sqrt(3.0) * d_nn, 0.0])
    abc_sh = (a1_au + a2_au) / 3.0

    a1 = np.array([float(a_A), 0.0, 0.0])
    a2 = np.array([0.5 * float(a_A), 0.5 * math.sqrt(3.0) * float(a_A), 0.0])
    bs = (a1 + a2) / 3.0

    pos: list[np.ndarray] = []
    syms: list[str] = []
    for n1 in range(-4, 5):
        for n2 in range(-4, 5):
            rc = n1 * a1 + n2 * a2
            for p, s in (
                (rc, metal),
                (rc + bs + np.array([0.0, 0.0, float(z_s)]), "S"),
                (rc + bs + np.array([0.0, 0.0, -float(z_s)]), "S"),
            ):
                if math.hypot(p[0], p[1]) <= radius_A:
                    pos.append(p.copy()); syms.append(s)
    em_idx = min(
        (i for i, s in enumerate(syms) if s == metal),
        key=lambda i: math.hypot(pos[i][0], pos[i][1]),
    )
    zmap = {"Mo": 42, "W": 74, "S": 16, "Au": 79}
    return {
        "positions": np.asarray(pos, dtype=np.float64),
        "symbols": syms,
        "z_atomic": np.array([zmap[s] for s in syms], dtype=np.int32),
        "emitter_index": int(em_idx),
    }


def _build_vesta_obj(kind: str, p0: float, p1: float = 10.5) -> tuple[Any, float, float, str]:
    """Build VESTA cluster dict/Cluster for (kind, p0, p1) matching simulated atoms 1-to-1."""
    if kind == "ws2":
        return _build_tmdc_on_au111_vesta("W", p0, p1, z_m_au=3.20, radius_A=6.0), 18.0, -36.0, f"a={p0:.3f} Å, z_S={p1:.3f} Å"
    if kind == "mos2":
        return _build_tmdc_on_au111_vesta("Mo", p0, p1, z_m_au=3.20, radius_A=6.0), 18.0, -36.0, f"a={p0:.3f} Å, z_S={p1:.3f} Å"
    if kind == "coni":
        return b_phd._build_coni100_geom(p0, p1, radius_A=6.8, l_max=7), 14.0, -35.0, f"d_C-Ni={p0:.3f} Å, d_C-O={p1:.3f} Å"
    if kind == "cofe":
        return b_ps._build_cofe001(p0, p1, radius_A=7.2, l_max=16), 14.0, -35.0, f"τ={p0:.1f}°, z_C={p1:.3f} Å"
    return b_ext._build_sbag111(p0, 10.5, radius_A=10.0, l_max=6), 16.0, -35.0, f"Δz_Sb={p0:+.3f} Å (V₀=10.5 eV)"


def _make_cutaway(v_obj: Any, y_half: float = 2.6) -> dict[str, Any]:
    if isinstance(v_obj, dict):
        pos = v_obj["positions"]
        syms = v_obj["symbols"]
        za = v_obj["z_atomic"]
        em = int(v_obj["emitter_index"])
    else:
        pos = np.asarray(v_obj.positions, dtype=np.float64)
        syms = list(v_obj.symbols)
        za = np.asarray([int(v_obj.species[int(v_obj.species_ids[i])].z_atomic) for i in range(len(syms))], dtype=np.int32)
        em = int(v_obj.emitter_index)
    keep = np.where(np.abs(pos[:, 1] - pos[em, 1]) <= y_half)[0]
    if em not in keep:
        keep = np.sort(np.append(keep, em))
    new_em = int(np.where(keep == em)[0][0])
    return {
        "positions": pos[keep],
        "symbols": [syms[int(i)] for i in keep],
        "z_atomic": za[keep],
        "emitter_index": new_em,
    }


def _annotate_123(ax: Any, p1: list[float], p2: list[float], p3: list[float]) -> None:
    """Plot numbered 1 (Init) -> 2 (Exp-Only) -> 3 (Joint) trajectory arrows."""
    ax.annotate("", xy=(p2[0], p2[1]), xytext=(p1[0], p1[1]), arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.25, ls="--"))
    ax.annotate("", xy=(p3[0], p3[1]), xytext=(p2[0], p2[1]), arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.45))
    for num, pt, col, fc, sz in (
        ("1", p1, "#0f172a", "#f8fafc", 110),
        ("2", p2, "white", "#2563eb", 115),
        ("3", p3, "white", "#dc2626", 135),
    ):
        ax.scatter([pt[0]], [pt[1]], s=sz, c=fc, marker="o", edgecolor="#0f172a", lw=0.9, zorder=6)
        ax.text(pt[0], pt[1], num, ha="center", va="center", fontsize=6.4, fontweight="bold", color=col, zorder=7)


def _out_name_for(kind: str) -> str:
    return {
        "ws2": "fig_boss_mlip_ws2.png",
        "mos2": "fig_boss_mlip_mos2.png",
        "coni": "fig_boss_mlip_coni100.png",
        "cofe": "fig_boss_mlip_cofe001.png",
        "sbag": "fig_boss_mlip_sbag111.png",
    }[kind]


def plot_dedicated_3row_figure(kind: str, d: dict[str, Any], mp: Any) -> None:
    """Three-row structure-refinement figure for a single experimental system."""
    sc = d["scores"]
    is_2d = kind in ("ws2", "mos2")
    fig = plt.figure(figsize=(16.6, 12.2), dpi=180)

    # Row 1: Experimental data, initial, refined, residual
    y1, h1 = 0.706, 0.236
    if is_2d:
        th, ph = mp[f"{kind}_th"], mp[f"{kind}_ph"]
        exp_m, init_m, opt_m = mp[f"{kind}_exp"], mp[f"{kind}_init"], mp[f"{kind}_opt"]
        diff_m = np.where(np.isfinite(exp_m), np.abs(opt_m - exp_m), np.nan)
        r_1d = np.tan(np.radians(th / 2.0))
        ph_e = np.radians(np.append(ph, 360.0))
        PM, RM = np.meshgrid(ph_e, r_1d)
        vmax = max(float(np.nanpercentile(np.abs(exp_m[np.isfinite(exp_m)]), 97)), 1e-3)
        xs = [0.068, 0.282, 0.496, 0.710]
        wp = 0.175
        specs = (
            (xs[0], exp_m, "RdBu_r", -vmax, vmax, f"(a) Experiment\n({d['system'].split()[0]})"),
            (xs[1], init_m, "RdBu_r", -vmax, vmax, f"(b) 1: Initial\n(r={sc['init']['r_corr']:+.3f}, R={sc['init']['r_loss']:.3f})"),
            (xs[2], opt_m, "RdBu_r", -vmax, vmax, f"(c) 3: XPD + MACE-D3\n(r={sc['joint']['r_corr']:+.3f}, R={sc['joint']['r_loss']:.3f})"),
            (xs[3], diff_m, "magma", 0.0, 1.3 * vmax, "(d) |χ_calc − χ_exp|"),
        )
        pcm0 = pcm3 = None
        for xi, gm, cm, lo, hi, ttl in specs:
            ax = fig.add_axes([xi, y1, wp, h1], projection="polar")
            ax.set_facecolor("#e5e7eb")
            ge = np.hstack([gm, gm[:, :1]])
            pcm = ax.pcolormesh(PM, RM, np.ma.masked_invalid(ge), shading="gouraud", cmap=cm, vmin=lo, vmax=hi)
            ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
            ax.set_rlim(0.0, math.tan(math.radians(71.0 / 2.0)))
            ax.set_rticks([math.tan(math.radians(t / 2.0)) for t in (30.0, 60.0)])
            ax.set_yticklabels(["30°", "60°"], fontsize=6.0, color="#334155")
            ax.set_xticks(np.radians([0, 90, 180, 270])); ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=6.6)
            ax.grid(True, ls="--", lw=0.5, alpha=0.45, color="#64748b")
            ax.set_title(ttl, fontweight="bold", fontsize=8.4, pad=7)
            if xi == xs[0]:
                pcm0 = pcm
            elif xi == xs[3]:
                pcm3 = pcm
        cax0 = fig.add_axes([0.044, y1 + 0.025, 0.010, h1 - 0.05])
        cb0 = fig.colorbar(pcm0, cax=cax0); cb0.set_label("χ(θ, φ)", fontsize=7.6)
        cb0.ax.yaxis.set_ticks_position("left"); cb0.ax.yaxis.set_label_position("left")
        cax3 = fig.add_axes([0.922, y1 + 0.025, 0.010, h1 - 0.05])
        cb3 = fig.colorbar(pcm3, cax=cax3); cb3.set_label("|Δχ|", fontsize=7.6)
    else:
        xv = mp[f"{kind}_x"]
        ye, yi, yx, yo = mp[f"{kind}_exp"], mp[f"{kind}_init"], mp[f"{kind}_exp_opt"], mp[f"{kind}_opt"]
        xlbl = {"coni": "Kinetic energy E_k (eV)", "cofe": "Polar angle θ (°)", "sbag": "Azimuth φ (°)"}[kind]
        ax_l = fig.add_axes([0.068, y1, 0.450, h1])
        ax_l.plot(xv, ye, "o-", color="#0f172a", lw=1.6, ms=3.4, label="Experiment")
        ax_l.plot(xv, yi, ":", color="#64748b", lw=1.4, label=f"1: Initial (r={sc['init']['r_corr']:+.2f}, R={sc['init']['r_loss']:.2f})")
        ax_l.plot(xv, yx, "--", color="#2563eb", lw=1.4, label=f"2: XPD/PhD only (r={sc['exp_only']['r_corr']:+.2f}, R={sc['exp_only']['r_loss']:.2f})")
        ax_l.plot(xv, yo, "-", color="#dc2626", lw=1.7, label=f"3: XPD/PhD + MACE-D3 (r={sc['joint']['r_corr']:+.2f}, R={sc['joint']['r_loss']:.2f})")
        ax_l.set_xlabel(xlbl, fontsize=8.4); ax_l.set_ylabel("χ / Normalized intensity", fontsize=8.4)
        ax_l.set_title(f"(a) {d['system']} ({d['loss_name']}: {sc['init']['r_loss']:.3f} → {sc['joint']['r_loss']:.3f})", fontweight="bold", fontsize=8.8, pad=6)
        ax_l.legend(fontsize=6.6, loc="best", ncol=2, frameon=True, framealpha=0.94); ax_l.grid(alpha=0.22)

        ax_r = fig.add_axes([0.585, y1, 0.375, h1])
        ax_r.axhline(0.0, color="#0f172a", lw=0.8)
        ax_r.plot(xv, yi - ye, ":", color="#64748b", lw=1.3, label="1: Initial − Exp.")
        ax_r.plot(xv, yx - ye, "--", color="#2563eb", lw=1.3, label="2: XPD/PhD only − Exp.")
        ax_r.plot(xv, yo - ye, "-", color="#dc2626", lw=1.5, label="3: XPD/PhD + MACE-D3 − Exp.")
        ax_r.set_xlabel(xlbl, fontsize=8.4); ax_r.set_ylabel("Residual (Calc. − Exp.)", fontsize=8.4)
        ax_r.set_title("(b) Residual (Calc. − Exp.)", fontweight="bold", fontsize=8.8, pad=6)
        ax_r.legend(fontsize=6.6, loc="best", frameon=True, framealpha=0.94); ax_r.grid(alpha=0.22)

    # Row 2: MACE-D3 landscape, posterior mean (1->2->3), Pareto front
    p_e, p_f, p_g, p_h, p_i, p_j = (
        ("(e)", "(f)", "(g)", "(h)", "(i)", "(j)")
        if kind in ("ws2", "mos2")
        else ("(c)", "(d)", "(e)", "(f)", "(g)", "(h)")
    )
    y2, h2 = 0.374, 0.236
    ax_e = fig.add_axes([0.068, y2, 0.232, h2])
    if "mlip_grid" in d:
        mg = d["mlip_grid"]
        gx, gy, de = np.asarray(mg["x"]), np.asarray(mg["y"]), np.asarray(mg["de"])
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        cf_e = ax_e.contourf(GX, GY, np.clip(de, 0.0, max(float(np.percentile(de, 92)), 1e-6)), levels=20, cmap="magma_r")
        cax_e = fig.add_axes([0.306, y2, 0.009, h2])
        cbe = fig.colorbar(cf_e, cax=cax_e); cbe.set_label(f"ΔE ({d['energy_unit']})", fontsize=7.4)
        ax_e.scatter([d["mace_only"][0]], [d["mace_only"][1]], s=65, c="#f59e0b", marker="^", edgecolor="#0f172a", zorder=5, label="MACE-D3 min")
        ax_e.scatter([d["lit"][0]], [d["lit"][1]], s=60, c="#22c55e", marker="D", edgecolor="#0f172a", zorder=5, label="Lit.")
        _annotate_123(ax_e, d["init"], d["exp_only"], d["joint"])
        ax_e.set_xlabel(f"{d['params'][0]} ({d['units'][0]})", fontsize=8.2)
        ax_e.set_ylabel(f"{d['params'][1]} ({d['units'][1]})", fontsize=8.2)
        ax_e.legend(fontsize=6.2, loc="best", frameon=True, framealpha=0.92)
    else:
        mc = d["mlip_curve"]
        ax_e.plot(mc["x"], mc["de"], "-o", color="#7c3aed", lw=1.7, ms=4.0, label="MACE-D3 ΔE")
        ax_e.axvline(d["init"][0], color="#64748b", ls=":", lw=1.2, label=f"1: Initial {d['init'][0]:+.2f}")
        ax_e.axvline(d["exp_only"][0], color="#2563eb", ls="--", lw=1.2, label=f"2: XPD only {d['exp_only'][0]:+.2f}")
        ax_e.axvline(d["joint"][0], color="#dc2626", ls="-", lw=1.5, label=f"3: + MACE-D3 {d['joint'][0]:+.2f}")
        ax_e.axvline(d["lit"][0], color="#16a34a", ls="-.", lw=1.3, label=f"Lit. {d['lit'][0]:+.2f}")
        ax_e.set_xlabel(f"{d['params'][0]} ({d['units'][0]})", fontsize=8.2)
        ax_e.set_ylabel(f"ΔE ({d['energy_unit']})", fontsize=8.2)
        ax_e.legend(fontsize=6.2, loc="best", frameon=True, framealpha=0.92)
    ax_e.set_title(f"{p_e} MACE-D3 potential-energy surface", fontweight="bold", fontsize=8.6, pad=6)
    ax_e.grid(alpha=0.22)

    s = d["boss_surrogate"]
    ax_g = fig.add_axes([0.394, y2, 0.222, h2])
    if "grid_2d_axes" in s and len(d["params"]) >= 2:
        g0, g1 = np.asarray(s["grid_2d_axes"][0]), np.asarray(s["grid_2d_axes"][1])
        mu2 = np.asarray(s["mu_2d"]); Xo = np.asarray(s["X_obs"])
        GG0, GG1 = np.meshgrid(g0, g1, indexing="ij")
        cf_g = ax_g.contourf(GG0, GG1, mu2, levels=20, cmap="viridis_r")
        cax_g = fig.add_axes([0.622, y2, 0.009, h2])
        cbg = fig.colorbar(cf_g, cax=cax_g); cbg.set_label("Objective J", fontsize=7.4)
        ax_g.scatter(Xo[:, 0], Xo[:, 1], s=20, c="white", edgecolor="#0f172a", lw=0.55, alpha=0.85)
        ax_g.scatter([d["lit"][0]], [d["lit"][1]], s=58, c="#22c55e", marker="D", edgecolor="#0f172a", zorder=5, label="Lit.")
        _annotate_123(ax_g, d["init"], d["exp_only"], d["joint"])
        ax_g.set_xlabel(f"{d['params'][0]} ({d['units'][0]})", fontsize=8.2)
        ax_g.set_ylabel(f"{d['params'][1]} ({d['units'][1]})", fontsize=8.2)
    else:
        gx = np.asarray(s["grid_1d"]); mu1 = np.asarray(s["mu_1d"]); sg1 = np.asarray(s["sigma_1d"])
        x1 = np.asarray(s["X_obs"]).ravel(); y1_obs = np.asarray(s["Y_obs"]).ravel()
        ax_g.fill_between(gx, mu1 - 2.0 * sg1, mu1 + 2.0 * sg1, color="#38bdf8", alpha=0.22, label="GP μ ± 2σ")
        ax_g.plot(gx, mu1, "-", color="#0284c7", lw=2.0, label="GP posterior mean")
        ax_g.scatter(x1, y1_obs, s=28, c="#f59e0b", edgecolor="#0f172a", lw=0.6, zorder=5)
        ax_g.axvline(d["init"][0], color="#64748b", ls=":", lw=1.2, label="1: Initial")
        ax_g.axvline(d["exp_only"][0], color="#2563eb", ls="--", lw=1.2, label="2: XPD only")
        ax_g.axvline(d["joint"][0], color="#dc2626", ls="-", lw=1.5, label="3: + MACE-D3")
        ax_g.axvline(d["lit"][0], color="#16a34a", ls="-.", lw=1.3, label="Lit.")
        ax_g.set_xlabel(f"{d['params'][0]} ({d['units'][0]})", fontsize=8.2)
        ax_g.set_ylabel("Objective J", fontsize=8.2)
    ax_g.set_title(f"{p_f} Posterior mean (1→2→3)", fontweight="bold", fontsize=8.6, pad=6)
    ax_g.legend(fontsize=6.2, loc="best", frameon=True, framealpha=0.92); ax_g.grid(alpha=0.22)

    ax_p = fig.add_axes([0.716, y2, 0.244, h2])
    tr = d["trace"]
    de_tr = np.array([t["delta_e"] for t in tr])
    rx_tr = np.array([t["r_exp"] for t in tr])
    ax_p.scatter(de_tr, rx_tr, s=26, c="#cbd5e1", edgecolor="#475569", lw=0.5, label="Evaluations")
    pf = sorted(d["pareto_indices"], key=lambda idx: de_tr[idx])
    if pf:
        ax_p.plot(de_tr[pf], rx_tr[pf], "-o", color="#0f172a", lw=1.6, ms=4.2, label="Pareto front")
    ax_p.scatter([d["exp_only_de"]], [sc["exp_only"]["r_loss"]], s=60, c="#2563eb", marker="o", edgecolor="#0f172a", zorder=5, label="2: XPD/PhD only")
    ax_p.scatter([d["joint_de"]], [sc["joint"]["r_loss"]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6, label="3: + MACE-D3")
    ax_p.set_xlabel(f"ΔE ({d['energy_unit']})", fontsize=8.2)
    ax_p.set_ylabel(f"{d['loss_name']}", fontsize=8.2)
    ax_p.set_title(f"{p_g} Objective–energy Pareto front", fontweight="bold", fontsize=8.6, pad=6)
    ax_p.legend(fontsize=6.4, loc="best", frameon=True, framealpha=0.92); ax_p.grid(alpha=0.22)

    # Row 3: Initial structure, refined structure (with substrate), cross section
    y3, h3 = 0.044, 0.244
    p1_i = d["init"][1] if len(d["init"]) > 1 else 10.5
    p1_j = d["joint"][1] if len(d["joint"]) > 1 else 10.5
    vi, elev_v, azim_v, lbl_i = _build_vesta_obj(kind, d["init"][0], p1_i)
    vo, _, _, lbl_o = _build_vesta_obj(kind, d["joint"][0], p1_j)
    vc = _make_cutaway(vo, y_half=2.6)
    dp0 = d["joint"][0] - d["init"][0]
    dp_str = f"Δ={dp0:+.2f}" if len(d["joint"]) == 1 else f"Δ=({dp0:+.2f}, {d['joint'][1] - d['init'][1]:+.2f})"
    cut_note = {
        "ws2": f"z_S={p1_j:.3f} Å (lit. 1.585 Å)",
        "mos2": f"z_S={p1_j:.3f} Å (lit. 1.585 Å)",
        "coni": f"d_C-Ni={d['joint'][0]:.3f} Å, d_C-O={p1_j:.3f} Å",
        "cofe": f"τ={d['joint'][0]:.1f}° (lit. 55.0°), z_C={p1_j:.3f} Å",
        "sbag": f"Δz_Sb={d['joint'][0]:+.3f} Å (lit. +0.05 Å)",
    }[kind]

    for xi, wv, v_cl, el, az, ttl in (
        (0.062, 0.272, vi, elev_v, azim_v, f"{p_h} 1: Initial structure\n({lbl_i})"),
        (0.368, 0.272, vo, elev_v, azim_v, f"{p_i} 3: Refined structure\n({lbl_o}, {dp_str})"),
        (0.674, 0.286, vc, 4.0, -90.0, f"{p_j} Cross section\n({cut_note})"),
    ):
        axv = fig.add_axes([xi, y3, wv, h3])
        kvs.render_vesta_panel(
            axv, v_cl, elev_deg=el, azim_deg=az, width=760, height=500,
            supersample=2, show_bonds=True, show_emitter=True, show_legend=True,
            atom_radius_scale=0.84, bond_radius_scale=0.76,
            title=ttl, title_fontsize=8.1, axis_labels=("a", "b", "c"),
        )

    fname = _out_name_for(kind)
    for p in (OUT_DIR / fname, ART_DIR / fname):
        fig.savefig(p, dpi=180)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / fname}", flush=True)


def plot_all_dedicated_figures(res_all: dict[str, Any]) -> None:
    mp = np.load(MAPS_CACHE)
    for k in ("ws2", "mos2", "coni", "cofe", "sbag"):
        plot_dedicated_3row_figure(k, res_all[k], mp)


def _nz(v: Any) -> float:
    return float("nan") if v is None else float(v)


def _pp(p: Any) -> str:
    if p is None:
        return "n/a"
    if len(p) == 1:
        v0 = float(p[0])
        return f"{v0:.2f}" if abs(v0) >= 10.0 else f"{v0:.3f}"
    if p[1] is None:
        return f"{float(p[0]):.0f}±2, --"
    a, b = float(p[0]), float(p[1])
    fa = f"{a:.2f}" if abs(a) >= 10.0 else f"{a:.3f}"
    fb = f"{b:.2f}" if abs(b) >= 10.0 else f"{b:.3f}"
    return f"{fa}, {fb}"


def build_and_plot_8systems_master(res_5: dict[str, Any]) -> dict[str, Any]:
    hb = json.loads((OUT_DIR / "boss_mlip_moire_hbn_rh111.json").read_text(encoding="utf-8"))
    tk = json.loads((OUT_DIR / "boss_mlip_taskin2023_fe3o4.json").read_text(encoding="utf-8"))
    fz = json.loads((OUT_DIR / "boss_mlip_frezza2023_snse.json").read_text(encoding="utf-8"))

    v4 = hb["verified_4way"]
    rows = [
        {
            "id": "hbn", "label": "h-BN/Rh(111)\n(Stereo+PhD)", "modality": "2D+PhD",
            "metric": "1−R_SI(4-obs)",
            "init_fit": round(1.0 - float(v4["flat_init"]["r_exp_4obs"]), 4),
            "mace_fit": round(1.0 - float(v4["mlip_only"]["r_exp_4obs"]), 4),
            "exp_fit": round(1.0 - float(v4["exp_only"]["r_exp_4obs"]), 4),
            "joint_fit": round(1.0 - float(v4["joint"]["r_exp_4obs"]), 4),
            "param_lbl": "z_pore / z_wire",
            "lit": [2.20, 2.98], "mace": [round(float(v4["mlip_only"]["z_pore"]), 3), round(float(v4["mlip_only"]["z_wire"]), 3)],
            "exp": [round(float(v4["exp_only"]["z_pore"]), 3), round(float(v4["exp_only"]["z_wire"]), 3)],
            "joint": [round(float(v4["joint"]["z_pore"]), 3), round(float(v4["joint"]["z_wire"]), 3)],
            "unit": "Å",
            "err_mace_pct": round(50.0 * (abs(v4["mlip_only"]["z_pore"] - 2.20) / 2.20 + abs(v4["mlip_only"]["z_wire"] - 2.98) / 2.98), 2),
            "err_exp_pct": round(50.0 * (abs(v4["exp_only"]["z_pore"] - 2.20) / 2.20 + abs(v4["exp_only"]["z_wire"] - 2.98) / 2.98), 2),
            "err_joint_pct": round(50.0 * (abs(v4["joint"]["z_pore"] - 2.20) / 2.20 + abs(v4["joint"]["z_wire"] - 2.98) / 2.98), 2),
            "wall_s": round(float(hb["boss_wall_s"]), 1),
            "n_evals": int(hb["n_boss_evals"]),
            "n_boss_evals": int(hb["n_boss_evals"]),
            "n_total_evals": int(hb.get("n_total_evals", len(hb.get("trace", [])) or hb["n_boss_evals"])),
        },
        {
            "id": "taskin", "label": "Fe₃O₄(001)\n(Stereo AG+PA)", "modality": "2D Stereo",
            "metric": "Avg r(AG,PA)",
            "init_fit": round(0.5 * (tk["init_ag_score"]["r"] + tk["init_pa_score"]["r"]), 4),
            "mace_fit": round(0.5 * (tk["mace_ag_score"]["r"] + tk["mace_pa_score"]["r"]), 4) if "mace_ag_score" in tk else None,
            "exp_fit": round(0.5 * (tk["exp_ag_score"]["r"] + tk["exp_pa_score"]["r"]), 4) if "exp_ag_score" in tk else None,
            "joint_fit": round(0.5 * (tk["ag_score"]["r"] + tk["pa_score"]["r"]), 4),
            "param_lbl": "Δz_S0 / f_deep",
            "lit": None,
            "mace": [round(float(tk["dz_s0_mlip_A"]), 3), round(float(tk["f_deep_mlip"]), 3)] if "dz_s0_mlip_A" in tk else None,
            "exp": [round(float(tk["dz_s0_exp_A"]), 3), round(float(tk["f_deep_exp"]), 3)] if "dz_s0_exp_A" in tk else None,
            "joint": [round(float(tk["dz_s0_opt_A"]), 3), round(float(tk["f_deep_opt"]), 3)],
            "unit": "Å / frac",
            "err_mace_pct": None, "err_exp_pct": None, "err_joint_pct": None,
            "wall_s": round(float(tk["boss_wall_s"]), 1),
            "n_evals": int(tk.get("n_boss_evals", 14)),
            "n_boss_evals": int(tk.get("n_boss_evals", 14)),
            "n_total_evals": int(tk.get("n_total_evals", len(tk["trace"]))),
        },
        {
            "id": "frezza", "label": "β-SnSe/Au\n(2D Stereo)", "modality": "2D Stereo",
            "metric": "r",
            "init_fit": round(float(fz["init_score"]["r"]), 4),
            "mace_fit": round(float(fz["mace_score"]["r"]), 4) if "mace_score" in fz else None,
            "exp_fit": round(float(fz["exp_score"]["r"]), 4) if "exp_score" in fz else None,
            "joint_fit": round(float(fz["opt_score"]["r"]), 4),
            "param_lbl": "Δz_Se-Sn / z_Au",
            "lit": [1.61, 2.40], "mace": [round(float(fz["dz_mlip_A"]), 3), round(float(fz["z_au_mlip_A"]), 3)],
            "exp": [round(float(fz["dz_exp_A"]), 3), round(float(fz["z_au_exp_A"]), 3)] if "dz_exp_A" in fz else None,
            "joint": [round(float(fz["dz_opt_A"]), 3), round(float(fz["z_au_opt_A"]), 3)],
            "unit": "Å",
            "err_mace_pct": round(50.0 * (abs(fz["dz_mlip_A"] - 1.61) / 1.61 + abs(fz["z_au_mlip_A"] - 2.40) / 2.40), 2),
            "err_exp_pct": round(50.0 * (abs(fz["dz_exp_A"] - 1.61) / 1.61 + abs(fz["z_au_exp_A"] - 2.40) / 2.40), 2) if "dz_exp_A" in fz else None,
            "err_joint_pct": round(50.0 * (abs(fz["dz_opt_A"] - 1.61) / 1.61 + abs(fz["z_au_opt_A"] - 2.40) / 2.40), 2),
            "wall_s": round(float(fz["boss_wall_s"]), 1),
            "n_evals": int(fz.get("n_boss_evals", 14)),
            "n_boss_evals": int(fz.get("n_boss_evals", 14)),
            "n_total_evals": int(fz.get("n_total_evals", len(fz["trace"]))),
        },
    ]

    for k, lbl in (
        ("ws2", "1H-WS₂\n(2D Stereo)"),
        ("mos2", "1H-MoS₂\n(2D Stereo)"),
        ("coni", "CO/Ni(100)\n(1D PhD)"),
        ("cofe", "CO/Fe(001)\n(1D Polar)"),
        ("sbag", "Sb/Ag(111)\n(1D Azim)"),
    ):
        d = res_5[k]
        sc = d["scores"]
        _clean_plbl = {
            "ws2": "a / z_S",
            "mos2": "a / z_S",
            "coni": "d_Ni-C / d_C-O",
            "cofe": "τ / z_C",
            "sbag": "Δz_Sb",
        }
        if k == "sbag" or len(d["lit"]) == 1:
            # Normalize near-zero vertical rumpling offset Δz_Sb against Ag(111) interlayer spacing d_z = 2.359 A
            d_ag111_z = 4.0853 / math.sqrt(3.0)
            l0 = float(d["lit"][0])
            m0 = float(d["mace_only"][0])
            e0 = float(d["exp_only"][0])
            j0 = float(d["joint"][0])
            em = 100.0 * abs(m0 - l0) / d_ag111_z
            ee = 100.0 * abs(e0 - l0) / d_ag111_z
            ej = 100.0 * abs(j0 - l0) / d_ag111_z
            plbl_str = _clean_plbl.get(k, d["params"][0])
            lit_out: Any = d["lit"]
        elif k == "cofe":
            # Saiki 1989 reports CO tilt tau = 55 +- 2 deg only (z_C not fitted in Saiki 1989)
            l0 = 55.0
            m0, e0, j0 = float(d["mace_only"][0]), float(d["exp_only"][0]), float(d["joint"][0])
            em = 100.0 * abs(m0 - l0) / l0
            ee = 100.0 * abs(e0 - l0) / l0
            ej = 100.0 * abs(j0 - l0) / l0
            plbl_str = _clean_plbl["cofe"]
            lit_out = [55.0, None]
        else:
            l0, l1 = d["lit"]
            m0, m1 = d["mace_only"]
            e0, e1 = d["exp_only"]
            j0, j1 = d["joint"]
            em = 50.0 * (abs(m0 - l0) / max(abs(l0), 0.1) + abs(m1 - l1) / max(abs(l1), 0.1))
            ee = 50.0 * (abs(e0 - l0) / max(abs(l0), 0.1) + abs(e1 - l1) / max(abs(l1), 0.1))
            ej = 50.0 * (abs(j0 - l0) / max(abs(l0), 0.1) + abs(j1 - l1) / max(abs(l1), 0.1))
            plbl_str = _clean_plbl.get(k, f"{d['params'][0]} / {d['params'][1]}")
            lit_out = d["lit"]
        rows.append({
            "id": k, "label": lbl, "modality": d["modality"],
            "metric": "r",
            "init_fit": round(float(sc["init"]["r_corr"]), 4),
            "mace_fit": round(float(sc["mace_only"]["r_corr"]), 4),
            "exp_fit": round(float(sc["exp_only"]["r_corr"]), 4),
            "joint_fit": round(float(sc["joint"]["r_corr"]), 4),
            "param_lbl": plbl_str,
            "lit": lit_out, "mace": d["mace_only"], "exp": d["exp_only"], "joint": d["joint"],
            "unit": "/".join(d["units"]),
            "err_mace_pct": round(float(em), 2),
            "err_exp_pct": round(float(ee), 2),
            "err_joint_pct": round(float(ej), 2),
            "wall_s": d["boss_wall_s"],
            "n_evals": int(d["n_evals"]),
            "n_boss_evals": int(d["n_evals"]),
            "n_total_evals": int(d.get("n_total_evals", len(d.get("trace", [])))),
        })

    master = {
        "title": "8-System Real-Experiment MF-BOSS + MACE-MP-0+D3 Optimization Master Summary",
        "systems": rows,
        "mean_pearson_init": round(float(np.mean([r["init_fit"] for r in rows if r["metric"] != "1−R_SI(4-obs)"])), 4),
        "mean_pearson_joint": round(float(np.mean([r["joint_fit"] for r in rows if r["metric"] != "1−R_SI(4-obs)"])), 4),
        "note": "Pearson means exclude the h-BN/Rh(111) system, which is scored with 1-R_SI; None entries were not run.",
        "total_boss_wall_s": round(float(sum(r["wall_s"] for r in rows)), 1),
    }
    (OUT_DIR / "boss_mlip_8systems_master.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    # Render 2x2 summary figure without redundant suptitle
    fig = plt.figure(figsize=(17.2, 10.6), dpi=200)

    labels = [r["label"] for r in rows]
    x = np.arange(len(rows))

    # (a) Experimental agreement
    ax_a = fig.add_axes([0.056, 0.562, 0.430, 0.368])
    bw = 0.20
    ax_a.bar(x - 1.5 * bw, [r["init_fit"] for r in rows], width=bw, color="#94a3b8", edgecolor="#0f172a", lw=0.45, label="Initial")
    ax_a.bar(x - 0.5 * bw, [_nz(r["mace_fit"]) for r in rows], width=bw, color="#f59e0b", edgecolor="#0f172a", lw=0.45, label="MACE-D3 only")
    ax_a.bar(x + 0.5 * bw, [_nz(r["exp_fit"]) for r in rows], width=bw, color="#2563eb", edgecolor="#0f172a", lw=0.45, label="XPD/PhD only")
    ax_a.bar(x + 1.5 * bw, [r["joint_fit"] for r in rows], width=bw, color="#16a34a", edgecolor="#0f172a", lw=0.45, label="XPD/PhD + MACE-D3")
    ax_a.axhline(0.0, color="#0f172a", lw=0.7)
    ax_a.set_xticks(x); ax_a.set_xticklabels(labels, fontsize=6.4)
    ax_a.set_ylim(-0.48, 1.12)
    ax_a.set_ylabel("Experimental agreement (r or 1−R_SI)", fontsize=8.4)
    ax_a.set_title("(a) Experimental agreement", fontweight="bold", fontsize=9.2, pad=7)
    ax_a.legend(fontsize=6.4, loc="lower right", ncol=2, frameon=True, framealpha=0.95)
    ax_a.grid(axis="y", alpha=0.22)

    # (b) Structural deviation from literature
    ax_b = fig.add_axes([0.556, 0.562, 0.416, 0.368])
    em_v = [_nz(r["err_mace_pct"]) for r in rows]
    ee_v = [_nz(r["err_exp_pct"]) for r in rows]
    ej_v = [_nz(r["err_joint_pct"]) for r in rows]
    bw3 = 0.25
    cap = 65.0
    ax_b.bar(x - bw3, np.minimum(em_v, cap), width=bw3, color="#f59e0b", edgecolor="#0f172a", lw=0.45, label="MACE-D3 only")
    ax_b.bar(x, np.minimum(ee_v, cap), width=bw3, color="#2563eb", edgecolor="#0f172a", lw=0.45, label="XPD/PhD only")
    ax_b.bar(x + bw3, np.minimum(ej_v, cap), width=bw3, color="#16a34a", edgecolor="#0f172a", lw=0.45, label="XPD/PhD + MACE-D3")
    def _pct_lbl(v: float) -> str:
        return f"{v:.1f}%" if 99.0 < v < 100.0 else f"{v:.0f}%"

    for i in range(len(rows)):
        if ee_v[i] > cap:
            ax_b.text(x[i], cap - 2.0, _pct_lbl(ee_v[i]), ha="center", va="top", rotation=90, fontsize=6.0, color="white", fontweight="bold")
        if em_v[i] > cap:
            ax_b.text(x[i] - bw3, cap - 2.0, _pct_lbl(em_v[i]), ha="center", va="top", rotation=90, fontsize=6.0, color="#0f172a", fontweight="bold")
        if ej_v[i] > cap:
            ax_b.text(x[i] + bw3, cap - 2.0, _pct_lbl(ej_v[i]), ha="center", va="top", rotation=90, fontsize=6.0, color="white", fontweight="bold")
    ax_b.set_xticks(x); ax_b.set_xticklabels(labels, fontsize=6.4)
    ax_b.set_ylim(0.0, 74.0)
    ax_b.set_ylabel("Mean |p − p_lit| / |p_lit| (%)", fontsize=8.2)
    ax_b.set_title("(b) Mean structural deviation from literature", fontweight="bold", fontsize=9.2, pad=7)
    ax_b.legend(fontsize=6.4, loc="upper left", frameon=True, framealpha=0.95)
    ax_b.grid(axis="y", alpha=0.22)

    # (c) Wall-clock time per refinement
    ax_c = fig.add_axes([0.148, 0.088, 0.235, 0.368])
    ws = [r["wall_s"] for r in rows]
    cols_c = ["#7c3aed" if r["modality"] == "2D+PhD" else ("#2563eb" if r["modality"] == "2D Stereo" else "#0f766e") for r in rows]
    ax_c.barh(x, ws, color=cols_c, edgecolor="#0f172a", lw=0.5, height=0.62)
    for i, r in enumerate(rows):
        nb_i = int(r.get("n_boss_evals", r["n_evals"]))
        nt_i = int(r.get("n_total_evals", nb_i))
        np_i = max(0, nt_i - nb_i)
        ax_c.text(ws[i] + 8.0, x[i], f"{ws[i]:.0f} s ({nb_i}+{np_i})", va="center", ha="left", fontsize=6.0, fontweight="bold", color="#0f172a")
    ax_c.set_yticks(x); ax_c.set_yticklabels([r["label"].replace("\n", " ") for r in rows], fontsize=6.5)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, max(ws) * 1.44)
    ax_c.set_xlabel("Wall time (s) [GP+polish evals]", fontsize=8.0)
    ax_c.set_title("(c) Refinement wall time", fontweight="bold", fontsize=9.2, pad=7)
    ax_c.grid(axis="x", alpha=0.22)

    # (d) Summary table
    ax_d = fig.add_axes([0.424, 0.088, 0.552, 0.368])
    ax_d.axis("off")
    ax_d.set_title("(d) Recovered geometry vs. literature", fontweight="bold", fontsize=9.2, pad=7)
    col_labels = ["System", "Parameters", "Literature", "XPD/PhD only", "+ MACE-D3", "Fit (init→ref.)"]
    cell_text = []
    for r in rows:
        cell_text.append([
            r["label"].replace("\n", " "),
            r["param_lbl"],
            _pp(r["lit"]),
            _pp(r["exp"]),
            _pp(r["joint"]),
            f"{r['init_fit']:+.2f} → {r['joint_fit']:+.2f}",
        ])
    tbl = ax_d.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center", bbox=[0.0, 0.02, 1.0, 0.94])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    for (ri, ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f8fafc" if ri % 2 == 1 else "#e2e8f0")
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.6)

    out_png = OUT_DIR / "fig_boss_mlip_8systems_master.png"
    out_pdf = OUT_DIR / "fig_boss_mlip_8systems_master.pdf"
    fig.savefig(out_pdf)
    for p in (out_png, ART_DIR / "fig_boss_mlip_8systems_master.png"):
        if p == out_png or p.resolve() != out_png.resolve():
            fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_png} and {out_pdf}", flush=True)
    return master


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--only-cofe", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.replot:
        res_5 = json.loads((OUT_DIR / "boss_mlip_5modalities.json").read_text(encoding="utf-8"))
        plot_all_dedicated_figures(res_5)
        build_and_plot_8systems_master(res_5)
        return

    refs = _load_plain_boss_refs()
    if args.only_cofe:
        res_5 = json.loads((OUT_DIR / "boss_mlip_5modalities.json").read_text(encoding="utf-8"))
        prev_maps = dict(np.load(MAPS_CACHE))
        d_cf, mp_cf = _run_cofe(refs["cofe"])
        res_5["cofe"] = d_cf
        prev_maps.update(mp_cf)
        np.savez_compressed(MAPS_CACHE, **prev_maps)
        (OUT_DIR / "boss_mlip_5modalities.json").write_text(json.dumps(res_5, indent=2), encoding="utf-8")
        plot_all_dedicated_figures(res_5)
        build_and_plot_8systems_master(res_5)
        return

    res_5: dict[str, Any] = {}
    maps_all: dict[str, np.ndarray] = {}

    for kind in ("ws2", "mos2"):
        d, mp = _run_tmdc(kind, refs[kind])
        res_5[kind] = d; maps_all.update(mp)
    for kind, fn in (("coni", _run_coni), ("cofe", _run_cofe), ("sbag", _run_sbag)):
        d, mp = fn(refs[kind])
        res_5[kind] = d; maps_all.update(mp)

    np.savez_compressed(MAPS_CACHE, **maps_all)
    (OUT_DIR / "boss_mlip_5modalities.json").write_text(json.dumps(res_5, indent=2), encoding="utf-8")
    plot_all_dedicated_figures(res_5)
    build_and_plot_8systems_master(res_5)


if __name__ == "__main__":
    main()
