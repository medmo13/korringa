#!/usr/bin/env python3
"""Physics-Informed Joint MF-BOSS + MACE-MP-0+D3 on Corrugated 3.2 nm h-BN/Rh(111).

Couples Korringa's native ``korringa.mlip`` interatomic potential prior
(``MACE-MP-0`` medium + D3BJ dispersion on CUDA) directly with the 4-observable
raw PEARL experimental objective (P1 Pore XPD, P2 Wire XPD, Pore 1D PhD,
Wire 1D PhD) on ONE continuous corrugated 3.2 nm (13x13)/(12x12) moire nanomesh:

  1. Maps the 2D MACE-MP-0+D3 energy surface E_MLIP(z_pore, z_wire) on a 7x7 grid
     (N = 600 atoms, interior force mask core_radius_A = 10.0 A) to find MLIP-only.
  2. Runs Joint Physics-Informed MF-BOSS minimizing:
       J_total = R_exp_4obs + lambda_E * max(0, (E/BN - E_min/BN) / 0.10)
     and extracts the non-dominated (R_exp, E_MLIP) Pareto frontier.
  3. Verifies Flat Init, MLIP-only, Exp-only BOSS, and Joint BOSS+MACE at
     N = 1,000 atoms (l_max = 9) XPD + high-res (50/42-pt) 1D PhD.

Use ``--replot`` to regenerate ``fig_boss_mlip_moire_hbn_rh111.png`` from JSON.
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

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

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_RVE_DIR = Path(_EXT + "SOLUTION_Series_Expansion/08_wideband_damped_fmm/manuscript/scripts")

for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR), str(_RVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kg
from korringa import viz as kviz, viz_studio as kvs
from korringa.fit import FitConfig, FitParameter, FitParameterTree, run_boss_fit
from korringa.mlip import MLIPConfig, MLIPPrior, pareto_frontier
import run_boss_moire_hbn_rh111 as bm

OUT_DIR = _SCRIPT_DIR / "final_v050"
OUT_JSON = OUT_DIR / "boss_mlip_moire_hbn_rh111.json"
EXP_ONLY_JSON = OUT_DIR / "boss_moire_hbn_rh111.json"
ART_DIR = Path(_ART)

LAMBDA_E = 0.25
ENERGY_SCALE_EV = 0.10
N_MLIP = 600


def _clear_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _make_mlip_prior(e_ref_eV: float | None = None) -> MLIPPrior:
    cfg = MLIPConfig(
        backend="mace_mp",
        model="medium",
        device="cuda",
        dispersion=True,
        default_dtype="float32",
        energy_weight=LAMBDA_E,
        force_weight=0.0,
        energy_scale_eV=ENERGY_SCALE_EV,
        core_radius_A=10.0,
        adsorbate_symbols=("B", "N"),
    )
    return MLIPPrior(cfg, e_ref_eV=e_ref_eV)


def _eval_mlip_energy(prior: MLIPPrior, zp: float, zw: float) -> tuple[float, float, float]:
    cl = bm._build_moire_cluster("pore", zp, zw, n_atoms=N_MLIP, l_max=6)
    ev = prior.evaluate(cl)
    _clear_cuda()
    return float(ev.energy_per_atom_eV), float(ev.frms_eV_A), float(ev.wall_s)


def run_mlip_moire_pipeline() -> dict[str, Any]:
    print("=== Corrugated 3.2 nm h-BN/Rh(111): Joint MF-BOSS + MACE-MP-0+D3 ===", flush=True)
    _, p_th, p_ph, p_chi, _, _ = bm._load_pearl_etpi(bm.PEARL_PORE_ETPI)
    _, w_th, w_ph, w_chi, _, _ = bm._load_pearl_etpi(bm.PEARL_WIRE_ETPI)
    p_phd_ek, p_phd_chi = bm._load_pearl_phd1d(bm.PEARL_PORE_PHD, 36.0, 425.0)
    w_phd_ek, w_phd_chi = bm._load_pearl_phd1d(bm.PEARL_WIRE_PHD, 100.0, 425.0)

    exp_only = json.loads(EXP_ONLY_JSON.read_text(encoding="utf-8"))
    zp_exp_only = float(exp_only["z_pore_opt"])
    zw_exp_only = float(exp_only["z_wire_opt"])

    # Step 1: 7x7 MACE-MP-0+D3 2D energy landscape
    print(f"[Step 1] Mapping 7x7 MACE-MP-0+D3 energy surface (N={N_MLIP}, CUDA)...", flush=True)
    zp_grid = np.linspace(2.00, 2.55, 7)
    zw_grid = np.linspace(2.65, 3.30, 7)
    e_mat = np.zeros((zp_grid.size, zw_grid.size), dtype=np.float64)
    f_mat = np.zeros_like(e_mat)
    prior = _make_mlip_prior()
    t0_grid = time.perf_counter()
    for i, zp in enumerate(zp_grid):
        for j, zw in enumerate(zw_grid):
            ep, fr, _ = _eval_mlip_energy(prior, float(zp), float(zw))
            e_mat[i, j] = ep
            f_mat[i, j] = fr
        print(f"  row {i+1}/{zp_grid.size} (z_P={zp:.3f}): E/BN [{e_mat[i].min():.4f}, {e_mat[i].max():.4f}] eV", flush=True)
    grid_wall_s = time.perf_counter() - t0_grid

    e_min_bn = float(np.min(e_mat))
    i_min, j_min = np.unravel_index(int(np.argmin(e_mat)), e_mat.shape)
    zp_mlip, zw_mlip = float(zp_grid[i_min]), float(zw_grid[j_min])
    prior.e_ref_eV = e_min_bn
    de_mat = e_mat - e_min_bn
    print(f"[Step 1 DONE] MLIP-only min: z_P={zp_mlip:.3f} A, z_W={zw_mlip:.3f} A (Δz={zw_mlip-zp_mlip:.3f} A), E_min/BN={e_min_bn:.4f} eV ({grid_wall_s:.1f}s)", flush=True)

    # Step 2: Joint Physics-Informed MF-BOSS + MACE-MP-0+D3
    n_search, l_search = 600, 8
    n_phd, l_phd = 160, 10
    n_verify, l_verify = 1000, 9
    eks_p_search = np.linspace(36.0, 428.0, 36)
    eks_w_search = np.linspace(100.0, 428.0, 28)
    eks_p_hr = np.linspace(36.0, 428.0, 50)
    eks_w_hr = np.linspace(100.0, 428.0, 42)

    print(f"[Step 2] Joint BOSS + MACE-MP-0+D3 (lambda_E={LAMBDA_E}, scale={ENERGY_SCALE_EV} eV/BN)...", flush=True)
    trace: list[dict[str, float]] = []

    def _obj(x: np.ndarray) -> float:
        zp, zw = float(x[0]), float(x[1])
        cl_ml = bm._build_moire_cluster("pore", zp, zw, n_atoms=N_MLIP, l_max=6)
        pen_ml, ev_ml = prior.penalty(cl_ml)
        _clear_cuda()

        tf_p, cm_p, dt_p, _ = bm._sim_moire_chi("pore", zp, zw, n_atoms=n_search, l_max=l_search)
        tf_w, cm_w, dt_w, _ = bm._sim_moire_chi("wire_hcp", zp, zw, n_atoms=n_search, l_max=l_search)
        _, phd_sp, dt_pp = bm._sim_moire_phd1d("pore", zp, zw, eks_p_search, n_atoms=n_phd, l_max=l_phd)
        _, phd_sw, dt_pw = bm._sim_moire_phd1d("wire_hcp", zp, zw, eks_w_search, n_atoms=n_phd, l_max=l_phd)

        rsi_xp, rw_xp = bm._score_on_raw(tf_p, cm_p, p_th, p_ph, p_chi, (10.0, 76.0))
        rsi_xw, rw_xw = bm._score_on_raw(tf_w, cm_w, w_th, w_ph, w_chi, (2.0, 84.0))
        phd_p = bm._score_phd1d(eks_p_search, phd_sp, p_phd_ek, p_phd_chi)
        phd_w = bm._score_phd1d(eks_w_search, phd_sw, w_phd_ek, w_phd_chi)

        r_exp = 0.30 * rsi_xp + 0.30 * rsi_xw + 0.20 * phd_p["rsi"] + 0.20 * phd_w["rsi"]
        j_tot = r_exp + float(pen_ml)
        dt_tot = float(ev_ml.wall_s) + dt_p + dt_w + dt_pp + dt_pw
        trace.append({
            "z_pore": round(zp, 4), "z_wire": round(zw, 4),
            "r_exp": round(r_exp, 4),
            "rsi_xp": round(rsi_xp, 4), "rw_xp": round(rw_xp, 4),
            "rsi_xw": round(rsi_xw, 4), "rw_xw": round(rw_xw, 4),
            "rsi_pp": round(phd_p["rsi"], 4), "r_pp": round(phd_p["r"], 4),
            "rsi_pw": round(phd_w["rsi"], 4), "r_pw": round(phd_w["r"], 4),
            "e_per_bn": round(float(ev_ml.energy_per_atom_eV), 5),
            "delta_e_bn": round(float(ev_ml.delta_energy_eV), 5),
            "frms": round(float(ev_ml.frms_eV_A), 4),
            "pen_mlip": round(float(pen_ml), 4),
            "j_total": round(j_tot, 4),
            "dt_s": round(dt_tot, 2),
        })
        print(
            f"  eval {len(trace):2d}: z_P={zp:.3f}, z_W={zw:.3f} (Δz={zw-zp:.3f}) -> "
            f"R_exp={r_exp:.3f} | ΔE={ev_ml.delta_energy_eV:+.4f} eV/BN | pen={pen_ml:.3f} | "
            f"J={j_tot:.3f} ({dt_tot:.1f}s)",
            flush=True,
        )
        return j_tot

    tree = FitParameterTree([
        FitParameter("z_pore_A", value=bm.Z_PORE_INIT, bounds=(2.00, 2.55), is_spatial=True),
        FitParameter("z_wire_A", value=bm.Z_WIRE_INIT, bounds=(2.65, 3.30), is_spatial=True),
    ])
    cfg = FitConfig(
        loss_mode="r_chi", use_boss=True, use_lbfgs=False,
        boss_initpts=6, boss_iterpts=12, boss_yrange=(0.0, 1.5),
        enforce_wavelength_step_cap=False, seed=42,
    )
    t0_bo = time.perf_counter()
    res = run_boss_fit(_obj, tree, config=cfg)
    boss_wall_s = time.perf_counter() - t0_bo
    zp_j, zw_j = float(res.best_params["z_pore_A"]), float(res.best_params["z_wire_A"])
    pf_idx = pareto_frontier(trace, exp_key="r_exp", energy_key="e_per_bn")
    print(f"[Step 2 DONE] Joint BOSS+MACE: z_P={zp_j:.3f} A, z_W={zw_j:.3f} A (Δz={zw_j-zp_j:.3f} A) | Pareto={len(pf_idx)} pts | {boss_wall_s:.1f}s", flush=True)

    # Step 3: 4-way N=1,000 + HR 1D PhD verification
    print(f"[Step 3] 4-way verification at N={n_verify} (l_max={l_verify}) + HR 1D PhD...", flush=True)

    def _verify_point(label: str, zp: float, zw: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        ep, fr, _ = _eval_mlip_energy(prior, zp, zw)
        _, cm_p, dt_p, _ = bm._sim_moire_chi("pore", zp, zw, n_atoms=n_verify, l_max=l_verify)
        _, cm_w, dt_w, _ = bm._sim_moire_chi("wire_hcp", zp, zw, n_atoms=n_verify, l_max=l_verify)
        _, ph_p, dt_pp = bm._sim_moire_phd1d("pore", zp, zw, eks_p_hr, n_atoms=n_phd, l_max=l_phd)
        _, ph_w, dt_pw = bm._sim_moire_phd1d("wire_hcp", zp, zw, eks_w_hr, n_atoms=n_phd, l_max=l_phd)
        tf_f = np.arange(0.0, 85.0, 1.0)
        xp = bm._score_on_raw(tf_f, cm_p, p_th, p_ph, p_chi, (10.0, 76.0))
        xpf = bm._score_on_raw(tf_f, cm_p, p_th, p_ph, p_chi, (2.0, 84.0))
        xw = bm._score_on_raw(tf_f, cm_w, w_th, w_ph, w_chi, (2.0, 84.0))
        pp = bm._score_phd1d(eks_p_hr, ph_p, p_phd_ek, p_phd_chi)
        pw = bm._score_phd1d(eks_w_hr, ph_w, w_phd_ek, w_phd_chi)
        r_4obs = 0.30 * xp[0] + 0.30 * xw[0] + 0.20 * pp["rsi"] + 0.20 * pw["rsi"]
        rec = {
            "label": label,
            "z_pore": round(zp, 4), "z_wire": round(zw, 4), "corrug_A": round(zw - zp, 4),
            "e_per_bn": round(ep, 5), "delta_e_bn": round(ep - e_min_bn, 5), "frms": round(fr, 4),
            "r_exp_4obs": round(r_4obs, 4),
            "pore_win": {"rsi": round(xp[0], 4), "rw": round(xp[1], 4)},
            "pore_full": {"rsi": round(xpf[0], 4), "rw": round(xpf[1], 4)},
            "wire_full": {"rsi": round(xw[0], 4), "rw": round(xw[1], 4)},
            "phd_pore": {"rsi": round(pp["rsi"], 4), "r": round(pp["r"], 4), "dE_ev": round(pp["dE_ev"], 2)},
            "phd_wire": {"rsi": round(pw["rsi"], 4), "r": round(pw["r"], 4), "dE_ev": round(pw["dE_ev"], 2)},
            "wall_s": round(dt_p + dt_w + dt_pp + dt_pw, 2),
        }
        print(
            f"  [{label:10s}] z_P={zp:.3f} z_W={zw:.3f} (Δz={zw-zp:.3f}) | "
            f"R_4={r_4obs:.3f} ΔE={ep-e_min_bn:+.4f} | "
            f"XP={xp[0]:.3f}/{xp[1]:+.3f} XW={xw[0]:.3f}/{xw[1]:+.3f} | "
            f"PP={pp['rsi']:.3f}/{pp['r']:+.3f} PW={pw['rsi']:.3f}/{pw['r']:+.3f}",
            flush=True,
        )
        return rec, {
            "cm_p": cm_p, "cm_w": cm_w,
            "phd_p_aligned": pp["chi_aligned"],
            "phd_w_aligned": pw["chi_aligned"],
        }

    v_flat, _ = _verify_point("flat_init", bm.Z_PORE_INIT, bm.Z_WIRE_INIT)
    v_mlip, _ = _verify_point("mlip_only", zp_mlip, zw_mlip)
    v_exp, m_exp = _verify_point("exp_only", zp_exp_only, zw_exp_only)
    v_joint, m_joint = _verify_point("joint", zp_j, zw_j)

    def _safe_list(arr: np.ndarray) -> list[float | None]:
        return [None if not np.isfinite(v) else round(float(v), 5) for v in arr]

    summary = {
        "system": "Corrugated 3.2 nm Moire h-BN/Rh(111): Joint MF-BOSS + MACE-MP-0+D3",
        "mlip_backend": "mace_mp", "mlip_model": "medium", "dispersion": True,
        "lambda_e": LAMBDA_E, "energy_scale_eV": ENERGY_SCALE_EV,
        "n_mlip": N_MLIP, "n_search": n_search, "l_search": l_search,
        "n_phd": n_phd, "l_phd": l_phd, "n_verify": n_verify, "l_verify": l_verify,
        "e_min_bn_eV": round(e_min_bn, 6),
        "grid_wall_s": round(grid_wall_s, 1),
        "boss_wall_s": round(boss_wall_s, 1),
        "n_boss_evals": len(trace),
        "mlip_grid": {
            "zp_grid": [round(float(v), 4) for v in zp_grid],
            "zw_grid": [round(float(v), 4) for v in zw_grid],
            "e_per_bn": [[round(float(x), 6) for x in row] for row in e_mat],
            "delta_e_bn": [[round(float(x), 6) for x in row] for row in de_mat],
            "frms": [[round(float(x), 5) for x in row] for row in f_mat],
        },
        "verified_4way": {
            "flat_init": v_flat,
            "mlip_only": v_mlip,
            "exp_only": v_exp,
            "joint": v_joint,
        },
        "phd_curves": {
            "pore": {
                "ek": [round(float(v), 3) for v in p_phd_ek],
                "chi_exp": _safe_list(p_phd_chi),
                "chi_exp_only": _safe_list(m_exp["phd_p_aligned"]),
                "chi_joint": _safe_list(m_joint["phd_p_aligned"]),
            },
            "wire": {
                "ek": [round(float(v), 3) for v in w_phd_ek],
                "chi_exp": _safe_list(w_phd_chi),
                "chi_exp_only": _safe_list(m_exp["phd_w_aligned"]),
                "chi_joint": _safe_list(m_joint["phd_w_aligned"]),
            },
        },
        "pareto_indices": pf_idx,
        "trace": trace,
        "boss_surrogate": res.boss_surrogate,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON: {OUT_JSON}", flush=True)
    plot_mlip_figure(summary, maps={"po": m_joint["cm_p"], "wo": m_joint["cm_w"]})
    return summary


def plot_mlip_figure(d: dict[str, Any], maps: dict[str, np.ndarray] | None = None) -> None:
    _, _, _, _, p_exp_1, th_f = bm._load_pearl_etpi(bm.PEARL_PORE_ETPI)
    _, _, _, _, w_exp_1, _ = bm._load_pearl_etpi(bm.PEARL_WIRE_ETPI)
    ph_f = np.arange(360.0, dtype=np.float64)
    vj = d["verified_4way"]["joint"]
    vm = d["verified_4way"]["mlip_only"]
    ve = d["verified_4way"]["exp_only"]
    vf = d["verified_4way"]["flat_init"]

    if maps is None:
        nv, lv = int(d["n_verify"]), int(d["l_verify"])
        print(f"Recomputing Joint N={nv} (l_max={lv}) maps for --replot...", flush=True)
        _, cm_po, _, _ = bm._sim_moire_chi("pore", vj["z_pore"], vj["z_wire"], n_atoms=nv, l_max=lv)
        _, cm_wo, _, _ = bm._sim_moire_chi("wire_hcp", vj["z_pore"], vj["z_wire"], n_atoms=nv, l_max=lv)
    else:
        cm_po, cm_wo = maps["po"], maps["wo"]

    fig = plt.figure(figsize=(16.8, 12.8), dpi=200)
    fig.suptitle(
        f"Physics-Informed MF-BOSS + MACE-MP-0+D3: Corrugated 3.2 nm h-BN/Rh(111) (N={d['n_verify']:,}-Atom Verification)",
        fontsize=12.8, fontweight="bold", y=0.978,
    )

    # Row 1 (a)-(d): Energy surface, Joint GP, Pareto frontier, Pore & Wire 1D PhD
    y_r1, h_r1 = 0.678, 0.218
    mg = d["mlip_grid"]
    zp_g = np.asarray(mg["zp_grid"])
    zw_g = np.asarray(mg["zw_grid"])
    de_g = np.asarray(mg["delta_e_bn"])
    GZ0, GZ1 = np.meshgrid(zp_g, zw_g, indexing="ij")

    def _mark_points(ax_t: Any, leg: bool = False) -> None:
        ax_t.scatter([vf["z_pore"]], [vf["z_wire"]], s=58, c="#94a3b8", marker="s", edgecolor="#0f172a", clip_on=False, zorder=5, label=f"Flat ({vf['z_pore']:.2f}, {vf['z_wire']:.2f})")
        ax_t.scatter([vm["z_pore"]], [vm["z_wire"]], s=70, c="#f59e0b", marker="^", edgecolor="#0f172a", clip_on=False, zorder=5, label=f"MACE ({vm['z_pore']:.2f}, {vm['z_wire']:.2f})")
        ax_t.scatter([ve["z_pore"]], [ve["z_wire"]], s=60, c="#0ea5e9", marker="o", edgecolor="#0f172a", zorder=5, label=f"Exp ({ve['z_pore']:.2f}, {ve['z_wire']:.2f})")
        ax_t.scatter([vj["z_pore"]], [vj["z_wire"]], s=125, c="#ef4444", marker="*", edgecolor="white", zorder=6, label=f"Joint ({vj['z_pore']:.2f}, {vj['z_wire']:.2f})")
        ax_t.scatter([bm.Z_PORE_LIT], [bm.Z_WIRE_LIT], s=48, c="#22c55e", marker="D", edgecolor="#0f172a", zorder=5, label=f"Lit ({bm.Z_PORE_LIT:.2f}, {bm.Z_WIRE_LIT:.2f})")
        if leg:
            ax_t.legend(loc="upper right", fontsize=5.4, frameon=True, framealpha=0.92)

    # (a) MACE-MP-0+D3 energy surface
    ax_a = fig.add_axes([0.048, y_r1, 0.146, h_r1])
    cf_e = ax_a.contourf(GZ0, GZ1, np.clip(de_g, 0.0, np.percentile(de_g, 98)), levels=20, cmap="magma_r")
    cax_e = fig.add_axes([0.198, y_r1, 0.008, h_r1])
    cb_e = fig.colorbar(cf_e, cax=cax_e)
    cb_e.set_label("ΔE_MLIP (eV/BN)", fontsize=7.1, labelpad=2)
    cb_e.ax.tick_params(labelsize=6.3)
    _mark_points(ax_a, leg=True)
    ax_a.set_xlabel("Pore z_pore (Å)", fontsize=7.8)
    ax_a.set_ylabel("Wire z_wire (Å)", fontsize=7.8)
    ax_a.set_title("(a) MACE-MP-0+D3 Surface\n(7×7 grid, N=600)", fontweight="bold", fontsize=8.2, pad=6)
    ax_a.tick_params(labelsize=6.7)
    ax_a.grid(alpha=0.22)

    # (b) Joint BOSS+MACE GP contour
    s = d["boss_surrogate"]
    g0, g1 = np.asarray(s["grid_2d_axes"][0]), np.asarray(s["grid_2d_axes"][1])
    mu2 = np.asarray(s["mu_2d"])
    Xo = np.asarray(s["X_obs"])
    G0, G1 = np.meshgrid(g0, g1, indexing="ij")
    ax_b = fig.add_axes([0.284, y_r1, 0.146, h_r1])
    cf_g = ax_b.contourf(G0, G1, mu2, levels=20, cmap="viridis_r")
    cax_g = fig.add_axes([0.434, y_r1, 0.008, h_r1])
    cb_g = fig.colorbar(cf_g, cax=cax_g)
    cb_g.set_label("Joint J_total", fontsize=7.1, labelpad=2)
    cb_g.ax.tick_params(labelsize=6.3)
    ax_b.scatter(Xo[:, 0], Xo[:, 1], s=18, c="white", edgecolor="#0f172a", lw=0.55)
    _mark_points(ax_b, leg=False)
    ax_b.set_xlabel("Pore z_pore (Å)", fontsize=7.8)
    ax_b.set_ylabel("Wire z_wire (Å)", fontsize=7.8)
    ax_b.set_title(f"(b) Joint BOSS+MACE GP\n(λ_E={d['lambda_e']}, {d['n_boss_evals']} ev)", fontweight="bold", fontsize=8.2, pad=6)
    ax_b.tick_params(labelsize=6.7)
    ax_b.grid(alpha=0.22)

    # (c) Pareto frontier (R_exp vs ΔE_MLIP)
    ax_c = fig.add_axes([0.520, y_r1, 0.184, h_r1])
    tr = d["trace"]
    rx_tr = np.array([t["r_exp"] for t in tr])
    de_tr = np.array([t["delta_e_bn"] for t in tr])
    ax_c.scatter(de_tr, rx_tr, s=26, c="#cbd5e1", edgecolor="#475569", lw=0.5, label="BOSS evals")
    pf = d["pareto_indices"]
    if pf:
        pf_ord = sorted(pf, key=lambda idx: de_tr[idx])
        ax_c.plot(de_tr[pf_ord], rx_tr[pf_ord], "-o", color="#0f172a", lw=1.6, ms=4.5, label="Pareto front")
    ax_c.scatter([vf["delta_e_bn"]], [vf["r_exp_4obs"]], s=58, c="#94a3b8", marker="s", edgecolor="#0f172a", zorder=5, label="Flat")
    ax_c.scatter([vm["delta_e_bn"]], [vm["r_exp_4obs"]], s=68, c="#f59e0b", marker="^", edgecolor="#0f172a", zorder=5, label="MACE-only")
    ax_c.scatter([ve["delta_e_bn"]], [ve["r_exp_4obs"]], s=60, c="#0ea5e9", marker="o", edgecolor="#0f172a", zorder=5, label="Exp-only")
    ax_c.scatter([vj["delta_e_bn"]], [vj["r_exp_4obs"]], s=130, c="#ef4444", marker="*", edgecolor="white", zorder=6, label="Joint")
    ax_c.set_xlabel("ΔE_MLIP (eV/BN above min)", fontsize=8.0)
    ax_c.set_ylabel("4-obs R_exp", fontsize=8.0)
    ax_c.set_title("(c) Exp vs. MLIP Pareto Front\n(lower-left = ideal)", fontweight="bold", fontsize=8.3, pad=6)
    ax_c.legend(loc="best", fontsize=5.6, ncol=2, frameon=True, framealpha=0.92)
    ax_c.tick_params(labelsize=7.0)
    ax_c.grid(alpha=0.22)

    # (d) Split Pore (top) & Wire (bottom) 1D PhD comparison
    def _arr(vs: list[float | None]) -> np.ndarray:
        return np.array([np.nan if v is None else float(v) for v in vs], dtype=np.float64)

    pc, wc = d["phd_curves"]["pore"], d["phd_curves"]["wire"]
    ax_d1 = fig.add_axes([0.762, y_r1 + 0.115, 0.205, 0.103])
    ax_d1.plot(pc["ek"], _arr(pc["chi_exp"]), "o-", color="#111827", ms=2.0, lw=0.9, label="PEARL")
    ax_d1.plot(pc["ek"], _arr(pc["chi_exp_only"]), "--", color="#0ea5e9", lw=1.2, label=f"Exp ({ve['phd_pore']['r']:+.2f})")
    ax_d1.plot(pc["ek"], _arr(pc["chi_joint"]), "-", color="#ef4444", lw=1.4, label=f"Joint ({vj['phd_pore']['r']:+.2f})")
    ax_d1.axhline(0.0, color="#94a3b8", lw=0.6, ls=":")
    ax_d1.set_xlim(30.0, 430.0)
    ax_d1.set_title("(d) Pore (top) & Wire (bot) 1D PhD", fontweight="bold", fontsize=8.2, pad=5)
    ax_d1.set_ylabel("χ Pore", fontsize=7.5)
    ax_d1.tick_params(labelbottom=False, labelsize=6.6)
    ax_d1.legend(loc="upper right", fontsize=5.1, ncol=3, handlelength=1.1, frameon=True, framealpha=0.9)
    ax_d1.grid(alpha=0.20)

    ax_d2 = fig.add_axes([0.762, y_r1, 0.205, 0.103])
    ax_d2.plot(wc["ek"], _arr(wc["chi_exp"]), "o-", color="#111827", ms=2.2, lw=0.9, label="PEARL")
    ax_d2.plot(wc["ek"], _arr(wc["chi_exp_only"]), "--", color="#0ea5e9", lw=1.2, label=f"Exp ({ve['phd_wire']['r']:+.2f})")
    ax_d2.plot(wc["ek"], _arr(wc["chi_joint"]), "-", color="#ef4444", lw=1.4, label=f"Joint ({vj['phd_wire']['r']:+.2f})")
    ax_d2.axhline(0.0, color="#94a3b8", lw=0.6, ls=":")
    ax_d2.set_xlim(30.0, 430.0)
    ax_d2.set_xlabel("Kinetic energy E_kin (eV)", fontsize=8.0)
    ax_d2.set_ylabel("χ Wire", fontsize=7.5)
    ax_d2.tick_params(labelsize=6.6)
    ax_d2.legend(loc="upper left", fontsize=5.1, ncol=3, handlelength=1.1, frameon=True, framealpha=0.9)
    ax_d2.grid(alpha=0.20)

    # Row 2 (e)-(j): 6 crisp N=1,000 stereograms (Pore Exp/Joint/|Δχ|, Wire Exp/Joint/|Δχ|)
    y_r2, h_r2, w_s = 0.360, 0.212, 0.108
    xs2 = [0.064, 0.214, 0.364, 0.526, 0.676, 0.826]
    ax_s_list = []
    for xi, grid_i, cmap_i, lo_i, hi_i, ttl_i in (
        (xs2[0], p_exp_1, "RdBu_r", -0.55, 0.55, "(e) Pore Exp P1\n(161.9 eV)"),
        (xs2[1], cm_po, "RdBu_r", -0.55, 0.55, f"(f) Pore Joint N={d['n_verify']:,}\n[r={vj['pore_win']['rw']:+.3f}, R={vj['pore_win']['rsi']:.3f}]"),
        (xs2[2], np.abs(cm_po - p_exp_1), "magma", 0.0, 0.55, "(g) Pore |Δχ|\n(Joint − Exp)"),
        (xs2[3], w_exp_1, "RdBu_r", -0.55, 0.55, "(h) Wire Exp P2\n(162.6 eV)"),
        (xs2[4], cm_wo, "RdBu_r", -0.55, 0.55, f"(i) Wire Joint N={d['n_verify']:,}\n[r={vj['wire_full']['rw']:+.3f}, R={vj['wire_full']['rsi']:.3f}]"),
        (xs2[5], np.abs(cm_wo - w_exp_1), "magma", 0.0, 0.55, "(j) Wire |Δχ|\n(Joint − Exp)"),
    ):
        ax_t = fig.add_axes([xi, y_r2, w_s, h_r2], projection="polar")
        m_t = bm._plot_stereo(ax_t, th_f, ph_f, grid_i, cmap_i, lo_i, hi_i, ttl_i)
        ax_t.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=5.8)
        ax_t.tick_params(axis="x", pad=1.0)
        ax_s_list.append(m_t)
    pcm, pcm_d = ax_s_list[0], ax_s_list[2]

    cax_c = fig.add_axes([0.036, y_r2 + 0.025, 0.008, h_r2 - 0.050])
    cb_c = fig.colorbar(pcm, cax=cax_c)
    cb_c.set_label("χ(θ, φ)", fontsize=7.8)
    cb_c.ax.yaxis.set_ticks_position("left"); cb_c.ax.yaxis.set_label_position("left")
    cb_c.ax.tick_params(labelsize=6.5)
    cax_d = fig.add_axes([0.958, y_r2 + 0.025, 0.008, h_r2 - 0.050])
    cb_d = fig.colorbar(pcm_d, cax=cax_d)
    cb_d.set_label("|Δχ|", fontsize=7.8)
    cb_d.ax.tick_params(labelsize=6.5)

    # Row 3 (k)-(m): Height-colored VESTA MLIP-only vs Joint + Edge-on 2.5x cutaway (§11b)
    y_r3, h_r3 = 0.036, 0.232
    cl_mlip = bm._build_moire_cluster("pore", vm["z_pore"], vm["z_wire"], n_atoms=1000, l_max=9)
    cl_joint = bm._build_moire_cluster("pore", vj["z_pore"], vj["z_wire"], n_atoms=1000, l_max=9)
    pm = np.asarray(cl_mlip.positions, dtype=np.float64)
    pj = np.asarray(cl_joint.positions, dtype=np.float64)
    syms = list(cl_joint.symbols)
    z_rh_m = max(float(p[2]) for p, sk in zip(pm, syms) if sk == "Rh") - bm.RH_RUMPLE
    z_rh_j = max(float(p[2]) for p, sk in zip(pj, syms) if sk == "Rh") - bm.RH_RUMPLE

    v_m = bm._trim_for_moire_vesta(cl_mlip, max_r_xy=17.2)
    v_j = bm._trim_for_moire_vesta(cl_joint, max_r_xy=17.2)
    vmin_h, vmax_h = 2.15, 3.05
    cols_m = bm._height_colors_for_moire(v_m, z_rh_m, vmin=vmin_h, vmax=vmax_h)
    cols_j = bm._height_colors_for_moire(v_j, z_rh_j, vmin=vmin_h, vmax=vmax_h)

    elev_h, azim_h = 40.0, -58.0
    p_all = np.vstack([v_m["positions"], v_j["positions"]])
    c_sh = 0.5 * (p_all.min(axis=0) + p_all.max(axis=0))
    _, hm_y, _ = kviz.compute_camera_frame(v_m, elev_deg=elev_h, azim_deg=azim_h, width=760, height=500, style="vesta", atom_radius_scale=0.86, center=c_sh)
    _, hj_y, _ = kviz.compute_camera_frame(v_j, elev_deg=elev_h, azim_deg=azim_h, width=760, height=500, style="vesta", atom_radius_scale=0.86, center=c_sh)
    hy_sh = max(hm_y, hj_y)

    def _proj_px(pt3: np.ndarray, c_v: np.ndarray, px_a: float, elev_d: float, azim_d: float, w_px: int, h_px: int) -> tuple[float, float]:
        Rc = kviz._camera_basis(elev_d, azim_d)
        pc_v = (np.asarray(pt3, dtype=np.float64) - c_v) @ Rc
        return 0.5 * w_px + float(pc_v[0]) * px_a, 0.5 * h_px - float(pc_v[1]) * px_a

    ax_k = fig.add_axes([0.048, y_r3, 0.278, h_r3])
    kvs.render_vesta_panel(
        ax_k, v_m, elev_deg=elev_h, azim_deg=azim_h, width=760, height=500,
        supersample=2, show_bonds=True, show_emitter=True, show_legend=False,
        atom_radius_scale=0.86, bond_radius_scale=0.78, atom_colors=cols_m,
        center=c_sh, half_extent=hy_sh,
        title=f"(k) MACE-MP-0+D3 Only — Height Map\n(z_P={vm['z_pore']:.2f}, z_W={vm['z_wire']:.2f} Å, Δz={vm['corrug_A']:.2f} Å)",
        title_fontsize=8.3, axis_labels=("a", "b", "c"),
    )

    ax_l = fig.add_axes([0.342, y_r3, 0.278, h_r3])
    fr_l = kvs.render_vesta_panel(
        ax_l, v_j, elev_deg=elev_h, azim_deg=azim_h, width=760, height=500,
        supersample=2, show_bonds=True, show_emitter=True, show_legend=False,
        atom_radius_scale=0.86, bond_radius_scale=0.78, atom_colors=cols_j,
        center=c_sh, half_extent=hy_sh,
        title=f"(l) Joint BOSS+MACE — Height Map (N={d['n_verify']:,})\n(z_P={vj['z_pore']:.2f}, z_W={vj['z_wire']:.2f} Å, Δz={vj['corrug_A']:.2f} Å)",
        title_fontsize=8.3, axis_labels=("a", "b", "c"),
    )
    bn_j = [i for i, sym in enumerate(v_j["symbols"]) if sym in ("N", "B")]
    i_pore = min(bn_j, key=lambda i: math.hypot(float(v_j["positions"][i, 0]), float(v_j["positions"][i, 1])))
    w_cands = [i for i in bn_j if float(v_j["positions"][i, 2] - z_rh_j) >= vj["z_wire"] - 0.12]
    i_wire = max(
        w_cands or bn_j,
        key=lambda i: _proj_px(v_j["positions"][i], fr_l["center"], fr_l["px_per_ang"], elev_h, azim_h, 760, 500)[0]
        - 0.35 * _proj_px(v_j["positions"][i], fr_l["center"], fr_l["px_per_ang"], elev_h, azim_h, 760, 500)[1],
    )
    px_p, py_p = _proj_px(v_j["positions"][i_pore], fr_l["center"], fr_l["px_per_ang"], elev_h, azim_h, 760, 500)
    px_w, py_w = _proj_px(v_j["positions"][i_wire], fr_l["center"], fr_l["px_per_ang"], elev_h, azim_h, 760, 500)
    ax_l.annotate(
        f"PORE ({vj['z_pore']:.2f} Å)",
        xy=(px_p, py_p), xytext=(175.0, 36.0),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.18", fc="#eff6ff", ec="#3b82f6", lw=0.85, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color="#1d4ed8", lw=1.25, shrinkA=2, shrinkB=4),
        zorder=15,
    )
    ax_l.annotate(
        f"WIRE ({vj['z_wire']:.2f} Å)",
        xy=(px_w, py_w), xytext=(595.0, 36.0),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.18", fc="#fef2f2", ec="#ef4444", lw=0.85, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=1.25, shrinkA=2, shrinkB=4),
        zorder=15,
    )

    cax_h = fig.add_axes([0.626, y_r3, 0.009, h_r3])
    sm_h = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(vmin=vmin_h, vmax=vmax_h),
        cmap=matplotlib.colormaps["coolwarm"],
    )
    cb_h = fig.colorbar(sm_h, cax=cax_h, ticks=[2.2, 2.4, 2.6, 2.8, 3.0])
    cb_h.set_label("h-BN height z − z_Rh (Å)", fontsize=7.6, labelpad=4)
    cb_h.ax.tick_params(labelsize=6.9)

    z_exag = 2.5
    v_cut, z_orig_cut = bm._make_edge_cutaway(cl_joint, z_rh_j, y_half=3.6, max_x=17.2, z_exag=z_exag)
    cols_cut = bm._height_colors_for_moire(v_cut, z_rh_j, vmin=vmin_h, vmax=vmax_h, z_orig=z_orig_cut)
    elev_e, azim_e = 4.0, -90.0
    ax_m = fig.add_axes([0.684, y_r3, 0.284, h_r3])
    fr_m = kvs.render_vesta_panel(
        ax_m, v_cut, elev_deg=elev_e, azim_deg=azim_e, width=780, height=500,
        supersample=2, show_bonds=True, show_emitter=True, show_legend=False,
        show_triad=True, show_scalebar=True,
        atom_radius_scale=0.88, bond_radius_scale=0.80, atom_colors=cols_cut,
        title=f"(m) Edge-On 3D Cutaway (Joint, {z_exag:.1f}× h-BN z-scale)\n(3.2 nm strip |y| ≤ 3.6 Å, Δz = {vj['corrug_A']:.2f} Å)",
        title_fontsize=8.3, axis_labels=("a", "b", "c"),
    )
    bn_c = [i for i, sym in enumerate(v_cut["symbols"]) if sym in ("N", "B")]
    ic_p = min(bn_c, key=lambda i: abs(float(v_cut["positions"][i, 0])))
    ic_wl = max(bn_c, key=lambda i: float(v_cut["positions"][i, 2]) if float(v_cut["positions"][i, 0]) < -8.0 else -1e9)
    ic_wr = max(bn_c, key=lambda i: float(v_cut["positions"][i, 2]) if float(v_cut["positions"][i, 0]) > 8.0 else -1e9)
    cx_p, cy_p = _proj_px(v_cut["positions"][ic_p], fr_m["center"], fr_m["px_per_ang"], elev_e, azim_e, 780, 500)
    cx_wl, cy_wl = _proj_px(v_cut["positions"][ic_wl], fr_m["center"], fr_m["px_per_ang"], elev_e, azim_e, 780, 500)
    cx_wr, cy_wr = _proj_px(v_cut["positions"][ic_wr], fr_m["center"], fr_m["px_per_ang"], elev_e, azim_e, 780, 500)
    ax_m.plot([cx_wl, cx_wr], [cy_wr, cy_wr], ls=":", color="#dc2626", lw=0.85, alpha=0.55, zorder=13)
    ax_m.text(cx_p - 55, cy_p - 52, "PORE", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#1e3a8a",
              bbox=dict(boxstyle="round,pad=0.15", fc="#eff6ff", ec="#3b82f6", lw=0.75, alpha=0.94), zorder=15)
    ax_m.text(cx_wl, max(28.0, cy_wl - 34), "WIRE", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#991b1b",
              bbox=dict(boxstyle="round,pad=0.14", fc="#fef2f2", ec="#ef4444", lw=0.75, alpha=0.92), zorder=15)
    ax_m.text(cx_wr, max(28.0, cy_wr - 34), "WIRE", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#991b1b",
              bbox=dict(boxstyle="round,pad=0.14", fc="#fef2f2", ec="#ef4444", lw=0.75, alpha=0.92), zorder=15)
    x_arr = cx_p + 18
    ax_m.annotate(
        "", xy=(x_arr, cy_wr), xytext=(x_arr, cy_p - 6),
        arrowprops=dict(arrowstyle="<->", color="#0f172a", lw=1.25), zorder=14,
    )
    ax_m.text(
        x_arr + 9, 0.5 * (cy_wr + cy_p) - 18, f"Δz = {vj['corrug_A']:.2f} Å",
        ha="left", va="center", fontsize=6.1, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="#94a3b8", lw=0.65, alpha=0.94), zorder=15,
    )
    ax_m.text(
        0.025, 0.94, f"{z_exag:.1f}× h-BN z-scale",
        transform=ax_m.transAxes, ha="left", va="top",
        fontsize=6.1, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="#cbd5e1", lw=0.75, alpha=0.94),
        zorder=15,
    )

    for p in (OUT_DIR / "fig_boss_mlip_moire_hbn_rh111.png", ART_DIR / "fig_boss_mlip_moire_hbn_rh111.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_boss_mlip_moire_hbn_rh111.png'}", flush=True)


def main() -> None:
    if "--replot" in sys.argv:
        d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        plot_mlip_figure(d)
        return
    run_mlip_moire_pipeline()


if __name__ == "__main__":
    main()
